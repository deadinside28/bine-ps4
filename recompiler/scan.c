// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* Offline, instruction-boundary-aware analysis of file-backed unwind ranges.
 * Output guest addresses only. No executing the binary and no opcode-byte scan.
 * Indirect jumps stop traversal: their undiscovered successors are NOT coverage.
 */
#include <Zydis/Zydis.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t address, target;
    ZydisDecodedInstruction instruction;
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT];
} Instruction;

static uint64_t mnemonics[ZYDIS_MNEMONIC_MAX_VALUE + 1];
static uint64_t extensions[ZYDIS_ISA_EXT_MAX_VALUE + 1];
static uint64_t total_instructions, total_bytes, total_invalid, total_conflicts;
static uint64_t total_direct_calls, total_indirect_calls, total_indirect_jumps;
static uint64_t total_tls, total_lock, total_flag_reads, total_syscalls, total_falloff;
static uint64_t noreturn_targets[1024];
static size_t noreturn_count;
static uint64_t total_noreturn_calls;
static uint64_t vector_widths[3];

static int is_noreturn(uint64_t target) {
    for (size_t i = 0; i < noreturn_count; ++i) if (noreturn_targets[i] == target) return 1;
    return 0;
}

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(1);
}

static void *allocate(size_t size) {
    void *p = calloc(size ? size : 1, 1);
    if (!p) fail("allocation failed");
    return p;
}

static unsigned char *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("cannot open ELF");
    long length = ftell(f);
    if (length < 0 || (unsigned long)length > 512 * 1024 * 1024UL) fail("bad ELF size");
    rewind(f);
    *size = (size_t)length;
    unsigned char *data = allocate(*size);
    if (fread(data, 1, *size, f) != *size) fail("cannot read ELF");
    fclose(f);
    return data;
}

static FILE *output(const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) fail("cannot create analysis output");
    return f;
}

static void operand_json(FILE *f, const ZydisDecodedOperand *op) {
    fprintf(f, "{\"size\":%u,\"actions\":%u,", op->size, op->actions);
    if (op->type == ZYDIS_OPERAND_TYPE_REGISTER) {
        fprintf(f, "\"type\":\"reg\",\"reg\":\"%s\"}", ZydisRegisterGetString(op->reg.value));
    } else if (op->type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
        fprintf(f, "\"type\":\"imm\",\"relative\":%s,\"value\":",
                op->imm.is_relative ? "true" : "false");
        if (op->imm.is_signed) fprintf(f, "%" PRId64, op->imm.value.s);
        else fprintf(f, "%" PRIu64, op->imm.value.u);
        fputc('}', f);
    } else if (op->type == ZYDIS_OPERAND_TYPE_MEMORY) {
        fprintf(f, "\"type\":\"mem\",\"segment\":\"%s\",\"base\":\"%s\","
                   "\"index\":\"%s\",\"scale\":%u,\"disp\":%" PRId64 "}",
                ZydisRegisterGetString(op->mem.segment), ZydisRegisterGetString(op->mem.base),
                ZydisRegisterGetString(op->mem.index), op->mem.scale, op->mem.disp.value);
    } else {
        fprintf(f, "\"type\":\"unsupported\"}");
    }
}

static void candidate_json(FILE *f, uint64_t start, uint64_t size,
                           Instruction *instructions, size_t count) {
    fprintf(f, "{\"address\":%" PRIu64 ",\"size\":%" PRIu64 ",\"instructions\":[", start, size);
    for (size_t i = 0; i < count; ++i) {
        Instruction *in = &instructions[i];
        if (i) fputc(',', f);
        fprintf(f, "{\"address\":%" PRIu64 ",\"length\":%u,\"mnemonic\":\"%s\","
                   "\"target\":%" PRIu64 ",\"attributes\":%" PRIu64 ",\"address_width\":%u,\"operands\":[",
                in->address, in->instruction.length, ZydisMnemonicGetString(in->instruction.mnemonic),
                in->target, in->instruction.attributes, in->instruction.address_width);
        for (unsigned j = 0; j < in->instruction.operand_count_visible; ++j) {
            if (j) fputc(',', f);
            operand_json(f, &in->operands[j]);
        }
        fputs("]}", f);
    }
    fputs("]}\n", f);
}

static int instruction_order(const void *a, const void *b) {
    const Instruction *left = a, *right = b;
    return (left->address > right->address) - (left->address < right->address);
}

int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) fail("usage: bb-cpu-scan ELF ranges.tsv functions.jsonl candidates.jsonl scan.json [noreturn.tsv]");
    if (argc == 7) {
        FILE *f = fopen(argv[6], "r");
        if (!f) fail("cannot open noreturn targets");
        uint64_t target;
        int parsed;
        while ((parsed = fscanf(f, "%" SCNu64, &target)) == 1) {
            if (noreturn_count == 1024) fail("too many noreturn targets");
            noreturn_targets[noreturn_count++] = target;
        }
        if (parsed != EOF) fail("malformed noreturn targets");
        fclose(f);
    }
    size_t elf_size;
    unsigned char *elf = read_file(argv[1], &elf_size);
    FILE *ranges = fopen(argv[2], "r");
    if (!ranges) fail("cannot open ranges");
    FILE *functions = output(argv[3]), *candidates = output(argv[4]), *summary = output(argv[5]);
    ZydisDecoder decoder;
    if (!ZYAN_SUCCESS(ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64)))
        fail("cannot initialize Zydis");
    uint64_t start, size, offset, range_count = 0, candidate_count = 0;
    int fields;
    while ((fields = fscanf(ranges, "%" SCNu64 "\t%" SCNu64 "\t%" SCNu64, &start, &size, &offset)) == 3) {
        if (!size || size > 16 * 1024 * 1024 || offset > elf_size || size > elf_size - offset)
            fail("invalid code range");
        unsigned char *seen = allocate(size);
        uint64_t *queue = allocate((size + 1) * sizeof(*queue));
        size_t queued = 1, consumed = 0, count = 0;
        queue[0] = start;
        Instruction small[128];
        int candidate = size <= 512;
        uint64_t bytes = 0, invalid = 0, conflicts = 0, direct_calls = 0, indirect_calls = 0;
        uint64_t indirect_jumps = 0, external_branches = 0, tls = 0, locks = 0, returns = 0, falloff = 0;
        uint64_t first_invalid = 0;
        int first_edge = 1;
        fprintf(functions, "{\"address\":%" PRIu64 ",\"size\":%" PRIu64 ",\"edges\":[", start, size);
        while (consumed < queued) {
            uint64_t pc = queue[consumed++];
            while (pc >= start && pc < start + size) {
                size_t index = (size_t)(pc - start);
                if (seen[index]) {
                    if (seen[index] == 2) ++conflicts;
                    break;
                }
                Instruction in = {.address = pc};
                if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, elf + offset + index,
                                  size - index, &in.instruction, in.operands))) {
                    seen[index] = 3;
                    if (!invalid) first_invalid = pc;
                    ++invalid;
                    candidate = 0;
                    break;
                }
                for (unsigned i = 1; i < in.instruction.length; ++i) {
                    if (seen[index + i]) ++conflicts;
                    seen[index + i] = 2;
                }
                seen[index] = 1;
                bytes += in.instruction.length;
                ++mnemonics[in.instruction.mnemonic];
                ++extensions[in.instruction.meta.isa_ext];
                if (in.instruction.cpu_flags && in.instruction.cpu_flags->tested) ++total_flag_reads;
                if (in.instruction.mnemonic == ZYDIS_MNEMONIC_SYSCALL ||
                    in.instruction.mnemonic == ZYDIS_MNEMONIC_SYSENTER) ++total_syscalls;
                if (in.instruction.attributes & ZYDIS_ATTRIB_HAS_LOCK) { ++locks; candidate = 0; }
                int relative = 0;
                unsigned vector_mask = 0;
                for (unsigned i = 0; i < in.instruction.operand_count_visible; ++i) {
                    ZydisDecodedOperand *op = &in.operands[i];
                    if (op->type == ZYDIS_OPERAND_TYPE_REGISTER) {
                        ZydisRegisterClass regclass = ZydisRegisterGetClass(op->reg.value);
                        if (regclass == ZYDIS_REGCLASS_XMM) vector_mask |= 1;
                        else if (regclass == ZYDIS_REGCLASS_YMM) vector_mask |= 2;
                        else if (regclass == ZYDIS_REGCLASS_ZMM) vector_mask |= 4;
                    }
                    if (op->type == ZYDIS_OPERAND_TYPE_IMMEDIATE && op->imm.is_relative) {
                        ZyanU64 target;
                        if (!ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&in.instruction, op, pc, &target)))
                            fail("cannot calculate branch address");
                        in.target = target;
                        relative = 1;
                    }
                    if (op->type == ZYDIS_OPERAND_TYPE_MEMORY) {
                        if (op->mem.segment == ZYDIS_REGISTER_FS || op->mem.segment == ZYDIS_REGISTER_GS) ++tls;
                        if (in.instruction.mnemonic != ZYDIS_MNEMONIC_LEA) candidate = 0;
                    }
                }
                for (unsigned i = 0; i < 3; ++i) if (vector_mask & (1u << i)) ++vector_widths[i];
                ZydisInstructionCategory cat = in.instruction.meta.category;
                int noreturn = cat == ZYDIS_CATEGORY_CALL && relative && is_noreturn(in.target);
                if (noreturn) ++total_noreturn_calls;
                const char *edge = NULL;
                if (cat == ZYDIS_CATEGORY_CALL) {
                    candidate = 0;
                    if (relative) { ++direct_calls; edge = "call"; }
                    else { ++indirect_calls; edge = "indirect_call"; }
                } else if (cat == ZYDIS_CATEGORY_COND_BR || cat == ZYDIS_CATEGORY_UNCOND_BR) {
                    if (relative) {
                        edge = cat == ZYDIS_CATEGORY_COND_BR ? "conditional" : "jump";
                        if (in.target >= start && in.target < start + size) {
                            if (queued >= size + 1) fail("branch queue overflow");
                            queue[queued++] = in.target;
                        } else { ++external_branches; candidate = 0; }
                    } else { ++indirect_jumps; edge = "indirect_jump"; candidate = 0; }
                }
                if (edge) {
                    if (!first_edge) fputc(',', functions);
                    first_edge = 0;
                    fprintf(functions, "{\"site\":%" PRIu64 ",\"length\":%u,\"kind\":\"%s\",\"target\":%" PRIu64,
                            pc, in.instruction.length, edge, in.target);
                    if (!relative) {
                        fputs(",\"operand\":", functions);
                        operand_json(functions, &in.operands[0]);
                    }
                    if (noreturn) fputs(",\"noreturn\":true", functions);
                    fputc('}', functions);
                }
                if (count < 128) small[count] = in;
                else candidate = 0;
                ++count;
                if (noreturn) break;
                if (cat == ZYDIS_CATEGORY_RET) { ++returns; break; }
                if (cat == ZYDIS_CATEGORY_UNCOND_BR || in.instruction.mnemonic == ZYDIS_MNEMONIC_UD2 ||
                    in.instruction.mnemonic == ZYDIS_MNEMONIC_INT3 || in.instruction.mnemonic == ZYDIS_MNEMONIC_HLT)
                    break;
                pc += in.instruction.length;
                if (pc == start + size) { ++falloff; candidate = 0; }
            }
        }
        if (candidate && returns && !invalid && !conflicts) {
            qsort(small, count, sizeof(*small), instruction_order);
            candidate_json(candidates, start, size, small, count);
            ++candidate_count;
        }
        fprintf(functions, "],\"instructions\":%zu,\"decoded_bytes\":%" PRIu64 ",\"invalid\":%" PRIu64
                ",\"conflicts\":%" PRIu64 ",\"direct_calls\":%" PRIu64 ",\"indirect_calls\":%" PRIu64
                ",\"indirect_jumps\":%" PRIu64 ",\"external_branches\":%" PRIu64 ",\"tls\":%" PRIu64
                ",\"lock\":%" PRIu64 ",\"returns\":%" PRIu64 ",\"falloff\":%" PRIu64
                ",\"first_invalid\":%" PRIu64 "}\n",
                count, bytes, invalid, conflicts, direct_calls, indirect_calls, indirect_jumps,
                external_branches, tls, locks, returns, falloff, first_invalid);
        total_instructions += count; total_bytes += bytes; total_invalid += invalid;
        total_conflicts += conflicts; total_direct_calls += direct_calls; total_indirect_calls += indirect_calls;
        total_indirect_jumps += indirect_jumps; total_tls += tls; total_lock += locks; total_falloff += falloff;
        free(seen); free(queue);
        ++range_count;
    }
    if (fields != EOF) fail("malformed ranges file");
    fprintf(summary, "{\"ranges\":%" PRIu64 ",\"instructions\":%" PRIu64 ",\"decoded_bytes\":%" PRIu64
            ",\"invalid_sites\":%" PRIu64 ",\"overlapping_instruction_sites\":%" PRIu64
            ",\"direct_calls\":%" PRIu64 ",\"indirect_calls\":%" PRIu64
            ",\"indirect_jumps\":%" PRIu64 ",\"tls_accesses\":%" PRIu64
            ",\"lock_instructions\":%" PRIu64 ",\"flag_read_instructions\":%" PRIu64
            ",\"syscall_instructions\":%" PRIu64 ",\"falloff_sites\":%" PRIu64
            ",\"register_only_candidates\":%" PRIu64 ",\"noreturn_calls\":%" PRIu64 ",\"mnemonics\":{",
            range_count, total_instructions, total_bytes, total_invalid, total_conflicts,
            total_direct_calls, total_indirect_calls, total_indirect_jumps, total_tls,
            total_lock, total_flag_reads, total_syscalls, total_falloff, candidate_count, total_noreturn_calls);
    int first = 1;
    for (unsigned i = 0; i <= ZYDIS_MNEMONIC_MAX_VALUE; ++i) if (mnemonics[i]) {
        fprintf(summary, "%s\"%s\":%" PRIu64, first ? "" : ",", ZydisMnemonicGetString(i), mnemonics[i]);
        first = 0;
    }
    fputs("},\"isa_extensions\":{", summary);
    first = 1;
    for (unsigned i = 0; i <= ZYDIS_ISA_EXT_MAX_VALUE; ++i) if (extensions[i]) {
        fprintf(summary, "%s\"%s\":%" PRIu64, first ? "" : ",", ZydisISAExtGetString(i), extensions[i]);
        first = 0;
    }
    fprintf(summary, "},\"vector_register_instructions\":{\"128\":%" PRIu64
            ",\"256\":%" PRIu64 ",\"512\":%" PRIu64 "}}\n",
            vector_widths[0], vector_widths[1], vector_widths[2]);
    fclose(ranges);
    if (fclose(functions) || fclose(candidates) || fclose(summary)) fail("cannot finish output");
    free(elf);
    fprintf(stderr, "Analyzed %" PRIu64 " unwind ranges, %" PRIu64 " instructions.\n", range_count, total_instructions);
    return 0;
}
