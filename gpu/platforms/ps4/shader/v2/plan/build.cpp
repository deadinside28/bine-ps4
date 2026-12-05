// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 4: building the resource plan from typed memory nodes. Descriptor
// uses are traced, deduplicated by (kind, reference, dwords) and given one stable slot; shared
// memory and the GDS ring are slots without a sharp; exports and interpolation are counted but
// are not resources.
#include "shader/v2/plan/plan.h"

#include <algorithm>

#include "shader/v2/decode/mimg_modifiers.h"

namespace GcnV2::Plan {

namespace {

using Ps4Abi::IsMemoryOp;
using Ps4Abi::MemAccess;
using Ps4Abi::MemFlags;
using Ps4Abi::MemInfo;
using Ps4Abi::MemKind;
using Ps4Abi::MemSpace;
using Ps4Abi::NoArg;
using Ps4Abi::NoValue;

Resource* FindResource(Plan& plan, ResourceKind kind, RefKind ref, u32 root, u32 offset,
                       u32 dwords, u32 usage, const std::array<DwordSource, 8>& sources,
                       u8 source_count) {
    // A level-zero gather needs a point-filtered sampler clone, and a compare use needs a
    // depth-compare sampler; one VkSampler cannot be both variants, so each use keeps its own
    // slot (the old path's SamplerResource dedup keys on is_depth and the post-op too).
    const u32 type_mask =
        UsageR128 | UsageArray |
        (kind == ResourceKind::Sampler ? (UsageGatherLevelZero | UsageCompare) : 0u);
    for (Resource& resource : plan.resources) {
        if (resource.kind != kind || resource.ref != ref || resource.root != root ||
            resource.offset != offset || resource.dwords != dwords ||
            resource.source_count != source_count ||
            (resource.usage & type_mask) != (usage & type_mask)) {
            continue;
        }
        bool same = true;
        for (u8 i = 0; i < source_count; ++i) {
            if (!(resource.sources[i] == sources[i])) {
                same = false;
                break;
            }
        }
        if (same) {
            return &resource;
        }
    }
    return nullptr;
}

DynamicUse& FindDynamic(Plan& plan, ResourceKind kind, DynamicReason reason) {
    for (DynamicUse& use : plan.dynamic) {
        if (use.kind == kind && use.reason == reason) {
            return use;
        }
    }
    plan.dynamic.push_back(DynamicUse{kind, reason, 0});
    return plan.dynamic.back();
}

void AddDynamic(Plan& plan, ResourceKind kind, const Origin& origin) {
    const DynamicReason reason =
        origin.kind == RefKind::Dynamic ? origin.reason : DynamicReason::Missing;
    ++FindDynamic(plan, kind, reason).uses;
    ++plan.dynamic_uses;
    ++plan.resource_uses;
}

Resource* AddTraced(Plan& plan, ResourceKind kind, const Origin& origin,
                    const std::vector<Origin>& details, u32 dwords, u32 usage,
                    const MemInfo& mem) {
    std::array<DwordSource, 8> sources{};
    const u32 count = u32(std::min<size_t>(details.size(), sources.size()));
    bool all_immediate = count != 0;
    for (u32 i = 0; i < count; ++i) {
        sources[i].kind = details[i].kind;
        sources[i].root = details[i].root;
        sources[i].offset = details[i].offset;
        sources[i].value = details[i].value;
        sources[i].modified = details[i].modified;
        sources[i].benign_ops = details[i].benign_ops;
        sources[i].patch = details[i].patch;
        sources[i].table = details[i].table;
        sources[i].nested_table = details[i].nested_table;
        sources[i].ptr_offset = details[i].ptr_offset;
        all_immediate = all_immediate && details[i].kind == RefKind::Immediate;
    }
    if (count == 0) {
        // A constant table access has one source for the pointer, not a descriptor group.
        sources[0].kind = origin.kind;
        sources[0].root = origin.root;
        sources[0].offset = origin.offset;
        sources[0].value = origin.value;
        sources[0].modified = origin.modified;
        sources[0].benign_ops = origin.benign_ops;
        sources[0].patch = origin.patch;
        sources[0].table = origin.table;
        sources[0].nested_table = origin.nested_table;
        sources[0].ptr_offset = origin.ptr_offset;
        all_immediate = origin.kind == RefKind::Immediate;
    }
    const u8 source_count = u8(count == 0 ? 1 : count);
    const RefKind ref = all_immediate ? RefKind::Immediate : RefKind::UserData;
    Resource* resource = FindResource(plan, kind, ref, origin.root, origin.offset, dwords, usage,
                                      sources, source_count);
    if (resource == nullptr) {
        Resource created;
        created.kind = kind;
        created.ref = ref;
        created.root = origin.root;
        created.offset = origin.offset;
        created.sources = sources;
        created.source_count = source_count;
        created.dwords = dwords;
        created.usage = usage;
        created.uses = 1;
        created.modified = origin.modified;
        created.sampler_edits = origin.sampler_edits;
        created.image_mods = mem.image_mods;
        created.dfmt = mem.dfmt;
        created.nfmt = mem.nfmt;
        plan.resources.push_back(created);
        resource = &plan.resources.back();
    } else {
        resource->usage |= usage;
        ++resource->uses;
        resource->modified = std::max(resource->modified, origin.modified);
        resource->sampler_edits |= origin.sampler_edits;
        resource->image_mods |= mem.image_mods;
        if (resource->dfmt == 0 && mem.dfmt != 0) {
            resource->dfmt = mem.dfmt;
            resource->nfmt = mem.nfmt;
        }
    }
    ++plan.resource_uses;
    if (all_immediate) {
        ++plan.immediate;
    } else {
        ++plan.traced;
    }
    return resource;
}

u32 UsageOf(const MemInfo& mem) {
    u32 usage = 0;
    if ((mem.access & MemAccess::MemRead) != 0) {
        usage |= UsageRead;
    }
    if ((mem.access & MemAccess::MemWrite) != 0) {
        usage |= UsageWrite;
    }
    if ((mem.access & MemAccess::MemAtomic) != 0) {
        usage |= UsageAtomic;
    }
    switch (mem.kind) {
    case MemKind::BufferLoad:
    case MemKind::ImageLoad:
    case MemKind::ScalarLoad:
        usage |= UsageLoad;
        break;
    case MemKind::BufferStore:
    case MemKind::ImageStore:
        usage |= UsageStore;
        break;
    case MemKind::ImageSample:
        usage |= UsageSample;
        break;
    case MemKind::ImageGather:
        usage |= UsageGather;
        if ((mem.image_mods & (1u << u32(GcnV2::MimgModifier::Level0))) != 0) {
            usage |= UsageGatherLevelZero;
        }
        break;
    case MemKind::ImageQuery:
        usage |= UsageQuery;
        break;
    default:
        break;
    }
    if ((mem.flags & MemFlags::MemCompare) != 0) {
        usage |= UsageCompare;
    }
    if ((mem.flags & MemFlags::MemFormatted) != 0) {
        usage |= UsageFormatted;
    }
    if ((mem.flags & MemFlags::MemTyped) != 0) {
        usage |= UsageTyped;
    }
    if ((mem.flags & MemFlags::MemR128) != 0) {
        usage |= UsageR128;
    }
    if ((mem.flags & MemFlags::MemDa) != 0) {
        usage |= UsageArray;
    }
    return usage;
}

u32 AddShared(Plan& plan, ResourceKind kind, const MemInfo& mem) {
    u32 slot = NoSlot;
    for (u32 i = 0; i < plan.resources.size(); ++i) {
        if (plan.resources[i].kind == kind) {
            slot = i;
            break;
        }
    }
    if (slot == NoSlot) {
        Resource created;
        created.kind = kind;
        created.ref = RefKind::None;
        created.usage = UsageOf(mem);
        created.uses = 1;
        slot = u32(plan.resources.size());
        plan.resources.push_back(created);
    } else {
        plan.resources[slot].usage |= UsageOf(mem);
        ++plan.resources[slot].uses;
    }
    if (kind == ResourceKind::Gds) {
        ++plan.gds_uses;
    } else {
        ++plan.shared_uses;
    }
    return slot;
}

u32 SlotOf(const Plan& plan, const Resource* resource) {
    return resource == nullptr ? NoSlot : u32(resource - plan.resources.data());
}

/// A recognized S# edit merged into a non-sampler descriptor would drop an arbitrary mask
/// from a V#/T#/constant dword; keep such a use dynamic instead of guessing.
Origin RejectSamplerEdits(const Origin& origin) {
    Origin rejected = origin;
    rejected.kind = RefKind::Dynamic;
    rejected.reason = DynamicReason::NonLinear;
    return rejected;
}

Origin MakeDynamicOrigin(DynamicReason reason) noexcept {
    Origin origin;
    origin.kind = RefKind::Dynamic;
    origin.reason = reason;
    return origin;
}

Origin TraceScalarLoadFromInst(const Ps4Abi::IrProgram& program, Tracer& tracer,
                               const Ps4Abi::InstInfo& inst, const MemInfo& mem) {
    if (mem.kind == MemKind::Clock) {
        return MakeDynamicOrigin(DynamicReason::Missing);
    }
    if (mem.resource_arg != NoArg) {
        return MakeDynamicOrigin(DynamicReason::Chain);
    }
    const auto args = program.Args(inst);
    const auto arg = [&args](u32 i) { return i < args.size() ? args[i] : NoValue; };
    Origin base = MakeDynamicOrigin(DynamicReason::Missing);
    if (mem.address_arg != NoArg) {
        base = tracer.Trace(arg(mem.address_arg));
    }
    if (base.kind != RefKind::UserData && base.kind != RefKind::Immediate) {
        return base.kind == RefKind::None ? MakeDynamicOrigin(DynamicReason::Missing) : base;
    }
    if (base.kind == RefKind::UserData && base.sampler_edits != 0) {
        return MakeDynamicOrigin(DynamicReason::Offset);
    }
    u32 delta = mem.offset;
    if ((mem.flags & MemFlags::MemImmOffset) == 0) {
        if (mem.offset_arg == NoArg) {
            return MakeDynamicOrigin(DynamicReason::Offset);
        }
        const Origin off_origin = tracer.Trace(arg(mem.offset_arg));
        if (off_origin.kind != RefKind::Immediate) {
            return MakeDynamicOrigin(DynamicReason::Offset);
        }
        delta += u32(off_origin.value);
    }
    if (base.kind == RefKind::UserData) {
        if (base.nested_table) {
            return MakeDynamicOrigin(DynamicReason::Chain);
        }
        if (base.table) {
            u32 addr_val = arg(mem.address_arg);
            const u32 val_count = program.ValueCount();
            for (u32 d = 0; d < 16 && addr_val != NoValue && addr_val < val_count; ++d) {
                const Ps4Abi::ValueInfo ai = program.Value(addr_val);
                if (ai.kind != Ps4Abi::ValueKind::Inst || ai.block == Ps4Abi::NoBlock) {
                    break;
                }
                const Ps4Abi::InstInfo ainst = program.Inst(ai.block, ai.index);
                const auto aargs = program.Args(ainst);
                if ((ainst.op == Ps4Abi::Op::Copy || ainst.op == Ps4Abi::Op::Bitcast) &&
                    !aargs.empty()) {
                    addr_val = aargs[0];
                } else if (ainst.op == Ps4Abi::Op::Make64 && aargs.size() == 2) {
                    const Origin hi = tracer.Trace(aargs[1]);
                    if (hi.kind != RefKind::UserData || !hi.table || hi.nested_table ||
                        hi.root != base.root || hi.offset != base.offset + 4u) {
                        return MakeDynamicOrigin(DynamicReason::Chain);
                    }
                    break;
                } else {
                    break;
                }
            }
            base.nested_table = true;
            base.ptr_offset = base.offset;
            base.offset = delta;
        } else {
            base.offset += delta;
            base.table = true;
        }
    } else if (base.kind == RefKind::Immediate) {
        base.value += delta;
    }
    return base;
}

/// Adds the resource(s) of one machine instruction and reports their slots. A dynamic or
/// explicitly unsupported use has no slot.
void AddDescriptorUse(const Ps4Abi::IrProgram& program, Plan& plan, Tracer& tracer,
                      const Ps4Abi::InstInfo& inst, const MemInfo& mem, u32& slot, u32& sampler_slot,
                      DynamicReason& sampler_reason) {
    slot = NoSlot;
    sampler_slot = NoSlot;
    sampler_reason = DynamicReason::None;
    const bool is_buffer = mem.kind == MemKind::ScalarLoad || mem.kind == MemKind::BufferLoad ||
                           mem.kind == MemKind::BufferStore ||
                           mem.kind == MemKind::BufferAtomic;
    const bool has_descriptor = mem.resource_arg != NoArg;
    if (is_buffer) {
        if (mem.kind == MemKind::ScalarLoad && !has_descriptor) {
            // S_LOAD reads a constant table through a user-data pointer, not a V#.
            // When DCE pruned word 0 (inst.result == NoValue) while higher words of the
            // multi-dword load remain live, trace directly from the instruction's pointer
            // and offset operands instead of reporting a phantom missing dynamic use.
            const Origin origin = inst.result != NoValue
                                      ? tracer.Trace(inst.result)
                                      : TraceScalarLoadFromInst(program, tracer, inst, mem);
            ++plan.constant_uses;
            if (origin.kind == RefKind::Dynamic || origin.kind == RefKind::None ||
                origin.sampler_edits != 0) {
                AddDynamic(plan, ResourceKind::Constant,
                           origin.sampler_edits != 0 ? RejectSamplerEdits(origin) : origin);
            } else {
                slot = SlotOf(plan,
                              AddTraced(plan, ResourceKind::Constant, origin, {}, mem.words,
                                        UsageOf(mem) | UsageRead, mem));
            }
            return;
        }
        bool ok = true;
        std::vector<Origin> dwords;
        const auto args = program.Args(inst);
        const Origin origin = tracer.TraceDwords(args, mem.resource_arg, mem.resource_dwords,
                                                 ok, &dwords);
        if (origin.sampler_edits != 0) {
            ok = false;
        }
        if (!ok) {
            AddDynamic(plan, ResourceKind::Buffer,
                       origin.sampler_edits != 0 ? RejectSamplerEdits(origin) : origin);
        } else {
            slot = SlotOf(plan, AddTraced(plan, ResourceKind::Buffer, origin, dwords,
                                          mem.resource_dwords, UsageOf(mem), mem));
        }
        return;
    }
    // Image and sampler.
    bool ok = true;
    std::vector<Origin> dwords;
    const auto args = program.Args(inst);
    const Origin image =
        tracer.TraceDwords(args, mem.resource_arg, mem.resource_dwords, ok, &dwords);
    if (image.sampler_edits != 0) {
        ok = false;
    }
    if (!ok) {
        AddDynamic(plan, ResourceKind::Image,
                   image.sampler_edits != 0 ? RejectSamplerEdits(image) : image);
    } else {
        slot = SlotOf(plan, AddTraced(plan, ResourceKind::Image, image, dwords,
                                      mem.resource_dwords, UsageOf(mem), mem));
    }
    if (mem.sampler_arg != NoArg) {
        bool sampler_ok = true;
        std::vector<Origin> sampler_dwords;
        const Origin sampler = tracer.TraceDwords(args, mem.sampler_arg,
                                                  mem.sampler_dwords, sampler_ok, &sampler_dwords);
        if (!sampler_ok) {
            sampler_reason = sampler.kind == RefKind::Dynamic ? sampler.reason
                                                              : DynamicReason::Missing;
            AddDynamic(plan, ResourceKind::Sampler, sampler);
        } else {
            // R128/Array describe the T#, not the S#: keeping them in the sampler usage would
            // split one S# into two resources. The T# format fields are likewise not S# state.
            MemInfo sampler_mem = mem;
            sampler_mem.dfmt = 0;
            sampler_mem.nfmt = 0;
            sampler_mem.image_mods = 0;
            sampler_slot = SlotOf(
                plan, AddTraced(plan, ResourceKind::Sampler, sampler, sampler_dwords,
                                mem.sampler_dwords,
                                UsageOf(mem) & ~(UsageR128 | UsageArray), sampler_mem));
            if (sampler_slot != NoSlot && sampler_slot < plan.resources.size()) {
                Resource& smp = plan.resources[sampler_slot];
                if (slot == NoSlot || slot >= 0xFFFEu) {
                    smp.dfmt = 0xFFFFu;
                } else if (smp.dfmt == 0u) {
                    smp.dfmt = u16(slot + 1u);
                } else if (smp.dfmt != u16(slot + 1u)) {
                    smp.dfmt = 0xFFFFu;
                }
            }
        }
    }
}

} // namespace

u64 Plan::Count(ResourceKind kind) const {
    u64 count = 0;
    for (const Resource& resource : resources) {
        if (resource.kind == kind) {
            ++count;
        }
    }
    return count;
}

Plan BuildPlan(const Ps4Abi::IrProgram& program) {
    Plan plan;
    const u32 mem_count = program.MemCount();
    plan.node_slots.assign(mem_count, NoSlot);
    plan.node_sampler_slots.assign(mem_count, NoSlot);
    plan.node_sampler_reasons.assign(mem_count, DynamicReason::None);
    bool has_observable_outputs = false;
    std::vector<u8> group_has_live_result(mem_count, 0);
    const u32 block_count = program.BlockCount();
    for (u32 b = 0; b < block_count; ++b) {
        const Ps4Abi::IrBlockInfo block = program.Block(b);
        for (u32 idx = 0; idx < block.inst_count; ++idx) {
            const Ps4Abi::InstInfo inst = program.Inst(b, idx);
            switch (inst.op) {
            case Ps4Abi::Op::Export:
            case Ps4Abi::Op::BufferStore:
            case Ps4Abi::Op::BufferAtomic:
            case Ps4Abi::Op::ImageStore:
            case Ps4Abi::Op::ImageAtomic:
            case Ps4Abi::Op::SharedStore:
            case Ps4Abi::Op::SharedAtomic:
            case Ps4Abi::Op::DataAppend:
            case Ps4Abi::Op::DataConsume:
            case Ps4Abi::Op::EmitVertex:
            case Ps4Abi::Op::EndPrimitive:
            case Ps4Abi::Op::Demote:
                has_observable_outputs = true;
                break;
            default:
                break;
            }
            if (IsMemoryOp(inst.op) && inst.imm < mem_count && inst.result != NoValue) {
                const MemInfo m = program.Mem(inst.imm);
                const u32 grp = m.group < mem_count ? m.group : inst.imm;
                group_has_live_result[grp] = 1;
            }
        }
    }
    Tracer tracer{program};
    for (u32 b = 0; b < block_count; ++b) {
        const Ps4Abi::IrBlockInfo block = program.Block(b);
        for (u32 idx = 0; idx < block.inst_count; ++idx) {
            const Ps4Abi::InstInfo inst = program.Inst(b, idx);
            if (!IsMemoryOp(inst.op) || inst.imm >= mem_count) {
                continue;
            }
            const MemInfo mem = program.Mem(inst.imm);
            if (mem.word != 0) {
                continue; // the machine instruction is counted once, on its first result word
            }
            const u32 grp = mem.group < mem_count ? mem.group : inst.imm;
            if (has_observable_outputs && group_has_live_result[grp] == 0 &&
                (mem.kind == MemKind::ScalarLoad || mem.kind == MemKind::BufferLoad)) {
                continue; // all result words were pruned by DCE; SPIR-V emits no memory load
            }
            ++plan.memory_instructions;
            if (mem.kind == MemKind::Export) {
                ++plan.export_nodes;
                continue;
            }
            if (mem.kind == MemKind::Interp) {
                ++plan.interp_nodes;
                continue;
            }
            if (mem.kind == MemKind::Clock) {
                ++plan.clock_nodes; // S_MEMTIME reads a counter, not a descriptor
                continue;
            }
            if (mem.kind == MemKind::Swizzle) {
                ++plan.swizzle_nodes; // a lane permutation, not a shared-memory resource
                continue;
            }
            if (mem.kind == MemKind::CacheOp) {
                ++plan.cache_nodes;
                continue;
            }
            if (mem.space == MemSpace::Shared || mem.space == MemSpace::Gds ||
                mem.kind == MemKind::DataAppend || mem.kind == MemKind::DataConsume) {
                // Append/consume are GDS counters even if the encoding's GDS bit is clear.
                const bool gds = mem.space == MemSpace::Gds ||
                                 mem.kind == MemKind::DataAppend ||
                                 mem.kind == MemKind::DataConsume;
                plan.node_slots[inst.imm] =
                    AddShared(plan, gds ? ResourceKind::Gds : ResourceKind::Shared, mem);
                continue;
            }
            AddDescriptorUse(program, plan, tracer, inst, mem, plan.node_slots[inst.imm],
                             plan.node_sampler_slots[inst.imm],
                             plan.node_sampler_reasons[inst.imm]);
        }
    }
    for (u32 i = 0; i < plan.node_slots.size(); ++i) {
        // Result words after the first are not traced again; they borrow the descriptor slot of
        // the instruction's first node (MemInfo::group).
        if (i >= mem_count) {
            break;
        }
        const MemInfo mem = program.Mem(i);
        if (mem.word == 0 || mem.group >= mem_count || mem.group == i) {
            continue;
        }
        if (plan.node_slots[i] == NoSlot) {
            plan.node_slots[i] = plan.node_slots[mem.group];
        }
        if (plan.node_sampler_slots[i] == NoSlot) {
            plan.node_sampler_slots[i] = plan.node_sampler_slots[mem.group];
        }
        if (plan.node_sampler_reasons[i] == DynamicReason::None) {
            plan.node_sampler_reasons[i] = plan.node_sampler_reasons[mem.group];
        }
    }
    for (u32 i = 0; i < plan.resources.size(); ++i) {
        plan.resources[i].slot = i;
    }
    return plan;
}

} // namespace GcnV2::Plan
