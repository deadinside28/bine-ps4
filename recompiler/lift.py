#!/usr/bin/env python3
"""Small, conservative AOT proof: pure integer leaf routines to LLVM SSA.

This is NOT a whole-game lifter. Every accepted routine has six integer input
registers, a fully defined RAX result, no memory/calls/branches, and a checked
optional frame prologue. Unsupported semantics fail closed with a reason.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from image import ROOT

INPUTS = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
VOLATILE = set(INPUTS) | {"rax", "r10", "r11"}
ALIASES = {}
for full, dword, word, byte, high in (
        ("rax", "eax", "ax", "al", "ah"), ("rcx", "ecx", "cx", "cl", "ch"),
        ("rdx", "edx", "dx", "dl", "dh"), ("rbx", "ebx", "bx", "bl", "bh"),
        ("rsi", "esi", "si", "sil", None), ("rdi", "edi", "di", "dil", None),
        ("rbp", "ebp", "bp", "bpl", None), ("rsp", "esp", "sp", "spl", None)):
    for name, bits, shift in ((full, 64, 0), (dword, 32, 0), (word, 16, 0), (byte, 8, 0), (high, 8, 8)):
        if name:
            ALIASES[name] = (full, bits, shift)
for number in range(8, 16):
    for suffix, bits in (("", 64), ("d", 32), ("w", 16), ("b", 8)):
        ALIASES[f"r{number}{suffix}"] = (f"r{number}", bits, 0)


class Unsupported(ValueError):
    pass


class Lifter:
    def __init__(self, function):
        self.function = function
        self.registers = {name: f"%arg{i}" for i, name in enumerate(INPUTS)}
        self.flags = {}
        self.lines, self.serial = [], 0
        self.operations = Counter()

    def emit(self, expression):
        self.serial += 1
        value = f"%v{self.serial}"
        self.lines.append(f"  {value} = {expression}")
        return value

    def binary(self, operation, width, a, b):
        return self.emit(f"{operation} i{width} {a}, {b}")

    def compare(self, condition, width, a, b):
        return self.emit(f"icmp {condition} i{width} {a}, {b}")

    def cast(self, value, old, new, signed=False):
        if old == new:
            return value
        operation = "trunc" if old > new else "sext" if signed else "zext"
        return self.emit(f"{operation} i{old} {value} to i{new}")

    def read_register(self, name):
        if name not in ALIASES:
            raise Unsupported("non-integer register")
        full, width, shift = ALIASES[name]
        if full not in self.registers:
            raise Unsupported(f"undefined input register {full}")
        value = self.registers[full]
        if shift:
            value = self.binary("lshr", 64, value, str(shift))
        return self.cast(value, 64, width), width

    def read(self, operand, width):
        if operand["type"] == "imm" and not operand["relative"]:
            return str(operand["value"] % (1 << width))
        if operand["type"] == "reg":
            value, actual = self.read_register(operand["reg"])
            return self.cast(value, actual, width)
        raise Unsupported("memory/relative operand")

    def write(self, operand, value):
        if operand["type"] != "reg" or operand["reg"] not in ALIASES:
            raise Unsupported("non-integer destination")
        full, width, shift = ALIASES[operand["reg"]]
        if full not in VOLATILE:
            raise Unsupported("callee-saved/stack destination")
        if width >= 32:
            self.registers[full] = self.cast(value, width, 64)
        else:
            if full not in self.registers:
                raise Unsupported("partial write of undefined register")
            mask = ((1 << 64) - 1) ^ (((1 << width) - 1) << shift)
            old = self.binary("and", 64, self.registers[full], str(mask))
            extended = self.cast(value, width, 64)
            if shift:
                extended = self.binary("shl", 64, extended, str(shift))
            self.registers[full] = self.binary("or", 64, old, extended)

    def result_flags(self, result, width, carry, overflow):
        self.flags = {"zf": self.compare("eq", width, result, "0"),
                      "sf": self.compare("slt", width, result, "0"),
                      "cf": carry, "of": overflow}
        low = self.cast(result, width, 8)
        count = self.emit(f"call i8 @llvm.ctpop.i8(i8 {low})")
        parity = self.binary("and", 8, count, "1")
        self.flags["pf"] = self.compare("eq", 8, parity, "0")

    def arithmetic_flags(self, operation, a, b, result, width):
        carry = self.compare("ult", width, a if operation == "sub" else result, b if operation == "sub" else a)
        ab = self.binary("xor", width, a, b)
        ar = self.binary("xor", width, a, result)
        if operation == "add":
            ab = self.binary("xor", width, ab, str((1 << width) - 1))
        overflow_bits = self.binary("and", width, ab, ar)
        overflow = self.compare("slt", width, overflow_bits, "0")
        self.result_flags(result, width, carry, overflow)

    def condition(self, suffix):
        def flag(name):
            if name not in self.flags:
                raise Unsupported(f"undefined flag {name}")
            return self.flags[name]

        def inv(value):
            return self.binary("xor", 1, value, "true")

        if suffix in ("z", "e"):
            return flag("zf")
        if suffix in ("nz", "ne"):
            return inv(flag("zf"))
        if suffix in ("b", "c", "nae"):
            return flag("cf")
        if suffix in ("nb", "nc", "ae"):
            return inv(flag("cf"))
        if suffix in ("be", "na"):
            return self.binary("or", 1, flag("cf"), flag("zf"))
        if suffix in ("nbe", "a"):
            return inv(self.binary("or", 1, flag("cf"), flag("zf")))
        if suffix in ("l", "nge", "nl", "ge", "le", "ng", "nle", "g"):
            less = self.binary("xor", 1, flag("sf"), flag("of"))
            if suffix in ("l", "nge"):
                return less
            if suffix in ("nl", "ge"):
                return inv(less)
            le = self.binary("or", 1, less, flag("zf"))
            return le if suffix in ("le", "ng") else inv(le)
        if suffix in ("s", "ns", "o", "no", "p", "np", "pe", "po"):
            key = "sf" if suffix in ("s", "ns") else "of" if suffix in ("o", "no") else "pf"
            value = flag(key)
            return inv(value) if suffix in ("ns", "no", "np", "po") else value
        raise Unsupported(f"unsupported condition {suffix}")

    def lift(self):
        instructions = self.function["instructions"][:]
        if len(instructions) >= 4 and instructions[0]["mnemonic"] == "push" and instructions[1]["mnemonic"] == "mov":
            prologue = [op.get("reg") for x in instructions[:2] for op in x["operands"]]
            if prologue == ["rbp", "rbp", "rsp"] and instructions[-2]["mnemonic"] == "pop" and instructions[-2]["operands"][0].get("reg") == "rbp":
                instructions = instructions[2:-2] + instructions[-1:]
        for position, ins in enumerate(instructions):
            m, operands = ins["mnemonic"], ins["operands"]
            self.operations[m] += 1
            if ins["attributes"] & ((1 << 27) | (1 << 28) | (1 << 29) | (1 << 30)):
                raise Unsupported("lock/repeat prefix")
            if m == "ret":
                if position != len(instructions) - 1 or operands:
                    raise Unsupported("multiple/nonstandard return")
                if "rax" not in self.registers:
                    raise Unsupported("undefined return register")
                self.lines.append(f'  ret i64 {self.registers["rax"]}')
                break
            if m == "nop":
                continue
            if not operands:
                raise Unsupported(f"unsupported instruction {m}")
            dst = operands[0]
            width = dst["size"]
            if dst["type"] != "reg" or dst["reg"] not in ALIASES:
                raise Unsupported("non-integer destination")
            if m == "mov":
                self.write(dst, self.read(operands[1], width))
            elif m in ("movzx", "movsx", "movsxd"):
                source_width = operands[1]["size"]
                result = self.cast(self.read(operands[1], source_width), source_width, width, m != "movzx")
                self.write(dst, result)
            elif m == "lea":
                mem = operands[1]
                if mem["type"] != "mem" or mem["base"] == "rip" or mem["segment"] not in ("ds", "ss"):
                    raise Unsupported("nonlocal LEA")
                address_width = ins.get("address_width", 64)
                value = str(mem["disp"] % (1 << address_width))
                for key, scale in (("base", 1), ("index", mem["scale"])):
                    if mem[key] != "none":
                        part, actual = self.read_register(mem[key])
                        part = self.cast(part, actual, address_width)
                        if scale != 1:
                            part = self.binary("mul", address_width, part, str(scale))
                        value = self.binary("add", address_width, value, part)
                self.write(dst, self.cast(value, address_width, width))
            elif m.startswith("set"):
                self.write(dst, self.cast(self.condition(m[3:]), 1, width))
            elif m.startswith("cmov"):
                condition = self.condition(m[4:])
                old, new = self.read(dst, width), self.read(operands[1], width)
                self.write(dst, self.emit(f"select i1 {condition}, i{width} {new}, i{width} {old}"))
            elif m in ("xor", "and", "or", "test"):
                if m == "xor" and operands[0] == operands[1]:
                    result = "0"
                elif m == "xor" and operands[1].get("reg") == dst["reg"]:
                    result = "0"
                else:
                    operation = "and" if m == "test" else m
                    result = self.binary(operation, width, self.read(dst, width), self.read(operands[1], width))
                self.result_flags(result, width, "false", "false")
                if m != "test":
                    self.write(dst, result)
            elif m in ("add", "sub", "cmp", "neg", "inc", "dec"):
                operation = "sub" if m in ("sub", "cmp", "neg", "dec") else "add"
                a = "0" if m == "neg" else self.read(dst, width)
                b = self.read(dst, width) if m == "neg" else "1" if m in ("inc", "dec") else self.read(operands[1], width)
                previous_carry = self.flags.get("cf")
                result = self.binary(operation, width, a, b)
                self.arithmetic_flags(operation, a, b, result, width)
                if m in ("inc", "dec"):
                    if previous_carry is None:
                        self.flags.pop("cf")
                    else:
                        self.flags["cf"] = previous_carry
                if m != "cmp":
                    self.write(dst, result)
            elif m == "not":
                self.write(dst, self.binary("xor", width, self.read(dst, width), str((1 << width) - 1)))
            elif m in ("shl", "shr", "sar"):
                if width not in (32, 64):
                    raise Unsupported("narrow shift")
                count = self.binary("and", width, self.read(operands[1], width), str(width - 1))
                operation = {"shl": "shl", "shr": "lshr", "sar": "ashr"}[m]
                self.write(dst, self.binary(operation, width, self.read(dst, width), count))
                # Zero-count preserves flags; other counts have count-dependent flags.
                # Reject consumers until an instruction defines fresh flags.
                self.flags = {}
            elif m == "imul" and len(operands) in (2, 3):
                a = self.read(dst if len(operands) == 2 else operands[1], width)
                b = self.read(operands[-1], width)
                result = self.binary("mul", width, a, b)
                self.write(dst, result)
                wide_a, wide_b = self.cast(a, width, width * 2, True), self.cast(b, width, width * 2, True)
                wide = self.binary("mul", width * 2, wide_a, wide_b)
                overflow = self.compare("ne", width * 2, wide, self.cast(result, width, width * 2, True))
                self.flags = {"cf": overflow, "of": overflow}
            else:
                raise Unsupported(f"unsupported instruction {m}")
        else:
            raise Unsupported("missing return")
        args = ", ".join(f"i64 %arg{i}" for i in range(6))
        name = f'bb_fn_{self.function["address"]:x}'
        return f"define i64 @{name}({args}) {{\nentry:\n" + "\n".join(self.lines) + "\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out/recompiler")
    parser.add_argument("--limit", type=int, default=256)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    accepted, rejections = [], Counter()
    with (args.out / "candidates.jsonl").open() as stream:
        for line in stream:
            function = json.loads(line)
            lifter = Lifter(function)
            try:
                ir = lifter.lift()
            except Unsupported as error:
                rejections[str(error)] += 1
                continue
            accepted.append((function, ir, dict(lifter.operations)))
    accepted.sort(key=lambda item: (-len(item[0]["instructions"]), item[0]["address"]))
    # Retain a varied corpus instead of hundreds of identical compiler stubs.
    selected, shapes = [], Counter()
    for item in accepted:
        shape = tuple(x["mnemonic"] for x in item[0]["instructions"])
        if shapes[shape] >= 4:
            continue
        shapes[shape] += 1
        selected.append(item)
        if len(selected) >= args.limit:
            break
    (args.out / "leaves.ll").write_text(
        "; Generated offline from the user's own executable. No interpreter/JIT.\n"
        "declare i8 @llvm.ctpop.i8(i8)\n\n" + "\n".join(item[1] for item in selected))
    inventory = json.loads((args.out / "inventory.json").read_text())
    manifest = dict(source_sha256=inventory["source_sha256"],
                    eligible=len(accepted), selected=len(selected), rejected=dict(rejections),
                    abi="six raw integer inputs in RDI,RSI,RDX,RCX,R8,R9; result in RAX",
                    scope="register-only straight-line integer leaves; not a game executable",
                    functions=[dict(address=f["address"], size=f["size"], symbol=f'bb_fn_{f["address"]:x}',
                                    operations=operations) for f, _, operations in selected])
    (args.out / "lift.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("eligible", "selected", "rejected")}, indent=2))


if __name__ == "__main__":
    main()
