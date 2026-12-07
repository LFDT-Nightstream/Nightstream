from pathlib import Path
import re
import sys


ir = Path(sys.argv[1]).read_text()


def body(name):
    pattern = rf"^define [^\n]*@{name}\([^\n]+?\{{\n(.*?)^\}}"
    lines = re.search(pattern, ir, flags=re.M | re.S)[1].splitlines()
    blocks = {}
    for l in lines:
        l = l.split(";")[0].split(", !")[0].strip()
        if not l:
            continue
        if l.endswith(":"):
            current = l[:-1]
            blocks[current] = []
        else:
            blocks[current].append(l)
    return blocks


def ptr(name, delta=0):
    return ("p", name, delta)


def add(x, i):
    return ptr(x[1], x[2] + i)


zero = ptr("null")
unknown = ("undefined",)


def run(name, ext):
    blocks = body(name)
    exits = []

    def go(block, previous, env, memory, guards):
        def v(s):
            if s.startswith("%"):
                return env[s]
            if s == "null":
                return zero
            if s in ("poison", "undef"):
                return unknown
            return int(s)

        def rd(address):
            if address in memory:
                return memory[address]
            if address[1] == "wire":
                return ("word", address[2])
            raise ValueError(address)

        for inst in blocks[block]:
            dst, sep, op = inst.partition(" = ")
            if not sep:
                op = inst
            if m := re.fullmatch(
                r"getelementptr inbounds nuw i8, ptr (%\S+), i64 (\d+)", op
            ):
                value = add(v(m[1]), int(m[2]))
            elif m := re.fullmatch(r"load (ptr|i64), ptr (%\S+), align (?:1|8)", op):
                value = rd(v(m[2]))
            elif m := re.fullmatch(r"store (ptr|i64) (\S+), ptr (%\S+), align 8", op):
                memory[v(m[3])] = v(m[2])
                continue
            elif m := re.fullmatch(r"alloca \[\d+ x i8\], align 8", op):
                value = ptr("stack" + dst)
            elif "call void @llvm.lifetime." in op:
                continue
            elif "call fastcc void " in op and "RawVecInner" in op:
                assert "finish_grow" in op and "i64 noundef 2)" in op
                dest = v(re.search(r"dereferenceable\(24\) (%[^, ]+),", op)[1])
                memory[dest] = ("allocation_failed",)
                memory[add(dest, 8)] = ptr("heap")
                continue
            elif "call void @free(" in op:
                continue
            elif m := re.fullmatch(r"add nsw i64 (%\S+), (-\d+)", op):
                value = ("sub", v(m[1]), -int(m[2]))
            elif m := re.fullmatch(
                r"(zext|trunc nuw) i(?:1|64) (%\S+) to i(?:1|64)", op
            ):
                value = v(m[2])
            elif m := re.fullmatch(r"icmp (eq|ult|ugt) (i64|ptr) (\S+), (\S+)", op):
                a, b = v(m[3]), v(m[4])
                value = (m[1], a, b % (2**64) if type(b) is int else b)
                if m[2] == "ptr":
                    assert b == zero and a[0] == "p"
                    value = int(a == b)
            elif m := re.fullmatch(r"phi i64 (.*)", op):
                pairs = {
                    branch: arg
                    for arg, branch in re.findall(r"\[ (\S+), %(\S+) \]", m[1])
                }
                value = v(pairs[previous])
            elif m := re.fullmatch(
                r"insertvalue \{ i64, i64 \} (\S+), i64 (\S+), ([01])", op
            ):
                base = v(m[1])
                base = [None, None] if base == unknown else list(base)
                base[int(m[3])] = v(m[2])
                value = tuple(base)
            elif m := re.fullmatch(r"br label %(\S+)", op):
                return go(m[1], block, env, memory, guards)
            elif m := re.fullmatch(r"br i1 (%\S+), label %(\S+), label %(\S+)", op):
                value = v(m[1])
                for branch, truth in [(m[2], True), (m[3], False)]:
                    if type(value) is int:
                        if bool(value) != truth:
                            continue
                        nextguards = guards.copy()
                    else:
                        nextguards = guards + [(truth, value)]
                    go(branch, block, env.copy(), memory.copy(), nextguards)
                return
            elif m := re.fullmatch(r"ret (?:void|\{ i64, i64 \} (%\S+))", op):
                if ext:
                    if memory[ptr("out")] != 0:
                        return
                    values = (rd(ptr("out", 8)), rd(ptr("out", 16)))
                else:
                    tag, val = v(m[1])
                    values = (val,)
                    if type(tag) is int:
                        if not tag:
                            return
                    else:
                        guards = guards + [(True, tag)]
                exits.append((guards, values, rd(ptr("reader")), rd(ptr("reader", 8))))
                return
            else:
                raise ValueError((name, op))
            env[dst] = value
        raise ValueError("unterminated")

    for poisoned in [False, True]:
        g = [(not poisoned, ("healthy",))]
        go(
            next(iter(blocks)),
            None,
            {"%_0": ptr("out"), "%reader": ptr("reader"), "%r": ptr("reader")},
            {
                ptr("reader"): zero if poisoned else ptr("wire"),
                ptr("reader", 8): ("remaining",),
            },
            g,
        )
    return exits


name = re.search(
    r"^define internal[^\n]*@(\w*ExtensionAtom\w*FromNarg9from_narg\w*)\(", ir, re.M
)[1]

if len(sys.argv) > 2:
    out = [
        "import NightstreamFPrime.Spec.Compression.Akita.Replay.Transcript",
        "namespace W24.NativeWire",
        "open NightstreamFPrime.Spec.Compression.Akita.Replay",
    ]

    def operand(x):
        if type(x) is int:
            return str(x)
        if x == ("remaining",):
            return "remaining"
        if x == ("healthy",):
            return "healthy"
        if x == ("allocation_failed",):
            return "allocationFailed"
        if x[0] == "word":
            return f"(Wire.word proof (offset + {x[1]})).toNat"
        if x[0] == "sub":
            return f"({operand(x[1])} - {x[2]})"
        if x[0] in ("ult", "ugt"):
            op = "<" if x[0] == "ult" else ">"
            return f"({operand(x[1])} {op} {operand(x[2])})"
        raise ValueError(x)

    for decl, ext in [("fieldRead", False), ("extRead", True)]:
        (entry,) = run(name if ext else "field_atom", ext)
        conditions, items, ptrend, rem = entry
        args = "(healthy allocationFailed : Bool)" if ext else "(healthy : Bool)"
        valtype = "Ext" if ext else "Fq"
        out.append(
            f"def {decl} (proof : ByteArray) (offset remaining : Nat) {args} : Option ({valtype} × Nat × Nat) :="
        )
        guards = [("" if pos else "¬ ") + operand(x) for pos, x in conditions]
        fields = [
            "⟨Wire.word proof (offset + %s)⟩" % x[1] for x in items if x[0] == "word"
        ]
        assert len(fields) == len(items)
        outval = "⟨" + ", ".join(fields) + "⟩" if ext else fields[0]
        assert ptrend[:2] == ("p", "wire")
        out += [
            "  if " + " ∧ ".join(guards) + " then",
            f"    some ({outval}, offset + {ptrend[2]}, {operand(rem)})",
            "  else none",
            "",
        ]
    (base,) = body("field_encode").values()
    (extension,) = body("ext_encode").values()
    assert base == ["store i64 %value, ptr %output, align 1", "ret void"]
    copy = "tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 1 dereferenceable(16) %output, ptr noundef nonnull align 8 dereferenceable(16) %value, i64 16, i1 false)"
    assert extension == [copy, "ret void"]
    out += [
        "def fieldBytes (x : Fq) := le64 x.word.toNat",
        "def extensionBytes (x : Ext) := le64 x.c0.word.toNat ++ le64 x.c1.word.toNat",
    ]
    out += ["end W24.NativeWire"]
    Path(sys.argv[2]).write_text("\n".join(out) + "\n")
