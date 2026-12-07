"""Recognize the two cursor loops and their Vec accumulator in pinned rustc's LLVM output."""
import argparse
import re
from pathlib import Path


def blocks(ir):
    if not re.search(r'target datalayout = "e-', ir):
        raise ValueError("Word loads require a little-endian target")
    function = re.search(r'^define void @decode\([^\n]+\{\n(.+?)^\}', ir, re.M | re.S)[1]
    return read_blocks(function)


def read_blocks(function):
    result = {}
    name = ""
    for line in function.splitlines():
        line = line.partition(";")[0].strip()
        line = re.sub(r"Cs[0-9a-zA-Z]+_", "Cs_", line)
        line = re.sub(r"_R[\w.]*?11decode_pool[\w.]*?10draw_width\.exit", "decode.exit", line)
        line = re.sub(r"_R[\w.]*?9drop_glue[\w.]*?10draw_width\.exit17.i", "drop.exit", line)
        line = re.sub(r"_R[\w.]*?10pool_bytes[\w.]*?10draw_width\.exit.i", "width.exit", line)
        line = re.sub(r"_R[\w.]*?8allocate\.exit\.i\.i", "alloc.exit", line)
        if not line:
            continue
        if line.endswith(":"):
            name = line[:-1]
            if name in result:
                raise ValueError(f"Duplicate decoder block {name}")
            result[name] = []
            continue
        line = re.sub(r", ![\w.]+ !\d+.*", "", line)
        if "llvm.experimental.noalias.scope.decl" in line or "llvm.lifetime." in line:
            continue
        result[name].append(line)
    return result


def project(ir, shape):
    b = blocks(ir)
    modulus = []
    for block, word, test in [("bb3.us.i.i", "%18", "%_15.i.i.i.i.us.i.i"),
                              ("bb3.us.i.1.i", "%19", "%_15.i.i.i.i.us.i.1.i")]:
        line, = (x for x in b[block] if x.startswith(test + " = "))
        compare = re.fullmatch(rf"{re.escape(test)} = icmp ult i64 {word}, (-?\d+)", line)
        if not compare:
            raise ValueError(f"Unrecognized predicate in {block}")
        modulus.append(int(compare[1]) % (1 << 64))
        b[block][b[block].index(line)] = f"{test} = icmp ult i64 {word}, $threshold"
    stores = []
    for offset in ["%end.i.i", "%_33.sroa.4.0.end.i.sroa_idx.i"]:
        line, = (x for x in b["bb51.i"] if x.startswith("store i64 ") and f", ptr {offset}," in x)
        reg = re.fullmatch(r"store i64 (%18|%19), ptr .+, align 8", line)[1]
        stores.append({"%18":"first","%19":"⟨w⟩"}[reg])
        b["bb51.i"][b["bb51.i"].index(line)] = line.replace(" " + reg + ",", " $coord,")
    for name, expected in read_blocks(shape).items():
        actual = b.get(name)
        if actual != expected:
            raise ValueError(f"Unexpected decoder instructions in {name}\n{actual}\n{expected}")
    return modulus, stores


def write_loop(modulus, stores):
    left, right = modulus
    x, y = stores
    return f"""def wordLoop : List UInt64 → Nat → Option Fq → Option (List Ext)
  | [], _, _ => none
  | w :: ws, n, none =>
    if w < {left} then wordLoop ws n (some ⟨w⟩) else wordLoop ws n none
  | w :: ws, n, some first =>
    if w < {right} then
      let pair : Ext := ⟨{x}, {y}⟩
      match n with
      | 0 => some [pair]
      | k+1 => (wordLoop ws k none).map (pair :: ·)
    else wordLoop ws n (some first)"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ir", type=Path)
    parser.add_argument("lean", type=Path)
    args = parser.parse_args()
    ir = args.ir.read_text()
    shape = Path(__file__).with_name("decoder.llshape").read_text()
    lean = args.lean.read_text()
    expected = write_loop(*project(ir, shape))
    actual = "def wordLoop :" + lean.split("def wordLoop :", 1)[1].split("\n\n", 1)[0]
    if expected != actual:
        raise SystemExit("The native decoder loop differs from wordLoop in Lean")
    for changed in [ir.replace("store i64 %18, ptr %end.i.i", "store i64 %19, ptr %end.i.i"),
                    ir.replace("icmp ult i64 %19, -59","icmp ult i64 %19, -58")]:
        if expected == write_loop(*project(changed, shape)):
            raise SystemExit("Altered native decoder was accepted")
    changed = ir.replace("label %bb1.us.i.1.i.preheader, label %bb1.us.i.i", "label %bb1.us.i.i, label %bb1.us.i.1.i.preheader")
    try:
        project(changed, shape)
    except ValueError:
        pass
    else:
        raise SystemExit("Reversed native rejection branch was accepted")
    print("Matched both native word scans, pair assembly, loop termination, and both result exits")
