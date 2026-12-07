"""Emit integer witnesses and Lean proofs for the outer and binary W24 rows."""
import importlib.util
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPLAY = "NightstreamFPrime.Spec.Compression.Akita.Replay"
RING = "ProtogaLattice.Akita.Fresh24.SeedCommit"
Q = 2**64 - 59
LIMB = 2**96
OPTIONS = ["set_option maxRecDepth 12000", "set_option maxHeartbeats 6000000"]
MODULE = importlib.util.spec_from_file_location("inner_matrix", HERE.parent / "inner" / "generate.py")
inner = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(inner)


def write(out, name, imports, namespace, lines):
    text = [*("import " + module for module in imports), *OPTIONS, "namespace " + namespace,
            *lines, "end " + namespace]
    (out / (name + ".lean")).write_text("\n".join(text) + "\n")


def fields(values):
    return "#[" + ",".join(f"⟨{word}⟩" for word in values) + "]"


def reduce_product(positive, negative, degree):
    def digit(value, i):
        return (value >> (96 * i)) % LIMB

    return [(digit(positive, i) - digit(negative, i)
             - digit(positive, i + degree) + digit(negative, i + degree)) % Q
            for i in range(degree)]


def outer(out, words, images):
    cumulative = [[0] * 128]
    for group in range(8):
        positive = negative = 0
        for col in range(group * 512, (group + 1) * 512):
            key = inner.pack(words[128 * col:128 * (col + 1)])
            start = (col // 16 % 4) * 128
            image = images[col // 64][start:start + 128]
            digits = []
            for word in image:
                signed = word if word <= 0x7777777777777777 else word - Q
                digits.append(((signed + 0x8888888888888888) >> (4 * (col % 16))) % 16 - 8)
            positive += key * inner.pack(max(0, value) for value in digits)
            negative += key * inner.pack(max(0, -value) for value in digits)
        name = f"NativeOuter{group}"
        write(out, name, ["NibbleCalc"], name, [
            "open Nibble32", "set_option exponentiation.threshold 16000",
            f"def pos : Nat := {positive:#x}", f"def neg : Nat := {negative:#x}",
            f"theorem posChecked : dotTotal {512*group} false 512 = pos := rfl",
            f"theorem negChecked : dotTotal {512*group} true 512 = neg := rfl"])
        image = reduce_product(positive, negative, 128)
        cumulative.append([(a+b) % Q for a,b in zip(cumulative[-1], image, strict=True)])
        write(out, f"AddOuter{group}", [name,"BinaryGeneral","Cumulative"], "OuterRows", [
            f"open {REPLAY}", f"theorem add{group} : Poly.add 128 acc{group} "
            f"(BinaryReceipt.reduced 128 {name}.pos {name}.neg) = acc{group+1} := by decide +kernel"])
    write(out, "Cumulative", ["BinaryData"], "OuterRows", [
        f"open {REPLAY}", *(f"def acc{i} : Array Fq := {fields(row)}"
                            for i,row in enumerate(cumulative[:-1])), "abbrev acc8 := BinaryReceipt.outer"])
    lines = [f"open {REPLAY}", "theorem sum0 : Poly.sum 128 piece 0 = acc0 := by decide +kernel"]
    for g in range(8):
        lines.extend([f"theorem sum{g+1} : Poly.sum 128 piece {g+1} = acc{g+1} := by",
                      f"  change Poly.add 128 (Poly.sum 128 piece {g}) (piece {g}) = _",
                      f"  rw [sum{g}, pieceEq {g} (by decide) _ _ NativeOuter{g}.posChecked NativeOuter{g}.negChecked, add{g}]"])
    write(out,"OuterChecked",["OuterRows",*(f"AddOuter{g}" for g in range(8))],"OuterRows",lines)
    return cumulative[-1]


def binary(out, words, image, degree, before, after):
    products = []
    for col in range(128):
        start = col * degree
        bits = [((-image[address % len(image)]) % Q >> (address // len(image))) & 1
                for address in range(start, start+degree)]
        products.append(inner.pack(words[start:start+degree]) * inner.pack(bits))

    def module(start, size):
        return f"B{degree}N{start}" if size == 4 else f"B{degree}Join{start}_{size}"

    for size in (4, 8, 16, 32, 64, 128):
        for start in range(0, 128, size):
            total = sum(products[start:start+size])
            theorem = f"theorem h{degree}_{start}_{size} : FinalRows.portion f{degree} {start} {size} = {total:#x} :="
            if size == 4:
                write(out,module(start,size),["BinaryData"],"BinaryReceipt",[theorem+" by decide +kernel"])
            else:
                half = size//2
                mid = start+half
                left = sum(products[start:mid])
                proof = (f"  FinalRows.joinValue f{degree} {start} {half} {half} {left:#x} {total-left:#x} {total:#x} "
                         f"h{degree}_{start}_{half} h{degree}_{mid}_{half} rfl")
                write(out,module(start,size),[module(start,half),module(mid,half),"Merge"],"BinaryReceipt",[theorem,proof])
    neg = sum(products)
    write(out,f"Reduce{degree}",["BinaryGeneral"],"BinaryReceipt",[
        f"open {REPLAY}",f"theorem reduced{degree} : Poly.add {degree} (Poly.zero {degree}) "
        f"(reduced {degree} 0 {neg:#x}) = {after} := by decide +kernel"])
    write(out,f"BinaryRow{degree}",[module(0,128),f"Reduce{degree}"],"BinaryReceipt",[
        f"open {REPLAY} {RING} FinalRows", "attribute [local irreducible] portion term MatrixWords.source final outer middle",
        f"theorem row{degree} (matrix : Array Fq) (inputs : ∀ i < 128*{degree}, Poly.get matrix i = access MatrixWords.source i) :",
        f"    afterBinary {2*degree} {degree} matrix {before} = {after} := by",
        f"  have neg := (product matrix MatrixWords.source {degree} 128 (fun c j => "
        f"(-bin {2*degree} {degree} {before} c j).toNat) inputs).trans h{degree}_0_128",
        f"  exact (binary {2*degree} {degree} matrix {before} {neg:#x} neg).trans reduced{degree}"])
    return reduce_product(0, neg, degree)


def generate(out):
    out.mkdir(parents=True,exist_ok=True)
    for source in HERE.glob("*.lean"):
        shutil.copyfile(source, out/source.name)
    template = (HERE/"NibbleCalc.lean.in").read_text()
    (out/"NibbleCalc.lean").write_text(template.replace("@ONES@",hex(inner.pack([1]*128))))
    words = list(inner.setup_pages())
    images = [row for _, _, _, row in inner.inner_rows(inner.packed_setup(words))]
    top = outer(out, words, images)
    middle = binary(out, words, top, 64, "outer", "middle")
    result = binary(out, words, middle, 32, "middle", "final")
    lines = [f"open {REPLAY} FinalRows", *(f"def {name} : Array Fq := {fields(row)}"
             for name,row in [("outer",top),("middle",middle),("final",result)])]
    for degree,name in [(64,"outer"),(32,"middle")]:
        lines.append(f"def f{degree} : Nat → Nat := term {degree} (access MatrixWords.source) "
                     f"(fun c j => (-(bin {degree*2} {degree} {name} c j)).toNat)")
    write(out,"BinaryData",["FinalLemmas","MatrixWords"],"BinaryReceipt",lines)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
