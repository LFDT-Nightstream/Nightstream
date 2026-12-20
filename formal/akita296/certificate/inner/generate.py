"""Generate the W24 setup columns and witnesses for the Lean inner-matrix proof."""

import hashlib
import shutil
import struct
import sys
from pathlib import Path

FIELD = 2**64 - 59
BASE = 2**96
DEGREE = 512
ONES = (BASE**DEGREE - 1) // (BASE - 1)
BIAS = 0x8080808080808080


def u64(value):
    return value.to_bytes(8, "little")


def header_field(label, value):
    key = label.encode("ascii")
    return u64(len(key)) + key + u64(len(value)) + value


def setup_pages():
    parts = (
        ("domain", b"akita/commitment/public-field-stream"),
        ("derivation", b"shake256-paged-v1"),
        ("page_field_elements", u64(4096)),
        ("seed", u64(0xDEADBEEFCAFEBABE) + bytes(24)),
        ("field", FIELD.to_bytes(32, "big")),
    )
    prefix = b"".join(header_field(k, v) for k, v in parts)
    for page in range(256):
        header = prefix + header_field("page", u64(page))
        raw = hashlib.shake_256(header).digest(8 * (4096 + 64))
        words = [w for (w,) in struct.iter_unpack("<Q", raw) if w < FIELD][:4096]
        if len(words) != 4096:
            raise ValueError(f"Insufficient canonical words on page {page}")
        yield from words


def pack(words):
    return int.from_bytes(b"".join(w.to_bytes(12, "little") for w in words), "little")


def write(output, module, lines):
    (output / (module + ".lean")).write_text("\n".join(lines) + "\n")


def signed_digit(word, digit):
    biased = word + BIAS * ONES
    wrapped = biased & ((2**64 - 1) * ONES)
    carry = (biased >> 64) & ONES
    corrected = wrapped + 59 * carry
    byte = (corrected >> (8 * digit)) & (255 * ONES)
    positive = byte & (127 * ((byte >> 7) & ONES))
    return positive, 128 * ONES + positive - byte


def export_words(output, cols):
    for block in range(32):
        indices = range(block * 64, block * 64 + 64)
        write(
            output,
            f"Words{block:02}",
            [
                "",
                f"namespace Pg{block}",
                *(f"def col{i} : Nat := 0x{cols[i]:x}" for i in indices),
                "def cols : Array Nat := #[" + ",".join(f"col{i}" for i in indices) + "]",
                f"end Pg{block}",
            ],
        )


def export_group(output, block, rank, group, positive, negative):
    index = block * 2 + rank
    name = f"Dot{index:02}g{group}"
    write(
        output,
        name,
        [
            "import InnerCalc",
            "open NightstreamFPrime.Spec.Compression.Akita.Replay",
            "set_option maxRecDepth 8000",
            "set_option maxHeartbeats 15000000",
            "set_option exponentiation.threshold 1600",
            "namespace Inner32",
            "namespace " + name,
            f"def pos : Nat := 0x{positive:x}",
            f"def neg : Nat := 0x{negative:x}",
            f"theorem pos_ok : sumProduct {block} {rank} {group} false 128 = pos := rfl",
            f"theorem neg_ok : sumProduct {block} {rank} {group} true 128 = neg := rfl",
            "end " + name,
            "end Inner32",
        ],
    )


def reduce_group(pos, neg):
    mask = BASE - 1
    low_pos, high_pos = pos, pos >> (96 * DEGREE)
    low_neg, high_neg = neg, neg >> (96 * DEGREE)
    for _ in range(DEGREE):
        yield (low_pos & mask) - (low_neg & mask) - (high_pos & mask) + (high_neg & mask)
        low_pos >>= 96
        low_neg >>= 96
        high_pos >>= 96
        high_neg >>= 96


def inner_rows(cols):
    for block in range(32):
        planes = [signed_digit(cols[64 * block + c // 8], c % 8) for c in range(512)]
        for rank in range(2):
            products = []
            coefficients = [0] * DEGREE
            for group in range(4):
                indices = range(128 * group, 128 * (group + 1))
                positive = sum(cols[512 * rank + c] * planes[c][0] for c in indices)
                negative = sum(cols[512 * rank + c] * planes[c][1] for c in indices)
                products.append((positive, negative))
                for i, term in enumerate(reduce_group(positive, negative)):
                    coefficients[i] += term
            yield block, rank, products, [value % FIELD for value in coefficients]


def export_inner(output, cols):
    images = []
    for block, rank, products, coefficients in inner_rows(cols):
        for group, (positive, negative) in enumerate(products):
            export_group(output, block, rank, group, positive, negative)
        images.append(pack(coefficients))
    write(
        output,
        "InnerData",
        [
            "import PackedView",
            "namespace InnerData",
            *(f"def word{i} : Nat := 0x{value:x}" for i, value in enumerate(images)),
            "def rows : Array Nat := #[" + ",".join(f"word{i}" for i in range(64)) + "]",
            "def packed (block r : Nat) : Nat := rows.getD (2*block+r) 0",
            "def image (block r : Nat) := PackedView.coeffs 512 (packed block r)",
            "end InnerData",
        ],
    )


def by_cases(variable, targets):
    count = len(targets)
    for index in range(count - 1):
        yield f"  by_cases e{index} : {variable}={index}"
        yield f"  · subst {variable}; exact {targets[index]}"
    yield f"  have e : {variable}={count - 1} := by omega"
    yield f"  subst {variable}; exact {targets[-1]}"


def export_row_proofs(output):
    for index in range(64):
        block, rank = divmod(index, 2)
        name = f"Row{index:02}"
        dot = [f"Dot{index:02}g{group}" for group in range(4)]
        lines = [
            "import RowChecker",
            *("import " + dot[g] for g in range(4)),
            "set_option maxRecDepth 16000",
            "set_option maxHeartbeats 2000000",
            "set_option exponentiation.threshold 2048",
            "namespace Inner32." + name,
        ]
        for label, flag in [("pos", "false"), ("neg", "true")]:
            lines += [
                f"def {label} : Nat → Nat",
                *(f"  | {g} => {dot[g]}.{label}" for g in range(4)),
                "  | _ => 0",
                f"theorem {label}Verified (g : Nat) (hg : g<4) : sumProduct {block} {rank} g {flag} 128 = {label} g := by",
            ]
            lines.extend(by_cases("g", [f"{module}.{label}_ok" for module in dot]))
        lines += [
            *(f"theorem k{n} : rowOk {block} {rank} pos neg {n} = true := rfl" for n in range(32)),
            f"theorem valid (i : Nat) (hi : i<32) : rowOk {block} {rank} pos neg i = true := by",
        ]
        lines.extend(by_cases("i", [f"k{n}" for n in range(32)]))
        write(output, name, lines + ["end Inner32." + name])
    for group in range(32):
        write(
            output,
            f"KeyOk{group:02}",
            [
                "import KeyCanon",
                "namespace Inner32",
                "set_option maxRecDepth 60000",
                "set_option exponentiation.threshold 2048",
                "set_option maxHeartbeats 4000000",
                f"theorem b{group} : blockOk {group} = true := rfl",
                "end Inner32",
            ],
        )


def export_index(output):
    write(
        output,
        "MatrixWords",
        [
            *[f"import Words{i:02}" for i in range(32)],
            "import KeyView",
            "open NightstreamFPrime.Spec.Compression.Akita.Replay",
            "namespace MatrixWords",
            "def pages : Array (Array Nat) := #[" + ",".join(f"Pg{i}.cols" for i in range(32)) + "]",
            "def source (c : Nat) := ((pages.getD (c/64) #[]).getD (c%64) 0)",
            "def whole := PackedView.whole 1048576 512 source",
            "end MatrixWords",
        ],
    )
    lines = [
        *(f"import KeyOk{i:02}" for i in range(32)),
        "namespace Inner32",
        "theorem allKeys (c : Nat) (hc : c<2048) : keyOk (MatrixWords.source c) = true := by",
        "  have hg : c/64 < 32 := by omega",
        "  have checked : blockOk (c/64) = true := by",
        "    generalize eq : c/64 = k at *",
    ]
    for i in range(31):
        lines += [f"    by_cases e{i} : k = {i}", f"    · rw [e{i}]; exact b{i}"]
    lines += [
        "    have e : k=31 := by omega",
        "    rw [e]; exact b31",
        "  have h := (List.all_eq_true.mp checked) (c%64) (List.mem_range.mpr (Nat.mod_lt _ (by decide)))",
        "  simpa only [Nat.div_add_mod] using h",
        "end Inner32",
    ]
    write(output, "WordBounds", lines)


def export_all_rows(output):
    lines = [
        "import InnerEq",
        "import RowBase",
        "import Fresh24Registry",
        *(f"import Row{i:02}" for i in range(64)),
        "open ProtogaLattice.Akita.Fresh24.SeedCommit",
        "namespace Inner32",
        "set_option maxHeartbeats 1600000",
        "set_option maxRecDepth 6000",
    ]
    for index in range(64):
        b, r = divmod(index, 2)
        row = f"Row{index:02}"
        lines.append(
            f"theorem done{index} : row 512 4 128 (keyView {r}) (src {b}) = InnerData.image {b} {r} := "
            f"innerRow {b} {r} (by decide) (by decide) {row}.pos {row}.neg {row}.posVerified "
            f"{row}.negVerified (reducedRow {b} {r} _ _ {row}.valid)"
        )
    lines.append(
        "theorem allImages (b r : Nat) (hb : b<32) (hr : r<2) : row 512 4 128 (keyView r) (src b) = InnerData.image b r := by"
    )
    for b in range(32):
        if b < 31:
            lines += [f"  by_cases e{b} : b={b}", "  · subst b"]
            indent = "    "
        else:
            lines += ["  have e : b=31 := by omega", "  subst b"]
            indent = "  "
        lines += [
            indent + "by_cases h : r=0",
            indent + f"· subst r; exact done{b * 2}",
            indent + "· have o : r=1 := by omega",
            indent + f"  subst r; exact done{b * 2 + 1}",
        ]
    lines += ["#audit_axioms Inner32.allImages", "end Inner32"]
    write(output, "InnerAll", lines)


def packed_setup(words):
    return [pack(words[i : i + DEGREE]) for i in range(0, len(words), DEGREE)]


def generate(output):
    output.mkdir(parents=True, exist_ok=True)
    packed = packed_setup(list(setup_pages()))
    export_words(output, packed)
    export_inner(output, packed)
    export_row_proofs(output)
    template = (Path(__file__).resolve().parent / "InnerCalc.lean.in").read_text()
    (output / "InnerCalc.lean").write_text(template.replace("ONES_LITERAL", hex(ONES)))
    export_index(output)
    export_all_rows(output)
    for file in Path(__file__).resolve().parent.glob("*.lean"):
        shutil.copyfile(file, output / file.name)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
