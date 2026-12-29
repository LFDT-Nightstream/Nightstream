import argparse
import shutil
from pathlib import Path

from keccak import BLOCKS, PAGES, initial_state, packed_states


SWEEP = "open Sweep ProtogaLattice.Compression.Akita.AjtaiSetupV1"
REPLAY = SWEEP + " ProtogaLattice.Compression.Akita.Replay"
BLOCK_STARTS = range(0, BLOCKS - 1, 4)


def options(scope, *, depth, heartbeats, exponent=None):
    result = [scope, f"set_option maxRecDepth {depth}", f"set_option maxHeartbeats {heartbeats}"]
    if exponent is not None:
        result.append(f"set_option exponentiation.threshold {exponent}")
    return result


def write_module(out, name, imports, lines):
    source = [*(f"import {module}" for module in imports), *lines]
    (out / f"{name}.lean").write_text("\n".join(source) + "\n")


def packed_block_name(index):
    return f"Blocks{min(240, index - index % 4):03}"


def split_cases(variable, lower, upper, cutoff, exact):
    if upper == lower + 1:
        return [exact(lower)]
    middle = (lower + upper) // 2
    branches = [f"by_cases h{middle} : {variable} < {cutoff(middle)}"]
    for start, end in [(lower, middle), (middle, upper)]:
        first, *rest = split_cases(variable, start, end, cutoff, exact)
        branches.append("· " + first)
        branches.extend("  " + line for line in rest)
    return branches


def finite_cases(variable, start, end, body, *, fin=False):
    lines = []
    value = f"{variable}.val" if fin else variable
    for index in range(start, end):
        last = index + 1 == end
        case = f"have eq : {value} = {index} := by omega" if last else f"by_cases eq : {value} = {index}"
        lines.append("  " + case)
        steps = [f"subst {variable}", body(index)]
        if fin:
            steps.insert(0, f"have v : {variable} = ⟨{index}, by decide⟩ := Fin.ext eq")
        lines.append(("  " if last else "  · ") + steps[0])
        lines.extend(("  " if last else "    ") + step for step in steps[1:])
    return lines


def initial_pages(out, states):
    for page, state in enumerate(states):
        name = f"Header{page:03}"
        words = ",".join(map(hex, state))
        write_module(out, name, ["CompareRep"], [
            *options(REPLAY, depth=8192, heartbeats=2500000, exponent=20000), f"namespace {name}",
            f"def state : Shake128.State := ⟨{words}⟩",
            f"theorem header : Checkpoint.absorb (Setup.pageHeader Setup.sampleSeed {page}) = Keccak.ofState state := by decide +kernel",
            f"theorem bits : Good ({page}:Fin 256) Blocks000.s0 state := by\n  constructor <;> apply repOfBits <;> decide +kernel",
            f"theorem checked : Good ({page}:Fin 256) Blocks000.s0 (Keccak.toState (Checkpoint.absorb (Setup.pageHeader Setup.sampleSeed {page}))) := by\n  rw [header]\n  exact bits", f"end {name}",
        ])


def join_headers(out, normalized):
    family, lemma, module, goal = ("Norm", "norm", "NormalAll", "normalHeaders") if normalized else ("Span", "span", "AllHeaders", "allHeaders")
    absorbed = "Checkpoint.absorb (Setup.pageHeader Setup.sampleSeed p.val)"
    state = f"(Keccak.toState ({absorbed}))"
    result = f"{absorbed} = Keccak.ofState {state}" if normalized else f"Good p Blocks000.s0 {state}"
    opts = options(REPLAY, depth=10000, heartbeats=2300000)

    def conclude(index):
        if normalized:
            return f"rw [show Checkpoint.absorb (Setup.pageHeader Setup.sampleSeed {index}) = _ from Header{index:03}.header]; rfl"
        return f"exact Header{index:03}.checked"

    for span in range(PAGES // 8):
        start, end = 8 * span, 8 * (span + 1)
        write_module(out, f"{family}{span:02}", [f"Header{i:03}" for i in range(start, end)], [
            *opts, f"theorem {lemma}{span} (p : Fin 256) (lo : {start} ≤ p.val) (hi : p.val < {end}) : {result} := by",
            *finite_cases("p", start, end, conclude, fin=True),
        ])
    cases = split_cases("p.val", 0, PAGES // 8, lambda i: 8*i,
                        lambda i: f"exact {lemma}{i} p (by omega) (by have := p.isLt; omega)")
    lines = [*opts, f"theorem {goal} (p : Fin 256) : {result} := by", *("  " + line for line in cases)]
    if normalized:
        lines.append("#audit_axioms normalHeaders")
    else:
        lines.extend(["theorem pinnedSqueeze (p : Fin 256) : Good p Blocks240.s244 (stateAfter (Keccak.toState (Checkpoint.absorb (Setup.pageHeader Setup.sampleSeed p.val))) 244) := at244 (allHeaders p)", "#audit_axioms pinnedSqueeze"])
    write_module(out, module, [*(f"{family}{i:02}" for i in range(PAGES // 8)), "Full"], lines)


def transitions(out, states):
    opts = options(SWEEP, depth=12000, heartbeats=3000000, exponent=20000)
    full = [*opts, "def stateAfter (t : Shake128.State) : Nat → Shake128.State",
            "  | 0 => t", "  | n+1 => Shake128.permute (stateAfter t n)"]
    for start in BLOCK_STARTS:
        name = packed_block_name(start)
        lines = [*options(SWEEP, depth=8192, heartbeats=2500000, exponent=20000), f"namespace {name}"]
        for index in range(start, start + 5):
            fields = ",".join(f"BitVec.ofNat 16384 {value:#x}" for value in states[index])
            lines.append(f"def s{index} : WState := ⟨{fields}⟩")
        for index in range(start, start + 4):
            next_index = index + 1
            lines.extend([
                f"theorem step{index} : Shake128.roundConstants.foldl (fun q x => wround q (fastBroadcast x)) s{index} = s{next_index} := rfl",
                f"theorem projected{index} {{p t}} (h : Good p s{index} t) : Good p s{next_index} (Shake128.permute t) := step{index} ▸ perm_fast h",
            ])
            prev = "h" if index == 0 else f"at{index} h"
            full.append(f"theorem at{next_index} {{p t}} (h : Good p Blocks000.s0 t) : Good p {name}.s{next_index} (stateAfter t {next_index}) := {name}.projected{index} ({prev})")
        write_module(out, name, ["Broadcast"], [*lines, f"end {name}"])
        end = start + (5 if start == 240 else 4)
        write_module(out, f"Masks{start:03}", [name, "High"], [
            *options(REPLAY, depth=5000, heartbeats=1900000, exponent=20000),
            *(f"theorem mask{i} : Canonical.High {name}.s{i} := by constructor <;> rfl" for i in range(start, end)),
        ])
    full.append("#audit_axioms at244")
    write_module(out, "Full", [*(packed_block_name(i) for i in BLOCK_STARTS), "Fresh24Registry"], full)


def block_map(out):
    def choose(lo, hi):
        if hi == lo + 1:
            return [f"{packed_block_name(lo)}.s{lo}"]
        mid = (lo + hi) // 2
        return [f"if n < {mid} then", *("  " + line for line in choose(lo, mid)),
                "else", *("  " + line for line in choose(mid, hi))]
    write_module(out, "BlockMap", ["Full"], [
        *options(SWEEP, depth=10000, heartbeats=5000000), "def blockMap (n : Nat) : WState :=",
        *("  " + line for line in choose(0, BLOCKS)),
    ])


def join_blocks(out, canonical):
    if canonical:
        family, lemma, module, theorem = "Valid", "spanValid", "ValidAll", "allValidWords"
        result = "\n    let w := (Keccak.ofState (stateAfter t n))[i.val]!\n    Fq.ofWord? w = some ⟨w⟩"
        implicit = "{t} {p : Fin 256}"
        lane, arg = " (i : Fin 17)", " i"
    else:
        family, lemma, module, theorem = "Witness", "spanGood", "GoodAll", "allBlocksGood"
        result = " Good p (blockMap n) (stateAfter t n)"
        implicit = "{p t}"
        lane, arg = "", ""
    opts = options(REPLAY if canonical else SWEEP, depth=10000, heartbeats=5000000)
    parameters = f"{implicit} (base : Good p Blocks000.s0 t) (n : Nat)"

    def conclude(index):
        proof = "base" if index == 0 else f"at{index} base"
        if canonical:
            return f"exact Canonical.allValid ({proof}) mask{index} i"
        return f"exact {proof}"

    for start in BLOCK_STARTS:
        end = start + (5 if start == 240 else 4)
        imports = [f"Masks{start:03}", "Full"] if canonical else ["BlockMap"]
        write_module(out, f"{family}{start:03}", imports, [
            *opts, f"theorem {lemma}{start} {parameters} (lo : {start} ≤ n) (hi : n < {end}){lane} :{result} := by",
            *finite_cases("n", start, end, conclude),
        ])
    cases = split_cases("n", 0, len(BLOCK_STARTS), lambda i: 4*i,
                        lambda i: f"exact {lemma}{4*i} base n (by omega) (by omega){arg}")
    write_module(out, module, [f"{family}{i:03}" for i in BLOCK_STARTS], [
        *opts, f"theorem {theorem} {parameters} (bound : n < 245){lane} :{result} := by",
        *("  " + line for line in cases), f"#audit_axioms {theorem}",
    ])


def matrix_columns(out):
    opts = ["set_option maxRecDepth 25000", "set_option maxHeartbeats 4000000",
            "set_option exponentiation.threshold 20000", "open MatrixLink"]
    for start in range(0, 2048, 8):
        end = start + 8
        write_module(out, f"FlatCols{start//8:03}", ["Columns"], [
            *opts, *(f"theorem flatcol{i} : run {i} 0 512 = true := by decide +kernel" for i in range(start, end)),
            "attribute [local irreducible] MatrixLink.run",
            f"theorem flatrange{start} (c : Nat) (lo : {start} ≤ c) (hi : c < {end}) : run c 0 512 = true := by",
            *finite_cases("c", start, end, lambda i: f"exact flatcol{i}"),
        ])
    cases = split_cases("c", 0, 256, lambda i: 8*i, lambda i: f"exact flatrange{8*i} c (by omega) (by omega)")
    write_module(out, "FlatPinned", [*(f"FlatCols{i:03}" for i in range(256)), "SeedArray"], [
        "open MatrixLink", "set_option maxHeartbeats 18000000", "set_option maxRecDepth 30000",
        "attribute [local irreducible] MatrixLink.run",
        "theorem MatrixLink.allColumns (c : Nat) (hi : c < 2048) : run c 0 512 = true := by",
        *("  " + line for line in cases),
        "theorem MatrixLink.pinnedWords : VerifiedSeed.whole = MatrixWords.whole := sourceArray allColumns",
        "#audit_axioms MatrixLink.pinnedWords",
        "theorem MatrixLink.seededWords : ProtogaLattice.Akita.Fresh24.seededPrefix = some MatrixWords.whole := VerifiedSeed.pinnedExpansion.trans (congrArg some pinnedWords)",
        "#audit_axioms MatrixLink.seededWords",
    ])


def main():
    parser = argparse.ArgumentParser(description="Generate the W24 seed expansion and flat matrix certificates.")
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    for source in Path(__file__).resolve().parent.glob("*.lean"):
        shutil.copyfile(source, out / source.name)
    headers = [initial_state(page) for page in range(PAGES)]
    initial_pages(out, headers)
    join_headers(out, normalized=False)
    join_headers(out, normalized=True)
    transitions(out, packed_states(headers))
    block_map(out)
    join_blocks(out, canonical=False)
    join_blocks(out, canonical=True)
    matrix_columns(out)


if __name__ == "__main__":
    main()
