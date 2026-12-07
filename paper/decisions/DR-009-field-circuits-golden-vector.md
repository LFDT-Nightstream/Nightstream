# DR-009: F_q circuits in v1, and a Poseidon2 golden vector from Lean

Status: **Proposed**, 2026-10-21. Its encoding, decision items 1 to 3, is **superseded by DR-010** (accepted the same day), which checks the circuit over F_q with Cyclo's linearization. The golden vector, items 4 to 6, stands, at DR-010's sizes, and is **implemented** in Lean on 2026-10-22 with DR-011's key and digest (see Verification). **Amended by DR-012**, 2026-10-22: the findings and the vector use v1's Goldilocks ring and Poseidon2 instance. **Amended by DR-014**, 2026-10-27 (decision 9): the circuit is a step from an input state of 16 elements to its output state, and the vector is a linked run of 3 steps, with its run package and the run verifier's verdicts. **Amended** 2026-10-27 for DR-012's ring Φ_43: the findings and the vector's sizes are at `N = 42` and κ = 29. **Amended by DR-015**, 2026-10-28: the golden run is on DR-015's step, with the parameter word `d = 1`; a proof is 6,448 bytes, a bundle 16,320 and the three-step package 134,984 (were 7,632, 17,504 and 138,536), and the final check also rejects a changed carried point and changed claims. Not confirmed with the paper's authors. **Amended by DR-022**, 2026-11-13: the golden vector is at `q = 2^64 − 59`, `N = 64`, κ = 18 and `T = 128`, with the words `q, 64, 18, 256, 4, 1, 1, 2, 64, 1, 2, 128` (`SPEC.md` section 5.2). Poseidon2's S-box is `x^3`, so the circuit has 170 S-box rows of degree 3 and 16 output rows, 186 rows and 203 columns in use at `m = 256`. Its position rounds send 4 elements of `E`, and a proof is 8,576 bytes (`vectors/README.md`; Lean `Poseidon2CircuitV1`, `Poseidon2PositionRounds`). The key at `m = 256` is 4,608 ring elements of 512 bytes, 2.25 MiB (computed). Native arithmetic is `Foundations/Ring/Rq/Native.lean`'s, with `2^64 ≡ 59`. Finding 2's example needs a non-cube of `F_q`, and this `q` has none, since 3 does not divide `q − 1` (Lean `ModulusChoice`). **Amended by DR-025**, 2026-11-14: Poseidon2 has 43 partial rounds, so the circuit has 171 S-box rows and 16 output rows, 187 rows and 204 columns in use at `m = 256`, and a proof stays 8,576 bytes (Lean `Poseidon2CircuitV1`; `vectors/README.md`). **Amended by DR-026**, 2026-11-14: Poseidon2's S-box is `x^7` with 22 partial rounds, so the circuit has 150 S-box rows of degree 7 and 16 output rows, 166 rows and 183 columns in use at `m = 256`. Its position rounds send 8 elements of `E`, and a proof is 9,088 bytes (Lean `Poseidon2CircuitV1`, `Poseidon2PositionRounds`; `vectors/README.md`). 7 does not divide `q − 1` (Lean `v1_coprime_seven`).

The record marks where its claims come from. "Computed" means `paper/checks/field_embedding.py` prints it. "Measured" means a timing on the development machine (18 cores, Apple silicon) on 2026-10-21. "Inferred" means this record derives it. "Lean" means a Lean target proves it.

## Problem

The user wants Lean to generate a golden vector: one honest run of v1 at its real parameters, on a real circuit, that the Rust implementation must reproduce byte for byte. The circuit is Poseidon2 over F_q, the hash a later recursion circuit has to check (DR-008). Today's vectors (`vectors/run/`) use the toy constraint `w_{2i} w_{2i+1} − w_{2i} = 0`, `κ = 2` and witnesses of at most 4 ring elements.

Three things stand in the way. v1's constraints are over R_q and its witness has coefficients in [−1, 1], while Poseidon2 is an F_q circuit with values up to q. v1's constraint systems have no constant term, while Poseidon2 has 150 round constants. And the executable reference was far too slow at these sizes.

## What the paper fixes and what it leaves open

Read in the paper (line 314): f is defined over R_q, and F_q constraints must be embedded. "The naïve approach is to embed each F_q element as a single R_q element. This is valid but somewhat wasteful." LatticeFold's NTT-slot packing is called "fully compatible", and the SuperNeo and Cyclo embedding is possible "at the cost of an additional reduction of knowledge".

The paper does not say how an embedded value meets the norm bound B = 1, how constants enter a relation with f(0) = 0, or why the naive embedding is sound.

## Findings

**1. The naive embedding is complete but not sound in general.** ω = 2³² − 1 is not a cube in F_q, so x³ = ω has no F_q solution. In R_q = F_q[X]/(Φ_43) it has one: y = (X + 2)^((q⁴² − 1)/9) (computed). R_q is the field F_{q⁴²} (DR-012), where every element of F_q is a cube, so a solution over R_q need not lie in F_q. The norm bound does not exclude it: y has 41 balanced-ternary digits, each a ring element with coefficients in [−1, 1] (computed). A polynomial constraint that holds at every constant and at no other element vanishes at all q constants, so its degree is at least q (inferred). In the paper's ring, X³² + 1 with d′ = 4, the same holds with squares: its slots are F_{q⁸}, where every element of F_q is a square (ERR-PGL-018). Slot packing does not help: a prime whose slots are F_q splits the ring completely, and then differences of challenges stop being invertible (DR-002).

**2. For an evaluation of Poseidon2 the gap does no harm.** The statement "w holds an input and the permutation's intermediate values" holds for every input, so a cheating prover has nothing to forge (inferred). It matters for circuits whose soundness relies on an equation having no solution, and for statements with a public output, which v1 does not have (DR-002: the instance is only the commitment and `x_RP`).

**3. Poseidon2 fits v1 with ternary digits.** With one row per S-box, `Y = (L + rc)^7`, the circuit has 150 rows of degree 7 and 166 values (16 inputs and 150 S-box outputs) (computed). With 41 digits per value the witness has 6806 entries, padded to m = 2¹³ (computed). At v1 the fold then runs at t = 8 and degree d = max(7, 13 + 1) = 14. Π_NC has 6 + 13 = 19 rounds, and the proof is 8944 bytes (computed).

**4. The commitment key has to come from a seed.** At κ = 29 and m = 2¹³ the key has 237568 ring elements, about 76.1 MiB (computed; the MiB as 237568 · 336 bytes). Under DR-010's one-element layout (m = 256) it has 7424, 2.38 MiB (computed). Either is better derived from a seed than shipped, so Lean and Rust must derive it in the same way. No record fixes that derivation yet.

**5. The executable reference was too slow, and it was not the compiler's fault** (measured 2026-10-21, at v1's earlier ring of 32 coefficients).
- **Compiling is cheap.** An executable that links the run code and its Mathlib dependencies builds in 46 seconds (measured).
- **But it runs slowly.** Compiled, one honest step takes 0.75 s at m = 2 and 50 s at m = 16. Each doubling of m costs 4 to 6 times more (measured), so m = 2¹³ is out of reach.
- **Where the time goes.** A ring multiplication takes 0.39 ms compiled and 0.99 ms interpreted (measured). The profile is dominated by big-number arithmetic and allocation. Residues near 2⁶⁴ do not fit Lean's unboxed numbers, so each one is a GMP number. The remaining time is spread over Π_NC's sum-check, the range rows, the verifier's recomputation, and repeated encodings (measured with `sample`).
- **The range rows are quadratic in m.** The executable range rows of that time tried every pair (j, β). Item 6 made them linear in m; DR-015's port deleted them with DR-010's step on 2026-10-28, since v1's fold now checks the claim rows at a point.

## Decision (proposed)

Items 1 to 3 are superseded by DR-010 and kept for the record.

1. **Digits.** Each F_q value v is the affine form V = Σ_{j<41} 3^j d_j of 41 witness entries, its balanced-ternary digits as constant ring elements. Π_NC at b = 2 checks every coefficient of every digit. 41 is the least k with (3^k − 1)/2 ≥ (q − 1)/2.
2. **Constants on u.** A CCS cell may sit in a constant column, which the homogenized evaluation reads as u. A fresh instance has u = 1, so the column is 1 there, and the folded u carries it. So f may have a constant term. This changes DR-002's scope line "f(0) = 0", which Lean's fold never needed (`HFoldComplete`). The starting accumulator stays valid, because f^h is homogeneous of degree d ≥ 1 and vanishes at zero (inferred; `initAcc_valid` is to be restated without its hypothesis).
3. **The circuit.** It is DR-008's permutation: M_E first, then the full, partial and full rounds.
   - **Values.** Value k is input k for k < 16, then S-box output k − 16 in round order, lane order within a full round.
   - **Digits.** Witness entry 41k + j is digit j of value k. Entries 6806 to 8191 are zero.
   - **Rows.** Row s is `V_{16+s} − (L_s + rc_s)^7`, where L_s is the S-box input as an affine form in earlier values, and rc_s sits in the constant column. The outputs are affine forms, not witness entries.
4. **The golden vector.**
   - **Generator.** `lake exe pgl-golden`, compiled, writes `vectors/golden/poseidon2/`.
   - **Parameters.** v1's: q, N = 42, κ = 29 (DR-012, since 2026-10-27), b = 2, T = 336, L = 64, DR-008's transcript. Under DR-010 the circuit has 167 values with the constant (M = 256, so m = 512), 150 rows (log n = 8) and 3283 matrix cells, and the fold runs at d = 10 and t = 3, with proofs of 9760 bytes at the earlier ring (computed then). Under DR-014 it has state width 16, 183 values (the constant, the input and output states, 150 S-box outputs), 166 rows (16 output rows after the S-boxes) and 3555 cells, and M, n, m, d, t and the proof's length are unchanged (computed from `vectors/golden/poseidon2/circuit.json`, 2026-10-27). The tags' parameter words were then `Params.v1`'s, with this m, the claim rows n = 2s = 4 and their degree d = log n + 1 = 9. Since DR-010's one-element layout (2026-10-27), m = M = 256, the fold ran at d = max(log m + 1, log n + 1) = 9, and a proof had 7632 bytes (Lean's emitter). Since DR-015 (2026-10-28) the fold runs at degree 1 with t = 3, the words are `q, 42, 29, 256, 4, 1, 1, 2, 64, 1, 4, 336` (n = sν = 4, d = 1), the merged sum-check's position rounds send max(4, 7 + 1) = 8 elements of E, and a proof has 6 · 64 + 8 · 128 + 15 · 336 = 6448 bytes, 1408 of them rounds (Lean's emitter; `field_embedding.py`).
   - **Contents.**
     - the key seed;
     - each step's 16 input values (the digits follow from them); under DR-014, the run's start `z0`, each step's input and output states, step `k`'s input the output of step `k − 1`, and the final state;
     - each step's statement, proof bytes, challenges, decoded messages and next state;
     - the final state;
     - under DR-014, the run package (`encodeRunPackage`) and `verifyRun`'s verdict on it;
     - a SHA-256 digest of the circuit's canonical encoding, and the circuit file.
   - **Rejections.** The final check rejects a changed witness entry, `e`, `u` and a commitment entry, and since DR-015 a changed carried point `r` and changed claims `Y` (`decide_reject.json`, 6 cases). Under DR-014 the run verifier also rejects changes to the package or to its caller's `z0`, `n` and final state, each for its own reason (`run_reject.json`, 7 cases, 9 since DR-015's port).
5. **What Lean proves.**
   - **The circuit.** The F_q CCS holds exactly when every S-box output is the seventh power of its input, so the output forms are `Poseidon2.permute` of the inputs. The honest witness satisfies it, and the step theorem carries this to every accepted step: DR-010's when this was written, DR-015's since 2026-10-28 (`V1StepTreeSS`, at the circuit's degree 7).
   - **The vector.** Every value in the files is a value of `honestRun`, `fsVerify` and `stepDecide`, so `honestRun_decide` and the step theorems cover it.
   - **The speedups.** Each faster function is proved equal to the reference it replaces.
6. **Speed.** Each item is proved equal to what it replaces and ends in a timing:
   - **Native arithmetic.** Residues as machine words, following SuperNeo's proved Goldilocks arithmetic (`NativeGoldilocks.lean`, Apache-2.0), with 2⁶⁴ ≡ 2³² − 1 and 2⁹⁶ ≡ −1. Wired in with `@[csimp]` on the ring and on E's multiplication, so every existing executable function uses it without a proof changing.
   - **Arrays.** Witnesses and states held as arrays, not chains of closures.
   - **Range rows.** Linear in m, through tables of eq(r_hi, j).
   - **Π_NC.** A linear-time honest prover.
   - **Sparse rows.** CCS cells bucketed by row.
   - **Single pass.** The generator computes each step once.

## Consequences

- The golden vector's key comes from a seed by DR-011, which adapts SuperNeo's SHAKE128 Ajtai setup (`AjtaiSetupV1.lean`, Apache-2.0). Its `pgl/pp` is DR-011's digest of the seed and the circuit. The circuit file's SHA-256 is in `vectors/MANIFEST.sha256`.
- `vectors/run/` stays the small set. CI also regenerates the golden files: `pgl-golden` takes about 67 seconds, 5.5 of them linking, and `golden_check.py` about 10 (measured, 2026-10-23).
- Under DR-010 each fresh witness is 256 ring elements with ternary coefficients. The final check's opening costs κ·m = 7424 ring multiplications (computed).

## Verification

- `paper/checks/field_embedding.py` (in the paper CI) computes the cube root of ω in R_q and its ternary digits. It builds the Poseidon2 circuit's affine forms, checks the outputs against `poseidon2_params.py`'s permutation and the digits against the values on random inputs, and prints the sizes above.
- **The circuit** (Lean, item 5). `formal/ProtogaLattice/Implementation/CCS/Computation/Poseidon2.lean` builds the CCS by running the permutation on linear forms over the columns. The targets are in `formal/tests/Exec/ExecGolden.lean`, with every theorem's axioms audited:
  - `Poseidon2CCS`, for every Poseidon2 instance with α > 0. The circuit holds exactly when every S-box column is the α-th power of its input form (`satC_circuit_iff`). An assignment with `z_0 = 1` that satisfies it has output forms equal to `permute` of its inputs (`circuit_sound`). The honest assignment of any input satisfies it, holds the input, and outputs its permutation (`circuit_complete`).
  - `Poseidon2CircuitV1`: at DR-008's instance with M = n = 256 the circuit has 150 rows in use, and both directions hold with every size condition discharged.
  - Restated by DR-014 (2026-10-27) on the chain circuit: the circuit holds exactly when every S-box column is the α-th power of its input form and every output column is its output form, and the output state (`outOf`) is `permute` of the input state (`inOf`), for `4 ∣ w`. `Poseidon2CircuitV1` adds the width 16, the 166 rows and the 183 columns. `Poseidon2ChainRun`: the run verifier accepts the honest package of the chain `x, permute x, …` of up to 64 steps from any 16 elements, with its number of steps and final state.
- **The vector** (item 4). `lake exe pgl-golden` writes `vectors/golden/poseidon2/`: the circuit, DR-011's setup, three honest steps, the final check, and the rejected final states and run packages, 6 and 9 since DR-015's port (four rejected final states when first written). The emitter checks its own glue before it writes (`vectors/README.md`). `vectors/golden_check.py` checks the files with second implementations: Python's SHAKE128 for the key, `poseidon2_params.py` for the permutation and the digest, and `run_check.py`'s run checks. It fails on a changed key coefficient, output form, S-box value, digest word or circuit cell (checked by mutation).
- **The speedups** (item 6). Each is proved equal to what it replaces:
  - native arithmetic: `Foundations/Ring/Rq/Native.lean`, through `@[csimp]` on the ring product and on E's `+`, `−` and `·` (`NativeArith` in `tests/Exec/ExecRq.lean`);
  - arrays: the tabulation combinators of `Foundations/Polynomials/Computation/Tabulate.lean` (`TabulateSound`);
  - range rows linear in m: proved equal to the quadratic rows until 2026-10-28, when DR-015's port deleted both with DR-010's step;
  - sum-checks on stored tables: `Foundations/Sumcheck/Computation/SumCheckTab.lean` (`TabProverAgrees`), which DR-015's merged prover uses for its one sum-check (`MergedHonestProver`); Π_CCS's own table expression went with DR-010's step;
  - sparse rows: the claims read each row's cells, tabulated once; since DR-015 the claim rows at a point store each matrix's values `L_l(u, w)` once (`toRq_pointRowsC`).
- **Timing** (measured, 2026-10-23). The compiled generator runs the three honest steps at m = 512 and κ = 22, the final check and the four rejected states in about 60 seconds of CPU. With the one-element layout, at m = 256, `pgl-golden` took about 54 seconds for the linked run, its rejections and the final check at the earlier ring, and about 44 seconds on Φ_43 at κ = 29, where the earlier ring's binary took 50.6 seconds on the same machine (measured, 2026-10-27). On DR-015's step it took about 116 seconds in the worktree that built it and 79 seconds on the branch after the port (measured 2026-10-28 on the loaded development machine, not profiled). On 2026-10-22, at the earlier ring, one step took about 6 seconds; before the sparse rows and Π_CCS's stored tables, Π_CCS's messages alone took 151 seconds.

## Open

- **Whether the authors meant the naive embedding to be sound.** If so, line 314 needs an argument, and finding 1 is a counterexample. If not, an erratum should say that it is only complete.
- **How to make F_q circuits sound in general.**
  - A range proof that also forces every coefficient but the constant one to zero. This uses 42 times the witness.
  - SuperNeo's embedding, with a sum-check on the CCS. This is a protocol change.
  - Restricting v1's applications to statements that survive the extension. This is weaker, and hard to state.
- **Public inputs.** Resolved by DR-014 (2026-10-27): a step has a public state, checked by Π_CCS's verifier rather than carried in the fold instance; since DR-015 that check is the public term in the merged sum-check's final check.
- **Full size.** Whether a golden vector at full size, m = 2²³, is feasible in Lean after item 6. It would need about 1000 times more work per fold than m = 2¹³ (inferred).
