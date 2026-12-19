# ProtogaLattice v1 specification

## 1. Status and authority

This document describes ProtogaLattice v1 as of DR-030's unit H6e, on 2026-11-22. The Lean development in `formal/` is normative. This document restates it for readers outside the project, such as an auditor, the paper's authors or a second implementer. It is not a second authority. Where the two differ, Lean is correct and this document has a defect.

**End-to-end security requirement (open).** The deployed v1 protocol must provide at least 100 bits of computational soundness against acceptance of a false execution claim. Establishing this requires a bound on adversary success as a function of resources for the full verifier, covering setup, all folds, Fiat–Shamir and the final compressed opening. For each success probability, the security analysis must derive a lower bound on the work required to achieve it. State the units of work and the attacker model, include preprocessing against public parameters, and charge the losses and costs of the reductions under explicit primitive hardness assumptions. Compare the resulting work factor with the 100-bit requirement. DR-012 and DR-033 use 120 bits to select component parameters. DR-035 sets a separate target of one in 100,000 for the standalone c17 RISC-V receipt bound. [Open v1 obligations](formal/ProtogaLattice/Claims/Security/Open/Security.lean)

**Milestone 1, recursive Nightstream.** [DR-043](paper/decisions/DR-043-joint-terminal-recovery.md) covers one registered three-lane create with joint memory and a single terminal Akita packet. For a fixed ledger with at least one fold, Lean bounds the joint probability of acceptance and failed recovery by **2⁻³² + 890/2²⁰ < 2⁻¹⁰** under [explicit assumptions](TRUST.md#joint-terminal-recovery). Akita uses a classical random oracle. The fixed Poseidon2 fold inside F′ needs a separate single-fold knowledge assumption. A ledger with three single steps needs no folding assumption. The [registered one-step create](paper/decisions/DR-043-joint-terminal-recovery.md#registering-the-one-step-create) uses checked native matrices. End-to-end correspondence with deployed bytes and a computational work bound remain open.

[DR-044](paper/decisions/DR-044-registered-history.md) adds openings of prior assignments. Its 777/2²⁰ bound applies to the [batch verifier](#registered-nightstream-histories).

[DR-036](paper/decisions/DR-036-affine-batch.md) studies a separate affine batch verifier for the same registered application histories. It has no v1 wire kind. Its [conditional bound](formal/ProtogaLattice/Claims/README.md#affine-batch-experiment) leaves the deployed requirement open.

v1's step is DR-030's step on the lane cube: DR-027's stacked light step on DR-015's sum-check, with the CCS's rows on the witness's lanes. The owner accepted DR-015 on 2026-10-28, DR-030 on 2026-11-21 and DR-033 on 2026-11-23. A witness is `m = 2^19` ring elements, SuperNeo's compression key (DR-033, item 5), and its `64m = 2^25` coefficients are its lanes. A layout gives each column of the CCS a lane for each of its balanced-ternary digits, and the CCS has one row a lane (DR-030 sections 1 and 2). One sum-check over `E` on the lane cube covers Π_NC on the fresh witness, Π_CCS on the application, and the accumulator's linear equation at its carried point (DR-030 section 3). Each instance then sends the 6 values of one shared family of readings of its claims, the verifier draws `λ⃗ ∈ E^3`, and each instance sends one stacked claim, 2 ring elements. DR-001's fold at degree 1 follows, on 2 rows with `t = 1`. The decision records in `paper/decisions/` explain each choice, and this document gives in one place the state that DR-007, DR-008, DR-010, DR-014, DR-015, DR-027 and DR-030 reach by amendment. Each record that DR-015, DR-027 or DR-030 amends records the amendment (DR-015, Consequences; DR-027, Status; DR-030, Status). DR-018's IVC proves a run with one final proof. It has one slot: its state is one accumulator (DR-027, "Dropping the refresh"). Each step proves one CCS that Lean generates, the circuit `F'`, which runs the fold verifier on the step before, with the application's block of rows attached after it (Algorithm 5). An accumulator takes at most `L = 64` folds, and a run of `n` steps takes `n` folds, the last in the final proof, so a run has at most 64 steps (DR-018, items 1 and 6). v1 has no refresh and no boot.

Rust in `crates/` implements this step, in `crates/protogalattice/src/folding/`, and the IVC, in `crates/protogalattice/src/lifecycle/`. It is not proved. It passes when it reproduces every case of the vectors in section 8 (`vectors/README.md`).

Lean proves the step complete (`LaneFSHonest` (`01705f719bfd6b9e`)) and special sound on trees for a CCS of degree at most 7 (`V1LaneStepTreeSS` (`c299167a2cbbe52e`)), gives the binding route's concrete knowledge claim (`V1LaneBindKnowledge` (`f89fb2c9aaf02f34`)), and extracts backwards over a run of at most 64 folds, with every MSIS bound at most 16,777,216 (`LaneChainExtraction` (`9ca20c7ae6d8a53b`), `V1LaneFoldChain` (`7d7a2d05d6a4d706`)). It proves the IVC knowledge sound at v1 under DR-018's Assumption 1 (`V1LaneKnowledge` (`557dc938da5634d6`)) and complete for every run of at most 64 steps (`V1LaneComplete` (`75dd19bec68778bb`)). Every target depends on at most the axioms `propext`, `Classical.choice` and `Quot.sound`. Eight targets take DR-018's Assumption 1 as a hypothesis, `IVCLemma17` (`5086411fd3f0e4b3`), `V1LaneKnowledge` (`557dc938da5634d6`), three for DR-028's compressed final proof, `LaneFinalKnowledge` (`51ac8076c2965e97`), `LaneFinalRealKnowledge` (`9d971ec054c2d247`) and `V1LaneFinalKnowledge` (`2fa045cbe5b6ff64`), and three for DR-037's whole-run memory checking on the IVC, with DR-033's three copies over `F`, `n` Nebula steps an IVC step and a one-step close, `V1LaneRunMemory` (`961d56b9b43bcfc3`), `V1LaneRunMemoryBlock` (`47849899b984c597`) and `V1LaneRunMemoryJoined` (`c49a3fdabdca8770`). Six take Akita's opening knowledge assumption. Three cover the Starstream create of three whole-run claims: `WholeRunCreateRealSound` (`d81f72cdca56e60d`) on six lanes, `LinkedRunCreateRealSound` (`7fe3ea9755c4bebf`) with two midpoints on eight lanes, and `LinkedRunCreateWireSound` (`be05cec9d85774a9`) on the create's accepted bytes. The other three use its lane specialization (`AkitaKnowledge`), `LaneFinalRealSound` (`ec1a3e5ee25243db`), `LaneFinalRealKnowledge` (`9d971ec054c2d247`) and `V1LaneFinalKnowledge` (`2fa045cbe5b6ff64`). The registered whole-run live-opening results take a checkpoint coupling. The [audited inventory](formal/STATUS.md) lists the named assumptions per target. The compressed final proof's knowledge error is `63 ε + Q / 2^120` at v1 for up to 64 runs, and `εAkita` more with Akita's openings. Algorithm 5's final proof carries the witness, and its knowledge is Lemma 17's at `δ = 0`. Algorithm 6's compressed final proof has no last fold. It carries each run's `U_n` and last fresh instance, and DR-028's argument in place of the last fold and the witness, and one such proof covers several runs (section 4.7). The security claims also rest on Module-SIS at the stated instance and on DR-013's Fiat-Shamir assumption for the non-interactive step (DR-027, section 8; `TRUST.md`, sections 4 and 5).

DR-027's units F4 and F5 deleted DR-015's step with 5 claims per instance, DR-020's refresh and the two-slot IVC, with their circuits, specifications, targets, their vectors and their checkers. DR-015's front end, its accumulator with a carried point and its fold at degree `1` stay, since v1's step is built on them (`Spec/Folding/Merged/`). DR-030's unit H6e deleted DR-027's step on the position cube, whose rows were the ring elements, with its `F'`, its IVC, its compressed final proof, their targets, their vectors and their checkers. DR-027's transcript, proof encoding, readings, twist and fold stay, since the step on the lane cube is built on them (`Implementation/Folding/Stack/Computation/`, `Spec/Folding/Stack/`).

These commands check the development and this document. Run them from `formal/`:

```bash
lake build --wfail
python3 scripts/status.py --check
python3 scripts/doc_names.py
python3 scripts/spec.py
```

`lake build --wfail` builds the library, the tests and the axiom audit, and fails on any warning. `status.py --check` fails when `formal/STATUS.md` differs from the targets' axioms, assumptions or fingerprints. `doc_names.py` fails when a document, this one included, cites a Lean name that does not exist. `spec.py` fails when a pin below names no target, an ambiguous one or another fingerprint, when a target is cited without a pin, when a backticked repository path does not exist, or when section 3's table is stale. `formal/scripts/check.sh` runs `spec.py` with the other static checks.

CI (`.github/workflows/lean.yml`) emits v1's vectors with `lake exe pgl-vectors`, `formal/scripts/params_vectors.lean`, `pgl-circuit-vectors`, `pgl-lane-fs-vectors`, `pgl-lane-run-vectors`, `pgl-lane-golden` and `pgl-lane-package`, then runs these checkers, from `formal/`:

```bash
python3 ../vectors/lane_package_check.py --pack
python3 ../vectors/manifest.py
python3 ../vectors/golden_check.py
python3 ../vectors/lane_fs_check.py
python3 ../vectors/lane_run_check.py
python3 ../vectors/lane_golden_check.py
python3 ../vectors/rq_check.py
python3 ../vectors/circuit_check.py
```

The IVC's vectors are Rust's. CI's Rust job (`.github/workflows/rust.yml`) regenerates `vectors/ivc/` with `cargo run --release -p protogalattice --example ivc_vectors`, which runs the IVC in one slot, checks them with `python3 vectors/ivc_check.py`, a second IVC verifier, and requires them unchanged. The repository holds no uncompressed final proof. The cargo command writes it to `final_v1.bin` beside `ivc_v1.json`, which records its length and SHA-256. The compressed final proof's vectors are Rust's too. `cargo run --release -p protogalattice --example compressed_vectors` writes `vectors/compressed/`, the proof's bytes in `final_v1.bin`, which the repository holds, and `compressed_v1.json`, which records their length and SHA-256. `python3 vectors/compressed_check.py` checks them with a second decoder and the checks that need no transcript. CI runs that check on the committed files and does not write them again, since the cargo command commits v1's key polynomial, at a peak footprint of 43.4 GB (measured 2026-11-23, once).

Each checker after `manifest.py` checks its family with a second implementation (`vectors/README.md`). `lane_fs_check.py`, `lane_run_check.py` and `lane_golden_check.py` check the step's families. `lane_package_check.py` checks the committed `vectors/lane_package/`, Lean's package for `F'`. `golden_check.py` checks the golden circuit and its setup, at the golden run's steps. `common_check.py` holds the primitives that the checkers import.

The sections follow the Lean development. Lean paths in this document are under `formal/ProtogaLattice/`.

| Section | Lean |
|---|---|
| 2, notation | `Foundations/Ring/Rq/`, `Foundations/Field/Fq2/`, `Implementation/CCS/Computation/Field.lean`, `Implementation/Folding/Lane/Computation/Layout.lean`, `Implementation/Folding/Stack/Computation/Twist.lean`, `Implementation/Folding/Stack/Computation/Reads.lean`, `Implementation/Folding/Lane/Computation/Verifier.lean`, `Spec/Folding/Lane/Acc.lean` |
| 4, encodings | `Implementation/Transcript/Encoding/Bytes.lean`, `Implementation/Transcript/FiatShamir/Rounds.lean`, `Implementation/Folding/Stack/Computation/Step.lean`, `Implementation/Folding/Lane/Computation/Step.lean`, `Spec/IVC/Scheme/V1.lean`, `Implementation/IVC/Verifier/Final.lean` |
| 5, transcript | `Implementation/Transcript/Hash/`, `Spec/Transcript/FiatShamir/Transcript.lean`, `Spec/Transcript/Duplex/Model.lean`, `Implementation/Transcript/FiatShamir/Duplex.lean`, `Implementation/Folding/Stack/Computation/Step.lean`, `Implementation/Folding/Lane/Computation/Step.lean`, `Spec/IVC/Scheme/StackV1.lean`, `Spec/IVC/Scheme/V1.lean` |
| 6, algorithms | `Foundations/Ring/Rq/Setup.lean`, `Implementation/IVC/Verifier/Key/DeciderKey.lean`, `Implementation/Folding/Merged/Computation/Verifier.lean`, `Implementation/Folding/Lane/Computation/`, `Spec/IVC/Scheme/V1.lean`, `Implementation/Circuits/Assembly/Assembly.lean`, `Implementation/Circuits/Lane/Package.lean`, `Proofs/FPrime/V1.lean`, `Implementation/IVC/Verifier/Final.lean`, `Proofs/Compression/Verifier/` |
| The interactive step the algorithms compute | `Spec/Folding/Lane/`, `Spec/Folding/Stack/`, `Spec/Folding/Merged/` |

## 2. Notation

### 2.1 Bytes and indices

- `LE_k(v)` is the `k` bytes of `v mod 256^k`, least significant first (`wordBytes`). `W(bs)` is the little-endian value of the bytes `bs` (`wordValue`).
- `bits_ℓ(j)` is the point of `{0,1}^ℓ` whose coordinate `v` is bit `v` of the index `j < 2^ℓ` (`binEquiv`).
- The sum-check runs over `{0,1}^ℓ` with `ℓ = ℓ₀ + ℓ₁`, the lane cube. A point is `(x_lo, x_hi)`. `x_lo = bits_6(h)` is a coefficient slot `h < 64`, and `x_hi = bits_ℓ₁(j)` is a ring element `j < m` of the witness. Together they are lane `(j, h)`, coefficient `h` of element `j`, and the application's row `64j + h`, since `bits_ℓ(64j + h) = (bits_6(h), bits_ℓ₁(j))`. A column of the application is `bits_ℓz(c)` for `c < 2^ℓz`.

### 2.2 The field, the ring and the extension

- `q = 2^64 − 59 = 18446744073709551557`, the largest prime below `2^64` (`ModulusPrime` (`61d3fddad52144bc`); DR-022). `q ≡ 5 (mod 8)` and `q ≡ 69 (mod 128)` (`ModulusChoice` (`5bcbc0b7d9b80f66`)). `F_q` is the integers modulo `q`, each written as its value in `[0, q)`.
- `centre(a)` is `a` if `a ≤ (q − 1)/2` and `a − q` otherwise (`ZMod.valMinAbs`).
- `R_q = F_q[X]/(X^64 + 1)`, so `N = 64`. An element is its 64 coefficients `cf_h(x)`, `h < 64`. Since `X^64 = −1`, coefficient `h` of `x·y` is `c_h − c_{h+64}`, where `c` is the product of `x` and `y` as polynomials (DR-022; `NegaRing` (`7a9b29802e89e29d`)). `R_q` is not a field. `X^64 + 1` is the product of two irreducible factors of degree 32, and every nonzero `c` with `‖c‖_∞ < √(q/2)` is a unit (`Nega64Units` (`73b67d9ffc41417f`), DR-022). Lean's executable ring is `RqC q 64` (`RqCRing` (`366404d6a6c51ff5`)). Its specification ring is `NegaQ q 64`.
- `E = F_q[√2]` with `(√2)² = 2`. 2 is a non-square modulo `q`, since `q ≡ 5 (mod 8)` (`nonSquare_v1`), and the smallest one (DR-022, computed). An element is `a_0 + a_1√2`, and `coord_a(a_0 + a_1√2) = a_a`. The conjugate of `a_0 + a_1√2` is `a_0 − a_1√2`, and `r̄` conjugates every coordinate of a vector `r` (`Fq2.conj`; `V1Conjugate` (`5fc7c9700ec6288e`)). Lean's `Fq2 q 2` names `√2` as `u` and the coordinates `Fq2.re` and `Fq2.im`. This document writes `√2` and keeps `u` for the accumulator's slack.
- An element of `R_q ⊗ E` is a pair `(y_0, y_1)` of ring elements and means `y_0 + y_1√2`. Each claim is such a pair.

### 2.3 Challenges and norms

- `‖x‖_∞` is `max_h |centre(cf_h(x))|` for `x ∈ R_q`, and the largest entry's for a vector (`RqC.infNorm`; `RqCNorms` (`6b15142d292764c8`)).
- `‖c‖_1` is `Σ_h |centre(cf_h(c))|`. `‖c‖_op` is the ℓ∞ operator norm of `x ↦ c·x`, and it is at most `‖c‖_1` (`NegaExpansion` (`65026fa7b301ede1`)).
- `C = [−2, 2]^64` is the set of ring elements whose every centred coefficient lies in `[−2, 2]` (`RqC.isChallenge`; `V1ChallengesC` (`61da6d78cc7ab003`)). `B_C = 2` is its half-width. `|C| = 5^64`, about `2^148.6` (DR-022, computed). Every `c ∈ C` has `‖c‖_op ≤ T = 64·2 = 128`, and the difference of two distinct challenges is a unit, since its centred coefficients are at most 4 (`Nega64StrongChallenges` (`2e903713e6fcb5d3`), `V1StrongChallenges` (`c035f3500e8757b8`)).

### 2.4 Multilinear notation

- `eq(x, y) = ∏_v (x_v y_v + (1 − x_v)(1 − y_v))` for `x, y ∈ E^ℓ` (`eqVal`).
- `f̃(X) = Σ_x eq(x, X)·f(x)` is the multilinear extension over `E` of a table `f` on `{0,1}^ℓ` (`VPoly.tabPoly`).
- `pow_i(β)` for `β ∈ R_q^t` is the product of the `β_v` over the bits `v < t` set in `i` (`Relations.pow`). `σ⃗ = (σ, σ², σ⁴, …, σ^{2^{t−1}})` for `σ ∈ R_q` (`sigmaVec`).
- `ct(x; y)` for `x ∈ E^6` and a pair `y = (y_0, y_1)` is `Σ_{h<64} eq(bits_6(h), x)·(cf_h(y_0) + cf_h(y_1)√2)` (`derivedClaim`). For `p ∈ R_q`, `ct(x; p)` is `ct(x; (p, 0))` (`ctAtC`). It is DR-015's `ct(ê(x)·y)`, the constant term after DR-003's twist (`ctAtC_eq`). For `X^64 + 1` the twist of `c` is `t_0 = c_0` and `t_h = −c_{64−h}` for `h > 0`, so that `ct(tw(c)·a) = Σ_h c_h·cf_h(a)` for `c ∈ F_q^64` and `a ∈ R_q` (`negaTwist`, `negaTwRC`).
- `χ_a(x) ∈ R_q` for `x ∈ E^6` and `a < 2` has `cf_h(χ_a(x)) = coord_a(eq(bits_6(h), x))` for `h < 64` (`eqLoEltC`). It is DR-015's `a(x)`, one coordinate at a time.
- `ê(x) ∈ E^64` for `x ∈ E^6` has entry `h` equal to `eq(bits_6(h), x)` (`eqLoC`). `e_t ∈ F_q^64` is the unit vector at `t < 64`.
- `X^{−t} = tw(e_t) ∈ R_q` is `1` at `t = 0` and `−X^{64−t}` otherwise, so `cf_0(X^{−t}·a) = cf_t(a)` for `a ∈ R_q` (`monoInvC`).
- A vector `C ∈ E^64` is `c_0 + c_1√2` with `c_0, c_1 ∈ F_q^64`. It multiplies a pair `y` as the ring twist's `tw(c_0) + tw(c_1)√2`, `C ⊙ y = (tw(c_0)·y_0 + 2·tw(c_1)·y_1, tw(c_0)·y_1 + tw(c_1)·y_0)` (`twRC`, `mulCoordC`; DR-027 section 3). `ctR(y) = cf_0(y_0) + cf_0(y_1)·√2` (`ctRC`), and `ctR(C ⊙ y) = Σ_{h<64} C_h·(cf_h(y_0) + cf_h(y_1)√2)` (`ctR_mulCoord`).
- `NC(y)` is the product of `y − a` over the integers `−b < a < b`, which is `(y + 1)·y·(y − 1)` at `b = 2` (`ncTheta`).

### 2.5 The constraint system

- The application is a CCS over `F_q` (`FqCCS`) with `2^ℓ` rows, one a lane (section 2.1), and `2^ℓz` columns. It has `s` sparse matrices `M_1, …, M_s`, each a list of cells `(row, col, v)`. It has terms `(c_T, S_T)`, each a coefficient and a list of matrix indices, and a state width `w` with `2w < 2^ℓz`. Lean numbers the matrices from 0 (`FqCCS.mats`), so `M_l` is Lean's matrix `l − 1`. An application with fewer rows is padded with empty rows (`FqCCS.padRows`; DR-030 section 3).
- `deg` is the length of the longest `S_T` (`FqCCS.degree`). `combine(y_1, …, y_s) = Σ_T c_T·∏_{l ∈ S_T} y_l` (`combineC`).
- An assignment `z ∈ F_q^{2^ℓz}` has `z_0 = 1`. It satisfies the CCS when `combine((M_1 z)_y, …, (M_s z)_y) = 0` for every row `y` (`FqCCS.satC`).
- Column 0 is the constant. Columns 1 to `w` are the input state and `w + 1` to `2w` the output state, both public (DR-014 decision 2). `M_l^priv` is `M_l` without its cells in public columns (`privCCS`).
- A step's public state is `state = (sIn, sOut) ∈ F_q^{2w}` (`LaneStatement.state`). Its public term at `y ∈ E^ℓ` is `P_l(state; y) = Σ eq(bits_ℓ(row), y)·v·state_{col−1}` over the cells `(row, col, v)` of `M_l` with `1 ≤ col ≤ 2w` (`pubValC`; DR-014 decision 3).
- The layout (`LaneLayoutC`; DR-030 section 1) gives each column `c` a width and, for each digit `i` below it, a lane `(k_i, t_i)`, coefficient `t_i` of element `k_i`. No lane holds two digits, and the constant column has width 0. v1's layout is DR-033's span layout from a head `h` (item 4, SuperNeo's packing; Lean `spanLayoutC`, `spanPlace`), with one span for each of the application's own columns, a lane or a field value. The lanes go in column order. Lane `λ` is coefficient `λ mod 64` of element `⌊λ/64⌋`. Column `c` with `1 ≤ c < h` takes lanes `41(c − 1)` to `41c − 1`, its digit `i` on lane `41(c − 1) + i`. Column `h + j` takes span `j`, on the lanes after `41(h − 1)` and the spans before it: a field span 41 lanes and a lane span one. So a field value may straddle two elements. Every other column has width 0, and so has a column whose lanes end past `64m`. The layout takes `⌈(41(h − 1) + L + 41F)/64⌉` elements for `L` lane spans and `F` field spans (`spanElements`), and a CCS may have more columns than `m`. At v1 the head is the block's first own column, 97,635, past `F'`'s (Lean `v1LaneBase`), and the reference layout puts every own column on a field span. Every element of `F_q` fits 41 balanced-ternary digits (`abs_centre_le_balReach41`). A lane span's column must hold `−1`, `0` or `1` in every valid witness for the prover to complete (`Block.FitsSpans`), and soundness takes nothing of the spans.
- A witness `w ∈ R_q^m` decodes to `z_0 = 1` and `z_c = Σ_i 3^i·cf_{t_i}(w_{k_i})` for `c ≥ 1` (`decodeLaneC`). The witness of an assignment is its encoding (`encodeLaneC`): lane `(k_i, t_i)` holds digit `i` of `centre(z_c)` in balanced ternary, and a lane that no column holds is 0. It decodes to `z`, and its coefficients lie in `{−1, 0, 1}` when every column's centred value fits its digits (`LaneEncodes` (`aa62ebfcb4eef1bb`); DR-010 item 2).
- The ring value of column `c` is `col_c(u, w) = u` for `c = 0` and `Σ_i 3^i·X^{−t_i}·w_{k_i}` otherwise (`colDigC`), so `cf_0(col_c(1, w)) = z_c` for every `c`. The ring value of row `y` of `M_l` is `ρ_l(u, w, y) = Σ v·col_c(u, w)` over the cells `(y, c, v)` of `M_l^priv` (`rowValC`; `LaneRowsAgree` (`1410a5033c0aded5`)). A scalar `v ∈ F_q` multiplies every coefficient.

### 2.6 The accumulator and its relation

An accumulator instance is `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)` (`LaneAccC`; DR-027 section 5, DR-030 section 3):

- `cm ∈ R_q^κ`, the commitment;
- `r = (r_lo, r_hi) ∈ E^ℓ₀ × E^ℓ₁`, the carried point;
- `λ⃗ ∈ E^ℓ₂`, `μ_0 ∈ E` and `K_1, …, K_s ∈ E^64`, the generators of its multipliers `G`;
- `Ŷ = (Ŷ_0, Ŷ_1) ∈ R_q^2`, the stacked claim at `r`, an element of `R_q ⊗ E`;
- `β ∈ R_q^t` and `e ∈ R_q`, Figure 2's relaxation;
- `u ∈ R_q`, DR-001's slack, the value of column 0.

Lean's specification holds the multipliers themselves, `(cm, r, G, Ŷ, β, e, u)` (`StackAccInst`). The executable accumulator holds their generators, and `toLaneAcc` computes `G` from them.

**The claims.** The claims of a witness `w ∈ R_q^m` with the slack `u ∈ R_q` at a point `r = (r_lo, r_hi) ∈ E^ℓ` are `s + 1` pairs (`laneValC`). Claim 0 is the witness's, at `r_hi`, and claim `l ≥ 1` is `M_l`'s, over the lane cube at the whole `r`. For `a < 2`,

```text
X_{0,a}(u, w) = Σ_{j<m}   coord_a(eq(bits_ℓ₁(j), r_hi)) · w_j
X_{l,a}(u, w) = Σ_{y<2^ℓ} coord_a(eq(bits_ℓ(y), r))     · ρ_l(u, w, y)
```

**The readings.** DR-015's final check reads `s + 2` values of the claims (DR-027 section 1). Reading `k` has a vector `C_{k,l} ∈ E^64` for each claim `l ≤ s`, and its value on claims `Y_0, …, Y_s` is `Σ_{l ≤ s} Σ_{h<64} C_{k,l,h}·(cf_h(Y_{l,0}) + cf_h(Y_{l,1})√2)` (`readCfC`). At a point `r_lo ∈ E^6` and the generators `μ_0` and `K` the vectors are (`laneCfOfC`):

- reading 0, `ê(r_lo)` on claim 0. Its value is `ct(r_lo; Y_0)`;
- reading `k` for `1 ≤ k ≤ s`, `e_0` on claim `k`. Its value is `ctR(Y_k)`, the constant terms;
- reading `s + 1`, `μ_0·ê(r_lo)` on claim 0 and `K_l` on claim `l ≥ 1`. Its value is `μ_0·ct(r_lo; Y_0) + Σ_{l ≥ 1} ctR(K_l ⊙ Y_l)`.

A reading's vectors on the claims it does not name are 0. Lean numbers `K` from 0, so `K_l` is Lean's `K (l − 1)`. Each `K_l` is a full vector of `E^64`, since the accumulator reads matrix claim `l` through a whole functional (DR-030 section 3; `readCf_laneCf_last`).

**The multipliers.** Reading `k` sits at the point `bits_ℓ₂(k)` (`binBits`), with `ℓ₂ = ⌈log₂(s + 2)⌉`. At `λ⃗ ∈ E^ℓ₂` the multipliers are `G_l = Σ_{k ≤ s+1} eq(λ⃗, bits_ℓ₂(k))·C_{k,l} ∈ E^64` for `l ≤ s` (`stackCfC`). The stacked claim of claims `Y` is `Σ_l G_l ⊙ Y_l` (`stackClaimC`), and its `ctR` is `Σ_k eq(λ⃗, bits_ℓ₂(k))` times reading `k`'s value (`ctR_stackClaim`; `StackTwistForms` (`97c51589a16409d1`)). An accumulator's `G` is these multipliers at its generators, with `r_lo` the first `ℓ₀` coordinates of its carried point.

**The relation.** The claim rows at `r` are, for `a < 2`,

```text
row_a(u, Ŷ, w) = coord_a(Σ_{l ≤ s} G_l ⊙ X_l(u, w)) − Ŷ_a
```

(`laneRowsC`). They are affine and have no constant term (`laneStackRow_affine`, `laneStackRow_zero`). A witness `w ∈ R_q^m` satisfies the instance with the key `A` and a bound `bound` when `A·w = cm`, `‖w‖_∞ ≤ bound` and `Σ_{a<2} pow_a(β)·row_a(u, Ŷ, w) = e`, over the rows of the private CCS (`LaneAccRel`). At `t = 1` the equation is `row_0 + β_0·row_1 = e`. The starting accumulator is all zero, its carried point and generators included. The zero witness satisfies it with bound 0 (`laneInitAcc`, `laneAccRel_zero`; `LaneRunDecides` (`1ff045cd672da563`)).

**The linear equation.** The relation's equation is one linear equation in the claims, `Σ_{l ≤ s, b < 2} ω_{2l+b}·X_l(u, w)_b = c_0`, with

```text
ω_{2l+b} = Σ_{a<2} pow_a(β) · M(G_l)_{b,a}
c_0      = e + Σ_{a<2} pow_a(β) · Ŷ_a
```

where `M(C)_{b,a} ∈ R_q` is the coefficient of `y_b` in coordinate `a` of `C ⊙ y`: `tw(c_0)` for `a = b`, `2·tw(c_1)` for `(b, a) = (1, 0)` and `tw(c_1)` for `(b, a) = (0, 1)` (`laneToLinC`, `mulCoordCoeffC`, `laneAccEq_iff_lin`; `LaneFSVerifyStep` (`0f65f1f4af072d62`)). The step's sum-check runs on this equation (Algorithm 2).

### 2.7 Sizes and challenges

| Symbol | v1 | Meaning |
|---|---|---|
| `κ` | 17 | rows of the commitment key `A ∈ R_q^{κ×m}` |
| `m` | `2^19` | the witness length in ring elements, v1's one size (DR-028, DR-030, DR-033) |
| `ℓ₀`, `ℓ₁`, `ℓ` | 6, 19, 25 | the coefficient, element and all variables of the sum-check, so the CCS has `2^25` rows |
| `ℓz` | 17 | the CCS's columns are `2^ℓz`. `F'`'s package has `2^17` (`vectors/lane_package/fprime_v1.json`), and Lean's theorems hold for every `ℓz` with `8 < 2^ℓz`, above 19 too (`LaneFPrimeV1` (`546b2837257b7846`)). The knowledge error reads the 25 rounds and the degree, not `ℓz` |
| `s`, `deg` | 4, 7 | the matrices and the degree of `F'`'s CCS, whose every row is `a·b + s^7 = c`, SuperNeo's gate `a·b − c + s^7 = 0`, with the terms `(1, [0, 1])`, `(−1, [2])` and `(1, [3, 3, 3, 3, 3, 3, 3])` (DR-032). Lean's profile `Params.v1` records the degree 7, and the binding route covers this shape at 236 units (`V1LaneBindShapes` (`b1ad819cf01cf6ad`)) |
| `ν` | 2 | `[E : F_q]`, the stacked claim's rows per instance |
| `s + 2` | 6 | readings per instance (`Params.v1.stackReads`) |
| `ℓ₂` | 3 | coordinates of `λ⃗`, `⌈log₂(s + 2)⌉` (`Params.v1.stackLam`) |
| `t` | 1 | entries of `β`, `⌈log₂ ν⌉` (`Params.v1.stackT`) |
| `b` | 2 | a fresh witness has `‖w‖_∞ ≤ b − 1` |
| `k` | 8 | elements of `E` in every round, `max(2b, deg + 1)` (`mergedKh`). Lean's `stackProofLen` takes it as both `kl` and `kh` |
| `L` | 64 | the most folds an accumulator takes, so the most steps in a run |

The values are `V1Words` (`65561515739d42f7`), `V1LaneSizes` (`e538f00985e16d81`) and `V1LaneProofLen` (`913775763561885e`). The step's challenges (`StackChallenges`) are `α ∈ E^ℓ`, `β_lo ∈ E^ℓ₀`, `γ ∈ E`, the sum-check's point `r' = (r'_lo, r'_hi) ∈ E^ℓ₀ × E^ℓ₁` (Lean's field `ρ`), `λ⃗ ∈ E^ℓ₂` (Lean's `lam`), and `σ, δ, α_f, c ∈ C` (Lean's `αF` for `α_f`).

## 3. Parameters

`vectors/params/v1.json` holds v1's profile, which `formal/scripts/params_vectors.lean` emits from `Params.v1` (`formal/ProtogaLattice/Implementation/Export/Parameters/Vectors.lean`). The table below is generated from it.

- `/words/5` is the degree `d = 1` of the rows the fold folds (`V1Words` (`65561515739d42f7`)). DR-027 keeps the words, so `/words/4`, `n = sν = 8`, still fixes `s = 4` at `ν = 2`.
- `/knowledge_errors/` is v1's step's, DR-030's on the lane cube. It spends 236 units over `E`, the lane front end's 233 and 3 for `λ⃗`, and 4 over `C`. Its knowledge error `Er` is between `235/2^128` and `237/2^128`, at most `236/q² + 4/5^64`, and its tree has `2^38·3·9^25` leaves, between `2^118` and `2^119` (`V1LaneKnowledgeErrors` (`23b1d42ec5b493e6`)). `Er` is about `2^−120.12` (computed).
- `/binding/error` is `ε_bind = 236/q² + 23/5^64`, which bounds the binding route's count `3/5^64 + 236/q²`. Its threshold `ε_bind + 2^−121` is below `3/2^121`, and with the cap `/binding/cap` the extractor makes fewer than 365 expected prover calls (`V1LaneBindArithmetic` (`be31d227992291e1`)). The threshold is about `2^−119.49`, and `2 + τM` about 346.09 (computed).
- `/sizes/` is the step's proof, 5,952 bytes, and its accumulator, 1,978 elements of `F_q` with the multipliers by their generators (`V1LaneSizes` (`e538f00985e16d81`), `V1LaneProofLen` (`913775763561885e`)).
- `/msis/chain/beta`, 16,777,216, is v1's largest Module-SIS bound. For an accepted tree of `L` folds at depth `d` with `d + L ≤ 64`, a valid strategy and the field and grid hypotheses of `V1LaneFoldChain` (`7d7a2d05d6a4d706`), `LaneChain.CollOK` bounds a node's nonzero collisions when every child subtree satisfies `AllZero`. A deepest node with a nonzero collision meets this condition. With `j` folds below it the bound is `6T(8192 + 128 j) ≤ 12,484,608`. If all collisions vanish, every fresh opening is valid and the extracted witness has bound `8192 + (64 − d) · 128`, or 16,384 at depth zero. The chain's instance `(17, 2^19, 64, q, 16777216)` (`V1MSIS` (`410b6d4adacd257a`)) is the IVC's knowledge soundness's (`V1LaneKnowledge` (`557dc938da5634d6`)).

Each parameter comes from a stated bit-security target in DR-012 and DR-022 (the field, the ring, `E`, `C` and `κ`, at 120 bits), DR-008, DR-022, DR-025 and DR-026 (the hash), DR-015 sections 4 and 5 (the step's words), DR-027 section 8 and "Dropping the refresh" (the step's knowledge error, `L` and the chain's bound), DR-030 section 4 (`κ`) and DR-033 item 5 (the size). `paper/checks/v1_security.py` and `paper/checks/merged_costs.py` compute the step's figures on the lane cube and assert that they equal `vectors/params/v1.json`. `v1_security.py` checks the size against the step's knowledge error: `2^21` is the largest key of a CCS of degree 7 on the lane cube at 120 bits, with `2^−120.01`, `2^22` gives `2^−119.96`, and v1's `2^19` gives `2^−120.12` (computed). It checks κ against the chain's bound, `/msis/chain/beta`: κ = 17 was the smallest rank at 120 bits on a key of `2^21`, where κ = 16 gave 116.60. On v1's key of `2^19` κ = 17 gives 137.27 bits in ADPS16's quantum model, and κ = 16 gives 126.14 and meets 120 on every bound, in the lattice estimator's three cost models (computed). v1 keeps κ = 17.

<!-- params -->
Generated by `formal/scripts/spec.py` from `vectors/params/v1.json` (schema `pgl-vectors/params/v1/v4`). Do not edit by hand: run `python3 scripts/spec.py --write` from `formal/`.

| Field | Symbol | Value | Meaning |
|---|---|---|---|
| `/words/0` | `q` | 18446744073709551557 | The prime modulus, `2^64 − 59` (`Params.words`, DR-007's parameter words). |
| `/words/1` | `N` | 64 | The ring degree, `R_q = ℤ_q[X]/(X^N + 1)` (DR-022). |
| `/words/2` | `κ` | 17 | The height of the commitment key `A`, for fresh and accumulated witnesses. |
| `/words/3` | `m` | 524288 | The witness length over `R_q`. |
| `/words/4` | `n` | 8 | The number of the matrices' claim rows: `s ν` for a CCS with `s` matrices (DR-010, DR-015). |
| `/words/5` | `d` | 1 | The degree of the rows the fold folds: `1` for DR-027's stacked rows at a point. |
| `/words/6` | `k` | 1 | Fresh instances per fold. |
| `/words/7` | `ν` | 2 | The degree of Π_NC's challenge field `F_{q^ν}` (DR-003). |
| `/words/8` | `L` | 64 | The most folds an accumulator takes, and so the most steps in a run: v1 has no refresh (DR-027). Lean's field is the folds between two boots, and v1 has no boot. |
| `/words/9` | `B` | 1 | The norm bound of fresh witnesses. |
| `/words/10` | `B_C` | 2 | The challenge box's half-width: coefficients in `[−B_C, B_C]`, so `\|C\| = (2B_C + 1)^N`. |
| `/words/11` | `T` | 128 | The expansion factor: every challenge has `‖c‖_op ≤ T`. |
| `/msis/fold/kappa` | `κ` | 17 | The fold's extraction (`Params.msis`), an MSIS instance: the rows of the key `A ∈ R_q^{κ × m}`. |
| `/msis/fold/m` | `m` | 524288 | The fold's extraction: the columns of `A`. |
| `/msis/fold/N` | `N` | 64 | The fold's extraction: the ring degree. |
| `/msis/fold/q` | `q` | 18446744073709551557 | The fold's extraction: the modulus. |
| `/msis/fold/beta` | `β` | 8388608 | The fold's extraction: the bound `‖v‖_∞ ≤ β` of a nonzero `v` with `A v = 0`, `2(k + 1)(2T)^k γ` at the largest fold output bound. |
| `/msis/chain/kappa` | `κ` | 17 | A run's chain, at every node of its extraction (`Params.chainMSIS`, within which the chain on the lane cube lies): the rows of `A`. |
| `/msis/chain/m` | `m` | 524288 | The chain: the columns of `A`. |
| `/msis/chain/N` | `N` | 64 | The chain: the ring degree. |
| `/msis/chain/q` | `q` | 18446744073709551557 | The chain: the modulus. |
| `/msis/chain/beta` | `β` | 16777216 | The chain: the bound `‖v‖_∞ ≤ β`, `8TΓ = 16LT²B` without a boot, v1's largest bound. |
| `/knowledge_errors/step` | `Er(step)` | 2^−120.11 | AFK22's `Er(k; N)` (`RoK.knowledgeError`) for DR-030's step on the lane cube (`Params.laneRoundList`): `α`, `β_lo`, `γ`, the sum-check's rounds and `λ⃗` out of `\|E\|`, then `σ`, `δ`, `α_f` and `c` out of `\|C\|`. |
| `/knowledge_errors/step_tree_size` | `K` | 592002888768137739728862012053127168 | The step's tree size `K = ∏_i k_i` (`RoK.treeSize`), the transcripts of a tree with its arities. |
| `/binding/error` | `ε_bind` | 2^−120.11 | The binding route's knowledge error for one step at v1's CCS, `U/\|E\| + 23/\|C\|` for `U` units of the front end and `λ⃗` (`Params.bindStepError`, whose part over `C` bounds the step's count of `(ν + t)/\|C\|`). |
| `/binding/threshold` | `τ` | 2^−119.49 | The extractor's threshold `ε_bind + 2^{−121}` (`Params.v1BindThreshold`). |
| `/binding/cap` | `M` | 321673174979949641242721308587843387392 | The extractor's search cap, `121 · 2^{121}` samples (`Params.v1BindCap`). |
| `/sizes/proof_bytes` | `bytes(π)` | 5952 | The step's proof in bytes on the lane cube (`Params.laneProofBits / 8`). |
| `/sizes/acc_elems` | `elems(acc)` | 1978 | The accumulator on the lane cube in elements of `F_q` (`Params.laneAccElems`). |

Each probability is shown as `2^−x`, where `x` is `−log₂` of the file's exact fraction rounded down to two decimals, so the shown bound is never below the true value.
<!-- /params -->

## 4. Encodings

`vectors/README.md` describes the JSON formats of the vector files.

### 4.1 Field elements and elements of `E`

A field element `x` is `LE_8(x)`, for its value in `[0, q)`. A decoder rejects 8 bytes whose value is `q` or more (`decodeCoeff`).

| Offset | Size | Content |
|---|---|---|
| 0 | 8 | `a_0`, the constant coordinate |
| 8 | 8 | `a_1`, the coefficient of `√2` |

An element `a_0 + a_1√2` of `E` is these 16 bytes (`encodeFq2`, `decodeFq2`).

### 4.2 Ring elements

A ring element is 512 bytes. Coefficient `h < 64` is at offset `8h`, 8 bytes (`RqC.encode`). `RqC.decode` rejects any other length and any word not below `q`. A vector of ring elements is the concatenation of its entries (`RqC.encodeVec`). Encodings are unique (`RqCCodec` (`ee93439aecddfd91`)).

### 4.3 The statement

The statement (`LaneStatement`) is absorbed into the transcript, not sent. Its fields are `pp`, `index`, `acc`, `fresh` and `state` (`laneStatementAbsorbs`).

| Label | Bytes | Field elements | Content |
|---|---|---|---|
| `pgl/pp` | 32 | 4 | `pp`, DR-011's digest (Algorithm 1) |
| `pgl/index` | 8 | 1 | `LE_8(index)`, the folds the input accumulator has taken |
| `acc/digest` | 32 | 4 | the input accumulator's digest (section 5.3) |
| `fresh/cm` | `512κ` | `κN`, 1088 at v1 | `fresh`, the fresh commitment |
| `pgl/state` | `16w` | `2w` | only when `w > 0`, the input state then the output state, `LE_8(x)` for each value `x` |

### 4.4 The proof

The proof is the payloads that the transcript absorbs after the statement, in order (`StackProofPayloads` (`7e4c69933198a3df`)). It carries no lengths. At v1 it has 5,952 bytes (`V1LaneProofLen` (`913775763561885e`); DR-030 section 3).

| Part | Offset at v1 | Size at v1 | Size | Content |
|---|---|---|---|---|
| coefficient rounds | 0 | 768 | `16·k·ℓ₀` | rounds 0 to `ℓ₀ − 1`, each the coefficients 0, 2, 3, …, `k` of its round polynomial |
| position rounds | 768 | 2432 | `16·k·ℓ₁` | rounds `ℓ₀` to `ℓ − 1`, over the elements' variables, each the coefficients 0, 2, 3, …, `k` |
| `v_1` | 3200 | 96 | `16·(s + 2)` | the fresh input's values, reading `k` at `16k` |
| `v_0` | 3296 | 96 | `16·(s + 2)` | the input accumulator's values |
| `Ŷ'_1` | 3392 | 1024 | `16N` | the fresh input's stacked claim, `Ŷ'_{1,0}` then `Ŷ'_{1,1}` |
| `Ŷ'_0` | 4416 | 1024 | `16N` | the input accumulator's stacked claim |
| `F` | 5440 | 512 | `8N·t` | `F_1, …, F_t`, DR-001's fold message |

The sizes at v1 are the terms of `stackProofLen` with `kl = kh = k`: 3,200 bytes of rounds, 192 of values, 2,048 of claims and 512 of `F` (`V1LaneSizes` (`e538f00985e16d81`)). `decodeStackProof` returns a proof exactly when its input has `stackProofLen` bytes and every word is below `q`, and each proof has one encoding (`StackProofEncoding` (`35a9141cfac627ac`)). The proof holds no multipliers: the verifier computes them. The golden circuit has degree 7, so `k = 8`, and `s = 2`, so 4 readings and `ℓ₂ = 2`. On the golden run's `m = 256` elements, 14 rounds, its proof has 4,480 bytes (`Poseidon2PositionRounds` (`fc2a6a03e938d95b`); `vectors/README.md`).

### 4.5 The accumulator and its digest input

The accumulator is not sent. Each verifier computes the output accumulator from the input one. The digest input (`laneAccBytes`) holds `(κ + 2 + t + 2)·N + 2(ℓ₀ + ℓ₁) + 2(ℓ₂ + 1) + 2sN` field elements, 1,978 at v1 (`V1LaneAccDigest` (`cbc1a704f791136d`); DR-030 section 3). It holds `G` by its generators `λ⃗`, `μ_0` and `K`, 520 elements at v1, beside the carried point, where `G` itself would take `2(s + 1)N = 640` (`V1LaneSizes` (`e538f00985e16d81`)).

| Field | Offset at v1 | Elements at v1 | Elements | Content |
|---|---|---|---|---|
| `cm` | 0 | 1088 | `κN` | the commitment |
| `r` | 1088 | 50 | `2(ℓ₀ + ℓ₁)` | the carried point, `r_lo` then `r_hi`, each element `a_0 + a_1√2` as `a_0` then `a_1` |
| `λ⃗` | 1138 | 6 | `2ℓ₂` | the generator `λ⃗`, as `r` |
| `μ_0` | 1144 | 2 | 2 | the generator `μ_0`, as `r` |
| `K` | 1146 | 512 | `2sN` | the generators `K_1, …, K_s`, each its 64 elements as `r` |
| `Ŷ` | 1658 | 128 | `2N` | the stacked claim, `Ŷ_0` then `Ŷ_1` |
| `β` | 1786 | 64 | `tN` | `β_0, …, β_{t−1}` |
| `e` | 1850 | 64 | `N` | the relaxation's error |
| `u` | 1914 | 64 | `N` | the slack |

### 4.6 The final proof

The final proof after `n ≥ 1` steps (`FinalProof`, DR-018 and DR-027) holds the running instance `U_n`, the accumulator that the last fold starts from, the last fresh instance `u_n` and the proof of its fold into `U_n`, and the witness of that fold's output `U_{n+1}`. Lean's `verify` takes these parts (`LaneIVC.verify`). Their bytes are a wire format of the Rust implementation, kind 14, version 1 (`crates/protogalattice/src/lifecycle/mod.rs`). Write `A` for the accumulator's element count (section 4.5), `P` for `stackProofLen` and `B = 8w + 8κN + P` for a bundle.

| Part | Size | Content |
|---|---|---|
| header | 5 | the bytes of `PGL`, the kind 14 and the version 1 |
| running | `8A` | `U_n`'s elements in section 4.5's order, `LE_8(x)` for each element `x` |
| input state | `8w` | `s_in`, `u_n`'s input state |
| bundle | `B` | `u_n`'s output state `s_out`, `8w`, its commitment, `8κN`, and the proof, `P` bytes (section 4.4) |
| witness | `8N·c` | `U_{n+1}`'s witness, `c` ring elements |

`c` is the elements that the assembly's columns reach on its layout, past which every honest witness is zero. On v1's layout, where the columns' lanes go in column order, they are the elements of the lanes of the assembly's live columns, the constant, the public states, `F'`'s and the block's own, 41 lanes each on the reference layout. The verifier takes `c` from its own assembly, never from the proof.

The bytes do not hold `n`. A decoder takes `n` from the caller, and `U_n`'s fold index is `n − 1`. It accepts exactly an input with that header, the length these parts give, and every word outside the proof below `q`. It takes the proof as its slice, undecoded, and Algorithm 3 decodes it. For the reference application at v1, `w = 4`, `κ = 17`, `A = 1,978`, `P = 5,952`, so `B = 14,688`, and `c = ⌈41 · 97,784 / 64⌉ = 62,643`, so the proof has `5 + 15,824 + 32 + 14,688 + 32,073,216 = 32,103,765` bytes after any number of steps (computed from the package's sizes, `vectors/lane_package/fprime_v1.json`; `vectors/ivc/ivc_v1.json` records the measured length). Nearly all of it is the witness, which v1 reveals (DR-002).

### 4.7 The compressed final proof

The compressed final proof (DR-028, sections 1 and 7, amended by DR-033's item 6) covers `k ≥ 1` runs of a transaction, each its own IVC under its own key, and each of `1` to `L = 64` steps. It has no last fold. It holds each run's `U_n` and its last fresh instance `u_n`, each run's fresh sum-check on `u_n`, and one argument for the runs' claims: each run's running claim at `U_n`'s point after two steps or more, then each run's fresh claim. Lean's compressed final verifier takes these parts (`CompressSetup.game`). Their bytes are a wire format of the Rust implementation, kind 15, version 1 (`crates/protogalattice/src/lifecycle/compressed/`). Write `s_c` for run `c`'s matrices, `R` for the first sum-check's rounds and `R_K` for the key sum-check's. A count or a length is one word, `LE_8(x)` with `x < q`, and an element of `E` is 16 bytes (section 4.1).

| Part | Size | Content |
|---|---|---|
| header | 5 | the bytes of `PGL`, the kind 15 and the version 1 |
| runs | `Σ_c (8A·[n_c ≥ 2] + 512κ + 8w)` | for each run in order, `U_n` as in section 4.6 after two steps or more, then `u_n`'s commitment, `κ` ring elements, and its input state |
| fresh sum-checks | `Σ_c 16ℓ(k_h + 1)` | for each run in order, `ℓ = ℓ₀ + ℓ₁` rounds of `k_h + 1` coefficients, the constant first |
| named values | `Σ 1024·(1 + s_c)` over the claims | for each claim in order, `Eval_K`, then `Eval_A` of each matrix, 64 elements of `E` each |
| `W`'s commitment | `8 + ` its length | its length, then Akita's encoding of the commitment |
| `V`'s commitment | `8 + ` its length | its length, then Akita's encoding of the commitment |
| sum-check | `8 + 64R` | `R`, then each round's coefficients 0 to 3 |
| values | `96` | `W`'s value at `ρ`, `V`'s 4 values, and the key's part |
| key sum-check | `8 + 48R_K` | `R_K`, then each round's coefficients 0 to 2 |
| key value | `16` | the key polynomial's value |
| opening | `8 + ` its length | its length, then Akita's batched opening of the key, `W` and `V` |

The bytes do not hold `k`, the steps, the matrices or the fresh sum-checks' shapes. A decoder takes the runs' keys and steps from the caller, in their order. After one step it reads no `U_n`, which is `u_⊥` (section 4.5), and `u_n`'s output state is never in the bytes, since Algorithm 6 computes it. It accepts exactly an input with that header, every part the runs' keys give, every word outside Akita's bytes below `q`, each commitment Akita's canonical encoding, which decodes and encodes again to the same bytes, and nothing left over. It takes the opening as its slice, and Akita's verifier reads it. `R`, `R_K` and the two commitments' lengths are in the bytes, since a decoder holds no verification key, and Algorithm 6 rejects any count other than the layout's. At v1 one run of two steps or more has `R = 27` and `R_K = 25`, on the row `(27, 28)` of `crates/protogalattice/src/compress/akita.rs`, a run of one step `R = 26` on `(26, 27)`, two or three runs of two steps or more take `(28, 29)`, four `(29, 29)`, five to seven `(29, 30)` and eight `(30, 30)`. Each one-step run contributes one claim. Each run of two or more steps contributes two claims. The general layout holds up to 32 fresh claims alone, or 31 claims including at most eight running claims. The direct one-step layout packs assignment columns instead. It permits up to 64 runs when the packed width fits a pinned row. Algorithm 6 rejects batches that exceed these limits (computed).

The proof of `vectors/compressed/` is one run of the reference application for 64 steps at v1. It has `5 + 24,560 + 3,600 + 10,240 + 2·(8 + 471) + 1,736 + 96 + 1,208 + 16 + (8 + 75,696) = 118,123` bytes, the table's parts in its order (measured, the offsets of `vectors/compressed/compressed_v1.json`). It takes the place of the last fold's output state and proof and of the witness, 32,073,216 of section 4.6's 32,103,765 bytes.

## 5. Transcript

### 5.1 The permutation and the duplex

The hash is Poseidon2 over `F_q`, DR-026's instance, which is SuperNeo's. It has width 16, the S-box `x^7`, 8 full rounds and 22 partial rounds (`Poseidon2.v1`; `SboxPermutation` (`df2bfa959de380f3`)). 22 is the larger of the reference's rule with its margin, 22, and the fewest partial rounds that keep ePrint 2026/1905's bound `7^(2.5·7 + 1.5 R_P)` at `2^128`, 19 (computed). Its round constants come from the reference's Grain LFSR for `q` at `(8, 22)` (`Poseidon2.grainConstants`). Its internal layer maps `x` to `y_i = Σ_j x_j + d_i x_i` with `d = [1, 2, −2, 3, −3, 4, −4, −5, 6, −6, 7, −7, 8, −8, 9, −9]` in `F_q`, and its external matrix uses `M_4 = circ(2, 3, 1, 1)`. `vectors/poseidon2/v1.json` holds them and a known-answer vector, from `paper/checks/poseidon2_params.py`, which also checks the reference's conditions on `d`.

The duplex (`Duplex.v1`) has a state of 16 field elements, a rate of 12 and a capacity of 4 (DR-008, The sponge):

1. It starts from a tag `(τ_0, τ_1)` with every element 0 except element 12, which is `τ_0`, and element 13, which is `τ_1`. `absorbPos` is 0 and `squeezePos` is 12 (`Duplex.init`).
2. To absorb a list, for each element `x`, it permutes and sets `absorbPos` to 0 if `absorbPos` is 12, adds `x` to element `absorbPos` and increases `absorbPos` by one. It then sets `squeezePos` to 12, so the next squeeze permutes first.
3. To squeeze one element, it permutes and sets both positions to 0 if `squeezePos` is 12, outputs element `squeezePos` and increases `squeezePos` by one. These steps are `RoK.Duplex.absorb` and `RoK.Duplex.squeeze`, with Poseidon2 answering each permutation call.

An absorb's payload enters as one element per 8 bytes, the value `W` of those bytes reduced modulo `q` (`Duplex.elemsOfBytes`). A request for `count` samples of one kind squeezes `count` times the kind's elements per sample (`sampleElems`). Kind 1 is a challenge of `C`, 5 elements (`kindC`; DR-023). Kind 2 is an element of `E`, 2 elements (`kindE`). Kind 3 is an element of `F_q`, 1 element (`kindF`). The sponge as a hash starts from a tag, absorbs a list and squeezes a number of elements (`Duplex.hash`).

### 5.2 Tags and domains

A tag is a constant of the parameter set (`Duplex.tag`). It is computed from a domain, the parameter words and an I/O pattern as follows:

1. The operations are an absorb under `pgl/domain` of the domain's bytes, an absorb under `pgl/params` of the 12 words, each word `p` as `LE_8(p)`, then the pattern.
2. In the pattern, an absorb's payload is `LE_8(count)` for its element count `count`, and a request's payload is its kind byte followed by `LE_4(count)` for its sample count `count` (`Duplex.absorbPattern`, `Duplex.squeezePattern`).
3. An operation's frame is its kind byte (1 for an absorb, 2 for a request), its label's length as one byte, its label's bytes, `LE_8(len)` for its payload's length `len`, and its payload (`Op.frame`). Frames read back uniquely (`FramesInjective` (`1087f3aa937f4ab6`)).
4. With `hs` the first 16 bytes of SHAKE256 of the frames, the tag is `(W(hs_0, …, hs_7) mod q, W(hs_8, …, hs_15) mod q)`.

The domain and the labels are not absorbed into the sponge. The tag binds them, the parameter words and every operation's length (DR-008).

| Use | Domain | Pattern |
|---|---|---|
| the step | `ProtogaLattice/v1/step/poseidon2` (`domainLabel`) | section 5.4 (`stackStepPattern`) |
| the accumulator digest | `ProtogaLattice/v1/acc/poseidon2` (`accDomainLabel`) | section 5.3 (`laneAccPattern`) |
| the public parameters | `ProtogaLattice/v1/pp/poseidon2` (`ppDomainLabel`) | Algorithm 1 (`ppPattern`) |
| the IVC's state hash | `ProtogaLattice/v1/ivc/poseidon2` (`StackIVC.ivcDomainLabel`) | section 5.6 (`StackIVC.statePattern`) |

All four tags take the instance's parameter words (`Params.words`), DR-007's `q, N, κ, m, sν, d, k, ν, L, B, B_C, T` with `d = 1`, where DR-007 names the fifth word `n`. At v1 they are `q, 64, 17, 2^19, 8, 1, 1, 2, 64, 1, 2, 128`, and for the golden circuit `q, 64, 17, 256, 4, 1, 1, 2, 64, 1, 2, 128` (`V1Words` (`65561515739d42f7`)). DR-027 keeps the words and the domains and changes the step's and the digest's patterns, so both tags change (DR-027 section 7). DR-028 and DR-031 change the words `m` and `κ`, so both change again. DR-030 changes `m` and `κ` once more, the rounds, which all have `k` elements and run over `ℓ₀ + ℓ₁` variables, and the digest's input, so both change once more, and DR-033 changes `m`, the rounds and the digest's input again (item 5). At v1 with `w = 0` the step's tag is `(5053108406132448126, 9194861601340991460)` and the digest's tag `(5608227817609446834, 8882037263987475139)` (`vectors/lane_fs/tags.json`, cases `v1_lane_step` and `v1_lane_acc`).

### 5.3 The accumulator digest

The digest of an accumulator is the hash, under the digest's tag, of its digest input (section 4.5) to 4 elements, written as 32 bytes (`laneHash`). The digest's pattern is an absorb under `acc/instance` of the input's element count, 1,978 at v1, then a request under `acc/digest` of 4 elements of `F_q` (`laneAccPattern`). The verifier computes the digest from the accumulator it holds and never reads it from the prover. At v1 it makes at most 166 permutation calls (`V1LaneSpongeCalls` (`7243f66bd9c84d01`)).

### 5.4 The step's I/O pattern

The step's transcript starts from the step's tag and runs these operations in order (`stackStepPattern` with `kl = kh = k`; DR-027 section 7, DR-030 section 3). An absorb's count is in field elements. A request's count is in samples, and the elements column gives what it squeezes.

| # | Operation | Label | Count, general | Count at v1 | Elements squeezed | Value |
|---|---|---|---|---|---|---|
| 1 | absorb | `pgl/pp` | 4 | 4 | | `pp` |
| 2 | absorb | `pgl/index` | 1 | 1 | | `index` |
| 3 | absorb | `acc/digest` | 4 | 4 | | the input accumulator's digest |
| 4 | absorb | `fresh/cm` | `κN` | 1088 | | `fresh` |
| 5 | absorb | `pgl/state` | `2w`, only when `w > 0` | absent | | `state` |
| 6 | request, kind 2 | `sum/alpha` | `ℓ` | 25 | 50 | `α` |
| 7 | request, kind 2 | `sum/beta` | `ℓ₀` | 6 | 12 | `β_lo` |
| 8 | request, kind 2 | `sum/gamma` | 1 | 1 | 2 | `γ` |
| 9 | for each round `i < ℓ`, absorb | `sum/round` | `2·k` | 16 | | round `i`'s message |
| 10 | then request, kind 2 | `sum/r` | 1 | 1 | 2 | `r'_i` |
| 11 | absorb | `sum/values` | `4(s + 2)` | 24 | | `v_1`, then `v_0` |
| 12 | request, kind 2 | `sum/lambda` | `ℓ₂` | 3 | 6 | `λ⃗` |
| 13 | absorb | `sum/claims` | `4N` | 256 | | `Ŷ'_1`, then `Ŷ'_0` |
| 14 | request, kind 1 | `fold/sigma` | 1 | 1 | 5 | `σ` |
| 15 | request, kind 1 | `fold/delta` | 1 | 1 | 5 | `δ` |
| 16 | absorb | `fold/F` | `tN` | 64 | | `F` |
| 17 | request, kind 1 | `fold/alpha` | 1 | 1 | 5 | `α_f` |
| 18 | request, kind 1 | `fold/c` | 1 | 1 | 5 | `c` |

At v1 with `w = 0` the pattern has 65 operations, 4 absorbs and 3 requests, 25 rounds of 2 operations and 8 more, and a transcript with it makes at most 177 permutation calls (`V1LaneSpongeCalls` (`7243f66bd9c84d01`)). The values come after `r'` and before `λ⃗`, the claims after `λ⃗` and before `σ`, so the prover fixes its values before `λ⃗` and its claims before `σ` (`laneChallenges_order`, `LaneFSVerifyStep` (`0f65f1f4af072d62`), DR-027, The review, risk 1). `laneChallenges` derives the challenges from the statement and the proof. Compiled code runs `laneChallengesS`, which hashes the transcript as it grows and gives the same challenges (`laneChallenges_eq_laneChallengesS`).

### 5.5 Samplers

- An element of `E` from the elements `(x_0, x_1)` is `x_0 + x_1√2` (`sampleE`, `sampleEs`).
- A challenge of `C` from the elements `x_0, …, x_4`, lane 0 least significant, has `cf_h = d_h − 2`, where `d_h` is digit `h` in base 5 of `(Σ_k x_k q^k) mod 5^64` (`sampleChallenge`, `challengeOfDraw`; `DrawInC` (`8bdd1e6edee38bad`), `SamplersInSets` (`40639c879f170722`); DR-023). From uniform elements its law is within `2^−173` of the uniform law on `C`, and no set of challenges is more than `1 + 2^−171` times as likely as under it (`V1DrawLaw` (`cfd66e1ced39b320`)).

### 5.6 The state hash

The IVC's state hash (`LaneIVC.stateHash`, DR-018 and DR-027) is the sponge as a hash under its own tag. Its input is `F'`'s key, its `pp`'s 4 elements (`LaneIVC.ppElems`), the step count `i`, `z_0`, `z_i`, then the running instance's digest (section 5.3), 4 elements, in this order (`LaneIVC.stateElems`). Its pattern is an absorb under `ivc/state` of `9 + 2·zw` elements, then a request under `ivc/digest` of `w` elements of `F_q` (`StackIVC.statePattern`). Here `zw` is the application's state width and `w` is `F'`'s. The hash is the `w` squeezed elements. At v1, `zw = 4` and `w = 4`, so it absorbs 17 elements. The running instance starts at the zero accumulator (`laneInitAcc`). Two inputs with one hash and step counts below `q` give a collision of DR-008's sponge under the state hash's tag or of the accumulator digest on two different accumulators (`LaneIVCTargets` (`cb8b0db0c0e73724`)).

## 6. Algorithms

The step's hashes are the step's tag and the digest's tag at the instance's parameter words, the CCS's sizes, its degree and its state width (`laneHash`, `LaneIVC.xof`). Algorithms 2 to 5 take them as given.

### Algorithm 1. Setup

**Input.** A 32-byte seed, `κ`, `m`, the CCS, the layout's head and spans (section 2.5) and the parameter words.

**Output.** The commitment key `A ∈ R_q^{κ×m}` and `pp`, 32 bytes.

**Steps.**

1. For each `i < κ` and `j < m`, let `in` be the ASCII bytes of `ProtogaLattice/v1/ajtai/shake128-reject64`, then the seed, then `LE_4(i)`, then `LE_8(j)`. Let `out` be the first `8 · 84 = 672` bytes of SHAKE128 of `in`, and `w_k = W(out_{8k}, …, out_{8k+7})` for `k < 84`.
2. For each `h < 64`, set `cf_h(A_{i,j})` to the `h`-th of `w_0, …, w_83` that is below `q`, counting from 0, and to 0 when fewer than `h + 1` of them are.
3. Let the CCS's words be its rows `2^ℓ`, its columns `2^ℓz`, `s` and the number of terms. Then for each term, its coefficient, the length of `S_T` and the entries of `S_T`, with the matrices numbered from 0. Then for each matrix in Lean's order, its number of cells and each cell's row, column and value in list order. Then `w`, only when `w > 0`.
4. Let the layout's words be its head, then for each span in order 0 for a lane span and 1 for a field span (`spanWords`).
5. Let the digest's input be the seed as 8 words, the value `W` of each 4 bytes in order, then `κ` and `m`, then the CCS's words, then the layout's words, each reduced modulo `q`.
6. Let the tag have the domain `ProtogaLattice/v1/pp/poseidon2`, the parameter words and the pattern of an absorb under `pp/setup` of 10 elements, an absorb under `pp/ccs` of the CCS's word count, an absorb under `pp/layout` of the layout's word count, and a request under `pp/digest` of 4 elements of `F_q`.
7. Set `pp` to the 4 elements of the hash of the digest's input under that tag, each element `x` as `LE_8(x)`.

**Rejects.** None. A decider key holds the seed and the CCS together with a proof that `2w` is below the CCS's columns (`DeciderKey.two_w_lt`).

**Source.** Lean `setupId`, `keyInput`, `keyWords`, `keyStream`, `keyElement`, `deriveKey`, `seedWords`, `ccsWords`, `spanWords`, `ppPattern`, `ppDigest`, `LaneIVC.key` and `LaneIVC.pp`, at `m = 2^ℓ₁` (`Foundations/Ring/Rq/Setup.lean`, `Implementation/IVC/Verifier/Key/DeciderKey.lean`, `Spec/IVC/Scheme/V1.lean`). Targets `KeyFromSeed` (`84896af3edd64370`) and `PPBindsSetup` (`05580c929ce31aa4`). DR-011 items 1, 2 and 4, and DR-014 decision 5. Vectors `vectors/golden/poseidon2/setup.json`.

### Algorithm 2. Step prover

**Input.** The step's hashes, the CCS, its layout, the key `A`, `pp`, the run's state and a fresh witness `w_1 ∈ R_q^m`. The run's state is an accumulator `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`, its witness `w_0` and its `index`. `w_1` is the encoding of an assignment `z` that satisfies the CCS (section 2.5), and `w_0` satisfies the accumulator's relation (section 2.6).

**Output.** The statement, the proof's bytes and the next run state.

**Steps.**

1. Set `fresh = A·w_1` and `state = (z_1, …, z_{2w})`. The statement is `(pp, index, (cm, r, λ⃗, μ_0, K, Ŷ, β, e, u), fresh, state)`.
2. Run rows 1 to 8 of section 5.4 to get `α`, `β_lo` and `γ`.
3. Compute the accumulator's linear equation `(ω, c_0)` from its generators (section 2.6). Let `Q(X) = eq(X, α)·(NC(w̃_1(X)) + γ·F(X)) + γ²·Acc(X)` on the lane cube `{0,1}^ℓ`, with `X = (X_lo, X_hi)`, where:
   - a witness `w` read as a table maps lane `(bits_6(h), bits_ℓ₁(j))` to `cf_h(w_j)`;
   - `F(X) = combine(f̃_1(X), …, f̃_s(X))`, where `f_l` maps row `bits_ℓ(y)` to `(M_l z)_y` for the whole matrix `M_l`, public cells included, and `z` is the decoding of `w_1` with its public columns set to `state` (`pubZC`);
   - `Acc(X) = Σ_{a<2} K̃_{0,a}(X_lo)·ẽ_a(r_hi; X_hi)·w̃_0(X) + Σ_{1 ≤ l ≤ s, a < 2} ẽ_a(r; X)·Ṽ_{l,a}(X)`;
   - `K_{0,a}` maps `bits_6(h)` to `ct(β_lo; ω_a·X^h)`, and `V_{l,a}` maps row `bits_ℓ(y)` to `ct(β_lo; ω_{2l+a}·ρ_l(u, w_0, y))` (`laneVTab`);
   - `ẽ_a(y; ·)` is the extension of `x ↦ coord_a(eq(x, y))`, on the elements' variables at `r_hi` and on the whole cube at `r`.
4. For each round `i < ℓ`, set `g_i(ξ) = Σ_x Q(r'_0, …, r'_{i−1}, ξ, x)` over `x ∈ {0,1}^{ℓ−i−1}`. Absorb its coefficients 0, 2, 3, …, `k` under `sum/round` and request `r'_i` under `sum/r`. For an honest input the sum of `Q` over `{0,1}^ℓ` is `γ²·v_acc` (Algorithm 3, step 5; `cubeSum_laneQ_of_valid`, `cubeSum_laneAccPoly_sub_vAccL`).
5. For `l ≤ s`, set claim `l` of each instance at `r'`, the pairs `Y'_{1,l} = X_l(1, w_1)` and `Y'_{0,l} = X_l(u, w_0)` of section 2.6 with `r'` in place of `r`.
6. Compute the weights `μ'_0` and `K'` (Algorithm 3, step 9) and the readings `C_k` at `(r'_lo, μ'_0, K')` (section 2.6). Set `v_{1,k}` to reading `k`'s value on `Y'_1` and `v_{0,k}` to its value on `Y'_0`, for `k ≤ s + 1`. Absorb `v_1`, then `v_0`, under `sum/values`, and request `λ⃗` under `sum/lambda`.
7. Set `G'_l = Σ_{k ≤ s+1} eq(λ⃗, bits_3(k))·C_{k,l}` and the stacked claims `Ŷ'_1 = Σ_l G'_l ⊙ Y'_{1,l}` and `Ŷ'_0 = Σ_l G'_l ⊙ Y'_{0,l}`. Absorb `Ŷ'_1`, then `Ŷ'_0`, under `sum/claims`.
8. Request `σ` and `δ`. Set `F_1 = ⋯ = F_t = 0`, since both stacked rows of the honest input vanish at `r'` (DR-027 section 4).
9. The proof is the messages, `v_1`, `v_0`, `Ŷ'_1`, `Ŷ'_0` and `F`, encoded as in section 4.4.
10. Derive every challenge from the statement and the proof (section 5.4). The next run state is Algorithm 3's output accumulator, the witness `w_0 + c·w_1` and `index + 1`.

**Rejects.** None.

**Source.** Lean `laneHonestStep`, `laneFsProof`, `laneFsProve`, `laneHonestClaimsC`, `laneScC`, `laneVPoly`, `laneVTab`, `laneValC`, `pubZC`, `laneCfC`, `readCfC`, `stackCfC`, `mulCoordC` and `encodeLaneC` (`Implementation/Folding/Lane/Computation/Run.lean`, `Implementation/Folding/Lane/Computation/Step.lean`, `Implementation/Folding/Lane/Computation/Prover.lean`, `Implementation/Folding/Lane/Computation/Verifier.lean`, `Implementation/Folding/Lane/Computation/Layout.lean`, `Implementation/Folding/Stack/Computation/Reads.lean`, `Spec/Folding/Lane/FrontEnd.lean`). Targets `LaneFSHonest` (`01705f719bfd6b9e`), `LaneFSVerifyStep` (`0f65f1f4af072d62`) and `LaneScheduleComplete` (`07a81ac2414b0f13`). DR-015 sections 2 and 6, DR-027 sections 2, 4 and 7, DR-030 section 3, and DR-014 decision 6. Vectors `vectors/lane_fs/step.json`, `vectors/lane_run/run.json` and `vectors/lane_golden/poseidon2/run.json`.

### Algorithm 3. Step verifier

**Input.** The step's hashes, the CCS, `b`, `L`, a statement `(pp, index, (cm, r, λ⃗, μ_0, K, Ŷ, β, e, u), fresh, state)` and the proof's bytes `bs`.

**Output.** The output accumulator and `index + 1`, or a reason to reject.

In the IVC, `index` is the folds the running accumulator has taken, `n − 1` at the last fold of a run of `n` steps, so step 1 caps a run at `L` steps.

**Steps.**

1. If `index ≥ L`, reject.
2. If `bs` does not have `stackProofLen` bytes, reject.
3. Decode `bs` (section 4.4) into the messages, `v_1`, `v_0`, `Ŷ'_1`, `Ŷ'_0` and `F`. If a word is not below `q`, reject.
4. Derive `α`, `β_lo`, `γ`, `r'`, `λ⃗`, `σ`, `δ`, `α_f` and `c` by running section 5.4's operations on the statement, with the input accumulator's digest of section 5.3, and on the decoded proof.
5. Compute the input accumulator's `G` from its generators, and its linear equation `(ω, c_0)` (section 2.6). Set `v_acc = ct(β_lo; c_0)` and the first round's claim `ψ_0 = γ²·v_acc`.
6. For each round `i < ℓ` with message `(g_{i,0}, g_{i,2}, …, g_{i,k})`, set `g_{i,1} = ψ_i − 2·g_{i,0} − (g_{i,2} + ⋯ + g_{i,k})` and `ψ_{i+1} = g_i(r'_i)`.
7. Compute the final value on the values, with the public term at the whole point:

   ```text
   V    = eq(α, r') · (NC(v_{1,0}) + γ · combine(D'_1, …, D'_s)) + γ² · v_{0,s+1}
   D'_l = v_{1,l} + P_l(state; r')
   ```

8. If `ψ_ℓ ≠ V`, or `ctR(Ŷ'_1) ≠ Σ_{k ≤ s+1} eq(λ⃗, bits_3(k))·v_{1,k}`, or `ctR(Ŷ'_0) ≠ Σ_{k ≤ s+1} eq(λ⃗, bits_3(k))·v_{0,k}`, reject.
9. Compute the weights of the input's equation at `r'`, with `r = (r_lo, r_hi)` the input's carried point:

   ```text
   μ'_0      = Σ_{a<2} K̃_{0,a}(r'_lo) · ẽ_a(r_hi; r'_hi)
   K'_{l,h}  = Σ_{a<2} ẽ_a(r; r') · ct(β_lo; ω_{2l+a}·X^h)      for 1 ≤ l ≤ s and h < 64
   K̃_i(x)   = ct(β_lo; (ω_i·χ_0(x), ω_i·χ_1(x)))
   ẽ_0(y; x) = (eq(y, x) + eq(ȳ, x)) / 2
   ẽ_1(y; x) = (eq(y, x) − eq(ȳ, x)) / (2√2)
   ```

10. Fold at `d = 1` the input accumulator `(cm, Ŷ'_0, σ⃗, 0, u)` with the fresh input `(fresh, Ŷ'_1)`. The output is `cm* = cm + c·fresh`, `r* = r'`, the generators `λ⃗`, `μ'_0` and `K'`, `Ŷ* = Ŷ'_0 + c·Ŷ'_1`, `β*_v = σ^{2^v} + α_f·δ^{2^v}` for `v < t`, `e* = Σ_{v<t} α_f^{v+1}·F_{v+1}` and `u* = u + c`, with `index + 1`. At `t = 1`, `β*_0 = σ + α_f·δ` and `e* = α_f·F_1`. The output's generators give the multipliers `G'` with which the claims were stacked (`laneCfOf_wtC`).

**Rejects.** The verifier checks these reasons in this order (`RejectReason`, with the vector files' names):

1. `indexAtCap` (`index_at_cap`), at step 1.
2. `length`, at step 2.
3. `nonCanonical` (`non_canonical`), at step 3.
4. `finalCheck` (`final_check`), at step 8, for any of its three checks.

The recovered round polynomials meet every round's sum by construction, so the verifier checks the final value and the two checks of `λ⃗` only. The final value reads `v_{1,0}, …, v_{1,s}` and `v_{0,s+1}`, and the checks of `λ⃗` read all `2(s + 2)` values (DR-027, The review, risk 3). Besides the transcript and the output, the verifier reads the stacked claims only through `ctR`, and it does not check `F`. So a changed `F`, or a changed coefficient of `Ŷ'_1` other than the constant ones, is accepted with another output, which the honest witness does not satisfy (`vectors/lane_fs/step.json`, cases `F_changed` and `Y_coefficient_changed`). An honest prover sends `F = 0`. DR-015's Open section records that `F` is zero in every accepted run except with probability at most `(7 + 3)/|C|` at that record's 8 claim rows and `t = 3`, a finding of its reviews (not checked against Lean, and not repriced at the stacked step's 2 rows and `t = 1`).

**Source.** Lean `laneFsCheck`, `laneFsVerify`, `decodeStackProof`, `laneChallenges`, `laneHolds`, `roundClaim`, `roundPoly`, `laneToLinC`, `vAccLC`, `laneFinalVC`, `ctRC`, `kTildeLC`, `kCoeffLC`, `eTildeC`, `laneWt0C`, `laneWtKC`, `laneOut`, `pointFoldInput` and `execVerifier` (`Implementation/Folding/Lane/Computation/Step.lean`, `Implementation/Folding/Lane/Computation/Verifier.lean`, `Implementation/Folding/Stack/Computation/Step.lean`, `Implementation/Folding/Stack/Computation/Acc.lean`, `Implementation/Folding/Stack/Computation/Reads.lean`, `Implementation/Transcript/FiatShamir/Rounds.lean`, `Implementation/Folding/Merged/Computation/Verifier.lean`, `Proofs/Folding/Merged/Fold.lean`, `Implementation/Folding/SlackFold/Computation/Basic.lean`). Targets `LaneFSVerifyAccepts` (`9dec3d6392464db2`), `LaneFSVerifyStep` (`0f65f1f4af072d62`), `LaneFSRejectsLength` (`b63ccd3771efbefc`), `MergedRoundMessages` (`b5d66c1daa6ed0fc`), `MergedConjugate` (`64a819ed2f86a6b6`) and `LaneFSHonest` (`01705f719bfd6b9e`). DR-015 sections 2 and 3, DR-027 sections 2, 4, 5 and 7, DR-030 section 3, DR-014 decision 3 and DR-007's round messages. Vectors `vectors/lane_fs/step.json` and `vectors/lane_fs/step_reject.json`.

### Algorithm 4. Final check

**Input.** The CCS, its layout, the key `A`, a bound, an accumulator `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)` and a witness `w ∈ R_q^m`.

**Output.** Accept or reject.

**Steps.**

1. Compute `G` from the generators, and the claims `X_l(u, w)` at `r` for `l ≤ s` over the private CCS (section 2.6).
2. Compute `row_a(u, Ŷ, w)` for `a < 2` (section 2.6).
3. Accept when `A·w = cm`, `Σ_{a<2} pow_a(β)·row_a = e` and every centred coefficient of every `w_j` has absolute value at most the bound.

**Rejects.** Lean evaluates the clauses in this order and returns one verdict:

1. The opening, `A·w ≠ cm`.
2. The equation, `Σ_{a<2} pow_a(β)·row_a ≠ e`.
3. The norm, `‖w‖_∞` above the bound.

The check accepts exactly the accumulators in section 2.6's relation (`LaneDecideAgrees` (`32c0b1e776c98b94`)). Every honest run of at most `L` steps passes it at the bound `n·T·(b − 1)`, which is `128n ≤ 8192` at v1 (`LaneRunDecides` (`1ff045cd672da563`)). The IVC checks the last fold's output at that bound (Algorithm 5).

**Source.** Lean `laneDecide`, `laneRowsC`, `laneValC`, `colDigC` and `laneInitAcc` (`Implementation/Folding/Lane/Computation/Decide.lean`, `Implementation/Folding/Lane/Computation/Prover.lean`, `Implementation/Folding/Lane/Computation/Layout.lean`). Targets `LaneDecideAgrees` (`32c0b1e776c98b94`), `LaneRunDecides` (`1ff045cd672da563`). DR-027 section 5, DR-030 section 3 and DR-015 section 7. Vectors `vectors/lane_run/decide_reject.json` and `vectors/lane_golden/poseidon2/decide_reject.json`.

### Algorithm 5. IVC verifier

**Input.** The parameter words, `κ`, `t`, `b`, `L`, `T`, the IVC key `(seed, CCS)`, the number of steps `n`, the start `z_0` and the final state `z_n` in `F_q^zw`, and the final proof's bytes or none. The CCS is the assembly of Lean's circuit `F'` with the application's block, on v1's layout. The verifier builds it itself from Lean's package and its own copy of the block, never from the prover (Rust's `LaneIvcKey::new`).

**Output.** Accept, or a reason to reject.

**Steps.**

1. Reject if either `z_0` or `z_n` has a length other than the IVC key's state width `zw`.
2. If `n = 0`, accept when there is no proof and `z_n = z_0`, and reject otherwise.
3. If there is no proof, reject.
4. Decode the final proof (section 4.6). If it does not decode, reject.
5. Derive `pp` and `A` from the IVC key by Algorithm 1 (`LaneIVC.pp`, `LaneIVC.key`), and the step's hashes at the CCS's sizes, degree and state width (`LaneIVC.xof`).
6. If the bundle's output state `s_out` is not the state hash of `(pp, n, z_0, z_n, U_n)` (section 5.6), reject.
7. Run Algorithm 3 on the CCS, the statement `(pp, n − 1, U_n, the bundle's fresh commitment, (s_in, s_out))` and the proof. If it rejects with reason `e`, reject. Otherwise call its output accumulator `U_{n+1}`.
8. If Algorithm 4 rejects `U_{n+1}` with the proof's witness at the bound `n·T·(b − 1)`, reject.
9. Accept.

The verifier runs Algorithm 3 once, on the last step, and the final check's bound depends on `n` alone. Each step before ran the fold verifier in `F'`'s rows, together with the state hash of the step's input. At step `i ≥ 1`, `F'` runs Algorithm 3 on the fold of `u_i` into `U_i` at fold index `i − 1`, which it checks is below `L = 64`, and at step 0 it folds nothing, so `U_1` is the zero accumulator (`LaneFPrimeV1` (`546b2837257b7846`)). `F'` takes `z_{i+1}` as an input. The application's step is a block of rows `a·b + s^7 = c` in `StepBuilder`'s layout (DR-032), which the assembly puts after `F'`'s rows, on `F'`'s columns of `z_i` and `z_{i+1}` and on new columns past `F'`'s for its own (`assemble`, DR-018 Phase 9). `F'`'s CCS with no application and the witness program that fills it are Lean's package (`vectors/lane_package/`). Rust's assembler takes `F'`'s CCS and the block's cells, and appends to each matrix the block's cells in order, cell `(r, c, v)` on row `first_row + r` with value `v`. Its column is `0` for `c = 0`, `zi_column + c − 1` for `1 ≤ c ≤ 8` and `first_column + c − 9` after.

Rust derives `zi_column`, `first_column` and `first_row` from the package. `zi_column` is `1 + 2w`, then the input slot's head (the two state hashes `h_in` and `x`, the key and `i`), then `w` for `z_0`. `first_column` is `1 + 2w` plus `F'`'s columns, its inputs and its own. `first_row` is one past the last row of `F'`'s CCS that has a cell. `vectors/lane_package/fprime_v1.json`'s interface names the same three, 26, 97,635 and 93,862 at v1. Lean proves them 26, `v1LaneFirstColumn` and `v1LaneFirstRow` (`v1_laneFirstColumn`, `v1_laneFirstRow`): 97,635 and 93,862. `F'` has 93,783 columns by 93,854 rows, and its inputs take 3,843 columns (`laneFprimeOn_v1_sized`, `laneInSlot_width_v1`). A block fits v1 with at most 33,460,570 rows, `2^ℓz − 97,635` own columns, 33,437 on the package's `2^17`, one span an own column, and its spans at most 29,551,438 lanes, one a lane span and 41 a field span, past `F'`'s 4,002,994 (`v1LaneFits_room`; `LaneFPrimeV1` (`546b2837257b7846`)). Lean gives `first_row` as `4 + 4 + |fRows|`, the link rows and `F'`'s rows. The two definitions of `first_row` differ. At v1 Rust's test `tests::lane_ivc::ivc_lane_base_case_is_leans` checks that they agree. The assembler rejects a block unless, in each matrix, every cell comes before the next by row and then by column, every value is nonzero, every column is below `9 + k` for `k` own columns and every row is below the block's used rows, and unless `first_row` plus the used rows is at most `2^ℓ` and `first_column + k` at most `2^ℓz`.

For every block of cells `C` that meets these invariants and fits, Lean proves three things at v1. The assembly on cells that Rust performs (`assembleCells`) of `F'` alone, which `ccs.bin` holds by `xc_alone_v1`, widened to `2^ℓz ≥ 2^17` columns, is the CCS of `v1LaneBase seed (Block.ofCells C) spans`, the IVC with the block the cells define on spans that fit (`V1LaneAssembly` (`6cf511bfeb3adb7c`), from `v1_laneAssembleCells`), and a witness is valid for that IVC exactly when the block's cells hold at `(1, z_i, ω)` (`Block.valid_ofCells`). The block fits, so that IVC is knowledge sound from (A1) and `Closed` on any spans (`V1LaneKnowledge` (`557dc938da5634d6`)) and complete when every lane span's column holds `−1`, `0` or `1` (`V1LaneComplete` (`75dd19bec68778bb`)). Together they cover any application that Rust attaches on its spans, though Lean never sees it. These targets hold at v1's `2^19` elements for every `ℓz`, and `pgl-lane-package` emits `F'` at `ℓz = 17`. Rust's assembly widens that package's columns to the least `2^ℓz` that holds the block's, and `F'` alone on those columns is that widening, with the same rows, cells and terms (`v1LaneAlone_eq_padCols`). That Rust's code computes `assembleCells` is tested, not proved (`AUDIT.md`, "What the verifier must do with attacker bytes").

**Rejects.** The verifier checks these reasons in this order (`StackIVC.IVCReject`, and Rust's `lane_ivc::IvcReject`):

1. Wrong endpoint width, at step 1 (`IvcReject::StateWidth` in Rust).
2. `steps`, at steps 2 and 3.
3. `encoding`, at step 4.
4. `outputHash` (`output_hash`), at step 6.
5. `step` with Algorithm 3's reason, at step 7.
6. `finalCheck` (`final_check`), at step 8.

Lean's `verify` takes the final proof's parts, so it has no `encoding`. Its types give `z_0` and `z_n` exactly `zw` elements, so it needs no step 1. An implementation that takes the states as sequences needs step 1: the state hash's absorb counts only `2·zw`, so without it a proof for `(z_0, z_n)` also verifies for the same elements split at another point. With one width the tag binds it, and a proof for `zw` elements verifies at no other width unless DR-008's sponge collides across tags. A run of more than `L` steps has a last fold at index `n − 1 ≥ L`, so step 7 rejects it with `index_at_cap`, and the verifier needs no check of `n ≤ L` of its own (`LaneIVC.finalCheck`). The step verifier gives no knowledge guarantee without step 8, which opens the witness. Lean proves three things of the executable verifier (`LaneIVCTargets` (`cb8b0db0c0e73724`)). It accepts exactly what HyperNova's Construction 2 accepts over v1's step with that final check. It accepts every honest run of at most `L` steps whose witnesses are valid along it. It accepts one honest step with a valid witness, which starts the extraction. A witness is `z_{i+1}` and the block's own columns, valid when the block's rows hold. At v1 both hold for every block that fits, and the reference application fits and has a valid witness at every `z_0` (`V1LaneComplete` (`75dd19bec68778bb`)).

**Source.** Lean `LaneIVC.verify`, `StackIVC.IVCReject`, `LaneIVC.stateHash`, `LaneIVC.finalCheck`, `DeciderKey`, `assembleCells` and `v1LaneBase` (`Spec/IVC/Scheme/V1.lean`, `Spec/IVC/Scheme/StackV1.lean`, `Implementation/IVC/Verifier/Key/DeciderKey.lean`, `Implementation/Circuits/Assembly/Assembly.lean`, `Implementation/Circuits/Lane/Package.lean`, `Proofs/FPrime/V1.lean`). Targets `V1LaneAssembly` (`6cf511bfeb3adb7c`), `LaneFPrimeV1` (`546b2837257b7846`), `LaneIVCTargets` (`cb8b0db0c0e73724`), `V1LaneKnowledge` (`557dc938da5634d6`) and `V1LaneComplete` (`75dd19bec68778bb`). DR-018 items 1 to 6, DR-027 "Dropping the refresh", DR-030 unit H4, and DR-014 decisions 5 and 7. Vectors `vectors/ivc/ivc_v1.json`, which pins the final proof by its length and SHA-256, and `vectors/lane_package/fprime_v1.json`.

### Algorithm 6. Compressed IVC verifier

**Input.** DR-028's verification key, the pinned one of v1's `2^19` blocks on the lane cube (`crates/protogalattice/artifacts/key30.vk`), and for each run `c < k` of a transaction its IVC key as Algorithm 5 takes it, its steps `n_c`, its start `z_{0,c}` and its final state `z_{n,c}`, then the compressed final proof's bytes.

**Output.** Accept, or a reason to reject and the run it concerns.

**Steps.**

1. For each run in order, read the state width `zw` from its IVC key. Reject unless both `z_0` and `z_n` have exactly `zw` elements. If `n = 0` or `n > L`, reject. A run of no steps has no final proof to compress.
2. Decode the compressed final proof (section 4.7) under the runs' keys and steps. If it does not decode, reject. Each run's `U_n` is the decoded one at fold index `n − 1`, or `u_⊥` after one step, and its `u_n` is the decoded commitment with the public state of the decoded input state and the state hash of `(pp, n, z_0, z_n, U_n)`.
3. Run DR-028's argument verifier on the runs. It requires the verification key and every run to have `2^19` blocks, κ = 17 and the key's seed, and at most 64 runs. The pinned Akita rows must also hold the claims (section 4.7). Its claims are each run's running claim at `U_n`'s point with the table `[−(n − 1)·T·(b − 1), (n − 1)·T·(b − 1)]` and its run's private CCS, after two steps or more, then each run's fresh claim at its fresh sum-check's end point `ρ_c`, with no table. It checks each count of the proof against the claims' layout, then replays the transcript on DR-008's sponge: the statement, `W`'s commitment, then for each run `α ∈ E^ℓ`, `γ ∈ E` and each fresh round, then the named values and the rest as before. It checks each run's fresh sum-check from the claimed sum `0` and its final value against `eq(α, ρ_c)·(NC(v_0) + γ·Σ_j c_j·Π_{l ∈ S_j} (v_{l+1} + μ_l(0) + P_l(ρ_c)))` on lane 0 of the fresh claim's `Eval_K` and `Eval_A` (`FreshCheck`), each running claim's named values against its `U_n` (`ClaimCheck`), then the two sum-checks, the weights at `ρ` and Akita's batched opening. If it rejects, reject.
4. Accept.

Step 3 replaces Algorithm 5's last fold and final check for every run at once. `W` is committed before any fresh sum-check draws, so a fresh claim's norm comes from `NC` and needs no table. The argument's error is at most `2^−120` for up to 64 runs, 128 claims, about `2^−120.02` at 64 runs of two steps or more, `2^−121.09` for one such run and `2^−121.45` for one run of one step (`CompressLaneError` (`77a93e643a1320e8`); computed). A fresh sum-check's draws have density at most `(ℓ + k_h)/q^2 = 33/q^2`, `2^−122.96` at v1 (computed).

**Rejects.** The verifier checks these reasons in this order, each but the last with its run (Rust's `CompressedReject`):

1. Wrong endpoint width, at step 1 (`Run` with `StateWidth`).
2. `steps`, at step 1 (`Run` with `Steps`).
3. `encoding`, at step 2, with section 4.7's reason (`Encoding`).
4. The argument's reason, at step 3 (`Argument`).

Lean states the verifier as one public-coin game. The prover names the runs, and the verifier checks `RunProof.Pre`: `1` to `L` steps, `u_n`'s output state the state hash, and `U_1 = u_⊥`. The prover names `W`, each run's fresh sum-check runs, the prover names the claims' values, the argument runs, and each claim is checked (`Checks`).

Both soundness bounds assume `CompressSetup.Premises ε`, which requires `ε ≥ 0` and `Fits ε` for every allowed choice of run lengths. With ideal Akita openings and `Q` queries, the probability of accepting an outcome that fails `Clear` is at most `Q · ε`. This checks each run in the clear with the specific witnesses from its slices of `W` (`CompressSetup.sound`, `LaneFinalSound` (`f2d6e739bf206a8c`)). With real Akita openings, `Wins` means accepting an outcome with a run for which **no pair of witnesses** for `U_n` and `u_n` makes the verifier in the clear accept (failure of `Witnessed`). Under `AkitaKnowledge` for `Wins`, the supplied win probability is at most `Q · ε + εAkita` (`CompressSetup.real_sound`, `LaneFinalRealSound` (`ec1a3e5ee25243db`)). The transfer uses `witnessed_of_clear` and gives no guarantee about the particular slices of `W`.

Runs whose `U_n` passes the final check and whose `u_n` is in its relation have fresh sum-checks of true sum `0`, and their witnesses and the honest values satisfy the argument's relation and every claim's check (`LaneFinalComplete` (`f085ee605a89e6e4`)). That Rust's argument verifier computes Lean's `Accepts` and `FreshCheck` is tested, not proved.

**Source.** Lean `CompressSetup.game`, `RunProof.Pre`, `Checks`, `ClaimCheck`, `FreshCheck` and `Accepts` (`Implementation/IVC/Verifier/Final.lean`, `Implementation/Folding/Lane/Computation/Compress.lean`, `Implementation/Folding/Lane/Computation/Fresh.lean`, `Spec/Compression/Verifier/Game.lean`). Targets `LaneFinalSound` (`f2d6e739bf206a8c`), `LaneFinalRealSound` (`ec1a3e5ee25243db`), `LaneFinalComplete` (`f085ee605a89e6e4`) and `CompressLaneError` (`77a93e643a1320e8`). DR-028 sections 1, 4 to 7 and unit C8, amended by DR-033's item 6. Vectors `vectors/compressed/compressed_v1.json`.

For direct-assignment proofs (wire kinds 16 and 17), each run must have one step and a direct-eligible v1 layout. The verifier reconstructs the packed witness layout from the registered circuits, checks the batched fresh sum-checks and reduces their claimed values to a single Akita opening for `W`. Kind 17 encodes each fresh round as the nonconstant coefficients of its quotient by the current equality factor. It encodes each quadratic main round as its constant and quadratic coefficients. The verifier reconstructs each full polynomial from the incoming claim before absorbing it in the transcript. The 512-row Small create selects the 24-variable row of [key30_fresh.aks](crates/protogalattice/artifacts/key30_fresh.aks). [DR-034](paper/decisions/DR-034-direct-fresh-compression.md)

## 7. Differences from the paper

Each row is a place where v1 differs from the paper, Balbás, Nitulescu and Plançon, ePrint 2026/1317. Line numbers are the pinned original's. Errata rows take them from `paper/errata.md`, which lists all 18 errata. The other rows take them from DR-015's table "The paper".

| Erratum | Paper lines | The paper | v1 | Record |
|---|---|---|---|---|
| ERR-PGL-003 | 495 to 511, 527, 587, 1243 to 1383 | PGL-Fold sets `y_0 ← 1` and then accepts fresh witnesses with `f(w_j) ≠ 0` | DR-001's homogenized fold at `k = 1`, with the slack `u` in the accumulator | DR-001, DR-002 |
| ERR-PGL-005 | 749, 759 to 763 | Table 3's `B_C = 16`, and Section 6.1's challenges `[−⌈B_C/2⌉ + 1, ⌈B_C/2⌉]^N` | `C = [−2, 2]^64` with the half-width `B_C = 2` and `T = 128` | DR-022 |
| ERR-PGL-012 | 308, 320, 326 to 328, 354 to 378 | Definition 6 admits the slack 0 | The slack is a unit of `R_q`, and the relation the final check decides has no slack (`LaneAccRel`) | DR-002, DR-015 section 1, DR-027 section 5, DR-030 section 3 |
| ERR-PGL-014 | 1054, 765 to 805 | With the Neo embedding the fold's degree is `max(deg f, log m + 1)` | The stacked claim rows at the carried point have degree 1, so the fold runs at `d = 1`. The erratum stays for the paper as printed | DR-015 sections 1 and 3, DR-027 section 4 |
| ERR-PGL-016 | 20, 94, 106 to 107, 130, 142, 366 to 374, 509 to 521, 719 to 725 | PGL-Boot makes folding composable to unbounded depth, with no composition theorem | No boot and no refresh. An accumulator takes at most `L = 64` folds, so a run has at most 64 steps, and the verifier rejects a longer one (Algorithm 5). Every MSIS bound of the extraction of a run is at most 16,777,216 (`V1LaneFoldChain` (`7d7a2d05d6a4d706`)) | DR-002, DR-015 section 5, DR-018 item 6, DR-027 "Dropping the refresh" |
| ERR-PGL-018 | 310 to 314 | An R1CS over `F_q` with each value embedded as one ring element | Π_CCS over `F_q` on the balanced-ternary witness, one lane a digit, inside the step's one sum-check on the lane cube | DR-010, DR-015 section 2, DR-030 sections 1 to 3 |
| none | 531 to 603 | Figure 2's fold takes the accumulator's own `(β, e)` as its input | The fold's input accumulator is `(cm, Ŷ'_0, σ⃗, 0, u)`, with `σ` drawn after the stacked claims. The `K_rs` are empty and the fold sends `F` only | DR-015 section 3, DR-027 section 4 |
| none | 326 | Definition 6's `Ξ^acc` with `(t, x_RP, β, e)` | The instance gains the carried point `r` and the multipliers `G`, with `x_RP := Ŷ`, and the relation is a family indexed by `r` and `G` | DR-015 section 1, DR-027 section 5 |
| none | 334 to 378 | Definition 7 and Corollary 1, a range proof on each fresh input, then the fold | One sum-check for Π_NC, Π_CCS and the accumulator's equation, then the stacked claims and the fold, whose composition Lean proves (`V1LaneStepTreeSS` (`c299167a2cbbe52e`)) | DR-015 sections 2 and 5, DR-027 section 8 |

The scope choices that the paper leaves open, such as `k = 1`, the transcript and the prime, are DR-002's, DR-008's and DR-022's. v1's ring is the paper's `Z_q[X]/(X^N + 1)` of Section 2.3 at `N = 64` (DR-022).

## 8. Conformance

An implementation conforms when it reproduces every case of the families below. For an accepted case it reproduces the tags, the digests, the challenges, the proof's bytes and the outputs. For a rejected case it rejects with the recorded reason. `vectors/MANIFEST.sha256` pins every file's bytes (`vectors/manifest.py`). The IVC's final proof is not a file in the repository, and `vectors/ivc/ivc_v1.json` pins it by its length and SHA-256. The compressed final proof is `vectors/compressed/final_v1.bin`, which `vectors/compressed/compressed_v1.json` pins the same way. Each file lists the Lean theorems behind it in its `theorems` field, except `vectors/params/v1.json`, which holds numbers, and `vectors/ivc/ivc_v1.json` and `vectors/compressed/compressed_v1.json`, which Rust writes.

| Family | Files and cases | Covers |
|---|---|---|
| `vectors/rq/` | `ring.json` (200), `norms.json` (153), `encode.json` (63), `encode_vec.json` (21), `decode_reject.json` (57), `challenge.json` (162), `ajtai.json` (20) | the ring's arithmetic and norms, the codec and its rejections, the challenge map and Ajtai commitments (sections 2.2, 2.3, 4.2 and 5.5) |
| `vectors/lane_fs/` | `tags.json` (8), `transcript.json` (4), `step.json` (10), `step_reject.json` (23) | the step's and the digest's tags, whole transcripts of steps and digests through the duplex (section 5); honest steps with every challenge, value, claim and output, folded inputs, a CCS of degree 5, a changed `F` and a changed claim coefficient that are accepted, and rejections with their reasons (Algorithms 2 and 3) |
| `vectors/lane_run/` | `run.json` (3), `decide_reject.json` (11) | honest runs, with and without a state, and final-check rejections by clause (Algorithms 2 to 4) |
| `vectors/golden/poseidon2/` | `circuit.json` (1), `setup.json` (7) | DR-009's golden circuit at `κ = 17`, `m = 256` and degree 7, and DR-011's key and `pp` under its words (Algorithm 1) |
| `vectors/lane_golden/poseidon2/` | `run.json` (1), `decide_reject.json` (11) | an honest run of 3 Poseidon2 steps on the golden circuit, and final-check rejections by clause (Algorithms 2 to 4) |
| `vectors/circuit/` | `field.json` (9), `ext.json` (3), `sumcheck.json` (3), `ring.json` (1) | DR-018's gadgets row for row, which `F'` is built from (Algorithm 5) |
| `vectors/lane_package/` | `fprime_v1.json`, with `ccs.bin.xz`, `witness.bin.xz`, `assignment.bin.xz`, `region.bin.xz` and `app.bin.xz` | Lean's package for `F'` at v1, `2^25` rows and `2^17` columns, with no application: its CCS, the witness program that fills it and where a block goes; the reference application's block; the golden base step's assembled assignment; and the block's cells in the assembly (Algorithm 5) |
| `vectors/ivc/` | `ivc_v1.json` (27), with the final proof's length and SHA-256 | a run of 64 steps in one slot, the most a run takes, its final proof, and the IVC verifier on edits of the proof or of `(n, z_0, z_n)` with their reasons (Algorithm 5, sections 4.6 and 5.6) |
| `vectors/compressed/` | `compressed_v1.json`, with `final_v1.bin` | the run of `vectors/ivc/` compressed alone under v1's pinned verification key, and the compressed verifier on edits of the proof or of `(n, z_0, z_n)` with their reasons (Algorithm 6, section 4.7) |
| `vectors/params/` | `v1.json` | the profile's numbers, with the step's errors and sizes on the lane cube (section 3) |

The step's reasons are `index_at_cap`, `length`, `non_canonical` and `final_check`. The final check's clauses are `opening`, `equation` and `norm`. Each reason of the step and each clause of the final check is the only failing check in some case (`vectors/README.md`). The IVC verifier's reasons are `steps`, `encoding`, `output_hash`, a step's reason with the prefix `step`, and `final_check`, and `ivc_v1.json` records each case's. A Rust test covers step 1's check of two widths (`tests::lane_ivc::ivc_lane_every_malformed_final_proof_has_its_reason`). The compressed verifier's reasons are `run/<c>/<reason>` with `steps` for run `c`, `encoding/<reason>` with section 4.7's reason, and `argument/<kind>` with the argument's, and `compressed_v1.json` records each case's. `compressed_check.py` checks every reason that needs no transcript: the steps, the decoding, the round counts, the fresh sum-check's first round and `ClaimCheck`. It treats Akita's bytes as opaque and does not re-implement the transcript or the argument, so a case whose reason is the argument's must pass every check before it.

DR-027's unit F4 deleted the families of DR-015's step, DR-020's refresh and the two-slot IVC, with their exporters and checkers: the transcript, step, run, refresh and package families and the golden run on DR-015's step (`vectors/README.md`). DR-030's unit H6e deleted the families of DR-027's step on the position cube, with their exporters and checkers, and the circuit family's check and fold of it.

## Compact v2 lane encoding

DR-035 defines an alternative encoding for the recursive lane verifier. The words are the v1 sequence with both Y rows removed and e replaced by c₀ = e + Y₀ + β₀Y₁. The digest domains are `ProtogaLattice/v2/acc-c0/poseidon2` and `ProtogaLattice/v2/state-c0/poseidon2`. The package has 3,715 input columns, 88,048 own columns and 88,119 rows. An attached application starts at column 91,772 and row 88,127. The verifier selects wire version 2 using its trusted key. A compressed batch uses one lane protocol for all runs. General compression uses the canonical lift with both Y rows zero and e = c₀ in the Akita statement.

The compact assembly target is `CompactFPrimeV2` (`af8d0c8dce9fe0ad`). The registered direct checkpoint target for DR-037's six whole-run lanes is `CompactRegisteredWholeRunSound` (`d6014f2aed922364`). It holds for any registered layout whose batches cost at most 32 draws. `CompactRegisteredSmallCreateSound` (`7c3e352eadf938e9`) states it at the Small create's layout, which Rust computes and Lean checks.

## Pinned 42-word carry registrations

The earlier carry registrations use the three-run and heterogeneous carry layouts. The joint-memory registration below uses a different layout. Both share [DirectProfile](formal/ProtogaLattice/Proofs/Compression/Fresh/Direct/Assignment.lean). Its Boolean coverage rule applies to satisfying assignments whose constant column equals one. The proof of `freshOfAssignment` derives that value from the constructed assignment.

The registered direct checkpoint target for the original three-run Small fixture is `CompactRegisteredSmall512Sound` (`2103d14ece81f85e`).

[The W24 byte verifiers](formal/tests/Compression/AkitaBytes.lean) share an ideal digest oracle with an adaptive prover. The [single-proof](formal/tests/Compression/AkitaSmall.lean) and [history](formal/tests/Compression/AkitaHistory.lean) reductions bound the joint probability of acceptance and failed recovery. The conditional ten-bit bounds require [the stated matrix and application games](TRUST.md#arbitrary-digest-inputs).

The [W24 challenge addresses](formal/akita296/W24DuplexRequests.lean) in the byte model bind each Akita stage to its page prefix, work nonce and concrete pre-squeeze states. [The equality test](formal/akita296/W24AddressBinding.lean) includes each live digest tag and preserves prior keys. The registered [Small](formal/akita296/W24CreatePlayback.lean) and [Medium](formal/akita296/W24MediumRecord.lean) verifiers each admit a fixed reply function on these addresses for every submission. The addresses are internal to the proof model. The numerical bounds use independent random replies on distinct addresses. See the [trust boundary](TRUST.md#w24-direct-assignment-compression).

The shared [staged sampler](formal/akita296/NightstreamFPrime/Spec/Compression/Akita/Extract/Staged.lean) prioritizes a proved fair projection when one is available. The previously audited W24 reductions still use its uniformity theorem. The fingerprints below include the revised sampler. The W24 byte layouts and budgets are unchanged.

| Target and fingerprint | Experiment |
|---|---|
| `RegisteredKnowledge` (`ccf0e7c2c32b25ff`) | [The W24 setup certificate](formal/akita296/certificate/outer/PinnedW24.lean) covers all 39 matrix occurrences, the standalone opening and both application profiles on one verified expansion. |
| `StandaloneTen` (`7a5bd76eb2a5c504`) | [One commitment and one evaluation](TRUST.md#standalone-w24-opening). Under the 39 ordinary MSIS solver bounds, joint failure including setup abort is at most 61/2¹⁸ + 2⁻²⁹¹⁷ in the classical ROM. |
| `PinnedOpeningTen` (`36be9aac77e148a3`) | On a specified coefficient vector, a joint bound of 39/2¹⁸ on the stopped solvers gives 61/2¹⁸. |
| `ApplicationSmallTen` (`e476436460bae32f`) | [Checked Small packages](formal/akita296/W24CircuitEvidenceRegistration.lean) and the [three primitive bounds](TRUST.md#registered-w24-create) give joint failure at most 125/2¹⁸ + 2⁻²⁰⁰. The same opening supplies the evaluation and three runs for the original submission. |
| `ApplicationMediumTen` (`be33f8ed78b3f51c`) | The same bound under the corresponding Medium assumptions. Both pairs of WASM pieces share their respective midpoint. One extracted opening covers all five pieces and the claimed evaluation. |
| `RegisteredTen` (`8a2f44963f331c39`) | [Both pinned create ledgers](TRUST.md#registered-w24-create) use one Akita setup and the registered schedule. For each profile, Lean bounds false acceptance and recovery failure in the ideal game with explicit MSIS and Poseidon2 terms, expected executions and stopped request counts. |
| `MediumTen` (`b52172259f4b144c`) | [One submitted Medium create](TRUST.md#linked-medium-create). A 2 + 2 + 1 linked proof binds both midpoints and all five pieces under a single Akita opening. The bound is 125/2¹⁸ + 2⁻²⁰⁰ with ideal challenge and digest tables and three fixed-setup assumptions. |
| `FamilyTen` (`a7c2ad6ab45a2e1e`) | [One submitted Small create](TRUST.md#joint-msis-bound) with a joint bound for the fixed MSIS family and two Poseidon2 bounds. The [setup certificate](formal/akita296/certificate/outer/PinnedW24.lean) identifies the unique setup that this statement covers. |
| `MeasuredTen` (`740ca0e017303277`) | The [measured Small create](TRUST.md#measured-small-create) uses the native session and ideal tables. The bound charges each fixed MSIS solver, one collision search and one memory record producer at their declared work limits. |
| `SubmittedTen` (`7a7f7a415c09dbcc`) | [Small submitted create](TRUST.md#submitted-small-create). The prover chooses the whole CBOR envelope, including the three final claims and twelve input words. The ledger fixes the transaction and the programs. |
| `CreateSmallTen` (`5460b8d6b3094283`) | The [registered create](TRUST.md#starstream-create) checks both WASM terminal states and interleaving IO against the trusted transaction. Recovery uses the original Small opening. |
| `CreateLinkedTen` (`2faddef06bb56904`) | One opening for the five linked pieces supplies the witnesses for the same transaction check. |
| `CreateHistoryTen` (`190b2cd4516fc377`) | The one to eight recovered packet openings supply one create across the full registered history. |
| `ByteShortTen` (`ea2a78531d41c276`) | The Small kind-17 packet with arbitrary digest queries. The verifier uses the two canonical terminal encodings. |
| `ByteLinkedTen` (`f7fdfc5467e1ffb0`) | The five-piece packet with arbitrary digest queries and one Akita proof. |
| `ByteHistoryTen` (`cdc0b0417c7f1f17`) | One to eight Small packets with a shared byte-string oracle. The prover ledger plus verifier calls is at most 5,583. |
| `CompactTen` (`c02a8901802f9873`) | Small kind 17 with a typed clear suffix, a uniform setup and at most 1,023 queries. |
| `SealedTen` (`8dc67d30bcbc738d`) | A sealed Small opening on matching ideal pages, with the same setup throughout. |
| `ShortTen` (`49c5b758f6f79de0`) | The original Small kind-17 proof at the pinned setup. The verifier reconstructs its pages with independent challenge and terminal digest oracles. |
| `EnvelopeTen` (`a8eb7b2626e20a0e`) | The [DR-041 experiment](paper/decisions/DR-041-w24-terminal-inputs.md) reconstructs the pages from the Small proof and two terminal hash inputs at the pinned setup. |
| `IdealTen` (`f7e1367469d6c0e6`) | A Small proof and its pages submitted by one adaptive prover. Independent field and byte replies drive the verifier at the pinned setup. |
| `LinkedPacketTen` (`79f998a4453b8467`) | The five-piece kind-17 proof at the pinned setup. The verifier derives all 568 challenges from the packet and independent ideal replies. Recovery covers both WASM midpoints and the interleaving run. |
| `HistoryTen` (`b4b810161ee66ab7`) | [DR-042](paper/decisions/DR-042-w24-history.md) covers a registered bundle of 1–64 kind-17 packets, subject to the layout’s segment caps. All openings and three aligned memory histories must be recovered under one prover budget and two shared ideal tables. |
| `SmallHistoryTen` (`14b4fe1629ff9be2`) | The measured Small layout admits 1–8 packets. The bound for acceptance with failed recovery is at most 2⁻²⁰⁰ + 465/2²⁰ under the [stated reductions](TRUST.md#registered-w24-histories). |
| `LinkedTen` (`496a8ae5b75f368d`) | A typed proof for two coordinator pieces, two UTXO pieces and one interleaving piece at one fixed setup. |

## Recursive Nightstream

### Joint terminal proof

[DR-043](paper/decisions/DR-043-joint-terminal-recovery.md) specifies a typed security experiment for the [DR-038 joint memory relation](#joint-memory-in-a-v1-lane-dr-038). Register the create transaction, three programs, initial states, initial memories, read-only data and layouts. The prover submits a count triple and one packet for the resulting mode. All counts equal to one select the W22 direct verifier. Otherwise the K30 folded verifier checks the counts against the submitted headers. Each lane carries its own terminal application state and RAM. The verifier recomputes the endpoint checks and uses the registered program in either mode. It reads no earlier assignments.

The [ledger check](formal/akita296/W22Ledger.lean) requires the trusted schedule, its five-byte version and kind prefix, complete batches within each memory geometry and the sorted create dictionary in the interleaving ROM. It checks every supplied schedule field. [Ledger.Realizes](formal/akita296/W22LedgerExecution.lean) requires each recovered trace to use the registered program and to have exactly the ledger's length.

The [public claims](formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean) use at most 2²¹ prover queries per execution. For a fixed ledger, use `joint_ledger_direct_ten` when all counts are one and `joint_ledger_fold_ten` otherwise. The [latter proof](formal/akita296/W22FoldReduction.lean) uses a local extractor on each accepted predecessor fold reached from the Akita openings. A successful private walk uses [exactly n − 1 predecessor calls](formal/akita296/W22FoldWork.lean) for a lane of length n. The [assumptions](TRUST.md#joint-terminal-recovery) for the separate raw-response results differ.

| Target and fingerprint | Experiment and joint failure bound |
|---|---|
| `LedgerFoldTen` (`7007858de1ed2f86`) | At least one fold. For N registered predecessors across the lanes, joint failure is at most 2⁻³² + (512 + 2N)/2²⁰ using single-fold knowledge. |
| `AuthorizedCreateTen` (`352d3cf6f8196d4f`) | One-step authorized create with two checked native packages, authenticated registration, an efficient reader and public padding. Under the direct MSIS and collision budgets, joint failure is at most 2⁻³⁵ + 2⁻¹² + 2⁻¹³. |
| `LedgerDirectTen` (`eb08076e76efb247`) | All ledger counts are one. Only the direct Akita MSIS and collision bounds enter the loss of at most 2⁻³⁵ + 2⁻¹² + 2⁻¹³. |
| `LedgerTen` (`d3ad9a6caf838cdf`) | Alternative raw-response argument for a fixed ledger, at most 830/2²⁰ with projection and fixed-target assumptions. |
| `DirectTen` (`17dff85a1a1a8cde`) | One registered W22 instance, one transition in each lane, at most 2⁻³⁵ + 2⁻¹² + 2⁻¹³. |
| `FoldedTen` (`8298671b56754225`) | A registered triple with at least one fold, averaged over public fold seeds, at most 830/2²⁰. |
| `AutomaticTen` (`2d2ed20eeab522ed`) | One adaptive prover choosing from all 64³ triples after seeing the seed, Akita setup and oracle replies, at most 893/2²⁰. |

[Automatic.Receipt](formal/akita296/W22SelectedReceipt.lean) requires recovery for the original packet and its original outputs. Successful recovery gives openings of the initial Akita commitments and three private traces satisfying the submitted lengths, the transaction and the joint state and memory transitions. The [verifier](formal/akita296/W22Selection.lean) consumes typed oracle messages. These claims leave the byte parser, concrete hash instantiation and live registration to a separate conformance argument.

### Earlier 42-word carry proof

[DR-040](paper/decisions/DR-040-terminal-recursive-recovery.md) uses one terminal Akita packet per run. Lean bounds the joint probability of acceptance and failed recovery of the original create execution by 960/2²⁰ under the [earlier hypotheses](TRUST.md#recursive-nightstream).

The [typed proof](formal/akita296/K30Public.lean) contains three claims, one header per run and 2,049 message slots per run. Registration fixes the application state widths and the body width. `Public.card_le` proves a common size bound independent of the run lengths at these widths. The verifier checks the trusted transaction, start states, lengths, carry fields and endpoint digests. For each run it checks a single Akita packet for the running and fresh instances. It accepts no separate predecessor packets.

[Public.Recovered](formal/akita296/K30Delivery.lean) requires openings of the original root commitments to the key and the witness table W. Its opening requirement excludes the later auxiliary commitment V. The extractor also recovers three private histories. Each history must satisfy the execution relation at the submitted step count and endpoints. The [fixed-seed results](formal/ProtogaLattice/Claims/Compression/Nightstream/RecursiveCreate.lean) give 515/2²⁰ for Small and 773/2²⁰ for Medium under their respective premises. The [sampled-registration result](formal/ProtogaLattice/Claims/Compression/Nightstream/SeededCreate.lean) draws a new public fold seed and averages over it. See [the reduction and resource bounds](paper/decisions/DR-040-terminal-recursive-recovery.md) for the exact games.

## Registered Nightstream histories

[DR-044](paper/decisions/DR-044-registered-history.md) registers a typed protocol for the coordinator, UTXO and interleaving runs together. It retains the v1 augmented circuit, field, ring and rank-17 Ajtai commitments. Each lane includes a terminal packet for its full length. Before the terminal step, one additional Akita packet per group of up to 32 fresh assignments authenticates the ordered transitions. The [registration](formal/akita296/K30Deployment.lean) fixes the transaction, starts, programs, segment counts and run lengths, each positive and at most 64 subject to the plan. The [Small and Medium packages](formal/akita296/K30Profiles.lean) give three and five packets respectively.

A single adaptive classical prover submits the three claims and all typed proof messages after seeing the setup. It may make at most 2²¹ full-prefix queries across all lanes and packets on any execution. Distinct lane, packet and prefix addresses receive independent replies. [Typed.boundary and Typed.histories](formal/akita296/K30Typed.lean) relate acceptance and the extracted receipt to the submitted claims, transaction commitment, final states and memory words. A false accepted execution implies failure to recover this receipt. The probability bound concerns that joint event for one submission, with no division by the acceptance probability.

| Target and fingerprint | Experiment |
|---|---|
| `FiniteVerification` (`43533e952b4a2f48`) | [The finite submission](formal/akita296/K30Submission.lean) uses 2,049 typed words per packet. For every prover output and oracle table it has exactly the stream verifier's acceptance predicate. |
| `FamilyReduction` (`66b47fdeb8c5719d`) | One shared uniform setup. The joint failure bound is 9/2²⁰ plus the sum of 324 ordinary MSIS advantages and two Poseidon2 game probabilities. |
| `EndToEndTen` (`b860967aee806f69`) | With the [three primitive budgets](TRUST.md#registered-nightstream-histories) each at most 2⁻¹², joint failure is at most 777/2²⁰, strictly below 2⁻¹⁰. |
| `FixedSupplyTen` (`3d69b666c407a382`) | At a specified supply, average the joint fixed-matrix MSIS and both Poseidon2 games over the independent private tape and oracle randomness. The query cap holds on every tape. |

The [claims](formal/ProtogaLattice/Claims/Compression/Nightstream.lean) also include the [expected invocation and request bounds](paper/decisions/DR-044-registered-history.md#basic-efficiency). A deployment must authenticate registration, provide efficient message readers and justify its concrete hash and encoding choices. An older compressed packet alone cannot supply the prior openings.

## Joint memory in a v1 lane (DR-038)

Fix the application circuit, key, power-of-two ROM and RAM sizes, positive slot
count P, application state width and auxiliary input width. Register the full
padded ROM as 32-bit words. Use these constants as the initial ROM
records and compute their digest once under domain `0x50474c52414d02`.
Each step uses the same digest constant for both boundaries. The four-field v1
state is `Exec.Memory.Joint.boundary`. Under `0x50474c52414d03`, hash the five
sizes in that order, the four ROM digest words, RAM and application state. Each hash
starts with twelve zero rate words followed by the domain, input length and two
zeros. Add up to twelve input words to the rate and permute for each chunk.
Take the first four output words.

For [independent runs](paper/decisions/DR-040-committed-boundary.md),
replace RAM in that input with the four-word digest of RAM under
`0x50474c52414d05` and use `0x50474c52414d06` for the outer hash at both
boundaries. This encoding is outside the Lean joint block results below.

Each step opens the incoming state and uses one ordered list of P ports for the
application and memory. With w the bit length of P, pack a cell version as
`value + 2^32 × (stamp + 2^w × address)`. Values are 32 bits. RAM addresses
follow ROM. All cells start at stamp zero. Active accesses consume an earlier
version and produce a version stamped with their one-based active index.
Only RAM permits stores. Each padding slot contributes a zero on each side.
The switch network permutes initial and produced versions. Its first P outputs
must match the consumed records, including padding. Skip the next R outputs for
R immutable ROM cells. The remaining outputs must match the final RAM versions.
Omit switches that cannot affect any required output. Only RAM needs terminal
stamp witnesses. Hash the registered ROM digest, resulting RAM and application
state with the same sizes for the next boundary.

`V1JointMemorySound` (`56ef8bc1cbeff3d0`) assumes a valid witness run,
`Geometry.FitsWord` and `Unified.RefinesStep`. It gives a sequential execution with
the same ending digest or a boundary with two distinct openings.
`V1JointMemoryComplete` (`2813b85656eb9329`) gives an accepted proof for a
sequential trace of at most 64 steps assuming `Unified.RealizesStep`, a fitting
layout and spans, 32-bit initial values, timestamp room and exactly P slots
per step. The caller authenticates the statement as specified in `TRUST.md`.

For the block compiled from a joint program and ROM, `V1JointBlockRefines` (`637c93c7670cf98f`) discharges refinement under the geometry bounds.
`V1JointBlockRealizes` (`5fb78d62d0b68383`) discharges realization when packing
fits and the step starts with the registered ROM. With bounded geometry and
injective packing, `V1JointBlockSound` (`513b6e31a469c340`) gives the witness-run
result above. `V1JointBlockComplete` (`5a6df0f771a09591`) gives an accepted IVC
proof for a sequential run of at most 64 steps with fitting spans and lane layout
and 32-bit initial memory matching the registered ROM.

For soundness, each registered block must project valid assignments to the joint
constraints. The reference block supplies this projection directly. Native blocks
can instead use [checked polynomial identities](formal/akita296/W22NativeRows.lean).
For a batch, check the geometry, packing, lane layout, compression parameters,
field and key dimension bounds. `V1JointRegistration` (`16c20ece560b4464`) then
registers the compiled circuits and public endpoints. On a registered frame,
`V1JointFileSteps` (`42e3c7b3fcf36f5f`) shows that an accepted kind-15 v1 file has
1 to 64 steps per lane. Under folding Assumption 1, closure and admission,
`V1JointFileKnowledge` (`6f2c22fb1129345f`) provides the reverse fold extractors
and `V1JointFileSound` (`fed7634bda8a47a4`) bounds false execution claims.
`V1JointCompiledSound` (`fd349bd32b3dfea6`) applies the bound to the compiled batch.
For a submission that selects a statement from a finite family of fitting batches,
`V1JointSelectedSound` (`6b70e9b186eff85a`) sums the bounds assuming the same
hypotheses for each restricted submission. See `TRUST.md` for the loss terms.

### Registered three-spend change

The four DR-039 lanes each carry three steps. The ledger checks the public
openings for the twelve calls and verifies one kind 15 terminal proof.
`V1ChangeBytesTen` (`bb793cc6194faad2`) covers the
[submitted proof and evidence](formal/tests/Compression/ChangeBytes.lean).
The producer can issue 2²⁰ challenge requests and 2²⁰ compact digest
requests before returning bytes. Under the
[registration, oracle, primitive and single-fold assumptions](TRUST.md#three-registered-change-spends),
joint failure has probability at most 2⁻²⁰⁰ + 657/2²⁰ < 2⁻¹⁰.
This includes acceptance of a false execution. The denominator includes
rejected submissions.

`V1JointChangeTen` (`0256dc8bb5fe6667`) gives the underlying
[typed bound](formal/ProtogaLattice/Claims/Compression/Nightstream/JointChange.lean)
of 657/2²⁰. The extractor makes at most eight predecessor calls. Successful
recovery matches all three registered transactions and all twelve invocations.
The verifier never receives predecessor proofs or private witness histories.

### Live one-step compression

First validate the counts. If every count is one, require kind 17, version 1.
Otherwise require kind 15, version 1. A failed check rejects the submission.
In either case each lane executes the same joint step relation. The live adapter
allocates one fold per occupied interleaving batch, up to 64. Only the final
batch needs row padding.

The registered create claim `V1AuthorizedBytesTen` (`925e5b9db59fa063`) pins
the [serialized security theorem](formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean).
It uses one canonical transaction, a kind-17 packet and three one-step
lanes. [The verifier](formal/akita296/W22ByteModes.lean) checks the
registered session, prefix equations, statement shape and opening.
[DR-043](paper/decisions/DR-043-joint-terminal-recovery.md#what-an-oracle-query-reveals)
specifies the ideal challenge addresses and digest visibility. The
[trust record](TRUST.md#joint-terminal-recovery) gives the primitive
assumptions and the boundary between that model and the native verifier.

For the automatic three-lane create, `V1JointDirectFile` (`5d223407aa77fa3c`)
checks canonical encoding, the W22 commitment and transcript replay with a
supplied terminal verifier. `V1JointDirectExecution` (`62731fe341a94556`) gives
execution or collision evidence from cleared registered rows under the direct
layout, header and support bounds. `V1JointDirectCheckpoint` (`f71962907192259c`)
bounds false execution under the Akita checkpoint coupling. The combined
`V1JointLiveSound` (`c8b44c2184727684`) checks the direct terminal equations
against the registered matrices, delegates the opening and combines both
bounds for a submission selecting its statement. It requires the checkpoint
to cover the accepted base registration and the folded assumptions above for
each restricted folded submission.

## Proposed fresh opening rule (DR-045)

[DR-045](paper/decisions/DR-045-fresh-opening.md) is a typed experiment
for a future registration. It allocates no wire tag. The recursive
step checks a receipt for the fresh Ajtai image and updates a single
pending point and value. The terminal verifier checks that pair with
an additional ideal polynomial oracle. The verifier receives no list
of prior proofs. [The trust record](TRUST.md#proposed-permissionless-opening-check-dr-045)
specifies the model and the five computational assumptions for recovering
one short opening. The [optional nonce profile](paper/decisions/DR-045-fresh-opening.md#choosing-the-honest-input-after-earlier-replies)
binds a 64-bit prover nonce into the ticket address and reduces padding
by 64 bits. Both profiles require new registration. The kind-15 and
kind-17 verification rules are unchanged.

## Masked Change profile (DR-046)

The [typed registry](formal/akita296/K30RomSealProfile.lean) takes the
profile from trusted configuration. The kind15 profile keeps the existing
serialized verifier. The maskedChangeV1 profile additionally requires
four headers and one Akita certificate. Neither accepts the other
envelope. The recursive circuit is unchanged. [DR-046](paper/decisions/DR-046-masked-opening.md)
specifies the exposed boundary trits, the honest acceptance equivalence
and the response bound. The [Rust codec](crates/protogalattice/src/lifecycle/compressed/masked_change.rs)
encodes maskedChangeV1 as kind 18, version 1. It checks syntax and shape.
Applications must pin the profile and verify both proofs and header binding.
The production verifier still accepts the original kind 15 format only.
