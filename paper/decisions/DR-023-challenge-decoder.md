# DR-023: SuperNeo's challenge decoder

Status: **Accepted** by the owner, 2026-11-13 ("Yes, start now"), after the review of SuperNeo's PR 266. ProtogaLattice and SuperNeo are sister projects and share parameters where they can (the owner, 2026-11-13: "you are sister projects, so you need to use the same paramterrs as mucha s possible"). SuperNeo asked ProtogaLattice to adopt this decoder. The record amends DR-008 (the sampler of `C` and the step's I/O pattern) and DR-020 (the refresh's challenges `c`). The other shared parameters wait until both projects agree, and this record changes none of them: the refresh's number of children, Poseidon2's rounds, constants and diagonal, and the Module-SIS target ("do not change anything that's both bc those still need to be agreed"). DR-024 and DR-025 record what was agreed since. All four units are done, 2026-11-14 (Units, Measured). **Cross-checked by SuperNeo**, 2026-11-14: their Rust `decode_pi_rlc_coefficients` gives `vectors/rq/challenge.json`'s challenge on all 162 of its draws (read, SuperNeo's reply of 2026-11-14, relayed by the owner). **Amended by DR-024 and DR-025**, 2026-11-14: a refresh step reads 18 challenges, with 15 values of `c` (DR-024's 14 children), and Poseidon2 has 43 partial rounds. The light F′ at `2^20` has 128,666 rows and 128,594 columns, and the refresh circuit 560,490 and 559,103 (Lean `fprimeOn_v1_sized`, `refreshOn_v1_sized`). The light step's 233 sponge calls do not change (Lean `V1SpongeCalls`). The figures below are at DR-023's parameters. **Amended by DR-026**, 2026-11-14: the light F′ at `2^20` has 135,363 rows and 135,291 columns, and the refresh circuit 554,973 and 553,586 (Lean `fprimeOn_v1_sized`, `refreshOn_v1_sized`). At v1's largest size, `2^22`, the light step makes at most 281 sponge calls (Lean `V1SpongeCalls`), and its union bound is `236/q² + 23/5^64`. The decoder does not change.

The record marks where its claims come from, as DR-022 does: read, computed, inferred or Lean.

## Problem

- **Rows.** A challenge of `C = [−2, 2]^64` is 64 squeezed elements, and coefficient `i` is `(x_i mod 5) − 2` (DR-008 as DR-022 amends it). In F′ each coefficient is a canonical decomposition and a residue, 79 rows, so one challenge is 5,056 rows (Lean `chalFC_sized` before unit 2a, which now states 628). A light step reads 4 challenges, `σ`, `δ`, `α` and `c`, and a refresh step 19, with 16 values of `c` (DR-020).
- **Squeezes.** 64 elements are 5.33 permutations of the rate-12 sponge (computed).
- **The bias is outside Lean.** A challenge is at most `(1 + 3/q)^64 < 1 + 2^−56` times as likely as under the uniform law on `C` (computed, `paper/checks/poseidon2_params.py`). Lean's knowledge errors are stated for uniform challenges (DR-008).
- **SuperNeo's decoder.** It reads 5 elements `x_0, …, x_4`, forms `N = Σ_k x_k q^k`, and takes coefficient `h` as digit `h` of `N mod 5^64` in base 5, minus 2 (read: `crates/neo-reductions/src/common/pi_rlc_sampler.rs` and Lean `PiRlcSampler.sample`). Its law is within `2^−173` of the uniform law on `C` (read: Lean `PiRlcSampler.distance_lt`; `2^−173.75`, computed). Its circuit is 845 rows (read, `Gadgets/Sampling/WideReduction/Footprint.lean`).

## Decision

1. **The decoder is SuperNeo's `sample`, unchanged.** The same five elements give the same challenge in both projects.
2. **Squeezes.** A request for `k` challenges of `C` squeezes `5k` elements, and challenge `i` reads elements `5i` to `5i + 4`, lane 0 least significant. DR-008's pattern records a request's kind and count of challenges, not its elements, so the tags do not change (computed). The squeezed bytes, and so every transcript, do.
3. **Lean proves the law.** The distance theorem is ported from SuperNeo's `Law.lean` (Apache-2.0; both projects used Lean v4.35.0 and Mathlib `56a0058` at the time of the port).
4. **F′ checks the decoder with SuperNeo's wide reduction, in cubic rows.** SuperNeo's identity and moduli are kept. Its bit range checks become ternary ones, which DR-019's rows `a·b·b = c` make cheaper.
   - Five canonical decompositions, one per element.
   - The quotient `⌊N / 5^64⌋` as 109 base-3 digits, one row `(t − 1)³ = t − 1` each. `5^64 · 3^109 > q^5`, so 109 suffice (computed).
   - Each coefficient `c_h = D_h − 2` in a column of its own, because a ring product writes each factor twice (DR-019). Two rows keep it in `[−2, 2]`: `c·c·c = w + c` and `w·c·c = 4w`, with `w = c³ − c` a helper column.
   - For each of SuperNeo's 7 moduli near `2^50`, one row checks `Σ_k q^k x_k = Q · 5^64 + Σ_h 5^h D_h` modulo that modulus, with a check quotient of 7 base-3 digits. The product of the moduli exceeds both sides, so the rows give the integer identity.
   - The prover computes the digits of the 320-bit `N` with a new package expression, `Expr.ofLimbs` (tag 8), a number given by its base-`q` limbs.
   - Lean proves the gadget sound, so any assignment that satisfies its rows gives exactly `challengeOfDraw` of the five values (`drawFC_sound`, `wide_sound`). It also proves the gadget complete (`wide_complete`) and states its size (`drawFC_sized`), 628 rows and 616 columns against 5,056 rows and 4,864 columns. SuperNeo's bit layout is 845 rows (read).
5. **Rust** ports `decode_pi_rlc_coefficients`.

The light F′ at `2^20` goes from 149,201 rows and 148,409 columns to 128,089 and 128,017, and the refresh circuit from 689,385 and 684,566 to 589,443 and 588,044 (Lean `fprimeOn_v1_sized`, `refreshOn_v1_sized`). The light step makes 233 sponge calls instead of 253 (Lean `V1SpongeCalls`). Unit 4 measured the step times (Measured).

## Units

Each unit ends in a check that passes, and the next starts only after it does.

1. **Lean: the decoder and its law.** SuperNeo's `sample` over v1's `q` and `C`, and `distance_lt`, beside the current decoder. The check is `lake build --wfail`. Done 2026-11-14. `challengeOfDraw` (`Implementation/Transcript/Encoding/Bytes.lean`) reads a draw `Fin 5 → Fin q`, and `Proofs/Transcript/Encoding/Law.lean` proves its fibers (`card_fiber_challengeOfDraw`), its distance from the uniform law on `C` below `2^−173` at v1 (`v1_drawDistance_lt`; `2^−173.75`, computed) and its largest multiplicative bias below `1 + 2^−171` (`v1_prob_challengeOfDraw_mem_le`; `1 + 2^−171.84`, computed). Lean's knowledge errors still take uniform challenges. Each `C` term `(k − 1)/5^64` would gain the factor `1 + 2^−171`, and the step's `153/q² + 18/5^64` stays below `2^−120` (inferred).
2. **Lean: the switch.** The transcript's sampler, the step and refresh transcripts, the circuit gadget with its soundness and completeness, and the sizes. The current decoder and its circuit are deleted. F′'s packages and the vectors Lean writes are regenerated. The checks are `lake build --wfail` and the vector checkers that do not need Rust. Done 2026-11-14: the Lean part in `d6b853c`, `47ef697` and `984cfd0` (unit 2a), and the JSON vectors, the paper checks, the packages and the manifest in `b87fd58`, `cbbe34e`, `eb0d619` and `5b98c52` (unit 2b).
3. **Rust.** The decoder and the transcripts. The vectors are reproduced byte for byte. The check is `cargo test --workspace`. Done 2026-11-14 in `dfbe512`, `dbe0d3b`, `19d0f71` and `9d63f86`. `Challenge::from_draw` ports `decode_pi_rlc_coefficients`, the package reader takes expression tag 8, and the IVC vectors are regenerated, with `ivc_check.py` giving every case its reason.
4. **Checks, documents and measurements.**
   - DR-008's section on challenges, `SPEC.md`, `recursion_costs.py`, `poseidon2_params.py` and `v1_security.py`.
   - `doc_names.py` and `ivc_check.py`.
   - The light and refresh circuits' rows, and the step times at `2^20`.

   Done 2026-11-14. The scripts moved in unit 2b (`cbbe34e`), and `SPEC.md`'s section on the decoder in unit 2a (`47ef697`). Unit 4 brought every document to the current numbers in `53a9e15`, `ee3fe22`, `30dc009`, `0b8dd90`, `e6690fb`, `b8d2745`, `974d581` and `be581fa`, and this record's own update: DR-008's body, `paper/recursion-costs.md`, `SPEC.md` section 4.6, `AUDIT.md`, `README.md`, `TRUST.md`, `crates/DESIGN.md` and `vectors/README.md`, and an amendment in DR-006, DR-010, DR-013, DR-015, DR-017, DR-018 and DR-020. `doc_names.py`, `check.sh` (with `spec.py`) and `status.py --check` pass.

## Measured

Commit `9d63f86`, Apple M5 Pro (Mac17,16, 18 cores, 64 GiB), release build of the `memory` example, 2026-11-14. No other job ran, and the 1-minute load average was 2.84 before the runs. The commands, from the repository root:

```
python3 crates/protogalattice/examples/memory/measure.py --steps 2 --runs 2 --out m2.json
python3 crates/protogalattice/examples/memory/measure.py --steps 66 --runs 2 --out m66.json
target/release/examples/memory 66 --write final66.bin
python3 crates/protogalattice/examples/memory/measure.py --steps 66 --verify final66.bin --runs 3 --out mv66.json
```

```
                         DR-022 (2026-11-13)   DR-023 (2026-11-14)
light step               2.153, 2.220 s        2.103, 1.967 s     median of steps 2 to 64
refresh step             15.97, 15.96 s        14.52, 13.94 s     step 66 of the count
finish                   10.25, 10.21 s        9.47, 9.28 s
66 steps, whole run      204.69, 200.82 s      196.19, 185.51 s
2 steps, whole run       41.15, 40.78 s        41.24, 40.81 s     setup 28 s and load 8.6 s dominate
max RSS (prover)         5,496.2 MiB           5,564.2 MiB (2 steps), 5,499.9 MiB (66 steps)
final proof, 2 steps     78,493,265 B          68,052,561 B
final proof, 66 steps    443,995,541 B         384,135,573 B
verify_ivc, 66 steps     3.391 s               2.880 s            median of 3; 2.851 to 2.911
max RSS (verifier)       5,496.2 MiB           5,403.8 MiB        in IvcKey::new
```

- **The spread.** The two 66-step runs differ by 5.6% (196.19 against 185.51 s), and the light-step medians by 6.7% (measured).
- **What moved.** The refresh step (−11%), `finish` (−8%) and `ivc::verify_ivc` (−15%) move by more than the spread (computed from the means). The light step (−7%) and the whole 66-step run (−6%) move by about the spread, so these runs do not show a light-step gain (inferred).
- **Why the refresh step moved.** The refresh circuit has 14.5% fewer rows and 13.5% fewer live columns (Lean `refreshOn_v1_sized`; `vectors/ivc/ivc_v1.json`), so its drop is in line with its size (inferred).
- **The packages** (measured with `ls -l`, unit 2b). The light package's files total 4,942,747 bytes against 5,677,206. The refresh package's files total 26,830,705 bytes against 23,595,265, because `refresh_ccs.bin.xz` grew from 15,459,880 to 19,459,180 bytes, although its raw size fell from 1,218,040,376 to 1,187,771,120. At xz's preset 9e the old file is 15,459,880 bytes with a 64 MiB dictionary and 19,063,096 with 256 MiB, and the new one 19,459,180 and 15,102,152 (measured). The compressed size depends on the dictionary, not on the decoder.
- **`pgl-package`** wrote the new packages in 779 seconds at a peak resident set of 12.18 GB, one run under concurrent load (measured, unit 2b). It is not comparable with the 382 and 383 seconds at 9.58 GB of DR-022's packages, measured on 2026-11-10 at a load average of 4.
