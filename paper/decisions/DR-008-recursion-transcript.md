# DR-008: A transcript for the recursive verifier, Poseidon2 over F_q

Status: **Accepted** for v1 by the user, 2026-10-21. The user chose Poseidon2 "unless the ProtogaLattice paper says otherwise". The paper names no hash: it models one as a random oracle (Definition 15, line 937), and it aims at small verifier circuits (line 15). Implemented in Lean on 2026-10-21, with test vectors (see Verification). This record replaces DR-007's hash, framing and samplers. It keeps DR-007's order of operations, the content of the statement except one digest, the proof's layout and wire bytes, and the verifier's checks. **Amended by DR-010**, 2026-10-21: the step's I/O pattern starts with Π_CCS's operations. **Amended by DR-012**, 2026-10-22: v1's field is Goldilocks, so the permutation is Plonky3's published Goldilocks instance instead of one derived for v1's earlier modulus, and a challenge of `C` is read from field elements, 42 since 2026-10-27 (54 before). **Amended by DR-014**, 2026-10-27: when the CCS has a state width `w > 0`, the statement absorbs `pgl/state` after `fresh/cm`. **Updated for DR-010's one-element layout**, 2026-10-27: at `m = 2^23` Π_NC has 29 rounds and the fold degree 24, so the pattern, the tags, the known answers and the costs below are recomputed. **Updated for DR-012's ring Φ_43**, 2026-10-27: they are recomputed again at `N = 42` and κ = 29. **Amended by DR-020**, 2026-11-10: the refresh step has a second pattern under the step's domain, `refreshPattern`, with `dec/children`, `sum/theta`, the claims of 16 instances and 16 challenges `c` (DR-020 section 4, `SPEC.md` section 5.7), and `pgl/index` is the depth of the slot a step folds into. **Amended by DR-015**, 2026-10-28: the step's pattern is DR-015's, one sum-check (`sum/…`) and the fold with `σ` and without `g`; the accumulator digest hashes `(cm, r, Y, β, e, u)`, 1,810 elements; and the parameter word `d` is 1. So the pattern, the tags, the known answers and the costs below are recomputed again. **Amended by DR-018**, 2026-11-06: v1 has the recursion circuit this record prepares for. `F'` runs the step's transcript and the accumulator digest on this sponge in its rows, so one proof is checked natively and in the circuit (DR-018, Phase 4). The IVC adds a fourth domain, `ProtogaLattice/v1/ivc/poseidon2`, for the state hash `H(pp, i, z_0, z_i, acc/digest(U_i))`. Its pattern is an absorb under `ivc/state` of `9 + 2·zw` elements, then a request under `ivc/digest` of 4 elements of `F_q`, so it absorbs 41 elements at v1, where `zw = 16` (`SPEC.md`, sections 5.2 and 5.6). It takes `acc/digest` instead of the accumulator, as "The statement" proposes below. `F'` is R1CS, 4 rows per S-box (DR-018, item 4). **Amended by DR-022**, 2026-11-13: the hash is Poseidon2 over `q = 2^64 − 59`, width 16 and rate 12, with `x^3`, 8 full and 42 partial rounds and the reference's Grain constants for `q`, by this record's rule. A challenge of `C` takes 64 elements, coefficient `(x mod 5) − 2`. **Updated for DR-022's field and ring**, 2026-11-13: the body is recomputed at q = 2^64 − 59, N = 64 and κ = 18. Its costs are counted in rows of `F'`, DR-019's `a·b·b = c`. **Amended by DR-023**, 2026-11-14: a challenge of `C` is SuperNeo's decoder on 5 squeezed elements, the base-5 digits of their combination, so a request for `k` challenges squeezes `5k` elements and the tags do not change. The step's transcript makes 233 permutations instead of 253, the samples' digest is `80abf330…`, the hashing totals 573 permutations and 97,410 rows instead of 593 and 100,810, and a challenge takes 628 rows of `F'` instead of 5,056 (computed, `paper/checks/poseidon2_params.py`; Lean `V1SpongeCalls`, `drawFC_sized`). The body below is recomputed. **Amended by DR-024**, 2026-11-14: a refresh has 14 children, so `refreshPattern` absorbs the claims of 15 instances and requests 15 challenges `c`, 75 elements (`SPEC.md` section 5.7). The step's pattern, the tags and the costs below do not change. **Amended by DR-025**, 2026-11-14: the permutation is the instance v1 shares with SuperNeo, with 8 full and 43 partial rounds, the reference's Grain constants for `(8, 43)` and SuperNeo's small-integer diagonal. `R_P` is the larger of the reference's rule with its margin and the fewest partial rounds that meet ePrint 2026/1905's bound. A permutation takes 171 rows of `F'`, and the hashing totals 573 permutations and 97,983 rows instead of 97,410 (computed, `paper/checks/poseidon2_params.py`). The tags do not change. The known answers and the body below are recomputed. **Amended by DR-026**, 2026-11-14: v1's instance is SuperNeo's, `x^7` with 8 full and 22 partial rounds, the reference's Grain constants for `(8, 22)` and the same diagonal. 22 is the reference's count, above the 19 that ePrint 2026/1905's bound needs. A permutation takes 150 rows of `F'`, each S-box one row `a · b · b + s^7 = c`. v1's largest size is `2^22`, and there the hashing totals 651 permutations and 97,650 rows (computed, `paper/checks/poseidon2_params.py`). The tags change with the parameter words, which now hold `m = 2^22` and `n = 8`. The known answers and the body below are recomputed. **Amended by DR-027**, 2026-11-18: v1's step is DR-027's stacked step, and v1 drops DR-020's refresh, so `refreshPattern` no longer describes v1 and `pgl/index` is the accumulator's fold index again. The step's pattern has 71 operations (Lean `V1StackSpongeCalls`). After the last `sum/r` it absorbs `sum/values`, 24 elements, the fresh input's 6 values of `E` then the accumulator's, squeezes `sum/lambda`, 3 of `E`, and absorbs `sum/claims`, 256 elements, `Ŷ_1` then `Ŷ_0`, against 1,280. The fold runs at `t = 1`, so `fold/F` absorbs 64 elements, against 256 (read, `vectors/stack_fs/tags.json`). The accumulator digest absorbs DR-027's accumulator in generator form, `(cm, r, r'_lo, λ⃗, μ, Ŷ, β, e, u)`, 1,544 elements in 129 permutations at rate 12, against 2,220 and 185 (Lean `V1StackAccDigest`, `V1StackSpongeCalls`). The transcript takes at most 182 permutations, against 281 (Lean `V1StackSpongeCalls`). So the hashing is 440 permutations per fold, against 651 (computed, DR-027), 66,000 rows of `F'` at 150 each (inferred). The parameter words do not change, and the tags change with the patterns: the step's is `(10363939521954653147, 10395999000549289217)` and the digest's `(2501339589988984624, 1024113481679630118)` (read, `vectors/stack_fs/tags.json`, which Lean emits). DR-027's unit F6 put the stacked step in the paper checks on 2026-11-18, so the pattern, the known answers and the costs in the body below, which `poseidon2_params.py` computes, are the stacked step's, with DR-015's step's as history.

The record marks where its claims come from. "Lean" means a theorem in `formal/` proves it. "Computed" means `paper/checks/poseidon2_params.py` computes and asserts it. "Inferred" means this record derives it. "Read" means a cited source says it. "Measured" means a timed run that the cited record reports.

## Problem

A recursive verifier circuit proves, inside the constraint system that is being folded, that the previous step's verifier accepted. It must recompute every Fiat–Shamir challenge, so the transcript hash runs inside the circuit.

- DR-007's hash is SHAKE256. Keccak works on bits, and a Keccak-f permutation is commonly quoted at about 150,000 R1CS constraints (read, not measured here). DR-007's transcript absorbs tens of kilobytes at a 136-byte rate, so its hash alone would cost tens of millions of constraints (inferred).
- SuperNeo designs for this cost (read, `docs/SuperNeo.pdf.md`). Its sum-check and norm checks run over the field, not the ring (line 76). The recursive verifier then hashes field elements, and schemes that hash ring elements pay for many times more data (lines 82 and 107). Its fields are chosen so the final proof compresses without field emulation (line 119).
- SuperNeo, a Neo implementation, uses Poseidon2 over Goldilocks with width 16, capacity 4, rate 12, 8 full and 22 partial rounds (read, SuperNeo's `crates/neo-params/src/poseidon2_goldilocks.rs`).

## Decision

### The permutation

Poseidon2 (Grassi, Khovratovich, Schofnegger, ePrint 2023/323) over `F_q`, `q = 2^64 − 59` (DR-022), SuperNeo's instance (DR-026). Its S-box is `x^7`, its round constants follow the reference's rules for `q`, its partial rounds are the reference's count, which is above what ePrint 2026/1905's bound needs (computed, `paper/checks/poseidon2_params.py`), its internal diagonal is SuperNeo's and its 4×4 matrix is Plonky3's (read). Before DR-026 v1 used DR-025's instance, `x^3` with 43 partial rounds and the same diagonal. Before DR-025 it used DR-022's instance, `x^3` with 42 partial rounds and the reference's own diagonal for `q`. Before DR-022 it used Plonky3's `default_goldilocks_poseidon2_16` (`p3-goldilocks` 0.8.0).

| Parameter | Value | Source |
|---|---|---|
| Field | `F_q`, `q = 2^64 − 59` | DR-022 |
| S-box | `x^7`, SuperNeo's, with `gcd(7, q − 1) = 1`; a permutation with inverse `x ↦ x^10540996613548315175` | DR-026; Lean `SboxPermutation` |
| Width `t` | 16: capacity 4, rate 12 | chosen |
| Rounds | `R_F = 8` full (4 + 4), `R_P = 22` partial | computed; DR-026 |
| External matrix `M_E` | `circ(2·M4, M4, M4, M4)`, `M4 = circ(2, 3, 1, 1)`, MDS modulo `q` | read, Plonky3 `MDSMat4`; computed |
| Internal matrix `M_I` | `J + diag(d)`, `d = [1, 2, −2, 3, −3, 4, −4, −5, 6, −6, 7, −7, 8, −8, 9, −9]` in `F_q`, SuperNeo's | read, DR-025; computed; `vectors/poseidon2/v1.json` |
| Round constants | 150, from the reference's Grain LFSR for `(8, 22)` | computed; `vectors/poseidon2/v1.json` |

The permutation applies `M_E`, then 4 full rounds, 22 partial rounds and 4 full rounds.
- A full round adds 16 constants, applies `x^7` to every element, then applies `M_E`.
- A partial round adds one constant to element 0, applies `x^7` to element 0, then applies `M_I`, which maps `x` to `y_i = Σ_j x_j + d_i x_i`.
- The 150 constants are 16 per full round and one per partial round, in round order.
- The SHA-256 of the constants followed by `d`, as 8-byte little-endian words, is `92cf8267fbf1cefd9abec22f0868024a6c3b4c6b9d33d3e3931961d2e4c6b8fc`.
- The permutation of `(0, 1, …, 15)` starts `0x6c19d75e3d73bf90, 0x06b1a0b06ce9921d`. The script pins all 16 outputs, and `vectors/poseidon2/v1.json` holds them with the constants and `d` (computed).

The script implements the permutation itself and checks it against published data. It reproduces HorizenLabs' known-answer vector for Goldilocks at width 12 (their diagonal and 4×4 matrix) and Plonky3's `test_default_goldilocks_poseidon2_width_16` vector (computed against `poseidon2.rs`, `poseidon2_instance_goldilocks.rs` and `p3-goldilocks`, read). Those vectors test the round order, the constants' layout and both matrices. The same code then runs over `q`.

How each value was checked:

- **Round numbers.** The reference's security inequalities (statistical, interpolation, three Gröbner-basis bounds, and the binomial bound of ePrint 2023/537), its search for the cheapest pair, and its margin of `R_F + 2` and `R_P · 1.075` (read, HorizenLabs `poseidon2_rust_params.sage`) give `(8, 42)` for `q` at width 16 with `x^3`, and `(8, 22)` with `x^7` (computed). The script's reimplementation reproduces ten published pairs: Goldilocks at widths 8, 12 and 16, BabyBear, KoalaBear and Mersenne-31 at widths 16 and 24, and BN254 at width 3 (computed). This checks the reimplementation, not security: the published pairs come from the same rules. DR-025 then takes `R_P` as the larger of the reference's count and the fewest partial rounds at which ePrint 2026/1905's bound `C_res2 = 3^(2.5(R_F − 1) + 1.5 R_P)` reaches `2^128` at `R_F = 8`. For `x^3` the bound is `2^127.59` at 42 and `2^129.97` at 43, which gave DR-025's `R_P = 43`. For v1's `x^7` the bound is `7^(2.5(R_F − 1) + 1.5 R_P)`, `2^129.14` at 19 and `2^141.77` at 22, so the reference's 22 stands (computed; DR-026).
- **Round constants.** The reference's Grain LFSR, seeded with the field type, the S-box type, `n = 64`, `t = 16`, `R_F` and `R_P`, gives v1's 150 constants at `(8, 22)`, with the S-box type of `x^7`. The same generator reproduces HorizenLabs' Goldilocks constants at widths 8 and 12 and Plonky3's at width 16 (computed).
- **Internal diagonal.** `d` is SuperNeo's list of small integers (DR-025), and the script checks the reference's conditions on it (computed). The minimal polynomial of `M_I^k` is irreducible of degree 16 for every `k ≤ 32`. With one S-box `e_0` generates `F_q^16` under `M_I^k` for every `k ≤ 64`, the subspace-trail check. `M_I` is invertible, and the entries of `d + 1` are distinct and outside `{0, 1}`. The reference's own procedure, `generate_matrix_partial`, continues the Grain stream after the constants and keeps the first draw of 16 words that meets the minimal-polynomial condition. The script's copy of it reproduces HorizenLabs' published diagonals for Goldilocks at widths 8, 12 and 16 and for BabyBear at width 16 (computed). Before DR-025 v1's diagonal was that procedure's 25th draw for `q`, of full-size field elements. Natively the two instances run alike, at a median of 1,822 ns per permutation for DR-025's and 1,795 ns for DR-022's (measured, DR-025, on the `x^3` instances before DR-026). The circuit pays nothing for either diagonal, since a row of `F'` takes linear combinations of columns, as an R1CS row does (inferred).
- **Width.** Capacity 4 is 256 bits, so generic attacks on the sponge cost about `2^128` (computed by `v1_security.py`, from the sponge bound `c·log₂ q / 2`). That meets DR-012's target for the hash, which DR-022 keeps. This bounds the sponge only. The protocol's own errors and the Fiat–Shamir loss of about one factor of the number of hash queries come on top (DR-012). Width 16 needs the fewest rows per step among 8, 12 and 16, and it is the width of Plonky3's and SuperNeo's instances. Width 24 saves about 14% (computed, below). Before DR-022 it saved about 10%, and about 12% before DR-015.

### The sponge

The sponge is a duplex over `F_q` with a 16-element state: elements 0 to 11 are the rate and 12 to 15 the capacity. The design follows SAFE (ePrint 2023/522, read: the protocol's metadata goes into the capacity), and the positions below are its rule.

- **Start.** The state is zero except elements 12 and 13, which hold the tag. The absorb position is `a = 0` and the squeeze position is `s = 12`.
- **Absorb one element `x`.** If `a = 12`, permute and set `a = 0`. Add `x` to element `a`, then increase `a` by one. After an absorb, set `s = 12`.
- **Squeeze one element.** If `s = 12`, permute and set `s = 0` and `a = 0`. Output element `s`, then increase `s` by one.

So a squeeze after an absorb always permutes first. Consecutive squeezes continue where the last one stopped. An absorb after a squeeze adds into the positions from 0, and permutes only when the rate is full. The script implements this rule, and its run of a step pins the result (below).

**The tag** is a constant of the parameter set, computed once outside the circuit. It is the first 16 bytes of SHAKE256 of the I/O pattern, written in DR-007's framing, read as two 8-byte little-endian words mod `q`. The pattern has these frames:
- an absorb of `"pgl/domain"` with the domain's bytes;
- an absorb of `"pgl/params"` with DR-007's 12 parameter words of `Params.v1`;
- one frame per operation.

An absorb's payload is its element count, 8 bytes little-endian. A squeeze's payload is the sample kind (`0x01` for `C`, `0x02` for `E`, `0x03` for elements of `F_q`) and the number of samples, 4 bytes little-endian.

The step's pattern at v1 (a CCS with `2^22` rows and columns, `s = 4` and degree 7, `m = 2^22`, DR-026), DR-027's stacked step's since 2026-11-18, with domain `ProtogaLattice/v1/step/poseidon2`, 71 operations:

| Operation | Label | Count |
|---|---|---|
| absorb | `pgl/pp` | 4 |
| absorb | `pgl/index` | 1 |
| absorb | `acc/digest` | 4 |
| absorb | `fresh/cm` | 1152 |
| squeeze | `sum/alpha` | 28 of `E` |
| squeeze | `sum/beta` | 6 of `E` |
| squeeze | `sum/gamma` | 1 of `E` |
| for each of 28 rounds: absorb | `sum/round` | 8 in the 6 coefficient rounds, 16 in the 22 position rounds |
| then squeeze | `sum/r` | 1 of `E` |
| absorb | `sum/values` | 24: the fresh input's 6 values of `E`, then the accumulator's |
| squeeze | `sum/lambda` | 3 of `E` |
| absorb | `sum/claims` | 256: `Ŷ_1`, then `Ŷ_0` |
| squeeze | `fold/sigma` | 1 of `C` |
| squeeze | `fold/delta` | 1 of `C` |
| absorb | `fold/F` | 64 |
| squeeze | `fold/alpha` | 1 of `C` |
| squeeze | `fold/c` | 1 of `C` |

The accumulator digest's pattern, with domain `ProtogaLattice/v1/acc/poseidon2`, is an absorb of `acc/instance` (1544 elements), then a squeeze of `acc/digest` (4 elements of `F_q`). The step's tag is `(10363939521954653147, 10395999000549289217)` and the digest's is `(2501339589988984624, 1024113481679630118)` (computed, at κ = 18, `N = 64`, `m = 2^22`, `n = 8` and the words with `d = 1`; Lean's `tests/Exec/ExecDuplex.lean` and `vectors/stack_fs/tags.json` pin the same values). DR-015's pattern, v1's from 2026-10-28 to 2026-11-18, had 69 operations, with no `sum/values` or `sum/lambda`, 1280 elements of `sum/claims` and 256 of `fold/F`, the digest absorbed 2220 elements, and the tags were `(7079062176723390422, 18082746850069708400)` and `(10806807087823367927, 10193398037041000297)`. Before DR-015 the pattern ran Π_CCS's `ccs/…` and Π_NC's `nc/…` operations and `fold/g`, the digest absorbed 5628 elements, and the tags were `(8414417984647142379, 393736072870188367)` and `(7327326143233418621, 7311228143037323199)`.

Labels are not absorbed. The tag fixes the order and length of every operation, so the sponge's input is a fixed-length sequence of field elements for each parameter set. That makes the encoding unambiguous, DR-007's condition 2 (inferred). DR-007's `frames_injective` (Lean) makes the tag input unambiguous too.

**Known answers.** The script runs the step's pattern with the absorbed elements `0, 1, 2, …` in order and pins the results (computed, on DR-027's pattern):
- the run makes 182 permutations;
- `α_0`, the first element of `sum/alpha`, is `(14623931435897819199, 16434336821447844409)`;
- the SHA-256 of every squeezed element is `d9568e2bb57fd1e3cd9c456a773c12f63b366d4a0a8646f49ce86b2af9c75f97`;
- the digest of `0, …, 1543` starts `13515247947300783865` and takes 129 permutations.

On DR-015's pattern the run made 281 permutations, `α_0` was `(10249361149107804804, 15393813783067763828)`, the samples' SHA-256 was `7ab5cf47…` and the digest, of `0, …, 2219`, started `8318706485065074428` and took 185 permutations. Before DR-026 the run made 233 permutations, `α_0` started `2661058816234637195`, the samples' SHA-256 was `b8f0d9a5…` and the digest, of `0, …, 2029`, started `4722979754277701554` and took 170 permutations. Before DR-025 `α_0` started `4204861749603093871`, the samples' SHA-256 was `80abf330…` and the digest started `8351192383364392893`.

Before DR-023 a challenge of `C` read 64 elements, and the run made 253 permutations. Before DR-015 the run made 291 permutations, and the digest of `0, …, 5627` took 469.

### The statement

The statement is absorbed first, as in the table:

1. `pgl/pp`: the digest of the public parameters, 4 elements (DR-011).
2. `pgl/index`: the fold index `j`, 1 element. The verifier still rejects `j ≥ L = 64`. Amended by DR-020, 2026-11-10: `j` is the depth of the slot the step folds into, and the refresh verifier, which runs at any depth, does not check it. Amended by DR-027, 2026-11-18: v1 has one slot and no refresh, so `j` is the accumulator's fold index, and the stacked verifier rejects `j ≥ 64` (`StackFSRejectReason`).
3. `acc/digest`: the accumulator digest, 4 elements. It is the sponge hash above of the accumulator instance, since DR-027 `(cm, r, r'_lo, λ⃗, μ, Ŷ, β, e, u)` in that order: the carried point `r` as 22 elements of `E`, each its two coordinates with the constant one first, 44 elements; the multipliers' generators `r'_lo`, `λ⃗` and `μ`, 14 elements of `E`, 28 elements; and `(18 + 2 + 1 + 2) · 64 = 1472` elements for the ring elements, so 1544 (Lean `V1StackAccDigest`, `V1StackSizes`). From DR-015 to DR-027 it was `(cm, r, Y, β, e, u)`, 2220 elements, and before DR-015 `(cm, x, β, e, u)`, `134 · 42 = 5628` elements.
4. `fresh/cm`: the fresh commitment, `κ · 64 = 1152` elements.
5. `pgl/state`, added by DR-014 (2026-10-27): the step's public state, `s_in` then `s_out`, `2w` elements, each canonical in `[0, q)`. It is absorbed only when the CCS's state width `w` is not 0. At `w = 0` the pattern, the tag and every byte are as above. At `w > 0` the pattern has this absorb before the first challenge, `sum/alpha` since DR-015 (`ccs/tau` before), so the tag binds `w`.

The parameters and the domain are in the tag, not absorbed.

Why the accumulator goes in as a digest: a collision-resistant digest binds the accumulator as well as the instance itself does, so strong Fiat–Shamir still holds (inferred). The verifier must compute the digest from the accumulator it folds, never accept it from the prover. In a recursive circuit the accumulator is also hashed for the circuit's public input. Nova hashes it there together with the verifier key, the index and the IVC state, in one hash. To hash the 1544 elements only once, that public-input hash should take `acc/digest` instead of the accumulator. This adds one small hash of a few elements, which the cost table does not count.

### The step

The step's operations are DR-007's, in the same order, as DR-015 and DR-027 amend them, with payloads as field elements:

- A ring element is its 64 coefficients, canonical in `[0, q)`.
- An element of `E` is its 2 coordinates, the constant coordinate first. A value of DR-027 is one.
- A round message of the merged sum-check is 4 elements of `E` when the CCS's degree `deg` is at most 3, so 8 field elements; a position round sends `deg + 1` elements of `E` when `deg` is above 3.

The proof is 744 field elements: 400 of rounds, 24 of values, 256 of claims and 64 of `F`. On the wire it is 5,952 bytes, every word canonical (computed; Lean `V1StackProofLen`). From DR-026 to DR-027 it was 1936 field elements, 15,488 bytes. Before DR-026 it was 1448 field elements, 11,584 bytes. Before DR-015 it was 1798 field elements, 14,384 bytes.

### Challenges from field elements

- **An element of `E`.** It is 2 squeezed field elements, the constant coordinate first. In the sponge's random-permutation model each squeezed element is uniform in `F_q`, so no rejection is needed (inferred). DR-007's 128-byte sampler for `F_q` goes away.
- **A challenge of `C = [−2, 2]^64`.** It is SuperNeo's decoder on 5 squeezed field elements `x_0, …, x_4` (DR-023, since 2026-11-14). With `n = Σ_k x_k q^k`, coefficient `h` is digit `h` of `n mod 5^64` in base 5, minus 2 (Lean `challengeOfDraw`). A request for `k` challenges squeezes `5k` elements, and challenge `i` reads elements `5i` to `5i + 4`, lane 0 least significant. From DR-022, 2026-11-13, it was 64 elements read as `(x_i mod 5) − 2`, which Lean stated as `valMinAbs_challengeOfWords` with `q mod 5 = 2` (`v1Modulus_mod_five`), both deleted by DR-023. From DR-012's move to Φ_43, 2026-10-27, it was `[−4, 4]^42` read as `(x_i mod 9) − 4`, and before that `[−2, 3]^54` read as `(x_i mod 6) − 2`.
  - Five uniform elements give a uniform `n` below `q^5`. With `q^5 = a · 5^64 + r`, `r` challenges have `a + 1` draws and the others `a` (Lean `card_fiber_challengeOfDraw`). So the decoder's law is within `2^−173` of the uniform law on `C` (Lean `v1_drawDistance_lt`; `2^−173.75`, computed), and no challenge is more than `1 + 2^−171` times as likely as under it (Lean `v1_prob_challengeOfDraw_mem_le`; `1 + 2^−171.84`, computed).
  - So every soundness term computed for uniform challenges on `C` grows by at most the factor `1 + 2^−171` (inferred). Lean's knowledge errors are stated for uniform challenges. The step's union bound `239/q² + 4/5^64`, with the factor on its part `4/5^64` over `C`, stays at 120 bits or more (computed, `paper/checks/v1_security.py`).
  - The challenge lies in `C` by construction (Lean `toRq_sampleChallenge_mem`), and `‖c‖_op ≤ T = 128` (DR-022; Lean `nega64ChallengeSet_T`).
  - The ring is not a field. A difference of two distinct challenges has `‖·‖_∞ ≤ 4`, below DR-022's units bound `√(q/2)`, so it is a unit (Lean `nega64_isUnit`).
  - In the circuit, a challenge is DR-023's wide reduction, 628 rows over 616 columns (Lean `drawFC_sized`). Before DR-023 it was 64 canonical decompositions and residues mod 5, 5,056 rows.

### Cost in a circuit

These figures are rows of `F'` for one step, from the script's run of the rule above, on DR-027's step. A row of `F'` is DR-019's with DR-026's fourth form, `a·b·b + s^7 = c`, and an S-box `x^7` is one row `0·0·0 + x^7 = y`, so a permutation of 150 S-boxes costs 150 rows. They are estimates (computed; the permutation counts are Lean's, `V1StackSpongeCalls`):

| Item | Permutations | Rows |
|---|---|---|
| Transcript | 182 | 27,300 |
| Accumulator digest, input and output | 2 × 129 | 38,700 |
| Total hashing | 440 | 66,000 |

On DR-015's step the transcript took 281 permutations and the digests 2 × 185, 651 in all, 97,650 rows. Before DR-026 a permutation took 171 rows and the total was 573 permutations, 97,983 rows. Before DR-025 a permutation took 170 rows and the total 97,410. Before DR-023 the transcript took 253 permutations and the total 593, 100,810 rows. Before DR-015 the total was 1229 permutations, 737,400 constraints, most of them the two digests of a 5628-element accumulator.

Comparisons:

- Width 24 gives 56,710 rows, width 12 gives 74,930 and width 8 gives 109,306, all at `R_P = 22` (computed).
- Each extra partial round costs one row per permutation, so doubling `R_P` to 44 for extra margin costs 172 rows instead of 150, 15% more (inferred).
- On the row `a·b·b = c`, before DR-026, `x^7` took 2 rows per S-box, 300 per permutation, against 171 for `x^3` at `(8, 43)` (computed; DR-025).
- The application's degree sets the size of the merged sum-check's position rounds, `max(4, deg + 1)` elements of `E` (DR-015). `F'`'s rows have degree 7, so its 22 position rounds send 8 (`SPEC.md` section 2.7). At v1's `2^22` rows the step's knowledge error is between `238/2^128` and `240/2^128` (Lean `V1StackKnowledgeErrors`), and `2^22` is v1's largest size by the owner's choice of 2026-11-17 (DR-027, "Dropping the refresh").

The table does not count several parts:
- the merged sum-check's verifier over `E`;
- the decoding of the challenges of `C`, 628 rows per challenge (Lean `drawFC_sized`);
- the fold's ring products;
- the step's own rows;
- the small public-input hash.

A product of two ring elements that are both variables costs at most `2N − 1 = 127` rows (inferred). Evaluate both at 127 points, multiply pointwise, interpolate, and reduce mod `X^64 + 1`; everything except the products is linear. `paper/checks/recursion_costs.py` counts these and the sum-check verifiers per fold.

## Consequences

- **One proof for both verifiers.** The Rust verifier and the recursive circuit derive the same challenges, so a proof checked natively is the same proof a circuit checks.
- **Lean.** The step's verifier, prover and their theorems take the hash as a parameter (`FSHash`, `Exec/FiatShamir/Step.lean`). DR-007's framing theorems carry over to the tag input.
- **Security.** v1's instance over `q` has had less public cryptanalysis than Plonky3's Goldilocks instance, which v1 used before DR-022. Its round counts carry the reference's margin, which is above what ePrint 2026/1905's bound needs for `x^7` (DR-025, DR-026). Recent Gröbner-basis work questions how exact the partial-round counts are (read, abstracts only):
  - ePrint 2025/954 reports that the original analysis can under- or overestimate the rounds needed, depending on the instance, and concludes that Poseidon2 remains secure against its attacks.
  - ePrint 2026/1792 reaches or exceeds the recommended internal rounds for several instances in its cost model.
  - Neither reports a full-round attack. Still, the margin may be thinner than the rule assumes.
- **Scope.** v1 has no recursion circuit (DR-002), but it adopts this transcript now, so the circuit can later check the same proofs. Changing the transcript after the Rust verifier exists would mean regenerating every proof and vector. Since DR-018 (2026-11-06) v1 has that circuit, `F'`, and it checks the same proofs.

## Verification

`paper/checks/poseidon2_params.py` runs in paper CI. It asserts each of these (computed):

- The ten published round-number pairs, `(8, 22)` by the reference's rule for v1 with `x^7`, and that ePrint 2026/1905's bound needs 19.
- Published Goldilocks constants at widths 8, 12 and 16.
- HorizenLabs' published diagonals for Goldilocks at widths 8, 12 and 16 and for BabyBear at width 16.
- HorizenLabs' width-12 and Plonky3's width-16 known-answer vectors.
- v1's diagonal, SuperNeo's, with the reference's conditions on `M_I`, and that `M4` is MDS modulo `q`.
- The SHA-256 of v1's constants and diagonal, and `vectors/poseidon2/v1.json`.
- The permutation of `(0, …, 15)`.
- Both tags.
- The step run's permutation count, `α_0` and the samples' digest, and that `fold/delta` lies in `[−2, 2]^64`.
- The accumulator digest.
- The cost table, by width.
- The decoder's distance `r (5^64 − r) / (5^64 q^5) < 2^−173` and its bias `(a + 1) 5^64 / q^5 < 1 + 2^−171`, with `q^5 = a · 5^64 + r`.

The tags and the runs hash DR-007's parameter words. The script's words are `vectors/params/v1.json`'s, which Lean writes (read, 2026-11-14).

Lean (`formal/ProtogaLattice/`):

- `Implementation/Transcript/Hash/Poseidon2.lean` implements the permutation in Lean's core, with `v1`'s constants and diagonal from the script and the reference's Grain generator (`grainConstants`). `tests/Exec/ExecPoseidon2.lean` checks by `#guard`:
  - `grainConstants` over `q` at `(8, 22)` gives `v1`'s table of 150 constants;
  - `v1Diagonal` is the script's diagonal, whose conditions only the script checks;
  - the permutation of `(0, …, 15)` is `vectors/poseidon2/v1.json`'s.
- `Spec/Transcript/Duplex/Model.lean` defines the duplex with this record's positions, as a computation whose queries are the permutation's calls, and `Implementation/Transcript/FiatShamir/Duplex.lean` answers those calls with Poseidon2 and adds the tag, the oracle on a transcript (`Duplex.oracle`) and the hash. DR-013's permutation step answers the same calls with a uniform permutation. `tests/Exec/ExecDuplex.lean` reproduces the script's known answers on DR-027's pattern of 71 operations: both tags, the first two elements of `sum/alpha`, the coefficients of `fold/delta`, the accumulator digest of `0, …, 1543`, and the runs' 182 and 129 permutation calls. `V1StackSpongeCalls` (`tests/Exec/ExecFiatShamir.lean`) proves the bounds 182 and 129 for every run of the patterns.
- `FiatShamir/Step.lean` gives the step its hashes as `FSHash` (an oracle and an accumulator digest), with DR-008's in `v1Hash`. The statement absorbs `pp`, the index, the digest and the fresh commitment. Every theorem of `FiatShamir/StepSpec.lean` holds for every `FSHash`, so for DR-008's: `fsVerify_eq_some_iff`, `fsVerify_eq_none_of_length`, `fsProof_spec` and `fsVerify_fsProve`. In `tests/Exec/ExecFiatShamir.lean` they are the targets `FSVerifyAccepts`, `FSRejectsLength`, `FSChallengesAgree`, `FSComplete` and `FSCompleteHonest`.
- The samplers (`Proofs/Transcript/FiatShamir/Spec.lean`, target `SamplersInSets`):
  - a challenge read from bytes lies in `[−2, 2]^64` (`toRq_sampleChallenge_mem`), and the challenge read from five field elements is `challengeOfDraw` of them (`sampleChallenge_elems`, `valMinAbs_challengeOfDraw`);
  - each challenge has `⌊q^5/5^64⌋` or `⌊q^5/5^64⌋ + 1` draws (`card_fiber_challengeOfDraw`), so the decoder's law is within `2^−173` of the uniform law on `C` (`v1_drawDistance_lt`) and its bias below `1 + 2^−171` (`v1_prob_challengeOfDraw_mem_le`), both in `Proofs/Transcript/Encoding/Law.lean`;
  - an element of `E` read from two elements is exactly them (`sampleE_wordBytes`).
- The sponge's fixed lengths hold by construction. The tag fixes each operation's length, and the tag's input is DR-007's frames, which `frames_injective` reads back uniquely. No separate theorem states it.
- `#guard` runs over v1's ring with `v1Hash`: the honest proof is accepted; a changed byte, an extra byte and the fold index 64 are rejected for their reasons. On a step whose input was folded, the final check fails without the accumulator's claims and with the sign of `ẽ_1` changed (`tests/Exec/ExecFiatShamir.lean`, on DR-015's step).

Vectors in `vectors/fs/` (`vectors/README.md`), on DR-015's step since 2026-10-28 and on DR-022's field and ring since 2026-11-13:
- 9 transcript cases: permutations, a duplex run across the rate, hashes and challenges;
- 8 tags, the step's and the accumulator's at v1 and at the vectors' sizes;
- 9 accepted steps, with digests, challenges and outputs;
- 19 rejected steps, each with the reason it is rejected.

`vectors/fs_check.py` rebuilds all of them with the script's independent Poseidon2 and duplex. The Rust crate `pgl-hash` reproduces them, and `vectors/poseidon2/v1.json`, in its tests.

Not proved: Fiat–Shamir security, and Poseidon2's security as a random permutation. Both are assumptions.

## Open

- **A cryptanalyst's view** of whether to add margin beyond the 22 partial rounds, the reference's count for `x^7` (DR-026). Each extra partial round costs one row of `F'` per permutation (computed).
- **The IVC state.** The layout of the circuit's public input (DR-007, Open). Resolved by DR-018 (2026-11-06): the public input is the state hash before and after the step, `w = 4` (`SPEC.md`, section 5.6).
- **The circuit's constraint degree.** Degree 7 would cut the hashing cost to a quarter, at 8 elements of `E` per position round of the merged sum-check. Settled by DR-018 (2026-11-01), item 4: R1CS. Degree 7 would shrink `F'` by a factor of 2.9, not 4, and cost a larger proof and new proofs at `s = 4`. DR-019 (2026-11-10) then made `F'`'s rows `a·b·b = c`, and from DR-022 each S-box `x^3` was one row. DR-026 (2026-11-14) took degree 7 after all, with `s = 4` and the row `a·b·b + s^7 = c`, so each S-box `x^7` is one row and a position round sends 8 elements of `E`.
