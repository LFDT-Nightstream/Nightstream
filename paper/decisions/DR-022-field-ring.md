# DR-022: The field 2^64 − 59 and the ring X^64 + 1

Status: **Accepted** by the owner, 2026-11-13, for the field, the ring, κ = 18, SHAKE for the challenges F′ does not recompute, and Akita in place of WHIR ("implement the update to this new field and ring. yes, write the decision record with rank 18 … we also accept SHAKE for the challenges"). The other choices below are Claude's, made while the owner was away, and are marked as such and logged with the words that reverse each. This record replaces DR-012's Goldilocks and `Φ_43` everywhere: Lean, the executable reference, the vectors and Rust. No second profile is kept, and the Goldilocks, `Φ_43` and WHIR code is deleted ("remove all of the depcreated code related to whir, goldilocks, etc we dont want to accumulate bloat"). **Amended by DR-024**, 2026-11-14: a refresh has 14 children, so the Module-SIS table's refresh rows move to `8T(2^14 − 1 + 64T) = 25,164,800` (Lean `V1BoundedChain`). At κ = 18 that bound gives 162.10, 135.20 and 122.70 bits at `m = 2^23` and 157.63, 130.52 and 118.46 at `2^24`, by the default model, ADPS16 classical and ADPS16 quantum (computed, the lattice estimator at `3e48ef4`, `paper/checks/msis_estimates.json`). κ = 17 gives 152.01, 124.68 and 113.16 at `2^23`, so κ = 18 is the smallest rank at 120 bits in all three models (computed, `v1_security.py`). The table below keeps this record's figures at 15 children. **Amended by DR-025**, 2026-11-14: v1's Poseidon2 is the instance it shares with SuperNeo, `x^3` with 8 full and 43 partial rounds, the reference's Grain constants for `(8, 43)` and SuperNeo's diagonal `[1, 2, −2, 3, −3, 4, −4, −5, 6, −6, 7, −7, 8, −8, 9, −9]`. 43 is the larger of the reference's count, 42, and the fewest partial rounds at which ePrint 2026/1905's bound reaches `2^128`, `2^129.97` at 43 against `2^127.59` at 42 (computed, `poseidon2_params.py`). A permutation is 171 S-boxes and 171 rows of F′. Natively the shared instance's median is 1,822 ns per permutation against 1,795 ns for this record's (measured, DR-025), so the native count in "Poseidon2 for q" does not show in the time. That section keeps this record's instance as history. **Amended by DR-026**, 2026-11-14: v1's Poseidon2 is SuperNeo's instance, `x^7` with 8 full and 22 partial rounds, the reference's Grain constants for `(8, 22)` and the same diagonal. A permutation is 150 S-boxes and 150 rows of F′, on the row `a · b · b + s^7 = c`. v1's largest size is `2^22`, so its key has `2^22` ring elements. The Module-SIS figures at `m = 2^23` bound v1's from below, since a solution on the narrower key pads to one on the wider (Lean `MSISPadWidth`). The estimator was not run again. **Amended by DR-027**, 2026-11-18: v1 drops DR-020's refresh, so the table's refresh rows no longer apply, and v1's largest Module-SIS bound is the stacked light chain's 16,777,216, the table's "Chain" row (Lean `V1StackFoldChain`). κ = 18 rests on that bound. On a key of `m = 2^23` the lattice estimator gives κ = 18 167.68, 141.04 and 128.00 bits by the default model, ADPS16 classical and ADPS16 quantum, and κ = 17 157.03, 129.94 and 117.93, so κ = 18 is the smallest rank at 120 bits in all three models there. On v1's own key of `m = 2^22`, κ = 17 gives 161.77, 134.90 and 122.43 and meets all three; κ stays 18 there, the owner's choice above, because the rank is joint with SuperNeo (computed, the estimator at `3e48ef4` with Sage 10.9, rerun 2026-11-18 for DR-027's unit F6 at κ = 12 to 22 on both keys, `paper/checks/msis_estimates.json`; `v1_security.py` asserts each). **Amended by DR-028**, 2026-11-18: DR-028 is the Akita record, with Akita at SuperNeo's configuration on this field and ring, v1's largest step `2^20` once its unit C5 lands, and Akita's knowledge soundness as a named assumption.

**Amended by DR-031**, 2026-11-20. v1's κ is 16, the owner's choice of that day ("go with κ = 16"). DR-028 shrank v1's key to `2^20` ring elements, and on that key κ = 16 is the smallest rank at 120 bits in all three of the lattice estimator's cost models (DR-031). SuperNeo keeps κ = 18. This record's figures at κ = 18 are as computed then.

The record marks where its claims come from. "Read" means a cited source says it. "Computed" means a script named beside it prints it. "Inferred" means this record derives it. "Lean" means a Lean target proves it.

## Problem

- **WHIR made the final proof small, but its setup is slow.** DR-021 (option B, on the unmerged branch `claude/compression-fuzz`) compresses the final proof with WHIR, from 385,342,373 to 2,833,805 bytes after 66 steps. Its setup trees take 78.4 s per key (measured, DR-021 unit 4f). That is about 461 million Poseidon2 permutations over the 29 key rows at rate 1/2 (computed).
- **Akita needs another field.** Akita (Dao et al., ePrint 2026/1983, read) is a lattice polynomial commitment from Module-SIS with proofs of 58–68 KB. It needs `R_q = Z_q[X]/(X^d + 1)` with d a power of two and `q ≡ 2s + 1 (mod 4s)` for a small s (§3.1, eq. 20, read). Goldilocks has `2^32 | q − 1`, so `X^d + 1` splits completely, and Akita's invertibility bound `q^{1/s}/√s` is 2^−2 at d = 64 (computed).
- **The paper's ring is `X^N + 1`.** The paper states ProtogaLattice over `Z_q[X]/(X^N + 1)` with N a power of two (§2.3, read, DR-012). DR-012 left it for Goldilocks.

## Decision

| | DR-012 (v1 until now) | DR-022 | Source |
|---|---|---|---|
| Field | `q = 2^64 − 2^32 + 1` | `q = 2^64 − 59`, prime, `q ≡ 5 (mod 8)` | the owner; Akita's p64 (read, App. N.1) |
| Ring | `F_q[X]/(Φ_43)`, N = 42 | `F_q[X]/(X^64 + 1)`, N = 64 | the owner |
| Splitting | irreducible (a field) | 2 irreducible factors of degree 32 (`ord_128(q) = 32`) | computed |
| Units | every nonzero element | every nonzero c with ‖c‖∞ < √(q/2) ≈ 2^31.5 | inferred (below); Lean `negaIsUnit_of_infNorm_le`, `nega64_isUnit` |
| Challenges | `[−4, 4]^42`, 2^133.1 | `[−2, 2]^64`, 5^64 ≈ 2^148.6 | Claude; smallest symmetric box meeting the target (below) |
| Expansion factor | T = 336 | T = N·B_C = 128 | the paper's §6.1 (read, DR-012) |
| Module-SIS rank | κ = 29 | κ = 18 | the owner |
| Sum-check extension | `F_q[u]/(u² − 7)` | `F_q[u]/(u² − 2)`, `\|E\| ≈ 2^128` | computed: 2 is a non-square since `q ≡ 5 (mod 8)` |
| Poseidon2 | Plonky3's Goldilocks instance, `x^7`, 8 + 22 rounds | t = 16, rate 12, `x^3`, 8 + 42 rounds, Grain constants for q | Claude; DR-008's rule (below) |
| Ring element | 336 bytes | 512 bytes | computed |
| Final proof | DR-020's witnesses | the same until the Akita record | Claude |

### Units in `X^64 + 1`

`X^64 + 1 = (X^32 − r)(X^32 + r)` with `r² = −1` in F_q, and both factors are irreducible because `ord_128(q) = 32` (computed: `q mod 128 = 69`, and `69^32 ≡ 1 (mod 128)` for the first time at 32). A nonzero c is a non-unit only if one factor divides it. Say `X^32 − r` does. Then `c_i + r c_{i+32} ≡ 0` for every `i < 32`. Squaring gives `c_i² + c_{i+32}² ≡ 0 (mod q)`. If ‖c‖∞ < √(q/2), the left side is below q, so `c_i = c_{i+32} = 0` for every i, and c = 0 (inferred). This is Lyubashevsky and Seiler's bound for two factors (ePrint 2017/523, Cor. 1.2, as Akita states it, read). Differences of challenges have ‖·‖∞ ≤ 4, far below 2^31.5.

### The challenge box

DR-012's knowledge error is about `153/|E| + 18/|C|` (`V1KnowledgeErrors`). With `|E| ≈ 2^128`, the first term is 2^−120.74 as before (computed).
- **`[−1, 1]^64`.** 18/3^64 = 2^−97.2. This misses the 2^−120 target (computed).
- **`[−2, 2]^64`.** 18/5^64 = 2^−144.4 (computed). This is the smallest symmetric box that meets the target. The asymmetric `[−1, 2]^64` also meets it, at 2^−120.58 (computed), and was not chosen because DR-012's boxes are symmetric and its T = N·B_C assumes one.

### Module-SIS at κ = 18

DR-012's convention applies: Module-SIS in ∞-norm, estimated as SIS in ℓ2 with the bound `β∞·√(mN)` over the whole width. The lattice estimator ran at commit `3e48ef4` with Sage 10.9, and `paper/checks/msis_cost.py` matches it to 0.01 bits on all 25 instances it records (computed, 2026-11-13: SuperNeo's and Table 5's 7, the refresh's bound at κ = 12 to 22, and the four bounds at κ = 18 and widths `2^23` and `2^24`). The bounds are DR-012's formulas with T = 128. The largest is the refresh's `8T(2^15 − 1 + 64T)` (inferred; Lean restates them in unit 1).

| Instance, κ = 18 | β∞ | Default | ADPS16 classical | ADPS16 quantum |
|---|---|---|---|---|
| Refresh, m = 2^23 | 41,942,016 | 155.40 | 128.19 | 116.34 |
| Refresh, m = 2^24 | 41,942,016 | 151.22 | 123.81 | 112.36 |
| Chain, m = 2^23 | 16,777,216 | 167.68 | 141.04 | 128.00 |
| Fold, m = 2^23 | 8,388,608 | 178.01 | 151.84 | 137.80 |
| Binding, m = 2^23 | 6,291,456 | 182.75 | 156.80 | 142.31 |
| DR-012's v1, κ = 29, refresh | 145,880,448 | 152.38 | 124.98 | 113.42 |

κ = 18 is the smallest rank at which the refresh instance passes 120 bits in both the default model and ADPS16's classical one: κ = 17 gives 145.60 and 117.97 (computed). DR-012's target, 120 bits in the default model, is met from κ = 15 (126.84, computed). The owner's κ = 18 adds that margin.

### Attacks on power-of-two cyclotomic rings

Two lines of work claim attacks specific to power-of-two cyclotomic rings. Neither reaches Module-SIS at these parameters (2026-11-13; scripts under the session's `scratchpad/attacks/`).

- **Hao Chen, ePrint 2021/418.**
  - **Setting.** It targets "the decision non-dual Ring-LWE" (Thm 3.1, read), whose only signal is the LWE error.
  - **The broken step.** Its subspace construction needs two large sets whose product lies in a hyperplane. On this ring their density is at most 2^−2048 (computed). The paper needs at least `1/poly(d)`.
  - **Withdrawal.** The author's own 2020/440, revised 2021-12-16, lists 2021/418 "with the serious error" (read).
- **Ming-Xing Luo, arXiv 2604.15858, 2604.22900, 2605.17404, 2605.17412.**
  - **Part IV's input.** Part IV needs a planted short basis, or a principal ideal whose short generator is the secret (p.5, p.15, read). A q-ary lattice's determinant ideal is `(q^κ)`.
  - **Part II's broken step.** Part II's step "σ(M) = ⊕σ(M_i) as orthogonal direct sum" (eq. 70) fails. The index `[M : ⊕M_i]` is 2^8192 for a rank-3 instance at n = 64 and this q (computed).
  - **Part II's own bound.** It gives about 2^48 at n = 64 (inferred), against our bounds of 2^22.6 to 2^27.1. Part II itself calls `exp(Õ(√n))` "a fundamental barrier" (read).
- **The favourable result.** Ducas, Engelberts and de Perthuis (arXiv 2510.10540, read) show that module-BKZ over power-of-two fields needs a blocksize `d − 1` larger than plain BKZ. Φ_43's field gives an attacker a small gain instead.

### Poseidon2 for q

This follows DR-008's rule: the reference's inequalities with its margin, as `paper/checks/poseidon2_params.py` reimplements them and checks them against five published instances.
- **The S-box.** The smallest valid α is 3 (computed).
- **The round counts.** They are `(R_F, R_P) = (8, 42)` for `x^3`, 170 S-boxes. For `x^7` they would be `(8, 22)`, 150 S-boxes (computed).
- **Why `x^3`.** It is one cubic row per S-box in F′, where `x^7` takes two (DR-019, inferred). That is 170 rows against 300 per permutation. Natively it is not cheaper with this record's diagonal. Its S-boxes take 340 multiplications against 600, but the internal layer multiplies by 16 full-size diagonal entries in each partial round, 672 against 352, so 1,012 against 952 (computed).
- **Constants.** The constants and the internal diagonal come from the reference's generator and conditions, applied to q.
- **Scrutiny.** This instance has had less public cryptanalysis than Plonky3's Goldilocks one. Its round counts carry the reference's margin.

### Hashes

- **The sponge.** Every challenge that F′ recomputes comes from DR-008's Poseidon2 sponge over this field.
- **SHAKE.** It is accepted for challenges F′ never recomputes (the owner). These are the final proof's polynomial commitment, where Akita's transcript expands challenges with SHAKE (read), plus native-only checks and DR-011's setup. Inside F′, a Keccak-f permutation costs about 150,000 constraints (DR-008, read).

## Consequences

- **WHIR is gone.** It cannot exist over this field: `q − 1` has two factors of 2, and `F_{q^k}^*` has at most `2 + log2 k` (computed). DR-021's compression is therefore not merged. Its layer-1 sum-checks are the starting point of the Akita record. Until then the final proof is DR-020's.
- **Rust's ring multiplication changes.** Today it is a 128-point transform that needs `2^32 | q − 1`. The new ring multiplies through its two factors or through Kronecker substitution (unit 4).
- **F′ changes.** The circuit's canonical-range check (it uses Goldilocks' form today), its ring gadgets and its Poseidon2 gadget change. Lean regenerates F′'s packages, and every vector is regenerated.
- **Lean's generic theorems carry over.** The fold's theorems take any commutative ring with a `NormModel` and a `ChallengeSet` (DR-012, read). What changes is v1's instance: the modulus, the ring, its norms and units, the challenges, E, Poseidon2 and the parameters.

## Units

Each unit ends in a check that passes, and the next starts only after it does.

1. **Lean: the field, the ring and the parameters.**
   - The modulus and its primality.
   - Native arithmetic for `2^64 − 59`.
   - The ring `X^64 + 1`, its norms and expansion factor.
   - The units lemma above.
   - The challenge set and E.
   - κ, the bounds and the knowledge errors.
   - `Φ_43` and the Goldilocks arithmetic are deleted.
2. **Lean: Poseidon2 over q and DR-008's sponge,** with known-answer vectors from `poseidon2_params.py`.
3. **Lean: the circuits.**
   - The canonical-range gadget for q.
   - The ring gadgets for `X^64 + 1`.
   - The `x^3` S-box.
   - F′'s packages, regenerated.
   - The vectors Lean writes, regenerated.
4. **Rust.** `pgl-arith`, `pgl-hash` and `protogalattice` on the new field, ring and parameters. The vectors are reproduced byte for byte.
5. **Checks and documents.**
   - `msis_cost.py` and `msis_estimates.py` on Lean's new `v1.json`.
   - `poseidon2_params.py` pinned to the new instance.
   - `v1_security.py`, SPEC, README, AUDIT, STATUS and CI.
6. **Measurements** of the step, the refresh and the final check at v1's sizes.

The Akita record is DR-028.
