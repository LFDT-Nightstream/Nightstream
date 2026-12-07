import ProtogaLattice.Spec.Parameters.Ring

/-!
# v1's parameters: derived bounds, sizes, validity and the MSIS instances

Paper: Table 3 (lines 731–751), Section 6.1 and Table 4 (lines 753–776) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; DR-001, DR-002, DR-003,
DR-004, DR-010, DR-012 and DR-022 in `paper/decisions/`; ERR-PGL-005, 009, 011, 013, 014 and 016 in
`paper/errata.md`.

`Params` holds Table 3's glossary as natural numbers, with `κ = κ'` (Table 5's convention). The
ring is DR-022's `R_q = ℤ_q[X]/(X^N + 1)`. `B_C` is the
challenge box's half-width, `C = [−B_C, B_C]^N` with `(2B_C + 1)^N` elements. This departs from
Section 6.1's convention, coefficients in `[−⌈B_C/2⌉ + 1, ⌈B_C/2⌉]` and `(B_C + 1)^N` challenges,
which cannot express a symmetric box. The constraint system `f` the fold carries is DR-015's:
the claim rows at a point, `n = s ν` of them for a CCS with `s` matrices plus the witness's `ν`, of
degree `d = 1` (`Protocols.totalDegree_pointRowPoly_le`). The CCS's own degree `deg` sets the
merged sum-check's rounds (`Spec.Parameters.Knowledge`). The deferred boot's profile keeps DR-010's step,
whose fold carried Π_CCS's claim rows of degree `ℓ_n + 1` and the range proof's rows of degree
`log m + 1` (DR-003, ERR-PGL-014), so its `d` is pinned to `24` (`Params.v1Boot`). Each derived
quantity is the bound or count of a result of this project:

* the fold's degree `d + 1` with DR-004's selector and `d` without (`RoK.totalDegree_gatedRP_le`),
  and DR-001's prover message count `t + binom(k + d_fold, d_fold) − 1 − k`, with
  `t = ⌈log₂(n + ν)⌉` for the `n + ν` rows (DR-003 item 3, DR-015);
* the fold's output bound `γ + kTB` (`hfold_complete`), PGL-Boot's output bound
  `(2T(k' − 1) + 1)(b − 1)` (`hboot_complete`), the `k' s` sub-digit folds of DR-004 after each
  boot, each adding `T B_d`, and the accumulator bound after `i` folds
  (`RScheme.run_complete`);
* the extraction and MSIS bounds of `HFoldExtraction` and `BootExtraction`
  (`tests/Paper/Extraction.lean`), as functions of the bound `γ` they are taken at, and the bound
  of every node of DR-004's repaired chain (`chainMSIS_repair_le`, `RepairedChainBounded`);
* proof sizes in bits: ring elements of `N ⌈log₂ q⌉` bits; and, for the deferred boot, DR-010's
  step's proof (Π_CCS, Π_NC by equation (7) with `2b` field elements per round and its ring-valued
  claims `ŷ ∈ R_E`, and the fold's messages), and per boot the `k' s` sub-digits' commitments,
  Π_NC runs at range `B_d` and folds;
* v1's step, DR-027's stacked light step (`Folding/Stack/`): `λ⃗`'s `ℓ₂ = ⌈log₂(s + 2)⌉`
  coordinates for the `s + 2` readings, the fold on `ν` rows with `t = ⌈log₂ ν⌉`, a step's proof
  in bits, the merged sum-check's rounds over `E`, both instances' values and claims and DR-001's
  messages (DR-027 section 7), and the stacked accumulator in elements of `ℤ_q`, what
  `acc/digest` hashes, with its multipliers by their generators.

A profile without a boot has `k' = 0`, and then `b`, `s`, `B_s` and `B_d` are `0` too: the
accumulator starts at `0`, `foldOut` is the bound `LkTB` after `L` folds, and `chainMSIS` is the
bound of every node of the extraction of a run of at most `L` folds (`RepairedChainBounded`, whose
window condition holds for every run that short). v1 has no boot (DR-002).

`Params.FoldChecks` collects the decidable conditions the fold's theorems need: DR-022's field,
ring and challenge set (`q = 2^64 − 59`, `N = 64`, `B_C = 2`, so the challenges are
`[−2, 2]^64`, and `T = 128`, `Params.nega64ChallengeSet`), the grid conditions of
`HFoldExtraction` and Π_NC (`NCSound`, `2b < |S|`), and that every bound of a run of folds and of
its extraction is below `q/2`. `Params.Checks` adds the conditions of a schedule with boots: Π_NC's
grid condition for sub-digits, the decomposition condition `b^{k'} ≥ γ' + 1` of ERR-PGL-011 at the
largest accumulator bound, which with the sub-digit folds is DR-004's budget, DR-004's sub-digit
conditions (`1 ≤ s`, `0 < B_s ≤ 2B_d + 1`, `b − 1 ≤ B_d ∑_{i<s} B_s^i`), and that every norm bound
of the schedule is below `q/2`. `foldCheck` and `check` are their Bool checkers
(`foldCheck_eq_true_iff`, `check_eq_true_iff`). The modulus is fixed, so its primality is proved
once (`FoldChecks.prime`, by `Params.v1_prime`).

MSIS hardness is not provable. `msis` records the instance each binding argument needs, and
`MSISHardFor` names the assumption the parameter owner discharges with a lattice estimate
(`paper/checks/v1_security.py`). With DR-004 the binding arguments are those of the repaired chain
(`.chain`), whose bound covers every node of every schedule's extraction.
-/

namespace ProtogaLattice

open Finset ProtogaLattice.Math

/-- A v1 parameter set (DR-002): Table 3's glossary, with one commitment height `κ = κ'`, and the
shape of DR-010's CCS. -/
structure Params where
  /-- The prime modulus. -/
  q : ℕ
  /-- The ring degree, `R_q = ℤ_q[X]/(X^N + 1)` (DR-022). -/
  N : ℕ
  /-- The height of the commitment key `A`, for fresh and accumulated witnesses. -/
  κ : ℕ
  /-- The witness length over `R_q`. -/
  m : ℕ
  /-- The number of the matrices' claim rows: `s ν` for a CCS with `s` matrices (DR-010, DR-015);
  the witness's `ν` rows are `rows − n`. -/
  n : ℕ
  /-- The degree of the rows the fold folds: `1` for DR-015's claim rows at a point
  (`Protocols.totalDegree_pointRowPoly_le`). -/
  d : ℕ
  /-- Fresh instances per fold. -/
  k : ℕ
  /-- The degree of Π_NC's challenge field `F_{q^ν}` (DR-003). -/
  ν : ℕ
  /-- PGL-Boot's decomposition base. -/
  b : ℕ
  /-- PGL-Boot's number of digits. -/
  k' : ℕ
  /-- Folds between two boots. -/
  L : ℕ
  /-- The norm bound of fresh witnesses. -/
  B : ℕ
  /-- The challenge box's half-width: challenge coefficients lie in `[−B_C, B_C]`, so
  `|C| = (2B_C + 1)^N`. Section 6.1's `B_C` is a box width instead, `[−⌈B_C/2⌉ + 1, ⌈B_C/2⌉]`. -/
  BC : ℕ
  /-- The expansion factor: every challenge has `‖c‖_op ≤ T`. -/
  T : ℕ
  /-- DR-004: sub-digits per digit of PGL-Boot; `0` runs PGL-Boot as printed. -/
  s : ℕ
  /-- DR-004: the sub-digits' base `B_s`. -/
  Bs : ℕ
  /-- DR-004: the sub-digits' norm bound `B_d`, the range of Π_NC on them. -/
  Bd : ℕ
  /-- DR-010: `ℓ_n`, the CCS has `2^{ℓ_n}` rows. -/
  ℓn : ℕ
  /-- DR-010: the CCS's degree. -/
  degCCS : ℕ
  deriving DecidableEq, Repr

namespace Params

/-- DR-007's parameter words `q, N, κ, m, n, d, k, ν, L, B, B_C, T`, which every transcript's tag
absorbs under `pgl/params`. -/
def words (p : Params) : List ℕ :=
  [p.q, p.N, p.κ, p.m, p.n, p.d, p.k, p.ν, p.L, p.B, p.BC, p.T]

/-- `⌈log₂ x⌉`, and `0` for `x ≤ 1`. -/
def clog2 (x : ℕ) : ℕ := if x ≤ 1 then 0 else Nat.log2 (x - 1) + 1

theorem le_two_pow_clog2 (x : ℕ) : x ≤ 2 ^ clog2 x := by
  unfold clog2
  split_ifs with h
  · simpa using h
  · have := Nat.lt_log2_self (n := x - 1)
    omega

theorem exists_eq_two_pow_iff (x : ℕ) : (∃ e, x = 2 ^ e) ↔ x = 2 ^ Nat.log2 x := by
  refine ⟨?_, fun h => ⟨_, h⟩⟩
  rintro ⟨e, rfl⟩
  rw [Nat.log2_two_pow]

variable (p : Params)

/-! ## Shape of the folded system (DR-001, DR-003) -/

/-- `⌈log₂ N⌉`, Π_NC's coefficient variables (`ℓ_lo`). For `N` not a power of two the layout
pads each element's `N` coefficients to `2^{ℓ_lo}` slots with zeros (DR-012). -/
def logN : ℕ := clog2 p.N

/-- `log₂ m`, Π_NC's position variables (`ℓ_hi`). -/
def logM : ℕ := Nat.log2 p.m

/-- DR-004's selector entry of `x_RP`: one entry when the boot's digits get sub-digit range
proofs, none otherwise. -/
def selEntries : ℕ := if p.s = 0 then 0 else 1

/-- The range proof's public input `x_RP = (r'_hi, ŷ)` once folded, `ν(log m + 1)` ring elements
(DR-003 item 3), and DR-004's selector. -/
def mRP : ℕ := p.ν * (p.logM + 1) + p.selEntries

/-- The fold's rows: the matrices' `n` claim rows and the witness's `ν` (DR-003 item 3, DR-015). -/
def rows : ℕ := p.n + p.ν

/-- The length of `β`, `⌈log₂(n + ν)⌉`; `hfold_sound` needs `n + ν ≤ 2^t`. -/
def t : ℕ := clog2 p.rows

theorem rows_le_two_pow_t : p.rows ≤ 2 ^ p.t :=
  le_two_pow_clog2 _

/-- The fold's degree: `d + 1` with DR-004's selector and `d` without
(`RoK.totalDegree_gatedRP_le`). -/
def foldDegree : ℕ := p.d + p.selEntries

/-- DR-001's prover messages per fold, in ring elements: `t` for `F` and the coefficients of `G`
other than its constant term and the `k` pure powers. -/
def foldMsgs : ℕ := p.t + (p.k + p.foldDegree).choose p.k - 1 - p.k

theorem foldMsgs_eq : p.foldMsgs = p.t + (p.k + p.foldDegree).choose p.foldDegree - 1 - p.k := by
  rw [foldMsgs, Nat.choose_symm_add]

/-! ## Norm bounds of the schedule -/

/-- The norm growth of one fold, `kTB` (`hfold_complete`). -/
def foldGrowth : ℕ := p.k * p.T * p.B

/-- The fold's output bound `γ + kTB` for an input accumulator of bound `γ`. -/
def foldOutputBound (γ : ℕ) : ℕ := γ + p.foldGrowth

/-- PGL-Boot's output bound `(2T(k' − 1) + 1)(b − 1)` (`hboot_complete`, ERR-PGL-011). -/
def bootOut : ℕ := (2 * p.T * (p.k' - 1) + 1) * (p.b - 1)

/-- DR-004: the sub-digit folds after each boot, `k' s`. -/
def digitFolds : ℕ := p.k' * p.s

/-- DR-004: the norm growth of one sub-digit fold, `T B_d` (`k = 1`). -/
def digitFoldGrowth : ℕ := p.T * p.Bd

/-- The accumulator bound after a boot and its sub-digit folds,
`(2T(k' − 1) + 1)(b − 1) + k' s T B_d`. -/
def repairOut : ℕ := p.bootOut + p.digitFolds * p.digitFoldGrowth

/-- The accumulator bound after `i` folds since the last boot and its sub-digit folds. -/
def accBound (i : ℕ) : ℕ := p.repairOut + i * p.foldGrowth

/-- The accumulator bound after `L` folds, the largest: PGL-Boot's input bound `γ'`. -/
def foldOut : ℕ := p.accBound p.L

theorem accBound_succ (i : ℕ) : p.accBound (i + 1) = p.foldOutputBound (p.accBound i) := by
  simp only [accBound, foldOutputBound]
  ring

theorem accBound_mono {i j : ℕ} (h : i ≤ j) : p.accBound i ≤ p.accBound j :=
  Nat.add_le_add_left (Nat.mul_le_mul_right _ h) _

/-! ## Extraction and MSIS bounds -/

/-- `HFoldExtraction`'s bound `2γ` for each fresh relaxed witness, at the largest output bound. -/
def freshExt : ℕ := 2 * p.foldOut

/-- `HFoldExtraction`'s slack bound for each fresh witness, `2T`. -/
def freshSlack : ℕ := 2 * p.T

/-- `HFoldExtraction`'s bound for the accumulator, `(k + 1)(2T)^k γ`. -/
def accExtAt (γ : ℕ) : ℕ := (p.k + 1) * (2 * p.T) ^ p.k * γ

/-- `HFoldExtraction`'s slack bound for the accumulator, `(2T)^k`. -/
def accSlack : ℕ := (2 * p.T) ^ p.k

/-- `HFoldExtraction`'s MSIS bound, `2(k + 1)(2T)^k γ`. -/
def foldMSISAt (γ : ℕ) : ℕ := 2 * (p.k + 1) * (2 * p.T) ^ p.k * γ

/-- The fold's MSIS bound at the largest output bound. -/
def foldMSIS : ℕ := p.foldMSISAt p.foldOut

theorem foldMSISAt_accBound_le {i : ℕ} (h : i ≤ p.L) : p.foldMSISAt (p.accBound i) ≤ p.foldMSIS :=
  Nat.mul_le_mul_left _ (p.accBound_mono h)

/-- `BootExtraction`'s slack bound, `(2T)^{k'−1}`. -/
def bootSlack : ℕ := (2 * p.T) ^ (p.k' - 1)

/-- `∑_{l=1}^{k'−1} D_l` with `D_l = ∑_{j ≤ l} b^j`, as `BootExtraction` writes it. -/
def digitSums : ℕ := ∑ l : Fin (p.k' - 1), ∑ j ∈ range (l + 2), p.b ^ j

/-- `BootExtraction`'s bound for the input accumulator, for PGL-Boot's output bound `γ`:
`(2T)^{k'−1} γ + ((k' − 1)T + ∑_l D_l)(2T)^{k'−2}(2γ)`. -/
def bootExtAt (γ : ℕ) : ℕ :=
  (2 * p.T) ^ (p.k' - 1) * γ + ((p.k' - 1) * p.T + p.digitSums) * (2 * p.T) ^ (p.k' - 1 - 1) *
    (2 * γ)

/-- `BootExtraction`'s bound at PGL-Boot's output bound. -/
def bootExt : ℕ := p.bootExtAt p.bootOut

/-- `BootExtraction`'s MSIS bound, `2k'(2T)^{k'−1} γ`. -/
def bootMSISAt (γ : ℕ) : ℕ := 2 * p.k' * (2 * p.T) ^ (p.k' - 1) * γ

/-- The boot's MSIS bound at PGL-Boot's output bound. -/
def bootMSIS : ℕ := p.bootMSISAt p.bootOut

/-- DR-004: the bound `B_d ∑_{i<s} B_s^i` of a digit recombined from tight sub-digits. -/
def digitBound : ℕ := p.Bd * ∑ i ∈ range p.s, p.Bs ^ i

/-- DR-004: the bound `B_dig ∑_{j<k'} b^j` of PGL-Boot's input reconstructed from the recombined
digits (`hboot_reconstruct`). -/
def reconBound : ℕ := p.digitBound * ∑ j ∈ range p.k', p.b ^ j

/-- DR-004: `Γ = max(γ', B_dig ∑_{j<k'} b^j) + L T B + k' s T B_d`, the largest bound the repaired
chain's extraction meets (`chainBound_repair`), with `γ'` the largest accumulator bound. -/
def chainGamma : ℕ :=
  max p.foldOut p.reconBound + p.L * p.T * p.B + p.digitFolds * p.digitFoldGrowth

/-- DR-004: the MSIS bound of every node of the repaired chain, with any distinct rewinding pairs
(`Z = 2T`): `max(2(Z + 2T)Γ, Γ + (2T(k' − 1) + 1) B_dig)` (`RepairedChainBounded`). -/
def chainMSIS : ℕ :=
  max (2 * (2 * p.T + 2 * p.T) * p.chainGamma)
    (p.chainGamma + (2 * p.T * (p.k' - 1) + 1) * p.digitBound)

/-- Every norm and operator-norm bound of the schedule and of its extraction. -/
def normBounds : List ℕ :=
  [p.B, p.b - 1, p.bootOut, p.foldOut, p.freshExt, p.accExtAt p.foldOut, p.foldMSIS,
    p.bootExt, p.bootMSIS, p.freshSlack, p.accSlack, p.bootSlack, p.Bd, p.repairOut,
    p.digitBound, p.reconBound, p.chainGamma, p.chainMSIS]

/-- Every norm and operator-norm bound of a run of folds and of its extraction. Without a boot
this is every bound of the run; with boots `normBounds` adds the boot's. -/
def foldNormBounds : List ℕ :=
  [p.B, p.foldOut, p.freshExt, p.accExtAt p.foldOut, p.foldMSIS, p.chainMSIS, p.freshSlack,
    p.accSlack]

/-! ## Π_NC (Appendix C, DR-003) -/

/-- Π_NC's range parameter `b = B + 1` (DR-003). -/
def bNC : ℕ := p.B + 1

/-- Π_NC's range parameter on a sub-digit, `B_d + 1` (DR-004). -/
def digitBNC : ℕ := p.Bd + 1

/-- Π_NC's sumcheck rounds, `log₂(mN)`. -/
def ncRounds : ℕ := p.logN + p.logM

/-! ## Sizes in bits -/

/-- `⌈log₂ q⌉` bits per element of `ℤ_q`, for `q` not a power of two. -/
def coeffBits : ℕ := Nat.log2 p.q + 1

/-- `N ⌈log₂ q⌉` bits per element of `R_q`. -/
def ringBits : ℕ := p.N * p.coeffBits

/-- `N ⌈log₂(2B_C + 1)⌉` bits to write one challenge. -/
def challengeBits : ℕ := p.N * clog2 (2 * p.BC + 1)

/-- Π_NC's transcript for the `k` fresh witnesses: `2b` elements of `F_{q^ν}` per sumcheck
round (equation (7) at `b = 2`), and the ring claims `ŷ_i ∈ R_E`, `ν` ring elements each. -/
def ncProofBits : ℕ := 2 * p.bNC * p.ncRounds * p.ν * p.coeffBits + p.k * p.ν * p.ringBits

/-- The elements of `E` the merged sum-check sends, each round's coefficients other than the linear
one (DR-007): `2b` in each of the `ℓ_lo` coefficient rounds and `max(2b, deg + 1)` in each of the
`ℓ_hi` position rounds, the degrees `Protocols.mergedDeg` (`mergedRoundElems_eq_sum`). -/
def mergedRoundElems : ℕ := 2 * p.bNC * p.logN + max (2 * p.bNC) (p.degCCS + 1) * p.logM

/-- One fold's commitments `t_0, …, t_k` (Table 4's `(κ' + kκ) N log q`). -/
def foldCommitBits : ℕ := (p.k + 1) * p.κ * p.ringBits

/-- The deferred boot's step, DR-010's: Π_CCS's transcript on the `k` fresh inputs (DR-007's
`ccs/round` and `ccs/claims`): per input, `ℓ_n` round messages of `deg + 1` elements of `F_{q^ν}`,
the coefficients of the round polynomial other than the linear one, and the `n = s ν` claims, one
ring element each. -/
def ccsProofBits : ℕ := p.k * (p.ℓn * (p.degCCS + 1) * p.ν * p.coeffBits + p.n * p.ringBits)

/-- One fold of the deferred boot's schedule, on DR-010's step: Π_CCS and Π_NC on the fresh inputs,
and DR-001's messages. -/
def bootFoldProofBits : ℕ := p.ccsProofBits + p.foldMsgs * p.ringBits + p.ncProofBits

/-- PGL-Boot's quotients `K_rs`, `0 ≤ r ≤ s ≤ k' − 1` (ERR-PGL-001), without `K_00`, whose
generator `Y_0(Y_0 − 1)` vanishes at `Y_0 = 1`. -/
def bootQuotients : ℕ := p.k' * (p.k' + 1) / 2 - 1

/-- Coefficients of one `K_rs` at `Y_0 = 1`: degree at most `d_fold − 2` in `k' − 1` variables. -/
def bootQuotCoeffs : ℕ := (p.k' - 1 + (p.foldDegree - 2)).choose (p.k' - 1)

/-- PGL-Boot's prover messages in ring elements: the quotients and `e_0, …, e_{k'−1}`. -/
def bootMsgs : ℕ := p.bootQuotients * p.bootQuotCoeffs + p.k'

/-- One boot's proof. -/
def bootProofBits : ℕ := p.bootMsgs * p.ringBits

/-- One boot's commitments `t_0, …, t_{k'−1}` (Table 4's `k' κ' N log q`). -/
def bootCommitBits : ℕ := p.k' * p.κ * p.ringBits

/-- DR-004: Π_NC's transcript on one sub-digit at range `B_d + 1`. -/
def digitNCBits : ℕ := 2 * p.digitBNC * p.ncRounds * p.ν * p.coeffBits + p.ν * p.ringBits

/-- DR-004: DR-001's prover messages for one sub-digit fold (`k = 1`): `t` for `F` and the
`d_fold − 1` coefficients of `G` other than its constant term and pure power. -/
def digitFoldMsgs : ℕ := p.t + p.foldDegree - 1

/-- DR-004: one sub-digit's proof, its Π_NC transcript and its fold's messages. -/
def digitProofBits : ℕ := p.digitNCBits + p.digitFoldMsgs * p.ringBits

/-- DR-004: one sub-digit's commitment. -/
def digitCommitBits : ℕ := p.κ * p.ringBits

/-- DR-004's proof per boot: the `k' s` sub-digits' Π_NC transcripts and folds. -/
def repairProofBits : ℕ := p.digitFolds * p.digitProofBits

/-- DR-004's commitments per boot: the `k' s` sub-digit commitments. -/
def repairCommitBits : ℕ := p.digitFolds * p.digitCommitBits

/-- One cycle of the deferred boot's schedule: `L` folds of DR-010's step and one boot with its
sub-digit folds. -/
def cycleProofBits : ℕ := p.L * p.bootFoldProofBits + p.bootProofBits + p.repairProofBits

/-! ## v1's step, DR-030's on the lane cube: shape and sizes -/

/-- The CCS's matrices, `s = n/ν` for DR-015's `n = s ν` claim rows. -/
def ccsMats : ℕ := p.n / p.ν

/-- The values each instance sends after the step's sum-check: its `s + 2` readings
(`Protocols.mergedCf`). -/
def stackReads : ℕ := p.ccsMats + 2

/-- `ℓ₂ = ⌈log₂(s + 2)⌉`, the coordinates of `λ⃗ ∈ E^{ℓ₂}`, which stacks the `s + 2` readings at
the points `bits : Fin (s + 2) ↪ {0,1}^{ℓ₂}` (`Protocols.stackMult`). -/
def stackLam : ℕ := clog2 p.stackReads

/-- The length of the stacked fold's `β`, `⌈log₂ ν⌉`, for its `ν` rows: the step's tree theorems
need `ν ≤ 2^t`. -/
def stackT : ℕ := clog2 p.ν

/-- DR-001's prover messages per stacked fold: `foldMsgs` with the stacked `t`. -/
def stackFoldMsgs : ℕ := p.stackT + (p.k + p.foldDegree).choose p.k - 1 - p.k

/-- The elements of `E` the sum-check on the lane cube sends: `max(2b, deg + 1)` in each of its
`ℓ_lo + ℓ_hi` rounds, the degrees `Protocols.laneDeg`. -/
def laneRoundElems : ℕ := max (2 * p.bNC) (p.degCCS + 1) * p.ncRounds

/-- One step's proof in bits on the lane cube (`Protocols.StackStepProver` at `kl = kh`): the
sum-check's rounds over `E`, each instance's `s + 2` readings over `E` and its one claim of `ν`
ring elements, and DR-001's messages, which at `d = 1` are `F`'s `t`. -/
def laneProofBits : ℕ :=
  p.laneRoundElems * p.ν * p.coeffBits + 2 * p.stackReads * p.ν * p.coeffBits +
    2 * p.ν * p.ringBits + p.stackFoldMsgs * p.ringBits

/-- The accumulator on the lane cube `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)` (`Exec.LaneAccC`) in elements
of `ℤ_q`: `κ`, `ν`, `t`, `1` and `1` ring elements of `N` coefficients; the carried point
`r ∈ E^{ℓ_lo + ℓ_hi}`; and `λ⃗ ∈ E^{ℓ₂}`, `μ_0 ∈ E` and the `s` multipliers `K ∈ E^{s × N}`, `ν`
coefficients per element of `E`. -/
def laneAccElems : ℕ :=
  (p.κ + p.ν + p.stackT + 2) * p.N + p.ν * p.ncRounds +
    p.ν * (p.stackLam + 1 + p.ccsMats * p.N)

/-! ## Validity -/

/-- The decidable conditions under which the fold's theorems apply to `p`, for a run of folds
without a boot: DR-022's field, ring and challenge set, and the conditions that do not depend on
them. -/
structure FoldChecks (p : Params) : Prop where
  q_eq : p.q = v1Modulus
  N_eq : p.N = 64
  /-- The challenges `[−2, 2]^64` of `Params.nega64ChallengeSet`. -/
  bc_eq : p.BC = 2
  /-- `negaOpNorm_le_of_mem`: challenges have `‖c‖_op ≤ 64 · 2 = 128`. -/
  T_eq : p.T = 128
  pow_two_m : ∃ e, p.m = 2 ^ e
  one_le_d : 1 ≤ p.d
  one_le_k : 1 ≤ p.k
  /-- `HFoldExtraction` with `S = C`, `|C| = (2B_C + 1)^N`. -/
  foldSampling : p.foldDegree < (2 * p.BC + 1) ^ p.N ∧ 2 ^ p.t - 1 < (2 * p.BC + 1) ^ p.N
  /-- `NCSound` with `S = F_{q^ν}` for fresh inputs. -/
  ncSampling : 2 * p.bNC < p.q ^ p.ν ∧ p.k ≤ p.q ^ p.ν
  one_le_L : 1 ≤ p.L
  foldNoWrap : ∀ x ∈ p.foldNormBounds, 2 * x < p.q

/-- The decidable conditions under which the library's theorems apply to `p`, for a schedule with
boots: `FoldChecks` and the boot's conditions. -/
structure Checks (p : Params) : Prop extends p.FoldChecks where
  /-- `BootExtraction` uses the fold's grid; `NCSound` with `S = F_{q^ν}` for sub-digits. -/
  digitSampling : 2 * p.digitBNC < p.q ^ p.ν
  two_le_k' : 2 ≤ p.k'
  /-- DR-004: PGL-Boot's digits get sub-digit range proofs. -/
  one_le_s : 1 ≤ p.s
  /-- DR-004: balanced sub-digits (`Int.exists_balancedDigits`), and every digit of norm at most
  `b − 1` splits into them. -/
  subDigits : 0 < p.Bs ∧ p.Bs ≤ 2 * p.Bd + 1 ∧ p.b - 1 ≤ p.digitBound
  /-- ERR-PGL-011 at the largest accumulator bound, DR-004's budget. -/
  schedule : p.foldOut + 1 ≤ p.b ^ p.k'
  noWrap : ∀ x ∈ p.normBounds, 2 * x < p.q

/-- The checker for `FoldChecks`. -/
def foldCheck : Bool :=
  p.q == v1Modulus && p.N == 64 && p.BC == 2 && p.T == 128 &&
    p.m == 2 ^ Nat.log2 p.m && decide (1 ≤ p.d) && decide (1 ≤ p.k) &&
    decide (p.foldDegree < (2 * p.BC + 1) ^ p.N) &&
    decide (2 ^ p.t - 1 < (2 * p.BC + 1) ^ p.N) &&
    decide (2 * p.bNC < p.q ^ p.ν) && decide (p.k ≤ p.q ^ p.ν) && decide (1 ≤ p.L) &&
    p.foldNormBounds.all fun x => decide (2 * x < p.q)

/-- The checker for `Checks`. -/
def check : Bool :=
  p.foldCheck && decide (2 * p.digitBNC < p.q ^ p.ν) && decide (2 ≤ p.k') && decide (1 ≤ p.s) &&
    decide (0 < p.Bs) && decide (p.Bs ≤ 2 * p.Bd + 1) && decide (p.b - 1 ≤ p.digitBound) &&
    decide (p.foldOut + 1 ≤ p.b ^ p.k') && p.normBounds.all fun x => decide (2 * x < p.q)

theorem foldCheck_eq_true_iff : p.foldCheck = true ↔ p.FoldChecks := by
  simp only [foldCheck, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true,
    ← exists_eq_two_pow_iff, and_assoc]
  constructor
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13⟩
    exact ⟨h1, h2, h3, h4, h5, h6, h7, ⟨h8, h9⟩, ⟨h10, h11⟩, h12, h13⟩
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7, ⟨h8, h9⟩, ⟨h10, h11⟩, h12, h13⟩
    exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13⟩

theorem check_eq_true_iff : p.check = true ↔ p.Checks := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, foldCheck_eq_true_iff,
    and_assoc]
  constructor
  · rintro ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩
    exact ⟨h0, h1, h2, h3, ⟨h4, h5, h6⟩, h7, h8⟩
  · rintro ⟨h0, h1, h2, h3, ⟨h4, h5, h6⟩, h7, h8⟩
    exact ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩

/-! ## Consequences of the checks -/

variable {p}

/-- The modulus is prime: it is `2^64 − 59` (`Params.v1_prime`). -/
theorem FoldChecks.prime (h : p.FoldChecks) : p.q.Prime :=
  h.q_eq ▸ v1_prime

/-- Under the checks, DR-022's challenge set (`Params.nega64ChallengeSet`) has expansion factor
`T` and `(2B_C + 1)^N` elements, the `|C|` of `foldSampling`. -/
theorem FoldChecks.challengeSet (h : p.FoldChecks) :
    nega64ChallengeSet.T = p.T ∧ nega64ChallengeSet.C.card = (2 * p.BC + 1) ^ p.N := by
  rw [h.T_eq, h.bc_eq, h.N_eq, nega64ChallengeSet_C, card_nega64Challenges]
  exact ⟨nega64ChallengeSet_T, by norm_num⟩

/-- Every accumulator of the schedule decomposes at the boot (ERR-PGL-011). -/
theorem Checks.accBound_add_one_le (h : p.Checks) {i : ℕ} (hi : i ≤ p.L) :
    p.accBound i + 1 ≤ p.b ^ p.k' :=
  (Nat.add_le_add_right (p.accBound_mono hi) 1).trans h.schedule

/-- Every accumulator bound of a run of at most `L` folds is below `q/2`. -/
theorem FoldChecks.two_mul_accBound_lt (h : p.FoldChecks) {i : ℕ} (hi : i ≤ p.L) :
    2 * p.accBound i < p.q :=
  lt_of_le_of_lt (Nat.mul_le_mul_left 2 (p.accBound_mono hi))
    (h.foldNoWrap _ (by simp [foldNormBounds, foldOut]))

/-! ## MSIS -/

/-- An MSIS instance over `R_q`: a nonzero `v ∈ R_q^m` with `A v = 0` and `‖v‖_∞ ≤ β`, for a
uniform `A ∈ R_q^{κ × m}` (Definition 3). Over `ℤ_q` it is SIS with `κN` rows, `mN` columns and
ℓ∞ bound `β`, the lattice estimate's input. -/
structure MSISInstance where
  κ : ℕ
  m : ℕ
  N : ℕ
  q : ℕ
  β : ℕ
  deriving DecidableEq, Repr

/-- The binding arguments of the schedule. -/
inductive MSISUse
  /-- `HFoldExtraction`, at the largest fold output bound. -/
  | fold
  /-- `BootExtraction`, at PGL-Boot's output bound. -/
  | boot
  /-- DR-004's repaired chain, at every node of every schedule's extraction. -/
  | chain
  deriving DecidableEq, Repr

variable (p) in
/-- The MSIS instance each binding argument needs. All share the key `A`. -/
def msis : MSISUse → MSISInstance
  | .fold => ⟨p.κ, p.m, p.N, p.q, p.foldMSIS⟩
  | .boot => ⟨p.κ, p.m, p.N, p.q, p.bootMSIS⟩
  | .chain => ⟨p.κ, p.m, p.N, p.q, p.chainMSIS⟩

variable (p) in
/-- The binding argument with the largest MSIS bound. -/
def largestMSIS : MSISUse :=
  if p.foldMSIS ≤ p.chainMSIS ∧ p.bootMSIS ≤ p.chainMSIS then .chain
  else if p.bootMSIS ≤ p.foldMSIS then .fold else .boot

theorem msis_beta_le_largest (u : MSISUse) : (p.msis u).β ≤ (p.msis p.largestMSIS).β := by
  unfold largestMSIS
  split_ifs with h h' <;> cases u <;> simp only [msis] at * <;> omega

/-- MSIS hardness at every instance `p` needs, as a named hypothesis. `Hard` is the parameter
owner's verdict, from a lattice estimate (`paper/checks/v1_security.py`), that an instance is hard
at the target security level. Lean neither defines nor decides it. -/
structure MSISHardFor (Hard : MSISInstance → Prop) (p : Params) : Prop where
  fold : Hard (p.msis .fold)
  boot : Hard (p.msis .boot)
  chain : Hard (p.msis .chain)

/-- A smaller bound is no easier: a solution of norm at most `β` is one of norm at most `β'` for
`β ≤ β'`. For such a verdict, hardness at the largest instance gives `MSISHardFor`. -/
theorem MSISHardFor.of_largest {Hard : MSISInstance → Prop}
    (hmono : ∀ (i : MSISInstance) (β : ℕ), β ≤ i.β → Hard i → Hard { i with β := β })
    (h : Hard (p.msis p.largestMSIS)) : MSISHardFor Hard p := by
  have key : ∀ u, Hard (p.msis u) := fun u => by
    have := hmono _ _ (msis_beta_le_largest u) h
    cases u <;> unfold largestMSIS at this <;> split_ifs at this <;> exact this
  exact ⟨key .fold, key .boot, key .chain⟩

end Params

end ProtogaLattice
