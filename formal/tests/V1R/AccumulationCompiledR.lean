import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Chain
import ProtogaLattice.Proofs.Transcript.HashTree.Root
import ProtogaLattice.Foundations.Field.Fq4.Field
import ProtogaLattice.Proofs.Circuits.Gadgets.Tower4
import ProtogaLattice.Proofs.Circuits.Assembly.ChainApp
import tests.V1.AccumulationCompiledSound
import tests.V1R.AccumulationStepR
import tests.V1R.CertTagsR
import tests.Meta.AxiomAudit

/-!
# The compiled accumulation step at variant R's sizes

Paper: ePrint 2025/753, Construction 10.4 and Theorem 10.3. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`. Roadmap of variant R, unit U10. The instance of
`CompiledStep.compiled_sound` that `tests.V1.AccumulationCompiledSound` gives at column exponent
19, at the sizes of the refresh circuit that verifies a certificate in-circuit: an arbitrary
system of `2^26` equations of degree at most `7` in `2^21` witness variables, words of length
`2^25`, the concrete challenge field `Fq4 Q 2` in its coordinates on `1, u, v, u v`, and DR-008's
sponge of rate 12 and capacity 4 over `q = 2^64 − 59`. Every side condition is discharged and
the error is evaluated in exact rational arithmetic. The hypothesis left is the system's degree.

* `RField`, `rCoords`, `rCompiled`: two trees of arity 3, digests of 4 elements and height 16,
  the least with `3^h ≥ 2^25` (`rCompiled_freshLeaves`, `rTreeHeight_least`), 65 fresh words a
  leaf, one old accumulator, `rStepParams`, positions named by `ZMod.val`.
* Sizes: the head squeeze is 6792 elements in 566 blocks, a round challenge 4 in 1, the mid
  squeeze 164 in 14 (`rCompiled_headSize`, `rBlocks`).
* Bad lists: `1698 q^6788` of the head's `q^6792`, `34 + 2^31` of a round's `q^4`,
  `⌊rMidDensity q^164⌋` of the mid's `q^164` (`rCompiled_stageBound`).
* The verifier calls the permutation at most `⌊(69κ + 479)/12⌋ + 5837` times on every proof
  (`rCompiled_verifyCalls`, `rCompiled_verify_queryBound`), 5922 at the `κ = 4 + 4` public
  elements of a step circuit (`rVerifyCalls_state`). A path of the fresh tree costs 22 calls and
  a path of the accumulators' tree 17 (`rCompiled_pathCalls`).
* `rCompiled_soundWithin`: `SoundWithin` at `soundError`, the exact error.
  `rSoundError_le`: at `N ≤ B ≤ 2^128` queries the error is at most `N · rSoundRate B`.
* `rSoundError_le_work`: at most `N · 2^-120` up to `2^123` queries. `rSoundError_exceeds`:
  above `N · 2^-120` at `2^124`. `rSoundError_tolerates`: between `2^-65` and `2^-64` at `2^56`
  queries, `2^-57` and `2^-56` at `2^64`, `2^-41` and `2^-40` at `2^80`. `rTerms`: the four terms
  at each of the three budgets.
* `rCompiled_sound`: `SoundWithin` at `(N + c) · 2^-120`, `c = ⌊(69κ + 479)/12⌋ + 5837`.
  `rCompiled_advantage`: below `2^-64`, `2^-56`, `2^-40` at `2^56`, `2^64`, `2^80` queries in
  all.
* `rCompiled_decideCalls`: the decider calls the permutation 64,570,081 times.
  `rFinalCalls`: a certificate and the decider are 64,576,003 calls a kind and 129,152,006 for
  both kinds.
-/

namespace ProtogaLattice.Tests.AccumulationCompiledR

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.Duplex
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Compression ProtogaLattice.Exec
  ProtogaLattice.Exec.Circuit ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.AccumulationCompiledSound

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1

local notation "Q" => ProtogaLattice.Params.v1Modulus

/-- The challenge field of variant R: `F_q[u]/(u^2 − 2)`, then `v^2 = u`. -/
abbrev RField : Type := Fq4 Q 2

/-- The coordinates of `RField` on the basis `1, u, v, u v`. -/
def rCoords : RField ≃ₗ[ZMod Q] (Fin 4 → ZMod Q) :=
  Fq4.coordEquiv

theorem rField_card : Fintype.card RField = Q ^ 4 :=
  Fq4.card Q 2

variable {κ : ℕ}

/-- The compiled step at variant R's sizes, for a system of `2^26` equations in `2^21` witness
variables and words on `{0,1}^25`: both trees of arity 3 with digests of 4 elements and height
16, 65 fresh words a leaf, one element of `RField` a leaf of an accumulator in the coordinates
`rCoords`, and positions named by `ZMod.val`. -/
noncomputable def rCompiled (S : EquationSystem (ZMod Q) 26 κ (2 ^ 21)) (T : V1Tags) :
    CompiledStep (ZMod Q) RField 4 26 κ (2 ^ 21) 25 7 1 123 132 8 where
  fresh := ⟨3, 65, 4, T.freshLeaf, T.freshNode⟩
  acc := ⟨3, 4, 4, T.accLeaf, T.accNode⟩
  step := rStepParams RField S
  tag := T.transcript
  freshHeight := 16
  accHeight := 16
  coords := rCoords
  val := ZMod.val

variable (S : EquationSystem (ZMod Q) 26 κ (2 ^ 21)) (T : V1Tags)

theorem rCompiled_code : (rCompiled S T).step.code = (rStepCode.extend RField).onCube :=
  rfl

theorem rCompiled_freshLeaves :
    2 ^ 25 ≤ (rCompiled S T).fresh.arity ^ (rCompiled S T).freshHeight := by
  change 2 ^ 25 ≤ 3 ^ 16
  norm_num

theorem rCompiled_accLeaves :
    2 ^ 25 ≤ (rCompiled S T).acc.arity ^ (rCompiled S T).accHeight := by
  change 2 ^ 25 ≤ 3 ^ 16
  norm_num

/-- A tree of arity 3 and height 15 has fewer than `2^25` leaves, so 16 is the least height. -/
theorem rTreeHeight_least : ¬ 2 ^ 25 ≤ 3 ^ 15 := by norm_num

theorem rCompiled_fresh :
    0 < (rCompiled S T).fresh.digest ∧ (rCompiled S T).fresh.digest ≤ 12 ∧
      (rCompiled S T).fresh.arity * (rCompiled S T).fresh.digest ≤ 12 := by
  change 0 < 4 ∧ 4 ≤ 12 ∧ 3 * 4 ≤ 12
  norm_num

theorem rCompiled_acc :
    0 < (rCompiled S T).acc.digest ∧ (rCompiled S T).acc.digest ≤ 12 ∧
      (rCompiled S T).acc.arity * (rCompiled S T).acc.digest ≤ 12 ∧
      0 < (rCompiled S T).acc.width := by
  change 0 < 4 ∧ 4 ≤ 12 ∧ 3 * 4 ≤ 12 ∧ 0 < 4
  norm_num

theorem rCompiled_headSize : (rCompiled S T).headSize = 6792 := by
  change (65 * 26 + 7 + 1) * 4 = 6792
  norm_num

theorem rCompiled_midSize : (rCompiled S T).midSize = 164 := rfl

theorem rCompiled_width : (rCompiled S T).acc.width = 4 := rfl

theorem rCompiled_val :
    Function.Injective (rCompiled S T).val ∧
      ∀ x, (rCompiled S T).val x < Fintype.card (ZMod Q) :=
  ⟨ZMod.val_injective Q, fun x => by rw [ZMod.card]; exact ZMod.val_lt x⟩

theorem rCompiled_headBound : (rCompiled S T).headBound = 1698 * Q ^ 6788 := by
  rw [CompiledStep.headBound, rCompiled_headSize, rCompiled_width, card_v1Field]
  change (65 * 26 + 7 + 1) * Q ^ (6792 - 4) = 1698 * Q ^ 6788
  norm_num

theorem rCompiled_roundBound :
    (rCompiled S T).roundBound ((2 : ℚ) ^ 25 / Fintype.card RField) = 34 + 2 ^ 31 := by
  have hK : (0 : ℝ) < Fintype.card RField := by exact_mod_cast Fintype.card_pos
  have hdeg : (rCompiled S T).step.roundDegree = 34 := rfl
  have h : ((rCompiled S T).step.roundDegree / (Fintype.card RField : ℝ) +
      2 ^ (7 - 1) * (((2 : ℚ) ^ 25 / Fintype.card RField : ℚ) : ℝ)) * Fintype.card RField =
      ((34 + 2 ^ 31 : ℕ) : ℝ) := by
    rw [hdeg]
    push_cast
    field_simp
    norm_num
  rw [CompiledStep.roundBound, h, Nat.floor_natCast]

/-- The density of the bad lists of the mid squeeze: the shift queries' miss
`((2^25 − e − 1)/2^25)^132` with the index bias `(1 + 2^25/q)^132`, and the `8` points. -/
def rMidDensity : ℚ :=
  (((2 ^ 25 - 15728640 - 1 : ℕ) : ℚ) / (2 ^ 25 : ℕ)) ^ 132 * (1 + (2 : ℚ) ^ 25 / (Q : ℕ)) ^ 132 +
    8 / (Q ^ 4 : ℕ)

theorem rCompiled_midBound :
    ((rCompiled S T).midBound : ℚ) ≤ rMidDensity * (Q : ℚ) ^ 164 ∧
      rMidDensity * (Q : ℚ) ^ 164 < (rCompiled S T).midBound + 1 := by
  have hrad : (rCompiled S T).step.radius = 15728640 := rfl
  have hcast : ((((2 ^ 25 - (rCompiled S T).step.radius - 1 : ℕ) : ℝ) / (2 ^ 25 : ℕ)) ^ 132 *
      (1 + (2 ^ 25 : ℝ) / Fintype.card (ZMod Q)) ^ 132 + (8 : ℕ) / Fintype.card RField) *
      (Fintype.card (ZMod Q) : ℝ) ^ (rCompiled S T).midSize =
      ((rMidDensity * (Q : ℚ) ^ 164 : ℚ) : ℝ) := by
    rw [hrad, rCompiled_midSize, card_v1Field, rField_card, rMidDensity]
    push_cast
    ring
  have hnonneg : (0 : ℝ) ≤ ((rMidDensity * (Q : ℚ) ^ 164 : ℚ) : ℝ) := by
    rw [rMidDensity]
    positivity
  unfold CompiledStep.midBound
  generalize ((((2 ^ 25 - (rCompiled S T).step.radius - 1 : ℕ) : ℝ) / (2 ^ 25 : ℕ)) ^ 132 *
      (1 + (2 ^ 25 : ℝ) / Fintype.card (ZMod Q)) ^ 132 + (8 : ℕ) / Fintype.card RField) *
      (Fintype.card (ZMod Q) : ℝ) ^ (rCompiled S T).midSize = X at hcast ⊢
  constructor
  · rw [← Rat.cast_le (K := ℝ), Rat.cast_natCast, ← hcast]
    exact Nat.floor_le (hcast ▸ hnonneg)
  · rw [← Rat.cast_lt (K := ℝ), Rat.cast_add, Rat.cast_natCast, Rat.cast_one, ← hcast]
    exact Nat.lt_floor_add_one X

/-! ## The verifier's and the decider's calls -/

/-- **The verifier's calls in closed form**: `⌊(69κ + 479)/12⌋ + 5837` at `κ` public inputs. The
head absorbs `69κ + 480` elements and squeezes 6792, 566 blocks; the seven rounds of the first
sum-check are 84 calls, the mid 14, the 25 rounds of the second 25, and the 132 shift queries
`132 · (22 + 17) = 5148`. -/
theorem rCompiled_verifyCalls :
    (rCompiled S T).verifyCalls 12 = (69 * κ + 479) / 12 + 5837 := by
  have hpath : ∀ n d : ℕ, hashCalls 12 n d = (n - 1) / 12 + (d + 12 - 1) / 12 := fun n d =>
    hashCalls_eq (by norm_num) n d
  rw [CompiledStep.verifyCalls, CompiledStep.transcriptCalls, SpongeTree.pathCalls,
    SpongeTree.pathCalls, CompiledStep.headAbsorb, rCompiled_headSize, rCompiled_midSize]
  simp only [hpath, pairCalls]
  change (65 * κ + 4 + 1 * (4 + (25 + 1 + 26 + κ + 1) * 4) + 65 * 4 - 1) / 12 +
      (6792 + 12 - 1) / 12 + 7 * (((34 + 1) * 4 - 1) / 12 + (4 + 12 - 1) / 12) +
      ((4 + 2 * 4 - 1) / 12 + (164 + 12 - 1) / 12) +
      25 * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12) +
      132 * ((65 - 1) / 12 + (4 + 12 - 1) / 12 + 16 * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12)) +
      132 * 1 * ((4 - 1) / 12 + (4 + 12 - 1) / 12 +
        16 * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12)) = _
  omega

/-- A path of the fresh tree costs 22 calls of the permutation, and a path of the accumulators'
tree 17: the leaf's hash, of 6 calls and of 1, and 16 node hashes of one call each. -/
theorem rCompiled_pathCalls :
    (rCompiled S T).fresh.pathCalls 12 (rCompiled S T).freshHeight = 22 ∧
      (rCompiled S T).acc.pathCalls 12 (rCompiled S T).accHeight = 17 := by
  have hpath : ∀ n d : ℕ, hashCalls 12 n d = (n - 1) / 12 + (d + 12 - 1) / 12 := fun n d =>
    hashCalls_eq (by norm_num) n d
  simp only [SpongeTree.pathCalls, hpath]
  change (65 - 1) / 12 + (4 + 12 - 1) / 12 + 16 * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12) = 22 ∧
    (4 - 1) / 12 + (4 + 12 - 1) / 12 + 16 * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12) = 17
  norm_num

/-- The verifier calls the permutation at most `⌊(69κ + 479)/12⌋ + 5837` times on every
statement, new accumulator and proof. -/
theorem rCompiled_verify_queryBound (x : (rCompiled S T).Statement)
    (new : AccInstance (rCompiled S T).acc.Digest RField 26 κ 25) (π : (rCompiled S T).Proof) :
    ((rCompiled S T).verify (r := 12) x new π).QueryBound ((69 * κ + 479) / 12 + 5837) := by
  rw [← rCompiled_verifyCalls S T]
  exact CompiledStep.verify_queryBound _ (by norm_num) (rCompiled_acc S T).2.2.2
    (by rw [rCompiled_midSize]; norm_num) x new π

/-- At `κ = 4 + 4` public elements, the input and the output state hash of a step circuit
(`LaneTwoSlotIVC.Pub`), the verifier calls the permutation at most 5922 times, and at `κ = 17` at
most 5974 times. -/
theorem rVerifyCalls_state :
    (69 * (4 + 4) + 479) / 12 + 5837 = 5922 ∧ (69 * 17 + 479) / 12 + 5837 = 5974 := by
  constructor <;> norm_num

/-- **The decider's calls at variant R's sizes**: 64,570,081, one for each of the `3^16` leaves
and one for each of the `(3^16 − 1) / 2` nodes above them, between `2^25` and `2^26`. -/
theorem rCompiled_decideCalls :
    (rCompiled S T).decideCalls 12 = 64570081 ∧
      3 ^ 16 + (3 ^ 16 - 1) / 2 = 64570081 ∧ 2 ^ 25 < 64570081 ∧ 64570081 < 2 ^ 26 := by
  have hpath : ∀ n d : ℕ, hashCalls 12 n d = (n - 1) / 12 + (d + 12 - 1) / 12 :=
    fun n d => hashCalls_eq (by norm_num) n d
  refine ⟨?_, by norm_num, by norm_num, by norm_num⟩
  rw [CompiledStep.decideCalls, SpongeTree.rootCalls_eq _ (show 2 ≤ 3 by norm_num)]
  simp only [hpath]
  change 3 ^ 16 * ((4 - 1) / 12 + (4 + 12 - 1) / 12) +
    (3 ^ 16 - 1) / (3 - 1) * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12) = 64570081
  norm_num

/-- **The final verifier's calls a kind at variant R's sizes**: one certificate and the decider
are 64,576,003 calls at 8 public inputs, and 129,152,006 for the two kinds. -/
theorem rFinalCalls (S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21)) (T : V1Tags) :
    (rCompiled S T).verifyCalls 12 + (rCompiled S T).decideCalls 12 = 64576003 ∧
      2 * ((rCompiled S T).verifyCalls 12 + (rCompiled S T).decideCalls 12) = 129152006 := by
  rw [rCompiled_verifyCalls, (rCompiled_decideCalls S T).1]
  constructor <;> norm_num

/-! ## The densities of the squeezes -/

/-- The mid squeeze's bad lists, `⌊rMidDensity · q^164⌋`. -/
noncomputable def rMidBound : ℕ := ⌊rMidDensity * (Q : ℚ) ^ 164⌋₊

theorem rMidDensity_nonneg : 0 ≤ rMidDensity := by
  rw [rMidDensity]
  positivity

theorem rCompiled_midBound_eq : (rCompiled S T).midBound = rMidBound :=
  ((Nat.floor_eq_iff (mul_nonneg rMidDensity_nonneg (by positivity))).mpr
    (rCompiled_midBound S T)).symm

/-- The head squeeze: 1,698 draws of density `1/q^4` each, below `2^-245`. -/
theorem rHeadDensity : (1698 : ℚ) / (Q ^ 4 : ℕ) < 1 / 2 ^ 245 := by
  rw [Params.v1Modulus_eq]
  norm_num

/-- A round of the first sum-check: `(34 + 2^31)/q^4`, between `2^-225` and `2^-224`. -/
theorem rRoundDensity :
    1 / 2 ^ 225 < ((34 + 2 ^ 31 : ℕ) : ℚ) / (Q ^ 4 : ℕ) ∧
      ((34 + 2 ^ 31 : ℕ) : ℚ) / (Q ^ 4 : ℕ) < 1 / 2 ^ 224 := by
  rw [Params.v1Modulus_eq]
  constructor <;> norm_num

/-- The mid squeeze: between `2^-121` and `3/4 · 2^-120`, the shift queries' miss. -/
theorem rMidDensity_bounds : 1 / 2 ^ 121 < rMidDensity ∧ rMidDensity < 3 / 4 * (1 / 2 ^ 120) := by
  rw [rMidDensity, Params.v1Modulus_eq]
  constructor <;> norm_num

/-- The three squeeze sizes differ: 6792, 4 and 164 elements. -/
theorem rCompiled_sizes :
    (rCompiled S T).headSize ≠ (rCompiled S T).acc.width ∧
      (rCompiled S T).headSize ≠ (rCompiled S T).midSize ∧
      (rCompiled S T).acc.width ≠ (rCompiled S T).midSize := by
  rw [rCompiled_headSize, rCompiled_midSize, rCompiled_width]
  norm_num

theorem rBlocks :
    squeezeBlocks 12 6792 = 566 ∧ squeezeBlocks 12 4 = 1 ∧ squeezeBlocks 12 164 = 14 := by
  simp [squeezeBlocks]

/-- The bad lists of each squeeze at variant R's sizes: the head's, a round's and the mid's. -/
theorem rCompiled_stageBound :
    (rCompiled S T).stageBound ((2 : ℚ) ^ 25 / Fintype.card RField)
        (rCompiled S T).headSize = 1698 * Q ^ 6788 ∧
      (rCompiled S T).stageBound ((2 : ℚ) ^ 25 / Fintype.card RField)
        (rCompiled S T).acc.width = 34 + 2 ^ 31 ∧
      (rCompiled S T).stageBound ((2 : ℚ) ^ 25 / Fintype.card RField)
        (rCompiled S T).midSize = rMidBound := by
  obtain ⟨h₁, h₂, h₃⟩ := rCompiled_sizes S T
  refine ⟨?_, ?_, ?_⟩
  · rw [CompiledStep.stageBound_headSize _ _ h₁ h₂, rCompiled_headBound]
  · rw [CompiledStep.stageBound_width _ _ h₁.symm h₃, rCompiled_roundBound]
    norm_num
  · rw [CompiledStep.stageBound_midSize _ _ h₂.symm h₃.symm, rCompiled_midBound_eq]

/-! ## Soundness at the exact error -/

/-- **The compiled step at variant R's sizes is sound within `soundError`**, for a system of
degree at most `7`, at rate 12 and the pair error `2^25/|K|`. -/
theorem rCompiled_soundWithin (hS : S.degree ≤ 7) :
    (rCompiled S T).SoundWithin rStepCode (rStepCorrector RField) 12 fun N =>
      (((rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField)
        (N + (rCompiled S T).verifyCalls 12) : ℚ) : ℝ) :=
  CompiledStep.compiled_sound (rCompiled_code S T) (rStepParams_hasDist RField S)
    (by change 2 * 15728640 < _; norm_num) (rStepCorrector_isErasureCorrector RField S) hS
    (by positivity) (rStepParams_agreement RField S) (by norm_num)
    (by rw [rCompiled_midSize]; norm_num) (rCompiled_fresh S T).1
    (rCompiled_fresh S T).2.1 (rCompiled_fresh S T).2.2
    (rCompiled_acc S T).1 (rCompiled_acc S T).2.1
    (rCompiled_acc S T).2.2.1 (rCompiled_val S T).1
    (rCompiled_val S T).2

/-- The rate per query of `soundError` at variant R's sizes and `B` queries: the escapes
(`v1EscRate`, which reads only the trees' arity and digest and the one old accumulator), the head
squeeze of 6792 elements, a round's of 4 and the mid's of 164, at their densities. -/
def rSoundRate (B : ℕ) : ℚ :=
  v1EscRate B + squeezeRate Q 12 4 6792 (1698 / (Q ^ 4 : ℕ)) B +
    squeezeRate Q 12 4 4 (((34 + 2 ^ 31 : ℕ) : ℚ) / (Q ^ 4 : ℕ)) B +
    squeezeRate Q 12 4 164 rMidDensity B

theorem rCompiled_soundRate (δh δr δm : ℚ) (B : ℕ) :
    (rCompiled S T).soundRate 12 δh δr δm B =
      v1EscRate B + squeezeRate Q 12 4 6792 δh B + squeezeRate Q 12 4 4 δr B +
        squeezeRate Q 12 4 164 δm B := by
  rw [CompiledStep.soundRate, CompiledStep.escRate, rCompiled_headSize, rCompiled_midSize,
    rCompiled_width, card_v1Field, v1EscRate]
  rfl

/-- **The error at variant R's sizes is linear in the queries.** At `N ≤ B ≤ 2^128` queries,
`soundError` is at most `N · rSoundRate B`. -/
theorem rSoundError_le {N B : ℕ} (hN : N ≤ B) (hB : B ≤ 2 ^ 128) :
    (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) N ≤
      N * rSoundRate B := by
  have hq := v1Modulus_pos
  obtain ⟨hh, hr, hm⟩ := rCompiled_stageBound S T
  obtain ⟨b₁, b₂, b₃⟩ := rBlocks
  have hroom : ∀ b ≤ 566, b * (B + b) < Fintype.card (ZMod Q) ^ 12 * Fintype.card (ZMod Q) ^ 4 := by
    intro b hb
    have h16 : 566 * (2 ^ 128 + 566) < Q ^ 12 * Q ^ 4 := by rw [Params.v1Modulus_eq]; norm_num
    rw [card_v1Field]
    calc b * (B + b) ≤ 566 * (2 ^ 128 + 566) := Nat.mul_le_mul hb (Nat.add_le_add hB hb)
      _ < Q ^ 12 * Q ^ 4 := h16
  have h := (rCompiled S T).soundError_le_mul (r := 12)
    (err := (2 : ℚ) ^ 25 / Fintype.card RField) (δh := 1698 / (Q ^ 4 : ℕ))
    (δr := ((34 + 2 ^ 31 : ℕ) : ℚ) / (Q ^ 4 : ℕ)) (δm := rMidDensity) hN
    (hB.trans (v1Compiled_room le_rfl).2.1) (v1Compiled_room (le_refl (2 ^ 128))).2.2.2.1
    (by norm_num) (rCompiled_fresh S T).2.1 (rCompiled_acc S T).2.1
    (by
      rw [hh, rCompiled_headSize, card_v1Field]
      push_cast
      rw [div_mul_eq_mul_div, le_div_iff₀ (pow_pos hq 4)]
      apply le_of_eq
      ring)
    (by
      rw [hr, rCompiled_width, card_v1Field]
      push_cast
      rw [div_mul_cancel₀ _ (pow_pos hq 4).ne'])
    (by
      rw [hm, rCompiled_midSize, card_v1Field]
      exact Nat.floor_le (mul_nonneg rMidDensity_nonneg (pow_nonneg hq.le 164)))
    (by rw [rCompiled_headSize, b₁]; exact hroom 566 le_rfl)
    (by rw [rCompiled_width, b₂]; exact hroom 1 (by norm_num))
    (by rw [rCompiled_midSize, b₃]; exact hroom 14 (by norm_num))
  rwa [rCompiled_soundRate] at h

/-- The error is at least `N` times the three squeezes' collisions and the mid squeeze's
density, less one list. -/
theorem rSoundError_ge (N : ℕ) :
    N * (v1Collide 566 N + v1Collide 1 N + v1Collide 14 N +
        (rMidDensity - 1 / (Q : ℚ) ^ 164)) ≤
      (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) N := by
  have hq := v1Modulus_pos
  have hqn := (Fact.out : Nat.Prime Q).pos
  obtain ⟨hh, hr, hm⟩ := rCompiled_stageBound S T
  obtain ⟨b₁, b₂, b₃⟩ := rBlocks
  have hwalk : ∀ b βb, 0 < b → (N : ℚ) * v1Collide b N ≤ walkError (Q ^ 12) (Q ^ 4) N b βb := by
    intro b βb hb
    refine le_trans (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
      (mul_div_le_walkError (Q ^ 12) (Q ^ 4) N b βb hb (Nat.pow_pos hqn) (Nat.pow_pos hqn))
    exact le_add_of_nonneg_right (div_nonneg (Nat.cast_nonneg _) (by positivity))
  have hmid := mul_div_le_walkError (Q ^ 12) (Q ^ 4) N 14 (rMidBound * Q ^ 4) (by norm_num)
    (Nat.pow_pos hqn) (Nat.pow_pos hqn)
  have hfloor : rMidDensity * (Q : ℚ) ^ 164 < rMidBound + 1 := Nat.lt_floor_add_one _
  have hshare : rMidDensity - 1 / (Q : ℚ) ^ 164 ≤
      ((rMidBound * Q ^ 4 : ℕ) : ℚ) / ((Q ^ 12 : ℕ) : ℚ) ^ 14 := by
    have h164 : (0 : ℚ) < (Q : ℚ) ^ 164 := pow_pos hq 164
    have heq : ((rMidBound * Q ^ 4 : ℕ) : ℚ) / ((Q ^ 12 : ℕ) : ℚ) ^ 14 =
        (rMidBound : ℚ) / (Q : ℚ) ^ 164 := by
      push_cast
      rw [div_eq_div_iff (by positivity) (by positivity)]
      ring
    rw [heq, le_div_iff₀ h164, sub_mul, one_div, inv_mul_cancel₀ h164.ne']
    linarith
  have hmid' : (N : ℚ) * (v1Collide 14 N + (rMidDensity - 1 / (Q : ℚ) ^ 164)) ≤
      walkError (Q ^ 12) (Q ^ 4) N 14 (rMidBound * Q ^ 4) :=
    le_trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl hshare) (Nat.cast_nonneg _)) hmid
  have hesc := permEscapeSum_nonneg ((rCompiled S T).compiledEscBound 12 5)
    (Q ^ 12 * Q ^ 4) 0 N
  rw [CompiledStep.soundError, hh, hr, hm, rCompiled_headSize, rCompiled_width,
    rCompiled_midSize]
  simp only [squeezeError, b₁, b₂, b₃, card_v1Field, Nat.reduceMul, Nat.reduceSub]
  have hsplit : (N : ℚ) * (v1Collide 566 N + v1Collide 1 N + v1Collide 14 N +
        (rMidDensity - 1 / (Q : ℚ) ^ 164)) =
      N * v1Collide 566 N + N * v1Collide 1 N +
        N * (v1Collide 14 N + (rMidDensity - 1 / (Q : ℚ) ^ 164)) := by
    ring
  rw [hsplit]
  exact add_le_add (add_le_add (le_add_of_nonneg_of_le hesc (hwalk 566 _ (by norm_num)))
    (hwalk 1 _ (by norm_num))) hmid'

/-! ## The error in numbers -/

/-- The four terms of `N · rSoundRate N` at `N = 2^b` queries, against the powers of two
`2^-e`, `2^-h`, `2^-r` and the mid squeeze's window: the escapes, the head squeeze's collisions,
a round's, and the mid squeeze's, which is the shift queries' miss between `2^(b − 121)` and
`3/4 · 2^(b − 120)`. -/
def RTerms (b e h r : ℕ) : Prop :=
  (2 : ℚ) ^ b * v1EscRate (2 ^ b) < 1 / 2 ^ e ∧
    (2 : ℚ) ^ b * squeezeRate Q 12 4 6792 (1698 / (Q ^ 4 : ℕ)) (2 ^ b) < 1 / 2 ^ h ∧
    (2 : ℚ) ^ b * squeezeRate Q 12 4 4 (((34 + 2 ^ 31 : ℕ) : ℚ) / (Q ^ 4 : ℕ)) (2 ^ b) <
      1 / 2 ^ r ∧
    (2 : ℚ) ^ b * squeezeRate Q 12 4 164 rMidDensity (2 ^ b) < 3 / 4 * (1 / 2 ^ (120 - b)) ∧
    1 / 2 ^ (121 - b) < (2 : ℚ) ^ b * squeezeRate Q 12 4 164 rMidDensity (2 ^ b)

/-- **The terms at `2^56`, `2^64` and `2^80` queries.** The escapes are below `2^-140`, `2^-124`,
`2^-92`; the head squeeze's 566 blocks below `2^-133`, `2^-117`, `2^-85`; a round's below
`2^-142`, `2^-126`, `2^-94`; and the mid squeeze's between `2^-65` and `3/4 · 2^-64`, `2^-57` and
`3/4 · 2^-56`, `2^-41` and `3/4 · 2^-40`. The shift queries' miss is the whole error to within
`2^-45` of itself. -/
theorem rTerms : RTerms 56 140 133 142 ∧ RTerms 64 124 117 126 ∧ RTerms 80 92 85 94 := by
  obtain ⟨b₁, b₂, b₃⟩ := rBlocks
  simp only [RTerms, v1EscRate, squeezeRate, b₁, b₂, b₃, rMidDensity]
  rw [Params.v1Modulus_eq]
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_, ?_⟩⟩ <;> norm_num

theorem rSoundRate_lt : rSoundRate (2 ^ 123) < 1 / 2 ^ 120 := by
  obtain ⟨b₁, b₂, b₃⟩ := rBlocks
  simp only [rSoundRate, v1EscRate, squeezeRate, b₁, b₂, b₃, rMidDensity]
  rw [Params.v1Modulus_eq]
  norm_num

/-- **120 bits of work over advantage.** Up to `2^123` queries the error is at most
`N · 2^-120`. -/
theorem rSoundError_le_work {N : ℕ} (hN : N ≤ 2 ^ 123) :
    (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) N ≤
      N * (1 / 2 ^ 120) :=
  (rSoundError_le S T hN (by norm_num)).trans
    (mul_le_mul_of_nonneg_left rSoundRate_lt.le (Nat.cast_nonneg _))

/-- **The threshold is `2^123` queries.** At `2^124` queries the error is above
`2^124 · 2^-120`: the head squeeze's 566 blocks collide at a rate of `1132 N/q^4` a query. -/
theorem rSoundError_exceeds :
    (2 : ℚ) ^ 124 * (1 / 2 ^ 120) <
      (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) (2 ^ 124) := by
  refine lt_of_lt_of_le ?_ (rSoundError_ge S T (2 ^ 124))
  simp only [v1Collide, rMidDensity]
  rw [Params.v1Modulus_eq]
  norm_num

theorem rSoundRate_tolerates :
    ((2 ^ 56 : ℕ) : ℚ) * rSoundRate (2 ^ 56) < 1 / 2 ^ 64 ∧
      ((2 ^ 64 : ℕ) : ℚ) * rSoundRate (2 ^ 64) < 1 / 2 ^ 56 ∧
      ((2 ^ 80 : ℕ) : ℚ) * rSoundRate (2 ^ 80) < 1 / 2 ^ 40 ∧
      0 ≤ rSoundRate (2 ^ 56) ∧ 0 ≤ rSoundRate (2 ^ 64) ∧ 0 ≤ rSoundRate (2 ^ 80) := by
  obtain ⟨b₁, b₂, b₃⟩ := rBlocks
  simp only [rSoundRate, v1EscRate, squeezeRate, b₁, b₂, b₃, rMidDensity]
  rw [Params.v1Modulus_eq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-- **The error at `2^56`, `2^64` and `2^80` queries**, to the power of two: between `2^-65` and
`2^-64`, between `2^-57` and `2^-56`, and between `2^-41` and `2^-40`. -/
theorem rSoundError_tolerates :
    (1 / 2 ^ 65 < (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) (2 ^ 56) ∧
        (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) (2 ^ 56) <
          1 / 2 ^ 64) ∧
      (1 / 2 ^ 57 < (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) (2 ^ 64) ∧
        (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) (2 ^ 64) <
          1 / 2 ^ 56) ∧
      (1 / 2 ^ 41 < (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) (2 ^ 80) ∧
        (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) (2 ^ 80) <
          1 / 2 ^ 40) := by
  obtain ⟨t₁, t₂, t₃, -⟩ := rSoundRate_tolerates
  have hlow : ∀ b : ℕ, (1 / 2 ^ (121 - b) : ℚ) <
        ((2 ^ b : ℕ) : ℚ) * (v1Collide 566 (2 ^ b) + v1Collide 1 (2 ^ b) + v1Collide 14 (2 ^ b) +
          (rMidDensity - 1 / (Q : ℚ) ^ 164)) →
      (1 / 2 ^ (121 - b) : ℚ) <
        (rCompiled S T).soundError 12 ((2 : ℚ) ^ 25 / Fintype.card RField) (2 ^ b) :=
    fun b h => h.trans_le (rSoundError_ge S T (2 ^ b))
  refine ⟨⟨hlow 56 ?_, (rSoundError_le S T le_rfl (by norm_num)).trans_lt t₁⟩,
    ⟨hlow 64 ?_, (rSoundError_le S T le_rfl (by norm_num)).trans_lt t₂⟩,
    ⟨hlow 80 ?_, (rSoundError_le S T le_rfl (by norm_num)).trans_lt t₃⟩⟩ <;>
  · simp only [v1Collide, rMidDensity]
    rw [Params.v1Modulus_eq]
    norm_num

/-! ## Knowledge soundness at variant R's sizes -/

/-- **Knowledge soundness of the compiled accumulation step at variant R's sizes** (ePrint
2025/753, Theorem 10.3). For a system of `2^26` equations of degree at most `7` in `2^21`
witness variables over `q = 2^64 − 59`, words of length `2^25`, the challenge field `Fq4 Q 2` in
its coordinates on `1, u, v, u v`, and DR-008's sponge of rate 12 and capacity 4: every adversary
of at most `N` forward and backward queries to the permutation outputs a statement, a new
accumulator and a proof that the verifier accepts and from whose outcome the extractor fails on
at most an `(N + c) · 2^-120` share of the permutations, where `c = ⌊(69κ + 479)/12⌋ + 5837`
bounds the verifier's own calls, 5922 at `κ = 8`. The bound is `soundError` up to `2^123` queries
(`rSoundError_le_work`) and above `1` past `2^120`. -/
theorem rCompiled_sound (hS : S.degree ≤ 7) :
    (rCompiled S T).SoundWithin rStepCode (rStepCorrector RField) 12 fun N =>
      ((N + ((69 * κ + 479) / 12 + 5837) : ℕ) : ℝ) * (1 / 2 ^ 120) := by
  classical
  intro N A hA
  by_cases hN : N + ((69 * κ + 479) / 12 + 5837) ≤ 2 ^ 123
  · refine (rCompiled_soundWithin S T hS N A hA).trans ?_
    have h := (Rat.cast_le (K := ℝ)).mpr (rSoundError_le_work S T hN)
    rw [rCompiled_verifyCalls]
    push_cast at h ⊢
    exact h
  · have hfact : (0 : ℝ) < (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
      exact_mod_cast Nat.factorial_pos _
    have hone : (#{σ : Perm (Block (ZMod Q) 12 4) |
        (rCompiled S T).Fails rStepCode (rStepCorrector RField) A σ} : ℝ) /
        (Fintype.card (Block (ZMod Q) 12 4)).factorial ≤ 1 := by
      rw [div_le_one hfact]
      exact_mod_cast (card_le_univ _).trans_eq Fintype.card_perm
    refine hone.trans ?_
    have hbig : (2 : ℝ) ^ 123 ≤ ((N + ((69 * κ + 479) / 12 + 5837) : ℕ) : ℝ) := by
      exact_mod_cast (not_le.mp hN).le
    calc (1 : ℝ) ≤ (2 : ℝ) ^ 123 * (1 / 2 ^ 120) := by norm_num
      _ ≤ _ := mul_le_mul_of_nonneg_right hbig (by positivity)

open Classical in
/-- An adversary whose queries and the verifier's calls number at most `B ≤ 2^128` makes the
compiled step fail on less than an `ε` share of the permutations, where `B · rSoundRate B < ε`. -/
theorem rCompiled_advantage_of (hS : S.degree ≤ 7) {B : ℕ} {ε : ℚ} (hB : B ≤ 2 ^ 128)
    (hε : (B : ℚ) * rSoundRate B < ε) (hrate : 0 ≤ rSoundRate B) {N : ℕ}
    {A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      ((rCompiled S T).Statement × AccInstance (rCompiled S T).acc.Digest RField 26 κ 25 ×
        (rCompiled S T).Proof)}
    (hA : A.QueryBound N) (hN : N + ((69 * κ + 479) / 12 + 5837) ≤ B) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (rCompiled S T).Fails rStepCode (rStepCorrector RField) A σ} : ℝ) /
        (Fintype.card (Block (ZMod Q) 12 4)).factorial < ((ε : ℚ) : ℝ) := by
  refine (rCompiled_soundWithin S T hS N A hA).trans_lt ?_
  rw [rCompiled_verifyCalls]
  exact (Rat.cast_lt (K := ℝ)).mpr (((rSoundError_le S T (B := B) hN hB).trans
    (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hN) hrate)).trans_lt hε)

set_option maxRecDepth 2000 in
open Classical in
/-- **The advantage at `2^56`, `2^64` and `2^80` queries.** An adversary whose `N` queries and
the verifier's `⌊(69κ + 479)/12⌋ + 5837` calls number at most `2^56` makes the compiled step fail
on less than a `2^-64` share of the permutations; at most `2^64`, less than `2^-56`; at most
`2^80`, less than `2^-40`. The bounds are not `2^-120`: the error grows with the queries, and
`rSoundError_tolerates` shows each is within a factor two of the error at that budget. -/
theorem rCompiled_advantage (hS : S.degree ≤ 7) {N : ℕ}
    {A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      ((rCompiled S T).Statement × AccInstance (rCompiled S T).acc.Digest RField 26 κ 25 ×
        (rCompiled S T).Proof)}
    (hA : A.QueryBound N) :
    (N + ((69 * κ + 479) / 12 + 5837) ≤ 2 ^ 56 →
        (#{σ : Perm (Block (ZMod Q) 12 4) |
          (rCompiled S T).Fails rStepCode (rStepCorrector RField) A σ} : ℝ) /
          (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 64) ∧
      (N + ((69 * κ + 479) / 12 + 5837) ≤ 2 ^ 64 →
        (#{σ : Perm (Block (ZMod Q) 12 4) |
          (rCompiled S T).Fails rStepCode (rStepCorrector RField) A σ} : ℝ) /
          (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 56) ∧
      (N + ((69 * κ + 479) / 12 + 5837) ≤ 2 ^ 80 →
        (#{σ : Perm (Block (ZMod Q) 12 4) |
          (rCompiled S T).Fails rStepCode (rStepCorrector RField) A σ} : ℝ) /
          (Fintype.card (Block (ZMod Q) 12 4)).factorial < 1 / 2 ^ 40) := by
  obtain ⟨t₁, t₂, t₃, p₁, p₂, p₃⟩ := rSoundRate_tolerates
  have h₁ : (2 : ℕ) ^ 56 ≤ 2 ^ 128 := by norm_num
  have h₂ : (2 : ℕ) ^ 64 ≤ 2 ^ 128 := by norm_num
  have h₃ : (2 : ℕ) ^ 80 ≤ 2 ^ 128 := by norm_num
  exact ⟨fun hN => (rCompiled_advantage_of S T hS h₁ t₁ p₁ hA hN).trans_eq (by norm_num),
    fun hN => (rCompiled_advantage_of S T hS h₂ t₂ p₂ hA hN).trans_eq (by norm_num),
    fun hN => (rCompiled_advantage_of S T hS h₃ t₃ p₃ hA hN).trans_eq (by norm_num)⟩

end ProtogaLattice.Tests.AccumulationCompiledR

#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rField_card
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_code
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_freshLeaves
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_accLeaves
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rTreeHeight_least
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_fresh
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_acc
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_headSize
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_midSize
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_width
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_val
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_headBound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_roundBound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_midBound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_verifyCalls
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_pathCalls
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_verify_queryBound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rVerifyCalls_state
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_decideCalls
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rFinalCalls
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rMidDensity_nonneg
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_midBound_eq
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rHeadDensity
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rRoundDensity
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rMidDensity_bounds
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_sizes
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rBlocks
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_stageBound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_soundWithin
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_soundRate
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rSoundError_le
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rSoundError_ge
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rTerms
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rSoundRate_lt
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rSoundError_le_work
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rSoundError_exceeds
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rSoundRate_tolerates
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rSoundError_tolerates
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_sound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_advantage_of
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledR.rCompiled_advantage
