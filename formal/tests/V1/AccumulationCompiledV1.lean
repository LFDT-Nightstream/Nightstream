import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Target
import tests.V1.AccumulationSound
import tests.Meta.AxiomAudit

/-!
# The compiled accumulation step at v1, counted

Paper: ePrint 2025/753, Construction 10.4 and Theorem 10.3. Decision record:
`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1. The instance of
`CompiledStep` at DR-008's sponge of rate 12 and capacity 4 over `q = 2^64 − 59`, with the size
hypotheses of `compiled_complete`, `compiled_reaches`, `readWord_append_ne_le`,
`spongeEscapes_le` and `card_squeezeEvent_le` discharged, and the counting side's bound
evaluated in exact rational arithmetic.

* `v1Compiled`: two trees of arity 3, digests of 4 elements and height 16 (`3^16 ≥ 2^25`), 65
  fresh words a leaf, one old accumulator, `v1StepParams`, positions named by `ZMod.val`.
  `v1Coords`: coordinates of any challenge field of `q^4` elements.
* Sizes: the head squeeze is 6532 elements in 545 blocks, a round challenge 4 in 1, the mid
  squeeze 164 in 14 (`v1Compiled_blocks`); `v1Compiled_room` at up to `2^128` queries.
* Bad lists: `1633 q^6528` of the head's `q^6532` (`v1Compiled_headBound`), `33 + 2^31` of a
  round's `q^4` (`v1Compiled_roundBound`), `⌊v1MidDensity q^164⌋` of the mid's `q^164`
  (`v1Compiled_midBound_eq`), 2 of a second round's.
* Densities: head below `2^-245`, round below `2^-224`, mid between `2^-121` and
  `3/4 · 2^-120`, second round below `2^-254`. The head's 1,633 draws share one squeeze at a
  union cost of `1633/q^4`.
* The verifier calls the permutation at most `⌊(69κ + 475)/12⌋ + 5816` times on every proof
  (`v1Compiled_verify_queryBound`), 5953 at `κ = 17`: it rejects a proof with a path that does
  not have height 16 before it hashes a path.
* `v1CountError N`, at most `N · v1CountRate B` for `N ≤ B ≤ 2^128` (`v1CountError_le`). At
  `2^64` queries: the trees below `2^-125`, the capacity collisions below `2^-127`, the head's
  collisions below `2^-117` and its bad lists below `2^-181`, a round's below `2^-126` and
  `2^-160`, the mid's below `2^-123` and between `2^-57` and `3/4 · 2^-56`, a second round's
  bad lists below `2^-190`.
* `v1Compiled_countError`: `v1CountError` is the error `CompiledStep.countError` of
  `CompiledTarget` at v1, with five capacities and the pair error `2^25/|K|`.
* `v1CountError_le_work`: at most `N · 2^-120` up to `2^80` queries.
  `v1CountError_tolerates`, `v1CountError_exceeds`: below `2^-64`, `2^-56`, `2^-40` at `2^56`,
  `2^64`, `2^80` queries and above at `2^57`, `2^65`, `2^81`.
-/

namespace ProtogaLattice.Tests.AccumulationCompiledV1

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.Duplex
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Compression
  ProtogaLattice.Tests.AccumulationSound

local notation "Q" => ProtogaLattice.Params.v1Modulus

/-- The five capacities of the compiled step: the transcript's, and each tree's two. -/
structure V1Tags where
  transcript : Fin 4 → ZMod Q
  freshLeaf : Fin 4 → ZMod Q
  freshNode : Fin 4 → ZMod Q
  accLeaf : Fin 4 → ZMod Q
  accNode : Fin 4 → ZMod Q

variable (K : Type) [Field K] [Algebra (ZMod Q) K] {κ : ℕ}

/-- Coordinates of a challenge field of `q^4` elements over the v1 field. -/
noncomputable def v1Coords [Fintype K] (hK : Fintype.card K = Q ^ 4) : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q) :=
  (Module.finBasisOfFinrankEq (ZMod Q) K (by
    have h := Module.card_eq_pow_finrank (K := ZMod Q) (V := K)
    rw [hK, ZMod.card] at h
    exact (Nat.pow_right_injective (Fact.out : Nat.Prime Q).two_le h).symm)).equivFun

/-- The compiled step at v1: both trees of arity 3 with digests of 4 elements and height 16, 65
fresh words a leaf, one element of `K` a leaf of an accumulator, and positions named by
`ZMod.val`. -/
noncomputable def v1Compiled (S : EquationSystem (ZMod Q) 25 κ (2 ^ 21))
    (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q)) (T : V1Tags) :
    CompiledStep (ZMod Q) K 4 25 κ (2 ^ 21) 25 7 1 123 132 8 where
  fresh := ⟨3, 65, 4, T.freshLeaf, T.freshNode⟩
  acc := ⟨3, 4, 4, T.accLeaf, T.accNode⟩
  step := v1StepParams K S
  tag := T.transcript
  freshHeight := 16
  accHeight := 16
  coords := coords
  val := ZMod.val

variable (S : EquationSystem (ZMod Q) 25 κ (2 ^ 21)) (coords : K ≃ₗ[ZMod Q] (Fin 4 → ZMod Q))
  (T : V1Tags)

theorem v1Compiled_code : (v1Compiled K S coords T).step.code = (v1StepCode.extend K).onCube :=
  rfl

theorem v1Compiled_freshLeaves :
    2 ^ 25 ≤ (v1Compiled K S coords T).fresh.arity ^ (v1Compiled K S coords T).freshHeight := by
  change 2 ^ 25 ≤ 3 ^ 16
  norm_num

theorem v1Compiled_accLeaves :
    2 ^ 25 ≤ (v1Compiled K S coords T).acc.arity ^ (v1Compiled K S coords T).accHeight := by
  change 2 ^ 25 ≤ 3 ^ 16
  norm_num

theorem v1Compiled_fresh :
    0 < (v1Compiled K S coords T).fresh.digest ∧ (v1Compiled K S coords T).fresh.digest ≤ 12 ∧
      (v1Compiled K S coords T).fresh.arity * (v1Compiled K S coords T).fresh.digest ≤ 12 := by
  change 0 < 4 ∧ 4 ≤ 12 ∧ 3 * 4 ≤ 12
  norm_num

theorem v1Compiled_acc :
    0 < (v1Compiled K S coords T).acc.digest ∧ (v1Compiled K S coords T).acc.digest ≤ 12 ∧
      (v1Compiled K S coords T).acc.arity * (v1Compiled K S coords T).acc.digest ≤ 12 ∧
      0 < (v1Compiled K S coords T).acc.width := by
  change 0 < 4 ∧ 4 ≤ 12 ∧ 3 * 4 ≤ 12 ∧ 0 < 4
  norm_num

theorem v1Compiled_headSize : (v1Compiled K S coords T).headSize = 6532 := by
  change (65 * 25 + 7 + 1) * 4 = 6532
  norm_num

theorem v1Compiled_midSize : (v1Compiled K S coords T).midSize = 164 := rfl

theorem v1Compiled_width : (v1Compiled K S coords T).acc.width = 4 := rfl

theorem v1Compiled_blocks :
    (v1Compiled K S coords T).headSize ≤ 545 * 12 ∧ (v1Compiled K S coords T).midSize ≤ 14 * 12 ∧
      (v1Compiled K S coords T).acc.width ≤ 1 * 12 ∧
      max (v1Compiled K S coords T).headSize
        (max (v1Compiled K S coords T).midSize (v1Compiled K S coords T).acc.width) ≤ 545 * 12 := by
  rw [v1Compiled_headSize, v1Compiled_midSize, v1Compiled_width]
  norm_num

theorem v1Compiled_val :
    Function.Injective (v1Compiled K S coords T).val ∧
      ∀ x, (v1Compiled K S coords T).val x < Fintype.card (ZMod Q) :=
  ⟨ZMod.val_injective Q, fun x => by rw [ZMod.card]; exact ZMod.val_lt x⟩

theorem card_v1Field : Fintype.card (ZMod Q) = Q := ZMod.card Q

theorem card_v1Rate : Fintype.card (Fin 12 → ZMod Q) = Q ^ 12 := by simp

theorem card_v1Capacity : Fintype.card (Fin 4 → ZMod Q) = Q ^ 4 := by simp

theorem card_v1Block : Fintype.card (Block (ZMod Q) 12 4) = Q ^ 16 := by
  rw [Fintype.card_prod, card_v1Rate, card_v1Capacity, ← pow_add]

omit S T in
include coords in
theorem card_v1Challenge [Fintype K] : Fintype.card K = Q ^ 4 := by
  rw [Fintype.card_congr coords.toEquiv, card_v1Capacity]

/-- The room every counting lemma asks for, at up to `2^128` queries: `N ≤ |R|`
(`spongeEscapes_le`, `readWord_append_ne_le`), `2 ≤ |C|`, and `N + 545 ≤ |R × C|`
(`card_squeezeEvent_le` at the longest squeeze). -/
theorem v1Compiled_room {N : ℕ} (hN : N ≤ 2 ^ 128) :
    N ≤ Fintype.card (Fin 12 → ZMod Q) ∧ N ≤ Fintype.card (ZMod Q) ^ 12 ∧
      2 ≤ Fintype.card (Fin 4 → ZMod Q) ∧ 2 ≤ Fintype.card (ZMod Q) ^ 4 ∧
      N + 545 ≤ Fintype.card (Block (ZMod Q) 12 4) := by
  have h12 : 2 ^ 128 ≤ Q ^ 12 := by rw [Params.v1Modulus_eq]; norm_num
  have h4 : 2 ≤ Q ^ 4 := by rw [Params.v1Modulus_eq]; norm_num
  have h16 : 2 ^ 128 + 545 ≤ Q ^ 16 := by rw [Params.v1Modulus_eq]; norm_num
  rw [card_v1Rate, card_v1Capacity, card_v1Block, card_v1Field]
  exact ⟨hN.trans h12, hN.trans h12, h4, h4, by omega⟩

theorem v1Compiled_headBound : (v1Compiled K S coords T).headBound = 1633 * Q ^ 6528 := by
  rw [CompiledStep.headBound, v1Compiled_headSize, v1Compiled_width, card_v1Field]
  change (65 * 25 + 7 + 1) * Q ^ (6532 - 4) = 1633 * Q ^ 6528
  norm_num

section Bounds

variable [Fintype K] [DecidableEq K]

omit [DecidableEq K] in
theorem v1Compiled_roundBound :
    (v1Compiled K S coords T).roundBound ((2 : ℚ) ^ 25 / Fintype.card K) = 33 + 2 ^ 31 := by
  have hK : (0 : ℝ) < Fintype.card K := by exact_mod_cast Fintype.card_pos
  have hdeg : (v1Compiled K S coords T).step.roundDegree = 33 := rfl
  have h : ((v1Compiled K S coords T).step.roundDegree / (Fintype.card K : ℝ) +
      2 ^ (7 - 1) * (((2 : ℚ) ^ 25 / Fintype.card K : ℚ) : ℝ)) * Fintype.card K =
      ((33 + 2 ^ 31 : ℕ) : ℝ) := by
    rw [hdeg]
    push_cast
    field_simp
    norm_num
  rw [CompiledStep.roundBound, h, Nat.floor_natCast]

/-- The density of the bad lists of the mid squeeze: the shift queries' miss
`((2^25 − e − 1)/2^25)^132` with the index bias `(1 + 2^25/q)^132`, and the `8` points. -/
def v1MidDensity : ℚ :=
  (((2 ^ 25 - 15728640 - 1 : ℕ) : ℚ) / (2 ^ 25 : ℕ)) ^ 132 * (1 + (2 : ℚ) ^ 25 / (Q : ℕ)) ^ 132 +
    8 / (Q ^ 4 : ℕ)

omit [DecidableEq K] in
theorem v1Compiled_midBound :
    ((v1Compiled K S coords T).midBound : ℚ) ≤ v1MidDensity * (Q : ℚ) ^ 164 ∧
      v1MidDensity * (Q : ℚ) ^ 164 < (v1Compiled K S coords T).midBound + 1 := by
  have hrad : (v1Compiled K S coords T).step.radius = 15728640 := rfl
  have hcast : ((((2 ^ 25 - (v1Compiled K S coords T).step.radius - 1 : ℕ) : ℝ) / (2 ^ 25 : ℕ)) ^ 132 *
      (1 + (2 ^ 25 : ℝ) / Fintype.card (ZMod Q)) ^ 132 + (8 : ℕ) / Fintype.card K) *
      (Fintype.card (ZMod Q) : ℝ) ^ (v1Compiled K S coords T).midSize =
      ((v1MidDensity * (Q : ℚ) ^ 164 : ℚ) : ℝ) := by
    rw [hrad, v1Compiled_midSize, card_v1Field, card_v1Challenge K coords, v1MidDensity]
    push_cast
    ring
  have hnonneg : (0 : ℝ) ≤ ((v1MidDensity * (Q : ℚ) ^ 164 : ℚ) : ℝ) := by
    rw [v1MidDensity]
    positivity
  unfold CompiledStep.midBound
  generalize ((((2 ^ 25 - (v1Compiled K S coords T).step.radius - 1 : ℕ) : ℝ) / (2 ^ 25 : ℕ)) ^ 132 *
      (1 + (2 ^ 25 : ℝ) / Fintype.card (ZMod Q)) ^ 132 + (8 : ℕ) / Fintype.card K) *
      (Fintype.card (ZMod Q) : ℝ) ^ (v1Compiled K S coords T).midSize = X at hcast ⊢
  constructor
  · rw [← Rat.cast_le (K := ℝ), Rat.cast_natCast, ← hcast]
    exact Nat.floor_le (hcast ▸ hnonneg)
  · rw [← Rat.cast_lt (K := ℝ), Rat.cast_add, Rat.cast_natCast, Rat.cast_one, ← hcast]
    exact Nat.lt_floor_add_one X

end Bounds

theorem v1Compiled_verifyCalls :
    (v1Compiled K S coords T).verifyCalls 12 = (69 * κ + 475) / 12 + 5816 := by
  have hpath : ∀ n d : ℕ, hashCalls 12 n d = (n - 1) / 12 + (d + 12 - 1) / 12 := fun n d =>
    hashCalls_eq (by norm_num) n d
  rw [CompiledStep.verifyCalls, CompiledStep.transcriptCalls, SpongeTree.pathCalls,
    SpongeTree.pathCalls, CompiledStep.headAbsorb, v1Compiled_headSize, v1Compiled_midSize]
  simp only [hpath, pairCalls]
  change (65 * κ + 4 + 1 * (4 + (25 + 1 + 25 + κ + 1) * 4) + 65 * 4 - 1) / 12 +
      (6532 + 12 - 1) / 12 + 7 * (((33 + 1) * 4 - 1) / 12 + (4 + 12 - 1) / 12) +
      ((4 + 2 * 4 - 1) / 12 + (164 + 12 - 1) / 12) +
      25 * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12) +
      132 * ((65 - 1) / 12 + (4 + 12 - 1) / 12 + 16 * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12)) +
      132 * 1 * ((4 - 1) / 12 + (4 + 12 - 1) / 12 +
        16 * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12)) = _
  omega

theorem v1Compiled_verify_queryBound [DecidableEq K] (x : (v1Compiled K S coords T).Statement)
    (new : AccInstance (v1Compiled K S coords T).acc.Digest K 25 κ 25)
    (π : (v1Compiled K S coords T).Proof) :
    ((v1Compiled K S coords T).verify (r := 12) x new π).QueryBound
      ((69 * κ + 475) / 12 + 5816) := by
  rw [← v1Compiled_verifyCalls K S coords T]
  exact CompiledStep.verify_queryBound _ (by norm_num) (v1Compiled_acc K S coords T).2.2.2
    (by rw [v1Compiled_midSize]; norm_num) x new π

/-- At the commitment rank `κ = 17` the verifier calls the permutation at most 5953 times. -/
theorem v1VerifyCalls_rank : (69 * 17 + 475) / 12 + 5816 = 5953 := by norm_num

/-! ## The densities of the four squeezes -/

/-- The mid squeeze's bad lists, `⌊v1MidDensity · q^164⌋`. -/
noncomputable def v1MidBound : ℕ := ⌊v1MidDensity * (Q : ℚ) ^ 164⌋₊

theorem v1MidDensity_nonneg : 0 ≤ v1MidDensity := by
  rw [v1MidDensity]
  positivity

theorem v1Compiled_midBound_eq [Fintype K] : (v1Compiled K S coords T).midBound = v1MidBound :=
  ((Nat.floor_eq_iff (mul_nonneg v1MidDensity_nonneg (by positivity))).mpr
    (v1Compiled_midBound K S coords T)).symm

/-- The head squeeze: 1,633 draws of density `1/q^4` each, below `2^-245`. -/
theorem v1HeadDensity : (1633 : ℚ) / (Q ^ 4 : ℕ) < 1 / 2 ^ 245 := by
  rw [Params.v1Modulus_eq]
  norm_num

/-- A round of the first sum-check: `(33 + 2^31)/q^4`, below `2^-224`. -/
theorem v1RoundDensity : ((33 + 2 ^ 31 : ℕ) : ℚ) / (Q ^ 4 : ℕ) < 1 / 2 ^ 224 := by
  rw [Params.v1Modulus_eq]
  norm_num

/-- The mid squeeze: between `2^-121` and `3/4 · 2^-120`, the shift queries' miss. -/
theorem v1MidDensity_bounds : 1 / 2 ^ 121 < v1MidDensity ∧ v1MidDensity < 3 / 4 * (1 / 2 ^ 120) := by
  rw [v1MidDensity, Params.v1Modulus_eq]
  constructor <;> norm_num

/-- A round of the second sum-check: `2/q^4`, below `2^-254`. -/
theorem v1FinalDensity : (2 : ℚ) / (Q ^ 4 : ℕ) < 1 / 2 ^ 254 := by
  rw [Params.v1Modulus_eq]
  norm_num

/-! ## The error at `N` queries -/

/-- The terms the counting side supplies at `N` queries: `treeError` and the capacity collisions
of `spongeError` at five roots, and `walkError` for the head squeeze of 545 blocks, a round of
the first sum-check, the mid squeeze of 14 blocks, and a round of the second sum-check. -/
noncomputable def v1CountError (N : ℕ) : ℚ :=
  treeError 5 3 3 (Q ^ 4) (Q ^ 4) N + spongeError 5 0 (Q ^ 12) (Q ^ 4) N +
    walkError (Q ^ 12) (Q ^ 4) N 545 (1633 * Q ^ 6528 * Q ^ 8) +
    walkError (Q ^ 12) (Q ^ 4) N 1 ((33 + 2 ^ 31) * Q ^ 8) +
    walkError (Q ^ 12) (Q ^ 4) N 14 (v1MidBound * Q ^ 4) +
    walkError (Q ^ 12) (Q ^ 4) N 1 (2 * Q ^ 8)

/-- **The target's error at v1 is `v1CountError`**: `CompiledStep.countError` at rate 12, five
capacities and the pair error `2^25/|K|`. -/
theorem v1Compiled_countError [Fintype K] (N : ℕ) :
    (v1Compiled K S coords T).countError 12 ((2 : ℚ) ^ 25 / Fintype.card K) 5 N =
      v1CountError N := by
  have harity : max (v1Compiled K S coords T).fresh.arity (v1Compiled K S coords T).acc.arity =
      3 := rfl
  have hdigest : min (v1Compiled K S coords T).fresh.digest
      (v1Compiled K S coords T).acc.digest = 4 := rfl
  rw [CompiledStep.countError, harity, hdigest, v1Compiled_headBound, v1Compiled_roundBound,
    v1Compiled_midBound_eq, v1Compiled_headSize, v1Compiled_midSize, v1Compiled_width,
    card_v1Field, v1CountError]
  simp only [squeezeError, squeezeBlocks, Nat.reduceAdd, Nat.reduceSub, Nat.reduceDiv,
    Nat.reduceMul]

/-- `treeError`'s rate per query at `B` queries. -/
def v1TreeRate (B : ℕ) : ℚ :=
  ((B + 5 : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) + (((3 + 1) * B + 2 * (3 + 3) : ℕ) : ℚ) / (Q ^ 4 : ℕ)

/-- The capacity collisions' rate per query at `B` queries. -/
def v1SpongeRate (B : ℕ) : ℚ :=
  ((B + 5 : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) + ((0 * Q ^ 4 : ℕ) : ℚ) / (Q ^ 12 * (Q ^ 4 - 1) : ℕ)

/-- The rate per query of the collisions of a draw of `b` blocks at `B` queries. -/
def v1Collide (b B : ℕ) : ℚ :=
  ((b * ((2 * (B + b) + 1) * Q ^ 12) : ℕ) : ℚ) / (Q ^ 12 * Q ^ 4 - B - b + 1 : ℕ)

/-- The rate per query of a bad set of density `δ` in a draw of `b` blocks at `B` queries. -/
def v1Bad (b : ℕ) (δ : ℚ) (B : ℕ) : ℚ :=
  δ / (1 - ((b * (B + b) : ℕ) : ℚ) / (Q ^ 12 * Q ^ 4 : ℕ))

/-- The rate per query of `v1CountError` at `B` queries. -/
def v1CountRate (B : ℕ) : ℚ :=
  v1TreeRate B + v1SpongeRate B + (v1Collide 545 B + v1Bad 545 (1633 / (Q ^ 4 : ℕ)) B) +
    (v1Collide 1 B + v1Bad 1 (((33 + 2 ^ 31 : ℕ) : ℚ) / (Q ^ 4 : ℕ)) B) +
    (v1Collide 14 B + v1Bad 14 v1MidDensity B) +
    (v1Collide 1 B + v1Bad 1 (2 / (Q ^ 4 : ℕ)) B)

theorem v1Modulus_pos : (0 : ℚ) < (Q : ℕ) := by
  exact_mod_cast (Fact.out : Nat.Prime Q).pos

theorem v1WalkError_le (b βb : ℕ) {N B : ℕ} (hN : N ≤ B) (hB : B ≤ 2 ^ 128) (hb : b ≤ 545)
    {δ : ℚ} (hδ : (βb : ℚ) ≤ δ * ((Q ^ 12 : ℕ) : ℚ) ^ b) :
    walkError (Q ^ 12) (Q ^ 4) N b βb ≤ N * (v1Collide b B + v1Bad b δ B) := by
  have hq := (Fact.out : Nat.Prime Q).pos
  refine walkError_le_mul _ _ b βb hN (Nat.pow_pos hq) (Nat.pow_pos hq) hδ ?_
  have h16 : 545 * (2 ^ 128 + 545) < Q ^ 12 * Q ^ 4 := by rw [Params.v1Modulus_eq]; norm_num
  calc b * (B + b) ≤ 545 * (2 ^ 128 + 545) := Nat.mul_le_mul hb (Nat.add_le_add hB hb)
    _ < Q ^ 12 * Q ^ 4 := h16

/-- **The counting side's error is linear in the queries.** At `N ≤ B ≤ 2^128` queries,
`v1CountError N ≤ N · v1CountRate B`. -/
theorem v1CountError_le {N B : ℕ} (hN : N ≤ B) (hB : B ≤ 2 ^ 128) :
    v1CountError N ≤ N * v1CountRate B := by
  have hq := v1Modulus_pos
  have hhead : ((1633 * Q ^ 6528 * Q ^ 8 : ℕ) : ℚ) ≤
      1633 / (Q ^ 4 : ℕ) * ((Q ^ 12 : ℕ) : ℚ) ^ 545 := by
    push_cast
    rw [div_mul_eq_mul_div, le_div_iff₀ (pow_pos hq 4)]
    apply le_of_eq
    ring
  have hround : (((33 + 2 ^ 31) * Q ^ 8 : ℕ) : ℚ) ≤
      ((33 + 2 ^ 31 : ℕ) : ℚ) / (Q ^ 4 : ℕ) * ((Q ^ 12 : ℕ) : ℚ) ^ 1 := by
    push_cast
    rw [div_mul_eq_mul_div, le_div_iff₀ (pow_pos hq 4)]
    apply le_of_eq
    ring
  have hmid : ((v1MidBound * Q ^ 4 : ℕ) : ℚ) ≤ v1MidDensity * ((Q ^ 12 : ℕ) : ℚ) ^ 14 := by
    have h := Nat.floor_le (mul_nonneg v1MidDensity_nonneg (pow_nonneg hq.le 164))
    push_cast
    calc (v1MidBound : ℚ) * (Q : ℚ) ^ 4 ≤ v1MidDensity * (Q : ℚ) ^ 164 * (Q : ℚ) ^ 4 :=
          mul_le_mul_of_nonneg_right h (pow_nonneg hq.le 4)
      _ = v1MidDensity * ((Q : ℚ) ^ 12) ^ 14 := by ring
  have hfinal : ((2 * Q ^ 8 : ℕ) : ℚ) ≤ 2 / (Q ^ 4 : ℕ) * ((Q ^ 12 : ℕ) : ℚ) ^ 1 := by
    push_cast
    rw [div_mul_eq_mul_div, le_div_iff₀ (pow_pos hq 4)]
    apply le_of_eq
    ring
  have h := add_le_add (add_le_add (add_le_add (add_le_add (add_le_add
    (treeError_le_mul 5 3 3 (Q ^ 4) (Q ^ 4) hN) (spongeError_le_mul 5 0 (Q ^ 12) (Q ^ 4) hN))
    (v1WalkError_le 545 _ hN hB le_rfl hhead)) (v1WalkError_le 1 _ hN hB (by norm_num) hround))
    (v1WalkError_le 14 _ hN hB (by norm_num) hmid)) (v1WalkError_le 1 _ hN hB (by norm_num) hfinal)
  rw [v1CountError, v1CountRate, v1TreeRate, v1SpongeRate]
  refine h.trans (le_of_eq ?_)
  ring

/-! ## The terms at `2^64` queries -/

theorem v1TreeTerm : (2 : ℚ) ^ 64 * v1TreeRate (2 ^ 64) < 1 / 2 ^ 125 := by
  rw [v1TreeRate, Params.v1Modulus_eq]
  norm_num

theorem v1SpongeTerm : (2 : ℚ) ^ 64 * v1SpongeRate (2 ^ 64) < 1 / 2 ^ 127 := by
  rw [v1SpongeRate, Params.v1Modulus_eq]
  norm_num

theorem v1HeadTerms :
    (2 : ℚ) ^ 64 * v1Collide 545 (2 ^ 64) < 1 / 2 ^ 117 ∧
      (2 : ℚ) ^ 64 * v1Bad 545 (1633 / (Q ^ 4 : ℕ)) (2 ^ 64) < 1 / 2 ^ 181 := by
  rw [v1Collide, v1Bad, Params.v1Modulus_eq]
  constructor <;> norm_num

theorem v1RoundTerms :
    (2 : ℚ) ^ 64 * v1Collide 1 (2 ^ 64) < 1 / 2 ^ 126 ∧
      (2 : ℚ) ^ 64 * v1Bad 1 (((33 + 2 ^ 31 : ℕ) : ℚ) / (Q ^ 4 : ℕ)) (2 ^ 64) < 1 / 2 ^ 160 := by
  rw [v1Collide, v1Bad, Params.v1Modulus_eq]
  constructor <;> norm_num

theorem v1MidTerms :
    (2 : ℚ) ^ 64 * v1Collide 14 (2 ^ 64) < 1 / 2 ^ 123 ∧
      (2 : ℚ) ^ 64 * v1Bad 14 v1MidDensity (2 ^ 64) < 3 / 4 * (1 / 2 ^ 56) ∧
      1 / 2 ^ 57 < (2 : ℚ) ^ 64 * v1Bad 14 v1MidDensity (2 ^ 64) := by
  rw [v1Collide, v1Bad, v1MidDensity, Params.v1Modulus_eq]
  refine ⟨?_, ?_, ?_⟩ <;> norm_num

theorem v1FinalTerm :
    (2 : ℚ) ^ 64 * v1Bad 1 (2 / (Q ^ 4 : ℕ)) (2 ^ 64) < 1 / 2 ^ 190 := by
  rw [v1Bad, Params.v1Modulus_eq]
  norm_num

/-! ## The queries the bound tolerates -/

theorem v1CountRate_lt : v1CountRate (2 ^ 80) < 1 / 2 ^ 120 := by
  simp only [v1CountRate, v1TreeRate, v1SpongeRate, v1Collide, v1Bad, v1MidDensity]
  rw [Params.v1Modulus_eq]
  norm_num

/-- **120 bits of work over advantage.** Up to `2^80` queries the counting side's error is at
most `N · 2^-120`. -/
theorem v1CountError_le_work {N : ℕ} (hN : N ≤ 2 ^ 80) : v1CountError N ≤ N * (1 / 2 ^ 120) :=
  (v1CountError_le hN (by norm_num)).trans
    (mul_le_mul_of_nonneg_left v1CountRate_lt.le (Nat.cast_nonneg _))

theorem v1CountError_tolerates :
    v1CountError (2 ^ 56) < 1 / 2 ^ 64 ∧ v1CountError (2 ^ 64) < 1 / 2 ^ 56 ∧
      v1CountError (2 ^ 80) < 1 / 2 ^ 40 := by
  refine ⟨(v1CountError_le le_rfl (by norm_num)).trans_lt ?_,
    (v1CountError_le le_rfl (by norm_num)).trans_lt ?_,
    (v1CountError_le le_rfl (by norm_num)).trans_lt ?_⟩ <;>
  · simp only [v1CountRate, v1TreeRate, v1SpongeRate, v1Collide, v1Bad, v1MidDensity]
    rw [Params.v1Modulus_eq]
    norm_num

/-- The mid squeeze alone is `N` times its density, less one list. -/
theorem v1CountError_ge (N : ℕ) : N * (v1MidDensity - 1 / (Q : ℚ) ^ 164) ≤ v1CountError N := by
  have hq := v1Modulus_pos
  have hqn := (Fact.out : Nat.Prime Q).pos
  have hmid := mul_div_le_walkError (Q ^ 12) (Q ^ 4) N 14 (v1MidBound * Q ^ 4) (by norm_num)
    (Nat.pow_pos hqn) (Nat.pow_pos hqn)
  have hfloor : v1MidDensity * (Q : ℚ) ^ 164 < v1MidBound + 1 := Nat.lt_floor_add_one _
  have hshare : v1MidDensity - 1 / (Q : ℚ) ^ 164 ≤
      ((v1MidBound * Q ^ 4 : ℕ) : ℚ) / ((Q ^ 12 : ℕ) : ℚ) ^ 14 := by
    have h164 : (0 : ℚ) < (Q : ℚ) ^ 164 := pow_pos hq 164
    have heq : ((v1MidBound * Q ^ 4 : ℕ) : ℚ) / ((Q ^ 12 : ℕ) : ℚ) ^ 14 =
        (v1MidBound : ℚ) / (Q : ℚ) ^ 164 := by
      push_cast
      rw [div_eq_div_iff (by positivity) (by positivity)]
      ring
    rw [heq, le_div_iff₀ h164, sub_mul, one_div, inv_mul_cancel₀ h164.ne']
    linarith
  have htree : 0 ≤ treeError 5 3 3 (Q ^ 4) (Q ^ 4) N := by
    unfold treeError
    positivity
  have hsponge : 0 ≤ spongeError 5 0 (Q ^ 12) (Q ^ 4) N := by
    unfold spongeError
    positivity
  have hwalk : ∀ b βb, 0 ≤ walkError (Q ^ 12) (Q ^ 4) N b βb := fun b βb =>
    mul_nonneg (Nat.cast_nonneg _) (MultiBlock.walkRate_nonneg _ _ _ _ _ _)
  have hN := mul_le_mul_of_nonneg_left hshare (Nat.cast_nonneg N)
  have key : ∀ a b c d e f : ℚ, 0 ≤ a → 0 ≤ b → 0 ≤ c → 0 ≤ d → 0 ≤ f →
      e ≤ a + b + c + d + e + f := by
    intros
    linarith
  exact (hN.trans hmid).trans
    (key _ _ _ _ _ _ htree hsponge (hwalk _ _) (hwalk _ _) (hwalk _ _))

/-- One more doubling of the queries passes each threshold of `v1CountError_tolerates`. -/
theorem v1CountError_exceeds :
    1 / 2 ^ 64 < v1CountError (2 ^ 57) ∧ 1 / 2 ^ 56 < v1CountError (2 ^ 65) ∧
      1 / 2 ^ 40 < v1CountError (2 ^ 81) := by
  refine ⟨lt_of_lt_of_le ?_ (v1CountError_ge _), lt_of_lt_of_le ?_ (v1CountError_ge _),
    lt_of_lt_of_le ?_ (v1CountError_ge _)⟩ <;>
  · rw [v1MidDensity, Params.v1Modulus_eq]
    norm_num

#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_code
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_freshLeaves
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_accLeaves
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_fresh
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_acc
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_headSize
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_midSize
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_width
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_blocks
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_val
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.card_v1Field
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.card_v1Rate
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.card_v1Capacity
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.card_v1Block
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.card_v1Challenge
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_room
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_headBound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_roundBound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_midBound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_verifyCalls
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_verify_queryBound
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1VerifyCalls_rank
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1MidDensity_nonneg
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_midBound_eq
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1HeadDensity
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1RoundDensity
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1MidDensity_bounds
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1FinalDensity
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Compiled_countError
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1Modulus_pos
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1WalkError_le
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1CountError_le
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1TreeTerm
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1SpongeTerm
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1HeadTerms
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1RoundTerms
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1MidTerms
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1FinalTerm
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1CountRate_lt
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1CountError_le_work
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1CountError_tolerates
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1CountError_ge
#audit_axioms ProtogaLattice.Tests.AccumulationCompiledV1.v1CountError_exceeds

end ProtogaLattice.Tests.AccumulationCompiledV1
