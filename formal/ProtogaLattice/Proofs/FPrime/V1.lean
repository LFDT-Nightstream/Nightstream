import ProtogaLattice.Proofs.FPrime.Size
import ProtogaLattice.Implementation.FPrime.CCS
import ProtogaLattice.Proofs.Circuits.Assembly.ChainApp

/-!
# `F'` on the lane cube at v1

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, units H4 and H7b2 and sections 4
and 6, `paper/decisions/DR-033-superneo-configuration.md`, item 4, and
`paper/decisions/DR-018-recursive-verifier.md`, Phases 4d and 9b, as DR-027's
`Circuit.StackFPrimeV1`. v1's instance of `F'` on the lane cube in one slot
(`Implementation.FPrime.CCS`): DR-008's sponge, v1's parameter words at `κ = 17` and `m = 2^19`,
`ℓ₀ = 6`, `ℓ₁ = 19`, `s = 4`, `ℓ₂ = 3` at `binBits`, `t = 1`, `b = 2`, `L = 64 = 2^6` and `T = 128`,
on a state of 4, for every block and its spans, on a CCS of `2^25` rows and `2^{ℓz}` columns for
every `ℓz`. The lane layout is DR-033's span layout (`spanLayoutC`): `F'`'s columns before the
block's, each a field value on 41 lanes in balanced ternary digits, which hold every element of
v1's field, then the block's own columns by their spans, the lanes packed in column order 64 to a
ring element, and its words enter `pp`.

* `abs_centre_le_balReach41`: every element of v1's field fits 41 digits.
* `Block.FitsSpans`, `Block.fields`: a block fits spans when every own column on a `lane` span
  holds `−1`, `0` or `1` in every valid witness; `field` spans alone fit every block
  (`Block.fitsSpans_fields`). v1's reference layout is `fields`.
* `v1LaneBase h8 seed B spans`: the IVC at v1 with the decider key seeded by `seed`, the block `B`
  and its spans, for every `ℓz`.
* `laneFprimeOn_v1_sized`, `laneInSlot_width_v1`: `F'` takes 93,783 columns and 93,854 rows
  (`laneFPrime_v1_sized`); its inputs take 3,843, with one accumulator of 1,978 elements and a
  proof of 744.
* `v1LaneFirstRow`, `v1LaneFirstColumn`: a block's first row, 93,862, and its first own column,
  97,635.
* `V1LaneFits`: a block fits when its rows end within `2^25`, its own columns within `2^{ℓz}`, it
  has one span an own column, and `F'`'s columns and the spans take at most `2^19` elements, so at
  most 29,551,438 lanes for the spans (`v1LaneFits_iff_first`, `v1LaneFits_room`). The reference
  block fits from `2^17` columns (`laneFprimeOn_v1_fits`).
* `spanLayout_laneEncodes`: on a block that fits its spans, the layout encodes the prover's
  assignment of every step. `laneFprime_v1_sound`, `laneFprime_v1_encodes`: `F'` is sound for
  every block that fits, and `V1LaneFPrimeEncodes` holds for every block that fits and fits its
  spans.
* `laneFprime_v1_base`: the first step from any `z_0` with the reference block's own witness takes
  the augmented transition, and the prover's assignment of it satisfies the assembled CCS.
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_nonSquare_v1

/-- v1's guard `L = 2^6` is below `q − 1`, as `F'`'s range check of `e (i − 1)` needs. -/
theorem v1_hk : 2 ^ 6 + 1 < Q := by decide

/-- Every element of v1's field fits 41 balanced ternary digits: `|centre a| ≤ (3^41 − 1)/2`,
above `q/2`. -/
theorem abs_centre_le_balReach41 (a : Fin Q) : |centre a| ≤ balReach 3 1 41 := by
  have hr : balReach 3 1 41 = 18236498188585393201 := by
    simp only [balReach, Finset.sum_range_succ, Finset.sum_range_zero]
    norm_num
  have hQ : Params.v1Modulus = 18446744073709551557 := by norm_num [Params.v1Modulus]
  have ha := a.isLt
  rw [hr, abs_le]
  unfold centre
  split_ifs with h
  · constructor <;> omega
  · constructor <;> omega

/-- A block fits `spans`: in every valid witness, every own column on a `lane` span holds `−1`,
`0` or `1`, so its one digit holds it. -/
def Block.FitsSpans {q zw : ℕ} [NeZero q] (B : Block q zw) (spans : List Span) : Prop :=
  ∀ z ω, B.valid z ω → ∀ (j : ℕ) (hj : j < B.k), spans[j]? = some .lane →
    |centre (ω ⟨zw + j, by omega⟩)| ≤ 1

/-- A block's own columns all on `field` spans: v1's reference layout. -/
def Block.fields {q zw : ℕ} (B : Block q zw) : List Span :=
  List.replicate B.k .field

theorem Block.length_fields {q zw : ℕ} (B : Block q zw) : B.fields.length = B.k :=
  List.length_replicate

/-- Every block fits spans of `field`s alone. -/
theorem Block.fitsSpans_fields {q zw : ℕ} [NeZero q] (B : Block q zw) : B.FitsSpans B.fields := by
  intro _ _ _ j hj h
  simp [Block.fields, hj] at h

/-- A block's first own column in the assembly at v1, past the constant, the public columns,
`F'`'s inputs and its own columns (`v1_laneFirstColumn`): the span layout's `head`. -/
def v1LaneFirstColumn : ℕ :=
  97635

section Sizes

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

/-- The IVC at v1 on the lane cube, with the decider key seeded by `seed`, the block `B` and its
spans: DR-008's sponge, v1's parameter words at `κ = 17` and `m = 2^19`, `b = 2`, `L = 64`,
`T = 128`, the coefficient slots `binEquiv 6`, the readings' points `binBits` in `{0,1}^3`, the
state of 4, and the span layout from `v1LaneFirstColumn` on 41 digits a field value, with its words
in `pp`. Its CCS is the
shape's, on `2^25` rows and `2^{ℓz}` columns; `laneFprimeIVC` puts the assembled one in its
place. -/
def v1LaneBase (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1 where
  sponge := Duplex.v1
  params := Params.v1.words
  dk := ⟨seed, linkedCCS (2 ^ (6 + 19)) 4 [] (2 ^ ℓz), h8⟩
  lay := spanLayoutC ℓz (2 ^ 19) 64 41 v1LaneFirstColumn spans
  layWords := spanWords v1LaneFirstColumn spans
  b := 2
  L := 64
  T := 128
  idx := binEquiv 6
  bits := Protocols.binBits (by norm_num : 4 + 2 ≤ 2 ^ 3)
  zw := 4
  app := B

/-- `F'` at v1 reads no seed, no block and no spans. -/
theorem laneFprimeOn_v1_seed (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    laneFprimeOn (v1LaneBase h8 seed B spans) h8 6 v1_hk =
      laneFprimeOn (v1LaneBase h8 [] ⟨0, []⟩ []) h8 6 v1_hk :=
  rfl

/-- `F'` at v1: 93,783 columns and 93,854 rows, for every seed, block and spans
(`laneFPrime_v1_sized` on the shape). -/
theorem laneFprimeOn_v1_sized (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    (laneFprimeOn (v1LaneBase h8 seed B spans) h8 6 v1_hk).Sized 93783 93854 :=
  laneFPrime_v1_sized (laneFprimeShape (v1LaneBase h8 seed B spans) h8) v1_hk rfl rfl rfl _

set_option maxRecDepth 100000 in
/-- `F'`'s inputs at v1 take 3,843 columns: the public states, the key, `i`, `z_0`, `z_i` and
`z_{i+1}`, 25; the accumulator, 1,978; the fresh commitment and public state, 1,096; and the proof,
744. -/
theorem laneInSlot_width_v1 (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    (laneInSlot (laneFprimeShape (v1LaneBase h8 seed B spans) h8)).width = 3843 := by
  have hw : (laneFprimeShape (v1LaneBase h8 seed B spans) h8).dk.cs.w = 4 := rfl
  have hzw : (laneFprimeShape (v1LaneBase h8 seed B spans) h8).zw = 4 := rfl
  have hb : (laneFprimeShape (v1LaneBase h8 seed B spans) h8).b = 2 := rfl
  have hdeg : (laneFprimeShape (v1LaneBase h8 seed B spans) h8).dk.cs.degree = 7 := rfl
  simp only [laneInSlot, laneAccSlot, proofSlot, Slot.pair, Slot.vec, Slot.map, linSlot,
    rSlot, eSlot, hw, hzw, hb, hdeg]
  decide

/-- A block's first row in the assembly at v1, past the link rows and `F'`'s rows
(`v1_laneFirstRow`). -/
def v1LaneFirstRow : ℕ :=
  93862

/-- A block on a state of 4 fits v1 with its spans: its rows after the link rows and `F'`'s end
within `2^25`, its own columns after the constant, the public columns and `F'`'s within `2^{ℓz}`,
it has one span an own column, and `F'`'s columns with the spans take at most the key's `2^19`
elements. -/
def V1LaneFits (B : Block Q 4) (spans : List Span) : Prop :=
  4 + 4 + (laneFprimeRowsOf (v1LaneBase h8 [] ⟨0, []⟩ []) h8 6 v1_hk).length +
      B.rows.length ≤ 2 ^ (6 + 19) ∧
    1 + 4 + 4 + laneFprimeEnd (v1LaneBase h8 [] ⟨0, []⟩ []) h8 6 v1_hk + B.k ≤ 2 ^ ℓz ∧
    spans.length = B.k ∧ spanElements 64 41 v1LaneFirstColumn spans ≤ 2 ^ 19

/-- A block's first row in the assembly at v1: `v1LaneFirstRow`, for every seed, block and
spans. -/
theorem v1_laneFirstRow (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    4 + 4 + (laneFprimeRowsOf (v1LaneBase h8 seed B spans) h8 6 v1_hk).length =
      v1LaneFirstRow := by
  have hR := (laneFprimeOn_v1_sized h8 seed B spans).rows
    (laneInSlot (laneFprimeShape (v1LaneBase h8 seed B spans) h8)).width
  rw [laneFprimeRowsOf, hR, v1LaneFirstRow]

/-- A block's first own column in the assembly at v1: `v1LaneFirstColumn`, for every seed, block
and spans. -/
theorem v1_laneFirstColumn (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    1 + 4 + 4 + laneFprimeEnd (v1LaneBase h8 seed B spans) h8 6 v1_hk = v1LaneFirstColumn := by
  rw [laneFprimeEnd, (laneFprimeOn_v1_sized h8 seed B spans).next,
    laneInSlot_width_v1 h8 seed B spans, v1LaneFirstColumn]

/-- `V1LaneFits` is the fit `laneFprime_encodes` takes, for every seed, with the spans' fit. -/
theorem v1LaneFits_iff (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    V1LaneFits h8 B spans ↔
      4 + 4 + (laneFprimeRowsOf (v1LaneBase h8 seed B spans) h8 6 v1_hk).length +
          B.rows.length ≤ 2 ^ (6 + 19) ∧
        1 + 4 + 4 + laneFprimeEnd (v1LaneBase h8 seed B spans) h8 6 v1_hk + B.k ≤ 2 ^ ℓz ∧
        spans.length = B.k ∧ spanElements 64 41 v1LaneFirstColumn spans ≤ 2 ^ 19 :=
  Iff.rfl

/-- A block fits exactly when its rows from `v1LaneFirstRow` end within `2^25`, its own columns
from `v1LaneFirstColumn` within `2^{ℓz}`, it has one span an own column, and the span layout from
`v1LaneFirstColumn` on 41 digits takes at most `2^19` elements. -/
theorem v1LaneFits_iff_first (B : Block Q 4) (spans : List Span) :
    V1LaneFits h8 B spans ↔
      v1LaneFirstRow + B.rows.length ≤ 2 ^ (6 + 19) ∧ v1LaneFirstColumn + B.k ≤ 2 ^ ℓz ∧
        spans.length = B.k ∧ spanElements 64 41 v1LaneFirstColumn spans ≤ 2 ^ 19 := by
  rw [v1LaneFits_iff h8 [] B spans, v1_laneFirstRow h8, v1_laneFirstColumn h8]

/-- The room `F'` leaves a block at v1: at most 33,460,570 rows, `2^{ℓz} − 97,635` own columns,
33,437 at `2^17`, one span each, and 29,551,438 lanes for its spans, one a `lane` span and 41 a
`field` span: `F'`'s 97,634 columns take 4,002,994 of the `2^19` elements' `2^25`. -/
theorem v1LaneFits_room (B : Block Q 4) (spans : List Span) :
    V1LaneFits h8 B spans ↔ B.rows.length ≤ 33460570 ∧ 97635 + B.k ≤ 2 ^ ℓz ∧
      spans.length = B.k ∧ spans.count .lane + 41 * spans.count .field ≤ 29551438 := by
  rw [v1LaneFits_iff_first h8 B spans]
  simp only [v1LaneFirstRow, v1LaneFirstColumn, spanElements, spanLanes]
  constructor <;> rintro ⟨h1, h2, h3, h4⟩ <;> refine ⟨?_, h2, h3, ?_⟩ <;> norm_num at h1 h4 ⊢ <;>
    omega

/-- The reference block fits v1 from `2^17` columns on its `field` spans. -/
theorem laneFprimeOn_v1_fits (h17 : 17 ≤ ℓz) : V1LaneFits h8 chainApp.block chainApp.block.fields := by
  rw [v1LaneFits_room h8, chainApp_block_sized.1, chainApp_block_sized.2, Block.length_fields,
    chainApp_block_sized.1]
  refine ⟨by norm_num, le_trans (by norm_num) (Nat.pow_le_pow_right (by norm_num) h17), rfl, ?_⟩
  rw [Block.fields, chainApp_block_sized.1, List.count_replicate, List.count_replicate]
  decide

/-- On a block that fits and fits its spans, the span layout encodes the prover's assignment of
every step that takes the augmented transition: `F'`'s columns and the block's `field` spans
hold field values in 41 digits, a `lane` span's column holds `−1`, `0` or `1` in its one digit,
and every column past the block holds `0`. -/
theorem spanLayout_laneEncodes (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (hB : V1LaneFits h8 B spans) (hS : B.FitsSpans spans)
    (inp : Protocols.IVC.Input (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk).types)
    (out : Protocols.IVC.Output (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk).types)
    (htr : (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk).scheme.Transition inp out) :
    (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk).LaneEncodes
      ((laneFprimeLayout (v1LaneBase h8 seed B spans) h8 6 v1_hk).write inp out) := by
  obtain ⟨-, -, hlen, hel⟩ := (v1LaneFits_iff_first h8 B spans).mp hB
  have hend : laneFprimeEnd (v1LaneBase h8 seed B spans) h8 6 v1_hk = 97626 := by
    have := v1_laneFirstColumn h8 seed B spans
    unfold v1LaneFirstColumn at this
    omega
  have hval : ∀ c : Fin (2 ^ ℓz), 9 ≤ c.val →
      (laneFprimeLayout (v1LaneBase h8 seed B spans) h8 6 v1_hk).write inp out c =
        laneStepFill (v1LaneBase h8 seed B spans) h8 6 v1_hk inp out (c.val - 9) := by
    intro c hc
    show ccsOf _ c = _
    unfold ccsOf
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  have hk : (v1LaneBase h8 seed B spans).app.k = B.k := rfl
  have hpast : ∀ n, 97635 + B.k ≤ n →
      laneStepFill (v1LaneBase h8 seed B spans) h8 6 v1_hk inp out (n - 9) = 0 := by
    intro n hn
    have e1 : ¬ n - 9 < laneFprimeEnd (v1LaneBase h8 seed B spans) h8 6 v1_hk := by omega
    have e2 : ¬ n - 9 - laneFprimeEnd (v1LaneBase h8 seed B spans) h8 6 v1_hk <
        (v1LaneBase h8 seed B spans).app.k := by rw [hk]; omega
    unfold laneStepFill
    rw [ite_eq_right e1, dite_eq_right e2]
  have hown : ∀ j (hj : j < B.k),
      laneStepFill (v1LaneBase h8 seed B spans) h8 6 v1_hk inp out (97635 + j - 9) =
        inp.witness ⟨4 + j, by show 4 + j < 4 + B.k; omega⟩ := by
    intro j hj
    have e : 97635 + j - 9 - laneFprimeEnd (v1LaneBase h8 seed B spans) h8 6 v1_hk = j := by
      omega
    have e1 : ¬ 97635 + j - 9 < laneFprimeEnd (v1LaneBase h8 seed B spans) h8 6 v1_hk := by omega
    have e2 : 97635 + j - 9 - laneFprimeEnd (v1LaneBase h8 seed B spans) h8 6 v1_hk <
        (v1LaneBase h8 seed B spans).app.k := by rw [hk, e]; exact hj
    unfold laneStepFill
    rw [ite_eq_right e1, dite_eq_left e2]
    simp only [e]
    rfl
  have hlay : (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk).lay =
      spanLayoutC ℓz (2 ^ 19) 64 41 v1LaneFirstColumn spans := rfl
  unfold LaneIVC.LaneEncodes
  rw [hlay]
  refine ⟨fun c hc hp => ?_, fun c hw => ?_⟩
  · by_cases hw : 1 ≤ (spanLayoutC ℓz (2 ^ 19) 64 41 v1LaneFirstColumn spans).span.width c
    · exact Or.inl hw
    right
    have hp' : decide (0 < (binEquiv ℓz c : ℕ) ∧ (binEquiv ℓz c : ℕ) ≤ 4 + 4) = false := hp
    have h0 : (binEquiv ℓz c : ℕ) ≠ 0 := fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)
    simp only [decide_eq_false_iff_not, not_and, not_le] at hp'
    have h9 : 9 ≤ (binEquiv ℓz c : ℕ) := by have := hp' (by omega); omega
    have hn : 97635 + B.k ≤ binEquiv ℓz c := by
      by_contra hlt
      exact hw (spanLayoutC_width_pos hc (by norm_num)
        (by rw [hlen]; unfold v1LaneFirstColumn; omega) hel)
    rw [hval _ h9, hpast _ hn]
  · rcases spanLayoutC_width hw with h41 | ⟨hh, hs, h1⟩
    · rw [h41]
      exact abs_centre_le_balReach41 _
    · rw [h1]
      unfold v1LaneFirstColumn at hh hs
      have hj : (binEquiv ℓz c : ℕ) - 97635 < B.k := by
        rw [← hlen]
        exact (List.getElem?_eq_some_iff.mp hs).1
      rw [hval _ (by omega), show (binEquiv ℓz c : ℕ) - 9 =
        97635 + ((binEquiv ℓz c : ℕ) - 97635) - 9 by omega, hown _ hj]
      have hb1 : balReach 3 1 1 = 1 := by simp [balReach]
      rw [hb1]
      exact hS inp.zi inp.witness htr.1 _ hj hs

/-- `F'` is sound at v1 for every seed and every block that fits, on any spans. -/
theorem laneFprime_v1_sound (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (hB : V1LaneFits h8 B spans) :
    (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk).FPrimeSound
      (laneFprimeLayout (v1LaneBase h8 seed B spans) h8 6 v1_hk) :=
  laneFprime_sound (v1LaneBase h8 seed B spans) h8 6 v1_hk rfl (by norm_num) (by norm_num)
    le_rfl (show 64 = 2 ^ 6 by norm_num) ((v1LaneFits_iff h8 seed B spans).mp hB).1

/-- DR-030's target for `F'` on the lane cube at v1: state width `4`, and `F'` sound and complete
for its layout, for every seed and every block that fits and fits its spans. -/
theorem laneFprime_v1_encodes (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (hB : V1LaneFits h8 B spans) (hS : B.FitsSpans spans) :
    V1LaneFPrimeEncodes (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk)
      (laneFprimeLayout (v1LaneBase h8 seed B spans) h8 6 v1_hk) :=
  laneFprime_encodes (v1LaneBase h8 seed B spans) h8 6 v1_hk rfl (by norm_num) (by norm_num)
    le_rfl (show 64 = 2 ^ 6 by norm_num) ((v1LaneFits_iff h8 seed B spans).mp hB).1
    ((v1LaneFits_iff h8 seed B spans).mp hB).2.1
    (spanLayout_laneEncodes h8 seed B spans hB hS)

/-- The first step from `z_0`: `i = 0` with the zero key, the start accumulator and the zero fresh
instance, the reference block's own witness at `z_0` and the zero proof, which the base case does
not read, on v1's reference layout. -/
def v1LaneBaseInput (seed : List UInt8) (z0 : Fin 4 → Fin Q) :
    Protocols.IVC.Input
      (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).types :=
  ⟨fun _ => 0, 0, z0, z0, laneInitAcc, (fun _ => 0, fun _ => 0), chainApp.witness z0,
    (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).zeroProof⟩

/-- Its output: `z_1 = chainF z_0`, `U_1` the start accumulator, and `x = h_1`. -/
def v1LaneBaseOutput (seed : List UInt8) (z0 : Fin 4 → Fin Q) :
    Protocols.IVC.Output
      (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).types :=
  ⟨chainF z0, laneInitAcc,
    (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).stateHash
      ⟨fun _ => 0, 1, z0, chainF z0, laneInitAcc⟩⟩

/-- Non-vacuity from `2^17` columns: the first step from any `z_0` with the reference block on its
`field` spans takes the augmented transition, and the prover's assignment of it satisfies the
assembled CCS. -/
theorem laneFprime_v1_base (h17 : 17 ≤ ℓz) (seed : List UInt8) (z0 : Fin 4 → Fin Q) :
    (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).scheme.Transition
        (v1LaneBaseInput h8 seed z0) (v1LaneBaseOutput h8 seed z0) ∧
      (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).dk.cs.satC
        ((laneFprimeLayout (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).write
          (v1LaneBaseInput h8 seed z0) (v1LaneBaseOutput h8 seed z0)) = true := by
  have hw := chainApp.block_complete z0
  have htr := LaneIVC.transition_base
    (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk)
    (fun _ => 0) z0 laneInitAcc (fun _ => 0, fun _ => 0) (chainApp.witness z0)
    (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).zeroProof
    hw.1
  have hF :
      (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).F z0
        (chainApp.witness z0) = chainF z0 := hw.2
  rw [hF] at htr
  exact ⟨htr, ((laneFprime_v1_encodes h8 seed chainApp.block chainApp.block.fields
    (laneFprimeOn_v1_fits h8 h17) chainApp.block.fitsSpans_fields).2.2 _ _ htr
    (by norm_num [v1LaneBaseInput, Params.v1Modulus])).2.1⟩

end Sizes

end ProtogaLattice.Exec.Circuit
