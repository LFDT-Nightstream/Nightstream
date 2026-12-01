import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinShape
import NightstreamFPrime.Spec.Compression.Akita.Replay.Skeleton30

/-! The schedule facts of the links of a row of `key30.aks` as theorems for each script of
`layout30` (Akita revision `d50f700`, `fold/suffix.rs`; ePrint 2026/1983, revision of 2026-11-23,
Section 9 with (136); `Replay/JoinShape.lean`, `Replay/Link30.lean`, `Replay/Link30Root.lean`).

- `LinkFrame` and `OffFrame`: the indices and the frames of the absorbs of a packing link from the
  level `level` to the level `level + 1`, and of the link from the offloaded root to the two
  groups of level 1: the hypotheses of `key30_packLink_before` and `key30_offLink_before`.
- `rootShapeOn`, `offShapeOn`, `linkShapeOn`, `tensorShapeOn`: the facts of `RootFrame`,
  `OffFrame`, `LinkFrame` and `TensorFrame` on the skeleton of a layout, as Bools.
  `rootFrame_on`, `offFrame_on`, `linkFrame_on`, `tensorFrame_on`: each script with this skeleton
  has the frame.
- `frame30₀` to `frame30₇`: the Bool of the link into each level 0 to 6 of `layout30 r` and into
  the terminal, with the index of the `fused.end` of the level. Each is one closed computation of
  the kernel for each row.
- `Frames30`, `script30_frames`, `verifyProof_frames30`: the frames of each script of
  `layout30 r`. `fusedIndex30_values`: the `fused.end` of the levels 0 to 6 are at 276, 527, 747,
  949, 1204, 1509 and 1812. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Frames

/-- The schedule facts of a packing link (`key30_packLink_before`) from the `fused.end` of the
level `level` at `c` to the `fused.end` of the level `level + 1` at `c'`: the absorbs of `point.0`
at `p` and of `openings` at `o`, and the frames of their keys. -/
structure LinkFrame (ops : Array Op) (level c p o c' : ℕ) : Prop where
  pointAt : ops[p]? = some (.absorb ⟨level + 1, "point.0", none⟩
    (.recorded [⟨level, "fused.point", none⟩]))
  openingsAt : ops[o]? = some (.absorb ⟨level + 1, "openings", none⟩
    (.recorded [⟨level, "witness_evaluation", none⟩]))
  pointBefore : c ≤ p
  openingsBefore : c ≤ o
  pointAfter : p + 1 ≤ c'
  openingsAfter : o + 1 ≤ c'
  pointHeld : frees ((ops.zipIdx.toList.take p).drop c) [⟨level, "fused.point", none⟩] [] = true
  openingsHeld : frees ((ops.zipIdx.toList.take o).drop c)
    [⟨level, "witness_evaluation", none⟩] [] = true
  pointFresh : frees (ops.zipIdx.toList.take p) [⟨level + 1, "point.0", none⟩] [] = true
  openingsFresh : frees (ops.zipIdx.toList.take o) [⟨level + 1, "openings", none⟩] [] = true
  pointKept : frees ((ops.zipIdx.toList.take c').drop (p + 1))
    [⟨level + 1, "point.0", none⟩] [] = true
  openingsKept : frees ((ops.zipIdx.toList.take c').drop (o + 1))
    [⟨level + 1, "openings", none⟩] [] = true

/-- The schedule facts of the link from the offloaded root to level 1 (`key30_offLink_before`,
Akita (136)), from the `fused.end` of the root at `c` to the `fused.end` of level 1 at `c'`: one
value `stage3.prefix_evaluation` and one value `witness_evaluation` before `c`, 2 weights
`row_coefficients` of level 1 before `c'`, the absorbs of `point.0` at `p₀`, of `point.1` at `p₁`
and of `openings` at `o`, and the frames of their keys. -/
structure OffFrame (ops : Array Op) (c p₀ p₁ o c' : ℕ) : Prop where
  prefixOne : extsCount ⟨0, "stage3.prefix_evaluation", none⟩ (ops.zipIdx.toList.take c) = some 1
  valueOne : extsCount ⟨0, "witness_evaluation", none⟩ (ops.zipIdx.toList.take c) = some 1
  weights : drawnCount ⟨1, "row_coefficients", none⟩ (ops.zipIdx.toList.take c') = some 2
  setupAt : ops[p₀]? = some (.absorb ⟨1, "point.0", none⟩
    (.recorded [⟨0, "stage3.point", none⟩]))
  pointAt : ops[p₁]? = some (.absorb ⟨1, "point.1", none⟩
    (.recorded [⟨0, "fused.point", none⟩]))
  openingsAt : ops[o]? = some (.absorb ⟨1, "openings", none⟩
    (.recorded [⟨0, "stage3.prefix_evaluation", none⟩, ⟨0, "witness_evaluation", none⟩]))
  setupBefore : c ≤ p₀
  pointBefore : c ≤ p₁
  openingsBefore : c ≤ o
  setupAfter : p₀ + 1 ≤ c'
  pointAfter : p₁ + 1 ≤ c'
  openingsAfter : o + 1 ≤ c'
  setupHeld : frees ((ops.zipIdx.toList.take p₀).drop c) [⟨0, "stage3.point", none⟩] [] = true
  pointHeld : frees ((ops.zipIdx.toList.take p₁).drop c) [⟨0, "fused.point", none⟩] [] = true
  openingsHeld : frees ((ops.zipIdx.toList.take o).drop c)
    [⟨0, "stage3.prefix_evaluation", none⟩, ⟨0, "witness_evaluation", none⟩] [] = true
  setupFresh : frees (ops.zipIdx.toList.take p₀) [⟨1, "point.0", none⟩] [] = true
  pointFresh : frees (ops.zipIdx.toList.take p₁) [⟨1, "point.1", none⟩] [] = true
  openingsFresh : frees (ops.zipIdx.toList.take o) [⟨1, "openings", none⟩] [] = true
  setupKept : frees ((ops.zipIdx.toList.take c').drop (p₀ + 1)) [⟨1, "point.0", none⟩] [] = true
  pointKept : frees ((ops.zipIdx.toList.take c').drop (p₁ + 1)) [⟨1, "point.1", none⟩] [] = true
  openingsKept : frees ((ops.zipIdx.toList.take c').drop (o + 1)) [⟨1, "openings", none⟩] [] =
    true

/-- The facts of `RootFrame` on the skeleton of `L` with the `fused.end` of the root at `c`. -/
def rootShapeOn (L : Layout) (c : ℕ) : Bool :=
  drawnCount ⟨0, "row_coefficients", none⟩ ((skeleton L).zipIdx.take c) == some 3 &&
    ((List.finRange 3).all (fun g =>
      ((skeleton L)[3 + g.val]?).any (isAbsorbPoint ⟨0, s!"root.point.{g.val}", none⟩ g.val) &&
        (frees ((skeleton L).zipIdx.take (3 + g.val)) [⟨0, s!"root.point.{g.val}", none⟩] [] &&
          frees (((skeleton L).zipIdx.take c).drop (3 + g.val + 1))
            [⟨0, s!"root.point.{g.val}", none⟩] [])) &&
    (((skeleton L)[6]?).any (isAbsorbValues ⟨0, "openings", none⟩) &&
    (frees ((skeleton L).zipIdx.take 6) [⟨0, "openings", none⟩] [] &&
    (frees (((skeleton L).zipIdx.take c).drop (6 + 1)) [⟨0, "openings", none⟩] [] &&
    decide (6 + 1 ≤ c)))))

/-- The facts of `OffFrame` on the skeleton of `L`. -/
def offShapeOn (L : Layout) (c p₀ p₁ o c' : ℕ) : Bool :=
  extsCount ⟨0, "stage3.prefix_evaluation", none⟩ ((skeleton L).zipIdx.take c) == some 1 &&
    (extsCount ⟨0, "witness_evaluation", none⟩ ((skeleton L).zipIdx.take c) == some 1 &&
    (drawnCount ⟨1, "row_coefficients", none⟩ ((skeleton L).zipIdx.take c') == some 2 &&
    (((skeleton L)[p₀]?).any
      (isAbsorbRecorded ⟨1, "point.0", none⟩ [⟨0, "stage3.point", none⟩]) &&
    (((skeleton L)[p₁]?).any
      (isAbsorbRecorded ⟨1, "point.1", none⟩ [⟨0, "fused.point", none⟩]) &&
    (((skeleton L)[o]?).any (isAbsorbRecorded ⟨1, "openings", none⟩
      [⟨0, "stage3.prefix_evaluation", none⟩, ⟨0, "witness_evaluation", none⟩]) &&
    (decide (c ≤ p₀) && (decide (c ≤ p₁) && (decide (c ≤ o) &&
    (decide (p₀ + 1 ≤ c') && (decide (p₁ + 1 ≤ c') && (decide (o + 1 ≤ c') &&
    (frees (((skeleton L).zipIdx.take p₀).drop c) [⟨0, "stage3.point", none⟩] [] &&
    (frees (((skeleton L).zipIdx.take p₁).drop c) [⟨0, "fused.point", none⟩] [] &&
    (frees (((skeleton L).zipIdx.take o).drop c)
      [⟨0, "stage3.prefix_evaluation", none⟩, ⟨0, "witness_evaluation", none⟩] [] &&
    (frees ((skeleton L).zipIdx.take p₀) [⟨1, "point.0", none⟩] [] &&
    (frees ((skeleton L).zipIdx.take p₁) [⟨1, "point.1", none⟩] [] &&
    (frees ((skeleton L).zipIdx.take o) [⟨1, "openings", none⟩] [] &&
    (frees (((skeleton L).zipIdx.take c').drop (p₀ + 1)) [⟨1, "point.0", none⟩] [] &&
    (frees (((skeleton L).zipIdx.take c').drop (p₁ + 1)) [⟨1, "point.1", none⟩] [] &&
    frees (((skeleton L).zipIdx.take c').drop (o + 1)) [⟨1, "openings", none⟩] []
    )))))))))))))))))))

/-- The facts of `LinkFrame` on the skeleton of `L`. -/
def linkShapeOn (L : Layout) (level c p o c' : ℕ) : Bool :=
  ((skeleton L)[p]?).any
      (isAbsorbRecorded ⟨level + 1, "point.0", none⟩ [⟨level, "fused.point", none⟩]) &&
    (((skeleton L)[o]?).any
      (isAbsorbRecorded ⟨level + 1, "openings", none⟩ [⟨level, "witness_evaluation", none⟩]) &&
    (decide (c ≤ p) && (decide (c ≤ o) && (decide (p + 1 ≤ c') && (decide (o + 1 ≤ c') &&
    (frees (((skeleton L).zipIdx.take p).drop c) [⟨level, "fused.point", none⟩] [] &&
    (frees (((skeleton L).zipIdx.take o).drop c) [⟨level, "witness_evaluation", none⟩] [] &&
    (frees ((skeleton L).zipIdx.take p) [⟨level + 1, "point.0", none⟩] [] &&
    (frees ((skeleton L).zipIdx.take o) [⟨level + 1, "openings", none⟩] [] &&
    (frees (((skeleton L).zipIdx.take c').drop (p + 1)) [⟨level + 1, "point.0", none⟩] [] &&
    frees (((skeleton L).zipIdx.take c').drop (o + 1)) [⟨level + 1, "openings", none⟩] []
    ))))))))))

/-- The facts of `TensorFrame` on the skeleton of `L`. -/
def tensorShapeOn (L : Layout) (level n c t c' : ℕ) : Bool :=
  ((skeleton L)[t]?).any (isTensorEnd (level + 1) n) &&
    (roundsAt ((skeleton L).zipIdx.take t) ⟨level + 1, "tensor.sumcheck", none⟩ n 2 &&
    (decide (c ≤ t) && (decide (t ≤ c') &&
    (frees (((skeleton L).zipIdx.take t).drop c)
      [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] [] &&
    frees (((skeleton L).zipIdx.take c').drop t) (tensorKeys level)
      [⟨level + 1, "tensor.sumcheck", none⟩]))))

theorem tensorShapeOn_table {L : Layout} {t : OpTable} (table : OpTable.of (skeleton L) = t)
    (level n c e c' : ℕ) : tensorShapeOn L level n c e c' =
      (((skeleton L)[e]?).any (isTensorEnd (level + 1) n) &&
        (t.rounds e ⟨level + 1, "tensor.sumcheck", none⟩ n 2 &&
        (decide (c ≤ e) && (decide (e ≤ c') &&
        (t.frees c e [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] [] &&
        t.frees e c' (tensorKeys level) [⟨level + 1, "tensor.sumcheck", none⟩]))))) := by
  unfold tensorShapeOn
  rw [OpTable.roundsAt_table, OpTable.frees_table, OpTable.frees_table, table]

variable {L : Layout} {ops : Array Op}

theorem joined_extsCount (erased : ops.toList.map Op.erase = skeleton L) (c : ℕ) (key : Key)
    {n : ℕ} (shaped : extsCount key ((skeleton L).zipIdx.take c) = some n) :
    extsCount key (ops.zipIdx.toList.take c) = some n := by
  rw [← extsCount_erase, take_erase erased]
  exact shaped

/-- A script with the skeleton of `L` has `RootFrame` when the skeleton has `rootShapeOn`. -/
theorem rootFrame_on (erased : ops.toList.map Op.erase = skeleton L) {c : ℕ}
    (shaped : rootShapeOn L c = true) : RootFrame ops c := by
  unfold rootShapeOn at shaped
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_finRange, true_implies,
    decide_eq_true_eq] at shaped
  obtain ⟨weights, points, openings, fresh, kept, late⟩ := shaped
  refine ⟨joined_drawnCount erased _ _ weights, fun g => ?_, fun g => ?_, fun g => ?_,
    fun g => ?_, erased_absorb erased (erased_matched (fun _ h => isAbsorbValues_sound h) openings),
    joined_frees_take erased _ _ _ fresh, late, joined_frees erased _ _ _ _ kept⟩
  · exact erased_absorb erased (erased_matched (fun _ h => isAbsorbPoint_sound h) (points g).1)
  · exact joined_frees_take erased _ _ _ (points g).2.1
  · have small := g.isLt
    omega
  · exact joined_frees erased _ _ _ _ (points g).2.2

/-- A script with the skeleton of `L` has `OffFrame` when the skeleton has `offShapeOn`. -/
theorem offFrame_on (erased : ops.toList.map Op.erase = skeleton L) {c p₀ p₁ o c' : ℕ}
    (shaped : offShapeOn L c p₀ p₁ o c' = true) : OffFrame ops c p₀ p₁ o c' := by
  unfold offShapeOn at shaped
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at shaped
  obtain ⟨prefixOne, valueOne, weights, setupAt, pointAt, openingsAt, setupBefore, pointBefore,
    openingsBefore, setupAfter, pointAfter, openingsAfter, setupHeld, pointHeld, openingsHeld,
    setupFresh, pointFresh, openingsFresh, setupKept, pointKept, openingsKept⟩ := shaped
  exact ⟨joined_extsCount erased _ _ prefixOne, joined_extsCount erased _ _ valueOne,
    joined_drawnCount erased _ _ weights,
    erased_absorb erased (erased_matched (fun _ h => isAbsorbRecorded_sound h) setupAt),
    erased_absorb erased (erased_matched (fun _ h => isAbsorbRecorded_sound h) pointAt),
    erased_absorb erased (erased_matched (fun _ h => isAbsorbRecorded_sound h) openingsAt),
    setupBefore, pointBefore, openingsBefore, setupAfter, pointAfter, openingsAfter,
    joined_frees erased _ _ _ _ setupHeld, joined_frees erased _ _ _ _ pointHeld,
    joined_frees erased _ _ _ _ openingsHeld, joined_frees_take erased _ _ _ setupFresh,
    joined_frees_take erased _ _ _ pointFresh, joined_frees_take erased _ _ _ openingsFresh,
    joined_frees erased _ _ _ _ setupKept, joined_frees erased _ _ _ _ pointKept,
    joined_frees erased _ _ _ _ openingsKept⟩

/-- A script with the skeleton of `L` has `LinkFrame` when the skeleton has `linkShapeOn`. -/
theorem linkFrame_on (erased : ops.toList.map Op.erase = skeleton L) {level c p o c' : ℕ}
    (shaped : linkShapeOn L level c p o c' = true) : LinkFrame ops level c p o c' := by
  unfold linkShapeOn at shaped
  simp only [Bool.and_eq_true, decide_eq_true_eq] at shaped
  obtain ⟨pointAt, openingsAt, pointBefore, openingsBefore, pointAfter, openingsAfter, pointHeld,
    openingsHeld, pointFresh, openingsFresh, pointKept, openingsKept⟩ := shaped
  exact ⟨erased_absorb erased (erased_matched (fun _ h => isAbsorbRecorded_sound h) pointAt),
    erased_absorb erased (erased_matched (fun _ h => isAbsorbRecorded_sound h) openingsAt),
    pointBefore, openingsBefore, pointAfter, openingsAfter,
    joined_frees erased _ _ _ _ pointHeld, joined_frees erased _ _ _ _ openingsHeld,
    joined_frees_take erased _ _ _ pointFresh, joined_frees_take erased _ _ _ openingsFresh,
    joined_frees erased _ _ _ _ pointKept, joined_frees erased _ _ _ _ openingsKept⟩

/-- A script with the skeleton of `L` has `TensorFrame` when the skeleton has `tensorShapeOn`. -/
theorem tensorFrame_on (erased : ops.toList.map Op.erase = skeleton L) {level n c t c' : ℕ}
    (shaped : tensorShapeOn L level n c t c' = true) : TensorFrame ops level n c t c' := by
  unfold tensorShapeOn at shaped
  simp only [Bool.and_eq_true, decide_eq_true_eq] at shaped
  obtain ⟨found, rounds, before, after, held, kept⟩ := shaped
  have at_ := erased_check erased (erased_matched (fun _ h => isTensorEnd_sound h) found)
  simp only [Nat.add_sub_cancel] at at_
  exact ⟨at_, joined_roundsAt erased _ _ _ _ rounds, before, after,
    joined_frees erased _ _ _ _ held, joined_frees erased _ _ _ _ kept⟩

end Frames

section Skeleton

/-- The root link of `layout30 r`: `RootFrame` with the `fused.end` of the root at 276. -/
def frame30₀ (r : Key30.Row) : Bool :=
  rootShapeOn (layout30 r 0 0) 276 && fusedIndex (layout30 r 0 0) 0 == 276

/-- The link from the root to level 1 of `layout30 r`: `OffFrame` with the absorbs at 277, 278
and 279, and the `fused.end` of level 1 at 527. -/
def frame30₁ (r : Key30.Row) : Bool :=
  offShapeOn (layout30 r 0 0) 276 277 278 279 527 && fusedIndex (layout30 r 0 0) 1 == 527

/-- The link from level 1 to level 2 of `layout30 r`. -/
def frame30₂ (r : Key30.Row) : Bool :=
  linkShapeOn (layout30 r 0 0) 1 527 528 529 747 && fusedIndex (layout30 r 0 0) 2 == 747

/-- The link from level 2 to level 3 of `layout30 r`. -/
def frame30₃ (r : Key30.Row) : Bool :=
  linkShapeOn (layout30 r 0 0) 2 747 748 749 949 && fusedIndex (layout30 r 0 0) 3 == 949

/-- The tensor reduction of level 4 of `layout30 r` for the claim of level 3. -/
def frame30₄ (r : Key30.Row) : Bool :=
  tensorShapeOn (layout30 r 0 0) 3 18 949 1012 1204 && fusedIndex (layout30 r 0 0) 4 == 1204

/-- The tensor reduction of level 5 of `layout30 r` for the claim of level 4. -/
def frame30₅ (r : Key30.Row) : Bool :=
  tensorShapeOn (layout30 r 0 0) 4 17 1204 1264 1509 && fusedIndex (layout30 r 0 0) 5 == 1509

/-- The tensor reduction of level 6 of `layout30 r` for the claim of level 5. -/
def frame30₆ (r : Key30.Row) : Bool :=
  tensorShapeOn (layout30 r 0 0) 5 16 1509 1566 1812 && fusedIndex (layout30 r 0 0) 6 == 1812

/-- The tensor reduction of the terminal of `layout30 r` for the claim of level 6. -/
def frame30₇ (r : Key30.Row) : Bool :=
  tensorShapeOn (layout30 r 0 0) 6 16 1812 1869 1877

theorem frame30_w26_0 : frame30₀ Key30.w26 = true := by decide +kernel

theorem frame30_w26_1 : frame30₁ Key30.w26 = true := by decide +kernel

theorem frame30_w26_2 : frame30₂ Key30.w26 = true := by decide +kernel

theorem frame30_w26_3 : frame30₃ Key30.w26 = true := by decide +kernel

theorem frame30_w26_4 : frame30₄ Key30.w26 = true := by
  unfold frame30₄
  rw [tensorShapeOn_table table30_w26]
  decide +kernel

theorem frame30_w26_5 : frame30₅ Key30.w26 = true := by
  unfold frame30₅
  rw [tensorShapeOn_table table30_w26]
  decide +kernel

theorem frame30_w26_6 : frame30₆ Key30.w26 = true := by
  unfold frame30₆
  rw [tensorShapeOn_table table30_w26]
  decide +kernel

theorem frame30_w26_7 : frame30₇ Key30.w26 = true := by
  unfold frame30₇
  rw [tensorShapeOn_table table30_w26]
  decide +kernel

theorem frame30_w27_0 : frame30₀ Key30.w27 = true := by decide +kernel

theorem frame30_w27_1 : frame30₁ Key30.w27 = true := by decide +kernel

theorem frame30_w27_2 : frame30₂ Key30.w27 = true := by decide +kernel

theorem frame30_w27_3 : frame30₃ Key30.w27 = true := by decide +kernel

theorem frame30_w27_4 : frame30₄ Key30.w27 = true := by
  unfold frame30₄
  rw [tensorShapeOn_table table30_w27]
  decide +kernel

theorem frame30_w27_5 : frame30₅ Key30.w27 = true := by
  unfold frame30₅
  rw [tensorShapeOn_table table30_w27]
  decide +kernel

theorem frame30_w27_6 : frame30₆ Key30.w27 = true := by
  unfold frame30₆
  rw [tensorShapeOn_table table30_w27]
  decide +kernel

theorem frame30_w27_7 : frame30₇ Key30.w27 = true := by
  unfold frame30₇
  rw [tensorShapeOn_table table30_w27]
  decide +kernel

/-- The Bools `frame30₀` to `frame30₇` hold for each row of `key30.aks`. -/
theorem frame30_of {r : Key30.Row} (member : r ∈ Key30.rows) :
    frame30₀ r = true ∧ frame30₁ r = true ∧ frame30₂ r = true ∧ frame30₃ r = true ∧
      frame30₄ r = true ∧ frame30₅ r = true ∧ frame30₆ r = true ∧ frame30₇ r = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact ⟨frame30_w26_0, frame30_w26_1, frame30_w26_2, frame30_w26_3, frame30_w26_4,
      frame30_w26_5, frame30_w26_6, frame30_w26_7⟩
  · exact ⟨frame30_w27_0, frame30_w27_1, frame30_w27_2, frame30_w27_3, frame30_w27_4,
      frame30_w27_5, frame30_w27_6, frame30_w27_7⟩

end Skeleton

section Script

variable {r : Key30.Row} {ops : Array Op}

/-- The `fused.end` of the levels 0 to 6 of `layout30 r` are at 276, 527, 747, 949, 1204, 1509
and 1812. -/
theorem fusedIndex30_values (member : r ∈ Key30.rows) (zMax rice : ℕ) :
    fusedIndex (layout30 r zMax rice) 0 = 276 ∧ fusedIndex (layout30 r zMax rice) 1 = 527 ∧
      fusedIndex (layout30 r zMax rice) 2 = 747 ∧ fusedIndex (layout30 r zMax rice) 3 = 949 ∧
      fusedIndex (layout30 r zMax rice) 4 = 1204 ∧ fusedIndex (layout30 r zMax rice) 5 = 1509 ∧
      fusedIndex (layout30 r zMax rice) 6 = 1812 := by
  obtain ⟨f0, f1, f2, f3, f4, f5, f6, -⟩ := frame30_of member
  unfold frame30₀ at f0
  unfold frame30₁ at f1
  unfold frame30₂ at f2
  unfold frame30₃ at f3
  unfold frame30₄ at f4
  unfold frame30₅ at f5
  unfold frame30₆ at f6
  rw [Bool.and_eq_true, beq_iff_eq] at f0 f1 f2 f3 f4 f5 f6
  exact ⟨(fusedIndex30 r zMax rice 0).trans f0.2, (fusedIndex30 r zMax rice 1).trans f1.2,
    (fusedIndex30 r zMax rice 2).trans f2.2, (fusedIndex30 r zMax rice 3).trans f3.2,
    (fusedIndex30 r zMax rice 4).trans f4.2, (fusedIndex30 r zMax rice 5).trans f5.2,
    (fusedIndex30 r zMax rice 6).trans f6.2⟩

/-- The frames of the links of a script of `layout30 r` (Akita Section 9 with (136)): the root
link, the link from the offloaded root to the two groups of level 1, the packing links into the
levels 2 and 3, the tensor reduction of each level 4 to 6 and of the terminal at its `tensor.end`
(1012, 1264, 1566, 1869) for the claim of the level before it, and the terminal at the last
operation 1877. -/
structure Frames30 (r : Key30.Row) (ops : Array Op) : Prop where
  root : RootFrame ops 276
  off : OffFrame ops 276 277 278 279 527
  pack₂ : LinkFrame ops 1 527 528 529 747
  pack₃ : LinkFrame ops 2 747 748 749 949
  tensor₄ : TensorFrame ops 3 (Key30.level₃ r).tail 949 1012 1204
  tensor₅ : TensorFrame ops 4 Key30.level₄.tail 1204 1264 1509
  tensor₆ : TensorFrame ops 5 Key30.level₅.tail 1509 1566 1812
  tensorL : TensorFrame ops 6 Key30.level₆.tail 1812 1869 1877
  size : ops.size = 1878
  last : ops[1877]? = some (.terminal 7)

/-- Each script of `layout30 r` has the frames `Frames30`. -/
theorem script30_frames (member : r ∈ Key30.rows) {zMax rice : ℕ} {plan : Array Run}
    (scripted : script (layout30 r zMax rice) plan = .ok ops) : Frames30 r ops := by
  have erased : ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    rw [script_erase scripted, skeleton30]
  have size : ops.size = 1878 := by rw [size_skeleton erased, skeleton30_length member]
  obtain ⟨f0, f1, f2, f3, f4, f5, f6, f7⟩ := frame30_of member
  unfold frame30₀ at f0
  unfold frame30₁ at f1
  unfold frame30₂ at f2
  unfold frame30₃ at f3
  unfold frame30₄ at f4
  unfold frame30₅ at f5
  unfold frame30₆ at f6
  unfold frame30₇ at f7
  rw [Bool.and_eq_true] at f0 f1 f2 f3 f4 f5 f6
  have last := erased_last erased
  rw [size] at last
  exact ⟨rootFrame_on erased f0.1, offFrame_on erased f1.1, linkFrame_on erased f2.1,
    linkFrame_on erased f3.1, tensorFrame_on erased f4.1, tensorFrame_on erased f5.1,
    tensorFrame_on erased f6.1, tensorFrame_on erased f7, size, last⟩

/-- The frames of the links of an accepted proof of `layout30 r` on `pub.ops`. -/
theorem verifyProof_frames30 (member : r ∈ Key30.rows) {zMax rice : ℕ} {pub : Public}
    {proof : ByteArray} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) : Frames30 r pub.ops := by
  have scripted := verifyProof_scripted accepted
  rw [layout] at scripted
  exact script30_frames member scripted

end Script

end NightstreamFPrime.Spec.Compression.Akita.Replay
