import NightstreamFPrime.Spec.Compression.Akita.Replay.Draws30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Script30

/-! The draws of each stage of the opening of the two rows of `key30.aks` (Akita revision `d50f700`;
ePrint 2026/1983, revision of 2026-11-23, Section 8.2 `[KECCAK]`, (136) and (146);
`Replay/Draws30.lean`, `Replay/Script30.lean`).

- `foldStages30`: the fold stages, one for each level 0 to 6 and one for the terminal.
- `drawChecks30 r k`: the check `Stages.drawFits` of the stage `k`, the stage has no field draw
  exactly when it is in `foldStages30`, and a field draw has at most 28 values. `drawsPass` is the
  check of each stage in one pass over the operations (`Replay/OpStages.lean`), and
  `drawsPass30_w26` and `drawsPass30_w27` are the kernel computations. `draw30_w26_0` to `draw30_w27_7` are its parts,
  one for the stages of each level. `drawFits30_of`, `fieldDraw30_none_iff`, `fieldDraw30_count` are
  the parts of these.
- `rootGroup30`, `levelGroup30`, `key30Group`: the fold groups of the root, of the level 1 and of
  each level 2 to 6 and the terminal.
- `namedFits30 r`: the closed facts of the weights draws (stages 0 and 86) and of the fold draws:
  the groups of each fold stage, the bytes of the squeezes before each group of the stages 1 and
  87, and the place of each draw before the `fused.end` of its level.
  `weights30_root`, `weights30_level1`, `foldDraw30_root`, `foldDraw30_level1`,
  `foldDraw30_level`, `drawEvents30_root`, `drawEvents30_level1`, `drawCount30_fold`,
  `folds30_before`, `weights30_before` are its parts.
- `challenge30_answer`, `squeeze30_answer`, `challenge30_recorded`, `squeeze30_drawn`: the
  readings of `Replay/Draws30.lean` for `stageTable30 r`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Stages

/-- The fold stages of the opening of a row of `key30.aks`: the stage of the level `j` for
`j < 7`, and then the stage of the terminal. -/
def foldStages30 : List ℕ := [1, 87, 166, 236, 319, 398, 492, 586]

/-- The check of the draws of the stage `k` of the skeleton of `layout30 r`: `Stages.drawFits`,
the stage has no field draw exactly when it is a fold stage, and a field draw has at most 28
values. -/
def drawChecks30 (r : Key30.Row) (k : ℕ) : Bool :=
  (stageTable30 r).drawFits k &&
    ((((stageTable30 r).fieldDraw k).isNone == foldStages30.contains k) &&
      match (stageTable30 r).fieldDraw k with
      | some (_, count) => decide (count ≤ 28)
      | none => true)

/-- The field draw at the first of the operations after the work of a stage. -/
def fieldAt (s : List (Op × ℕ)) : Option (Key × ℕ) :=
  s[0]?.bind fun x =>
    match x.1 with
    | .challenge key count => some (key, count)
    | _ => none

/-- The group `g` of the fold draw at the operations after the work of a stage with `d` draws. -/
def foldAt (s : List (Op × ℕ)) (d g : ℕ) : Option (ℕ × FoldGroup) :=
  s[g]?.bind fun x =>
    match x.1 with
    | .squeeze level group G => if group = g ∧ g < d then some (level, G) else none
    | _ => none

theorem Stages.fieldDraw_eq (T : Stages) (k : ℕ) :
    T.fieldDraw k = fieldAt (T.sk.drop (T.work k + 1)) := by
  unfold Stages.fieldDraw fieldAt
  rw [List.getElem?_drop, Nat.add_zero]
  rfl

theorem Stages.foldDraw_eq (T : Stages) (k g : ℕ) :
    T.foldDraw k g = foldAt (T.sk.drop (T.work k + 1)) (T.drawCount k) g := by
  unfold Stages.foldDraw foldAt
  rw [List.getElem?_drop]
  rfl

/-- The check of `drawChecks30` for the field draw of a stage with the work `w`. -/
def fieldPass (t : OpTable) (w : ℕ) : Option (Key × ℕ) → Bool
  | some (key, count) => decide (count ≠ 0) && ((OpTable.drawn (t.entries key 0 (w + 1))).isSome &&
      decide (count ≤ 28))
  | none => true

/-- The check of `drawChecks30` for the group `g` of a fold draw of a stage with the work `w` in the
script `l`. -/
def foldPass (l : List (Op × ℕ)) (w g : ℕ) : Option (ℕ × FoldGroup) → Bool
  | some (level, G) =>
      decide (G.messageBytes ≠ 0) && (squeezeOf level g (l.take (w + 1 + g))).isNone
  | none => true

/-- The check of `drawChecks30` at a stage with the work `w` on the operations `s` after the work,
for the script `l` with the table `t`; the stage is a fold stage when `fold` holds. -/
def drawPass (t : OpTable) (l : List (Op × ℕ)) (w : ℕ) (s : List (Op × ℕ)) (d : ℕ) (fold : Bool) :
    Bool :=
  decide (d ≠ 0) && (fieldPass t w (fieldAt s) &&
    (((fieldAt s).isSome || (List.range d).all fun g => (foldAt s d g).isSome) &&
      (((List.range d).all fun g => foldPass l w g (foldAt s d g)) &&
        (fieldAt s).isNone == fold)))

/-- The check of a stage in the pass gives the check of its draws. -/
theorem Stages.drawFits_of_pass {T : Stages} {k : ℕ} {fold : Bool}
    (pass : drawPass (.of (skeleton T.base)) T.sk (T.work k) (T.sk.drop (T.work k + 1))
      (T.drawCount k) fold = true) :
    T.drawFits k = true ∧ ((T.fieldDraw k).isNone == fold) = true ∧
      ∀ key count, T.fieldDraw k = some (key, count) → count ≤ 28 := by
  unfold drawPass at pass
  simp only [← Stages.fieldDraw_eq, ← Stages.foldDraw_eq, Bool.and_eq_true] at pass
  obtain ⟨some_, field, kind, folds, named⟩ := pass
  refine ⟨?_, named, fun key count found => ?_⟩
  · unfold Stages.drawFits
    rw [some_, Bool.true_and, Bool.and_eq_true]
    refine ⟨?_, ?_⟩
    · cases found : T.fieldDraw k with
      | none =>
          rw [found] at kind
          exact kind
      | some x =>
          obtain ⟨key, count⟩ := x
          rw [found] at field
          simp only [fieldPass, Bool.and_eq_true] at field
          simp only [OpTable.drawnCount_table, field.1, field.2.1, Bool.and_self]
    · rw [List.all_eq_true] at folds ⊢
      intro g inside
      have fits := folds g inside
      cases found : T.foldDraw k g with
      | none => rfl
      | some x =>
          rw [found] at fits
          exact fits
  · rw [found] at field
    simp only [fieldPass, Bool.and_eq_true, decide_eq_true_eq] at field
    exact field.2.2

/-- The check of each stage with the works of the table `t` in the script `l`, in one pass. -/
def drawsPass (t : OpTable) (l : List (Op × ℕ)) (n : ℕ) (folds : List ℕ) : Bool :=
  match t.works with
  | [] => false
  | w :: ws => Nat.beq (ws.length + 1) n && overStages (fun k w s _ =>
      drawPass t l w s (s.takeWhile fun x => isDraw x.1).length (folds.contains k)) 0 w
        (l.drop (w + 1)) ws

theorem Stages.drawsFit_of_pass {T : Stages} {t : OpTable} {n : ℕ} {folds : List ℕ}
    (table : OpTable.of (skeleton T.base) = t) (works : ∀ k, T.work k = t.works.getD k 0)
    (pass : drawsPass t T.sk n folds = true) {k : ℕ} (inside : k < n) :
    T.drawFits k = true ∧ ((T.fieldDraw k).isNone == folds.contains k) = true ∧
      ∀ key count, T.fieldDraw k = some (key, count) → count ≤ 28 := by
  unfold drawsPass at pass
  split at pass
  · cases pass
  · rename_i w ws list
    rw [Bool.and_eq_true, Nat.beq_eq] at pass
    obtain ⟨count, pass⟩ := pass
    have whole : t.works.drop 0 = w :: (ws ++ []) := by
      rw [List.append_nil, List.drop_zero]
      exact list
    have found := (overStages_sound whole pass (j := k) (Nat.zero_le k) (by omega)).1
    refine Stages.drawFits_of_pass ?_
    rw [table]
    unfold Stages.drawCount
    rw [works]
    exact found

theorem drawsPass30_w26 : drawsPass opTable26 (sk30 Key30.w26) 587 foldStages30 = true := by
  decide +kernel

theorem drawsPass30_w27 : drawsPass opTable27 (sk30 Key30.w27) 587 foldStages30 = true := by
  decide +kernel

theorem stageTable30_table {r : Key30.Row} {t : OpTable}
    (table : OpTable.of (skeleton (layout30 r 0 0)) = t) :
    OpTable.of (skeleton (stageTable30 r).base) = t := by
  dsimp only [stageTable30]
  exact table

theorem stageTable30_works {r : Key30.Row} {t : OpTable} (works : workIndices30 r = t.works)
    (k : ℕ) : (stageTable30 r).work k = t.works.getD k 0 := by
  dsimp only [stageTable30]
  rw [works]

/-- The check of the stages in one pass gives `drawChecks30`. -/
theorem drawChecks30_of_pass {r : Key30.Row} {t : OpTable}
    (table : OpTable.of (skeleton (layout30 r 0 0)) = t) (works : workIndices30 r = t.works)
    (pass : drawsPass t (sk30 r) 587 foldStages30 = true) {a n : ℕ} (le : a + n ≤ 587) :
    (List.range' a n).all (drawChecks30 r) = true := by
  refine List.all_eq_true.mpr fun k inside => ?_
  have below : k < 587 := Nat.lt_of_lt_of_le (List.mem_range'_1.mp inside).2 le
  have pass_ : drawsPass t (stageTable30 r).sk 587 foldStages30 = true := by
    dsimp only [Stages.sk, stageTable30]
    exact pass
  have facts := Stages.drawsFit_of_pass (stageTable30_table table) (stageTable30_works works) pass_
    below
  unfold drawChecks30
  rw [facts.1, facts.2.1, Bool.true_and, Bool.true_and]
  have small := facts.2.2
  revert small
  generalize (stageTable30 r).fieldDraw k = found
  intro small
  cases found with
  | none => rfl
  | some x => exact decide_eq_true (small x.1 x.2 rfl)

theorem draw30_w26_0 : (List.range' 0 86).all (drawChecks30 Key30.w26) = true :=
  drawChecks30_of_pass table30_w26 works30_w26 drawsPass30_w26 (by decide)

theorem draw30_w26_1 : (List.range' 86 80).all (drawChecks30 Key30.w26) = true :=
  drawChecks30_of_pass table30_w26 works30_w26 drawsPass30_w26 (by decide)

theorem draw30_w26_2 : (List.range' 166 70).all (drawChecks30 Key30.w26) = true :=
  drawChecks30_of_pass table30_w26 works30_w26 drawsPass30_w26 (by decide)

theorem draw30_w26_3 : (List.range' 236 64).all (drawChecks30 Key30.w26) = true :=
  drawChecks30_of_pass table30_w26 works30_w26 drawsPass30_w26 (by decide)

theorem draw30_w26_4 : (List.range' 300 80).all (drawChecks30 Key30.w26) = true :=
  drawChecks30_of_pass table30_w26 works30_w26 drawsPass30_w26 (by decide)

theorem draw30_w26_5 : (List.range' 380 95).all (drawChecks30 Key30.w26) = true :=
  drawChecks30_of_pass table30_w26 works30_w26 drawsPass30_w26 (by decide)

theorem draw30_w26_6 : (List.range' 475 94).all (drawChecks30 Key30.w26) = true :=
  drawChecks30_of_pass table30_w26 works30_w26 drawsPass30_w26 (by decide)

theorem draw30_w26_7 : (List.range' 569 18).all (drawChecks30 Key30.w26) = true :=
  drawChecks30_of_pass table30_w26 works30_w26 drawsPass30_w26 (by decide)

theorem draw30_w27_0 : (List.range' 0 86).all (drawChecks30 Key30.w27) = true :=
  drawChecks30_of_pass table30_w27 works30_w27 drawsPass30_w27 (by decide)

theorem draw30_w27_1 : (List.range' 86 80).all (drawChecks30 Key30.w27) = true :=
  drawChecks30_of_pass table30_w27 works30_w27 drawsPass30_w27 (by decide)

theorem draw30_w27_2 : (List.range' 166 70).all (drawChecks30 Key30.w27) = true :=
  drawChecks30_of_pass table30_w27 works30_w27 drawsPass30_w27 (by decide)

theorem draw30_w27_3 : (List.range' 236 64).all (drawChecks30 Key30.w27) = true :=
  drawChecks30_of_pass table30_w27 works30_w27 drawsPass30_w27 (by decide)

theorem draw30_w27_4 : (List.range' 300 80).all (drawChecks30 Key30.w27) = true :=
  drawChecks30_of_pass table30_w27 works30_w27 drawsPass30_w27 (by decide)

theorem draw30_w27_5 : (List.range' 380 95).all (drawChecks30 Key30.w27) = true :=
  drawChecks30_of_pass table30_w27 works30_w27 drawsPass30_w27 (by decide)

theorem draw30_w27_6 : (List.range' 475 94).all (drawChecks30 Key30.w27) = true :=
  drawChecks30_of_pass table30_w27 works30_w27 drawsPass30_w27 (by decide)

theorem draw30_w27_7 : (List.range' 569 18).all (drawChecks30 Key30.w27) = true :=
  drawChecks30_of_pass table30_w27 works30_w27 drawsPass30_w27 (by decide)

/-- Each stage of the skeleton of `layout30` for a row of `key30.aks` has `drawChecks30`. -/
theorem drawChecks30_of {r : Key30.Row} (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) :
    drawChecks30 r k = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact stages30_join draw30_w26_0 draw30_w26_1 draw30_w26_2 draw30_w26_3 draw30_w26_4
      draw30_w26_5 draw30_w26_6 draw30_w26_7 inside
  · exact stages30_join draw30_w27_0 draw30_w27_1 draw30_w27_2 draw30_w27_3 draw30_w27_4
      draw30_w27_5 draw30_w27_6 draw30_w27_7 inside

variable {r : Key30.Row}

/-- Each stage of the skeleton of `layout30` has the check of its draws. -/
theorem drawFits30_of (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) :
    (stageTable30 r).drawFits k = true :=
  (Bool.and_eq_true_iff.mp (drawChecks30_of member inside)).1

/-- A stage of the skeleton of `layout30` has no field draw exactly when it is a fold stage. -/
theorem fieldDraw30_none_iff (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) :
    (stageTable30 r).fieldDraw k = none ↔ k ∈ foldStages30 := by
  have kind := beq_iff_eq.mp (Bool.and_eq_true_iff.mp
    (Bool.and_eq_true_iff.mp (drawChecks30_of member inside)).2).1
  rw [← Option.isNone_iff_eq_none, kind, List.contains_iff_mem]

/-- The field draw of a stage of the skeleton of `layout30` has at most 28 values. -/
theorem fieldDraw30_count (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) {key : Key}
    {count : ℕ} (draw : (stageTable30 r).fieldDraw k = some (key, count)) : count ≤ 28 := by
  have fit := (Bool.and_eq_true_iff.mp
    (Bool.and_eq_true_iff.mp (drawChecks30_of member inside)).2).2
  rw [draw] at fit
  have small : decide (count ≤ 28) = true := fit
  exact of_decide_eq_true small

end Stages

section Named

/-- The fold group of the group `g` of the root of `layout30 r`. -/
abbrev rootGroup30 (r : Key30.Row) (g : Fin 3) : FoldGroup :=
  ⟨((Key30.root r).shape g).blocks, ((Key30.root r).shape g).innerDegree, 128, 31, 0, false⟩

/-- The fold group of the group `g` of the level 1 of `layout30 r`. -/
abbrev levelGroup30 (r : Key30.Row) (g : Fin 2) : FoldGroup :=
  ⟨((Key30.level₁ r).shape g).blocks, ((Key30.level₁ r).shape g).innerDegree, 128, 31, 0, false⟩

/-- The fold group of each level 2 to 6 of `layout30 r`, and of the terminal. -/
def key30Group (r : Key30.Row) : Fin 6 → FoldGroup :=
  ![⟨(Key30.level₂ r).shape.blocks, 128, 64, 31, 10, false⟩,
    ⟨(Key30.level₃ r).shape.blocks, 128, 64, 31, 10, false⟩,
    ⟨Key30.level₄.shape.blocks, 128, 128, 31, 0, false⟩,
    ⟨Key30.level₅.shape.blocks, 64, 64, 31, 11, true⟩,
    ⟨Key30.level₆.shape.blocks, 64, 64, 31, 11, true⟩,
    ⟨Key30.terminal.blocks, 64, 64, 31, 11, true⟩]

/-- The closed facts of the weights draws and of the fold draws of the skeleton of
`layout30 r`. -/
def namedFits30 (r : Key30.Row) : Prop :=
  ((stageTable30 r).fieldDraw 0 = some (⟨0, "row_coefficients", none⟩, 3) ∧
    (stageTable30 r).offset 0 = 0 ∧
    (stageTable30 r).fieldDraw 86 = some (⟨1, "row_coefficients", none⟩, 2) ∧
    (stageTable30 r).offset 86 = 0) ∧
  ((∀ g : Fin 3, (stageTable30 r).foldDraw 1 g = some (0, rootGroup30 r g)) ∧
    (∀ g : Fin 2, (stageTable30 r).foldDraw 87 g = some (1, levelGroup30 r g)) ∧
    ∀ j : Fin 6, (stageTable30 r).foldDraw (foldStages30.getD (j + 2) 0) 0 =
      some ((j : ℕ) + 2, key30Group r j)) ∧
  ((∀ g : Fin 3, (stageTable30 r).drawSizes 1 g =
      Sponge.before (fun i => (rootGroup30 r i).messageBytes) g) ∧
    ∀ g : Fin 2, (stageTable30 r).drawSizes 87 g =
      Sponge.before (fun i => (levelGroup30 r i).messageBytes) g) ∧
  ((∀ j : Fin 8, (stageTable30 r).drawCount (foldStages30.getD j 0) =
      [3, 2, 1, 1, 1, 1, 1, 1].getD j 0) ∧
    (∀ j : Fin 7, (stageTable30 r).work (foldStages30.getD j 0) + 1 +
      (stageTable30 r).drawCount (foldStages30.getD j 0) ≤ fusedIndex (layout30 r 0 0) j) ∧
    (stageTable30 r).work 0 + 1 + 1 ≤ fusedIndex (layout30 r 0 0) 0 ∧
    (stageTable30 r).work 86 + 1 + 1 ≤ fusedIndex (layout30 r 0 0) 1)

instance (r : Key30.Row) : Decidable (namedFits30 r) := by
  unfold namedFits30
  infer_instance

theorem named30_w26 : namedFits30 Key30.w26 := by decide +kernel

theorem named30_w27 : namedFits30 Key30.w27 := by decide +kernel

theorem named30_of {r : Key30.Row} (member : r ∈ Key30.rows) : namedFits30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact named30_w26
  · exact named30_w27

variable {r : Key30.Row}

/-- The stage 0 draws the three values of `row_coefficients` of the root, the first values of
this key. -/
theorem weights30_root (member : r ∈ Key30.rows) {k : ℕ} (stage : k = 0) :
    (stageTable30 r).fieldDraw k = some (⟨0, "row_coefficients", none⟩, 3) ∧
      (stageTable30 r).offset k = 0 := by
  subst stage
  exact ⟨(named30_of member).1.1, (named30_of member).1.2.1⟩

/-- The stage 86 draws the two values of `row_coefficients` of the level 1, the first values of
this key (Akita (136)). -/
theorem weights30_level1 (member : r ∈ Key30.rows) {k : ℕ} (stage : k = 86) :
    (stageTable30 r).fieldDraw k = some (⟨1, "row_coefficients", none⟩, 2) ∧
      (stageTable30 r).offset k = 0 := by
  subst stage
  exact ⟨(named30_of member).1.2.2.1, (named30_of member).1.2.2.2⟩

/-- The fold draw of the stage 1 has the three groups of the root. -/
theorem foldDraw30_root (member : r ∈ Key30.rows) {k : ℕ} (stage : k = 1) (g : Fin 3) :
    (stageTable30 r).foldDraw k g = some (0, rootGroup30 r g) := by
  subst stage
  exact (named30_of member).2.1.1 g

/-- The fold draw of the stage 87 has the two groups of the level 1. -/
theorem foldDraw30_level1 (member : r ∈ Key30.rows) {k : ℕ} (stage : k = 87) (g : Fin 2) :
    (stageTable30 r).foldDraw k g = some (1, levelGroup30 r g) := by
  subst stage
  exact (named30_of member).2.1.2.1 g

/-- The fold draw of the fold stage of each level 2 to 6 and of the terminal has one group. -/
theorem foldDraw30_level (member : r ∈ Key30.rows) (j : Fin 6) {k : ℕ}
    (stage : k = foldStages30.getD (j + 2) 0) :
    (stageTable30 r).foldDraw k 0 = some ((j : ℕ) + 2, key30Group r j) := by
  subst stage
  exact (named30_of member).2.1.2.2 j

/-- The squeezes before the group `g` of the fold draw of the root are the squeezes of the
sub-key of the draw `g` of a stage with the three messages of the root. -/
theorem drawEvents30_root (member : r ∈ Key30.rows) {k : ℕ} (stage : k = 1) (g : Fin 3) :
    (stageTable30 r).drawEvents k g =
      (Sponge.before (fun i => (rootGroup30 r i).messageBytes) g).map
        Duplex.Event.squeeze := by
  subst stage
  rw [Stages.drawEvents_sizes, (named30_of member).2.2.1.1 g]

/-- The squeezes before the group `g` of the fold draw of the level 1 are the squeezes of the
sub-key of the draw `g` of a stage with the two messages of the level 1. -/
theorem drawEvents30_level1 (member : r ∈ Key30.rows) {k : ℕ} (stage : k = 87) (g : Fin 2) :
    (stageTable30 r).drawEvents k g =
      (Sponge.before (fun i => (levelGroup30 r i).messageBytes) g).map Duplex.Event.squeeze := by
  subst stage
  rw [Stages.drawEvents_sizes, (named30_of member).2.2.1.2 g]

/-- The fold stage of the level `j` and of the terminal has 3, 2 and then one draw. -/
theorem drawCount30_fold (member : r ∈ Key30.rows) (j : Fin 8) {k : ℕ}
    (stage : k = foldStages30.getD j 0) :
    (stageTable30 r).drawCount k = [3, 2, 1, 1, 1, 1, 1, 1].getD j 0 := by
  subst stage
  exact (named30_of member).2.2.2.1 j

/-- The draws of the fold stage of each level 0 to 6 are before the `fused.end` of the level. -/
theorem folds30_before (member : r ∈ Key30.rows) (j : Fin 7) {k : ℕ}
    (stage : k = foldStages30.getD j 0) :
    (stageTable30 r).work k + 1 + (stageTable30 r).drawCount k ≤
      fusedIndex (layout30 r 0 0) j := by
  subst stage
  exact (named30_of member).2.2.2.2.1 j

/-- The weights draws of the stages 0 and 86 are before the `fused.end` of the root and of the
level 1. -/
theorem weights30_before (member : r ∈ Key30.rows) {k₀ k₁ : ℕ} (root : k₀ = 0) (level : k₁ = 86) :
    (stageTable30 r).work k₀ + 1 + 1 ≤ fusedIndex (layout30 r 0 0) 0 ∧
      (stageTable30 r).work k₁ + 1 + 1 ≤ fusedIndex (layout30 r 0 0) 1 := by
  subst root level
  exact (named30_of member).2.2.2.2.2

end Named

section Readings

variable {r : Key30.Row} {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- The field draw of the stage `k` of a script of `layout30` with an ideal sponge
(`Script.challenge_answer`). -/
theorem challenge30_answer (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub) {k : ℕ} (inside : k < 587) {key : Key} {count : ℕ}
    (draw : (stageTable30 r).fieldDraw k = some (key, count))
    (ran : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k + 1 + 1))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    ∃ values,
      decodePool (answer (.squeeze 8 :: (stageTable30 r).eventsAt pub proof messages k)
        (poolBytes (2 * count))) count = some values ∧
      recordedIn (stateBefore pub proof messages pub.ops
          ((stageTable30 r).stageIndex pub k + 1 + 1)) key =
        recordedIn (stateBefore pub proof messages pub.ops
          ((stageTable30 r).stageIndex pub k + 1)) key ++ values ∧
      (stateBefore pub proof messages pub.ops
          ((stageTable30 r).stageIndex pub k + 1 + 1)).derived.challenges =
        (stateBefore pub proof messages pub.ops
          ((stageTable30 r).stageIndex pub k + 1)).derived.challenges.push (key, values) :=
  (table30 r member).challenge_answer erased bits inside (drawFits30_of member inside) draw ran
    ideal

/-- The group `g` of the fold draw of the stage `k` of a script of `layout30` with an ideal
sponge (`Script.squeeze_answer`). -/
theorem squeeze30_answer (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub) {k g : ℕ} (inside : k < 587) {level : ℕ} {G : FoldGroup}
    (draw : (stageTable30 r).foldDraw k g = some (level, G))
    (ran : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k + 1 + g + 1))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    ∃ cs,
      foldChallenges G (answer ((stageTable30 r).drawEvents k g ++
        .squeeze 8 :: (stageTable30 r).eventsAt pub proof messages k) G.messageBytes) = some cs ∧
      (stateBefore pub proof messages pub.ops
          ((stageTable30 r).stageIndex pub k + 1 + g + 1)).derived.drawn =
        (stateBefore pub proof messages pub.ops
          ((stageTable30 r).stageIndex pub k + 1 + g)).derived.drawn.push (level, g, cs) :=
  (table30 r member).squeeze_answer erased bits inside (drawFits30_of member inside) draw ran
    ideal

/-- The values of the field draw of the stage `k` on each later state of a run of a script of
`layout30` with an ideal sponge (`Script.challenge_recorded`). -/
theorem challenge30_recorded (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub) {k : ℕ} (inside : k < 587) {key : Key} {count : ℕ}
    (draw : (stageTable30 r).fieldDraw k = some (key, count)) {c : ℕ}
    (later : (stageTable30 r).stageIndex pub k + 1 + 1 ≤ c)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    ∃ values,
      decodePool (answer (.squeeze 8 :: (stageTable30 r).eventsAt pub proof messages k)
        (poolBytes (2 * count))) count = some values ∧
      ((recordedIn (stateBefore pub proof messages pub.ops c) key).toList.drop
        ((stageTable30 r).offset k)).take count = values.toList :=
  (table30 r member).challenge_recorded erased bits inside (drawFits30_of member inside) draw
    later ran ideal

/-- The challenges of the group `g` of the fold draw of the stage `k` on each later state of a
run of a script of `layout30` with an ideal sponge (`Script.squeeze_drawn`). -/
theorem squeeze30_drawn (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub) {k g : ℕ} (inside : k < 587) {level : ℕ} {G : FoldGroup}
    (draw : (stageTable30 r).foldDraw k g = some (level, G)) {c : ℕ}
    (later : (stageTable30 r).stageIndex pub k + 1 + g + 1 ≤ c)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    foldChallenges G (answer ((stageTable30 r).drawEvents k g ++
        .squeeze 8 :: (stageTable30 r).eventsAt pub proof messages k) G.messageBytes) =
      some (drawnIn (stateBefore pub proof messages pub.ops c) level g) :=
  (table30 r member).squeeze_drawn erased bits inside (drawFits30_of member inside) draw later
    ran ideal

end Readings

end NightstreamFPrime.Spec.Compression.Akita.Replay
