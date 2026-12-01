import NightstreamFPrime.Spec.Compression.Akita.Replay.Maps30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Stage3
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDraws

/-! The causal path of each level of the opening of the two rows of `key30.aks`, with Stage 3 of the
root (Akita revision `d50f700`, `akita-verifier/src/stages/stage3.rs`; ePrint 2026/1983, revision of
2026-11-23, Section 9 with (134) and (135), Section 10.3; `Replay/CausalCells.lean`,
`Replay/CausalSegments.lean` and `Replay/StageDraws.lean` have the shared parts).

- `stage3At E s level n` is the path of Stage 3 from the recorded values of a state: the claim
  `σ`, the `n` rounds and the prefix evaluation. `stage3Draws`, `stage3Needs` are its draws and
  its needs: `draws_stage3At`, `stage3At_same`.
- `After` is the part of a path after the fused sum-check of a level: nothing, Stage 3, or the
  tensor reduction of the claim of the level. `after30 r ℓ` is this part for the level `ℓ` of
  `layout30 r`, from the layout: Stage 3 when the fold has one, and the tensor reduction when the
  next fold or the terminal has a trace.
- `pathAt30 E pub s r ℓ` is the path of the level `ℓ` from the recorded values of a state,
  `draws30 r ℓ` its draws (`draws_pathAt30`) and `needs30 r ℓ` its needs (`pathAt30_same`).
- `drawsChecked30 r ℓ` is the check of the draws of a level on the skeleton: the draw `j` is the
  draw of the stage `first30 ℓ + j`, at its position, before `last30 r ℓ`. `pathDraws30_w26_0` to
  `pathDraws30_w27_6` are the kernel computations, each one pass over the operations of the level
  (`pathsPass`, `drawsChecked30_of_pass`), and `draws30_checked` joins them.
- `draw30_value`: on a run with no stop of a script of `layout30` with an ideal sponge, the draw
  `j` of the level `ℓ` on the state before `last30 r ℓ` is `Draw.read` of the values that
  `decodePool` gives on the answer for the squeeze of the work of the stage `first30 ℓ + j`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Same draws draws_nil draws_draw draws_recv
  draws_append)

open Replayer

deriving instance DecidableEq for Draw

section Stage3

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

/-- The path of Stage 3 of the level `level` from the recorded values of `s`: the claim `σ`, the
`n` rounds and the prefix evaluation (Akita (134) and (135)). -/
noncomputable def stage3At (s : Replayer) (level n : ℕ) : List Move :=
  Move.recv ((firstIn s ⟨level, "stage3.setup_claim", none⟩).into : E) ::
    stage3Path E (firstIn s ⟨level, "stage3.setup_claim", none⟩)
      (roundsFrom s ⟨level, "stage3", none⟩ n)
      (firstIn s ⟨level, "stage3.prefix_evaluation", none⟩)

/-- The draws of Stage 3: the challenge of each round. -/
def stage3Draws (level n : ℕ) : List Draw := roundDraws ⟨level, "stage3", none⟩ n

/-- The needs of Stage 3, whose claim is after the draw `base`. -/
def stage3Needs (level n base : ℕ) : List Need :=
  .values base ⟨level, "stage3.setup_claim", none⟩ ::
    (roundNeeds base ⟨level, "stage3", none⟩ n ++
      [.values (base + n) ⟨level, "stage3.prefix_evaluation", none⟩])

theorem draws_stage3At (s : Replayer) (level n : ℕ) :
    draws (stage3At E s level n) = (stage3Draws level n).map (Draw.move E s) := by
  unfold stage3At stage3Path stage3Draws
  rw [draws_recv, draws_append, draws_plainPath, draws_recv, draws_nil, List.append_nil,
    roundsFrom_moves]

variable {j : ℕ} {s t : Replayer}

/-- Stage 3 of two states with its needs. -/
theorem stage3At_same {level n base : ℕ} (le : base ≤ j)
    (needs : ∀ x ∈ stage3Needs level n base, x.Holds j s t) :
    Same (j - base) (stage3At E s level n) (stage3At E t level n) := by
  unfold stage3Needs at needs
  obtain ⟨claim, needs⟩ := List.forall_mem_cons.mp needs
  obtain ⟨rounds, needs⟩ := List.forall_mem_append.mp needs
  obtain ⟨final, -⟩ := List.forall_mem_cons.mp needs
  unfold stage3At stage3Path
  rw [firstIn_congr (claim.of_values le).1]
  refine Same.recv _ ?_
  obtain ⟨close, full⟩ := roundsFrom_agree rounds (j - base) (by omega)
  refine plainPath_agree _ 1 _ (by rw [length_roundsFrom]; exact close) fun ge => ?_
  rw [length_roundsFrom] at ge
  rw [firstIn_congr (final.of_values (by omega)).1]
  exact ⟨full ge, Same.refl _ _⟩

end Stage3

/-- The part of the path of a level after its fused sum-check: nothing, Stage 3 with `n` rounds,
or the tensor reduction of the claim of the level with `ν` rounds. -/
inductive After where
  | none
  | stage3 (n : ℕ)
  | tensor (ν : ℕ)

namespace After

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

/-- The path of the part from the recorded values of `s`. -/
noncomputable def path (s : Replayer) (level : ℕ) : After → List Move
  | none => []
  | stage3 n => stage3At E s level n
  | tensor ν => tensorAt E s level ν

/-- The draws of the part. -/
def draws (level : ℕ) : After → List Draw
  | none => []
  | stage3 n => stage3Draws level n
  | tensor ν => tensorDraws level ν

/-- The needs of the part, with `base` draws before it. -/
def needs (level : ℕ) : After → ℕ → List Need
  | none => fun _ => []
  | stage3 n => stage3Needs level n
  | tensor ν => tensorNeeds level ν

theorem draws_path (s : Replayer) (level : ℕ) (a : After) :
    Extract.draws (a.path E s level) = (a.draws level).map (Draw.move E s) := by
  cases a with
  | none => rfl
  | stage3 n => exact draws_stage3At E s level n
  | tensor ν => exact draws_tensorAt E s level ν

theorem path_same {j : ℕ} {s t : Replayer} (level : ℕ) (a : After) {base : ℕ} (le : base ≤ j)
    (holds : ∀ x ∈ a.needs level base, x.Holds j s t) :
    Same (j - base) (a.path E s level) (a.path E t level) := by
  cases a with
  | none => exact Same.refl _ _
  | stage3 n => exact stage3At_same E le holds
  | tensor ν => exact tensorAt_same E le holds

end After

section Paths

/-- `ν` of the tensor reduction after the fold of the level `ℓ` of `layout30 r`: the next fold,
or the terminal, has a trace. -/
def tensorVars30 (r : Key30.Row) (ℓ : Fin 7) : Option ℕ :=
  if h : ℓ.val + 1 < 7 then (fold30 r ⟨ℓ.val + 1, h⟩).trace.map (·.1)
  else some (layout30 r 0 0).terminal.rounds

/-- The part of the path of the level `ℓ` of `layout30 r` after its fused sum-check: Stage 3 at a
fold with Stage 3, and the tensor reduction of its claim before a fold with a trace and before
the terminal. -/
def after30 (r : Key30.Row) (ℓ : Fin 7) : After :=
  match (fold30 r ℓ).stage3 with
  | some n => .stage3 n
  | none =>
      match tensorVars30 r ℓ with
      | some ν => .tensor ν
      | none => .none

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (pub : Public)

/-- The path of the level `ℓ` of a row of `key30.aks` from the recorded values of the state `s`:
the fold, and then Stage 3 or the tensor reduction of its claim. -/
noncomputable def pathAt30 (s : Replayer) (r : Key30.Row) (ℓ : Fin 7) : List Move :=
  pathAt E pub s ℓ (fold30 r ℓ) (fold30 r ℓ).euclidean (fold30 r ℓ).compressed (fold30 r ℓ).vars
    (fold30 r ℓ).batch ((productStages (fold30 r ℓ).logBasis).map (·.1)).zipIdx
    ((after30 r ℓ).path E s ℓ)

/-- The draws of `pathAt30`. -/
def draws30 (r : Key30.Row) (ℓ : Fin 7) : List Draw :=
  pathDraws ℓ (fold30 r ℓ).euclidean (fold30 r ℓ).compressed (fold30 r ℓ).vars (fold30 r ℓ).batch
    ((productStages (fold30 r ℓ).logBasis).map (·.1)).zipIdx ((after30 r ℓ).draws ℓ)

/-- The needs of `pathAt30`. -/
def needs30 (r : Key30.Row) (ℓ : Fin 7) : List Need :=
  pathNeeds ℓ (fold30 r ℓ).euclidean (fold30 r ℓ).compressed (fold30 r ℓ).vars
    ((productStages (fold30 r ℓ).logBasis).map (·.1)).zipIdx ((after30 r ℓ).needs ℓ)

/-- The draws of `pathAt30 … ℓ` on a state are the draws `draws30 r ℓ` on its recorded values. -/
theorem draws_pathAt30 (s : Replayer) (r : Key30.Row) (ℓ : Fin 7) :
    draws (pathAt30 E pub s r ℓ) = (draws30 r ℓ).map (Draw.move E s) :=
  draws_pathAt E pub s _ _ _ _ _ _ _ (After.draws_path E s ℓ (after30 r ℓ))

/-- Two states with the needs `needs30 r ℓ` for the draw `j` have the same `pathAt30 … ℓ` before
its draw `j + 1`. -/
theorem pathAt30_same {j : ℕ} {s t : Replayer} (r : Key30.Row) (ℓ : Fin 7)
    (needs : ∀ x ∈ needs30 r ℓ, x.Holds j s t) :
    Same j (pathAt30 E pub s r ℓ) (pathAt30 E pub t r ℓ) :=
  pathAt_same E pub ℓ (fold30 r ℓ) _ _ _ _ _
    (fun _ le rest => After.path_same E ℓ (after30 r ℓ) le rest) needs

end Paths

section Checks

/-- The first stage after the fold stage of the level `ℓ`: the stage of its draw `0`. -/
def first30 (ℓ : Fin 7) : ℕ := foldStages30.getD ℓ 0 + 1

/-- The index of the last state of the level `ℓ`: the `fused.end` of the next level, and the
terminal for the last level. -/
def last30 (r : Key30.Row) (ℓ : Fin 7) : ℕ :=
  if ℓ.val + 1 < 7 then fusedIndex (layout30 r 0 0) (ℓ.val + 1)
  else (skeleton (layout30 r 0 0)).length - 1

/-- The check of each draw of the level `ℓ` on the skeleton of `layout30 r`: the draw `j` is the
draw of the stage `first30 ℓ + j`, a stage of the table, after `index` recorded values of its
key, and before the operation `last30 r ℓ`. -/
def drawsChecked30 (r : Key30.Row) (ℓ : Fin 7) : Bool :=
  (draws30 r ℓ).zipIdx.all fun x =>
    decide ((stageTable30 r).draw (first30 ℓ + x.2) = some x.1) &&
      decide ((stageTable30 r).offset (first30 ℓ + x.2) = x.1.index) &&
      decide ((stageTable30 r).work (first30 ℓ + x.2) + 1 + 1 ≤ last30 r ℓ) &&
      decide (first30 ℓ + x.2 < 587)

/-- The count of the draws of each level: 84, 78, 69, 82, 78, 93 and 93. -/
def drawCounts30 (r : Key30.Row) : List ℕ := (List.finRange 7).map fun ℓ => (draws30 r ℓ).length

/-- The count of the values before the field draw of a stage with the work `w`. -/
def offsetOf (t : OpTable) (w : ℕ) : Option (Key × ℕ) → ℕ
  | some (key, _) => (OpTable.drawn (t.entries key 0 (w + 1))).getD 0
  | none => 0

theorem Stages.offset_table (T : Stages) (k : ℕ) :
    T.offset k = offsetOf (.of (skeleton T.base)) (T.work k) (T.fieldDraw k) := by
  unfold Stages.offset offsetOf
  cases T.fieldDraw k with
  | none => rfl
  | some x => exact congrArg (·.getD 0) (OpTable.drawnCount_table _ _ _)

/-- The check of `drawsChecked30` for the draw `d` at a stage with the work `w` and the operations
`s` after it, for the last state before the operation `last`. -/
def pathPass (t : OpTable) (last : ℕ) (d : Draw) (w : ℕ) (s : List (Op × ℕ)) : Bool :=
  decide ((fieldAt s).map (fun x => if x.2 = 1 then Draw.one x.1 (offsetOf t w (fieldAt s))
      else .many x.1 x.2) = some d) &&
    (decide (offsetOf t w (fieldAt s) = d.index) && Nat.ble (w + 1 + 1) last)

theorem Stages.draw_of_pass {T : Stages} {last k : ℕ} {d : Draw}
    (pass : pathPass (.of (skeleton T.base)) last d (T.work k) (T.sk.drop (T.work k + 1)) = true) :
    T.draw k = some d ∧ T.offset k = d.index ∧ T.work k + 1 + 1 ≤ last := by
  unfold pathPass at pass
  rw [← Stages.fieldDraw_eq, ← Stages.offset_table, Bool.and_eq_true, Bool.and_eq_true,
    Nat.ble_eq] at pass
  exact ⟨of_decide_eq_true pass.1, of_decide_eq_true pass.2.1, pass.2.2⟩

/-- The check of the draws of a path from the stage `first`, with the works of the table `t` in the
script `l`, in one pass. -/
def pathsPass (t : OpTable) (l : List (Op × ℕ)) (draws : List Draw) (first last : ℕ) : Bool :=
  match t.works.drop first with
  | [] => false
  | w :: ws => Nat.ble draws.length (ws.length + 1) && overStages (fun k w s _ =>
      match draws[k - first]? with
      | some d => pathPass t last d w s
      | none => true) first w (l.drop (w + 1)) (ws.take (draws.length - 1))

theorem Stages.path_of_pass {T : Stages} {t : OpTable} {draws : List Draw} {first last : ℕ}
    (table : OpTable.of (skeleton T.base) = t) (works : ∀ k, T.work k = t.works.getD k 0)
    (pass : pathsPass t T.sk draws first last = true) {j : ℕ} {d : Draw}
    (at_ : draws[j]? = some d) :
    (T.draw (first + j) = some d ∧ T.offset (first + j) = d.index ∧
      T.work (first + j) + 1 + 1 ≤ last) ∧ first + j < t.works.length := by
  have short : j < draws.length := (List.getElem?_eq_some_iff.mp at_).1
  unfold pathsPass at pass
  split at pass
  · cases pass
  · rename_i w ws list
    rw [Bool.and_eq_true, Nat.ble_eq] at pass
    obtain ⟨count, pass⟩ := pass
    have whole : t.works.drop first = w :: (ws.take (draws.length - 1) ++
        ws.drop (draws.length - 1)) := by
      rw [List.take_append_drop]
      exact list
    have long : first + (ws.length + 1) = t.works.length := by
      have lengths := congrArg List.length list
      rw [List.length_drop, List.length_cons] at lengths
      omega
    have found := (overStages_sound whole pass (j := first + j) (Nat.le_add_right _ _) (by
      rw [List.length_take]
      omega)).1
    rw [Nat.add_sub_cancel_left, at_] at found
    refine ⟨Stages.draw_of_pass ?_, by omega⟩
    rw [table, works]
    exact found

/-- The check of the draws of a level in one pass gives `drawsChecked30`. -/
theorem drawsChecked30_of_pass {r : Key30.Row} {t : OpTable} {ℓ : Fin 7} {last : ℕ}
    (table : OpTable.of (skeleton (layout30 r 0 0)) = t) (works : workIndices30 r = t.works)
    (pass : (Nat.beq (last30 r ℓ) last && (Nat.beq t.works.length 587 &&
      pathsPass t (sk30 r) (draws30 r ℓ) (first30 ℓ) last)) = true) :
    drawsChecked30 r ℓ = true := by
  rw [Bool.and_eq_true, Bool.and_eq_true, Nat.beq_eq, Nat.beq_eq] at pass
  obtain ⟨end_, count, pass⟩ := pass
  have pass_ : pathsPass t (stageTable30 r).sk (draws30 r ℓ) (first30 ℓ) last = true := by
    dsimp only [Stages.sk, stageTable30]
    exact pass
  unfold drawsChecked30
  rw [List.all_eq_true]
  intro x inside
  have at_ : (draws30 r ℓ)[x.2]? = some x.1 := List.mem_zipIdx_iff_getElem?.mp inside
  have facts := Stages.path_of_pass (stageTable30_table table) (stageTable30_works works) pass_ at_
  rw [count] at facts
  rw [decide_eq_true facts.1.1, decide_eq_true facts.1.2.1, end_, decide_eq_true facts.1.2.2,
    decide_eq_true facts.2]
  rfl

theorem pathDraws30_w26_0 : drawsChecked30 Key30.w26 0 = true :=
  drawsChecked30_of_pass (last := 527) table30_w26 works30_w26 (by decide +kernel)

theorem pathDraws30_w26_1 : drawsChecked30 Key30.w26 1 = true :=
  drawsChecked30_of_pass (last := 747) table30_w26 works30_w26 (by decide +kernel)

theorem pathDraws30_w26_2 : drawsChecked30 Key30.w26 2 = true :=
  drawsChecked30_of_pass (last := 949) table30_w26 works30_w26 (by decide +kernel)

theorem pathDraws30_w26_3 : drawsChecked30 Key30.w26 3 = true :=
  drawsChecked30_of_pass (last := 1204) table30_w26 works30_w26 (by decide +kernel)

theorem pathDraws30_w26_4 : drawsChecked30 Key30.w26 4 = true :=
  drawsChecked30_of_pass (last := 1509) table30_w26 works30_w26 (by decide +kernel)

theorem pathDraws30_w26_5 : drawsChecked30 Key30.w26 5 = true :=
  drawsChecked30_of_pass (last := 1812) table30_w26 works30_w26 (by decide +kernel)

theorem pathDraws30_w26_6 : drawsChecked30 Key30.w26 6 = true :=
  drawsChecked30_of_pass (last := 1877) table30_w26 works30_w26 (by decide +kernel)

theorem pathDraws30_w27_0 : drawsChecked30 Key30.w27 0 = true :=
  drawsChecked30_of_pass (last := 527) table30_w27 works30_w27 (by decide +kernel)

theorem pathDraws30_w27_1 : drawsChecked30 Key30.w27 1 = true :=
  drawsChecked30_of_pass (last := 747) table30_w27 works30_w27 (by decide +kernel)

theorem pathDraws30_w27_2 : drawsChecked30 Key30.w27 2 = true :=
  drawsChecked30_of_pass (last := 949) table30_w27 works30_w27 (by decide +kernel)

theorem pathDraws30_w27_3 : drawsChecked30 Key30.w27 3 = true :=
  drawsChecked30_of_pass (last := 1204) table30_w27 works30_w27 (by decide +kernel)

theorem pathDraws30_w27_4 : drawsChecked30 Key30.w27 4 = true :=
  drawsChecked30_of_pass (last := 1509) table30_w27 works30_w27 (by decide +kernel)

theorem pathDraws30_w27_5 : drawsChecked30 Key30.w27 5 = true :=
  drawsChecked30_of_pass (last := 1812) table30_w27 works30_w27 (by decide +kernel)

theorem pathDraws30_w27_6 : drawsChecked30 Key30.w27 6 = true :=
  drawsChecked30_of_pass (last := 1877) table30_w27 works30_w27 (by decide +kernel)

/-- The paths of the levels have 84, 78, 69, 82, 78, 93 and 93 draws: with the two weights draws
and the eight fold stages, each of the 587 stages. -/
theorem drawCounts30_w26 : drawCounts30 Key30.w26 = [84, 78, 69, 82, 78, 93, 93] := by
  decide +kernel

theorem drawCounts30_w27 : drawCounts30 Key30.w27 = [84, 78, 69, 82, 78, 93, 93] := by
  decide +kernel

variable {r : Key30.Row}

theorem drawsChecked30_of (member : r ∈ Key30.rows) (ℓ : Fin 7) : drawsChecked30 r ℓ = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · match ℓ with
    | 0 => exact pathDraws30_w26_0
    | 1 => exact pathDraws30_w26_1
    | 2 => exact pathDraws30_w26_2
    | 3 => exact pathDraws30_w26_3
    | 4 => exact pathDraws30_w26_4
    | 5 => exact pathDraws30_w26_5
    | 6 => exact pathDraws30_w26_6
  · match ℓ with
    | 0 => exact pathDraws30_w27_0
    | 1 => exact pathDraws30_w27_1
    | 2 => exact pathDraws30_w27_2
    | 3 => exact pathDraws30_w27_3
    | 4 => exact pathDraws30_w27_4
    | 5 => exact pathDraws30_w27_5
    | 6 => exact pathDraws30_w27_6

/-- The draw `j` of the level `ℓ` is the draw of the stage `first30 ℓ + j`, a stage of the table,
at the position of the draw and before `last30 r ℓ`. -/
theorem draws30_checked (member : r ∈ Key30.rows) (ℓ : Fin 7) {j : ℕ} {d : Draw}
    (at_ : (draws30 r ℓ)[j]? = some d) :
    (stageTable30 r).draw (first30 ℓ + j) = some d ∧
      (stageTable30 r).offset (first30 ℓ + j) = d.index ∧
      (stageTable30 r).work (first30 ℓ + j) + 1 + 1 ≤ last30 r ℓ ∧ first30 ℓ + j < 587 := by
  have member' : (d, j) ∈ (draws30 r ℓ).zipIdx := by
    refine List.mem_iff_getElem?.mpr ⟨j, ?_⟩
    rw [List.getElem?_zipIdx, at_, Nat.zero_add]
    rfl
  have checked : ((draws30 r ℓ).zipIdx.all fun x =>
      decide ((stageTable30 r).draw (first30 ℓ + x.2) = some x.1) &&
        decide ((stageTable30 r).offset (first30 ℓ + x.2) = x.1.index) &&
        decide ((stageTable30 r).work (first30 ℓ + x.2) + 1 + 1 ≤ last30 r ℓ) &&
        decide (first30 ℓ + x.2 < 587)) = true := drawsChecked30_of member ℓ
  have fit : (decide ((stageTable30 r).draw (first30 ℓ + j) = some d) &&
      decide ((stageTable30 r).offset (first30 ℓ + j) = d.index) &&
      decide ((stageTable30 r).work (first30 ℓ + j) + 1 + 1 ≤ last30 r ℓ) &&
      decide (first30 ℓ + j < 587)) = true := List.all_eq_true.mp checked (d, j) member'
  obtain ⟨rest, inside⟩ := Bool.and_eq_true_iff.mp fit
  obtain ⟨rest, later⟩ := Bool.and_eq_true_iff.mp rest
  obtain ⟨draw, offset⟩ := Bool.and_eq_true_iff.mp rest
  exact ⟨of_decide_eq_true draw, of_decide_eq_true offset, of_decide_eq_true later,
    of_decide_eq_true inside⟩

end Checks

section Readings

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}
  {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- The draw `j` of the level `ℓ` on the state before `last30 r ℓ`, for a script of `layout30`
with the work bits of the table, a run with no stop before `last30 r ℓ` and an ideal sponge:
`Draw.read` of the values that `decodePool` gives on the answer for the squeeze of the work of
the stage `first30 ℓ + j` and the events of the stage. -/
theorem draw30_value (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub) (ℓ : Fin 7) {j : ℕ} {d : Draw}
    (at_ : (draws30 r ℓ)[j]? = some d)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (last30 r ℓ))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    ∃ values,
      decodePool (answer (.squeeze 8 ::
          (stageTable30 r).eventsAt pub proof messages (first30 ℓ + j))
        (poolBytes (2 * d.count))) d.count = some values ∧
      d.value E (stateBefore pub proof messages pub.ops (last30 r ℓ)) = d.read E values := by
  obtain ⟨draw, offset, later, inside⟩ := draws30_checked member ℓ at_
  rw [← (stageTable30 r).stageIndex_lt pub inside] at later
  obtain ⟨values, decoded, slice⟩ := challenge30_recorded member erased bits inside
    (Stages.draw_field draw) later ran ideal
  rw [offset] at slice
  exact ⟨values, decoded, Draw.value_eq_read E _ d (decodePool_size decoded) slice⟩

end Readings

end NightstreamFPrime.Spec.Compression.Akita.Replay
