import NightstreamFPrime.Spec.Compression.Akita.Replay.Path30

/-! The needs of the causal path of each level of the opening of the two rows of `key30.aks` on the
skeleton (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 9 and Section
10.3; `Replay/Path30.lean`; `Replay/CausalCells.lean` has the shared parts).

- `Stages.needFits T k₀ L` is the check of a need on the skeleton of a stage table, for the level
  whose draw `0` is the work of the stage `k₀` and whose last state is before the operation `L`.
  `Script.need_holds`: a need with the check holds between the state before the work of each
  stage `k₀ + j` and the state before `L`.
- `needsChecked30 r ℓ` is the check of each need of `needs30 r ℓ`. `needs30_w26_0` to
  `needs30_w27_6` are the kernel computations on the index of the skeleton (`needPass`,
  `Replay/OpTable.lean`), and `needs30_checked` joins them.
- `boundFits30 r`: the stage after the last draw of each level is a stage of the table, and its
  work is not after `last30 r ℓ`.
- `pathAt30_stage`: on a run with no stop of a script of `layout30`, the state before the work of
  the stage `first30 ℓ + j` and the state before `last30 r ℓ` have the same `pathAt30 … ℓ` before
  the draw `j + 1`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Same)

open Replayer

/-- The check of a need on the skeleton of the stage table `T`, for the level whose draw `0` is
the work of the stage `k₀` and whose last state is before the operation `L`. `values`: no
operation from the work of the stage of the need to `L` writes the key. `value`: the operations
before the work of the stage of the need draw more than `index` challenges into the key. -/
def Stages.needFits (T : Stages) (k₀ L : ℕ) : Need → Bool
  | .values from_ key =>
      decide (T.work (k₀ + from_) ≤ L) && frees ((T.sk.take L).drop (T.work (k₀ + from_))) [key] []
  | .value from_ key index =>
      (drawnCount key (T.sk.take (T.work (k₀ + from_)))).any fun count =>
        decide (index + 1 ≤ count)

section Holds

variable {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- A need with the check holds between the state before the work of each stage `k₀ + j` and
the state before `L`, on a run of a script of the schedule without a stop before `L`. -/
theorem Script.need_holds (M : Script) {ops : Array Op}
    (erased : ops.toList.map Op.erase = skeleton M.base) {k₀ L : ℕ}
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take L) (channelStart pub)).1 = .ok ())
    {x : Need} (checked : M.needFits k₀ L x = true) {j : ℕ} (inside : k₀ + j < M.n)
    (le : M.work (k₀ + j) ≤ L) :
    x.Holds j (stateBefore pub proof messages ops (M.work (k₀ + j)))
      (stateBefore pub proof messages ops L) := by
  cases x with
  | values from_ key =>
      show from_ ≤ j → _ ∧ _ ∧ _
      intro before
      have mono := M.work_mono (Nat.add_le_add_left before k₀) inside
      have held : (decide (M.work (k₀ + from_) ≤ L) &&
          frees ((M.sk.take L).drop (M.work (k₀ + from_))) [key] []) = true := checked
      have free := joined_frees erased _ _ _ _ (Bool.and_eq_true_iff.mp held).2
      have same := same_between pub proof messages ops le ok fun y member =>
        frees_writes free List.mem_cons_self y (mem_drop_of_le mono member)
      exact ⟨same.1.symm, same.2.1.symm, same.2.2.symm⟩
  | value from_ key index =>
      show from_ ≤ j → _
      intro before
      have mono := M.work_mono (Nat.add_le_add_left before k₀) inside
      have counted : (drawnCount key (M.sk.take (M.work (k₀ + from_)))).any
          (fun count => decide (index + 1 ≤ count)) = true := checked
      cases found : drawnCount key (M.sk.take (M.work (k₀ + from_))) with
      | none =>
          rw [found] at counted
          cases counted
      | some count =>
          rw [found] at counted
          have enough : index + 1 ≤ count := of_decide_eq_true counted
          have okFrom := (stateBefore_le pub proof messages ops (Nat.le_trans mono le) ok).1
          have size := size_drawnCount pub proof messages key _ (channelStart pub)
            (joined_drawnCount erased _ key found) okFrom
          have sized : (recordedIn (stateBefore pub proof messages ops
              (M.work (k₀ + from_))) key).size = count := by
            simpa [stateBefore, channelStart_fresh] using size
          have okStage := (stateBefore_le pub proof messages ops le ok).1
          obtain ⟨front, grown⟩ := prefix_between pub proof messages ops mono okStage key
          obtain ⟨tail, later⟩ := prefix_between pub proof messages ops le ok key
          have long : index < (recordedIn (stateBefore pub proof messages ops
              (M.work (k₀ + j))) key).toList.length := by
            rw [← grown, List.length_append, Array.length_toList, sized]
            omega
          have front_ : ∀ a b : List Ext, index < a.length →
              a.getD index Ext.zero = (a ++ b).getD index Ext.zero := fun a b lt => by
            rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
              List.getElem?_append_left lt]
          rw [← later]
          exact front_ _ _ long

end Holds

section Checks

/-- The check of each need of the level `ℓ` on the skeleton of `layout30 r`. -/
def needsChecked30 (r : Key30.Row) (ℓ : Fin 7) : Bool :=
  (needs30 r ℓ).all ((stageTable30 r).needFits (first30 ℓ) (last30 r ℓ))

/-- The check of a need on the table of the script, for the level whose draw `0` is the work of the
stage `k₀` and whose last state is before the operation `L`. -/
def needPass (t : OpTable) (k₀ L : ℕ) : Need → Bool
  | .values from_ key => Nat.ble ((t.works.drop k₀).getD from_ 0) L &&
      (t.entries key ((t.works.drop k₀).getD from_ 0) L).isEmpty
  | .value from_ key index =>
      (OpTable.drawn (t.entries key 0 ((t.works.drop k₀).getD from_ 0))).any fun count =>
        decide (index + 1 ≤ count)

theorem Stages.needFits_of_pass {T : Stages} {t : OpTable} {k₀ L : ℕ} {x : Need}
    (table : OpTable.of (skeleton T.base) = t) (works : ∀ k, T.work k = t.works.getD k 0)
    (pass : needPass t k₀ L x = true) : T.needFits k₀ L x = true := by
  have works_ : ∀ j, T.work (k₀ + j) = (t.works.drop k₀).getD j 0 := fun j => by
    rw [works, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_drop]
  cases x with
  | values from_ key =>
      simp only [needPass, Bool.and_eq_true, Nat.ble_eq] at pass
      simp only [Stages.needFits, works_, OpTable.frees_table, table, OpTable.frees, List.all_cons,
        List.all_nil, pass.2, decide_eq_true pass.1, Bool.and_self]
  | value from_ key index =>
      simp only [Stages.needFits, works_, OpTable.drawnCount_table, table]
      exact pass

/-- The check of the needs of a level on the table gives `needsChecked30`. -/
theorem needsChecked30_of_pass {r : Key30.Row} {t : OpTable} {ℓ : Fin 7} {last : ℕ}
    (table : OpTable.of (skeleton (layout30 r 0 0)) = t) (works : workIndices30 r = t.works)
    (pass : (Nat.beq (last30 r ℓ) last && (needs30 r ℓ).all (needPass t (first30 ℓ) last)) = true) :
    needsChecked30 r ℓ = true := by
  rw [Bool.and_eq_true, Nat.beq_eq] at pass
  unfold needsChecked30
  rw [pass.1, List.all_eq_true]
  exact fun x listed => Stages.needFits_of_pass (stageTable30_table table)
    (stageTable30_works works) (List.all_eq_true.mp pass.2 x listed)

theorem needs30_w26_0 : needsChecked30 Key30.w26 0 = true :=
  needsChecked30_of_pass (last := 527) table30_w26 works30_w26 (by decide +kernel)

theorem needs30_w26_1 : needsChecked30 Key30.w26 1 = true :=
  needsChecked30_of_pass (last := 747) table30_w26 works30_w26 (by decide +kernel)

theorem needs30_w26_2 : needsChecked30 Key30.w26 2 = true :=
  needsChecked30_of_pass (last := 949) table30_w26 works30_w26 (by decide +kernel)

theorem needs30_w26_3 : needsChecked30 Key30.w26 3 = true :=
  needsChecked30_of_pass (last := 1204) table30_w26 works30_w26 (by decide +kernel)

theorem needs30_w26_4 : needsChecked30 Key30.w26 4 = true :=
  needsChecked30_of_pass (last := 1509) table30_w26 works30_w26 (by decide +kernel)

theorem needs30_w26_5 : needsChecked30 Key30.w26 5 = true :=
  needsChecked30_of_pass (last := 1812) table30_w26 works30_w26 (by decide +kernel)

theorem needs30_w26_6 : needsChecked30 Key30.w26 6 = true :=
  needsChecked30_of_pass (last := 1877) table30_w26 works30_w26 (by decide +kernel)

theorem needs30_w27_0 : needsChecked30 Key30.w27 0 = true :=
  needsChecked30_of_pass (last := 527) table30_w27 works30_w27 (by decide +kernel)

theorem needs30_w27_1 : needsChecked30 Key30.w27 1 = true :=
  needsChecked30_of_pass (last := 747) table30_w27 works30_w27 (by decide +kernel)

theorem needs30_w27_2 : needsChecked30 Key30.w27 2 = true :=
  needsChecked30_of_pass (last := 949) table30_w27 works30_w27 (by decide +kernel)

theorem needs30_w27_3 : needsChecked30 Key30.w27 3 = true :=
  needsChecked30_of_pass (last := 1204) table30_w27 works30_w27 (by decide +kernel)

theorem needs30_w27_4 : needsChecked30 Key30.w27 4 = true :=
  needsChecked30_of_pass (last := 1509) table30_w27 works30_w27 (by decide +kernel)

theorem needs30_w27_5 : needsChecked30 Key30.w27 5 = true :=
  needsChecked30_of_pass (last := 1812) table30_w27 works30_w27 (by decide +kernel)

theorem needs30_w27_6 : needsChecked30 Key30.w27 6 = true :=
  needsChecked30_of_pass (last := 1877) table30_w27 works30_w27 (by decide +kernel)

/-- The stage after the last draw of each level is a stage of the table, and its work is not
after the last state of the level. -/
def boundFits30 (r : Key30.Row) : Prop :=
  ∀ ℓ : Fin 7, first30 ℓ + (draws30 r ℓ).length < 587 ∧
    (stageTable30 r).work (first30 ℓ + (draws30 r ℓ).length) ≤ last30 r ℓ

instance (r : Key30.Row) : Decidable (boundFits30 r) := by
  unfold boundFits30
  infer_instance

theorem bound30_w26 : boundFits30 Key30.w26 := by decide +kernel

theorem bound30_w27 : boundFits30 Key30.w27 := by decide +kernel

variable {r : Key30.Row}

theorem bound30_of (member : r ∈ Key30.rows) : boundFits30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact bound30_w26
  · exact bound30_w27

/-- Each need of the level `ℓ` has the check on the skeleton of `layout30`. -/
theorem needs30_checked (member : r ∈ Key30.rows) (ℓ : Fin 7) : needsChecked30 r ℓ = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · match ℓ with
    | 0 => exact needs30_w26_0
    | 1 => exact needs30_w26_1
    | 2 => exact needs30_w26_2
    | 3 => exact needs30_w26_3
    | 4 => exact needs30_w26_4
    | 5 => exact needs30_w26_5
    | 6 => exact needs30_w26_6
  · match ℓ with
    | 0 => exact needs30_w27_0
    | 1 => exact needs30_w27_1
    | 2 => exact needs30_w27_2
    | 3 => exact needs30_w27_3
    | 4 => exact needs30_w27_4
    | 5 => exact needs30_w27_5
    | 6 => exact needs30_w27_6

end Checks

section Stage

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}
  {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- On a run of a script of `layout30` without a stop, the state before the work of the stage
`first30 ℓ + j` of the level `ℓ` and the state before the operation `last30 r ℓ` have the same
`pathAt30 … ℓ` before the draw `j + 1`. -/
theorem pathAt30_stage (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (ran : ∀ c, (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) (ℓ : Fin 7) {j : ℕ} (bounded : j ≤ (draws30 r ℓ).length) :
    Same j
      (pathAt30 E pub (stateBefore pub proof messages pub.ops
        ((stageTable30 r).work (first30 ℓ + j))) r ℓ)
      (pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ) := by
  obtain ⟨below, last⟩ := bound30_of member ℓ
  have inside : first30 ℓ + j < 587 := by omega
  have mono : (stageTable30 r).work (first30 ℓ + j) ≤
      (stageTable30 r).work (first30 ℓ + (draws30 r ℓ).length) :=
    (table30 r member).work_mono (Nat.add_le_add_left bounded _) below
  have checked : (needs30 r ℓ).all ((stageTable30 r).needFits (first30 ℓ) (last30 r ℓ)) = true :=
    needs30_checked member ℓ
  exact pathAt30_same E pub r ℓ fun x listed =>
    (table30 r member).need_holds erased (ran _) (List.all_eq_true.mp checked x listed) inside
      (Nat.le_trans mono last)

end Stage

end NightstreamFPrime.Spec.Compression.Akita.Replay
