import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinAccept
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinDrawn
import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeAccept

/-! Theorem B of the join, direction "←": a first stop of the replay at `fused.end`,
`tensor.opening` or `tensor.end` against a run of the game of the model (Akita revision `d50f700`;
ePrint 2026/1983, revision of 2026-11-23, Figure 4, steps 0, 3 and 5).

- `tensorRun_runs_closed`: when the opening check of the tensor reduction fails on the values of
  the code, `tensorCheck` runs on the path of the code to `none`, for each list of rounds.
- `tensorValuesIn`, `tensoredPathOf`, `tensoredPathIn`: the path of the tensor reduction of the
  level `level + 1` on the recorded values of a state.
- `level_of_ran`: the level function at a `fused.end` whose step has no stop.
- `fused_ok_of_runs`, `fused_ok_of_run`: a game that runs on the path of the code to the result of
  `foldRunIn` and to `some` (alone, or before a continuation that ends in `none` after `none`)
  gives the step of `fused.end` without a stop.
- `opening_ok_of_runs`, `tensor_ok_of_runs`: the same for the steps of `tensor.opening` and
  `tensor.end`, from the run of the fold with the tensor reduction on the paths of the state
  before a later operation `c'`. After a stop, the state before `c'` is the state of the stop
  (`stateBefore_stopped`, `check_keeps`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Closed

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

/-- `tensorCheck` of the specification on the path of the code ends in `none` when the opening
check `v = (1 − r_0)·S_0 + r_0·S_1` fails on the values of the code; the rounds have no
condition. -/
theorem tensorRun_runs_closed (ν : ℕ) (w : Table) (point : List Ext) (v p0 p1 η : Ext)
    (rounds : List (List Ext × Ext)) (final : Ext)
    (closed : ∀ head tail, point = head :: tail → tail.length = ν →
      ¬ v.same ((Ext.one - head) * p0 + head * p1) = true) :
    (tensorCheck ν w (point.map (Ext.into (E := E))) v.into).Runs
      (tensorPath E ν point v p0 p1 η rounds final) none := by
  cases point with
  | nil => rfl
  | cons head tail =>
      simp only [List.map_cons, tensorCheck, tensorPath, List.length_map]
      by_cases long : tail.length = ν
      · simp only [ite_eq_left long]
        refine runs_recv ?_
        have value : (((Ext.one - head) * p0 + head * p1).into : E) =
            (1 - head.into) * p0.into + head.into * p1.into := by
          simp only [Ext.into_add, Ext.into_mul, Ext.into_sub, Ext.into_one]
        have passes := closed head tail rfl long
        have fails : ¬ (v.into : E) = (1 - head.into) * ((p0.into, p1.into) : E × E).1 +
            head.into * ((p0.into, p1.into) : E × E).2 := fun equal =>
          passes ((same_degree2 (E := E) _ _).mpr (equal.trans value.symm))
        rw [ite_eq_right passes, ite_eq_right fails]
        rfl
      · simp only [ite_eq_right long]
        rfl

/-- The recorded values that the tensor reduction of the level `level + 1` reads on the state
`s`: the claim of the level `level`, the partials, `η`, the rounds and the final claim. -/
def tensorValuesIn (level : ℕ) (s : Replayer) :
    Array Ext × Ext × Array Ext × Ext × List (List Ext × Ext) × Ext :=
  (recordedIn s ⟨level, "fused.point", none⟩, firstIn s ⟨level, "witness_evaluation", none⟩,
    recordedIn s ⟨level + 1, "tensor.partials", none⟩, firstIn s ⟨level + 1, "tensor.eta", none⟩,
    roundsIn s ⟨level + 1, "tensor.sumcheck", none⟩,
    firstIn s ⟨level + 1, "tensor.final_claims", none⟩)

variable (E) in
/-- The path of the tensor reduction with `ν` rounds on the values `x` of `tensorValuesIn`. -/
noncomputable def tensoredPathOf (ν : ℕ)
    (x : Array Ext × Ext × Array Ext × Ext × List (List Ext × Ext) × Ext) : List Move :=
  tensoredPath E ν (some (x.1.toList, x.2.1)) (x.2.2.1.getD 0 Ext.zero) (x.2.2.1.getD 1 Ext.zero)
    x.2.2.2.1 x.2.2.2.2.1 x.2.2.2.2.2

variable (E) in
/-- The path of the tensor reduction of the level `level + 1` with `ν` rounds for the claim of
the level `level`, on the recorded values of the state `s`. -/
noncomputable def tensoredPathIn (ν level : ℕ) (s : Replayer) : List Move :=
  tensoredPathOf E ν (tensorValuesIn level s)

omit [Fintype E] [DecidableEq E] in
theorem tensoredPathIn_eq (ν level : ℕ) (s : Replayer) :
    tensoredPathIn E ν level s = tensoredPath E ν
      (some ((recordedIn s ⟨level, "fused.point", none⟩).toList,
        firstIn s ⟨level, "witness_evaluation", none⟩))
      ((recordedIn s ⟨level + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
      ((recordedIn s ⟨level + 1, "tensor.partials", none⟩).getD 1 Ext.zero)
      (firstIn s ⟨level + 1, "tensor.eta", none⟩)
      (roundsIn s ⟨level + 1, "tensor.sumcheck", none⟩)
      (firstIn s ⟨level + 1, "tensor.final_claims", none⟩) := rfl

end Closed

section Stops

variable (pub : Public) (proof : ByteArray) (messages : Array Message) {ops : Array Op}

/-- The level function on the state before a `fused.end` of the shape `foldShape` whose step has
no stop is the recorded `(fused.point, witness_evaluation)`. -/
theorem level_of_ran {c : ℕ} {key : Key} {level : ℕ} {F : Fold}
    (at_ : ops[c]? = some (.check key (.fused level F))) {r a e : ℕ}
    (shape : foldShape (ops.zipIdx.toList.take c) level F r a e = true)
    (ran : (runFrom pub proof messages (ops.zipIdx.toList.take (c + 1)) (channelStart pub)).1 =
      .ok ()) :
    foldRunIn pub (stateBefore pub proof messages ops c) level F =
      some ((recordedIn (stateBefore pub proof messages ops c) ⟨level, "fused.point", none⟩).toList,
        firstIn (stateBefore pub proof messages ops c) ⟨level, "witness_evaluation", none⟩) := by
  rw [take_succ_zipIdx ops at_] at ran
  exact foldRunIn_of_run pub proof messages _ (channelStart_fresh pub) (channelStart_empty pub) _
    key c level F shape ran

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

omit [Fintype E] [DecidableEq E] in
/-- A first stop at `fused.end` against the model, for a level with a continuation: when a game
`g` runs on `path` to the result of `foldRunIn` on the state before `c`, and `g` with a
continuation that ends in `none` after `none` runs on a path from `path` to `some`, the step of
`fused.end` at `c` has no stop. -/
theorem fused_ok_of_runs {c : ℕ} {key : Key} {level : ℕ} {F : Fold} {r a e : ℕ}
    (shape : foldShape (ops.zipIdx.toList.take c) level F r a e = true)
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    {α : Type} {g : Game (Option (List E × E))} {path rest : List Move}
    {f : Option (List E × E) → Game (Option α)}
    (fold : g.Runs path ((foldRunIn pub (stateBefore pub proof messages ops c) level F).map
      fun o => (o.1.map Ext.into, o.2.into)))
    {x : α} (model : (g.bind f).Runs (path ++ rest) (some x)) (ends : f none = .pure none) :
    (((step pub proof messages c (.check key (.fused level F))).run).run
      (stateBefore pub proof messages ops c)).1 = .ok () := by
  by_contra stopped
  have none_ : foldRunIn pub (stateBefore pub proof messages ops c) level F = none :=
    foldRunIn_of_reject pub proof messages _ (channelStart_fresh pub) (channelStart_empty pub) _
      key c level F shape before stopped
  rw [none_] at fold
  exact not_runs_bind_none ends fold model

omit [Fintype E] [DecidableEq E] in
/-- A first stop at `fused.end` against the model, for a level without a continuation. -/
theorem fused_ok_of_run {c : ℕ} {key : Key} {level : ℕ} {F : Fold} {r a e : ℕ}
    (shape : foldShape (ops.zipIdx.toList.take c) level F r a e = true)
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    {g : Game (Option (List E × E))} {path : List Move}
    (fold : g.Runs path ((foldRunIn pub (stateBefore pub proof messages ops c) level F).map
      fun o => (o.1.map Ext.into, o.2.into)))
    {x : List E × E} (model : g.Runs path (some x)) :
    (((step pub proof messages c (.check key (.fused level F))).run).run
      (stateBefore pub proof messages ops c)).1 = .ok () := by
  by_contra stopped
  have none_ : foldRunIn pub (stateBefore pub proof messages ops c) level F = none :=
    foldRunIn_of_reject pub proof messages _ (channelStart_fresh pub) (channelStart_empty pub) _
      key c level F shape before stopped
  rw [none_] at fold
  exact absurd (Game.runs_unique fold model) (by simp)

/-- A first stop at `tensor.opening` against the model: the level `level` ends at `c` without a
stop, and the game of the level with the tensor reduction runs to `some` on the path of the fold
and the path of the tensor reduction on the state before `c'`. Then the step of `tensor.opening`
at `o` has no stop. -/
theorem opening_ok_of_runs {level c o c' ν : ℕ} {key₀ key : Key} {F : Fold} {r a e : ℕ}
    (at_ : ops[c]? = some (.check key₀ (.fused level F)))
    (shape : foldShape (ops.zipIdx.toList.take c) level F r a e = true) (after : c < o)
    (openingAt : ops[o]? = some (.check key (.tensorOpening ⟨level, "fused.point", none⟩
      ⟨level, "witness_evaluation", none⟩ ⟨level + 1, "tensor.partials", none⟩)))
    (held : frees ((ops.zipIdx.toList.take o).drop c)
      [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] [] = true)
    (lt : o < c')
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take o) (channelStart pub)).1 =
      .ok ())
    {g : Game (Option (List E × E))} {path : List Move}
    (fold : g.Runs path ((foldRunIn pub (stateBefore pub proof messages ops c) level F).map
      fun o => (o.1.map Ext.into, o.2.into)))
    {x : List E × E × E}
    (model : (g.bind fun
        | none => .pure none
        | some (r2, v) => tensorCheck ν 0 r2 v).Runs
      (path ++ tensoredPathIn E ν level (stateBefore pub proof messages ops c')) (some x)) :
    (((step pub proof messages o (.check key (.tensorOpening ⟨level, "fused.point", none⟩
      ⟨level, "witness_evaluation", none⟩ ⟨level + 1, "tensor.partials", none⟩))).run).run
        (stateBefore pub proof messages ops o)).1 = .ok () := by
  by_contra stopped
  rw [level_of_ran pub proof messages at_ shape
    (before_le pub proof messages (Nat.succ_le_of_lt after) before), Option.map_some] at fold
  obtain ⟨frames, -⟩ := stateBefore_frees pub proof messages (Nat.le_of_lt after) held
  rw [← (frames _ List.mem_cons_self).1,
    ← firstIn_congr (frames ⟨level, "witness_evaluation", none⟩ (by simp)).1] at fold
  have kept : tensoredPathIn E ν level (((step pub proof messages o (.check key (.tensorOpening
      ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩
      ⟨level + 1, "tensor.partials", none⟩))).run).run (stateBefore pub proof messages ops o)).2 =
      tensoredPathIn E ν level (stateBefore pub proof messages ops o) :=
    congrArg (tensoredPathOf E ν) (check_keeps pub proof messages (tensorValuesIn level)
      (fun _ _ _ => rfl) (fun _ _ => rfl) o key _ _)
  rw [stateBefore_stopped pub proof messages openingAt lt before stopped, kept] at model
  have model' := runs_bind_inv fold model
  have false_ := holds_of_stopped pub proof messages o key _ _ stopped
  rw [holds_tensorOpening] at false_
  have fails : openingHolds (stateBefore pub proof messages ops o) ⟨level, "fused.point", none⟩
      ⟨level, "witness_evaluation", none⟩ ⟨level + 1, "tensor.partials", none⟩ = false :=
    Except.ok.inj false_
  have notSame : ∀ head tail,
      (recordedIn (stateBefore pub proof messages ops o) ⟨level, "fused.point", none⟩).toList =
        head :: tail → tail.length = ν →
      ¬ (firstIn (stateBefore pub proof messages ops o) ⟨level, "witness_evaluation", none⟩).same
        ((Ext.one - head) *
          (recordedIn (stateBefore pub proof messages ops o)
            ⟨level + 1, "tensor.partials", none⟩).getD 0 Ext.zero +
        head * (recordedIn (stateBefore pub proof messages ops o)
          ⟨level + 1, "tensor.partials", none⟩).getD 1 Ext.zero) = true := by
    intro head tail found _ passes
    unfold openingHolds at fails
    have first : (recordedIn (stateBefore pub proof messages ops o)
        ⟨level, "fused.point", none⟩).getD 0 Ext.zero = head := by
      rw [Array.getD_eq_getD_getElem?, ← Array.getElem?_toList, found]
      rfl
    rw [first, passes] at fails
    cases fails
  exact absurd (Game.runs_unique (tensorRun_runs_closed (E := E) ν 0 _ _ _ _ _ _ _ notSame) model')
    (by simp)

/-- A first stop at `tensor.end` against the model: the level `level` ends at `c` without a stop,
and the game of the level with the tensor reduction runs to `some` on the path of the fold and
the path of the tensor reduction on the state before `c'`. Then the step of `tensor.end` at `t`
has no stop. -/
theorem tensor_ok_of_runs (aligned : ReadsAligned messages ops.zipIdx.toList 0)
    {level c t c' ν : ℕ} (frame : TensorFrame ops level ν c t c') (lt : t < c') {key₀ : Key}
    {F : Fold} {r a e : ℕ} (at_ : ops[c]? = some (.check key₀ (.fused level F)))
    (shape : foldShape (ops.zipIdx.toList.take c) level F r a e = true) (after : c < t)
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take t) (channelStart pub)).1 =
      .ok ())
    {g : Game (Option (List E × E))} {path : List Move}
    (fold : g.Runs path ((foldRunIn pub (stateBefore pub proof messages ops c) level F).map
      fun o => (o.1.map Ext.into, o.2.into)))
    {x : List E × E × E}
    (model : (g.bind fun
        | none => .pure none
        | some (r2, v) => tensorCheck ν 0 r2 v).Runs
      (path ++ tensoredPathIn E ν level (stateBefore pub proof messages ops c')) (some x)) :
    (((step pub proof messages t (.check ⟨level + 1, "tensor.end", none⟩
      (.tensor (level + 1) ν ⟨level, "fused.point", none⟩
        ⟨level, "witness_evaluation", none⟩))).run).run
          (stateBefore pub proof messages ops t)).1 = .ok () := by
  by_contra stopped
  rw [level_of_ran pub proof messages at_ shape
    (before_le pub proof messages (Nat.succ_le_of_lt after) before), Option.map_some] at fold
  obtain ⟨frames, -⟩ := stateBefore_frees pub proof messages frame.before frame.held
  rw [← (frames _ List.mem_cons_self).1,
    ← firstIn_congr (frames ⟨level, "witness_evaluation", none⟩ (by simp)).1] at fold
  have kept : tensoredPathIn E ν level (((step pub proof messages t (.check
      ⟨level + 1, "tensor.end", none⟩ (.tensor (level + 1) ν ⟨level, "fused.point", none⟩
        ⟨level, "witness_evaluation", none⟩))).run).run (stateBefore pub proof messages ops t)).2 =
      tensoredPathIn E ν level (stateBefore pub proof messages ops t) :=
    congrArg (tensoredPathOf E ν) (check_keeps pub proof messages (tensorValuesIn level)
      (fun _ _ _ => rfl) (fun _ _ => rfl) t _ _ _)
  rw [stateBefore_stopped pub proof messages frame.at_ lt before stopped, kept] at model
  have model' := runs_bind_inv fold model
  have game := tensor_game_before (E := E) pub proof messages aligned
    ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩ frame.rounds before 0
  obtain ⟨out, ran, -⟩ := Option.map_eq_some_iff.mp (Game.runs_unique game model')
  have accepted : (StageOut.tensor (tensorRunIn (stateBefore pub proof messages ops t) (level + 1)
      ν ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩)).accepts = true :=
    Option.isSome_iff_exists.mpr ⟨out, ran⟩
  apply stopped
  rw [step_stage pub proof messages t ⟨level + 1, "tensor.end", none⟩
    (.tensor (level + 1) ν ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩)
    (stateBefore pub proof messages ops t)
    (out := .tensor (tensorRunIn (stateBefore pub proof messages ops t) (level + 1) ν
      ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩)) rfl, ite_eq_left accepted]

end Stops

section Script20

variable {zMax rice : ℕ} {pub : Public}

/-- The check `tensor.opening` of the level `level + 1` for the claim of the level `level`. -/
def isOpeningOf (level : ℕ) : Op → Bool
  | .check key (.tensorOpening p v q) =>
      key == ⟨level + 1, "tensor.opening", none⟩ && p == ⟨level, "fused.point", none⟩ &&
        v == ⟨level, "witness_evaluation", none⟩ && q == ⟨level + 1, "tensor.partials", none⟩
  | _ => false

theorem isOpeningOf_sound {level : ℕ} {op : Op} (h : isOpeningOf level op = true) :
    op = .check ⟨level + 1, "tensor.opening", none⟩ (.tensorOpening ⟨level, "fused.point", none⟩
      ⟨level, "witness_evaluation", none⟩ ⟨level + 1, "tensor.partials", none⟩) := by
  unfold isOpeningOf at h
  split at h
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩ := h
    rfl
  · cases h

end Script20

end NightstreamFPrime.Spec.Compression.Akita.Replay
