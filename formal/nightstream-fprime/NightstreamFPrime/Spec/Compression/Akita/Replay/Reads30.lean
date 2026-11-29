import NightstreamFPrime.Spec.Compression.Akita.Replay.Page30Reads

/-! The readings of `Key30.Tower.accepts` on the notes of the stages of an accepted proof of a row
of `key30.aks` (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4 and
Section 9 with (136); `docs/akita-work/w22/key30-plan.md`, phase P5; `Replay/Join30Note.lean`,
`Replay/Join30Present.lean`, `Replay/Page30Reads.lean`; `Replay/JoinStage.lean` has
`noteAt20_reads` for `key20.aks`).

- `rootClaimIn30_congr`, `offValueIn_congr`, `offPointIn_congr`, `offClaimIn_congr`,
  `packClaimIn_congr`, `state30_congr`, `partials30_congr`, `terminalStatementIn30_congr` and the
  payload forms: each claim of `noteOf30` is a function of the recorded values and field messages
  of its keys.
- `reads30_fused`, `reads30_last`: the facts of `reads30_held` on the states of `noteAt30` and of
  `note30`.
- `noteAt30_reads`: the notes `noteAt30` of an accepted proof have the readings `Reads30` of
  `note30`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Congr

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)
  {s s' t t' : Replayer}

/-- `rootClaimIn30` is a function of `row_coefficients` and of the opening payload of the
level 0. -/
theorem rootClaimIn30_congr
    (weights : recordedIn s' ⟨0, "row_coefficients", none⟩ =
      recordedIn s ⟨0, "row_coefficients", none⟩)
    (payload : s'.fields.get? ⟨0, "opening_payload", none⟩ =
      s.fields.get? ⟨0, "opening_payload", none⟩) :
    rootClaimIn30 (E := E) r pub s' = rootClaimIn30 r pub s := by
  simp only [rootClaimIn30, weights, payload]

/-- The payload of `rootClaimIn30` is a function of the public input. -/
theorem rootClaimIn30_payload (s s' : Replayer) :
    (rootClaimIn30 (E := E) r pub s').payload = (rootClaimIn30 (E := E) r pub s).payload :=
  rfl

/-- `offValueIn` is a function of `stage3.prefix_evaluation` and `witness_evaluation` of the
level 0. -/
theorem offValueIn_congr
    (opened : recordedIn s' ⟨0, "stage3.prefix_evaluation", none⟩ =
      recordedIn s ⟨0, "stage3.prefix_evaluation", none⟩)
    (value : recordedIn s' ⟨0, "witness_evaluation", none⟩ =
      recordedIn s ⟨0, "witness_evaluation", none⟩) :
    offValueIn s' = offValueIn s := by
  funext g
  simp only [offValueIn, firstIn, opened, value]

/-- `offPointIn` is a function of `stage3.point` and `fused.point` of the level 0. -/
theorem offPointIn_congr
    (setup : recordedIn s' ⟨0, "stage3.point", none⟩ = recordedIn s ⟨0, "stage3.point", none⟩)
    (point : recordedIn s' ⟨0, "fused.point", none⟩ = recordedIn s ⟨0, "fused.point", none⟩) :
    offPointIn s' = offPointIn s := by
  funext g
  simp only [offPointIn, setup, point]

/-- `offClaimIn` is a function of the values and the points of its first state, and of
`row_coefficients` of the level 1, `next_witness` of the level 0 and the opening payload of the
level 1 of its second state. -/
theorem offClaimIn_congr (values : offValueIn s' = offValueIn s)
    (points : offPointIn s' = offPointIn s)
    (weights : recordedIn t' ⟨1, "row_coefficients", none⟩ =
      recordedIn t ⟨1, "row_coefficients", none⟩)
    (witness : t'.fields.get? ⟨0, "next_witness", none⟩ = t.fields.get? ⟨0, "next_witness", none⟩)
    (payload : t'.fields.get? ⟨1, "opening_payload", none⟩ =
      t.fields.get? ⟨1, "opening_payload", none⟩) :
    offClaimIn (E := E) r pub s' t' = offClaimIn r pub s t := by
  simp only [offClaimIn, values, points, weights, witness, payload]

/-- The payload of `offClaimIn` is a function of `next_witness` of the level 0 of its second
state. -/
theorem offClaimIn_payload (s s' : Replayer)
    (witness : t'.fields.get? ⟨0, "next_witness", none⟩ =
      t.fields.get? ⟨0, "next_witness", none⟩) :
    (offClaimIn (E := E) r pub s' t').payload = (offClaimIn (E := E) r pub s t).payload := by
  simp only [offClaimIn, witness]

/-- `packClaimIn` is a function of `fused.point` and `witness_evaluation` of its level in its
first state, and of `next_witness` of its level and the opening payload of the next level in its
second state. -/
theorem packClaimIn_congr {level : ℕ} (L' : Key20.Level)
    (point : recordedIn s' ⟨level, "fused.point", none⟩ =
      recordedIn s ⟨level, "fused.point", none⟩)
    (value : recordedIn s' ⟨level, "witness_evaluation", none⟩ =
      recordedIn s ⟨level, "witness_evaluation", none⟩)
    (witness : t'.fields.get? ⟨level, "next_witness", none⟩ =
      t.fields.get? ⟨level, "next_witness", none⟩)
    (payload : t'.fields.get? ⟨level + 1, "opening_payload", none⟩ =
      t.fields.get? ⟨level + 1, "opening_payload", none⟩) :
    packClaimIn (E := E) level L' s' t' = packClaimIn level L' s t := by
  simp only [packClaimIn, firstIn, point, value, witness, payload]

/-- The payload of `packClaimIn` is a function of `next_witness` of its level in its second
state. -/
theorem packClaimIn_payload {level : ℕ} (L' : Key20.Level) (s s' : Replayer)
    (witness : t'.fields.get? ⟨level, "next_witness", none⟩ =
      t.fields.get? ⟨level, "next_witness", none⟩) :
    (packClaimIn (E := E) level L' s' t').payload =
      (packClaimIn (E := E) level L' s t).payload := by
  simp only [packClaimIn, witness]

omit [Field E] [Algebra Zq E] [Degree2 E] in
/-- The state `(t_i)_i` of the terminal at the level 7 is a function of the field message
`terminal_t`. -/
theorem state30_congr (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (sent : s'.fields.get? ⟨6, "terminal_t", none⟩ = s.fields.get? ⟨6, "terminal_t", none⟩) :
    stateOf Key30.terminal (terminalMessagesIn s' 7) tLast =
      stateOf Key30.terminal (terminalMessagesIn s 7) tLast := by
  have same : (terminalMessagesIn s' 7).t = (terminalMessagesIn s 7).t :=
    congrArg (fun found => found.getD #[]) sent
  unfold stateOf
  rw [same]

omit [Field E] [Algebra Zq E] [Degree2 E] in
/-- The partials `(e_i)_i` of the terminal at the level 7 are a function of the field message
`terminal.e`. -/
theorem partials30_congr (eLast : Rq Key30.terminal.innerDegree)
    (sent : s'.fields.get? ⟨7, "terminal.e", none⟩ = s.fields.get? ⟨7, "terminal.e", none⟩) :
    partialsOf Key30.terminal (terminalMessagesIn s' 7) eLast =
      partialsOf Key30.terminal (terminalMessagesIn s 7) eLast := by
  have same : (terminalMessagesIn s' 7).e = (terminalMessagesIn s 7).e :=
    congrArg (fun found => found.getD #[]) sent
  unfold partialsOf
  rw [same]

/-- `terminalStatementIn30` is a function of the point of the level 6, the point, the challenge
and the final claim of the tensor reduction of the level 7, and the field message
`terminal_t`. -/
theorem terminalStatementIn30_congr (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (point : recordedIn s' ⟨6, "fused.point", none⟩ = recordedIn s ⟨6, "fused.point", none⟩)
    (tensor : recordedIn s' ⟨7, "tensor.sumcheck.point", none⟩ =
      recordedIn s ⟨7, "tensor.sumcheck.point", none⟩)
    (eta : recordedIn s' ⟨7, "tensor.eta", none⟩ = recordedIn s ⟨7, "tensor.eta", none⟩)
    (final : recordedIn s' ⟨7, "tensor.final_claims", none⟩ =
      recordedIn s ⟨7, "tensor.final_claims", none⟩)
    (sent : s'.fields.get? ⟨6, "terminal_t", none⟩ = s.fields.get? ⟨6, "terminal_t", none⟩) :
    terminalStatementIn30 (E := E) pub s' tLast = terminalStatementIn30 pub s tLast := by
  have state := state30_congr tLast sent
  simp only [terminalStatementIn30, firstIn, point, tensor, eta, final, state]

variable (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

/-- The values of the public statement in `noteAt30` and in `note30` are those of `noteOf30` on
each state. -/
theorem note30_value (k : ℕ) (s : Replayer) :
    (noteAt30 (E := E) r pub proof messages tLast eLast k).value =
        (noteOf30 r pub s tLast eLast).value ∧
      (note30 (E := E) r pub proof messages tLast eLast).value =
        (noteOf30 r pub s tLast eLast).value :=
  ⟨rfl, rfl⟩

/-- The points of the public statement in `noteAt30` and in `note30` are those of `noteOf30` on
each state. -/
theorem note30_point (k : ℕ) (s : Replayer) :
    (noteAt30 (E := E) r pub proof messages tLast eLast k).point =
        (noteOf30 r pub s tLast eLast).point ∧
      (note30 (E := E) r pub proof messages tLast eLast).point =
        (noteOf30 r pub s tLast eLast).point :=
  ⟨rfl, rfl⟩

end Congr

section Held

variable {r : Key30.Row} {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- A reading of `readings30` with a level below 7, on the state before the work of its stage and
on the state before the `fused.end` of its level. -/
theorem reads30_fused (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (ran : ∀ c, (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) (i : ℕ) {stage level : ℕ} {early : Bool} {keys : List Key}
    (at_ : readings30[i]? = some ⟨stage, level, early, keys⟩) (inside : stage < 587)
    (below : level < 7) :
    ∀ key ∈ keys,
      recordedIn (stateBefore pub proof messages pub.ops ((stageTable30 r).stageIndex pub stage))
          key =
        recordedIn (stateBefore pub proof messages pub.ops (fusedIndex pub.layout level)) key ∧
      (stateBefore pub proof messages pub.ops
          ((stageTable30 r).stageIndex pub stage)).fields.get? key =
        (stateBefore pub proof messages pub.ops (fusedIndex pub.layout level)).fields.get? key ∧
      (stateBefore pub proof messages pub.ops
          ((stageTable30 r).stageIndex pub stage)).integers.get? key =
        (stateBefore pub proof messages pub.ops (fusedIndex pub.layout level)).integers.get?
          key := by
  rw [(stageTable30 r).stageIndex_lt pub inside, (stateIndex30_eq layout erased).1 level below]
  exact reads30_held member erased ran (List.mem_of_getElem? at_)

/-- A reading of `readings30` with the level 7, on the state before the work of its stage and on
the state before the terminal. -/
theorem reads30_last (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (ran : ∀ c, (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) (i : ℕ) {stage : ℕ} {early : Bool} {keys : List Key}
    (at_ : readings30[i]? = some ⟨stage, 7, early, keys⟩) (inside : stage < 587) :
    ∀ key ∈ keys,
      recordedIn (stateBefore pub proof messages pub.ops ((stageTable30 r).stageIndex pub stage))
          key =
        recordedIn (stateBefore pub proof messages pub.ops (pub.ops.size - 1)) key ∧
      (stateBefore pub proof messages pub.ops
          ((stageTable30 r).stageIndex pub stage)).fields.get? key =
        (stateBefore pub proof messages pub.ops (pub.ops.size - 1)).fields.get? key ∧
      (stateBefore pub proof messages pub.ops
          ((stageTable30 r).stageIndex pub stage)).integers.get? key =
        (stateBefore pub proof messages pub.ops (pub.ops.size - 1)).integers.get? key := by
  rw [(stageTable30 r).stageIndex_lt pub inside, (stateIndex30_eq layout erased).2]
  exact reads30_held member erased ran (List.mem_of_getElem? at_)

end Held

section Stage

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}
  (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

local notation "worked" k =>
  stateBefore pub proof messages pub.ops (Stages.stageIndex (stageTable30 r) pub k)

/-- The readings of `Key30.Tower.accepts` on the notes `noteAt30` of an accepted proof of
`layout30 r` are those of `note30`: each value that the model reads in the wire message `k` is
recorded before the work of the stage `k`, and no operation between there and the state of
`note30` writes its key. -/
theorem noteAt30_reads (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) :
    Reads30 pub proof messages tLast eLast
      (noteAt30 (E := E) r pub proof messages tLast eLast) := by
  obtain ⟨erased, ran⟩ := ran_of_accept30 member layout accepted terminalSetup decoded
  have claim := reads30_fused member layout erased ran 0 rfl (by decide) (by decide)
  have commit₁ := reads30_fused member layout erased ran 1 rfl (by decide) (by decide)
  have commits := reads30_fused member layout erased ran 2 rfl (by decide) (by decide)
  have off := reads30_fused member layout erased ran 3 rfl (by decide) (by decide)
  have before₁ := reads30_fused member layout erased ran 4 rfl (by decide) (by decide)
  have after₁ := reads30_fused member layout erased ran 5 rfl (by decide) (by decide)
  have commit₂ := reads30_fused member layout erased ran 6 rfl (by decide) (by decide)
  have before₂ := reads30_fused member layout erased ran 7 rfl (by decide) (by decide)
  have after₂ := reads30_fused member layout erased ran 8 rfl (by decide) (by decide)
  have commit₃ := reads30_fused member layout erased ran 9 rfl (by decide) (by decide)
  have before₃ := reads30_fused member layout erased ran 10 rfl (by decide) (by decide)
  have after₃ := reads30_fused member layout erased ran 11 rfl (by decide) (by decide)
  have commit₄ := reads30_fused member layout erased ran 12 rfl (by decide) (by decide)
  have claim₄ := reads30_fused member layout erased ran 13 rfl (by decide) (by decide)
  have commit₅ := reads30_fused member layout erased ran 14 rfl (by decide) (by decide)
  have claim₅ := reads30_fused member layout erased ran 15 rfl (by decide) (by decide)
  have commit₆ := reads30_fused member layout erased ran 16 rfl (by decide) (by decide)
  have claim₆ := reads30_fused member layout erased ran 17 rfl (by decide) (by decide)
  have state := reads30_last member layout erased ran 18 rfl (by decide)
  have terminal := reads30_last member layout erased ran 19 rfl (by decide)
  have final : (stageTable30 r).stageIndex pub 587 = pub.ops.size - 1 :=
    ite_eq_right (Nat.lt_irrefl 587)
  exact
    { commit := rootClaimIn30_payload (E := E) r pub (fused30 pub proof messages 0) (worked 0)
      value := (note30_value (E := E) r pub proof messages tLast eLast 0 (channelStart pub)).1.trans
        (note30_value (E := E) r pub proof messages tLast eLast 0 (channelStart pub)).2.symm
      place := (note30_point (E := E) r pub proof messages tLast eLast 0 (channelStart pub)).1.trans
        (note30_point (E := E) r pub proof messages tLast eLast 0 (channelStart pub)).2.symm
      claim := rootClaimIn30_congr (E := E) r pub (claim _ (by simp)).1 (claim _ (by simp)).2.1
      commit₁ := congrFun (offClaimIn_payload (E := E) r pub (fused30 pub proof messages 0)
        (worked 2) (commit₁ _ (by simp)).2.1) 1
      commits := offClaimIn_payload (E := E) r pub (fused30 pub proof messages 0) (worked 86)
        (commits _ (by simp)).2.1
      values := funext fun g => congrArg (fun v : Fin 2 → Ext => ((v g).into : E))
        (offValueIn_congr (off _ (by simp [offKeys30])).1 (off _ (by simp [offKeys30])).1)
      places := funext fun g => funext fun i =>
        congrArg (fun p : Fin 2 → List Ext => (((p g).getD i Ext.zero).into : E))
          (offPointIn_congr (off _ (by simp [offKeys30])).1 (off _ (by simp [offKeys30])).1)
      claim₁ := offClaimIn_congr (E := E) r pub
        (offValueIn_congr (before₁ _ (by simp [offKeys30])).1
          (before₁ _ (by simp [offKeys30])).1)
        (offPointIn_congr (before₁ _ (by simp [offKeys30])).1
          (before₁ _ (by simp [offKeys30])).1)
        (after₁ _ (by simp)).1 (after₁ _ (by simp)).2.1 (after₁ _ (by simp)).2.1
      commit₂ := packClaimIn_payload (E := E) (level := 1) (Key30.level₂ r)
        (fused30 pub proof messages 1) (worked 88) (commit₂ _ (by simp)).2.1
      claim₂ := packClaimIn_congr (E := E) _ (before₂ _ (by simp)).1 (before₂ _ (by simp)).1
        (after₂ _ (by simp)).2.1 (after₂ _ (by simp)).2.1
      commit₃ := packClaimIn_payload (E := E) (level := 2) (Key30.level₃ r)
        (fused30 pub proof messages 2) (worked 167) (commit₃ _ (by simp)).2.1
      claim₃ := packClaimIn_congr (E := E) _ (before₃ _ (by simp)).1 (before₃ _ (by simp)).1
        (after₃ _ (by simp)).2.1 (after₃ _ (by simp)).2.1
      commit₄ := traceClaimIn_payload (E := E) (level := 3) Key30.level₄ Key30.quarters.1
        (commit₄ _ (by simp)).2.1
      claim₄ := traceClaimIn_congr (E := E) _ _ fun key listed =>
        ⟨(claim₄ key listed).1, (claim₄ key listed).2.1⟩
      commit₅ := traceClaimIn_payload (E := E) (level := 4) Key30.level₅ Key30.quarters.2.1
        (commit₅ _ (by simp)).2.1
      claim₅ := traceClaimIn_congr (E := E) _ _ fun key listed =>
        ⟨(claim₅ key listed).1, (claim₅ key listed).2.1⟩
      commit₆ := traceClaimIn_payload (E := E) (level := 5) Key30.level₆ Key30.quarters.2.2.1
        (commit₆ _ (by simp)).2.1
      claim₆ := traceClaimIn_congr (E := E) _ _ fun key listed =>
        ⟨(claim₆ key listed).1, (claim₆ key listed).2.1⟩
      state := state30_congr tLast (state _ (by simp)).2.1
      statement := terminalStatementIn30_congr (E := E) pub tLast (terminal _ (by simp)).1
        (terminal _ (by simp)).1 (terminal _ (by simp)).1 (terminal _ (by simp)).1
        (terminal _ (by simp)).2.1
      partials := partials30_congr eLast (terminal _ (by simp)).2.1
      response := by
        show zSource Key30.terminal (responseIn30 pub (stateBefore pub proof messages pub.ops
            ((stageTable30 r).stageIndex pub 587))) =
          zSource Key30.terminal (responseIn30 pub (stateBefore pub proof messages pub.ops
            (pub.ops.size - 1)))
        rw [final] }

end Stage

end NightstreamFPrime.Spec.Compression.Akita.Replay
