import ProtogaLattice.Proofs.History.Checkpoint.Final.Pin
import ProtogaLattice.Proofs.Transcript.Duplex.Trace

/-! # Fold transcript queries and public recomputation through one permutation interface

Chiesa and Orrù, [Lemma 1 and Remark 2.2](https://eprint.iacr.org/2025/536.pdf#page=14),
identify query traces as part of a duplex extraction reduction. -/

namespace ProtogaLattice.Exec.IVC.CheckpointPermutation
open AdaptiveFoldGame HistoryByteSubmission HistoryAddressResume CheckpointSupport OracleSpec OracleComp
local notation "Q" => Params.v1Modulus
abbrev Block := Duplex.Block Q
abbrev PermSpec := Block →ₒ Block

def lift {T F α : Type} : RoK.OracleComp T F α → OracleComp (T →ₒ F) α
  | .pure x => pure x
  | .query t next => do lift (next (← liftM ((T →ₒ F).query t)))

def answers {T F : Type} (P : T → F) : QueryImpl (T →ₒ F) Id := ⟨P⟩

theorem lift_value {T F α : Type} (P : T → F) (A : RoK.OracleComp T F α) :
    evalWithAnswerFn (answers P) (lift A) = A.run P := by
  induction A with
  | pure x => rfl
  | query t next ih => simpa [lift,answers,RoK.OracleComp.run] using ih (P t)

theorem lift_trace {T F α : Type} (P : T → F) (A : RoK.OracleComp T F α) :
    (runLog (answers P) (lift A)).map (fun e => (e.1,e.2)) = A.trace P := by
  induction A with
  | pure x => rfl
  | query t next ih => simpa [lift,answers,RoK.OracleComp.trace] using congrArg ((t,P t) :: ·) (ih (P t))

variable (a : Application) (seed : List UInt8)
noncomputable def tag : Fin Q × Fin Q :=
  let X := a.lane seed
  Duplex.tag domainLabel X.params (stackStepPattern 64 17 6 19 (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree) 6 3 1 X.dk.cs.w)

noncomputable def read (q : HistoryAddressResume.Spec.Domain) : OracleComp PermSpec (List UInt8) :=
  (fun out => (Duplex.bytesOfElems out.2).take q.2) <$>
    lift (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed)) (q.1.map Duplex.opOf))

theorem read_value (P : Block → Block) (q : HistoryAddressResume.Spec.Domain) :
    evalWithAnswerFn (answers P) (read a seed q) = Duplex.oracle ⟨P⟩ (tag a seed) q.1 q.2 := by
  simp only [read,evalWithAnswerFn_map,lift_value,Duplex.oracle,Duplex.run_eq]

theorem read_deployed (q : HistoryAddressResume.Spec.Domain) :
    evalWithAnswerFn (answers Duplex.v1.permute) (read a seed q) = (a.lane seed).xof.toFS.oracle q.1 q.2 := by
  rw [read_value]
  rfl

abbrev Mixed := HistoryAddressResume.Spec + PermSpec

noncomputable def lower : QueryImpl Mixed (OracleComp PermSpec) where
  toFun
    | .inl q => read a seed q
    | .inr block => liftM (PermSpec.query block)

def mixedAnswers (H : Oracle) (P : Block → Block) : QueryImpl Mixed Id where
  toFun
    | .inl q => H q.1 q.2
    | .inr block => P block

noncomputable def rawTrace (P : Block → Block) : Mixed.Domain → List (Block × Block)
  | .inl q => (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed)) (q.1.map Duplex.opOf)).trace P
  | .inr block => [(block,P block)]

theorem mixed (P : Block → Block) {α : Type} (A : OracleComp Mixed α) :
    let H := Duplex.oracle ⟨P⟩ (tag a seed)
    let low := simulateQ (lower a seed) A
    evalWithAnswerFn (answers P) low = evalWithAnswerFn (mixedAnswers H P) A ∧
      (runLog (answers P) low).map (fun e => (e.1,e.2)) =
        (runLog (mixedAnswers H P) A).flatMap fun e => rawTrace a seed P e.1 := by
  intro H low
  have eqImpl : (⟨fun q => evalWithAnswerFn (answers P) (lower a seed q)⟩ : QueryImpl Mixed Id) = mixedAnswers H P := by
    ext q
    cases q with
    | inl q => exact read_value a seed P q
    | inr b => rfl
  constructor
  · exact (evalWithAnswerFn_simulateQ _ _ _).trans (congrArg (fun impl => evalWithAnswerFn impl A) eqImpl)
  · unfold low
    rw [runLog_simulateQ,eqImpl,List.map_flatMap]
    apply List.flatMap_congr
    intro e _
    obtain ⟨q,v⟩ := e
    cases q with
    | inl q => simp only [lower,read,runLog_map,lift_trace,rawTrace]
    | inr block => rfl

def direct : QueryImpl PermSpec (OracleComp Mixed) := ⟨fun b => liftM (Mixed.query (.inr b))⟩

noncomputable def guard (produce : OracleComp Mixed (Option (HistoryAdaptiveFork.ChosenFile.Submission a seed))) :=
  (do
    let some r ← produce | return none
    let q := (HistoryAdaptiveFork.checkpoint a seed r.1,40)
    let observed ← liftM (Mixed.query (.inl q))
    let recomputed ← simulateQ direct (read a seed q)
    return if observed = recomputed then some r else none : OracleComp Mixed _)

theorem guard_value (P : Block → Block) (produce : OracleComp Mixed (Option (HistoryAdaptiveFork.ChosenFile.Submission a seed))) :
    evalWithAnswerFn (answers P) (simulateQ (lower a seed) (guard a seed produce)) =
      evalWithAnswerFn (answers P) (simulateQ (lower a seed) produce) := by
  rw [(mixed a seed P _).1,(mixed a seed P produce).1]
  let H := Duplex.oracle ⟨P⟩ (tag a seed)
  let M := mixedAnswers H P
  have comp (q : HistoryAddressResume.Spec.Domain) :
      evalWithAnswerFn M (simulateQ direct (read a seed q)) = H q.1 q.2 := by
    rw [evalWithAnswerFn_simulateQ]
    exact read_value a seed P q
  change evalWithAnswerFn M (guard a seed produce) = evalWithAnswerFn M produce
  simp only [guard,evalWithAnswerFn_bind]
  cases evalWithAnswerFn M produce with
  | none => rfl
  | some r =>
    simp only [evalWithAnswerFn_bind,evalWithAnswerFn_liftM_query,comp,evalWithAnswerFn_pure]
    have observed (q : HistoryAddressResume.Spec.Domain) : M (.inl q) = H q.1 q.2 := rfl
    rw [observed]
    exact ite_eq_left rfl

def callBound : Mixed.Domain → ℕ
  | .inl q => RoK.Duplex.calls Duplex.rate (q.1.map (Duplex.opOf (q := Q)))
  | .inr _ => 1

theorem trace_bound {T F α : Type} (P : T → F) {C : RoK.OracleComp T F α} {n : ℕ} (h : C.QueryBound n) :
    (C.trace P).length ≤ n := by
  induction h with
  | pure => simp [RoK.OracleComp.trace]
  | query next ih => exact Nat.succ_le_succ (ih _)

theorem calls (P : Block → Block) {α : Type} (A : OracleComp Mixed α) :
    (runLog (answers P) (simulateQ (lower a seed) A)).length ≤
      ((runLog (mixedAnswers (Duplex.oracle ⟨P⟩ (tag a seed)) P) A).map (fun e => callBound e.1)).sum := by
  have bound (q : Mixed.Domain) : (rawTrace a seed P q).length ≤ callBound q := by
    cases q with
    | inl q => exact trace_bound P (RoK.Duplex.queryBound_run _ _)
    | inr b => rfl
  have len := congrArg List.length (mixed a seed P A).2
  simp only [List.length_map,List.length_flatMap] at len
  rw [len]
  induction runLog (mixedAnswers (Duplex.oracle ⟨P⟩ (tag a seed)) P) A with
  | nil => rfl
  | cons e es ih => exact Nat.add_le_add (bound e.1) ih

end ProtogaLattice.Exec.IVC.CheckpointPermutation
