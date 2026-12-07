import ProtogaLattice.Proofs.History.Checkpoint.Replay.ThirdPath.Retry

/-! # Resuming the selected oracle occurrence from the original prover path -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

open OracleComp OracleSpec HistoryCheckpointGame PFunctor.FreeM
open scoped ENNReal
attribute [local instance] measure

variable (a : Application) (seed : List UInt8) (k : ℕ)
variable (driver : OracleComp Spec (Option (Report a seed k)))

abbrev First := PFunctor.FreeM.Path driver.withQueryLog

noncomputable def selected (cf : Trace a seed k → Option (Fin (k+1))) (path : First a seed k driver) : OracleComp Spec (Option (Trace a seed k × Trace a seed k)) :=
  let main := driver.withQueryLog
  match cf (PFunctor.FreeM.output main path) with
  | none => pure none
  | some slot =>
    match Cursor.locateAt? (P := Spec.toPFunctor) target main path slot.val with
    | none => pure none
    | some found => PFunctor.FreeM.map (classifyForkView main (fun _ => k) target cf slot) found.fork

theorem selected_law (cf : Trace a seed k → Option (Fin (k+1))) : contextFork driver.withQueryLog (fun _ => k) target cf =
    (replayFirstPath driver.withQueryLog >>= selected a seed k driver cf) := by
  rw [contextFork_eq_bind_withPath]
  apply congrArg (PFunctor.FreeM.bind (PFunctor.FreeM.withPath driver.withQueryLog))
  funext path
  unfold selected
  dsimp only
  cases h : cf (PFunctor.FreeM.output driver.withQueryLog path) with
  | none => rfl
  | some s =>
    dsimp only
    cases Cursor.locateAt? (P := Spec.toPFunctor) target driver.withQueryLog path s.val <;> rfl

noncomputable abbrev resume := selected a seed k driver (check a seed k)

theorem resume_law : experiment a seed k driver =
    (replayFirstPath driver.withQueryLog >>= resume a seed k driver) :=
  selected_law a seed k driver (check a seed k)

theorem original (path : First a seed k driver) {t u : Trace a seed k}
    (ok : some (t,u) ∈ support (resume a seed k driver path)) :
    t = PFunctor.FreeM.output driver.withQueryLog path := by
  dsimp only [resume,selected] at ok
  split at ok
  · cases eq_of_mem_support_pure none ok
  · rename_i slot sel
    split at ok
    · cases eq_of_mem_support_pure none ok
    · rename_i found located
      rw [found.fork_eq_map_complete,← PFunctor.FreeM.comp_map] at ok
      obtain ⟨other,_,win⟩ := mem_support_map_peel _ _ ok
      simp only [Function.comp_apply,classifyForkView] at win
      split at win
      · contradiction
      split at win
      · obtain ⟨eq,_⟩ := Prod.mk.inj (Option.some.inj win)
        exact eq.trans (congrArg (PFunctor.FreeM.output _) found.path_eq)
      · contradiction

variable {ι β : Type} {S : OracleSpec ι}

def retryFrom (attempt : OracleComp S (Option β)) : ℕ → OracleComp S (Option β)
  | 0 => pure none
  | n+1 => do
    match ← attempt with
    | none => retryFrom attempt n
    | some v => pure (some v)

theorem retry_none [AnswerMeasure S] (attempt : OracleComp S (Option β)) (n : ℕ) :
    Pr{let r ← retryFrom attempt n}[r = none] = Pr{let r ← attempt}[r = none]^n := by
  induction n with
  | zero => simp [retryFrom]
  | succ n ih =>
    let cont : Option β → OracleComp S (Option β) := fun x => match x with | none => retryFrom attempt n | some v => pure (some v)
    change Pr{let r ← attempt >>= cont}[r = none] = _
    have only (x) (_ : x ∈ support attempt) (hit : none ∈ support (cont x)) : x = none := by
      cases x with
      | none => rfl
      | some v => cases eq_of_mem_support_pure (some v) hit
    rw [prEvent_bind_eq_mul_of_unique attempt cont none none only]
    change _ * Pr{let r ← retryFrom attempt n}[r = none] = _
    rw [ih,pow_succ,mul_comm]

theorem retry_retained (attempt : OracleComp S (Option β)) {n : ℕ} {v : β}
    (ok : some v ∈ support (retryFrom attempt n)) : some v ∈ support attempt := by
  induction n with
  | zero => cases eq_of_mem_support_pure none ok
  | succ n ih =>
    obtain ⟨o,first,next⟩ := mem_support_bind_peel _ _ ok
    cases o with
    | none => exact ih next
    | some x =>
      obtain rfl := Option.some.inj (eq_of_mem_support_pure (some x) next)
      exact first

theorem fixed_path_retries (path : First a seed k driver) (n : ℕ) :
    let attempt := resume a seed k driver path
    Pr{let out ← retryFrom attempt n}[out = none] = Pr{let out ← attempt}[out = none]^n ∧
      ∀ t u, some (t,u) ∈ support (retryFrom attempt n) →
        t = PFunctor.FreeM.output driver.withQueryLog path ∧ Retry.ready a seed k (some (t,u)) := by
  refine ⟨retry_none _ _,?_⟩
  intro t u ok
  have retained := retry_retained _ ok
  refine ⟨original a seed k driver path retained,Retry.ready_of_third a seed k _ ?_⟩
  apply third_ready_of_fork a seed k driver
  rw [resume_law]
  exact (mem_support_bind_iff _ _ _).mpr ⟨path,mem_support_replayFirstPath _ path,retained⟩

section LogReadback

variable {P : PFunctor} [DecidableEq P.A] {β : Type}

def pathOfLog : (log : List P.Idx) → (main : PFunctor.FreeM P β) → Option (PFunctor.FreeM.Path main)
  | [], .pure _ => some ⟨⟩
  | [], .liftBind _ _ => none
  | _ :: _, .pure _ => none
  | ⟨q',v⟩ :: rest, .liftBind q next =>
    if h : q' = q then
      let answer := h ▸ v
      (pathOfLog rest (next answer)).map fun tail => ⟨answer,tail⟩
    else none

theorem path_roundtrip (main : PFunctor.FreeM P β) (path : PFunctor.FreeM.Path main) :
    pathOfLog (Path.trace main path).toList main = some path := by
  induction main with
  | pure x => cases path; rfl
  | lift_bind q next ih =>
    obtain ⟨v,tail⟩ := path
    change pathOfLog (⟨q,v⟩ :: (Path.trace (next v) tail).toList) (.liftBind q next) = _
    simp only [pathOfLog]
    exact congrArg (Option.map (fun p => (⟨v,p⟩ : (PFunctor.FreeM.liftBind q next).Path))) (ih v tail)

theorem path_readback (log : List P.Idx) (main : PFunctor.FreeM P β) (path : PFunctor.FreeM.Path main)
    (read : pathOfLog log main = some path) : (Path.trace main path).toList = log := by
  induction log generalizing main with
  | nil => cases main <;> simp_all [pathOfLog]
  | cons e rest ih =>
    cases main with
    | pure => simp [pathOfLog] at read
    | liftBind q next =>
      rcases e with ⟨q',v⟩
      by_cases same : q' = q
      · subst q'
        cases hit : pathOfLog rest (next v) with
        | none => simp [pathOfLog,hit] at read; cases read
        | some tail =>
          simp [pathOfLog,hit] at read
          cases Option.some.inj read
          exact congrArg (⟨q,v⟩ :: ·) (ih _ _ hit)
      · simp [pathOfLog,same] at read

variable (a : Application) (seed : List UInt8) (k : ℕ)
variable (driver : OracleComp Spec (Option (Report a seed k)))

noncomputable def retryLog (log : QueryLog Spec) (n : ℕ) : OracleComp Spec (Option (Trace a seed k × Trace a seed k)) :=
  match pathOfLog (P := Spec.toPFunctor) log driver.withQueryLog with
  | none => pure none
  | some path => retryFrom (resume a seed k driver path) n

theorem replay_record (path : First a seed k driver) (n : ℕ) :
    let t := PFunctor.FreeM.output driver.withQueryLog path
    Pr{let r ← retryLog a seed k driver t.2 n}[r = none] =
        Pr{let r ← resume a seed k driver path}[r = none]^n ∧
      ∀ x y, some (x,y) ∈ support (retryLog a seed k driver t.2 n) →
        x = t ∧ Retry.ready a seed k (some (x,y)) := by
  intro t
  have history : t.2 = (Path.trace driver.withQueryLog path).toList := by
    apply withQueryLog_self_log_eq driver
    exact replayPathResult_mem_support_replayFirstRun _ path (mem_support_replayFirstPath _ path)
  simp only [retryLog,history,path_roundtrip]
  exact fixed_path_retries a seed k driver path n

theorem observed_retries (t : Trace a seed k) (seen : t ∈ support driver.withQueryLog) (n : ℕ) :
    Pr{let r ← retryLog a seed k driver t.2 n}[r = none] =
        Pr{let r ← retryLog a seed k driver t.2 1}[r = none]^n ∧
      ∀ x y, some (x,y) ∈ support (retryLog a seed k driver t.2 n) →
        x = t ∧ Retry.ready a seed k (some (x,y)) := by
  let main := driver.withQueryLog
  have same : (PFunctor.FreeM.output main <$> replayFirstPath main : OracleComp Spec _) = main :=
    PFunctor.FreeM.map_output_withPath main
  change t ∈ support main at seen
  rw [← same] at seen
  obtain ⟨path,_,rfl⟩ := mem_support_map_peel _ _ seen
  obtain ⟨rate,keep⟩ := replay_record a seed k driver path n
  have single := (replay_record a seed k driver path 1).1
  rw [pow_one] at single
  exact ⟨rate.trans (congrArg (· ^ n) single.symm),keep⟩

end LogReadback

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
