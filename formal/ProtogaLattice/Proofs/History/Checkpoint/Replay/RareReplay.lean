import ProtogaLattice.Proofs.History.Checkpoint.Replay.Resume

/-! # Frequency and exhaustion bounds for hard-to-replay first files -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

open OracleComp OracleSpec HistoryCheckpointGame PFunctor.FreeM
open scoped ENNReal
attribute [local instance] measure

variable (a : Application) (seed : List UInt8) (k : ℕ)
variable (driver : OracleComp Spec (Option (Report a seed k)))

variable (keep : Trace a seed k → Bool)

noncomputable def restrict (t : Trace a seed k) := if keep t then check a seed k t else none

theorem selected_le (path : First a seed k driver) :
    Pr{let out ← selected a seed k driver (restrict a seed k keep) path}[out.isSome] ≤
      Pr{let out ← resume a seed k driver path}[out.isSome] := by
  unfold resume selected
  dsimp only
  by_cases eligible : keep (PFunctor.FreeM.output driver.withQueryLog path) = true
  · simp only [restrict,show keep (PFunctor.FreeM.output driver.withQueryLog path) = true from eligible,↓reduceIte]
    cases first : check a seed k (PFunctor.FreeM.output driver.withQueryLog path) with
    | none => rfl
    | some j =>
      dsimp only
      cases loc : Cursor.locateAt? (P := Spec.toPFunctor) target driver.withQueryLog path j.val with
      | none => rfl
      | some found =>
        change Pr{let v ← (classifyForkView driver.withQueryLog (fun _ => k) target (restrict a seed k keep) j <$> ofFreeM (spec := Spec) found.fork)}[v.isSome] ≤
          Pr{let v ← (classifyForkView driver.withQueryLog (fun _ => k) target (check a seed k) j <$> ofFreeM (spec := Spec) found.fork)}[v.isSome]
        rw [prEvent_map,prEvent_map]
        apply prEvent_mono
        intro view hit
        by_cases left : keep (PFunctor.FreeM.output driver.withQueryLog view.firstPath) = true <;>
          by_cases right : keep (PFunctor.FreeM.output driver.withQueryLog view.secondPath) = true <;>
          simp_all [classifyForkView,restrict]
  · have no : keep (PFunctor.FreeM.output driver.withQueryLog path) = false := Bool.eq_false_iff.mpr eligible
    simp [restrict,no]

theorem select_empty (cf : Trace a seed k → Option (Fin (k+1))) (path : First a seed k driver)
    (no : cf (PFunctor.FreeM.output driver.withQueryLog path) = none) :
    selected a seed k driver cf path = pure none := by simp [selected,no]

noncomputable def replayChance (t : Trace a seed k) : ℝ≥0∞ :=
  match pathOfLog (P := Spec.toPFunctor) t.2 driver.withQueryLog with
  | none => 0
  | some path => Pr{let out ← resume a seed k driver path}[out.isSome]

theorem chance_of_path (path : First a seed k driver) :
    replayChance a seed k driver (PFunctor.FreeM.output driver.withQueryLog path) =
      Pr{let out ← resume a seed k driver path}[out.isSome] := by
  have history : (PFunctor.FreeM.output driver.withQueryLog path).2 = (Path.trace driver.withQueryLog path).toList := by
    apply withQueryLog_self_log_eq driver
    exact replayPathResult_mem_support_replayFirstRun _ path (mem_support_replayFirstPath _ path)
  simp only [replayChance,history,path_roundtrip]

open Classical in
noncomputable def rare (τ : ℝ≥0∞) (t : Trace a seed k) : Bool :=
  decide (replayChance a seed k driver t ≤ τ)

noncomputable abbrev rareSelect (τ : ℝ≥0∞) := restrict a seed k (rare a seed k driver τ)

noncomputable def rareMass (τ : ℝ≥0∞) : ℝ≥0∞ :=
  Pr{let t ← driver.withQueryLog}[(rareSelect a seed k driver τ t).isSome]

theorem rare_upper (τ : ℝ≥0∞) :
    Pr{let r ← contextFork driver.withQueryLog (fun _ => k) target (rareSelect a seed k driver τ)}[r.isSome] ≤
      rareMass a seed k driver τ * τ := by
  let main := driver.withQueryLog
  let cf := rareSelect a seed k driver τ
  rw [selected_law]
  have observed : (PFunctor.FreeM.output main <$> replayFirstPath main : OracleComp Spec _) = main :=
    PFunctor.FreeM.map_output_withPath main
  have prob : Pr{let path ← replayFirstPath main}[(cf (PFunctor.FreeM.output main path)).isSome] =
      rareMass a seed k driver τ := by
    rw [← prEvent_map (replayFirstPath main) (PFunctor.FreeM.output main) (fun t => (cf t).isSome = true),observed]
    rfl
  rw [← prob]
  apply prEvent_bind_le_prEvent_mul_of_forall_le
  · intro path yes
    apply (selected_le a seed k driver (rare a seed k driver τ) path).trans
    rw [← chance_of_path]
    by_contra! exceeds
    have no : rare a seed k driver τ (PFunctor.FreeM.output main path) = false := by simpa [rare] using exceeds
    simp [cf,rareSelect,restrict,no] at yes
  · intro path no
    have empty : cf (PFunctor.FreeM.output main path) = none := by simpa using no
    rw [select_empty a seed k driver cf path empty]
    simp

theorem rare_bound (τ : ℝ≥0∞) :
    rareMass a seed k driver τ ≤ ((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) := by
  let cf := rareSelect a seed k driver τ
  have reach : PathCfReachable driver.withQueryLog (fun _ => k) target cf := by
    intro path s won
    apply reachable a seed k driver path s
    dsimp only [cf,rareSelect,restrict] at won
    split at won <;> simp_all
  have lower := le_prEvent_isSome_contextFork driver.withQueryLog (fun _ => k) target cf reach
  let m := rareMass a seed k driver τ
  have lower' : m * (m / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let r ← contextFork driver.withQueryLog (fun _ => k) target cf}[r.isSome] := by
    simpa [m,rareMass,← prEvent_isSome_eq_sum,cf,Spec,target,HistoryFoldFork.Index] using lower
  have sandwich := lower'.trans (rare_upper a seed k driver τ)
  change m ≤ _
  by_cases zero : m = 0
  · simp [zero]
  have finite : m ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top (prEvent_le_one _)
  have divided := (ENNReal.mul_le_mul_iff_right zero finite).mp sandwich
  have sum := tsub_le_iff_right.mp divided
  rw [mul_comm]
  exact (ENNReal.div_le_iff (by simp) (by simp)).mp sum

noncomputable def missed (n : ℕ) (t : Trace a seed k) : OracleComp Spec Bool :=
  if (check a seed k t).isSome then Option.isNone <$> retryLog a seed k driver t.2 n else pure false

theorem frequent (τ : ℝ≥0∞) (n : ℕ) (path : First a seed k driver)
    (outside : ¬ (rareSelect a seed k driver τ (PFunctor.FreeM.output driver.withQueryLog path)).isSome) :
    Pr{let b ← missed a seed k driver n (PFunctor.FreeM.output driver.withQueryLog path)}[b = true] ≤
      (1-τ)^n := by
  let t := PFunctor.FreeM.output driver.withQueryLog path
  change ¬ (rareSelect a seed k driver τ t).isSome at outside
  change Pr{let b ← missed a seed k driver n t}[b = true] ≤ _
  by_cases yes : (check a seed k t).isSome
  · have heavy : τ < replayChance a seed k driver t := by
      by_contra! low
      simp [rareSelect,restrict,rare,low,yes] at outside
    have bound := (chance_of_path a seed k driver path) ▸ heavy
    simp only [missed,yes,↓reduceIte,prEvent_map]
    simp only [Option.isNone_iff_eq_none]
    rw [(replay_record a seed k driver path n).1]
    apply pow_le_pow_left'
    have complement := prEvent_not_eq_one_sub (resume a seed k driver path) (fun out => out.isSome = true)
    simp only [Option.not_isSome_iff_eq_none] at complement
    rw [complement]
    exact tsub_le_tsub_left bound.le _
  · simp [missed,yes]

theorem exhaustion (τ : ℝ≥0∞) (n : ℕ) :
    Pr{let b ← driver.withQueryLog >>= missed a seed k driver n}[b = true] ≤
      ((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^n := by
  let main := driver.withQueryLog
  have law : (PFunctor.FreeM.output main <$> replayFirstPath main : OracleComp Spec _) = main :=
    PFunctor.FreeM.map_output_withPath main
  have h := prEvent_bind_le_prEvent_add_mul_prEvent_not (replayFirstPath main)
    (fun path => missed a seed k driver n (PFunctor.FreeM.output main path))
    (fun path => (rareSelect a seed k driver τ (PFunctor.FreeM.output main path)).isSome)
    (· = true) (frequent a seed k driver τ n)
  have massEq : Pr{let path ← replayFirstPath main}[(rareSelect a seed k driver τ (PFunctor.FreeM.output main path)).isSome] =
      rareMass a seed k driver τ := by
    rw [← prEvent_map (replayFirstPath main) (PFunctor.FreeM.output main)
      (fun t => (rareSelect a seed k driver τ t).isSome = true),law]
    rfl
  rw [massEq] at h
  have same : (replayFirstPath main >>= fun path => missed a seed k driver n (PFunctor.FreeM.output main path)) =
      (main >>= missed a seed k driver n) := by
    calc
      _ = ((PFunctor.FreeM.output main <$> replayFirstPath main) >>= missed a seed k driver n) := by rw [bind_map_left]
      _ = _ := congrArg (· >>= missed a seed k driver n) law
  rw [same] at h
  exact h.trans (add_le_add (rare_bound a seed k driver τ) (mul_le_of_le_one_right (by positivity) (prEvent_le_one _)))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
