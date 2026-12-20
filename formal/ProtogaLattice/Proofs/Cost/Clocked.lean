import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime

/-! # TM2 output and transition count at a finite deadline -/

namespace ProtogaLattice.Protocols.IVC.Clocked

open Turing

private def haltBy (tm : FinTM2) (c : tm.Cfg) (used : ℕ) : ℕ → Option (tm.Cfg × ℕ)
  | 0 => if c.l.isNone then some (c, used) else none
  | u + 1 =>
    match tm.step c with
    | none => some (c, used)
    | some d => haltBy tm d (used + 1) u

private theorem haltBy_succ (tm : FinTM2) (c : tm.Cfg) (used : ℕ) {u : ℕ}
    (p : tm.Cfg × ℕ) (h : haltBy tm c used u = some p) :
    haltBy tm c used (u + 1) = some p := by
  induction u generalizing c used with
  | zero =>
    obtain ⟨l, v, s⟩ := c
    cases l <;> simp [haltBy] at h ⊢
    exact h
  | succ u ih =>
    rw [haltBy] at h ⊢
    cases e : tm.step c <;> simp only [e] at h ⊢
    · exact h
    · exact ih _ _ h

private theorem haltBy_le (tm : FinTM2) (c : tm.Cfg) (used : ℕ) {u : ℕ}
    (p : tm.Cfg × ℕ) (h : haltBy tm c used u = some p) : p.2 ≤ used + u := by
  induction u generalizing c used with
  | zero =>
    rw [haltBy] at h
    split at h
    · cases h
      exact le_rfl
    · contradiction
  | succ u ih =>
    rw [haltBy] at h
    split at h
    · cases h
      exact Nat.le_add_right _ _
    · exact (ih _ _ h).trans (by omega)

private theorem haltBy_reached (tm : FinTM2) (c : tm.Cfg) (used : ℕ) (out : List (tm.Γ tm.k₁))
    (n : ℕ) (h : (flip bind tm.step)^[n] (some c) = some (haltList tm out)) :
    haltBy tm c used n = some (haltList tm out, used + n) := by
  induction n generalizing c used with
  | zero =>
    have eq : c = haltList tm out := Option.some.inj h
    subst c
    rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply] at h
    change (flip bind tm.step)^[n] (tm.step c) = _ at h
    rw [haltBy]
    cases e : tm.step c with
    | none =>
      rw [e, Function.iterate_fixed (show flip bind tm.step none = none from rfl)] at h
      contradiction
    | some d =>
      rw [show used + n.succ = used + 1 + n by omega]
      exact ih d _ (e ▸ h)

/-- Return decoded output and transitions used on halting by U, or none on timeout. -/
def finish (M : TM2ComputableAux (Option Bool) Bool) (x tape : List Bool) (U : ℕ) :
    Option (List Bool × ℕ) :=
  let initial := initList M.tm ((machineInput x tape).map M.inputAlphabet.symm)
  (haltBy M.tm initial 0 U).map fun p => ((p.1.stk M.tm.k₁).map M.outputAlphabet, p.2)

theorem finish_mono {M x tape U V p} (ok : U ≤ V) (h : finish M x tape U = some p) :
    finish M x tape V = some p := by
  induction ok with
  | refl => exact h
  | step _ ih =>
    obtain ⟨c, hc, rfl⟩ := Option.map_eq_some_iff.mp ih
    exact Option.map_eq_some_iff.mpr ⟨c, haltBy_succ _ _ _ _ hc, rfl⟩

theorem finish_le {M x tape U p} (h : finish M x tape U = some p) : p.2 ≤ U := by
  obtain ⟨c, hc, rfl⟩ := Option.map_eq_some_iff.mp h
  simpa only [Nat.zero_add] using haltBy_le _ _ _ _ hc

theorem finish_timely {budget bits A} (C : ExpectedTime budget bits A) (x : List Bool)
    (r : Fin (bits x.length) → Bool) {U : ℕ} (ok : C.steps x r ≤ U) :
    ∃ k ≤ C.steps x r, finish C.machine x (List.ofFn r) U = some (A x r, k) := by
  obtain ⟨cert⟩ := C.computes x r
  refine ⟨cert.steps, cert.steps_le_m, finish_mono (cert.steps_le_m.trans ok) ?_⟩
  unfold finish
  dsimp only
  rw [haltBy_reached C.machine.tm _ 0 ((A x r).map C.machine.outputAlphabet.symm)
    cert.steps cert.evals_in_steps, Option.map_some]
  simp [haltList, List.map_map]

theorem finish_sound {budget bits A} (C : ExpectedTime budget bits A) (x : List Bool)
    (r : Fin (bits x.length) → Bool) {U : ℕ} {p : List Bool × ℕ}
    (h : finish C.machine x (List.ofFn r) U = some p) : p.1 = A x r := by
  obtain ⟨k, _, hk⟩ := finish_timely C x r (le_max_right U (C.steps x r))
  exact congrArg Prod.fst (Option.some.inj ((finish_mono (le_max_left _ _) h).symm.trans hk))

end ProtogaLattice.Protocols.IVC.Clocked
