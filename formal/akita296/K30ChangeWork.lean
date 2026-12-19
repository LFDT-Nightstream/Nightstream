import K30ChangeReports
import K30RecursiveWork

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.K30.Change.Walk

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane AdaptiveFoldGame
open K30.Walk

attribute [local instance] Circuit.fact_nonSquare_v1

open K30.Recursive K30.Walk.Core

private def carried {T : Types} : Pending T → ℕ
  | .fold _ _ _ ws _ => ws.length
  | .done (.history ws) => ws.length
  | _ => 0

private theorem advance_le {T : Types} (S : Scheme T) (R : Protocols.IVC.Relations T)
    (p : Pending T) (o : K30.Walk.Answer T) :
    carried (p.advance S R o) ≤ carried p + 1 := by
  cases p with
  | done e => exact Nat.le_succ _
  | fold i z0 zi ws f =>
    rcases o with ⟨W, w⟩ | h
    · simp only [Pending.advance]
      split
      · split <;> exact le_rfl
      · exact Nat.zero_le _
    · exact Nat.zero_le _

private theorem start_le {T : Types} (S : Scheme T) (R : Protocols.IVC.Relations T)
    (ext : ℕ → T.Running → T.Fresh → Unit → T.RunningWitness × T.FreshWitness) (c : Claim T Unit) :
    carried (Pending.startSplit S R ext c) ≤ 1 := by
  unfold Pending.startSplit
  cases c.proof with
  | none => exact Nat.zero_le _
  | some _ => exact advance_le _ _ _ _

variable (a : Application) (seed : List UInt8) (prior : ℕ)
local notation "T" => LaneIVC.types (a.lane seed)
local notation "R" => AdaptiveFoldGame.Application.relation a seed
local notation "Terminal" => RunProof (ℓ₀ := 6) (a.lane seed)

private theorem length_le
    (solve : K30.Walk.Solver T)
    (k : ℕ) (p : Pending T) :
    let out := measureLoop a seed solve k p
    (history a seed out.1).length ≤ carried p + out.2 := by
  induction k generalizing p with
  | zero =>
    cases p with
    | done e => cases e <;> exact le_rfl
    | fold => exact Nat.zero_le _
  | succ k ih =>
    cases p with
    | done e => cases e <;> exact le_rfl
    | fold i z0 zi ws f =>
      simp only [measureLoop]
      cases solve f with
      | none => exact Nat.zero_le _
      | some o =>
        by_cases valid : check a seed f o = true
        · simp only [valid, ite_true]
          let st := Pending.fold i z0 zi ws f
          let next := st.advance (scheme a seed) R o
          refine (ih next).trans ?_
          rw [← Nat.add_assoc, Nat.add_right_comm]
          exact Nat.add_le_add_right (advance_le _ _ st o) _
        · simp only [valid, Bool.false_eq_true, ite_false]
          exact Nat.zero_le _

def measured (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness)
    (solver : Solver T) : Result T × ℕ :=
  let p := Pending.startSplit (P := Unit) (Core.scheme a seed) R (fun _ _ _ _ => (W, w)) (terminal.claim ())
  measureLoop a seed solver prior p

theorem measured_spec (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T) :
    (measured a seed prior terminal W w solver).1 = run a seed prior terminal W w solver ∧
    (measured a seed prior terminal W w solver).2 ≤ prior :=
  measureLoop_spec a seed solver prior _

theorem calls_of_length (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (len : (history a seed (run a seed prior terminal W w solver)).length = prior + 1) :
    (measured a seed prior terminal W w solver).2 = prior := by
  obtain ⟨same, bound⟩ := measured_spec a seed prior terminal W w solver
  refine Nat.le_antisymm bound ?_
  rw [← same] at len
  have h : prior + 1 ≤ 1 + (measured a seed prior terminal W w solver).2 := by
    rw [← len]
    unfold measured
    exact (length_le _ _ _ _ _).trans (Nat.add_le_add_right (start_le _ _ _ _) _)
  rwa [Nat.add_comm 1, Nat.add_le_add_iff_right] at h

theorem successful_calls (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (ok : Recovered a seed prior terminal (run a seed prior terminal W w solver)) :
    (measured a seed prior terminal W w solver).2 = prior :=
  calls_of_length a seed prior terminal W w solver ok.1

end ProtogaLattice.Akita.K30.Change.Walk

#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.measured
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.measured_spec
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.calls_of_length
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.successful_calls
