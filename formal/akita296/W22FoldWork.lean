import W22FoldRun

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger.Fold

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic

noncomputable section

open K30.Recursive K30.Walk.Core
open Exec.IVC.Lane.JointHistory (RunSpec)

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

private theorem length_le {e : ℕ} (r : RunSpec e) (a : List UInt8)
    (solve : K30.Walk.Solver (r.app.lane a).types)
    (k : ℕ) (p : Pending (r.app.lane a).types) :
    let out := measureLoop r.app a solve k p
    (K30.Joint.Walk.history r a out.1).length ≤ carried p + out.2 := by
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
        by_cases valid : check r.app a f o = true
        · simp only [valid, ite_true]
          let st := Pending.fold i z0 zi ws f
          let next := st.advance (scheme r.app a) (r.app.relation a) o
          refine (ih next).trans ?_
          rw [← Nat.add_assoc, Nat.add_right_comm]
          exact Nat.add_le_add_right (advance_le _ _ st o) _
        · simp only [valid, Bool.false_eq_true, ite_false]
          exact Nat.zero_le _

variable (R : Registry) (v : Folded) {bytes : ℕ} {Tape Coin : Type}
  (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Extractors R bytes Tape Coin) (x : Plan v P)
  (d : Draw v Coin) (a : Seed) (s : Supply) (z : Tape) (b : Bank R a bytes)

theorem successful_calls (r : LiveSchedule) (reg : Registered R r (some v))
    (got : Delivered R v parse p pad P x d a s z b r) (c : Fin 3) :
    (measured R v parse p pad P x d a s z b c).2 = (v.val c).val := by
  have len : (histories R v parse p pad P x d a s z b c).length = (v.val c).val + 1 :=
    congrFun (List.ofFn_injective (got.2.1.symm.trans reg.1)) c
  obtain ⟨same, bound⟩ := measured_spec R v parse p pad P x d a s z b c
  refine Nat.le_antisymm bound ?_
  unfold histories at len
  rw [← same] at len
  have h : (v.val c).val + 1 ≤ 1 + (measured R v parse p pad P x d a s z b c).2 := by
    rw [← len]
    unfold measured
    exact (length_le _ _ _ _ _).trans (Nat.add_le_add_right (start_le _ _ _ _) _)
  rwa [Nat.add_comm 1, Nat.add_le_add_iff_right] at h

end
end ProtogaLattice.Akita.Automatic.Ledger.Fold

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.successful_calls
