import ProtogaLattice.Implementation.IVC.Verifier.Final
import ProtogaLattice.Proofs.Security.Evidence.Lane
import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold

open Protocols.IVC

variable {T : Types} {n : ℕ}

abbrev Trace (T : Types) (n : ℕ) := Fin (n + 1) → Input T × Output T

namespace Trace

variable (t : Trace T n) (final : HashInput T)

def expected : Fin (n + 1) → HashInput T :=
  Fin.snoc (fun i => (t i.succ).1.prior) final

def actual (i : Fin (n + 1)) := (t i).1.next (t i).2

def witnesses := List.ofFn fun i => (t i).1.witness

def mismatch (S : Scheme T) : Option (Fin (n + 1)) :=
  let _ : DecidableEq (HashInput T) := S.decEq
  (List.finRange (n + 1)).find? fun i => decide (actual t i ≠ expected t final i)

theorem mismatch_none (S : Scheme T) :
    mismatch t final S = none ↔ ∀ i, actual t i = expected t final i := by
  let _ : DecidableEq (HashInput T) := S.decEq
  simp [mismatch, List.find?_eq_none]

theorem mismatch_some (S : Scheme T) (i : Fin (n + 1)) (h : mismatch t final S = some i) :
    actual t i ≠ expected t final i := by
  let _ : DecidableEq (HashInput T) := S.decEq
  unfold mismatch at h
  have hit := List.find?_some h
  exact of_decide_eq_true hit

theorem index (count : final.iteration = n + 1)
    (matchAll : ∀ i, actual t i = expected t final i) (i : Fin (n + 1)) :
    (t i).1.key = final.key ∧ (t i).1.iteration = i.val ∧ (t i).1.z0 = final.z0 := by
  induction i using Fin.reverseInduction with
  | last =>
    have h := matchAll (Fin.last n)
    rw [expected, Fin.snoc_last] at h
    exact ⟨congrArg HashInput.key h, Nat.succ.inj ((congrArg HashInput.iteration h).trans count),
      congrArg HashInput.z0 h⟩
  | cast i ih =>
    have h := matchAll i.castSucc
    rw [expected, Fin.snoc_castSucc] at h
    exact ⟨(congrArg HashInput.key h).trans ih.1,
      Nat.succ.inj ((congrArg HashInput.iteration h).trans ih.2.1),
      (congrArg HashInput.z0 h).trans ih.2.2⟩

variable (S : Scheme T)

theorem run (transitions : ∀ i, S.Transition (t i).1 (t i).2)
    (adjacent : ∀ i : Fin n, (t i.castSucc).2.zNext = (t i.succ).1.zi) :
    S.ValidRun (t 0).1.zi (witnesses t) ∧
    (witnesses t).foldl S.step (t 0).1.zi = (t (Fin.last n)).2.zNext := by
  induction n with
  | zero =>
    rw [witnesses, List.ofFn_succ, List.ofFn_zero]
    exact ⟨⟨(transitions 0).1, trivial⟩, (transitions 0).2.1.symm⟩
  | succ n ih =>
    have tail := ih (fun i => t i.succ) (fun i => transitions i.succ) fun i => adjacent i.succ
    rw [witnesses, List.ofFn_succ, Scheme.ValidRun, List.foldl_cons,
      ← (transitions 0).2.1, show (t 0).2.zNext = (t (Fin.succ (0 : Fin (n+1)))).1.zi from adjacent 0]
    exact ⟨⟨(transitions 0).1, tail.1⟩, tail.2⟩

theorem predecessor (count : final.iteration = n + 1)
    (transitions : ∀ i, S.Transition (t i).1 (t i).2)
    (matchAll : ∀ i, actual t i = expected t final i) (i : Fin n) :
    let inp := (t i.succ).1
    S.out inp.fresh = S.hash (actual t i.castSucc) ∧
      S.verify final.key i.val (t i.castSucc).2.runningNext inp.fresh inp.proof =
        some (t i.succ).2.runningNext := by
  have h := matchAll i.castSucc
  rw [expected, Fin.snoc_castSucc] at h
  have acc : (t i.castSucc).2.runningNext = (t i.succ).1.running := congrArg HashInput.running h
  obtain ⟨key, iter, _⟩ := index t final count matchAll i.succ
  have next := (transitions i.succ).2.2.2.resolve_left fun base =>
    Nat.succ_ne_zero _ (iter.symm.trans base.1)
  rw [key, iter, Fin.val_succ, Nat.add_sub_cancel] at next
  rw [h, acc]
  exact next.2

theorem history (count : final.iteration = n + 1)
    (transitions : ∀ i, S.Transition (t i).1 (t i).2)
    (matchAll : ∀ i, actual t i = expected t final i) :
    (witnesses t).length = final.iteration ∧ S.ValidRun final.z0 (witnesses t) ∧
      (witnesses t).foldl S.step final.z0 = final.current := by
  have zero : (t 0).1.iteration = 0 := (index t final count matchAll 0).2.1
  have first : (t 0).1.zi = final.z0 := by
    have base := (transitions 0).2.2.2.resolve_right fun pos => by omega
    exact base.2.1.trans (index t final count matchAll 0).2.2
  have last := matchAll (Fin.last n)
  rw [expected, Fin.snoc_last] at last
  have ends : (t (Fin.last n)).2.zNext = final.current := congrArg HashInput.current last
  have ok := run t S transitions fun i => by
    have h := matchAll i.castSucc
    rw [expected, Fin.snoc_castSucc] at h
    exact congrArg HashInput.current h
  rw [first, ends] at ok
  exact ⟨List.length_ofFn.trans count.symm, ok⟩

end Trace

end ProtogaLattice.Exec.IVC.Lane.RecursiveFold

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Trace.history
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Trace.predecessor
