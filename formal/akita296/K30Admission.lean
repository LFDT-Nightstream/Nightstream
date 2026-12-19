import K30BundleWork
import K30Layout

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.K30

open Exec Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open CompressedSchedule
open NightstreamFPrime.Spec.Compression.Akita.K30Schedule (Registered)

attribute [local instance] Circuit.fact_nonSquare_v1

variable {e k : ℕ} (r : Registration e k)

def lengths (c : Fin k) := r.prior c + 1

def batchSteps : (i : r.Index) → Fin (r.count i) → ℕ
  | none => lengths r
  | some _ => fun _ => 1

structure Admitted : Prop where
  depth : ∀ c, lengths r c ≤ 64
  capacity : Layout.Eligible (lengths r)

namespace Admitted

variable {r} (h : Admitted r)

include h

theorem legal (i : r.Index) : ∀ j, 0 < batchSteps r i j ∧ batchSteps r i j ≤ 64 := by
  cases i with
  | none => exact fun j => ⟨Nat.succ_pos _, h.depth j⟩
  | some => exact fun _ => ⟨Nat.one_pos, (by decide : 1 ≤ 64)⟩

theorem eligible (i : r.Index) : Layout.Eligible (batchSteps r i) := by
  cases i with
  | none => exact h.capacity
  | some i =>
    have size := r.size_range i
    change Layout.Eligible (fun _ : Fin (r.size i) => 1)
    simp only [Layout.Eligible, longRuns, List.ofFn_const]
    have empty : (List.replicate (r.size i) (1 : ℕ)).filter (2 ≤ ·) = [] := by
      simp
    rw [empty, List.length_nil, ite_eq_left rfl]
    exact size

def chooseRow (steps : Fin k → ℕ) : Option Registered :=
  (pick (List.ofFn steps)).bind fun p => Registered.ofWidths p.1 p.2

theorem choice (i : r.Index) :
    ∃ a, chooseRow (batchSteps r i) = some a ∧ Layout.Selected a (batchSteps r i) := by
  obtain ⟨a, ha⟩ := (Layout.selection_iff _ (h.legal i)).mpr (h.eligible i)
  refine ⟨a, ?_, ha⟩
  unfold chooseRow
  rw [show pick _ = _ from ha, Option.bind_some]
  exact (Registered.ofWidths_iff ..).mpr rfl

def row (i : r.Index) : Registered :=
  (chooseRow (batchSteps r i)).get (by obtain ⟨a, found, _⟩ := h.choice i; rw [found]; rfl)

theorem selected (i : r.Index) : Layout.Selected (h.row i) (batchSteps r i) := by
  obtain ⟨a, found, ha⟩ := h.choice i
  have eq : h.row i = a := Option.get_of_eq_some _ found
  exact eq.symm ▸ ha

theorem arity : 0 < k ∧ k ≤ 32 := (h.selected none).size (h.legal none)

theorem long : (longRuns (List.ofFn (lengths r))).length ≤ 8 := by
  have cap := h.capacity.2
  split at cap
  · rename_i eq
    omega
  exact cap.2

omit h in
private theorem total_le (steps : List ℕ) (depth : ∀ n ∈ steps, n ≤ 64) :
    (steps.map (· - 1)).sum ≤ (longRuns steps).length * 63 := by
  induction steps with
  | nil => simp
  | cons n l ih =>
    have cap := depth n (List.mem_cons_self ..)
    have rest := ih (fun x hx => depth x (List.mem_cons_of_mem _ hx))
    simp only [longRuns, List.filter_cons, decide_eq_true_eq, List.map_cons, List.sum_cons] at *
    split
    · rw [List.length_cons]; omega
    · omega

theorem packet_limit : Fintype.card r.Index ≤ 17 := by
  have count := total_le (List.ofFn (lengths r)) (by
    intro n mem
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp mem
    exact h.depth i)
  have sum : ((List.ofFn (lengths r)).map (· - 1)).sum = r.total := by
    rw [List.map_ofFn, List.sum_ofFn]
    simp [lengths, Registration.total]
  rw [sum] at count
  have bound := h.long
  rw [Fintype.card_option, Fintype.card_fin, Registration.packets]
  omega

end Admitted
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Admitted.legal
#audit_axioms ProtogaLattice.Akita.K30.Admitted.eligible
#audit_axioms ProtogaLattice.Akita.K30.Admitted.choice
#audit_axioms ProtogaLattice.Akita.K30.Admitted.selected
#audit_axioms ProtogaLattice.Akita.K30.Admitted.arity
#audit_axioms ProtogaLattice.Akita.K30.Admitted.long
#audit_axioms ProtogaLattice.Akita.K30.Admitted.packet_limit
