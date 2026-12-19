import W22FoldSampler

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

variable (R : Registry) (v : Folded) {bytes : ℕ} {Tape Coin : Type}
  (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Extractors R bytes Tape Coin) (x : Plan v P)
  (c : Fin 3) (k : Fin (v.val c).val) (u : P.Code c)

def Failed (a : Seed) (claim : Option (FoldClaim (LaneTypes R c a)))
    (solve : K30.Walk.Solver (LaneTypes R c a)) : Prop :=
  let A := (R.run c).app
  let seed := List.ofFn a
  ∃ f, claim = some f ∧ f.Accepted (A.scheme seed) (A.relation seed) ∧
    ∀ w, solve f = some w → ¬ f.Extracted (A.relation seed) w

def trial (d : Draw v Coin) (coin : Coin) : Event R bytes Tape := fun a s z b =>
  Failed R c a (request R v parse p pad P x d a s z b c k) (call R p P a s z b c u coin)

def failureAt (i : Slot v) (d : Draw v Coin) : Event R bytes Tape :=
  trial R v parse p pad P x i.1 i.2 (x i.1 i.2) d (d i)

variable [Fintype Tape] [Fintype Coin]

def risk : ℝ := 𝔼 d, 𝔼 coin, chance R (trial R v parse p pad P x c k u d coin)

/-- Nightstream's fixed-fold premise follows the role of HyperNova Assumption 1
(ePrint 2023/573, extended version, pp. 15–16 and 22). One code precedes all seeds
and draws. Its loss counts accepted folds where both extraction and a break fail. -/
def Knowledge (ε : ℝ) : Prop :=
  ∀ y : Plan v P, ∀ j l, ∃ code, risk R v parse p pad P y j l code ≤ ε

theorem risk_congr (y : Plan v P) (same : ∀ j, k < j → x c j = y c j) :
    risk R v parse p pad P x c k u = risk R v parse p pad P y c k u := by
  unfold risk
  refine Finset.expect_congr rfl fun d _ => Finset.expect_congr rfl fun coin _ => ?_
  apply congrArg (chance R)
  funext a s z b
  unfold trial
  rw [request_congr R v parse p pad P x d a s z b c y d k same (fun _ _ => rfl)]

theorem fresh_risk [Nonempty Coin] (i : Slot v) :
    (𝔼 d, chance R (failureAt R v parse p pad P x i d)) =
      risk R v parse p pad P x i.1 i.2 (x i.1 i.2) := by
  obtain ⟨j, l⟩ := i
  rw [K30.Families.resample ⟨j,l⟩]
  refine Finset.expect_congr rfl fun d _ => Finset.expect_congr rfl fun coin _ => ?_
  apply congrArg (chance R)
  funext a s z b
  simp only [failureAt, trial, request_update, Function.update_self]

theorem select [Nonempty Coin] {ε : ℝ} (knowledge : Knowledge R v parse p pad P ε) :
    ∃ y : Plan v P, ∀ i, (𝔼 d, chance R (failureAt R v parse p pad P y i d)) ≤ ε := by
  obtain ⟨y, each⟩ := K30.Stage.assembleFor (ι := Fin 3) (fun j => (v.val j).val) (fun j => (v.val j).isLt)
    P.Code P.idle (fun a j l code => risk R v parse p pad P a j l code ≤ ε)
    (fun a b j l code agree => by rw [risk_congr R v parse p pad P a j l code b agree]) knowledge
  exact ⟨y, fun i => (fresh_risk R v parse p pad P y i).trans_le (each i.1 i.2)⟩

def count (v : Folded) := ∑ j, (v.val j).val

theorem slot_count : Fintype.card (Slot v) = count v := by
  simp only [Slot, Fintype.card_sigma, Fintype.card_fin, count]

theorem count_le : count v ≤ 189 := by
  refine (Finset.sum_le_sum (s := Finset.univ) (g := fun _ : Fin 3 => 63)
    fun j _ => Nat.le_of_lt_succ (v.val j).isLt).trans ?_
  decide

def anyFailure (d : Draw v Coin) : Event R bytes Tape :=
  fun a s z b => ∃ i, failureAt R v parse p pad P x i d a s z b

theorem union_le {ε : ℝ} (each : ∀ i, (𝔼 d, chance R (failureAt R v parse p pad P x i d)) ≤ ε) :
    (𝔼 d, chance R (anyFailure R v parse p pad P x d)) ≤ count v * ε := by
  refine (Finset.expect_le_expect fun d _ =>
    union_fin R (fun i => failureAt R v parse p pad P x i d)).trans ?_
  rw [Finset.expect_sum_comm]
  refine (Finset.sum_le_sum fun i _ => each i).trans ?_
  rw [Finset.sum_const, Finset.card_univ, slot_count, nsmul_eq_mul]

end
end ProtogaLattice.Akita.Automatic.Ledger.Fold

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.Failed
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.trial
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.risk
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.Knowledge
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.risk_congr
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.fresh_risk
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.select
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.slot_count
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.count_le
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.union_le
