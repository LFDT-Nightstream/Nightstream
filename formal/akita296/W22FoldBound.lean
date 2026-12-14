import W22FoldReduction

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
  (P : Extractors R bytes Tape Coin)
  [Fintype Tape] [Nonempty Tape]

theorem loss_at (y : Plan v P) (d : Draw v Coin) (r : LiveSchedule)
    (registered : Registered R r (some v)) (budget : Budget R p) :
    chance R (failure R v parse p pad P y d r) ≤
      1 / 2^32 + (foldedAdvantage R parse p pad +
      (chance R (collision R v parse p pad P y d) + (chance R (binding R v parse p pad P y d) +
      chance R (anyFailure R v parse p pad P y d)))) := by
  rw [← folded_matrix]
  refine (mono R (fun t u w b => reduce R v parse p pad P y d t u w b r registered)).trans ?_
  refine (union R _ _).trans (add_le_add (miss_at R parse p pad (some v) budget) ?_)
  refine (union R _ _).trans (add_le_add le_rfl ?_)
  exact (union R _ _).trans (add_le_add le_rfl (union R _ _))

variable [Fintype Coin] [Nonempty Coin]

theorem reduction (budget : Budget R p) {ε : ℝ} (knowledge : Knowledge R v parse p pad P ε) :
    ∃ y : Plan v P, ∀ r, Registered R r (some v) →
      chance R (forgery R r parse p) ≤ (𝔼 d, chance R (failure R v parse p pad P y d r)) ∧
      (𝔼 d, chance R (failure R v parse p pad P y d r)) ≤
        1 / 2^32 + (foldedAdvantage R parse p pad +
        ((𝔼 d, chance R (collision R v parse p pad P y d)) +
        ((𝔼 d, chance R (binding R v parse p pad P y d)) + count v * ε))) := by
  obtain ⟨y, each⟩ := select R v parse p pad P knowledge
  refine ⟨y, fun r registered => ⟨?_, ?_⟩⟩
  · exact Finset.le_expect Finset.univ_nonempty fun d _ =>
      mono R (false_implies_failure R v parse p pad P y d · · · · r)
  · refine (Finset.expect_le_expect fun d _ => loss_at R v parse p pad P y d r registered budget).trans ?_
    simp only [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]
    exact add_le_add le_rfl (add_le_add le_rfl (add_le_add le_rfl
      (add_le_add le_rfl (union_le R v parse p pad P y each))))

def allowance (v : Folded) : ℝ := 1 / 2^32 + (512 + 2 * (count v : ℝ)) / 2^20

theorem allowance_le : allowance v ≤ 1 / 2^32 + 890 / 2^20 := by
  have h : (count v : ℝ) ≤ 189 := by exact_mod_cast count_le v
  unfold allowance
  linarith

theorem ten (budget : Budget R p)
    (akita : foldedAdvantage R parse p pad ≤ 1 / 2^12)
    (knowledge : Knowledge R v parse p pad P (1 / 2^19))
    (msis : ∀ y, (𝔼 d, chance R (binding R v parse p pad P y d)) ≤ 1 / 2^13)
    (hash : ∀ y, (𝔼 d, chance R (collision R v parse p pad P y d)) ≤ 1 / 2^13) :
    ∃ y : Plan v P, ∀ r, Registered R r (some v) →
      chance R (forgery R r parse p) ≤ (𝔼 d, chance R (failure R v parse p pad P y d r)) ∧
      (𝔼 d, chance R (failure R v parse p pad P y d r)) ≤ allowance v ∧
      allowance v ≤ 1 / 2^32 + 890 / 2^20 ∧ (1 : ℝ) / 2^32 + 890 / 2^20 < 1 / 2^10 ∧
      Work R parse p pad (some v) ∧
      (∀ d a s z b, (∑ c, (measured R v parse p pad P y d a s z b c).2) ≤ count v) ∧
      count v ≤ 189 := by
  obtain ⟨y, all⟩ := reduction R v parse p pad P budget knowledge
  refine ⟨y, fun r registered => ⟨(all r registered).1, ?_, allowance_le v, by norm_num,
    resources R parse p pad (some v) budget,
    fun d a s z b => calls_le R v parse p pad P y d a s z b, count_le v⟩⟩
  refine ((all r registered).2.trans (add_le_add le_rfl
    (add_le_add akita (add_le_add (hash y) (add_le_add (msis y) le_rfl))))).trans ?_
  unfold allowance
  exact le_of_eq (by ring)

def three : Folded := ⟨![2, 0, 0], ⟨0, by decide⟩⟩

theorem three_counts : List.ofFn (steps (some three)) = [3, 1, 1] ∧ count three = 2 := by
  decide

theorem three_ten (budget : Budget R p)
    (akita : foldedAdvantage R parse p pad ≤ 1 / 2^12)
    (knowledge : Knowledge R three parse p pad P (1 / 2^19))
    (msis : ∀ y, (𝔼 d, chance R (binding R three parse p pad P y d)) ≤ 1 / 2^13)
    (hash : ∀ y, (𝔼 d, chance R (collision R three parse p pad P y d)) ≤ 1 / 2^13) :
    ∃ y : Plan three P, ∀ r, Registered R r (some three) →
      chance R (forgery R r parse p) ≤ (𝔼 d, chance R (failure R three parse p pad P y d r)) ∧
      (𝔼 d, chance R (failure R three parse p pad P y d r)) ≤ 1 / 2^32 + 516 / 2^20 ∧
      (1 : ℝ) / 2^32 + 516 / 2^20 < 1 / 2^10 ∧ Work R parse p pad (some three) ∧
      ∀ d a s z b, (∑ c, (measured R three parse p pad P y d a s z b c).2) ≤ 2 := by
  obtain ⟨y, all⟩ := ten R three parse p pad P budget akita knowledge msis hash
  refine ⟨y, fun r registered => ?_⟩
  obtain ⟨original, bound, _, _, work, calls, _⟩ := all r registered
  refine ⟨original, ?_, by norm_num, work, ?_⟩
  · simpa only [allowance, three_counts.2, Nat.cast_ofNat, show (512 : ℝ) + 2 * 2 = 516 by norm_num] using bound
  · simpa only [three_counts.2] using calls

end
end ProtogaLattice.Akita.Automatic.Ledger.Fold

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.loss_at
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.reduction
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.allowance_le
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.ten
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.three_counts
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.three_ten
