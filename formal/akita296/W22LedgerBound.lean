import W22LedgerDirect

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live
open Fresh24.Transaction (Create ExecutesCreate Endpoints)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1

open K30 (queries retries)
open scoped BigOperators
attribute [local instance] K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (R : Registry) (r : LiveSchedule) {bytes : ℕ} {Tape : Type}
  (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Programs R bytes Tape) (x : Schedule R P) (i : Tag)
  (a : Seed) (s : Supply) (z : Tape) (b : Bank R a bytes)

theorem reduce (registered : Registered R r i) (bad : failure R r parse p pad P x a s z b) :
    miss R parse p pad i a s z b ∨ (directHit R parse p pad a s z b ∨ foldedHit R parse p pad a s z b) ∨
    collision R parse p pad P x a s z b ∨ binding R parse p pad P x a s z b ∨
    target R parse p pad P x a s z b ∨ gaps R parse p pad P x a s z b := by
  apply Or.imp_left _ (Automatic.reduce R parse p pad P x a s z b
    (failure_implies R r parse p pad P x a s z b bad))
  intro missed
  rw [← chosen_eq R r parse p i a s z b registered bad.1]
  exact missed

variable [Fintype Tape] [Nonempty Tape]

theorem loss (registered : Registered R r i) (budget : Budget R p) :
    chance R (failure R r parse p pad P x) ≤
      missLimit i + ((directAdvantage R parse p pad + foldedAdvantage R parse p pad) +
      (chance R (collision R parse p pad P x) + (chance R (binding R parse p pad P x) +
        (chance R (target R parse p pad P x) + chance R (gaps R parse p pad P x))))) := by
  rw [← direct_matrix, ← folded_matrix]
  refine (mono R (fun t u y v => reduce R r parse p pad P x i t u y v registered)).trans ?_
  refine (union R _ _).trans (add_le_add (miss_at R parse p pad i budget) ?_)
  refine (union R _ _).trans (add_le_add (union R _ _) ?_)
  refine (union R _ _).trans (add_le_add le_rfl ?_)
  exact (union R _ _).trans (add_le_add le_rfl (union R _ _))

theorem ten (budget : Budget R p)
    (akita : directAdvantage R parse p pad + foldedAdvantage R parse p pad ≤ 1 / 2^12)
    (raw : Projectable R parse p pad P (1 / 2^20))
    (msis : ∀ y, chance R (binding R parse p pad P y) ≤ 1 / 2^13)
    (hash : ∀ y, chance R (collision R parse p pad P y) ≤ 1 / 2^13)
    (roots : ∀ y, chance R (target R parse p pad P y) ≤ 1 / 2^13) :
    ∃ y : Schedule R P, ∀ reg j, Registered R reg j →
      chance R (forgery R reg parse p) ≤ chance R (failure R reg parse p pad P y) ∧
      chance R (failure R reg parse p pad P y) ≤ 830 / 2^20 ∧
      (830 : ℝ) / 2^20 < 1 / 2^10 ∧ Work R parse p pad j ∧
      ∀ t u w v, visits R parse p pad P y t u w v j ≤ 189 := by
  obtain ⟨y, each⟩ := select R parse p pad P raw
  refine ⟨y, fun reg j h => ⟨mono R (false_implies_failure R reg parse p pad P y), ?_,
    by norm_num, resources R parse p pad j budget,
    fun t u w v => visits_le R parse p pad P y t u w v j⟩⟩
  refine ((loss R reg parse p pad P y j h budget).trans
    (add_le_add le_rfl (add_le_add akita (add_le_add (hash y) (add_le_add (msis y)
      (add_le_add (roots y) (gaps_le R parse p pad P y each))))))).trans ?_
  cases j <;> norm_num [missLimit]

end

end ProtogaLattice.Akita.Automatic.Ledger

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.reduce
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.loss
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.ten
