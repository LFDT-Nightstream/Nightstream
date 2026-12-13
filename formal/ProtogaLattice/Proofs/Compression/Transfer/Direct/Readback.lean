import ProtogaLattice.Proofs.Compression.Transfer.ReportMachine

/-! # Supplying both original tapes to a table reconstruction program -/

namespace ProtogaLattice.Exec.IVC.Lane.ReplayWork

open Finset
open scoped BigOperators

/-- The table program can replay the producer using the initial segments
of its two tapes. It may use additional independent bits on each tape. -/
structure Readback (A : Solver) where
  solver : Solver
  preparation : A.prepare.bits ≤ solver.prepare.bits
  online : A.online.bits ≤ solver.online.bits

namespace Readback

def swap {m n : ℕ} (h : m ≤ n) (t : (Fin m → Bool) × (Fin n → Bool)) :
    (Fin m → Bool) × (Fin n → Bool) :=
  ⟨fun i => t.2 (i.castLE h),fun i => if hi : i.val < m then t.1 ⟨i,hi⟩ else t.2 i⟩

theorem swap_swap {m n : ℕ} (h : m ≤ n) : Function.Involutive (swap h) := by
  intro t
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
  · simp [swap]
  · by_cases small : i.val < m <;> simp [swap,small]

variable {A : Solver} (X : Readback A)

abbrev Tape := A.Coins × X.solver.Coins

def exchange (t : X.Tape) : X.Tape :=
  let u := swap X.preparation (t.1.1,t.2.1)
  let v := swap X.online (t.1.2,t.2.2)
  ((u.1,v.1),(u.2,v.2))

theorem twice : Function.Involutive X.exchange := by
  rintro ⟨⟨a,b⟩,c,d⟩
  have first := swap_swap X.preparation (a,c)
  have second := swap_swap X.online (b,d)
  unfold exchange
  dsimp only
  rw [first,second]

def output (t : X.Tape) := X.solver.output (X.exchange t).2

theorem original (t : X.Tape) :
    (∀ i, (X.exchange t).2.1 (i.castLE X.preparation) = t.1.1 i) ∧
    (∀ i, (X.exchange t).2.2 (i.castLE X.online) = t.1.2 i) := by
  constructor <;> intro i <;> simp [exchange,swap]

theorem private_bits (t : X.Tape) :
    (∀ i, A.prepare.bits ≤ i.val → (X.exchange t).2.1 i = t.2.1 i) ∧
    (∀ i, A.online.bits ≤ i.val → (X.exchange t).2.2 i = t.2.2 i) := by
  constructor <;> intro i hi <;> simp [exchange,swap,not_lt.mpr hi]

theorem joint_mean :
    (𝔼 t : X.Tape, (X.solver.cost (X.exchange t).2 : ℝ)) = X.solver.mean := by
  let e : Equiv.Perm X.Tape := ⟨X.exchange,X.exchange,X.twice,X.twice⟩
  refine Eq.trans (Fintype.expect_equiv e _ (fun t => (X.solver.cost t.2 : ℝ)) (fun _ => rfl)) ?_
  rw [← univ_product_univ,expect_product]
  exact Fintype.expect_const (ι := A.Coins) X.solver.mean

end Readback

end ProtogaLattice.Exec.IVC.Lane.ReplayWork
