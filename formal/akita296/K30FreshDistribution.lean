import K30FreshSimulation

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

namespace Tree

variable {I K Addr Z Out : Type} [Field K] [Fintype I] [LinearOrder I]
    (decode : I → Option Addr) (φ : Z → I → K) (t : Tree Addr Z K Out)
    (h : Addr → Ticket) (M : Mask I K)

def transcript : List Addr :=
  (Book.empty I K).access φ decode (t.queries h (view decode φ M h))

def result : Out := t.run h (view decode φ M h)

def finish : Book I K :=
  (Book.empty I K).after φ (t.queries h (view decode φ M h))

def translate : Mask I K := M + shift (diagonal K decode h) (t.finish decode φ h M).coeff

def oracleProgram := t.simulate decode φ M (Book.empty I K) 0

theorem oracleProgram_bound {q : ℕ} (bounded : t.Bounded q) :
    (t.oracleProgram decode φ M).QueryBound q :=
  simulate_bound _ _ _ bounded _ _

theorem transcript_length {q : ℕ} (bounded : t.Bounded q) :
    (t.transcript decode φ h M).length ≤ q :=
  ((Book.empty I K).access_le φ decode _).trans (length_le bounded _ _)

theorem transfer :
    let p := t.oracleProgram decode φ (t.translate decode φ h M)
    p.run h = (t.result decode φ h M, t.finish decode φ h M) ∧
    p.queries h = t.transcript decode φ h M := by
  have eq := t.simulation decode φ M h (Book.empty I K)
  have em : visible (Book.empty I K).used (diagonal K decode h) = 0 := by
    ext i
    simp [visible, Book.empty]
  dsimp only at eq
  rw [em] at eq
  exact eq

theorem translate_injective : Function.Injective (t.translate decode φ h) := by
  intro M N same
  have left := (t.transfer decode φ h M).1
  rw [same, (t.transfer decode φ h N).1] at left
  have eq : t.finish decode φ h N = t.finish decode φ h M := congrArg Prod.snd left
  unfold translate at same
  rw [eq] at same
  exact add_right_cancel same

variable [Fintype K] [Fintype Addr] [DecidableEq Addr]

theorem distribution (event : (Addr → Ticket) → Out → List Addr → ℝ) :
    (𝔼 a, 𝔼 m, event a (t.result decode φ a m) (t.transcript decode φ a m)) =
    𝔼 m, 𝔼 a, event a ((t.oracleProgram decode φ m).run a).1
      ((t.oracleProgram decode φ m).queries a) := by
  rw [Finset.expect_comm (f := fun m a =>
    event a ((t.oracleProgram decode φ m).run a).1 ((t.oracleProgram decode φ m).queries a))]
  refine Finset.expect_congr rfl fun a _ => ?_
  let e := Equiv.ofBijective (t.translate decode φ a)
    (Finite.injective_iff_bijective.mp (t.translate_injective decode φ a))
  refine Fintype.expect_equiv e _ _ fun m => ?_
  change _ = event a ((t.oracleProgram decode φ (t.translate decode φ a m)).run a).1
    ((t.oracleProgram decode φ (t.translate decode φ a m)).queries a)
  rw [(t.transfer decode φ a m).1, (t.transfer decode φ a m).2]

end Tree

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.transcript
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.result
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.finish
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.translate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.oracleProgram
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.oracleProgram_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.transcript_length
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.transfer
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.translate_injective
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.distribution
