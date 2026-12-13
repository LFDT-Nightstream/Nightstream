import W24FixedSolver

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.Starstream.AtSetup

open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec
open W24 (SetupVector Index views Steps)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

section Kernel

variable (I : Setup.Instance) (M : Matrix (Fin I.rows) (Fin I.cols) (Rq I.degree))

/-- Akita Definition 3.2. The Euclidean bound stored by the inventory is squared. -/
def IsKernel (z : Fin I.cols → Rq I.degree) : Prop :=
  z ≠ 0 ∧ M.mulVec z = 0 ∧
    (if I.euclidean then vecNormSq z else vecNormInf z) ≤ I.bound

def kernelVector (out : I.Kernel M) : {z // IsKernel I M z} := by
  unfold Setup.Instance.Kernel at out
  unfold IsKernel
  generalize I.euclidean = sq at out ⊢
  cases sq
  · change ShortKernel M I.bound at out
    exact ⟨out.vector, out.nonzero, out.kernel, out.short⟩
  · change ShortKernelSq M I.bound at out
    exact ⟨out.vector, out.nonzero, out.kernel, out.short⟩

def stoppedVector (action : Steps (Option (I.Kernel M))) (t : ℕ) : Option (Fin I.cols → Rq I.degree) :=
  (action.runFor t).join.map fun out => (kernelVector I M out).val

theorem stoppedVector_iff (action : Steps (Option (I.Kernel M))) (t : ℕ) :
    (action.cost ≤ t ∧ action.result.isSome) ↔
      ∃ z, stoppedVector I M action t = some z ∧ IsKernel I M z := by
  rw [stoppedVector, Steps.runFor_eq]
  split
  · rename_i le
    cases action.result with
    | none => simp
    | some out => exact ⟨fun _ => ⟨_, rfl, (kernelVector I M out).property⟩, fun _ => ⟨le, rfl⟩⟩
  · rename_i late
    simp [late]

end Kernel

variable {Id Seed A : Type} [SystemRows A]
  (registry : Id → A) (program : Program Id Seed) (prices : Budget) (fees : W24.SolverFees)
  (s : SetupVector) [Fintype Seed]

def kernelSuccess (i : Index) : ℝ :=
  𝔼 coins : W24.Raw.Coins Seed,
    let M := Setup.view (views.get i) s
    let action := solver registry program prices fees i M (s, coins)
    if ∃ z, stoppedVector (views.get i) M action (limit prices fees i) = some z ∧
      IsKernel (views.get i) M z then (1 : ℝ) else 0

theorem matrix_eq_kernel (i : Index) :
    matrixSuccess registry program prices fees s i =
      kernelSuccess registry program prices fees s i := by
  refine Finset.expect_congr rfl fun coins _ => ?_
  exact if_congr (stoppedVector_iff _ _ _ _) rfl rfl

theorem kernel_average (i : Index) :
    (𝔼 setup : SetupVector, kernelSuccess registry program prices fees setup i) =
      Starstream.matrixSuccess registry program prices fees i := by
  simp only [← matrix_eq_kernel]
  exact matrix_average registry program prices fees i

theorem kernel_uniform (i : Index) :
    (𝔼 setup : SetupVector, kernelSuccess registry program prices fees setup i) =
      𝔼 M : W24.Challenge i, 𝔼 coins : MatrixCoins Seed,
        let action := solver registry program prices fees i M coins
        if ∃ z, stoppedVector (views.get i) M action (limit prices fees i) = some z ∧
          IsKernel (views.get i) M z then (1 : ℝ) else 0 := by
  rw [kernel_average]
  refine Finset.expect_congr rfl fun M _ => Finset.expect_congr rfl fun coins _ => ?_
  exact if_congr (stoppedVector_iff _ _ _ _) rfl rfl

end
end ProtogaLattice.Akita.Fresh24.Starstream.AtSetup

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.stoppedVector_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.matrix_eq_kernel
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.kernel_average
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.kernel_uniform
