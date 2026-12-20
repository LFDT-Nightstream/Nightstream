import W24ReportSolver

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.W24.Checks
open NightstreamFPrime.Spec.Compression.Akita
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {d : ℕ} [NeZero d]

private theorem one_short : normInf (1 : Rq d) ≤ 1 := by
  refine (normInf_le_iff _ _).mpr fun j hj => ?_
  rw [← normOne_one (d := d)]
  exact Finset.single_le_sum (f := fun i => magnitude (coeff (1 : Rq d) i))
    (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr hj)

private theorem unit_ne_zero : (1 : Rq d) ≠ 0 := by
  intro h
  have h' := normOne_one (d := d)
  simp [h, normOne] at h'

private theorem zero_matrix (T : Shape) : (Key.ofSetup (0 : SetupVector) T).outer = 0 := by
  ext i j
  change Setup.shared (0 : SetupVector) T.outerDegree T.outerRank _ T.outerSetupCode i j = 0
  rw [Setup.shared_sum]
  simp

private def outerVector : ShortKernel (Key.ofSetup (0 : SetupVector) (root.shape 0)).outer
    ((root.shape 0).certifiedBase - 1) where
  vector := fun _ => 1
  nonzero := by
    intro h
    exact unit_ne_zero (congrFun h (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩))
  kernel := by rw [zero_matrix, Matrix.zero_mulVec]
  short := (vecNormInf_le_iff _ _).mpr fun _ => one_short.trans (by decide)

private def outerBreak : Break 0 :=
  .inl (some (.inr (.inl ⟨0, .inl outerVector⟩)))

private def trial : Computation Unit := fun s _ =>
  .step fun _ => .step fun _ => .done (if h : s = 0 then some (h.symm ▸ outerBreak) else none)

private def rootB : Index := ⟨1, by decide⟩
private def rootD : Index := ⟨4, by decide⟩

theorem same_shape : (views.get rootB).key = (views.get rootD).key := by decide

theorem selects_outer :
    ((report 0 outerBreak).map (fun z => z.1)) = some rootB := by rfl

private theorem named (i : Index) (t : ℕ) :
    (solve (stopped trial t) i (Setup.view (views.get i) (0 : SetupVector)) (0, ())).isSome ↔
      2 ≤ t ∧ rootB = i := by
  unfold solve
  rw [Setup.embedded_isSome, Setup.embed_view]
  simp only [finder, stopped, Steps.runFor_eq]
  by_cases enough : 2 ≤ t
  · have eq : (trial 0 ()).result = some outerBreak := by
      simp [trial, Steps.result]
    have cost : (trial 0 ()).cost = 2 := rfl
    simp only [cost, eq, true_and, enough]
    generalize h : report 0 outerBreak = out
    have sel := selects_outer
    rw [h] at sel
    cases out <;> simp_all
  · have cost : (trial 0 ()).cost = 2 := rfl
    simp [cost, enough]

/-- A synthetic zero setup exercises the W24 outer break. The same shape
occurs at two indices. The solver must return a kernel only at the original
index, and a timeout before the second transition must suppress that output. -/
theorem solver_controls :
    (solve (stopped trial 2) rootB (Setup.view (views.get rootB) (0 : SetupVector)) (0, ())).isSome ∧
    ¬(solve (stopped trial 2) rootD (Setup.view (views.get rootD) (0 : SetupVector)) (0, ())).isSome ∧
    ¬(solve (stopped trial 1) rootB (Setup.view (views.get rootB) (0 : SetupVector)) (0, ())).isSome := by
  rw [named, named, named]
  decide

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Checks.same_shape
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Checks.selects_outer
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Checks.solver_controls

end
end ProtogaLattice.Akita.Fresh24.W24.Checks
