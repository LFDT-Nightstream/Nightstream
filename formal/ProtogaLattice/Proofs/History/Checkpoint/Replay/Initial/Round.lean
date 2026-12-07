import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Match

/-! # Sum-check discrepancies on a capped replay at the retained initial address -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayRound
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointNestedBlock CheckpointPairCertificate CheckpointPairProgram CheckpointBlockLeaf
  CheckpointReplayResidual CheckpointBlockMatch CheckpointRoundCausal CheckpointTrueRound RoK Finset Fintype
open scoped BigOperators Classical
variable (a : Application) (seed : List UInt8) (q : World) (r : Reading a seed)

noncomputable abbrev poly :=
  let uv := recovered a seed r
  target a seed (lane a seed r.original.1 uv.1 uv.2) (leafOracle a seed q) r.original.1

noncomputable abbrev challenges := (ch a seed (leafOracle a seed q) r.original.1).ρ
noncomputable abbrev messages := polynomial a seed (leafOracle a seed q) r.original.1
noncomputable abbrev initialSum := start a seed (leafOracle a seed q) r.original.1

def RoundRoot : Prop :=
  let m := messages a seed q r
  let ρ := challenges a seed q r
  let h := (honest (poly a seed q r)).msgs ρ
  ∃ j, m j ≠ h j ∧ (m j).eval (ρ j) = (h j).eval (ρ j)

def WrongEnd : Prop :=
  reducedClaim (initialSum a seed q r) (messages a seed q r) (challenges a seed q r) ≠
    MvPolynomial.eval (challenges a seed q r) (poly a seed q r)

theorem alternatives :
    vanishes a seed r q = 1 ∨ RoundRoot a seed q r ∨ WrongEnd a seed q r := by
  let H := leafOracle a seed q
  let f := r.original.1
  let uv := recovered a seed r
  by_cases eqn : initialSum a seed q r = cubeSum (poly a seed q r)
  · have ok := (CheckpointPairValidity.cube_sum_residual a seed H f uv).mp eqn
    exact Or.inl (ite_eq_left ok)
  right
  by_cases bad : WrongEnd a seed q r
  · exact Or.inr bad
  left
  have last := Classical.not_not.mp bad
  have expected := sumcheck_complete (Q := poly a seed q r) (lane_degree a seed f uv.1 uv.2 _ _ _) (challenges a seed q r)
  exact crossing (checks a seed H f) expected.1 eqn (last.trans expected.2.symm)

theorem checked_alternatives (A : Producer a seed) (slack n L : ℕ) (bits : Retry.Tape (Coin slack) n)
    (hit : (attemptPair a seed A slack n L bits).run q = some r) :
    vanishes a seed r q = 1 ∨ RoundRoot a seed q r ∨
      CheckpointEndRead.ReadingMismatch a seed (leafOracle a seed q) r.original.1 (recovered a seed r) := by
  rcases alternatives a seed q r with root | crossing | wrong
  · exact Or.inl root
  · exact Or.inr (Or.inl crossing)
  right; right
  by_contra same
  have raw := (support a seed q A slack n bits r (uncapped a seed A slack n L q bits r hit)).2.2.2.1
  have ok := verified_check a seed q A r.original (CheckpointFixedRow.verified_output a seed q A r.original raw)
  exact wrong (CheckpointEndRead.final_evaluation a seed _ r.original _ ok same)

open CheckpointInitialWalk CheckpointInitialResample CheckpointPhysicalReport CheckpointReplayMatch

variable (A : Producer a seed) (slack n L : ℕ) (p : World) (v : Reading a seed)

noncomputable def retained (o : Option (Reading a seed)) : ℝ :=
  if ∃ y, o = some y ∧ Clean a seed (guardedRun a seed A) q ∧ initialAddress a seed p v = initialAddress a seed q y
  then 1 else 0

noncomputable def discrepancy (o : Option (Reading a seed)) : ℝ :=
  if ∃ y, o = some y ∧ Clean a seed (guardedRun a seed A) q ∧ initialAddress a seed p v = initialAddress a seed q y ∧
    (RoundRoot a seed q y ∨ CheckpointEndRead.ReadingMismatch a seed (leafOracle a seed q) y.original.1 (recovered a seed y))
  then 1 else 0

theorem split_return (bits : Retry.Tape (Coin slack) n) :
    let out := (attemptPair a seed A slack n L bits).run q
    retained a seed q A p v out ≤ retainedRoot a seed v A p q out + discrepancy a seed q A p v out := by
  intro out
  unfold retained
  split
  next yes =>
    obtain ⟨y,hit,clean,addr⟩ := yes
    rcases checked_alternatives a seed q y A slack n L bits hit with root | bad
    · rw [hit]
      simp only [retainedRoot,ite_eq_left (And.intro clean addr),root]
      have lo : 0 ≤ discrepancy a seed q A p v (some y) := by unfold discrepancy; split <;> norm_num
      linarith
    · have yes := And.intro hit (And.intro clean (And.intro addr bad))
      rw [discrepancy,ite_eq_left (Exists.intro y yes),hit]
      simp only [retainedRoot,ite_eq_left (And.intro clean addr)]
      dsimp only [vanishes]
      split <;> norm_num
  next no =>
    cases h : out with
    | none => simp [retainedRoot,discrepancy]
    | some y =>
      have bad : ¬(Clean a seed (guardedRun a seed A) q ∧ initialAddress a seed p v = initialAddress a seed q y) :=
        fun cond => no ⟨y,h,cond⟩
      simp only [retainedRoot,ite_eq_right bad,zero_add]
      unfold discrepancy
      split <;> norm_num

attribute [local irreducible] retained discrepancy retainedRoot reportRate vanishes withRates sample CheckpointPairProgram.run

theorem resampled_returns (bits : Retry.Tape (Coin slack) n)
    (hit : (attemptPair a seed A slack n L bits).run p = some v)
    (clean : Clean a seed (guardedRun a seed A) p)
    (miss : ¬v.original.1.Extracted (a.relation seed) (asOpening (recovered a seed v)))
    (padding : ℕ) (retry : CheckpointWalkTrial.Coin padding → Retry.Tape (Coin slack) n) :
    let x := initialAddress a seed p v
    let cs := profile p x
    ∃ s, (RoK.SelectedCheckpoint.inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ agree : RoK.Agrees p s.before, ∀ ok : FreshProfile s.before x cs,
        checkBytes a seed (digestBytes a seed v.original.1 v.alternate.1) = true ∨
        let world := fun b => (withRates ok ⟨p,agree,rfl⟩ (sample padding b)).val
        let out := fun b => (attemptPair a seed A slack n L (retry b)).run (world b)
        (𝔼 b, retained a seed (world b) A p v (out b)) ≤ 27/(Params.v1Modulus:ℝ)^2 + 1/2^padding +
          (𝔼 b, reportRate a seed v (out b)) + 𝔼 b, discrepancy a seed (world b) A p v (out b) := by
  intro x cs
  obtain ⟨s,site,agree,law⟩ := resampled_rerun a seed v A slack n L p bits hit clean miss padding retry
  refine ⟨s,site,agree,fun ok => ?_⟩
  rcases law ok with collision | small
  · exact Or.inl collision
  right
  intro world out
  have all := expect_le_expect (s := univ) (fun b _ => split_return a seed (world b) A slack n L p v (retry b))
  change (𝔼 b, retained a seed (world b) A p v (out b)) ≤
    (𝔼 b, (retainedRoot a seed v A p (world b) (out b) + discrepancy a seed (world b) A p v (out b))) at all
  rw [expect_add_distrib] at all
  exact all.trans (add_le_add_left small _)

end ProtogaLattice.Exec.IVC.CheckpointReplayRound
