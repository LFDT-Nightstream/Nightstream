import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.AdaptiveReturn

/-! # Invalid interpolated predecessors from capped pairs on the original permutation -/

namespace ProtogaLattice.Exec.IVC.CheckpointFailedCandidate
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation
  CheckpointNestedBlock CheckpointBlockMatch CheckpointPairCertificate CheckpointPairProgram
  CheckpointBlockLeaf CheckpointReplayResidual CheckpointInitialWalk CheckpointInitialResample
  CheckpointReturnDensity CheckpointAdaptiveReturn CheckpointReplayRound CheckpointReplayMatch
  CheckpointPhysicalReport CheckpointBlockWork CheckpointBlockExposure Finset Fintype
open scoped BigOperators Classical

variable {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)
  (mark : Completion h x cs → Bool) (p : Completion h x cs) (padding k : ℕ)

theorem miss_or_return (hit : mark p = true) :
    1 ≤ forkLoss ok mark padding k p +
      k * returnChance ok (fun z => if mark z then 1 else 0) padding p := by
  let test := fun b => mark (withRates ok p (sample padding b))
  let prob := returnChance ok (fun z => if mark z then 1 else 0) padding p
  let r := Retry.rejects test
  have r0 : 0 ≤ r := expect_nonneg (fun _ _ => by split <;> norm_num)
  have total : r + prob = 1 := by
    change (𝔼 b, if test b then (0:ℝ) else 1) + (𝔼 b, if test b then 1 else 0) = 1
    rw [←expect_add_distrib,←Fintype.expect_const (ι := CheckpointWalkTrial.Coin padding) (1:ℝ)]
    apply expect_congr rfl
    intro b _
    cases test b <;> norm_num
  have bern := one_add_mul_sub_le_pow (show -1 ≤ r by linarith) k
  let bad := fun b => decide (sample padding b = rates p.val x)
  have pos : 0 ≤ Retry.badMass test bad := by
    apply expect_nonneg
    intro b _
    split
    · simp only [Retry.miss]; split <;> norm_num
    · exact le_rfl
  have bound := mul_nonneg pos (Retry.calls_nonneg r0 k)
  unfold forkLoss
  simp only [hit,ite_true]
  change 1 ≤ (𝔼 bs, Retry.miss bad (Retry.search test k bs).1) + k * prob
  rw [Retry.failure]
  change 1 ≤ r^k + Retry.badMass test bad * Retry.calls r k + k*prob
  nlinarith only [bern,bound,congrArg (fun t : ℝ => (k:ℝ)*t) total]

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n L : ℕ)
    (bits : Retry.Tape (Coin slack) n)

theorem mark_eq (v : Reading a seed) (p q : World) :
    (if returnsTo a seed A slack n L bits (initialAddress a seed p v) q then (1:ℝ) else 0) =
      retained a seed q A p v ((attemptPair a seed A slack n L bits).run q) := by
  simp only [returnsTo,retained,decide_eq_true_eq]
  congr 1
  apply propext
  constructor <;> rintro ⟨y,hit,clean,addr⟩ <;> exact ⟨y,hit,clean,addr.symm⟩

open RoK.SelectedCheckpoint RoK.PermQuery HistoryFoldCollision

theorem at_site (v : Reading a seed) (p : World)
    (hv : (attemptPair a seed A slack n L bits).run p = some v)
    (clean : Clean a seed (guardedRun a seed A) p)
    (miss : ¬ v.original.1.Extracted (a.relation seed) (asOpening (recovered a seed v)))
    (padding k : ℕ) :
    let x := initialAddress a seed p v
    let cs := profile p x
    ∃ s, (inspect x (scanProgram a seed A) []).run (answer p) = .found s ∧
      ∃ agree : RoK.Agrees p s.before, ∀ ok : FreshProfile s.before x cs,
        checkBytes a seed (digestBytes a seed v.original.1 v.alternate.1) = true ∨
        let base : Completion s.before x cs := ⟨p,agree,rfl⟩
        let world := fun b => (withRates ok base (sample padding b)).val
        let out := fun b => (attemptPair a seed A slack n L bits).run (world b)
        let mark := fun z : Completion s.before x cs => returnsTo a seed A slack n L bits x z.val
        1 ≤ forkLoss ok mark padding k base + k * (27/(Params.v1Modulus:ℝ)^2 + 1/2^padding +
          (𝔼 b, reportRate a seed v (out b)) + 𝔼 b, discrepancy a seed (world b) A p v (out b)) := by
  intro x cs
  obtain ⟨s,site,agree,law⟩ := resampled_returns a seed A slack n L p v bits hv clean miss padding (fun _ => bits)
  refine ⟨s,site,agree,fun ok => ?_⟩
  rcases law ok with col | bound
  · exact Or.inl col
  right
  intro base world out mark
  have marked : mark base = true := decide_eq_true ⟨v,hv,clean,rfl⟩
  have lower := miss_or_return ok mark base padding k marked
  apply lower.trans
  apply add_le_add_right
  apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg k)
  change (𝔼 b, if returnsTo a seed A slack n L bits (initialAddress a seed p v) (world b) then (1:ℝ) else 0) ≤ _
  simp_rw [mark_eq a seed A slack n L bits]
  exact bound

variable (padding k : ℕ)

noncomputable def sampledCharge (v : Reading a seed) (p : World)
    {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs) (base : Completion h x cs) : ℝ :=
  let world := fun b => (withRates ok base (sample padding b)).val
  let out := fun b => (attemptPair a seed A slack n L bits).run (world b)
  k * (27/(Params.v1Modulus:ℝ)^2 + 1/2^padding + (𝔼 b, reportRate a seed v (out b)) +
    𝔼 b, discrepancy a seed (world b) A p v (out b))

theorem charge_nonneg (v : Reading a seed) (p : World)
    {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs) (base : Completion h x cs) :
    0 ≤ sampledCharge a seed A slack n L bits padding k v p ok base := by
  unfold sampledCharge
  dsimp only
  apply mul_nonneg (Nat.cast_nonneg _)
  apply add_nonneg
  · apply add_nonneg (by positivity)
    apply expect_nonneg
    intro b _
    unfold reportRate
    split <;> norm_num
  · apply expect_nonneg
    intro b _
    unfold CheckpointReplayRound.discrepancy
    split <;> norm_num

noncomputable def evidenceCharge (p : World) : ℝ :=
  match (attemptPair a seed A slack n L bits).run p with
  | none => 0
  | some v =>
    if checkBytes a seed (digestBytes a seed v.original.1 v.alternate.1) then 1 else
    let x := initialAddress a seed p v
    match (inspect x (scanProgram a seed A) []).run (answer p) with
    | .found s => if agree : RoK.Agrees p s.before then
        if ok : FreshProfile s.before x (profile p x) then
          sampledCharge a seed A slack n L bits padding k v p ok ⟨p,agree,rfl⟩ else 0
      else 0
    | _ => 0

theorem evidence_nonneg (p : World) : 0 ≤ evidenceCharge a seed A slack n L bits padding k p := by
  unfold evidenceCharge
  split
  · exact le_rfl
  next v =>
    split
    · exact zero_le_one
    · dsimp only
      split
      next s =>
        split
        · split
          · exact charge_nonneg ..
          · exact le_rfl
        · exact le_rfl
      exact le_rfl

noncomputable def invalidPair (p : World) : ℝ :=
  if ∃ v, (attemptPair a seed A slack n L bits).run p = some v ∧
      ¬v.original.1.Extracted (a.relation seed) (asOpening (recovered a seed v)) then 1 else 0

theorem invalid_point (p : World) :
    invalidPair a seed A slack n L bits p ≤ failedReturn a seed A slack n L bits padding k p +
      evidenceCharge a seed A slack n L bits padding k p := by
  let charge := evidenceCharge a seed A slack n L bits padding k p
  have nonneg := evidence_nonneg a seed A slack n L bits padding k p
  unfold invalidPair failedReturn originalLoss
  cases hv : (attemptPair a seed A slack n L bits).run p with
  | none => simpa using nonneg
  | some v =>
    simp only [Option.some.injEq,exists_eq_left',Option.isSome_some,true_and]
    by_cases esc : escape a seed A p
    · simp only [ite_eq_left esc,add_zero]
      split <;> linarith
    simp only [ite_eq_right esc,zero_add]
    let x := initialAddress a seed p v
    let B := scanProgram a seed A
    have mark : returnsTo a seed A slack n L bits x p = true := decide_eq_true ⟨v,hv,esc,rfl⟩
    cases located : (inspect x B []).run (answer p) with
    | found s =>
      simp only [← show x = initialAddress a seed p v from rfl]
      by_cases live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5
      · simp only [dite_eq_left live]
        have zero := site_nonneg a seed A slack n L bits padding k x s.next s.before live.2.1 live.2.2 ⟨p,live.1⟩
        by_cases miss : ¬v.original.1.Extracted (a.relation seed) (asOpening (recovered a seed v))
        · simp only [ite_eq_left miss]
          by_cases ok : FreshProfile s.before x (profile p x)
          · obtain ⟨t,st,agree,law⟩ := at_site a seed A slack n L bits v p hv esc miss padding k
            change (inspect x B []).run (answer p) = .found t at st
            rw [located] at st
            cases st
            by_cases collision : checkBytes a seed (digestBytes a seed v.original.1 v.alternate.1) = true
            · have q : charge = 1 := by simp only [charge,evidenceCharge,hv,collision,ite_true]
              change 1 ≤ _ + charge
              rw [q]
              linarith
            · simp only [evidenceCharge,hv,ite_eq_right collision,← show x = initialAddress a seed p v from rfl,
                ← show B = scanProgram a seed A from rfl,located,dite_eq_left live.1,siteLoss,dite_eq_left ok]
              exact (law ok).resolve_left collision
          · simp only [siteLoss,dite_eq_right ok,mark,ite_true]
            linarith
        · simp only [ite_eq_right miss]
          exact add_nonneg zero nonneg
      · simp only [dite_eq_right live]; split <;> linarith
    | previous | inverse | absent =>
      split <;> linarith

theorem failed_candidate (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, invalidPair a seed A slack n L bits p) ≤ capacityLoss N +
      N*(retryBound padding k + CheckpointInitialAverage.capLoss N) + 𝔼 p, evidenceCharge a seed A slack n L bits padding k p := by
  have all := expect_le_expect (s := univ) (fun p _ => invalid_point a seed A slack n L bits padding k p)
  rw [expect_add_distrib] at all
  exact all.trans (add_le_add_left (from_original_run a seed A slack n L bits padding k N budget room) _)

end ProtogaLattice.Exec.IVC.CheckpointFailedCandidate
