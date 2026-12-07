import ProtogaLattice.Proofs.History.Checkpoint.Replay.Stacking.Retry

/-! # Locating a crossing in a raw predecessor scan and reporting checked evidence -/

namespace ProtogaLattice.Exec.IVC.CheckpointRawCrossing
open CheckpointStackingRetry (child original_obstruction selected_site bad)
open CheckpointStackingRetry.Sumcheck
open Math Protocols Protocols.IVC RoK LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  CheckpointBlockLeaf CheckpointBlockChosen CheckpointPermutation CheckpointFullOutput CheckpointBlockExposure
  OracleSpec OracleComp CheckpointLambdaPoly CheckpointValueMix CheckpointPairCertificate CheckpointPairProgram
  CheckpointNestedBlock CheckpointPredecessor CheckpointLambdaUniform CheckpointEmbeddedSite
open CheckpointFullRetry (flag)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
variable (slack tries cap : ℕ) (tape : Retry.Tape (Coin slack) tries)
local notation "Pair" => Submission k.app seed × Reading k.app seed

local notation "branch" => child k A slack tries cap tape

open CheckpointBlockVisits CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockVisit
  SelectedCheckpoint PermQuery Finset Fintype
local notation "G" => guarded k A
local notation "Q" => Params.v1Modulus

open CheckpointRealRound CheckpointRoundCausal CheckpointPhysicalReport CheckpointReplayCompare CheckpointKernelCheck

noncomputable def crossingIndex (p : World) := do
  let u ← branch p
  (List.finRange 25).find? fun j => root k j p u (p (address k j u p))

noncomputable def firstReport (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
  (crossingIndex k A slack tries cap tape p).bind fun j => selected k A slack tries cap tape j p n pad bits

theorem crossingIndex_iff (p : World) :
    (crossingIndex k A slack tries cap tape p).isSome ↔ ∃ u, branch p = some u ∧
      ∃ j, Crosses k.app seed (leafOracle k.app seed p) u.1.1 (candidate (first k.app seed u.2) (second k.app seed u.2)) j := by
  cases hit : branch p with
  | none => simp only [crossingIndex,hit,Bind.bind,Option.bind,Option.isSome_none,Bool.false_eq_true,false_iff,not_exists,reduceCtorEq,false_and,not_false_eq_true,implies_true]
  | some u =>
    simp only [crossingIndex,hit,Bind.bind,Option.bind,Option.some.injEq,exists_eq_left']
    have per (j : Fin 25) : root k j p u (p (address k j u p)) = true ↔ Crosses k.app seed (leafOracle k.app seed p) u.1.1
      (candidate (first k.app seed u.2) (second k.app seed u.2)) j := by
      unfold root Crosses CheckpointStackingRetry.Sumcheck.polynomial
      rw [decide_eq_true_eq,CheckpointRoundBlock.file_challenge k.app seed j u.1.1 p]
      rfl
    cases chosen : (List.finRange 25).find? (fun j => root k j p u (p (address k j u p))) with
    | some j => exact ⟨fun _ => ⟨j,(per j).mp (List.find?_some (p := fun j => root k j p u (p (address k j u p))) chosen)⟩,fun _ => rfl⟩
    | none =>
      constructor
      · intro no; cases no
      · rintro ⟨j,yes⟩
        exact ((List.find?_eq_none.mp chosen j (List.mem_finRange j)) ((per j).mpr yes)).elim

theorem all_round_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 →
    (𝔼 p : World, win (crossingIndex k A slack tries cap tape p)) -
      (𝔼 p : World, 𝔼 bits, win (firstReport k A slack tries cap tape p n pad bits)) ≤
      25*(N*(1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N)) := by
  intro N room
  let cost (j : Fin 25) (p : World) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
    win (initial k A slack tries cap tape j p) - win (selected k A slack tries cap tape j p n pad bits)
  have pos (j p bits) : 0 ≤ cost j p bits := by
    unfold cost
    cases first : initial k A slack tries cap tape j p with
    | none => simp only [CheckpointStackingRetry.Sumcheck.selected,first,Bind.bind,Option.bind,win,Option.isSome_none,Bool.false_eq_true,ite_false,sub_self,le_refl]
    | some u => simp only [win,Option.isSome_some,ite_true]; split <;> norm_num
  have per (p : World) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :
      win (crossingIndex k A slack tries cap tape p) - win (firstReport k A slack tries cap tape p n pad bits) ≤ ∑ j, cost j p bits := by
    cases atIndex : crossingIndex k A slack tries cap tape p with
    | none => simpa only [firstReport,atIndex,Option.bind_none,win,Option.isSome_none,Bool.false_eq_true,ite_false,sub_self] using sum_nonneg (fun j _ => pos j p bits)
    | some j =>
      have first : ∃ u, initial k A slack tries cap tape j p = some u := by
        cases got : branch p with
        | none => simp [crossingIndex,got] at atIndex
        | some u =>
          simp only [crossingIndex,got,Bind.bind,Option.bind] at atIndex
          exact ⟨u,Option.filter_eq_some_iff.mpr ⟨got,List.find?_some (p := fun j => root k j p u (p (address k j u p))) atIndex⟩⟩
      obtain ⟨u,ok⟩ := first
      apply le_trans _ (single_le_sum (f := fun j => cost j p bits) (fun l _ => pos l p bits) (mem_univ j))
      simp only [firstReport,atIndex,Option.bind_some,cost,ok,win,Option.isSome_some,ite_true,le_refl]
  have total := expect_le_expect (s := univ) (fun p _ => expect_le_expect (s := univ) (fun bits _ => per p bits))
  simp_rw [expect_sub_distrib,Fintype.expect_const,expect_sum_comm] at total
  apply total.trans
  have each (j : Fin 25) : (𝔼 p : World, 𝔼 bits, cost j p bits) ≤
      N*(1/((n:ℝ)+1)+n*(1/2^pad)+CheckpointRoundUniform.rootLoss N) := by
    simp only [cost,expect_sub_distrib,Fintype.expect_const]
    exact original_loss k A slack tries cap tape j S n pad budget room
  simpa only [Finset.sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,Nat.cast_ofNat] using sum_le_sum (s := (univ : Finset (Fin 25))) (fun j _ => each j)

theorem report_checked (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) (bs : List UInt8)
    (hit : firstReport k A slack tries cap tape p n pad bits = some bs) : checkBytes k.app seed bs = true := by
  obtain ⟨j,_,used⟩ := Option.bind_eq_some_iff.mp hit
  unfold CheckpointStackingRetry.Sumcheck.selected at used
  obtain ⟨u,_,out⟩ := Option.bind_eq_some_iff.mp used
  dsimp only at out
  split at out
  next s _ =>
    split at out
    next live =>
      unfold CheckpointStackingRetry.Sumcheck.report at out
      obtain ⟨v,_,read⟩ := Option.bind_eq_some_iff.mp out
      exact List.find?_some (p := checkBytes k.app seed) read
    next => contradiction
  next => contradiction

open CheckpointScanResidual CheckpointJointSum CheckpointRepeatedOpening in
theorem obstruction_index (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Pair) (q : World) (hit : CheckpointStackingRetry.selected k A slack tries cap tape p n pad bits = some (u,q,v)) :
    let H := leafOracle k.app seed p
    let l := first k.app seed u.2
    let t := second k.app seed u.2
    let uv := candidate l t
    ParentChecks k u.1.1 p → passes k u.1.1 uv p ≠ 1 →
    checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed u.1.1 v.1.1) = true ∨
    kernel k.app seed (difference l t (first k.app seed v.2)) = true ∨
    kernel k.app seed (difference l t (second k.app seed v.2)) = true ∨
    (∃ b : Bool, witnessRow k.app seed H u.1.1 (if b then uv.2 else uv.1) b ≠ 0) ∨
    (crossingIndex k A slack tries cap tape p).isSome := by
  intro H l t uv checked failed
  rcases original_obstruction k A slack tries cap tape p n pad bits u v q hit checked failed with dg | one | two | row | ⟨j,cross,_⟩
  · exact .inl dg
  · exact .inr (.inl one)
  · exact .inr (.inr (.inl two))
  · exact .inr (.inr (.inr (.inl row)))
  obtain ⟨s,site,old,fresh,trial⟩ := selected_site k A slack tries cap tape p n pad bits u v q hit
  have orig := (CheckpointFullTrial.run_result (CheckpointStackingRetry.address k) (bad k) fresh branch
    ⟨p,old⟩ n pad bits u v q trial).1
  exact .inr (.inr (.inr (.inr ((crossingIndex_iff k A slack tries cap tape p).mpr ⟨u,orig,j,cross⟩))))

end ProtogaLattice.Exec.IVC.CheckpointRawCrossing
