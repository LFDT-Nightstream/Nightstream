import ProtogaLattice.Proofs.History.Checkpoint.Block.Wide
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Branches.TwoWorld
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Comparison

/-! # Separating fold residuals at two distinct outer challenges -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockAlpha
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockLeaf CheckpointRoundCausal
  CheckpointPredecessor CheckpointJointSum CheckpointFoldResidual CheckpointKernelCheck
  HistoryAddressResume CheckpointSupport Math Protocols OracleComp OracleSpec

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.nega64ChallengeSet
variable (a : Application) (seed : List UInt8)
variable (P : Fin 4 → Equiv.Perm Block) (r : Fin 4 → Submission a seed)
open CheckpointBlockExposure
local notation "H" => fun i => leafOracle a seed (P i)
local notation "C" => fun i => ch a seed (H i) (Prod.fst (r i))
local notation "L" => fun i => CheckpointLeaf.read a seed (H i) (r i)
local notation "αw" => fun i => CheckpointFinalEntry.decode (alphaWords (fileOutput a seed (P i) (Prod.fst (r i))))
local notation "cw" => fun i => CheckpointFinalEntry.decode (finalWords (fileOutput a seed (P i) (Prod.fst (r i))))

def RowsOrBreak : Prop :=
    let w := candidate (L 0) (L 1)
    let row := fun b : Bool => witnessRow a seed (H 0) (r 0).1 (if b then w.2 else w.1) b
    (∃ i, CheckpointTerminalRows.DigestCollision a seed (r 0).1 (r i).1) ∨
      kernel a seed (difference (L 0) (L 1) (L 2)) = true ∨
      kernel a seed (difference (L 0) (L 1) (L 3)) = true ∨
      ∀ b : Bool, row b 0 + (C 0).σ.toRq * row b 1 = 0 ∧
        (C 0).δ.toRq * row b 1 = (if b then 0 else ((r 0).1.proof.F 0).toRq)

set_option maxRecDepth 4000 in
theorem decode_mem (z : CheckpointFinalEntry.Words) :
    (CheckpointFinalEntry.decode z).toRq ∈ Params.nega64ChallengeSet.C := by
  rw [Params.nega64ChallengeSet_C]
  change (RqC.toRq (challengeOfDraw (N := 64) z)) ∈ negaChallenges Params.v1Modulus 64 2
  exact toRq_challengeOfDraw_mem (N := 64) (by decide : 5 ≤ Params.v1Modulus) z
theorem four_rows (A : OracleComp Mixed (Option (Submission a seed)))
    (accepted : ∀ i, evalWithAnswerFn (answers (P i)) (simulateQ (lower a seed) (verified a seed A)) = some (r i))
    (same : ∀ i, HistoryAdaptiveFork.checkpoint a seed (r 0).1 = HistoryAdaptiveFork.checkpoint a seed (r i).1)
    (earlierRows : ∀ i, (r 0).1.running = (r i).1.running → C i = {C 0 with αF := (C i).αF, c := (C i).c})
    (a01 : αw 0 = αw 1) (a23 : αw 2 = αw 3) (diff : αw 0 ≠ αw 2)
    (c01 : cw 0 ≠ cw 1) (c23 : cw 2 ≠ cw 3) :
    RowsOrBreak a seed P r := by
  delta RowsOrBreak
  intro w row
  have ok i := verified_check a seed (P i) A (r i) (accepted i)
  have inputs i := same_inputs a seed (r 0).1 (same i)
    (CheckpointTreeRows.depth a seed _ _ (ok 0)) (CheckpointTreeRows.depth a seed _ _ (ok i))
  classical
  by_cases badRun : ¬ ∀ i, (r 0).1.running = (r i).1.running
  · push Not at badRun
    obtain ⟨i,ne⟩ := badRun
    exact Or.inl ⟨i,ne,(inputs i).2.2⟩
  have run := not_not.mp badRun
  have prior i := earlierRows i (run i)
  have gamma i : HistoryReplayGammaLimit.address a seed (r i).1 = HistoryReplayGammaLimit.address a seed (r 0).1 := by
    simp only [HistoryReplayGammaLimit.address,fileStatement,← (inputs i).1,← (inputs i).2.1,← run i]
  have distinct (i j : Fin 4) (d : cw i ≠ cw j) : (L i).1 ≠ (L j).1 := by
    rw [leaf_challenge,leaf_challenge]
    exact fun eq => d (RqC.toRq_injective eq)
  rcases CheckpointPairComparison.checked_at_gamma a seed H r ok gamma (distinct 0 1 c01) (distinct 2 3 c23) with
    coll | eqW | br | br
  · exact Or.inl coll
  rotate_left
  · exact Or.inr (Or.inl br)
  · exact Or.inr (Or.inr (Or.inl br))
  refine Or.inr (Or.inr (Or.inr ?_))
  have ca i : (C i).αF = αw i := (file_challenges (P i) a seed (r i).1).1
  have earlier (i j : Fin 4) (eqA : αw i = αw j) : C j = {C i with c := (C j).c} := by
    have eq : (C j).αF = (C i).αF := (ca j).trans (eqA.symm.trans (ca i).symm)
    calc C j = {C 0 with αF := (C j).αF, c := (C j).c} := prior j
         _ = {C 0 with αF := (C i).αF, c := (C j).c} := by rw [eq]
         _ = {C i with c := (C j).c} := (congrArg (fun z => {z with c := (C j).c}) (prior i)).symm
  have ident (i j : Fin 4) (αeq : αw i = αw j) (cdiff : cw i ≠ cw j) :=
    two_world_identities a seed (H i) (H j) (r i) (r j) (ok i) (ok j) ((same i).symm.trans (same j))
      (distinct i j cdiff) (fun _ => earlier i j αeq)
  rcases ident 0 1 a01 c01 with collision | left
  · exact (collision.1 (run 1)).elim
  rcases ident 2 3 a23 c23 with collision | right
  · exact (collision.1 ((run 2).symm.trans (run 3))).elim
  have mem (i : Fin 4) : (C i).αF.toRq ∈ Params.nega64ChallengeSet.C := by
    rw [ca i]
    exact decode_mem _
  have unit := Params.nega64ChallengeSet.isUnit_sub _ (mem 0) _ (mem 2) (fun eq =>
    diff ((ca 0).symm.trans ((RqC.toRq_injective eq).trans (ca 2))))
  have pr := same_proof a seed (r 0).1 (r 2).1 (same 2)
  have sigma := congrArg (fun z => z.σ) (prior 2)
  have delta := congrArg (fun z => z.δ) (prior 2)
  have rho := congrArg (fun z => z.ρ) (prior 2)
  have beta := congrArg (fun z => z.βlo) (prior 2)
  have lam := congrArg (fun z => z.lam) (prior 2)
  have rowEq (v : CheckpointTrueRound.Witness) (b : Bool) :
      witnessRow a seed (H 2) (r 2).1 v b = witnessRow a seed (H 0) (r 0).1 v b := by
    funext j
    simp only [witnessRow,rho,beta,lam,←pr,←run 2]
  intro b
  have old := left b
  have alt := right b
  dsimp only at eqW old alt
  rw [eqW,rowEq,sigma,delta,← pr] at alt
  let u := row b 0 + (C 0).σ.toRq * row b 1
  let v := (C 0).δ.toRq * row b 1 - (if b then 0 else ((r 0).1.proof.F 0).toRq)
  change u + (C 0).αF.toRq * v = 0 at old
  change u + (C 2).αF.toRq * v = 0 at alt
  have cancel : ((C 0).αF.toRq - (C 2).αF.toRq) * v = 0 := by linear_combination old - alt
  have vz : v = 0 := unit.mul_right_inj.mp (cancel.trans (mul_zero _).symm)
  exact ⟨by simpa only [vz,mul_zero,add_zero] using old,sub_eq_zero.mp vz⟩

open CheckpointBlockMatch

theorem four_at_site (A : OracleComp Mixed (Option (Submission a seed)))
    (accepted : ∀ i, evalWithAnswerFn (answers (P i)) (simulateQ (lower a seed) (verified a seed A)) = some (r i))
    (s : RoK.SelectedCheckpoint.Site Block (Option (Submission a seed)))
    (clean : ∀ i, Clean a seed (guardedRun a seed A) (P i))
    (site : (RoK.SelectedCheckpoint.inspect (finalInput a seed (r 0).1 (P 0))
      (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer (P 0)) = .found s)
    (agree : ∀ i, RoK.Agrees (P i) s.before)
    (input : ∀ i, finalInput a seed (r 0).1 (P 0) = finalInput a seed (r i).1 (P i))
    (a01 : αw 0 = αw 1) (a23 : αw 2 = αw 3) (diff : αw 0 ≠ αw 2)
    (c01 : cw 0 ≠ cw 1) (c23 : cw 2 ≠ cw 3) :
    RowsOrBreak a seed P r := by
  have depth i := CheckpointFileSchedule.accepted_index a seed (r i).1 ((verified_row a seed (P i) A (r i)).mp (accepted i)).2
  have key i := matching_checkpoints a seed (r 0).1 (r i).1 (depth 0) (depth i)
    (compatible_blocks a seed A (P 0) (P i) (r 0) (r i) s (accepted 0) (accepted i)
      (clean 0) (clean i) site (agree i) (input i))
  apply four_rows a seed P r A accepted key _ a01 a23 diff c01 c23
  intro i run
  have same := CheckpointBlockWide.matched_challenges a seed (P 0) (P i) A (r 0) (r i) s
    (accepted 0) (accepted i) (clean 0) site (agree i) (key i) run
  dsimp only at same
  refine same.trans ?_
  dsimp only
  rw [same]

end ProtogaLattice.Exec.IVC.CheckpointBlockAlpha
