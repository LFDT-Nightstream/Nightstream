import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Block
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Terminal
import ProtogaLattice.Proofs.History.Checkpoint.Block.Identities

/-! # The two affine ring equations checked by a capped pair -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairRing
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockFamily
  CheckpointNestedBlock CheckpointPhysicalPair CheckpointPairProgram CheckpointBlockLeaf CheckpointPairCertificate
  CheckpointReplayResidual CheckpointRoundCausal CheckpointBlockMatch CheckpointJointSum RoK.SelectedCheckpoint

variable (a : Application) (seed : List UInt8) (p : World) (v : Reading a seed)

noncomputable abbrev row (b : Bool) :=
  let w := recovered a seed v
  witnessRow a seed (leafOracle a seed p) v.original.1 (if b then w.2 else w.1) b

noncomputable abbrev challenges := ch a seed (leafOracle a seed p) v.original.1

def Identities : Prop :=
  let c := challenges a seed p v
  ∀ b : Bool, let r := row a seed p v b
    (r 0 + c.σ.toRq*r 1) + c.αF.toRq*(c.δ.toRq*r 1 - (if b then 0 else (v.original.1.proof.F 0).toRq)) = 0

theorem identities (A : Producer a seed) (slack n L : ℕ) (bits : Retry.Tape (Coin slack) n)
    (hit : (attemptPair a seed A slack n L bits).run p = some v)
    (clean : Clean a seed (guardedRun a seed A) p) :
    CheckpointPhysicalReport.checkBytes a seed (CheckpointReplayMatch.digestBytes a seed v.original.1 v.alternate.1) = true ∨
      Identities a seed p v := by
  have full := uncapped a seed A slack n L p bits v hit
  rw [CheckpointPairProgram.value] at full
  obtain ⟨pair,ret,rfl⟩ := Option.map_eq_some_iff.mp full
  unfold counted at ret
  dsimp only at ret
  split at ret
  next => contradiction
  next orig raw =>
    split at ret <;> try contradiction
    next s site =>
      split at ret
      next live =>
        let x := finalInput a seed orig.1 p
        let base : CheckpointBlockVisit.Completion s.before := ⟨p,live.1⟩
        let read := report a seed x s.next s.before
        change (trial base live.2.1 live.2.2 read slack n bits).1.map (fun v => (orig,v)) = some pair at ret
        obtain ⟨⟨q,alt⟩,got,rfl⟩ := Option.map_eq_some_iff.mp ret
        have accepted := CheckpointFixedRow.verified_output a seed p A orig raw
        have both := CheckpointBlockIdentities.attempt_identities a seed A orig s base accepted clean site live.2.1 live.2.2 n
          (trialTape base live.2.2 slack n bits) q alt got
        rcases both with col | eqn
        · exact Or.inl (CheckpointReplayMatch.checked_digest a seed _ _ col)
        right
        obtain ⟨yes,_,_,_⟩ := attempt_result base live.2.1 live.2.2 read n (trialTape base live.2.2 slack n bits) q alt got
        obtain ⟨_,address,_⟩ := (report_iff a seed x s.next s.before q alt).mp yes
        have firstEq : CheckpointLeaf.read a seed (leafOracle a seed p) orig = leaf a seed orig (finalWords (p x)) :=
          Prod.ext (leaf_challenge a seed p orig) rfl
        have secondEq : CheckpointLeaf.read a seed (leafOracle a seed q) alt = leaf a seed alt (finalWords (q x)) :=
          Prod.ext (by rw [leaf_challenge]; change _ = (CheckpointFinalEntry.decode (finalWords (q x))).toRq; rw [fileOutput,address]) rfl
        dsimp only at eqn
        rw [firstEq,secondEq] at eqn
        exact eqn
      next => contradiction

local notation "R" => CheckpointRingFork.R
local notation "Q" => Params.v1Modulus
open scoped Classical BigOperators
open Finset Fintype

noncomputable def select (rows : Bool → R × R) := if rows false ≠ (0,0) then false else true

noncomputable def ringRoot (z : R × R) (y : Block) : Bool :=
  decide (z ≠ (0,0) ∧ z.1 + (CheckpointFinalEntry.decode (alphaWords y)).toRq * z.2 = 0)

noncomputable def sigmaRows (b : Bool) : R × R := (row a seed p v b 0,row a seed p v b 1)

noncomputable def alphaRows (b : Bool) : R × R :=
  let z := sigmaRows a seed p v b
  let c := challenges a seed p v
  (z.1+c.σ.toRq*z.2,c.δ.toRq*z.2 - (if b then 0 else (v.original.1.proof.F 0).toRq))

theorem selected_ne (rows : Bool → R × R) (nz : ∃ b, rows b ≠ (0,0)) : rows (select rows) ≠ (0,0) := by
  unfold select
  split
  next ne => exact ne
  next no =>
    obtain ⟨b,ne⟩ := nz
    cases b
    · exact (no ne).elim
    · exact ne

theorem row_roots (wrong : CheckpointTerminalPair.WrongRow a seed p v) (eqns : Identities a seed p v) :
    ringRoot (sigmaRows a seed p v (select (sigmaRows a seed p v))) (p (CheckpointSigmaBlock.rawInput a seed v.original.1 p)) = true ∨
    ringRoot (alphaRows a seed p v (select (alphaRows a seed p v))) (p (finalInput a seed v.original.1 p)) = true := by
  have nz : ∃ b, sigmaRows a seed p v b ≠ (0,0) := by
    obtain ⟨b,i,ne⟩ := wrong
    refine ⟨b,fun zero => ne ?_⟩
    fin_cases i
    · exact congrArg Prod.fst zero
    · exact congrArg Prod.snd zero
  let b := select (sigmaRows a seed p v)
  have nz' := selected_ne _ nz
  by_cases hit : (alphaRows a seed p v b).1 = 0
  · left
    apply decide_eq_true
    refine ⟨nz',?_⟩
    have sigma := (CheckpointSigmaBlock.file_challenges a seed v.original.1 p).1
    change (challenges a seed p v).σ = _ at sigma
    change (sigmaRows a seed p v b).1 + _ * (sigmaRows a seed p v b).2 = 0
    rw [←sigma]; exact hit
  · right
    have ne : alphaRows a seed p v b ≠ (0,0) := fun equal => hit (congrArg Prod.fst equal)
    apply decide_eq_true
    refine ⟨selected_ne _ ⟨b,ne⟩,?_⟩
    have alpha := (CheckpointFinalBlock.file_challenges p a seed v.original.1).1
    change (challenges a seed p v).αF = CheckpointFinalEntry.decode (alphaWords (p (finalInput a seed v.original.1 p))) at alpha
    rw [←alpha]
    exact eqns _

def splitWords : Block ≃ Words × ((Fin 7 → F) × (Fin 4 → F)) where
  toFun b := (alphaWords b,(fun i => b.1 ⟨5+i.val,by have := i.isLt; change _ < 12; omega⟩,b.2))
  invFun v := (Fin.append v.1 v.2.1,v.2.2)
  left_inv b := by apply Prod.ext; · funext i; fin_cases i <;> rfl
                   · rfl
  right_inv v := by
    obtain ⟨x,y,c⟩ := v
    apply Prod.ext
    · funext i; fin_cases i <;> rfl
    · apply Prod.ext
      · funext i; fin_cases i <;> rfl
      · rfl

theorem words_mean (test : Words → ℝ) : (𝔼 y : Block, test (alphaWords y)) = 𝔼 x, test x := by
  rw [Fintype.expect_equiv splitWords (fun b => test (alphaWords b)) (fun z => test z.1) (fun _ => rfl),
    ←univ_product_univ,expect_product]
  simp only [Fintype.expect_const]

noncomputable def affineLoss (N : ℕ) : ℝ := ((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-N : ℕ))

theorem ring_mass (z : R × R) (h : CheckpointFullOutput.Hist Block) (N : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 y : CheckpointFullOutput.Unused h, CheckpointFullRetry.flag (ringRoot z y.val)) ≤ affineLoss N := by
  have whole : (𝔼 y : Block, if ringRoot z y then (1:ℝ) else 0) ≤ (1+1/2^171)/5^64 := by
    by_cases zero : z = (0,0)
    · simp only [ringRoot,zero,ne_self_iff_false,false_and,decide_false,Bool.false_eq_true,ite_false,expect_const_zero]
      positivity
    · have ne : z.1 ≠ 0 ∨ z.2 ≠ 0 := by by_contra! both; exact zero (Prod.ext both.1 both.2)
      simp only [ringRoot,eq_true zero,true_and,decide_eq_true_eq]
      rw [words_mean (fun x => if z.1 + (CheckpointFinalEntry.decode x).toRq*z.2 = 0 then (1:ℝ) else 0)]
      exact CheckpointFoldResidual.affine_atom _ _ ne
  simpa only [CheckpointFullRetry.flag,affineLoss,CheckpointLambdaUniform.block_card,Nat.cast_pow] using
    CheckpointLambdaUniform.restrict_output (ringRoot z) _ whole h N size (by simpa only [CheckpointLambdaUniform.block_card] using room)

end ProtogaLattice.Exec.IVC.CheckpointPairRing
