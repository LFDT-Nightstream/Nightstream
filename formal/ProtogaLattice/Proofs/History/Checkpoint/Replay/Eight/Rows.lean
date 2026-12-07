import ProtogaLattice.Proofs.History.Checkpoint.Block.Alpha
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Collapse
import ProtogaLattice.Proofs.History.Checkpoint.Block.Chosen

/-! # Row annihilation or a checked binding failure across two four-leaf runs -/

namespace ProtogaLattice.Exec.IVC.CheckpointEightRows
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockLeaf CheckpointRoundCausal
  CheckpointPredecessor CheckpointJointSum CheckpointKernelCheck CheckpointBlockAlpha
  HistoryAddressResume CheckpointSupport Math Protocols OracleComp OracleSpec CheckpointBlockChosen

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.nega64ChallengeSet
variable (a : Application) (seed : List UInt8)
abbrev Index := Bool × Fin 4
variable (P : Bool → Fin 4 → World) (r : Bool → Fin 4 → Submission a seed)
local notation "H" => fun b i => leafOracle a seed (P b i)
local notation "C" => fun b => ch a seed (H b 0) (Prod.fst (r b 0))
local notation "L" => fun b i => CheckpointLeaf.read a seed (H b i) (r b i)
local notation "UV" => fun b => candidate (L b 0) (L b 1)
local notation "Root" => fun b => Prod.fst (r b 0)
def Break : Prop :=
  (∃ i j : Index, CheckpointTerminalRows.DigestCollision a seed (r i.1 i.2).1 (r j.1 j.2).1) ∨
    ∃ i j k : Index, kernel a seed (difference (L i.1 i.2) (L j.1 j.2) (L k.1 k.2)) = true

open CheckpointBlockExposure
open CheckpointRingFork (addr)
theorem collapse (A : OracleComp Mixed (Option (Submission a seed)))
    (accepted : ∀ b i, evalWithAnswerFn (answers (P b i)) (simulateQ (lower a seed) (verified a seed A)) = some (r b i))
    (four : ∀ b, RowsOrBreak a seed (P b) (r b))
    (sigma : ∀ b i, addr a seed .sigma (r b i).1 = addr a seed .sigma (Root false))
    (early : (Root false).running = (Root true).running → (C false).βlo = (C true).βlo ∧
      (C false).ρ = (C true).ρ ∧ (C false).lam = (C true).lam)
    (sep : (C false).σ ≠ (C true).σ)
    (inner : ∀ b, (L b 0).1 ≠ (L b 1).1) :
    Break a seed P r ∨
      (∀ bit : Bool, witnessRow a seed (H false 0) (Root false) (if bit then (UV false).2 else (UV false).1) bit = 0 ∧
        witnessRow a seed (H true 0) (Root true) (if bit then (UV true).2 else (UV true).1) bit = 0) ∧
      ((Root false).proof.F 0).toRq = 0 ∧ ((Root true).proof.F 0).toRq = 0 := by
  classical
  by_cases bad : Break a seed P r
  · exact Or.inl bad
  right
  have ok b i := verified_check a seed _ A _ (accepted b i)
  have gamma (b : Bool) (i : Fin 4) :
      HistoryReplayGammaLimit.address a seed (r b i).1 = HistoryReplayGammaLimit.address a seed (Root false) := by
    have vk := (CheckpointRingCausal.compatible a seed .sigma _ _ (sigma b i)).1
    exact (CheckpointRound.compatible a seed _ _ 24 (CheckpointValueAddress.compatible a seed _ _ vk).1).1
  have inputs := CheckpointGammaFork.same_inputs a seed _ _ (gamma true 0).symm
    (CheckpointTreeRows.depth a seed _ _ (ok false 0)) (CheckpointTreeRows.depth a seed _ _ (ok true 0))
  have run : (Root false).running = (Root true).running := by
    by_contra ne
    exact bad (Or.inl ⟨(false,0),(true,0),ne,inputs.2.2⟩)
  have st : fileStatement a seed (Root false) = fileStatement a seed (Root true) := by
    simp only [fileStatement,inputs.1,inputs.2.1,run]
  let k : Fin 4 → Index := ![(false,0),(false,1),(true,0),(true,1)]
  let O i := H (k i).1 (k i).2
  let S i := r (k i).1 (k i).2
  have comp := CheckpointPairComparison.checked_at_gamma a seed O S (fun i => ok _ _)
    (fun i => gamma (k i).1 (k i).2) (inner false) (inner true)
  have same : UV true = UV false := by
    rcases comp with ⟨i,collision⟩ | eq | br | br
    · exact (bad (Or.inl ⟨k 0,k i,collision⟩)).elim
    · exact eq
    · exact (bad (Or.inr ⟨k 0,k 1,k 2,br⟩)).elim
    · exact (bad (Or.inr ⟨k 0,k 1,k 3,br⟩)).elim
  have eqns (b : Bool) :
      ∀ bit : Bool, let row := witnessRow a seed (H b 0) (Root b) (if bit then (UV b).2 else (UV b).1) bit
        row 0 + (C b).σ.toRq * row 1 = 0 ∧ (C b).δ.toRq * row 1 = (if bit then 0 else ((Root b).proof.F 0).toRq) := by
    rcases four b with ⟨i,col⟩ | br | br | rows
    · exact (bad (Or.inl ⟨(b,0),(b,i),col⟩)).elim
    · exact (bad (Or.inr ⟨(b,0),(b,1),(b,2),br⟩)).elim
    · exact (bad (Or.inr ⟨(b,0),(b,1),(b,3),br⟩)).elim
    · exact rows
  have mem (b : Bool) : (C b).σ.toRq ∈ Params.nega64ChallengeSet.C := by
    have draw := CheckpointRingFork.challenge a seed (H b 0) .sigma (Root b)
    change (C b).σ = _ at draw
    rw [draw,Params.nega64ChallengeSet_C]
    exact toRq_sampleChallenge_mem (by decide : 5 ≤ Params.v1Modulus) _
  have unit := Params.nega64ChallengeSet.isUnit_sub _ (mem false) _ (mem true) (fun eq => sep (RqC.toRq_injective eq))
  obtain ⟨beta,rho,lam⟩ := early run
  have other := eqns true
  rw [same] at other ⊢
  exact SigmaCollapse.rows a seed _ _ _ _ (UV false) (sigma true 0).symm st beta rho lam unit (eqns false) other
end ProtogaLattice.Exec.IVC.CheckpointEightRows
