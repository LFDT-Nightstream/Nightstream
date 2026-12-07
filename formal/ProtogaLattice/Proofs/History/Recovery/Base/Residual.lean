import ProtogaLattice.Proofs.History.Recovery.Base.Reader

/-! # Commitment, coefficient and circuit checks for an arbitrary accepted base fold -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseResidual
open Math Protocols Protocols.IVC AdaptiveFoldGame CheckpointBaseOpening Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)
set_option maxRecDepth 8000
local notation "c" => LaneIVC.foldChallenge (a.lane seed) f

theorem commitment (accept : f.Accepted (a.scheme seed) (a.relation seed)) (initial : f.running.cm = 0)
    (nz : RqC.toRq c ≠ 0) : (a.lane seed).key *ᵥ recover a seed f = f.fresh.1 := by
  have affine := (accepted_leaf a seed f accept).1
  simp only [initial,Pi.zero_apply,RqC.toRq_zero,Fin.sum_univ_one,Fin.cons_zero,Fin.cons_succ] at affine
  have image : (a.lane seed).key *ᵥ f.witness = c • f.fresh.1 := by
    funext i
    apply RqC.toRq_injective
    rw [← RqC.commit_eq_mulVec,RqC.toRq_commit]
    exact (congrFun affine i).trans (by simp [RqC.toRq_mul])
  change (a.lane seed).key *ᵥ (Lane.AkitaTerminalPower.challengeInverse c • f.witness) = _
  rw [mulVec_smul,image,smul_smul,mul_comm,CheckpointBaseOpening.inverse a seed f nz,one_smul]

theorem file_iff (accept : f.Accepted (a.scheme seed) (a.relation seed))
    (nz : RqC.toRq c ≠ 0) :
    let X := a.lane seed
    let w := recover a seed f
    CheckpointBaseReader.candidate a seed f c = some (.inl (0,w)) ↔
      (a.relation seed).running f.folds f.running 0 ∧
      (∀ j, RqC.infNorm (w j) ≤ 1) ∧ X.dk.cs.satC (pubZC X.lay X.dk.cs f.fresh.2 w) = true := by
  intro X w
  constructor
  · intro hit
    have opened := CheckpointBaseReader.candidate_valid _ _ _ _ _ hit
    exact ⟨opened.1,opened.2.2⟩
  · rintro ⟨run,rest⟩
    have yes : laneDecide X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma f.folds) f.running 0 = true := run
    simp only [laneDecide,Bool.and_eq_true,decide_eq_true_eq] at yes
    have initial := yes.1.1.symm
    rw [mulVec_zero] at initial
    have cm := commitment a seed f accept initial nz
    have opened : f.Extracted (a.relation seed) (.inl (0,w)) := ⟨run,cm,rest⟩
    have ok := (CheckpointPredecessor.checkOpening_iff a seed f 0 w).2 opened
    change (if CheckpointPredecessor.checkOpening a seed f 0 w then _ else _) = _
    rw [ite_eq_left ok]
    rfl

theorem hit_iff (accept : f.Accepted (a.scheme seed) (a.relation seed)) (initial : f.running = laneInitAcc)
    (nz : RqC.toRq c ≠ 0) :
    let X := a.lane seed
    let w := recover a seed f
    CheckpointBaseReader.candidate a seed f c = some (.inl (0,w)) ↔
      (∀ j, RqC.infNorm (w j) ≤ 1) ∧ X.dk.cs.satC (pubZC X.lay X.dk.cs f.fresh.2 w) = true := by
  intro X w
  have run : (a.relation seed).running f.folds f.running 0 := by
    rw [initial]
    exact laneDecide_mono _ _ _ _ _ (Nat.zero_le _) (laneDecide_init _ _ _ _ _)
  exact (file_iff a seed f accept nz).trans (and_iff_right run)

end ProtogaLattice.Exec.IVC.CheckpointBaseResidual
