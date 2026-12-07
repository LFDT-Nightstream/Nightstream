import ProtogaLattice.Proofs.History.Checkpoint.Replay.Parent.Gate

/-! # Reading discrepancies on compatible stacking replays of a checked parent -/

namespace ProtogaLattice.Exec.IVC.CheckpointGatedStacking
open Math Protocols Protocols.IVC RoK LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
  HistoryFoldCollision CheckpointEndRead CheckpointBlockLeaf CheckpointBlockExposure CheckpointPermutation
  CheckpointZeroReplay CheckpointSavedPair CheckpointFullOutput CheckpointParentGate CheckpointLambdaPoly
  CheckpointJointSum CheckpointRoundCausal OracleComp OracleSpec
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
variable (A : _root_.OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "P" => checked k A
local notation "oracle(" p ")" => leafOracle k.app seed p

open CheckpointLambdaBlock in
theorem compatible_readings (p q : Equiv.Perm Block) (r t : Row) (one : usable k P p r) (two : usable k P q t)
    (s : SelectedCheckpoint.Site Block (Option Row))
    (found : (SelectedCheckpoint.inspect (rawInput k.app seed r.1 p)
      (forward (CheckpointEmbeddedSite.guarded k P)) []).run (PermQuery.answer p) = .found s)
    (agree : Agrees q s.before) (same : rawInput k.app seed r.1 p = rawInput k.app seed t.1 q) :
    evidence k r t ∨ ∀ side, claim k.app seed r.1 side = claim k.app seed t.1 side ∧
      actual k.app seed oracle(p) r.1 (zeroCandidate k r) side =
      actual k.app seed oracle(q) t.1 (zeroCandidate k t) side := by
  obtain ⟨_,v1,v0,beta,rho,st | collision⟩ := returned_matching k.app seed P p q r t s
    ((raw_value k P p).symm.trans one.1) ((raw_value k P q).symm.trans two.1)
    one.2.2.1 two.2.2.1 one.2.1 two.2.1 found agree same
  swap
  · exact .inl (.inl (CheckpointReplayMatch.checked_digest k.app seed r.1 t.1 collision))
  have run : r.1.running = t.1.running := congrArg (fun z => z.acc) st
  by_cases eq : r.2 = t.2
  · exact .inr (fun side => ⟨by simp only [claim,v1,v0],
      by simp only [actual,readings,run,beta,rho,zeroCandidate,eq]⟩)
  · exact .inl (.inr (CheckpointAdaptiveRow.different k _ 16384 (by decide) r.2 t.2
      one.2.2.2.2 (run ▸ two.2.2.2.2) eq))

theorem selected_side (p : Equiv.Perm Block) (r : Row) (one : usable k P p r) (wrong : readingMismatch k r p) :
    ∃ side : Bool, let uv := zeroCandidate k r
                   let v := claim k.app seed r.1 side
                   let w := actual k.app seed oracle(p) r.1 uv side
                   let d := polynomial k.app seed v w
                   v ≠ w ∧ d ≠ 0 ∧ d.totalDegree ≤ 3 ∧
                     (witnessRow k.app seed oracle(p) r.1 (if side then uv.2 else uv.1) side ≠ 0 ∨
                       MvPolynomial.eval (ch k.app seed oracle(p) r.1).lam d = 0) := by
  have sides : ∃ side, claim k.app seed r.1 side ≠ actual k.app seed oracle(p) r.1 (zeroCandidate k r) side := by
    rcases wrong with ⟨i,ne⟩ | ne
    · exact ⟨true,fun h => ne (congrFun h i.castSucc)⟩
    · exact ⟨false,fun h => ne (congrFun h (Fin.last 5))⟩
  obtain ⟨side,ne⟩ := sides
  refine ⟨side,ne,polynomial_ne k.app seed _ _ ne,degree k.app seed _ _,?_⟩
  by_cases zero : witnessRow k.app seed oracle(p) r.1 (if side then (zeroCandidate k r).2 else (zeroCandidate k r).1) side = 0
  · right
    rw [eval_eq,sub_eq_zero]
    exact CheckpointScanResidual.parent_projection k r.1 _ p ((returned k A p r).1 one.1).2 side zero
  · exact .inl zero

open CheckpointLambdaBlock in
theorem replay_outside_root (p q : Equiv.Perm Block) (r t : Row) (one : usable k P p r) (two : usable k P q t)
    (s : SelectedCheckpoint.Site Block (Option Row))
    (found : (SelectedCheckpoint.inspect (rawInput k.app seed r.1 p)
      (forward (CheckpointEmbeddedSite.guarded k P)) []).run (PermQuery.answer p) = .found s)
    (agree : Agrees q s.before) (same : rawInput k.app seed r.1 p = rawInput k.app seed t.1 q)
    (side : Bool)
    (outside : MvPolynomial.eval (ch k.app seed oracle(q) t.1).lam
      (polynomial k.app seed (claim k.app seed r.1 side)
        (actual k.app seed oracle(p) r.1 (zeroCandidate k r) side)) ≠ 0) :
    (∃ bs ∈ CheckpointZeroRound.reportBytes k r t, CheckpointPhysicalReport.checkBytes k.app seed bs = true) ∨
      witnessRow k.app seed oracle(q) t.1 (if side then (zeroCandidate k t).2 else (zeroCandidate k t).1) side ≠ 0 := by
  rcases compatible_readings k A p q r t one two s found agree same with ev | fixed
  · exact .inl (CheckpointZeroRound.evidence_bytes k r t ev)
  · right
    intro zero
    obtain ⟨claimed,actualEq⟩ := fixed side
    apply outside
    rw [claimed,actualEq,eval_eq,sub_eq_zero]
    exact CheckpointScanResidual.parent_projection k t.1 _ q ((returned k A q t).1 two.1).2 side zero

open CheckpointLambdaBlock CheckpointLambdaUniform CheckpointValueMix in
theorem silent_return_bound (p : Equiv.Perm Block) (r : Row) (one : usable k P p r)
    (s : SelectedCheckpoint.Site Block (Option Row))
    (found : (SelectedCheckpoint.inspect (rawInput k.app seed r.1 p)
      (forward (CheckpointEmbeddedSite.guarded k P)) []).run (PermQuery.answer p) = .found s)
    (side : Bool) (wrong : claim k.app seed r.1 side ≠ actual k.app seed oracle(p) r.1 (zeroCandidate k r) side)
    (N : ℕ) (size : s.before.length ≤ N) (room : N < Params.v1Modulus^16) :
    let x := rawInput k.app seed r.1 p
    (𝔼 y : Unused s.before, if ∃ (q : Equiv.Perm Block) (t : Row),
      Agrees q s.before ∧ q x = y.val ∧ rawInput k.app seed t.1 q = x ∧ usable k P q t ∧
      (∀ bs ∈ CheckpointZeroRound.reportBytes k r t, CheckpointPhysicalReport.checkBytes k.app seed bs ≠ true) ∧
      witnessRow k.app seed oracle(q) t.1 (if side then (zeroCandidate k t).2 else (zeroCandidate k t).1) side = 0
      then (1:ℝ) else 0) ≤ rootLoss N := by
  intro x
  apply le_trans _ (unused_root k.app seed _ _ wrong s.before N size room)
  apply Finset.expect_le_expect
  intro y _
  by_cases hit : ∃ (q : Equiv.Perm Block) (t : Row),
      Agrees q s.before ∧ q x = y.val ∧ rawInput k.app seed t.1 q = x ∧ usable k P q t ∧
      (∀ bs ∈ CheckpointZeroRound.reportBytes k r t, CheckpointPhysicalReport.checkBytes k.app seed bs ≠ true) ∧
      witnessRow k.app seed oracle(q) t.1 (if side then (zeroCandidate k t).2 else (zeroCandidate k t).1) side = 0
  · rw [ite_eq_left hit]
    obtain ⟨q,t,agree,reply,address,two,noReport,zero⟩ := hit
    have root : MvPolynomial.eval (ch k.app seed oracle(q) t.1).lam
        (CheckpointLambdaPoly.polynomial k.app seed (claim k.app seed r.1 side) (actual k.app seed oracle(p) r.1 (zeroCandidate k r) side)) = 0 := by
      by_contra outside
      rcases replay_outside_root k A p q r t one two s found agree address.symm side outside with ⟨bs,mem,ok⟩ | nonzero
      · exact noReport bs mem ok
      · exact nonzero zero
    rw [file_challenge,address,reply,eval_eq,sub_eq_zero] at root
    rw [ite_eq_left root]
  · rw [ite_eq_right hit]
    split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointGatedStacking
