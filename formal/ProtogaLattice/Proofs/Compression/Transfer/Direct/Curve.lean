import ProtogaLattice.Proofs.Compression.Transfer.Direct.Reduction
import ProtogaLattice.Proofs.Compression.Transfer.Direct.JointPrice
import ProtogaLattice.Proofs.Compression.Transfer.Direct.Prices

/-! # False acceptance under fixed or producer-selected public statements -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory

open AdaptiveFoldGame Compression Compression.Game Protocols.IVC Circuit ReplayWork
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] chance Finset.expect
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4 + 4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (RegisteredLayout.setup h8 B spans)

theorem direct_ten (source : ClaimSource k) (key : CompressedTranscript.Key)
    (budget : ℕ)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (published : List Bool) (foldControl akitaControl : ℕ)
    (rate : AkitaFamily.Target → ℝ)
    (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^118)
    (foldHard : Solver.Hard published foldControl
      (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed) (1/2^137))
    (akitaHard : ∀ I, Solver.Hard published akitaControl (AkitaFamily.wins I) (rate I))
    (attackControl : ℕ)
    (tables : ∀ A : Solver, A.Admitted published attackControl → A.mean ≤ 2^22 → Readback A)
    (opening : ∀ (A : Solver) (adm : A.Admitted published attackControl) (small : A.mean ≤ 2^22),
      let X := tables A adm small
      X.solver.Admitted published akitaControl ∧
      ∃ (report : X.Tape → Option AkitaFamily.Report) (machines : AkitaFamily.Target → Paired X.Tape),
        chance (fun t => TableRead.wrongEvaluation h8 B spans key budget source
          A (2^34) X t ∧ report t = none) ≤ 1/2^20 ∧
        chance (fun t => AkitaFamily.digest (report t)) ≤ 1/2^19 ∧
        chance (fun t => AkitaFamily.capacity (report t)) ≤ 1/2^19 ∧
        (∀ I, (machines I).solver.Admitted published akitaControl ∧
          X.combined id (machines I) ≤ (jointAkita (2^21) (2^34)).charge A.mean) ∧
        (∀ I, AkitaFamily.Emits report I (machines I)))
    (replayTransfer : ∀ (A : Solver) (adm : A.Admitted published attackControl) (small : A.mean ≤ 2^22),
      let X := tables A adm small
      ∃ C : TableRead.Comparison X.Tape (2^21),
        chance (C.gap (TableRead.preliminary h8 B spans key budget source A (2^34) X)) ≤ 1/2^20)
    (foldTransfer : ∀ (A : Solver) (adm : A.Admitted published attackControl)
        (small : A.mean ≤ 2^22) (c : Fin k),
      let X := tables A adm small
      ∃ path : FoldInput.Route ⟨e,h8,B c,spans c,hB c⟩ seed (2^21) (2^128-1) (2^128-1)
          (fromResults h8 seed B spans cfg c
            (TableRead.result h8 B spans key budget source A (2^34) X)) 63,
        let ch := path.chain
        path.mismatchSum ≤ 63 * (1/2^23) ∧
        chance (collision ((lanes) c).scheme ch.last) ≤ 1/2^19 ∧
        ∃ em : Paired ch.last.Tape, em.solver.Admitted published foldControl ∧
          X.combined ch.original em ≤ (jointFold (2^21) (2^34)).charge A.mean ∧
          EmitsKernel (v1LaneRelations h8 seed (B c) (spans c))
            (breakBits h8 (B c) (spans c)) ch.last em)
    (A : Solver) (admitted : A.Admitted published attackControl) (within : A.mean ≤ 2^22) :
    let success := chance (fun r => ∃ s, source.read (A.output r) = some s ∧
      ∃ f, RegisteredReplay.verify s.statements (RegisteredLayout.inputs h8 B spans) key budget s.file = some f ∧
        ∃ c, let S := (lanes c).scheme
             let statement := s.statements c
             ¬ ∃ ws, ws.length = statement.steps ∧ S.ValidRun statement.z0 ws ∧
               ws.foldl S.step statement.z0 = statement.zn)
    success ≤ successBound k (2^21) (2^34) 137 118
      (jointFold (2^21) (2^34)) (jointAkita (2^21) (2^34)) A.mean ∧ success < 1/2^10 := by
  let E := TableRead.falseExecution h8 B spans key budget
  let fold := jointFold (2^21) (2^34)
  let akita := jointAkita (2^21) (2^34)
  suffices estimate : chance (fun r => E (source.read (A.output r))) ≤
      successBound k (2^21) (2^34) 137 118 fold akita A.mean by
    refine ⟨estimate,?_⟩
    change chance (fun r => E (source.read (A.output r))) < 1/2^10
    by_cases existsBad : ∃ input, E input
    · obtain ⟨input,bad⟩ := existsBad
      have limit := TableRead.lane_limit h8 B spans key budget bad
      exact lt_of_le_of_lt (estimate.trans (success_mono within)) (direct_ten_budget limit)
    · have clean := not_exists.mp existsBad
      simp only [chance,clean,ite_false,Finset.expect_const_zero]
      norm_num
  let X := tables A admitted within
  obtain ⟨_,report,machines,unreported,digest,cap,prices,emit⟩ := opening A admitted within
  obtain ⟨C,gap⟩ := replayTransfer A admitted within
  have nonnegMean := (show (0:ℝ) ≤ A.control + (A.published.length:ℝ) by positivity).trans A.control_le
  have family := AkitaFamily.loss_le report machines nonneg aggregate akitaHard
    (akita.nonneg nonnegMean) (fun I => ⟨(prices I).1,
      (X.report_le id _ (fun _ => rfl)).trans (prices I).2⟩) emit
  choose paths pathOK using foldTransfer A admitted within
  choose emitters emitterOK using fun c => (pathOK c).2.2
  let laneBound := 63 * (adaptiveRate (2^21) + 1/2^23) + 1/2^19 + fold.charge A.mean / 2^137
  have lane (c : Fin k) :
      let last := (paths c).chain.last
      63 * adaptiveRate (2^21) + (paths c).mismatchSum + chance (collision (lanes c).scheme last) +
        (emitters c).solverLoss (broken (v1LaneRelations h8 seed (B c) (spans c)) last)
          (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed) ≤ laneBound := by
    intro last
    obtain ⟨admission,cost,out⟩ := emitterOK c
    have affordable := (X.report_le (paths c).chain.original (emitters c)
      (paths c).chain.original_mean).trans cost
    dsimp only [laneBound]
    rw [mul_add]
    refine add_le_add (add_le_add (add_le_add le_rfl (pathOK c).1) (pathOK c).2.1) ?_
    rw [Paired.loss_eq,div_eq_mul_one_div]
    · exact (foldHard _ admission).trans (mul_le_mul_of_nonneg_right affordable (by positivity))
    · rintro t ⟨v,pending,valid⟩
      rw [out t v pending valid]
      exact breakWins h8 (B c) (spans c) v valid
  have total := Finset.sum_le_sum (s := Finset.univ) fun c _ => lane c
  rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul] at total
  have reduced := direct_reduction h8 B spans source key budget hB (2^34) (2^21)
    A X report machines C paths emitters
  apply reduced.trans
  rw [← expand,sharedLoss]
  refine add_le_add ?_ le_rfl
  refine (add_le_add (add_le_add total (add_le_add le_rfl gap))
    (add_le_add (add_le_add (add_le_add unreported digest) cap) family)).trans ?_
  dsimp only [laneBound,fold,akita]
  linarith only

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
