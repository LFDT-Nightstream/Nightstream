import ProtogaLattice.Proofs.Compression.Transfer.Controlled
import ProtogaLattice.Proofs.Compression.Transfer.Cutoff
import ProtogaLattice.Proofs.Compression.Transfer.SuccessCurve

/-! # Success against the original verifier and work required at every target probability -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory

open AdaptiveFoldGame AkitaRegisteredJoin Compression Compression.Game Protocols.IVC Circuit ReplayWork AkitaCheckpoint
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC chance Finset.expect AkitaRegisteredJoin.verifyRegisteredBits
set_option maxRecDepth 4096

theorem fold_charge {Ω : Type} [Fintype Ω] [Nonempty Ω] (em : Emission Ω 63)
    {prep Q t : ℕ} (h : em.account.Priced prep (3*Q+4) t) (u : ℝ) :
    em.solver.mean ≤ (replayFold Q t).charge u := by
  simpa only [SolverCost.charge,replayFold,Nat.cast_zero,zero_mul,add_zero] using
    em.cost_bound.trans (fold_mean em.account h)

theorem akita_charge {Ω : Type} [Fintype Ω] [Nonempty Ω] (em : Emission Ω 1)
    {prep Q t : ℕ} (h : em.account.Priced prep (calls 1879013896224768 Q) t) (u : ℝ) :
    em.solver.mean ≤ (replayAkita Q t).charge u := by
  simpa only [SolverCost.charge,replayAkita,Nat.cast_zero,zero_mul,add_zero] using
    em.cost_bound.trans (opening_mean em.account (by decide) h)

variable {e k : ℕ} (h8 : 4 + 4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (RegisteredLayout.setup h8 B spans)

theorem registered_curve (st : Fin k → CompressedPrefix.Statement) (key : CompressedTranscript.Key)
    (budget W Q H hf ha : ℕ) (fold akita : SolverCost) (runs : k ≤ 64)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (published : List Bool) (foldControl akitaControl : ℕ)
    (rate : AkitaFamily.Target → ℝ)
    (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^ha)
    (foldHard : Solver.Hard published foldControl
      (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed) (1/2^hf))
    (akitaHard : ∀ I, Solver.Hard published akitaControl (AkitaFamily.wins I) (rate I))
    (attackControl : ℕ)
    (couple : ∀ A : Solver, A.Admitted published attackControl → A.mean ≤ W →
      ∃ (p : JointOpening A.Coins (cfg).game Q)
        (report : p.Tape → Option AkitaFamily.Report) (machines : AkitaFamily.Target → Paired p.Tape),
        chance (fun t => p.unmatched
          (A.cut H (verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
            (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget))
          (statements h8 seed B spans) t ∧ report t = none) ≤ 1/2^19 ∧
        chance (fun t => AkitaFamily.digest (report t)) ≤ 1/2^19 ∧
        chance (fun t => AkitaFamily.capacity (report t)) ≤ 1/2^19 ∧
        (∀ I, (machines I).solver.Admitted published akitaControl ∧
          (machines I).solver.mean ≤ akita.charge A.mean) ∧
        (∀ I, AkitaFamily.Emits report I (machines I)) ∧
        ∀ c, ∃ ch : Chain ((lanes) c).scheme (v1LaneRelations h8 seed (B c) (spans c))
            (fromStrategy h8 seed B spans cfg Q c p.strategy) 63,
          ch.Efficient (fun A E =>
            ((E.failures ((lanes) c).scheme (v1LaneRelations h8 seed (B c) (spans c))).card : ℝ) ≤
              (adaptiveRate Q + 1/2^23) * Fintype.card (A.Tape × E.Coins)) ∧
          chance (collision ((lanes) c).scheme ch.last) ≤ 1/2^19 ∧
          ∃ em : Paired ch.last.Tape, em.solver.Admitted published foldControl ∧
            em.solver.mean ≤ fold.charge A.mean ∧
            EmitsKernel (v1LaneRelations h8 seed (B c) (spans c))
              (breakBits h8 (B c) (spans c)) ch.last em)
    (A : Solver) (admitted : A.Admitted published attackControl) :
    let success := chance (fun r => ∃ c, verifiedFalseHistory h8 seed B spans
      (verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
        (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget)
      c (A.output r))
    (A.mean ≤ W → success ≤ successBound k Q H hf ha fold akita A.mean) ∧
    (∀ target : ℝ, target ≤ success →
      min (W:ℝ) ((target - fixedLoss k Q hf ha fold akita) / slope k H hf ha fold akita) ≤ A.mean) ∧
    (∀ target : ℝ, successBound k Q H hf ha fold akita W < target → target ≤ success → (W:ℝ) < A.mean) := by
  let verify := verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
    (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
  let E := fun view => ∃ c, falseAt h8 seed B spans c view
  have estimate : A.mean ≤ W → chance (fun r => E (verify (A.output r))) ≤
      successBound k Q H hf ha fold akita A.mean := by
    intro within
    obtain ⟨p,report,machines,miss,digest,cap,prices,emit,traces⟩ := couple A admitted within
    have nonnegMean := (show (0:ℝ) ≤ A.control + (A.published.length:ℝ) by positivity).trans A.control_le
    have family := AkitaFamily.direct nonneg aggregate akitaHard report machines
      (akita.nonneg nonnegMean) prices emit
    have selected := controlled h8 B spans (A.cut H verify) Q runs hB p report miss digest cap family
      (F := fold.charge A.mean / 2^hf) (by
        intro c
        obtain ⟨ch,steps,hash,em,allowed,cost,out⟩ := traces c
        exact ⟨ch,steps,hash,kernel_direct _ _ ch.last (breakWins h8 (B c) (spans c))
          foldHard em allowed cost out⟩)
    exact ((A.cutoff H verify E).trans (add_le_add selected le_rfl)).trans_eq (expand ..)
  exact ⟨estimate,at_success estimate,at_ceiling estimate⟩

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
