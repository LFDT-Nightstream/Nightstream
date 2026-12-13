import ProtogaLattice.Proofs.Compression.Transfer.Controlled

/-! # Conditional work and success for one registered output and all its histories -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory

open AdaptiveFoldGame AkitaRegisteredJoin Compression Compression.Game Protocols.IVC Circuit ReplayWork AkitaCheckpoint
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC chance Finset.expect AkitaRegisteredJoin.verifyRegisteredBits
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4 + 4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (RegisteredLayout.setup h8 B spans)

theorem paid {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (real : Ω → Option (Runs lanes))
    (W tf hf ta ha : ℕ) (runs : k ≤ 32) (limit : W ≤ 2^100)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (published : List Bool) (foldControl akitaControl : ℕ)
    (rate : AkitaFamily.Target → ℝ)
    (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^ha)
    (foldHard : Solver.Hard published foldControl
      (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed) (1/2^hf))
    (akitaHard : ∀ I, Solver.Hard published akitaControl (AkitaFamily.wins I) (rate I))
    (p : JointOpening Ω (cfg).game W)
    (report : p.Tape → Option AkitaFamily.Report)
    (machines : AkitaFamily.Target → Emission p.Tape 1)
    (missed : chance (fun t => p.unmatched real (statements h8 seed B spans) t ∧ report t = none) ≤ 1/2^19)
    (digest : chance (fun t => AkitaFamily.digest (report t)) ≤ 1/2^19)
    (cap : chance (fun t => AkitaFamily.capacity (report t)) ≤ 1/2^19)
    (priced : ∀ I, (machines I).Priced published akitaControl W (calls 1879013896224768 W) ta)
    (emits : ∀ I, AkitaFamily.Emits report I (machines I).toPaired)
    (traces : ∀ c, ∃ ch : Chain ((lanes) c).scheme (v1LaneRelations h8 seed (B c) (spans c))
          (fromStrategy h8 seed B spans cfg W c p.strategy) 63,
        ch.Efficient (fun A E =>
          ((E.failures ((lanes) c).scheme (v1LaneRelations h8 seed (B c) (spans c))).card : ℝ) ≤
            (adaptiveRate W + 1/2^23) * Fintype.card (A.Tape × E.Coins)) ∧
        chance (collision ((lanes) c).scheme ch.last) ≤ 1/2^19 ∧
        ∃ em : Emission ch.last.Tape 63, em.Priced published foldControl W (3*W+4) tf ∧
          EmitsKernel (v1LaneRelations h8 seed (B c) (spans c))
            (breakBits h8 (B c) (spans c)) ch.last em.toPaired) :
    chance (fun ω => ∃ c, falseAt h8 seed B spans c (real ω)) ≤
      575/2^20 + 32*linearRate (tf + foldWork W tf) hf +
        linearRate (bindingWork 1879013896224768 W ta) ha := by
  have family := AkitaFamily.family_cost report (by decide : 0 < 1879013896224768)
    published akitaControl rate nonneg aggregate akitaHard machines priced emits
  have histories := controlled h8 B spans real W (by omega) hB p report missed digest cap family
    (F := linearRate (tf + foldWork W tf) hf) (by
      intro c
      obtain ⟨ch,steps,hash,em,paidTrace,emit⟩ := traces c
      exact ⟨ch,steps,hash,kernel_cost _ _ ch.last (breakWins h8 (B c) (spans c)) foldHard em paidTrace emit⟩)
  exact histories.trans (work_curve runs limit limit le_rfl le_rfl le_rfl le_rfl le_rfl le_rfl
    (by unfold linearRate; positivity))

theorem registered_work (st : Fin k → CompressedPrefix.Statement) (key : CompressedTranscript.Key)
    (budget W tf hf ta ha : ℕ) (runs : k ≤ 32) (limit : W ≤ 2^100)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (published : List Bool) (foldControl akitaControl : ℕ)
    (rate : AkitaFamily.Target → ℝ)
    (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^ha)
    (foldHard : Solver.Hard published foldControl
      (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed) (1/2^hf))
    (akitaHard : ∀ I, Solver.Hard published akitaControl (AkitaFamily.wins I) (rate I))
    (attackControl : ℕ)
    (couple : ∀ A : Solver, A.Admitted published attackControl → A.mean ≤ W →
      ∃ (p : JointOpening A.Coins (cfg).game W)
        (report : p.Tape → Option AkitaFamily.Report) (machines : AkitaFamily.Target → Emission p.Tape 1),
        chance (fun t => p.unmatched
          (fun r => verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
            (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
            (A.output r)) (statements h8 seed B spans) t ∧ report t = none) ≤ 1/2^19 ∧
        chance (fun t => AkitaFamily.digest (report t)) ≤ 1/2^19 ∧
        chance (fun t => AkitaFamily.capacity (report t)) ≤ 1/2^19 ∧
        (∀ I, (machines I).Priced published akitaControl W (calls 1879013896224768 W) ta) ∧
        (∀ I, AkitaFamily.Emits report I (machines I).toPaired) ∧
        ∀ c, ∃ ch : Chain ((lanes) c).scheme (v1LaneRelations h8 seed (B c) (spans c))
            (fromStrategy h8 seed B spans cfg W c p.strategy) 63,
          ch.Efficient (fun A E =>
            ((E.failures ((lanes) c).scheme (v1LaneRelations h8 seed (B c) (spans c))).card : ℝ) ≤
              (adaptiveRate W + 1/2^23) * Fintype.card (A.Tape × E.Coins)) ∧
          chance (collision ((lanes) c).scheme ch.last) ≤ 1/2^19 ∧
          ∃ em : Emission ch.last.Tape 63, em.Priced published foldControl W (3*W+4) tf ∧
            EmitsKernel (v1LaneRelations h8 seed (B c) (spans c))
              (breakBits h8 (B c) (spans c)) ch.last em.toPaired)
    (A : Solver) (admitted : A.Admitted published attackControl) (withinWork : A.mean ≤ W) :
    let success := chance (fun r => ∃ c, verifiedFalseHistory h8 seed B spans
      (verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
        (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget)
      c (A.output r))
    success ≤ 575/2^20 + 32*linearRate (tf + foldWork W tf) hf +
      linearRate (bindingWork 1879013896224768 W ta) ha ∧
    (Fits (tf + foldWork W tf) hf (bindingWork 1879013896224768 W ta) ha →
      success ≤ 831/2^20 ∧ success < 1/2^10) := by
  obtain ⟨p,report,machines,miss,digest,cap,prices,emit,traces⟩ :=
    couple A admitted withinWork
  let real := fun r => verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
    (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget (A.output r)
  have estimate := paid h8 B spans real W tf hf ta ha runs limit hB
    published foldControl akitaControl rate nonneg aggregate foldHard akitaHard p report machines
    miss digest cap prices emit traces
  refine ⟨estimate,fun fit => ?_⟩
  obtain ⟨price,small⟩ := ten_of_fits fit
  exact ⟨estimate.trans price,estimate.trans_lt (price.trans_lt small)⟩

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
