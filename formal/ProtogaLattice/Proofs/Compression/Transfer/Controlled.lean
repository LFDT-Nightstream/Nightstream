import ProtogaLattice.Proofs.Compression.Transfer.KernelOutput
import ProtogaLattice.Proofs.Compression.Transfer.JointOpening
import ProtogaLattice.Proofs.Compression.Akita.Registered.Equations

/-! # Costs of the solvers that emit the actual reports -/

namespace ProtogaLattice.Exec.IVC.Lane

open AdaptiveFoldGame AkitaRegisteredJoin Compression Compression.Game Protocols.IVC Circuit ReplayWork
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC chance Finset.expect verifyRegisteredBits
set_option maxRecDepth 4096

namespace AkitaFamily

theorem direct {Ω : Type} [Fintype Ω] [Nonempty Ω] {published : List Bool} {limit bits : ℕ}
    {rate : Target → ℝ} {A : ℝ}
    (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^bits)
    (hard : ∀ I, Solver.Hard published limit (wins I) (rate I))
    (report : Ω → Option Report) (machines : Target → Paired Ω)
    (pos : 0 ≤ A)
    (cost : ∀ I, (machines I).solver.Admitted published limit ∧ (machines I).solver.mean ≤ A)
    (emit : ∀ I, Emits report I (machines I)) :
    chance (fun ω => (target (report ω)).isSome) ≤ A/2^bits := by
  rw [by_target]
  refine (Finset.sum_le_sum fun I _ => ((machines I).bound (hard I) (cost I).1 _
    (wins_of_emits report I _ (emit I))).trans
    (mul_le_mul_of_nonneg_right (cost I).2 (nonneg I))).trans ?_
  rw [← Finset.mul_sum,div_eq_mul_one_div]
  exact mul_le_mul_of_nonneg_left aggregate pos

end AkitaFamily

namespace BatchHistory

theorem kernel_direct {T : Types} {P : Type} (rel : Relations T)
    (encode : T.Break → List Bool) (st : Stage T P) {published : List Bool}
    {limit hf : ℕ} {F : ℝ} {win : List Bool → Prop}
    (validOutput : ∀ v, rel.breaks v → win (encode v))
    (hard : Solver.Hard published limit win (1/2^hf))
    (em : Paired st.Tape) (admitted : em.solver.Admitted published limit)
    (cost : em.solver.mean ≤ F) (emit : EmitsKernel rel encode st em) :
    chance (broken rel st) ≤ F/2^hf := by
  rw [div_eq_mul_one_div]
  refine (em.bound hard admitted _ ?_).trans (mul_le_mul_of_nonneg_right cost (by positivity))
  rintro t ⟨v,pending,valid⟩
  rw [emit _ v pending valid]
  exact validOutput v valid

variable {e k : ℕ} (h8 : 4 + 4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (RegisteredLayout.setup h8 B spans)

theorem controlled {Ω : Type} [Fintype Ω] [Nonempty Ω] (real : Ω → Option (Runs lanes))
    (Q : ℕ) (runs : k ≤ 64)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (p : JointOpening Ω (cfg).game Q)
    (report : p.Tape → Option AkitaFamily.Report)
    {F A : ℝ}
    (missed : chance (fun t => p.unmatched real (statements h8 seed B spans) t ∧ report t = none) ≤ 1/2^19)
    (digest : chance (fun t => AkitaFamily.digest (report t)) ≤ 1/2^19)
    (cap : chance (fun t => AkitaFamily.capacity (report t)) ≤ 1/2^19)
    (family : chance (fun t => (AkitaFamily.target (report t)).isSome) ≤ A)
    (traces : ∀ c, ∃ ch : Chain ((lanes) c).scheme (v1LaneRelations h8 seed (B c) (spans c))
          (fromStrategy h8 seed B spans cfg Q c p.strategy) 63,
        ch.Efficient (fun A E =>
          ((E.failures ((lanes) c).scheme (v1LaneRelations h8 seed (B c) (spans c))).card : ℝ) ≤
            (adaptiveRate Q + 1/2^23) * Fintype.card (A.Tape × E.Coins)) ∧
        chance (collision ((lanes) c).scheme ch.last) ≤ 1/2^19 ∧
        chance (broken (v1LaneRelations h8 seed (B c) (spans c)) ch.last) ≤ F) :
    chance (fun ω => ∃ c, falseAt h8 seed B spans c (real ω)) ≤
      sharedLoss k Q (adaptiveRate Q + 1/2^23) (1/2^19) (1/2^19) (1/2^19) A (1/2^19) F := by
  let E := fun view => ∃ c, falseAt h8 seed B spans c view
  have reject : ¬ E none := by rintro ⟨_,_,eq,_⟩; cases eq
  have lifted := p.transfer real (statements h8 seed B spans) E reject
  simp only [E,same_event] at lifted
  have ideal : prob p.strategy (restore (cfg).game Q []) (fun r => ∃ c, FalseHistory c r) ≤
      k * (63 * (adaptiveRate Q + 1/2^23) + 1/2^19 + F) + Q * (1/2^120) := by
    refine prob_batch p.strategy _ FalseHistory (allClear h8 seed B spans cfg)
      ((cfg).sound (RegisteredLayout.premises h8 B spans runs) p.strategy Q) ?_
    intro c
    obtain ⟨ch,steps,hash,kernel⟩ := traces c
    exact selected_lane h8 seed B spans cfg Q c p.strategy hB ch steps hash kernel
  have bad : chance (p.unmatched real (statements h8 seed B spans)) ≤
      1/2^19 + 1/2^19 + 1/2^19 + A :=
    (AkitaFamily.split_reports report _).trans (add_le_add (add_le_add (add_le_add missed digest) cap) family)
  exact lifted.trans (add_le_add ideal bad)

end BatchHistory

end ProtogaLattice.Exec.IVC.Lane
