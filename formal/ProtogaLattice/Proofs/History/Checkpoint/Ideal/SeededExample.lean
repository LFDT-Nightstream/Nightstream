import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SeededSubmission
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.PresetFile
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.TableLimit

/-! # A priced one-step submission for every setup seed -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Seeded
open Protocols.IVC AdaptiveFoldGame LaneCost CheckpointBlockWork CheckpointVerifierBudget
  Finset Fintype
open CheckpointBlockChosen (World)
open Kind14History (Seed)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] drive Lost Reports Failed
set_option maxRecDepth 4096
open Kind14Verifier Kind14Work FiniteStageAdvance
open CheckpointChosenTape (bytes Tape)

private theorem prefix_count (n : ℕ) : 2^n ≤ Fintype.card (FiniteStageAdvance.Prefix n) := by
  let encode (v : Fin n → Bool) : FiniteStageAdvance.Prefix n := ⟨List.ofFn v, by simp⟩
  have inj : Function.Injective encode := fun _ _ h => List.ofFn_injective (congrArg Subtype.val h)
  have count := Fintype.card_le_of_injective encode inj
  rwa [Fintype.card_fun,Fintype.card_fin,Fintype.card_bool] at count

theorem lookup_price : 2^100 < tablePrice 8205993688 := by
  have count := prefix_count 256
  unfold tablePrice Kind14Work.price TabulatedControl.translated boundedProfile
  simp only
  omega

attribute [local irreducible] idealRate pinnedRate Miss Kind14Verifier.positiveBytes Kind14Verifier.positiveSubmission

private theorem miss_of_accepted (z : Seed) (c : Profile) (t : Tapes c.width)
    (bs : List Bool) (s : Kind14History.Submission)
    (h : Kind14Arguments.decode bs = some s ∧ 0 < s.steps.toNat ∧
      verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ∧ hasRun s z) :
    Miss z bs c t CheckpointDeployedWorld.world :=
  always_missed z s bs c h.1 h.2.2.1 h.2.1 t

theorem positive_miss (z : Seed) (c : Profile) (t : Tapes c.width) :
    Miss z (positiveBytes z) c t CheckpointDeployedWorld.world :=
  miss_of_accepted z c t (positiveBytes z) (positiveSubmission z) (positive_accepted z)

variable {bits : ℕ → ℕ} (A : Run bits)

noncomputable def pinnedMiss (c : Profile) :=
  mean A fun z bs => pinnedRate (Miss z bs c)

noncomputable def idealMiss :=
  mean A fun z bs => idealRate (Miss z bs long)

theorem idealMiss_le : idealMiss A ≤ 1/2^100 := by
  unfold idealMiss mean
  exact expect_le univ_nonempty fun z _ =>
    expect_le univ_nonempty fun t _ => (small_miss z (bytes A t z)).le

theorem priced_example :
    ∃ (p : MachineProfile) (B : Run (fun _ => 0)),
      fitsPrice (tablePrice 8205993688) p ∧ TabulatedControl.Admits p (fun _ => 0) B ∧
      (∀ t z, bytes B t z = positiveBytes z) ∧
      (∀ c, pinnedMiss B c = 1) ∧ idealMiss B ≤ 1/2^100 ∧ evidenceChance 32 B falseFile = 0 := by
  obtain ⟨p,B,fit,adm,writes⟩ := table_writes positiveBytes 8205993688 (fun z => (positive_size z).le)
  have out (t : CheckpointChosenTape.Tape (fun _ => 0)) (z : Seed) : bytes B t z = positiveBytes z := by
    unfold bytes
    apply Eq.trans _ (writes z)
    apply congrArg (B (seedBits (List.ofFn z)))
    exact Subsingleton.elim _ _
  refine ⟨p,B,fit,adm,out,?_,idealMiss_le B,?_⟩
  · intro c
    simp only [pinnedMiss,mean,pinnedRate,indicator,out,positive_miss,ite_true,Fintype.expect_const]
  · have zero : (evidenceChance 32 B falseFile : ℝ) = 0 := by
      rw [CheckpointChosenTape.average]
      simp only [CheckpointChosenTape.mass,out,positive_true,ite_false,Fintype.expect_const]
    exact_mod_cast zero

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Seeded
