import ProtogaLattice.Proofs.Compression.Batch.Average
import ProtogaLattice.Proofs.Compression.Batch.Reference
import ProtogaLattice.Proofs.Compression.Batch.Result

/-! # Numeric security bounds and the admitted reference producer -/

namespace ProtogaLattice.RoK.Batch

open Gates Profile Exec.IVC.Lane Finset
open scoped Classical BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096
attribute [local irreducible] Check verify decode Profile.Verify

variable {e k : ℕ} (P : Profile e k) (enc : Encoding P.Paths P.Index)
  {Tape : Type} [Fintype Tape] [Nonempty Tape] (A : Tape → Prover k)
  (s : Tape → SampleSpace (Row k) → Request k)

theorem affine_ten (adm : ∀ r, Admitted (A r) (2^72))
    (hard : MatrixMSIS (2^116) (1/2^12)) :
    (𝔼 r, 𝔼 M, 𝔼 O, if P.Verify enc M O (s r (M,O)) (A r (M,O)) ∧
        ∃ c, let S := (v1Runs P.h8 ScheduledFile.pinnedSeed P.app P.spans c).scheme
             let u := s r (M,O) c
             ¬∃ ws, ws.length = u.steps ∧ S.ValidRun u.z0 ws ∧ ws.foldl S.step u.z0 = u.zn
      then (1:ℝ) else 0) < 1/2^10 := by
  refine lt_of_le_of_lt ?_ (lt_of_le_of_lt (P.bound enc A adm s hard) numerical)
  refine expect_le_expect fun r _ => expect_le_expect fun M _ => expect_le_expect fun O _ => ?_
  split_ifs with h bad
  · exact le_rfl
  · exact False.elim (bad h)
  · norm_num
  · exact le_rfl

theorem affine_recovery (adm : ∀ r, Admitted (A r) (2^72))
    (hard : MatrixMSIS (2^116) (1/2^12)) :
    (∀ r (T : Fin (2^42) → Coins), Build id ∅ (P.extract (A r) T) (2^116)) ∧
    (𝔼 r, 𝔼 M, 𝔼 O, 𝔼 T : Fin (2^42) → Coins,
      if P.Lost enc (A r) (s r (M,O)) (M,O) T then (1:ℝ) else 0) ≤ replayError + 1/2^12 ∧
    replayError + 1/2^12 < 1/2^10 := by
  refine ⟨fun r T => P.extract_cost (A r) regular T (adm r),?_,numerical⟩
  exact (expect_le_expect (g := fun _ => replayError + 1/2^12)
    (fun r _ => P.lost_bound enc (A r) regular (adm r) (s r) hard)).trans_eq (Fintype.expect_const _)

theorem affine_mean_ten (size : Tape → ℕ) (adm : ∀ r, Admitted (A r) (size r))
    (small : meanSize size ≤ 2^61) (hard : MatrixMSIS (2^116) (1/2^12)) :
    P.success enc A s ≤ replayError + 1/2^12 + meanSize size / (2^72+1) ∧
    P.success enc A s < 1/2^10 := by
  have h := P.average enc A s size adm hard
  exact ⟨by simpa only [circuitBudget,Nat.cast_pow,Nat.cast_ofNat] using h,
    lt_of_le_of_lt h (mean_numerical size small)⟩

open Reference in
theorem affine_reference (z : Starts) :
    let code := profile.encoding
    let honest := prover z code
    Meter (Query 32) ∅ honest (2^55) 1 ∧ Admitted honest (2^55) ∧
    (𝔼 M, 𝔼 O, if profile.Verify code M O (publicInputs z) (honest (M,O))
      then (1:ℝ) else 0) = 1 ∧
    (∀ M O, profile.Recovered code (publicInputs z) M O (honest (M,O))
      (readTables honest (M,O) distinctTrials)) ∧
    (𝔼 M, 𝔼 O, 𝔼 T : Fin (2^42) → Coins, if readTables honest (M,O) T ≠
      profile.tables (runs z) then (1:ℝ) else 0) ≤ replayError := by
  intro code honest
  obtain ⟨cost,accepted,recovers,loss⟩ := full z code
  have metered := (profile.assignment (runs z) fits (valid z)).metered Reference.masks
    profile.degree code (row_bound profile.lanes.2)
  refine ⟨metered.pad (by decide) le_rfl,cost,accepted,fun M O => ?_,loss⟩
  have ok := profile.accepts (runs z) fits (valid z) Reference.masks code M O
  rw [inputs] at ok
  exact profile.recovery code honest _ M O distinctTrials ok (recovers M O).2

end ProtogaLattice.RoK.Batch
