import ProtogaLattice.Proofs.Compression.Batch.Realization

/-! # Full-size reference execution with independently specified starts -/

namespace ProtogaLattice.RoK.Batch.Reference

open Math Exec Exec.Circuit Exec.IVC Exec.IVC.Lane
open scoped Classical BigOperators
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
set_option maxRecDepth 4096
attribute [local irreducible] Check readTables chainF Duplex.hash LaneIVC.fold

noncomputable section

abbrev Starts := Fin 32 → Fin 4 → Fin Params.v1Modulus

def profile : Profile 17 32 where
  h8 := by decide
  lanes := by decide
  app := fun _ => chainApp.block
  spans := fun _ => chainApp.block.fields
  fits := fun _ => laneFprimeOn_v1_fits _ le_rfl

theorem fits (c : Fin 32) : (profile.app c).FitsSpans (profile.spans c) :=
  chainApp.block.fitsSpans_fields

variable (z : Starts)

def runs : profile.Programs :=
  fun c => ⟨63,z c,fun i => chainApp.witness (chainF^[i] (z c))⟩

theorem iterate (c : Fin 32) (i : ℕ) :
    (runs z c).state (profile.lane c) i = chainF^[i] (z c) := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [Run.state,ih,Function.iterate_succ_apply']
    exact (chainApp.block_complete _).2

theorem valid (c : Fin 32) : (runs z c).Valid (profile.lane c) := by
  intro i _
  rw [iterate]
  exact (chainApp.block_complete _).1

def publicInputs (c : Fin 32) : CompressedPrefix.Statement := ⟨64,z c,chainF^[64] (z c)⟩

theorem inputs : profile.request (runs z) = publicInputs z := by
  funext c
  unfold Profile.request
  rw [iterate]
  rfl

def masks : Blinders (Row 32) where
  mask i _ _ := negaOfIntCoeffs fun _ => ↑(i.val+1)
  small i _ := norm64.vecNorm_le_iff.mpr fun _ =>
    negaInfNorm_ofIntCoeffs_le (fun _ => by simp only [Int.natAbs_natCast]; omega)

variable (enc : Encoding profile.Paths profile.Index)

def prover := profile.honest (runs z) fits (valid z) masks enc

theorem full :
    Admitted (prover z enc) (2^55) ∧
    (𝔼 M, 𝔼 O, if profile.Verify enc M O (publicInputs z) (prover z enc (M,O))
      then (1:ℝ) else 0) = 1 ∧
    (∀ M O, Profile.recovered (prover z enc) M O distinctTrials = profile.tables (runs z) ∧
      profile.Extracts enc (prover z enc) M O distinctTrials) ∧
    (𝔼 M, 𝔼 O, 𝔼 T : Fin retries → Coins, if Profile.recovered (prover z enc) M O T ≠
      profile.tables (runs z) then (1:ℝ) else 0) ≤ replayError := by
  rw [← inputs]
  exact ⟨profile.admitted (runs z) fits (valid z) masks enc,
    profile.acceptance_one (runs z) fits (valid z) masks enc,
    profile.recovers (runs z) fits (valid z) masks enc,
    profile.recovery_error (runs z) fits (valid z) masks enc⟩

end
end ProtogaLattice.RoK.Batch.Reference
