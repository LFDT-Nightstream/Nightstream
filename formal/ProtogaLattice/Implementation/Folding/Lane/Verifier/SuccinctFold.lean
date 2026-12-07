import ProtogaLattice.Implementation.Folding.Lane.Verifier.SuccinctFoldCost
import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Digest
import ProtogaLattice.Implementation.Folding.Lane.Verifier.Compact.Prefix
import ProtogaLattice.Implementation.Folding.Lane.Verifier.TableCost

/-!
# Succinct online verification with polynomial digest preprocessing for the fixed v1 lane
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.SuccinctFold

theorem control_lower : 2^248384 ≤ VerifierTableCost.control := by
  calc
    2^248384 = 2^(8*31048) := congrArg (fun k : ℕ => 2^k) (by decide : 248384=8*31048)
    _ = (2^8)^31048 := pow_mul 2 8 31048
    _ = 256^31048 := congrArg (fun k : ℕ => k^31048) (by decide : 2^8=256)
    _ ≤ _ := VerifierPrefixTable.labels_lower VerifierTableCost.lookup

theorem succinct : ∃ (prepControl : ℕ) (prep : Polynomial ℕ),
    succinct_fold prepControl VerifierTableCost.control prep (Polynomial.C 31048) (Polynomial.C 5952) := by
  obtain ⟨control,time,run⟩ := FoldProverSetupDigest.digest.realizes
  refine ⟨control,time,fun s => s.lane.pp,run,?_,?_⟩
  · intro s proof
    simp only [Polynomial.eval_C,message_length]
    exact le_rfl
  · have key : (fun c : Check => c.bytes c.1.lane.pp) = VerifierTableCost.wire := by funext c; rfl
    rw [key]
    simpa only [Polynomial.eval_C] using VerifierTableCost.online VerifierCompact.prefix_agrees

end ProtogaLattice.Exec.IVC.LaneCost.SuccinctFold
