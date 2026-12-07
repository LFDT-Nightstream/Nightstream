import ProtogaLattice.Proofs.History.Extraction.Adaptive.Terminal.Reduction
import ProtogaLattice.Proofs.Security.StateHash.Profile

/-!
# Framed state-hash security at the adaptive terminal reporter budget
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalReduction

open Protocols.IVC

theorem binary_prefixes (k n : ℕ) (fits : k ≤ n) : 2^k ≤ Fintype.card (TapeTable.Prefix n) := by
  let encodeBits (bits : Fin k → Bool) : TapeTable.Prefix n :=
    ⟨(List.ofFn bits).map some, by simpa using fits⟩
  have injective : Function.Injective encodeBits := by
    intro a b eq
    have h := congrArg Subtype.val eq
    exact List.ofFn_injective (List.map_injective_iff.mpr (fun _ _ => Option.some.inj) h)
  simpa only [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin] using Fintype.card_le_of_injective encodeBits injective

theorem joint_control (depth : ℕ) (wire : Wire) (attack : MachineProfile) :
    2^256 ≤ (jointProfile depth wire attack).control := by
  let n := 256 + 1 + attack.tape.eval 256 + 0 + 1
  have prefixes := binary_prefixes 256 n (by dsimp [n]; omega)
  change _ ≤ 11 + (bound depth wire attack + 5) * Fintype.card (TapeTable.Prefix n)
  have scaled := Nat.mul_le_mul_right (Fintype.card (TapeTable.Prefix n))
    (show 1 ≤ bound depth wire attack + 5 by omega)
  rw [Nat.one_mul] at scaled
  omega

/-- A framed header fitting the stated width precludes a subunit A2 bound at the exact
reporter budget used in the finite-table history reduction. -/
theorem framed_history_limit (depth : ℕ) (base : Wire) (header : Encoding FramedStateHash.Header)
    (a : Application) (attack : MachineProfile) (δ : ℚ)
    (fits : FramedStateHash.evidenceWidth header a + 14 ≤ 2^256)
    (hard : BoundedSuccess (collisionWins (FramedStateHash.wire base header))
      (jointProfile depth (FramedStateHash.wire base header) attack) δ) : 1 ≤ δ := by
  apply FramedStateHash.full_advantage base header a _ _ (fits.trans (joint_control ..)) _ hard
  intro n
  simp only [jointProfile,TerminalTable.jointProfile,TerminalTable.profile,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_C]
  omega

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalReduction
