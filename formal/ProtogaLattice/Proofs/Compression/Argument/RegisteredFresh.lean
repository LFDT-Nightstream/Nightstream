import ProtogaLattice.Proofs.Compression.Argument.RegisteredData

/-! # Fresh round checks and the last challenge of each replayed sum-check -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered

open Circuit Compression.Verifier Compression.Lib Compression.Algebra
open Compress Compress.Lane CompressSetup CompressedVerifiedFile CompressedTranscript
attribute [local instance] fact_nonSquare_v1
local notation "q" => ProtogaLattice.Params.v1Modulus

theorem checked_last {n d : ℕ} {messages : Fin n → Chunk (d+1)} {draws : Fin n → E}
    {claim value : E} (positive : 0 < n)
    (checked : checkRounds messages draws claim = some value) :
    lastRound messages draws = value := by
  induction n generalizing claim with
  | zero => exact False.elim (Nat.not_lt_zero _ positive)
  | succ n ih =>
    rw [checkRounds] at checked
    split at checked
    · cases n with
      | zero =>
        rw [checkRounds] at checked
        exact Option.some.inj checked
      | succ n => exact ih (Nat.succ_pos _) checked
    · contradiction

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block q 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans
variable (runs : Runs (v1Runs h8 seed B spans))
  (wf : Fin k → Fin (2^19) → RqC q 64) (fresh : Fin k → FreshDraws)
local notation "f" => outputs h8 seed B spans runs wf fresh

theorem fresh_checked (c : Fin k) (ok : FreshOK (X c) (runs c).fresh (wf c)) :
    checkRounds (freshMessages h8 seed B spans runs wf fresh c) (fresh c).rho 0 = some ((f c).2.2.2) := by
  obtain ⟨_, pass, _⟩ := laneFresh_checked h8 seed B spans runs c (wf c) (fresh c) ok
  rw [← checked_last (by decide) pass] at pass
  exact pass

theorem fresh_final (c : Fin k) (ok : FreshOK (X c) (runs c).fresh (wf c)) :
    (f c).2.2.2 = combTruth 25 (freshTablesOf runs c (fun j => RqC.toRq (wf c j)) (f c).1)
      (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1 := by
  obtain ⟨_, pass, checked⟩ := laneFresh_checked h8 seed B spans runs c (wf c) (fresh c) ok
  have honest := freshCheck_honest ((X c).key.map RqC.toRq) (X c).b (X c).dk.cs.toSpec
    (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c)
    (fun j => RqC.toRq (wf c j)) (fresh c).alpha (fresh c).gamma (fresh c).rho
  rw [(freshOK_spec ok).1] at honest
  exact (checked_last (by decide) pass).trans (checked.2.2.trans honest.2.2.symm)

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered
