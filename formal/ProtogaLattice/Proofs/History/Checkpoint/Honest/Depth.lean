import ProtogaLattice.Proofs.History.Checkpoint.Honest.Gamma

/-! # A single responsive fold after up to 63 previous reference folds -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame Circuit Kind14Verifier Math InteractiveGame
open InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockChosen (World)
open Rows.Sampler (compact reserve)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect compact reserve result
set_option maxRecDepth 4096

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus)
local notation "s" => List.ofFn salt
local notation "K" => Application.lane reference s
local notation "layout" => v1LaneLayout reference.room s reference.block reference.spans

def stateAfter : ℕ → (K).ProverState
  | 0 => initialState salt x
  | i+1 =>
    let ps := stateAfter i
    (K).proveStep layout x (i+1) ps (chainApp.witness ps.zi)

theorem after_honest (i : ℕ) (hi : i < 64) :
    LaneIVC.Honest Params.nega64ChallengeSet x (i+1) (stateAfter salt x i) := by
  induction i with
  | zero => exact initial_honest salt x
  | succ i ih =>
    have member : ∀ y ∈ negaChallenges Params.v1Modulus 64 2, y ∈ Params.nega64ChallengeSet.C := by
      rw [Params.nega64ChallengeSet_C]
      exact fun _ h => h
    have enc := (laneFprime_v1_encodes reference.room s reference.block reference.spans
      reference.fits chainApp.block.fitsSpans_fields).2.2
    rw [stateAfter]
    exact LaneIVC.proveStep_honest (X := K) (by decide) (by decide) (le_refl 64) (le_refl 2)
      Params.nega64ChallengeSet member (by change 64 < Params.v1Modulus; decide) layout enc x
      (ih (by omega)) (by omega) hi (chainApp.witness (stateAfter salt x i).zi)
      (chainApp.block_complete _).1

theorem depth_exact (i : ℕ) (hi : i < 64) :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b,
      indicator (compact reference s (producer reference s (stateAfter salt x i)) 16 (2^142) (2^142)
        (2^20) 3 (2^147) p (reserve 16 (2^142) 3 (2^147)) b =
          some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w))))) := by
  apply exact_mass
  intro p
  rw [result_eq reference s _ x (i+1) (after_honest salt x i hi) (by omega) hi]
  rfl

end ProtogaLattice.Exec.IVC.HistoryHonest
