import ProtogaLattice.Proofs.History.Checkpoint.Replay.SingleProposal
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Machines

/-! # Reached proposal budgets for the seven-attempt verifier bound -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Protocols.IVC Kind14History CheckpointHistoryReplay CheckpointChosenApplication
  CheckpointChosenTape CheckpointReachedAccumulator CheckpointSingleProposal
  HistoryChainSoundness
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

def single : Limits := ⟨1,0,0,0,0,0,128⟩

variable {a : ℕ → ℕ} {A : Run a} (w : ℕ) (src : ReplaySource A)

def SiteBounds : Prop :=
  ∀ (z : Seed) (t : Tape a) (v : Kind14Arguments.Arguments) (s : Submission),
    let raw := boundedSource (seven w single) src z t
    FalseFile z raw →
    Kind14Arguments.encoding.decode (raw.run pinned) = some v →
    v.check = some s →
    Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () →
    let P := CheckpointClearFileProducer.producer (s.key z) (replay raw v)
    ReachedSites (s.key z) single w (fun _ => 7) 64 (CheckpointClearHistory.start (s.key z) P)

theorem sites_half (sites : SiteBounds w src) : HalfAttempts (seven w single) src := by
  intro z t v s raw bad read check ok
  obtain ⟨_,valid⟩ := submission_value z raw v s read check ok
  let k := s.key z
  let B := replay raw v
  let P := CheckpointClearFileProducer.producer k B
  have accepted := (CheckpointClearFileProducer.original_claim k B).symm ▸
    CheckpointClearFileProducer.accepted k _ valid
  have len := ClearVerifierDepth.accepted_steps k.app (List.ofFn k.seed) _ accepted
  have inv : Invariant 64 (CheckpointReachedPair.stateAt k (CheckpointClearHistory.start k P) pinned) := by
    rw [CheckpointClearHistory.start_value]
    exact initial _ len accepted
  exact attempt_bound k single _ w (fun _ => 7) rfl le_rfl 64 inv (sites z t v s bad read check ok)

theorem from_sites (sites : SiteBounds w src)
    (fits : ∀ z t, ((src.produce z t).trace pinned).length ≤ w) :
    (evidenceChance 32 A falseFile : ℝ) ≤ 2 * (state (seven w single) src +
      accumulator (seven w single) src + kernel (seven w single) src) :=
  seven_bound src w single (sites_half w src sites) fits

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
