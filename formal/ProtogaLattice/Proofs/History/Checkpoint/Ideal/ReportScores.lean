import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmObserver

/-! # Exact scores of canonical report projections for any seeded return rule -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable {b cap : ℕ} (F : Family b)
variable (K : ∀ a seed, Producer a seed → World → Word cap → Option (ReturnProof a seed))
noncomputable def entriesOf (x : Trial b cap) : Entry :=
  let A := F x.1 x.2.1
  ⟨A.1,List.ofFn x.1,K A.1 (List.ofFn x.1) A.2 x.2.2.1 x.2.2.2⟩

noncomputable def kernelOf :=
  average F fun a s A => 𝔼 p, 𝔼 w, indicator (Solved s (reportBytes (K a s A p w)))

theorem vector_score :
    kernelOf F K = scoreBits F cap (vector ∘ entriesOf F K) VectorWin := rfl

noncomputable def digestOf :=
  average F fun a s A => 𝔼 p, 𝔼 w, indicator
    (Collides (result A (environment a s p)) (reportBytes (K a s A p w)))

attribute [local irreducible] result digestBits Duplex.hash Circuit.laneAccDigest
theorem digest_score
    (valid : ∀ z t p w, FromRow (result (F z t).2 (environment (F z t).1 (List.ofFn z) p))
      (K (F z t).1 (List.ofFn z) (F z t).2 p w)) :
    digestOf F K = scoreBits F cap (digest ∘ entriesOf F K) DigestWin := by
  unfold digestOf average scoreBits
  refine expect_congr rfl fun z _ => expect_congr rfl fun t _ =>
    expect_congr rfl fun p _ => expect_congr rfl fun w _ => ?_
  exact congrArg indicator (propext (digest_output _ _ (valid z t p w)))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
