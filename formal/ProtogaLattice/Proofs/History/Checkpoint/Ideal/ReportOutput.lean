import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportControl
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionReduction

/-! # One output suffices for both seeded games -/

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

noncomputable def gameBits (r : Entry) : List Bool :=
  match r.2.2 with
  | some (.inl (.inr _)) => vector r
  | some (.inr _) => digest r
  | _ => []

attribute [local irreducible] result digestBits Duplex.hash Circuit.laneAccDigest

section
variable {a : Application} {seed : List UInt8}
  (row : Option (Submission a seed)) (e : Option (ReturnProof a seed))

theorem game_vector (hit : Solved seed (reportBytes e)) :
    VectorWin row (gameBits ⟨a,seed,e⟩) := by
  rcases e with _ | ((pair|v)|⟨x,y⟩)
  · exact absurd hit (no_kernel seed)
  · exact absurd hit (no_kernel seed)
  · exact hit
  · exact absurd hit (digest_not_kernel seed x.running y.running)

theorem game_digest (valid : FromRow row e) (hit : Collides row (reportBytes e)) :
    DigestWin row (gameBits ⟨a,seed,e⟩) := by
  rcases e with _ | ((pair|v)|files)
  · exact absurd hit (no_digest row)
  · exact absurd hit (no_digest row)
  · exact absurd hit (kernel_not_digest row v)
  · exact (digest_output row _ valid).mp hit

end

theorem win_mono {p q : Prop} (h : p → q) : indicator p ≤ indicator q := by
  unfold indicator
  split
  next h₁ => rw [ite_eq_left (h h₁)]
  · split <;> norm_num

variable {b cap : ℕ} (F : Family b)
variable (K : ∀ a seed, Producer a seed → World → Word cap → Option (ReturnProof a seed))

theorem vector_covered :
    kernelOf F K ≤ scoreBits F cap (gameBits ∘ entriesOf F K) VectorWin := by
  unfold kernelOf average scoreBits
  refine expect_le_expect fun z _ => expect_le_expect fun t _ =>
    expect_le_expect fun p _ => expect_le_expect fun w _ => win_mono ?_
  exact game_vector (result (F z t).2 (environment (F z t).1 (List.ofFn z) p))
    (K _ _ (F z t).2 p w)

theorem digest_covered
    (valid : ∀ z t p w, FromRow (result (F z t).2 (environment (F z t).1 (List.ofFn z) p))
      (K (F z t).1 (List.ofFn z) (F z t).2 p w)) :
    digestOf F K ≤ scoreBits F cap (gameBits ∘ entriesOf F K) DigestWin := by
  unfold digestOf average scoreBits
  refine expect_le_expect fun z _ => expect_le_expect fun t _ =>
    expect_le_expect fun p _ => expect_le_expect fun w _ => win_mono ?_
  exact game_digest _ _ (valid z t p w)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
