import W24LinkedDistribution

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (positions positions_le resolve select Clean)
open Pieces.V2.Linked.Verifier (Experiment Oracle recorded_law)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed A : Type}

theorem bad_le (run : Experiment Id A) (bounded : run.Bound 37375 1151) (fs : Oracle Id) :
    (𝔼 hash : Short.Hash, if Digest.Run.Collided fs hash run ∨
        Digest.Run.Guessed fs positions hash run then (1 : ℝ) else 0) ≤ 1 / 2 ^ 200 := by
  refine (Digest.Run.terminal_le fs positions positions_le (fun _ => rfl) bounded).trans ?_
  rw [Replay.Bytes.card_bytes, Nat.choose_two_right]
  norm_num

variable [Finite Id] [Fintype Seed] (p : Seed → Experiment Id A)

theorem unclean_bound (lim : ∀ seed, (p seed).Bound 37375 1151) :
    (𝔼 c : Seed × Short.Hash × Oracle Id, 𝔼 fs : Paired.Tape Id,
      if ¬ Clean (p c.1) (oracle resolve select fs c.2.2 c.2.1 (p c.1) []) c.2.1
      then (1 : ℝ) else 0) ≤ 1 / 2 ^ 200 := by
  have law := recorded_law p (fun seed hash fs =>
    if ¬ Clean (p seed) fs hash then (1 : ℝ) else 0) (by
      intro seed hash fs other same
      exact if_congr (not_congr (and_congr (not_congr (Digest.Run.collided_congr same))
        (not_congr (Digest.Run.guessed_congr positions same)))) rfl rfl)
  refine law.symm.le.trans ?_
  cases isEmpty_or_nonempty Seed with
  | inl h => simp
  | inr h =>
    refine (Finset.expect_le_expect fun seed _ => ?_).trans
      (Finset.expect_const Finset.univ_nonempty (1 / (2 : ℝ) ^ 200)).le
    rw [Finset.expect_comm]
    refine (Finset.expect_le_expect fun fs _ => ?_).trans
      (Finset.expect_const Finset.univ_nonempty (1 / (2 : ℝ) ^ 200)).le
    refine le_trans ?_ (bad_le (p seed) (lim seed) fs)
    refine le_of_eq (Finset.expect_congr rfl fun hash _ => ?_)
    exact if_congr ((not_congr not_or.symm).trans not_not) rfl rfl

end
end ProtogaLattice.Akita.Fresh24.History

#audit_axioms ProtogaLattice.Akita.Fresh24.History.bad_le
#audit_axioms ProtogaLattice.Akita.Fresh24.History.unclean_bound
