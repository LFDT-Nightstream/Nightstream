import W24LinkedVerifier

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (positions resolve back resolves select select_fibres Clean bad_le)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed A : Type} [Finite Id] [Fintype Seed] (p : Seed → Experiment Id A)

theorem recorded_law (score : Seed → Short.Hash → Oracle Id → ℝ)
    (factors : ∀ seed hash fs other, (p seed).answered fs hash =
      (p seed).answered other hash → score seed hash fs = score seed hash other) :
    (𝔼 seed : Seed, 𝔼 hash : Short.Hash, 𝔼 fs : Oracle Id, score seed hash fs) =
    𝔼 c : Seed × Short.Hash × Oracle Id, 𝔼 fs : Paired.Tape Id,
      score c.1 c.2.1 (oracle resolve select fs c.2.2 c.2.1 (p c.1) []) := by
  simp only [expect_pair]
  refine Finset.expect_congr rfl fun seed _ => Finset.expect_congr rfl fun hash _ => ?_
  rw [← oracle_law resolve select (back := back hash) hash (resolves hash) select_fibres
    (p seed) [] (by simp) (score seed hash) (factors seed hash)]
  rw [Finset.expect_comm]

theorem unclean_bound (lim : ∀ seed, (p seed).Bound 66103 65537) :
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

theorem lift (test : (Seed × Short.Hash × Oracle Id) → Paired.Tape Id → ℝ) :
    (𝔼 c : Seed × Short.Hash × Oracle Id, 𝔼 fs : Paired.Tape Id, test c fs) =
    𝔼 sample : Starstream.Randomness Id ((Seed × Short.Hash × Oracle Id) × Paired.Tape Id),
      test sample.1.1 (Paired.feed sample.1.2 sample.2.1) := by
  refine Eq.trans ?_ (Starstream.lift_probability
    (fun (seed : (Seed × Short.Hash × Oracle Id) × Paired.Tape Id) (table : Starstream.Oracle Id) =>
      test seed.1 (Paired.feed seed.2 table)))
  rw [expect_pair (fun seed : (Seed × Short.Hash × Oracle Id) × Paired.Tape Id =>
    𝔼 table : Starstream.Oracle Id, test seed.1 (Paired.feed seed.2 table))]
  refine Finset.expect_congr rfl fun seed _ => ?_
  exact (Paired.law (test seed)).symm

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.recorded_law
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.unclean_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.lift
