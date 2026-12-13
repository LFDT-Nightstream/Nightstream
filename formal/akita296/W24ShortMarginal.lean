import W24ShortProgram

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed : Type} [Finite Id] [Fintype Seed]
  (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

theorem recorded_law (score : Seed → Hash → Oracle Id → ℝ)
    (factors : ∀ seed hash fs other, (run cfg a s seed).answered fs hash =
      (run cfg a s seed).answered other hash → score seed hash fs = score seed hash other) :
    (𝔼 seed : Seed, 𝔼 hash : Hash, 𝔼 fs : Oracle Id, score seed hash fs) =
    𝔼 coins : Coins Id Seed, 𝔼 fs : Source Id,
      score coins.1 coins.2.1 (channel cfg a s coins fs) := by
  simp only [Coins, expect_pair]
  refine Finset.expect_congr rfl fun seed _ => Finset.expect_congr rfl fun hash _ => ?_
  rw [← oracle_law resolve select (back := back hash) hash (resolves hash) select_fibres
    (run cfg a s seed) [] (by simp) (score seed hash) (factors seed hash)]
  rw [Finset.expect_comm]
  refine Finset.expect_congr rfl fun aux _ => ?_
  exact (Padded.law (Id := Id) fun table =>
    score seed hash (oracle resolve select table aux hash (run cfg a s seed) [])).symm

theorem marginal :
    falseAcceptance cfg a s =
      𝔼 coins : Coins Id Seed, 𝔼 fs : Source Id,
        if Bad ((run cfg a s coins.1).eval (channel cfg a s coins fs) coins.2.1)
        then (1 : ℝ) else 0 := by
  refine recorded_law cfg a s (fun seed hash fs =>
    if Bad ((run cfg a s seed).eval fs hash) then (1 : ℝ) else 0) ?_
  intro seed hash fs other same
  rw [Digest.Run.eval_congr same]

theorem unclean_bound :
    (𝔼 coins : Coins Id Seed, 𝔼 fs : Source Id,
      if ¬ Clean (run cfg a s coins.1) (channel cfg a s coins fs) coins.2.1
      then (1 : ℝ) else 0) ≤ 1 / 2 ^ 200 := by
  have law := recorded_law cfg a s (fun seed hash fs =>
    if ¬ Clean (run cfg a s seed) fs hash then (1 : ℝ) else 0) (by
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
    refine le_trans ?_ (bad_le (run cfg a s seed) (check_bound cfg (a.limit s seed)) fs)
    refine le_of_eq (Finset.expect_congr rfl fun hash _ => ?_)
    exact if_congr ((not_congr not_or.symm).trans not_not) rfl rfl

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.recorded_law
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.marginal
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.unclean_bound
