import Mathlib.Algebra.Field.ZMod
import ProtogaLattice.Implementation.Nebula.Circuit.Basic
import ProtogaLattice.Implementation.Nebula.Circuit.Framing
import ProtogaLattice.Proofs.Nebula.Memory.Round
import ProtogaLattice.Proofs.Nebula.Memory.SetupCheck
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Game

/-!
# The memory fingerprint bound at v1's field

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Adapted from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/FieldFingerprint.lean`
(Apache-2.0; see `NOTICE`), at v1's `F = F_q` (`|F| = q`) with three independent copies, the
challenges in `Fin 3 → F`, in place of SuperNeo's one pair over its `K`.

* `fieldIsDomain`: `F` is a domain, since `q` is prime.
* `field_copiesBadChallenges_frequency`: the first part of the bound on `F`, `ε_test ≤ (m / q)^3`.
* `field_wholeRun_bad_frequency`: the whole-run challenge game of
  `paper/decisions/DR-037-whole-run-memory.md` at v1 with the Poseidon2 chains, on at most 87,040
  tuples a side: `Pr[bad] ≤ 2^−142 + E[retry disagreement]`, each retry disagreement a Poseidon2
  transcript collision between the chain inputs of two accepted runs.
-/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory ProtogaLattice.Compression ProtogaLattice.Compression.Game
open Fin.CommRing

/-- `F` is a domain, since `q` is prime. -/
instance fieldIsDomain : IsDomain F := inferInstanceAs (IsDomain (ZMod fieldModulus))

theorem field_card : Fintype.card F = fieldModulus := Fintype.card_fin _

/-- The first part of the fingerprint bound at v1 with three copies over `F`. -/
theorem field_copiesBadChallenges_frequency {p : Geometry} (fits : p.FitsWord fieldModulus)
    {A B : Multiset Tuple} {m : ℕ} (different : A ≠ B) (small : ∀ τ ∈ A + B, τ.Small p)
    (sizeA : Multiset.card A ≤ m) (sizeB : Multiset.card B ≤ m) :
    ((BadChallenges (E := Fin 3 → F) p A B).card : ℝ) / Fintype.card (Fin 3 → F) ≤
      ((m : ℝ) / fieldModulus) ^ 3 := by
  have bound := copiesBadChallenges_frequency (K := F) (copies := 3) fits different small sizeA sizeB
  rwa [field_card] at bound

/-- The second part of the fingerprint bound at v1 with three copies over `F`, for one segment of
the challenge game: `Pr[Err] ≤ (m_mem / q)^3 + Pr[Err and the retry disagrees]`, and every
disagreeing pair gives a collision among the two calls' chain inputs. -/
theorem field_segment_fingerprint_bound {Digest : Type} {ctx : Context (Fin 3 → F) Digest}
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord fieldModulus) (inp : EtaInput Digest)
    (k : ℕ) {Coins : Type} [Fintype Coins]
    (play : (Fin 3 → F) × Coins → Option (List StepRecords))
    (closes : ∀ c z, play c = some z → (inp.view k z).ClosesAt ctx c.1) :
    ((errors play fun z => ¬ ((inp.view k z).multisets ctx.plan.toGeometry).Balanced).card : ℚ≥0) /
        Fintype.card ((Fin 3 → F) × Coins) ≤
      ((ctx.plan.maxTuples : ℚ≥0) / fieldModulus) ^ 3 +
        ((disagreements play fun z => ¬ ((inp.view k z).multisets ctx.plan.toGeometry).Balanced).card :
            ℚ≥0) /
          ((Fintype.card ((Fin 3 → F) × Coins) : ℚ≥0) * (successes play).card) ∧
      ∀ q ∈ disagreements play (fun z => ¬ ((inp.view k z).multisets ctx.plan.toGeometry).Balanced),
        ∃ z z', play q.1 = some z ∧ play q.2 = some z' ∧
          CollisionIn ctx.hash ((inp.view k z).chainInputs ctx) ((inp.view k z').chainInputs ctx) := by
  have bound := segment_fingerprint_bound (K := F) valid fits inp k play closes
  rwa [field_card] at bound

/-- The memory round at v1 under state restoration: a prover that asks for at most `Q` challenges
names a view and a challenge on which the round goes wrong with probability at most
`Q (m_mem / q)^3`. -/
theorem field_memoryRound_sound {Digest : Type} [Nonempty Digest] (ctx : Context (Fin 3 → F) Digest)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord fieldModulus)
    (s : Strategy (Option (SegmentView Digest × (Fin 3 → F)))) (Q : ℕ) :
    prob s (restore (memoryRound ctx) Q [])
        (fun r => ¬ ∀ a, r = some a → ¬ RoundBad ctx a.1 a.2) ≤
      Q * (((ctx.plan.maxTuples : ℝ) / fieldModulus) ^ 3) := by
  have bound := memoryRound_sound (K := F) ctx valid fits s Q
  rwa [field_card] at bound

/-- The whole-run challenge game at v1 with the Poseidon2 chains, on a valid plan whose words and
lanes fit the field and whose whole run has at most 87,040 tuples a side: an accepted and
consistent run passes an unbalanced product test at most `2^−142` plus the average
retry-disagreement term of the time, and each retry disagreement is a Poseidon2 transcript
collision between the chain inputs of two accepted runs. -/
theorem field_wholeRun_bad_frequency {σ Coins : Type} [Fintype Coins]
    (ctx : Context (Fin 3 → F) Digest) (app : Application ctx.plan.toGeometry σ)
    (g : WholeRun.ChallengeGame (Fin 3 → F) Digest σ Coins)
    (concrete : ctx.hash = hash) (valid : ctx.plan.Valid)
    (fitsWord : ctx.plan.FitsWord fieldModulus) (fitsField : ctx.plan.FitsField fieldModulus)
    (small : ctx.plan.runMaxTuples ≤ 87040) :
    freq (g.Bad ctx app) ≤ 1 / 2 ^ 142 + g.retryTerm ctx app ∧
      ∀ c : Coins, ∀ r ∈ disagreements (g.play ctx app c) (WholeRun.Unbalanced ctx),
        ∃ v v', g.play ctx app c r.1 = some v ∧ g.play ctx app c r.2 = some v' ∧
          ∃ a ∈ v.chainInputs ctx, ∃ b ∈ v'.chainInputs ctx,
            TranscriptCollision (blocks a) (blocks b) := by
  have query : ((ctx.plan.runMaxTuples : ℚ≥0) / fieldModulus) ^ 3 ≤ 1 / 2 ^ 142 := by
    have real := Params.wholeRun_query_error small
    rw [← NNRat.cast_le (K := ℝ)]
    push_cast
    exact real
  have bound := g.bad_frequency (K := F) (q := fieldModulus) ctx app valid fitsWord
  rw [field_card] at bound
  refine ⟨bound.trans (add_le_add query le_rfl), fun c r => ?_⟩
  refine (fun found => found.imp fun v => Exists.imp fun v' ⟨returns, returns', collision⟩ =>
    ⟨returns, returns', collision_transcript_below concrete fitsField (runIndices_lt valid.toValid)
      (g.play_canonical ctx app valid c _ v returns) (g.play_canonical ctx app valid c _ v' returns')
      collision⟩) ∘ g.disagreement_collision (K := F) (q := fieldModulus) ctx app valid fitsWord c r

end ProtogaLattice.Exec.Memory
