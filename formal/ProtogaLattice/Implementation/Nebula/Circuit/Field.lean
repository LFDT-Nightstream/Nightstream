import Mathlib.Algebra.Field.ZMod
import ProtogaLattice.Implementation.Nebula.Circuit.Basic
import ProtogaLattice.Proofs.Nebula.Memory.Round

/-!
# The memory fingerprint bound at v1's field

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Adapted from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/FieldFingerprint.lean`
(Apache-2.0; see `NOTICE`), at v1's `F = F_q` (`|F| = q`) with three independent copies, the
challenges in `Fin 3 → F`, in place of SuperNeo's one pair over its `K`.

* `fieldIsDomain`: `F` is a domain, since `q` is prime.
* `field_copiesBadChallenges_frequency`: the first part of the bound on `F`, `ε_test ≤ (m / q)^3`.
* `field_segment_fingerprint_bound`: the second part for one segment of the challenge game,
  `Pr[Err] ≤ (m_mem / q)^3 + Pr[Err and the retry disagrees]`, every disagreeing pair a collision
  among the two calls' chain inputs.
* `field_memoryRound_sound`: the memory round at v1 under state restoration, a prover that asks for
  at most `Q` challenges breaking it with probability at most `Q (m_mem / q)^3`.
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

end ProtogaLattice.Exec.Memory
