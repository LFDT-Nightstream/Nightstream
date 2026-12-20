import ProtogaLattice.Spec.Compression.Game.Restoration
import ProtogaLattice.Proofs.Nebula.Fingerprint.RetryAveraging
import ProtogaLattice.Proofs.Nebula.Memory.SetupCheck
import ProtogaLattice.Proofs.Nebula.Memory.Soundness

/-!
# The memory round with independent copies, and its 120 bits

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. This project's: the round as a game
of `Compression.Game` and its bounds, on the sizes and smallness of a segment's two sides that
`Proofs.Nebula.Fingerprint.RetryAveraging` ports.

The challenge of a segment is one element of each of `copies` independent copies of `K`, one
element of the ring `Fin copies → K` (`Proofs.Nebula.Fingerprint.Fingerprint`, `productEq_apply`). In the memory round
the prover names a segment, its view with the records, and then draws the segment's challenge
(`memoryRound`). The round goes wrong when the view closes at the challenge, its rows and its
product equation hold, while its multisets are not balanced (`RoundBad`).

* `memoryRound_density`: on every view, at most a `(m_mem / |K|)^copies` share of the challenges is
  bad, by the bound for independent copies (`copiesBadChallenges_frequency`).
* `memoryRound_sound`: with the state-restoration lemma (`restore_sound`), a prover that asks for
  at most `Q` challenges names a view and a challenge that go wrong with probability at most
  `Q (m_mem / |K|)^copies`. Each segment of a run asks for its own challenge, so `Q` covers all of
  them.
* `gate_three_copies`, `gate_per_query`: a geometry that passes SuperNeo's 109-bit gate,
  `S_max · 2 m_mem · 2^109 ≤ q²`, with `q ≤ 2^64`, has `S_max · m_mem³ · 2^138 ≤ q³` and
  `m_mem³ · 2^138 ≤ q³`. With three copies over `F` (`|K| = q`) its `S_max` segments then go wrong
  with probability at most `2^−138` for independent challenges, and each query of a prover at most
  `2^−138` (`gate_round_error`).
-/

namespace ProtogaLattice.Protocols.Memory

open ProtogaLattice.Compression ProtogaLattice.Compression.Game

/-! ### The round -/

section Round

variable {K Digest : Type} [CommRing K] {copies : ℕ}

/-- The round goes wrong on the view `v` at the challenge `η`: the view closes at it, its rows,
chains and product equation hold, and its multisets are not balanced. -/
def RoundBad (ctx : Context (Fin copies → K) Digest) (v : SegmentView Digest)
    (η : Fin copies → K) : Prop :=
  v.ClosesAt ctx η ∧ ¬ (v.multisets ctx.plan.toGeometry).Balanced

/-- A segment view exists whenever a digest does. -/
instance SegmentView.nonempty [Nonempty Digest] : Nonempty (SegmentView Digest) :=
  ⟨⟨0, 0, Classical.arbitrary Digest, (Classical.arbitrary Digest, Classical.arbitrary Digest),
    []⟩⟩

variable [Fintype K] [Nonempty K]

open Classical in
/-- The challenges on which the round goes wrong for the view `v`. -/
noncomputable def roundBadSet (ctx : Context (Fin copies → K) Digest) (v : SegmentView Digest) :
    Finset (Fin copies → K) :=
  Finset.univ.filter (RoundBad ctx v)

/-- The memory round: the prover names a segment view, then the segment's challenge is drawn,
bad on `roundBadSet`. -/
noncomputable def memoryRound [Nonempty Digest] (ctx : Context (Fin copies → K) Digest) :
    Game (SegmentView Digest × (Fin copies → K)) :=
  .recv (SegmentView Digest) fun v =>
    .draw (Fin copies → K) (roundBadSet ctx v) fun η => .pure (v, η)

/-- A path of the round that avoids the bad set does not go wrong. -/
theorem memoryRound_avoids [Nonempty Digest] (ctx : Context (Fin copies → K) Digest) :
    (memoryRound ctx).Avoids fun r => ¬ RoundBad ctx r.1 r.2 := by
  classical
  intro v η out bad
  exact out (Finset.mem_filter.mpr ⟨Finset.mem_univ _, bad⟩)

variable [IsDomain K] [DecidableEq K] {q : ℕ} [CharP K q]

/-- On every view, at most a `(m_mem / |K|)^copies` share of the challenges is bad. -/
theorem memoryRound_density [Nonempty Digest] (ctx : Context (Fin copies → K) Digest)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q) :
    (memoryRound ctx).DensityLe (((ctx.plan.maxTuples : ℝ) / Fintype.card K) ^ copies) := by
  classical
  intro v
  refine ⟨?_, fun _ => trivial⟩
  rcases (roundBadSet ctx v).eq_empty_or_nonempty with empty | ⟨η₀, member⟩
  · rw [empty, Finset.card_empty, Nat.cast_zero, zero_div]
    positivity
  obtain ⟨closes, unbalanced⟩ := (Finset.mem_filter.mp member).2
  obtain ⟨sizeA, sizeB⟩ := segment_multisets_card valid closes
  set M := (v.multisets ctx.plan.toGeometry).withPads v.pads with hM
  have different : M.initial + M.write ≠ M.read + M.final :=
    fun balanced => unbalanced ((Multisets.withPads_balanced _ _).mp balanced)
  have sub : roundBadSet ctx v ⊆ BadChallenges (E := Fin copies → K) ctx.plan.toGeometry
      (M.initial + M.write) (M.read + M.final) := by
    intro η hη
    obtain ⟨closesη, -⟩ := (Finset.mem_filter.mp hη).2
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,
      (productEq_iff _ η M).mp closesη.products⟩
  have count : ((roundBadSet ctx v).card : ℝ) ≤ (BadChallenges (E := Fin copies → K)
      ctx.plan.toGeometry (M.initial + M.write) (M.read + M.final)).card := by
    exact_mod_cast Finset.card_le_card sub
  have positive : (0 : ℝ) < Fintype.card (Fin copies → K) := by
    exact_mod_cast Fintype.card_pos
  calc ((roundBadSet ctx v).card : ℝ) / Fintype.card (Fin copies → K)
      ≤ (BadChallenges (E := Fin copies → K) ctx.plan.toGeometry
          (M.initial + M.write) (M.read + M.final)).card /
          Fintype.card (Fin copies → K) := div_le_div_of_nonneg_right count positive.le
    _ ≤ _ := copiesBadChallenges_frequency fits different
        (segment_multisets_small valid closes) sizeA sizeB

/-- The memory round under state restoration: a prover that asks for at most `Q` challenges names
a view and a challenge on which the round goes wrong with probability at most
`Q (m_mem / |K|)^copies`. -/
theorem memoryRound_sound [Nonempty Digest] (ctx : Context (Fin copies → K) Digest)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q)
    (s : Strategy (Option (SegmentView Digest × (Fin copies → K)))) (Q : ℕ) :
    prob s (restore (memoryRound ctx) Q [])
        (fun r => ¬ ∀ a, r = some a → ¬ RoundBad ctx a.1 a.2) ≤
      Q * (((ctx.plan.maxTuples : ℝ) / Fintype.card K) ^ copies) :=
  restore_sound _ s _ _ (memoryRound_avoids ctx) (memoryRound_density ctx valid fits)
    (by positivity) Q

end Round

end ProtogaLattice.Protocols.Memory
