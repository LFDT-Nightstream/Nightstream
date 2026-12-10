import ProtogaLattice.Implementation.Nebula.Circuit.Field
import ProtogaLattice.Proofs.Nebula.Memory.Segmented.Game
import ProtogaLattice.Proofs.Nebula.Memory.Segmented.Soundness

/-!
# DR-038's segments at v1's field

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A.

* `Segmented.poseidon2_soundness`: `WholeRun.poseidon2_soundness` for a chain of segments. An
  accepted chain is an execution, or a Poseidon2 transcript collision between two of one segment's
  own inputs, or one segment's bad challenge.
* `Segmented.eta_transcripts_nodup`: the segments of a chain of at most `q` segments absorb pairwise
  different challenge transcripts, since each carries its index below `q` in the index field.
* `Segmented.poseidon2_framing`: both for an accepted chain, whose segments carry the indices
  `0, 1, …` in order.
* `field_segmented_bad_frequency`: `field_wholeRun_bad_frequency` for one segment of a chain, at
  v1's `F = F_q` with three independent copies and the Poseidon2 chains, on at most 87,040 tuples a
  side. When the opened values are words, `Pr[bad] ≤ 2^−142 + E[retry disagreement]`. Each retry
  disagreement is a Poseidon2 transcript collision between the chain inputs of two accepted segments
  for the same commitment.
-/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory ProtogaLattice.Compression ProtogaLattice.Compression.Game
open Fin.CommRing

namespace Segmented

variable {σ : Type} {ctx : Context (Fin 3 → F) Digest} {app : Application ctx.plan.toGeometry σ}
  {stmt : Segmented.Statement σ Digest} {segments : List (Segmented.Segment σ Digest)}

/-- Deterministic soundness of DR-038's chain of segments with the Poseidon2 chains: an accepted
chain is an execution of the program from the plan images, or a Poseidon2 transcript collision
between two of one segment's own chain inputs, or one segment's challenge passes the product test
while its multisets are not balanced. -/
theorem poseidon2_soundness (concrete : ctx.hash = hash) (valid : ctx.plan.Valid)
    (fits : ctx.plan.FitsField fieldModulus) (accepted : Segmented.Accepts ctx app stmt segments) :
    Segmented.Attests ctx app stmt segments ∨
      ∃ v ∈ Segmented.chainViews ctx segments,
        (∃ a ∈ v.inputs ctx, ∃ b ∈ v.inputs ctx, TranscriptCollision (blocks a) (blocks b)) ∨
          Segmented.BadChallenge ctx v :=
  (Segmented.soundness_canonical valid accepted).imp_right fun ⟨v, member, broken⟩ =>
    ⟨v, member, broken.imp_left fun ⟨hit, canonical⟩ =>
      collision_transcript_below concrete fits (runIndices_lt valid.toValid) canonical canonical hit⟩

/-- Two segment indices below `q` that give one challenge transcript are equal. -/
theorem index_eq_of_etaInputBlocks {i j : ℕ} {r r' : Digest} {p p' : Digest × Digest}
    (hi : i < fieldModulus) (hj : j < fieldModulus)
    (same : etaInputBlocks (Segmented.etaInput ctx i r p) =
      etaInputBlocks (Segmented.etaInput ctx j r' p')) : i = j := by
  have words : natWord i = natWord j := by
    have third := congrArg (fun l => l[2]?) same
    simpa [etaInputBlocks, Segmented.etaInput] using third
  rw [← natWord_val hi, ← natWord_val hj, words]

/-- The segments of a chain of at most `q` segments absorb pairwise different challenge
transcripts: each segment's index is its position, below `q`, in the transcript's index field. -/
theorem eta_transcripts_nodup (few : segments.length ≤ fieldModulus) :
    ((Segmented.chainViews ctx segments).map fun v =>
      etaInputBlocks (Segmented.etaInput ctx v.index (v.root ctx) v.view.proposal)).Nodup := by
  have indices := Segmented.chainViews_index ctx segments
  have distinct : ((Segmented.chainViews ctx segments).map Segmented.SegmentView.index).Nodup := by
    rw [indices]
    exact List.nodup_range
  have below : ∀ v ∈ Segmented.chainViews ctx segments, v.index < fieldModulus := fun v member =>
    lt_of_lt_of_le (List.mem_range.mp (indices ▸ List.mem_map_of_mem member)) few
  refine List.Nodup.map_on (fun v hv w hw same => ?_) (List.Nodup.of_map _ distinct)
  exact List.inj_on_of_nodup_map distinct hv hw
    (index_eq_of_etaInputBlocks (below v hv) (below w hw) same)

/-- An accepted chain with the Poseidon2 chains: `poseidon2_soundness`, its segments carry the
indices `0, 1, …` in order, and a chain of at most `q` segments absorbs pairwise different
challenge transcripts. -/
theorem poseidon2_framing (concrete : ctx.hash = hash) (valid : ctx.plan.Valid)
    (fits : ctx.plan.FitsField fieldModulus) (accepted : Segmented.Accepts ctx app stmt segments) :
    (Segmented.Attests ctx app stmt segments ∨
      ∃ v ∈ Segmented.chainViews ctx segments,
        (∃ a ∈ v.inputs ctx, ∃ b ∈ v.inputs ctx, TranscriptCollision (blocks a) (blocks b)) ∨
          Segmented.BadChallenge ctx v) ∧
      (Segmented.chainViews ctx segments).map Segmented.SegmentView.index =
        List.range stmt.segments ∧
      (stmt.segments ≤ fieldModulus →
        ((Segmented.chainViews ctx segments).map fun v =>
          etaInputBlocks (Segmented.etaInput ctx v.index (v.root ctx) v.view.proposal)).Nodup) :=
  ⟨poseidon2_soundness concrete valid fits accepted,
    by rw [Segmented.chainViews_index, accepted.count],
    fun few => eta_transcripts_nodup (by rw [accepted.count]; exact few)⟩

end Segmented

/-- The segment challenge game at v1 with the Poseidon2 chains, on a valid plan whose words and
lanes fit the field and whose whole run has at most 87,040 tuples a side, for a prover whose opened
values are words: an accepted and consistent segment passes an unbalanced product test at most
`2^−142` plus the average retry-disagreement term of the time, and each retry disagreement is a
Poseidon2 transcript collision between the chain inputs of two accepted segments. -/
theorem field_segmented_bad_frequency {σ Coins : Type} [Fintype Coins]
    (ctx : Context (Fin 3 → F) Digest) (app : Application ctx.plan.toGeometry σ)
    (g : Segmented.ChallengeGame (Fin 3 → F) Digest σ Coins)
    (concrete : ctx.hash = hash) (valid : ctx.plan.Valid)
    (fitsWord : ctx.plan.FitsWord fieldModulus) (fitsField : ctx.plan.FitsField fieldModulus)
    (small : ctx.plan.runMaxTuples ≤ 87040)
    (words : ∀ c, ∀ a < ctx.plan.cells, (g.opening c a).value < 2 ^ 32) :
    freq (g.Bad ctx app) ≤ 1 / 2 ^ 142 + g.retryTerm ctx app ∧
      ∀ c : Coins,
        ∀ r ∈ disagreements (g.play ctx app c) (WholeRun.Unbalanced (g.context ctx c)),
          ∃ v v', g.play ctx app c r.1 = some v ∧ g.play ctx app c r.2 = some v' ∧
            ∃ a ∈ v.chainInputs (g.context ctx c), ∃ b ∈ v'.chainInputs (g.context ctx c),
              TranscriptCollision (blocks a) (blocks b) := by
  have query : ((ctx.plan.runMaxTuples : ℚ≥0) / fieldModulus) ^ 3 ≤ 1 / 2 ^ 142 := by
    have real := Params.wholeRun_query_error small
    rw [← NNRat.cast_le (K := ℝ)]
    push_cast
    exact real
  have bound := g.bad_frequency (K := F) (q := fieldModulus) ctx app valid fitsWord words
  rw [field_card] at bound
  refine ⟨bound.trans (add_le_add query le_rfl), fun c r => ?_⟩
  refine (fun found => found.imp fun v => Exists.imp fun v' ⟨returns, returns', collision⟩ =>
    ⟨returns, returns', collision_transcript_below (ctx := g.context ctx c) concrete fitsField
      (runIndices_lt valid.toValid) (g.play_canonical ctx app valid words c _ v returns)
      (g.play_canonical ctx app valid words c _ v' returns') collision⟩) ∘
    g.disagreement_collision (K := F) (q := fieldModulus) ctx app valid fitsWord words c r

end ProtogaLattice.Exec.Memory
