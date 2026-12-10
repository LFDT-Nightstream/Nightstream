import ProtogaLattice.Proofs.Nebula.Memory.Segmented.Soundness
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Round

/-!
# The segments' memory round

Decision record: `paper/decisions/DR-038-incremental-memory.md`, "What Lean must prove" items 3
and 5. DR-037's round (`WholeRun.memoryRound`) has the prover name a run view and then draws the
run's challenge, and the view must close from `D_init`. A segment opens from any root, so in the
segments' round the prover names the segment's index, the root it opened from and its run view
(`RoundView`), and the view must close from that root (`View.ClosesFrom`).

* `segmentRound_sound`: with the state-restoration lemma, a prover that asks for at most `Q`
  challenges names a segment and a challenge that go wrong with probability at most
  `Q (m_run / |K|)^copies`. Every segment's challenge is one query, so `Q` counts the queries of every
  segment of a chain, and the bound holds for all of them at once: the union over segments is the count
  of queries. As in DR-037's round, a query names a whole run view, while the deployed challenge reads
  only the view's roots: two views with one root share a challenge, which the game does not model
  without a collision argument such as `WholeRun.ChallengeGame`'s.
* `roundBad_iff`: DR-037's round goes wrong exactly where the segments' round goes wrong at index `0`
  from `D_init`.
* `views_closes`, `chainView_roundBad`: every segment of an accepted chain closes from the root it
  opened from, so a bad challenge of an accepted chain is a wrong segments' round at that segment's
  challenge.
* `chain_round`: the last two together, the claim `Claims.Nebula.segmented_round`.
-/

namespace ProtogaLattice.Protocols.Memory.Segmented

open WholeRun ProtogaLattice.Compression ProtogaLattice.Compression.Game

variable {E Digest σ : Type} [CommRing E]

/-- DR-037's close checks on a run view, with `root` in place of `D_init` and challenge `η`. -/
structure _root_.ProtogaLattice.Protocols.Memory.WholeRun.View.ClosesFrom (ctx : Context E Digest)
    (root : Digest) (η : E) (v : View Digest) : Prop where
  rows : RunRows ctx.plan.toGeometry 0 v.ops
  shaped : v.scan.Shaped ctx.plan.toGeometry
  opsRoot : chainRoot ctx.hash .ops ctx.planDigest (opsLanes ctx.plan.toGeometry v.ops) = v.proposal.1
  initialRoot :
    chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry v.scan.initial) = root
  finalRoot :
    chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry v.scan.final) =
      v.proposal.2
  products : ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).ProductEq
    ctx.plan.toGeometry η

/-- DR-037's close checks are those from `D_init`. -/
theorem closesAt_iff {ctx : Context E Digest} {η : E} {v : View Digest} :
    v.ClosesAt ctx η ↔ v.ClosesFrom ctx ctx.initRoot η :=
  ⟨fun h => ⟨h.rows, h.shaped, h.opsRoot, h.initialRoot, h.finalRoot, h.products⟩,
    fun h => ⟨h.rows, h.shaped, h.opsRoot, h.initialRoot, h.finalRoot, h.products⟩⟩

/-- What the prover names in the segments' round: a segment's index, the root it opened from, and its
run view. -/
structure RoundView (Digest : Type) where
  index : ℕ
  root : Digest
  view : View Digest

/-- The round view of a segment view. -/
def SegmentView.round (ctx : Context E Digest) (v : SegmentView Digest) : RoundView Digest :=
  ⟨v.index, v.root ctx, v.view⟩

/-- The context whose challenge function gives segment `k`'s challenge from `root` at every memory
root: the open of segment `k` from `root` is DR-037's open under it, with the carry's segment `k` and
opening root `root` (`openCarry_root`). -/
def rootContext (ctx : Context E Digest) (k : ℕ) (root : Digest) : Context E Digest :=
  ⟨ctx.plan, ctx.hash, fun i e => ctx.eta i ⟨e.planDigest, k, e.opsRoot, root, e.finalRoot⟩,
    ctx.planDigest⟩

theorem openCarry_root (ctx : Context E Digest) (k : ℕ) (root : Digest)
    (proposal : Digest × Digest) :
    relabel k root (WholeRun.openCarry (rootContext ctx k root) proposal) =
      openCarry ctx k root proposal := rfl

/-- An accepted segment closes from the root it opened from, at its challenge. -/
theorem segment_closes {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ} {k : ℕ}
    {root : Digest} {s s' : σ} {seg : Segment σ Digest} {out : Digest}
    (accepted : SegmentAccepts ctx app k root s seg s' out) :
    (view seg.proposal seg.run seg.scan).ClosesFrom ctx root
      (ctx.eta 0 (etaInput ctx k root seg.proposal)) := by
  obtain ⟨c, ts, final, carry, closed⟩ := accepted.terminal
  obtain ⟨hTs, hProp, hSeen, hProd⟩ := advanceAll_opened (rootContext ctx k root) seg.proposal
    (seg.run.map Invocation.ops) seg.scan.initial seg.scan.final
  obtain ⟨rows, rfl⟩ := (foldlM_step _ _ _ _).mp carry
  rw [← openCarry_root, advanceAll_relabel] at closed
  unfold close at closed
  split_ifs at closed with checks
  obtain ⟨shaped, opsSeen, initial, finalRoot, products⟩ := checks
  exact ⟨rows, shaped, (hSeen.symm.trans opsSeen).trans (congrArg Prod.fst hProp), initial,
    finalRoot.trans (congrArg Prod.snd hProp), hProd.mp products⟩

/-- Every segment of an accepted chain from index `k`, the first opened from the root of the scan
`opening`, closes from the root it opened from at its challenge, with at most `S_max · N` steps. -/
theorem views_closes {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ} :
    ∀ {k : ℕ} {root : Digest} {s : σ} {segments : List (Segment σ Digest)} {s' : σ} {out : Digest},
      ChainAccepts ctx app k root s segments s' out → ∀ opening : List (List ScanSlot),
        root = chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry opening) →
        ∀ v ∈ views k opening segments, v.view.ClosesFrom ctx (v.root ctx) (v.eta ctx) ∧
          v.view.ops.length ≤ ctx.plan.sMax * ctx.plan.n := by
  intro k root s segments s' out chain
  induction chain with
  | nil => intro _ _ v member; simp [views] at member
  | @cons k root mid out s s₁ s' seg rest first _ ih =>
    intro opening hroot v member
    rcases List.mem_cons.1 member with rfl | member
    · refine ⟨?_, ?_⟩
      · have closes := segment_closes first
        rw [hroot] at closes
        exact closes
      · show (seg.run.map Invocation.ops).length ≤ _
        rw [List.length_map]
        exact first.stepsRange.2
    · obtain ⟨c, ts, final, -, closed⟩ := first.terminal
      unfold close at closed
      split_ifs at closed
      cases closed
      exact ih _ rfl v member

/-! ### The round -/

section Round

variable {K : Type} [CommRing K] {copies : ℕ}

/-- The segments' round goes wrong on the segment `v` at the challenge `η`: the run view closes from the
named root at `η` with at most `S_max · N` steps, and its multisets are not balanced. -/
def SegmentRoundBad (ctx : Context (Fin copies → K) Digest) (v : RoundView Digest)
    (η : Fin copies → K) : Prop :=
  v.view.ClosesFrom ctx v.root η ∧ v.view.ops.length ≤ ctx.plan.sMax * ctx.plan.n ∧
    ¬ (v.view.multisets ctx.plan.toGeometry).Balanced

/-- DR-037's round goes wrong exactly where the segments' round goes wrong at index `0` from
`D_init`. -/
theorem roundBad_iff {ctx : Context (Fin copies → K) Digest} {v : View Digest}
    {η : Fin copies → K} : RoundBad ctx v η ↔ SegmentRoundBad ctx ⟨0, ctx.initRoot, v⟩ η :=
  ⟨fun ⟨closes, steps, bad⟩ => ⟨closesAt_iff.mp closes, steps, bad⟩,
    fun ⟨closes, steps, bad⟩ => ⟨closesAt_iff.mpr closes, steps, bad⟩⟩

/-- A bad challenge of an accepted chain is a wrong segments' round at that segment's challenge. -/
theorem chainView_roundBad {ctx : Context (Fin copies → K) Digest}
    {app : Application ctx.plan.toGeometry σ} {stmt : Statement σ Digest}
    {segments : List (Segment σ Digest)} (accepted : Accepts ctx app stmt segments)
    {v : SegmentView Digest} (member : v ∈ chainViews ctx segments) (bad : BadChallenge ctx v) :
    SegmentRoundBad ctx (v.round ctx) (v.eta ctx) := by
  obtain ⟨closes, steps⟩ := views_closes accepted.chain _
    (by rw [scanLanes, ← memoryLanes_eq]; rfl) v member
  exact ⟨closes, steps, bad.1⟩

/-- A round view exists whenever a digest does. -/
instance RoundView.nonempty [Nonempty Digest] : Nonempty (RoundView Digest) :=
  ⟨⟨0, Classical.arbitrary Digest, Classical.arbitrary (View Digest)⟩⟩

variable [Fintype K]

open Classical in
/-- The challenges on which the segments' round goes wrong for the segment `v`. -/
noncomputable def segmentBadSet (ctx : Context (Fin copies → K) Digest) (v : RoundView Digest) :
    Finset (Fin copies → K) :=
  Finset.univ.filter (SegmentRoundBad ctx v)

/-- The segments' memory round: the prover names a segment's index, opening root and run view, then the
segment's challenge is drawn, bad on `segmentBadSet`. -/
noncomputable def segmentRound [Nonempty Digest] (ctx : Context (Fin copies → K) Digest) :
    Game (RoundView Digest × (Fin copies → K)) :=
  .recv (RoundView Digest) fun v =>
    .draw (Fin copies → K) (segmentBadSet ctx v) fun η => .pure (v, η)

/-- A path of the segments' round that avoids the bad set does not go wrong. -/
theorem segmentRound_avoids [Nonempty Digest] (ctx : Context (Fin copies → K) Digest) :
    (segmentRound ctx).Avoids fun r => ¬ SegmentRoundBad ctx r.1 r.2 := by
  classical
  intro v η out bad
  exact out (Finset.mem_filter.mpr ⟨Finset.mem_univ _, bad⟩)

variable [IsDomain K] [DecidableEq K] {q : ℕ} [CharP K q]

/-- On every segment, at most a `(m_run / |K|)^copies` share of the challenges is bad. -/
theorem segmentRound_density [Nonempty Digest] (ctx : Context (Fin copies → K) Digest)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q) :
    (segmentRound ctx).DensityLe (((ctx.plan.runMaxTuples : ℝ) / Fintype.card K) ^ copies) := by
  classical
  intro v
  refine ⟨?_, fun _ => trivial⟩
  rcases (segmentBadSet ctx v).eq_empty_or_nonempty with empty | ⟨η₀, member⟩
  · rw [empty, Finset.card_empty, Nat.cast_zero, zero_div]
    positivity
  obtain ⟨closes, steps, unbalanced⟩ := (Finset.mem_filter.mp member).2
  obtain ⟨sizeA, sizeB⟩ := View.multisets_card_of valid closes.rows closes.shaped steps
  set M := (v.view.multisets ctx.plan.toGeometry).withPads (runPads v.view.ops) with hM
  have different : M.initial + M.write ≠ M.read + M.final :=
    fun balanced => unbalanced ((Multisets.withPads_balanced _ _).mp balanced)
  have sub : segmentBadSet ctx v ⊆ BadChallenges (E := Fin copies → K) ctx.plan.toGeometry
      (M.initial + M.write) (M.read + M.final) := by
    intro η hη
    obtain ⟨closesη, -⟩ := (Finset.mem_filter.mp hη).2
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,
      (productEq_iff _ η M).mp closesη.products⟩
  have count : ((segmentBadSet ctx v).card : ℝ) ≤ (BadChallenges (E := Fin copies → K)
      ctx.plan.toGeometry (M.initial + M.write) (M.read + M.final)).card := by
    exact_mod_cast Finset.card_le_card sub
  have positive : (0 : ℝ) < Fintype.card (Fin copies → K) := by
    exact_mod_cast Fintype.card_pos
  calc ((segmentBadSet ctx v).card : ℝ) / Fintype.card (Fin copies → K)
      ≤ (BadChallenges (E := Fin copies → K) ctx.plan.toGeometry
          (M.initial + M.write) (M.read + M.final)).card /
          Fintype.card (Fin copies → K) := div_le_div_of_nonneg_right count positive.le
    _ ≤ _ := copiesBadChallenges_frequency fits different
        (View.multisets_small_of valid closes.rows closes.shaped) sizeA sizeB

/-- The segments' memory round under state restoration: a prover that names at most `Q` round views,
over every segment of every chain it tries, names a segment and a challenge on which the round goes
wrong with probability at most `Q (m_run / |K|)^copies`. -/
theorem segmentRound_sound [Nonempty Digest] (ctx : Context (Fin copies → K) Digest)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q)
    (s : Strategy (Option (RoundView Digest × (Fin copies → K)))) (Q : ℕ) :
    prob s (restore (segmentRound ctx) Q [])
        (fun r => ¬ ∀ a, r = some a → ¬ SegmentRoundBad ctx a.1 a.2) ≤
      Q * (((ctx.plan.runMaxTuples : ℝ) / Fintype.card K) ^ copies) :=
  restore_sound _ s _ _ (segmentRound_avoids ctx) (segmentRound_density ctx valid fits)
    (by positivity) Q

/-- The segments' round covers every accepted chain: each segment's bad challenge is a wrong outcome
of the round, and a prover that asks for at most `Q` challenges gets one with probability at most
`Q (m_run / |K|)^copies`. -/
theorem chain_round [Nonempty Digest] (ctx : Context (Fin copies → K) Digest)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q) :
    (∀ {app : Application ctx.plan.toGeometry σ} {stmt : Statement σ Digest}
        {segments : List (Segment σ Digest)}, Accepts ctx app stmt segments →
        ∀ v ∈ chainViews ctx segments, BadChallenge ctx v →
          SegmentRoundBad ctx (v.round ctx) (v.eta ctx)) ∧
      ∀ (s : Strategy (Option (RoundView Digest × (Fin copies → K)))) (Q : ℕ),
        prob s (restore (segmentRound ctx) Q [])
            (fun r => ¬ ∀ a, r = some a → ¬ SegmentRoundBad ctx a.1 a.2) ≤
          Q * (((ctx.plan.runMaxTuples : ℝ) / Fintype.card K) ^ copies) :=
  ⟨fun accepted _ member bad => chainView_roundBad accepted member bad,
    segmentRound_sound ctx valid fits⟩

end Round

end ProtogaLattice.Protocols.Memory.Segmented
