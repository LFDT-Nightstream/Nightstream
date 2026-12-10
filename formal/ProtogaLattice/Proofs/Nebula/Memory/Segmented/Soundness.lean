import ProtogaLattice.Proofs.Nebula.Memory.Segmented.Context
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Soundness

/-!
# Deterministic memory soundness of a chain of segments

Decision record: `paper/decisions/DR-038-incremental-memory.md`, "What Lean must prove" item 3. An
accepted chain of segments is one execution from the plan images, or one segment's own hash inputs
collide, or one segment's challenge passes its product test while its multisets are not balanced.

* `segment_sound`: segment `k` opened from the handoff root of a memory `mem` is DR-037's run under
  `segmentContext ctx k mem`. It runs from `mem`'s values with stamps and timestamp zero, and hands
  off the root of its final machine's values, by `WholeRun.soundness_scan`. A collision among its
  inputs is among inputs canonical below `S_max · N` (`CanonicalCollision`).
* `chain_steps`: every segment of an accepted chain has `1 … S_max · N` steps.
* `chain_sound`, `soundness_canonical`, `soundness`: by induction over the segments, the handoff root
  of each segment is the next segment's opening, and executions that agree on values compose into
  one.
* `chainViews_index`: the views of a chain carry the indices `0, 1, …` in order.
-/

namespace ProtogaLattice.Protocols.Memory.Segmented

open WholeRun

variable {E Digest σ : Type} [CommRing E]

/-- A collision among a segment's own hash inputs, each of them canonical below `S_max · N`. -/
def CanonicalCollision (ctx : Context E Digest) (v : SegmentView Digest) : Prop :=
  Collision ctx v ∧
    ∀ x ∈ v.inputs ctx, x.Canonical ctx.plan.laneLength (ctx.plan.sMax * ctx.plan.n)

/-- Segment `k`, opened from the handoff root of a memory `mem` whose values fit 32 bits, runs from
`mem`'s values with every stamp and the timestamp zero, and hands off the root of its final
machine's values, which hold its final scan without stamps. Otherwise its own hash inputs collide or
its challenge is bad, and its inputs are canonical. -/
theorem segment_sound {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ} {k : ℕ}
    {s s' : σ} {seg : Segment σ Digest} {out : Digest} {mem : Mem} (valid : ctx.plan.Valid)
    (fits : ∀ g < ctx.plan.cells, (mem g).value < 2 ^ 32)
    (accepted : SegmentAccepts ctx app k
      (memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem)) s seg s' out) :
    (∃ m' : Machine, Executes ctx.plan.toGeometry app s ⟨handoff mem, 0⟩ seg.ports s' m' ∧
        out = memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff m'.memory) ∧
        (∀ g < ctx.plan.cells, (m'.memory g).value < 2 ^ 32) ∧
        scansOf ctx.plan.toGeometry (handoff m'.memory) = handoffScans seg.scan.final) ∨
      CanonicalCollision ctx
        ⟨k, scansOf ctx.plan.toGeometry (handoff mem), view seg.proposal seg.run seg.scan⟩ ∨
      BadChallenge ctx
        ⟨k, scansOf ctx.plan.toGeometry (handoff mem), view seg.proposal seg.run seg.scan⟩ := by
  obtain ⟨c, ts, final, carry, closed⟩ := accepted.terminal
  rw [← finalCarry_segment ctx k mem, Option.map_eq_some_iff] at carry
  obtain ⟨c₀, carry, rfl⟩ := carry
  rw [close_segment ctx k mem, close_relabel, Option.map_eq_some_iff] at closed
  obtain ⟨⟨ts', final'⟩, closed, same⟩ := closed
  simp only [Prod.mk.injEq] at same
  obtain ⟨rfl, rfl, rfl⟩ := same
  have whole : WholeRun.Accepts (segmentContext ctx k mem) app
      ⟨seg.run.length, s, s', ts', final'⟩ seg.proposal seg.run seg.scan :=
    ⟨rfl, accepted.stepsRange, ⟨c₀, carry, closed⟩, accepted.application⟩
  rcases WholeRun.soundness_scan (handoffPlan_valid valid fits) whole with
      ⟨m', exec, agree, -⟩ | hit | bad
  · refine Or.inl ⟨m', ?_, ?_, ?_, ?_⟩
    · rw [← initialMachine_handoffPlan]
      exact exec
    · obtain ⟨⟨shaped, -⟩, -⟩ := close_eq_some.mp closed
      have own : scansOf ctx.plan.toGeometry m'.memory = seg.scan.final :=
        scansOf_scanMemory valid.toValid shaped.finalLength shaped.final agree
      rw [memoryRoot_handoff, scansOf_handoff, own]
      rfl
    · obtain ⟨⟨shaped, -⟩, -⟩ := close_eq_some.mp closed
      have own : scansOf ctx.plan.toGeometry m'.memory = seg.scan.final :=
        scansOf_scanMemory valid.toValid shaped.finalLength shaped.final agree
      have fit := fits_of_scansOf valid.toValid (own ▸ shaped.final)
      exact fun g hg => (fit g hg).1
    · obtain ⟨⟨shaped, -⟩, -⟩ := close_eq_some.mp closed
      rw [scansOf_handoff, scansOf_scanMemory valid.toValid shaped.finalLength shaped.final agree]
  · refine Or.inr (Or.inl ⟨?_, ?_⟩)
    · unfold Collision
      rw [← runInputs_segment]
      exact hit
    · rw [← runInputs_segment]
      exact runInputs_canonical (handoffPlan_valid valid fits) whole
  · refine Or.inr (Or.inr ⟨bad.1, ?_⟩)
    rw [← eta_segment]
    exact bad.2

/-- A chain of segments from index `k`, its first opened from the handoff root of `mem`, executes from
every machine that agrees with `mem` on values and hands off the root of its final machine's values.
Otherwise one segment's own canonical hash inputs collide or its challenge is bad. -/
theorem chain_sound {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    (valid : ctx.plan.Valid) :
    ∀ {k : ℕ} {root : Digest} {s : σ} {segments : List (Segment σ Digest)} {s' : σ} {out : Digest},
      ChainAccepts ctx app k root s segments s' out → ∀ (mem : Mem),
        (∀ g < ctx.plan.cells, (mem g).value < 2 ^ 32) →
        root = memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem) →
        ∀ (M : Machine), ValuesAgree ctx.plan.toGeometry M ⟨mem, 0⟩ →
          (∃ M', Executes ctx.plan.toGeometry app s M (segments.flatMap Segment.ports) s' M' ∧
              out = memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff M'.memory)) ∨
            ∃ v ∈ views k (scansOf ctx.plan.toGeometry (handoff mem)) segments,
              CanonicalCollision ctx v ∨ BadChallenge ctx v := by
  intro k root s segments s' out chain
  induction chain with
  | nil k root s =>
    intro mem _ hroot M agree
    refine Or.inl ⟨M, Executes.nil s M, ?_⟩
    rw [hroot]
    exact memoryRoot_handoff_congr ctx valid.toValid fun g hg => (agree g hg).symm
  | @cons k root mid out s s₁ s' seg rest first _ ih =>
    intro mem fits hroot M agree
    rw [hroot] at first
    rcases segment_sound valid fits first with ⟨m', exec, hmid, fits', scans⟩ | hit | bad
    · obtain ⟨M₁, exec₁, agree₁⟩ := values_executes exec (m₂ := M)
        (fun g hg => (agree g hg).symm)
      rcases ih m'.memory fits' hmid M₁ agree₁.symm with ⟨M', exec', hout⟩ | ⟨v, member, broken⟩
      · exact Or.inl ⟨M', by rw [List.flatMap_cons]; exact executes_append exec₁ exec', hout⟩
      · refine Or.inr ⟨v, List.mem_cons_of_mem _ ?_, broken⟩
        rw [← scans]
        exact member
    · exact Or.inr ⟨_, List.mem_cons_self, Or.inl hit⟩
    · exact Or.inr ⟨_, List.mem_cons_self, Or.inr bad⟩

/-- Every segment of an accepted chain has `1 … S_max · N` steps. -/
theorem chain_steps {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ} :
    ∀ {k : ℕ} {root : Digest} {s : σ} {segments : List (Segment σ Digest)} {s' : σ} {out : Digest},
      ChainAccepts ctx app k root s segments s' out →
        ∀ part ∈ segments.map Segment.ports,
          1 ≤ part.length ∧ part.length ≤ ctx.plan.sMax * ctx.plan.n := by
  intro k root s segments s' out chain
  induction chain with
  | nil => intro _ member; simp at member
  | cons first _ ih =>
    intro part member
    rcases List.mem_cons.1 member with rfl | member
    · rw [Segment.ports, List.length_map]
      exact first.stepsRange
    · exact ih part member

/-- Deterministic memory soundness of DR-038's chain of segments, with canonical inputs. For a valid
plan, an accepted chain attests one execution from the plan images over every segment's ports, whose
final memory has the statement's handoff root, or one segment's own hash inputs, each canonical below
`S_max · N`, collide, or one segment's challenge passes its product test while its multisets are not
balanced. -/
theorem soundness_canonical {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {stmt : Statement σ Digest} {segments : List (Segment σ Digest)} (valid : ctx.plan.Valid)
    (accepted : Accepts ctx app stmt segments) :
    Attests ctx app stmt segments ∨
      ∃ v ∈ chainViews ctx segments, CanonicalCollision ctx v ∨ BadChallenge ctx v := by
  have fits : ∀ g < ctx.plan.cells, (initialMemory ctx.plan g).value < 2 ^ 32 :=
    fun g hg => (initialMemory_fits valid g hg).1
  have root : ctx.initRoot =
      memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff (initialMemory ctx.plan)) := by
    rw [handoff_initialMemory]
    rfl
  rcases chain_sound valid accepted.chain (initialMemory ctx.plan) fits root
      (initialMachine ctx.plan) (fun _ _ => rfl) with ⟨M', exec, out⟩ | ⟨v, member, broken⟩
  · exact Or.inl ⟨⟨M', exec, out.symm⟩, by rw [List.length_map, accepted.count],
      chain_steps accepted.chain⟩
  · refine Or.inr ⟨v, ?_, broken⟩
    rw [chainViews, ← handoff_initialMemory]
    exact member

/-- Deterministic memory soundness of DR-038's chain of segments. For a valid plan, an accepted chain
attests one execution from the plan images over every segment's ports, whose final memory has the
statement's handoff root, or one segment's own hash inputs collide, or one segment's challenge passes its
product test while its multisets are not balanced. -/
theorem soundness {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {stmt : Statement σ Digest} {segments : List (Segment σ Digest)} (valid : ctx.plan.Valid)
    (accepted : Accepts ctx app stmt segments) :
    Attests ctx app stmt segments ∨
      ∃ v ∈ chainViews ctx segments, Collision ctx v ∨ BadChallenge ctx v :=
  (soundness_canonical valid accepted).imp_right fun ⟨v, member, broken⟩ =>
    ⟨v, member, broken.imp_left And.left⟩

omit [CommRing E] in
/-- The views of segments from index `k` carry the indices `k, k + 1, …` in order. -/
theorem views_index : ∀ (k : ℕ) (opening : List (List ScanSlot)) (segments : List (Segment σ Digest)),
    (views k opening segments).map SegmentView.index = List.range' k segments.length
  | _, _, [] => rfl
  | k, opening, seg :: rest => by
    rw [views, List.map_cons, views_index (k + 1) _ rest, List.length_cons, List.range'_succ]

omit [CommRing E] in
/-- The views of a chain carry the indices `0, 1, …, segments − 1` in order. -/
theorem chainViews_index (ctx : Context E Digest) (segments : List (Segment σ Digest)) :
    (chainViews ctx segments).map SegmentView.index = List.range segments.length := by
  rw [chainViews, views_index, List.range_eq_range']

end ProtogaLattice.Protocols.Memory.Segmented
