import ProtogaLattice.Spec.Compression.Game.Restoration
import ProtogaLattice.Proofs.Nebula.Fingerprint.RetryAveraging
import ProtogaLattice.Proofs.Nebula.Memory.SetupCheck
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Soundness

/-!
# The whole-run memory round

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The run has one
challenge. In the round the prover names the run's view and then draws the challenge
(`memoryRound`). The round goes wrong when the view closes at the challenge with at most `S_max · N`
steps while its multisets are not balanced (`RoundBad`). The bad challenge of an accepted run is
such a view (`roundBad_of_accepts`).

* `View.multisets_card`, `View.multisets_small`: each side of the padded check of a closing view
  with at most `S_max · N` steps has at most `m_run = R + M + S_max · N · B_ops` tuples
  (`Geometry.runMaxTuples`), each a tuple of the geometry.
* `memoryRound_density`: on every view, at most a `(m_run / |K|)^copies` share of the challenges is
  bad, by the bound for independent copies (`copiesBadChallenges_frequency`).
* `memoryRound_sound`: with the state-restoration lemma (`restore_sound`), a prover that asks for
  at most `Q` challenges names a view and a challenge that go wrong with probability at most
  `Q (m_run / |K|)^copies`.
-/

namespace ProtogaLattice.Protocols.Memory.WholeRun

open ProtogaLattice.Compression ProtogaLattice.Compression.Game

/-! ### The tuples of a closing view -/

section Tuples

variable {E Digest : Type} [CommRing E]

/-- The slots of steps of `B_ops` slots each are their active operations and their pad slots. -/
theorem runOps_slots {p : Geometry} (ts : ℕ) {ops : List (List OpSlot)}
    (shaped : ∀ c ∈ ops, c.length = p.bOps) :
    (runOps ts ops).length + runPads ops = ops.length * p.bOps := by
  induction ops generalizing ts with
  | nil => simp [runOps, runPads]
  | cons c rest ih =>
    have step := activeCount_add_padCount ⟨c, [], []⟩
    have tail := ih (ts + activeLength c) fun c' member => shaped c' (List.mem_cons_of_mem _ member)
    rw [show (⟨c, [], []⟩ : StepRecords).ops = c from rfl, shaped c List.mem_cons_self] at step
    simp only [runPads, List.map_cons, List.sum_cons] at tail ⊢
    simp only [activeCount, padCount] at step
    rw [runOps, List.length_append, activeOps_length_eq, List.length_cons, Nat.succ_mul]
    omega

/-- The read and write tuples of the active operations of rows that hold are tuples of the
geometry. -/
theorem runOps_small {p : Geometry} (valid : p.Valid) :
    ∀ {ts : ℕ} {ops : List (List OpSlot)}, RunRows p ts ops →
      ∀ o ∈ runOps ts ops, (o.read p).Small p ∧ (o.write p).Small p
  | _, [], _ => by simp [runOps]
  | ts, c :: _, ⟨step, rows⟩ => by
    intro o member
    rcases List.mem_append.1 member with member | member
    · have blankFits : ∀ s ∈ List.replicate p.bScan (⟨0, 0⟩ : ScanSlot), s.Fits p := by
        intro s hs
        rw [List.eq_of_mem_replicate hs]
        exact ⟨Nat.two_pow_pos _, Nat.two_pow_pos _⟩
      have blank : StepRows p ts ⟨c, List.replicate p.bScan ⟨0, 0⟩, List.replicate p.bScan ⟨0, 0⟩⟩ :=
        stepRows_iff.mpr ⟨step, List.length_replicate, List.length_replicate, blankFits, blankFits⟩
      have all := stepMultisets_small valid blank valid.positive.2.2.1
      have read : o.read p ∈ (activeOps ts c).map (MemOp.read p) := List.mem_map_of_mem member
      have write : o.write p ∈ (activeOps ts c).map (MemOp.write p) := List.mem_map_of_mem member
      exact ⟨all _ (Multiset.mem_add.2 (Or.inl (Multiset.mem_add.2 (Or.inl
          (Multiset.mem_add.2 (Or.inl (Multiset.mem_coe.2 read))))))),
        all _ (Multiset.mem_add.2 (Or.inl (Multiset.mem_add.2 (Or.inl
          (Multiset.mem_add.2 (Or.inr (Multiset.mem_coe.2 write)))))))⟩
    · exact runOps_small valid rows o member

/-- The tuples of IS or FS chunks of the plan's shape, from chunk `idx` and below chunk `N`, are
tuples of the geometry. -/
theorem chunkTuples_small {p : Geometry} (valid : p.Valid) :
    ∀ {idx : ℕ} {cs : List (List ScanSlot)}, ScansShaped p cs → idx + cs.length ≤ p.n →
      ∀ τ ∈ chunkTuples p idx cs, τ.Small p
  | _, [], _, _ => by simp [chunkTuples]
  | idx, c :: rest, shaped, below => by
    rw [List.length_cons] at below
    intro τ member
    rcases Multiset.mem_add.1 member with member | member
    · obtain ⟨d, hd, j, hj, rfl⟩ := mem_scanTuplesFrom (Multiset.mem_coe.1 member)
      obtain ⟨length, fit⟩ := shaped c List.mem_cons_self
      refine ⟨(fit d hd).2, ?_, (fit d hd).1⟩
      show idx * p.bScan + j < p.cells
      rw [← valid.exactCover]
      calc idx * p.bScan + j < (idx + 1) * p.bScan := by rw [Nat.add_mul, Nat.one_mul]; omega
        _ ≤ p.n * p.bScan := Nat.mul_le_mul_right _ (by omega)
    · exact chunkTuples_small valid (fun d hd => shaped d (List.mem_cons_of_mem _ hd)) (by omega)
        τ member

omit [CommRing E] in
/-- Each side of the padded check of a view whose rows hold and whose scan has the plan's shape, with
at most `S_max · N` steps, has at most `R + M + S_max · N · B_ops` tuples: a slot adds one tuple to
each of RS and WS, active or not. -/
theorem View.multisets_card_of {ctx : Context E Digest} {v : View Digest}
    (valid : ctx.plan.Valid) (rows : RunRows ctx.plan.toGeometry 0 v.ops)
    (shaped : v.scan.Shaped ctx.plan.toGeometry)
    (steps : v.ops.length ≤ ctx.plan.sMax * ctx.plan.n) :
    Multiset.card (((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).initial +
        ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).write) ≤
        ctx.plan.runMaxTuples ∧
      Multiset.card (((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).read +
        ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).final) ≤
        ctx.plan.runMaxTuples := by
  have scans {cs : List (List ScanSlot)} (shaped : ScansShaped ctx.plan.toGeometry cs)
      (length : cs.length = ctx.plan.n) :
      Multiset.card (chunkTuples ctx.plan.toGeometry 0 cs) = ctx.plan.cells := by
    rw [chunkTuples_card _ _ _ fun c hc => (shaped c hc).1, length, valid.exactCover]
  have initial := scans shaped.initial shaped.initialLength
  have final := scans shaped.final shaped.finalLength
  have slots := runOps_slots (p := ctx.plan.toGeometry) 0 fun c hc =>
    (runRows_shaped rows c hc).1
  have more : v.ops.length * ctx.plan.bOps ≤ ctx.plan.sMax * ctx.plan.n * ctx.plan.bOps :=
    Nat.mul_le_mul_right _ steps
  unfold Geometry.runMaxTuples
  simp only [View.multisets, Multisets.withPads, Multiset.card_add, Multiset.card_replicate,
    Multiset.coe_card, List.length_map]
  omega

/-- Each side of the padded check of a closing view with at most `S_max · N` steps has at most
`R + M + S_max · N · B_ops` tuples: a slot adds one tuple to each of RS and WS, active or not. -/
theorem View.multisets_card {ctx : Context E Digest} {η : E} {v : View Digest}
    (valid : ctx.plan.Valid) (closes : v.ClosesAt ctx η)
    (steps : v.ops.length ≤ ctx.plan.sMax * ctx.plan.n) :
    Multiset.card (((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).initial +
        ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).write) ≤
        ctx.plan.runMaxTuples ∧
      Multiset.card (((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).read +
        ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).final) ≤
        ctx.plan.runMaxTuples :=
  View.multisets_card_of valid closes.rows closes.shaped steps

omit [CommRing E] in
/-- Every tuple of the padded check of a view whose rows hold and whose scan has the plan's shape is
a tuple of the geometry. -/
theorem View.multisets_small_of {ctx : Context E Digest} {v : View Digest}
    (valid : ctx.plan.Valid) (rows : RunRows ctx.plan.toGeometry 0 v.ops)
    (shaped : v.scan.Shaped ctx.plan.toGeometry) :
    ∀ τ ∈ (((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).initial +
        ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).write) +
      (((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).read +
        ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).final),
      τ.Small ctx.plan.toGeometry := by
  have positive : 0 < ctx.plan.cells := by
    rw [← valid.exactCover]
    exact Nat.mul_pos valid.positive.2.2.1 valid.positive.2.1
  have pad : ∀ σ ∈ Multiset.replicate (runPads v.ops) padTuple, σ.Small ctx.plan.toGeometry := by
    intro σ hσ
    rw [Multiset.eq_of_mem_replicate hσ]
    exact padTuple_small positive
  have ops := runOps_small valid.toValid rows
  have scans {cs : List (List ScanSlot)} (shaped : ScansShaped ctx.plan.toGeometry cs)
      (length : cs.length = ctx.plan.n) :
      ∀ τ ∈ chunkTuples ctx.plan.toGeometry 0 cs, τ.Small ctx.plan.toGeometry :=
    chunkTuples_small valid.toValid shaped (by omega)
  intro τ member
  simp only [View.multisets, Multisets.withPads, Multiset.mem_add, Multiset.mem_coe,
    List.mem_map] at member
  rcases member with (initial | ⟨o, ho, rfl⟩ | padded) | (⟨o, ho, rfl⟩ | padded) | final
  · exact scans shaped.initial shaped.initialLength τ initial
  · exact (ops o ho).2
  · exact pad τ padded
  · exact (ops o ho).1
  · exact pad τ padded
  · exact scans shaped.final shaped.finalLength τ final

/-- Every tuple of the padded check of a closing view is a tuple of the geometry. -/
theorem View.multisets_small {ctx : Context E Digest} {η : E} {v : View Digest}
    (valid : ctx.plan.Valid) (closes : v.ClosesAt ctx η) :
    ∀ τ ∈ (((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).initial +
        ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).write) +
      (((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).read +
        ((v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)).final),
      τ.Small ctx.plan.toGeometry :=
  View.multisets_small_of valid closes.rows closes.shaped

end Tuples

/-! ### The round -/

section Round

variable {K Digest : Type} [CommRing K] {copies : ℕ}

/-- The round goes wrong on the view `v` at the challenge `η`: the view closes at it with at most
`S_max · N` steps, and its multisets are not balanced. -/
def RoundBad (ctx : Context (Fin copies → K) Digest) (v : View Digest) (η : Fin copies → K) :
    Prop :=
  v.ClosesAt ctx η ∧ v.ops.length ≤ ctx.plan.sMax * ctx.plan.n ∧
    ¬ (v.multisets ctx.plan.toGeometry).Balanced

/-- The bad challenge of an accepted run is a wrong round at the run's challenge. -/
theorem roundBad_of_accepts {σ : Type} {ctx : Context (Fin copies → K) Digest}
    {app : Application ctx.plan.toGeometry σ} {stmt : Statement σ Digest}
    {proposal : Digest × Digest} {run : List (Invocation σ)} {scan : Scan}
    (accepted : Accepts ctx app stmt proposal run scan)
    (bad : BadChallenge ctx (view proposal run scan)) :
    RoundBad ctx (view proposal run scan) ((view proposal run scan).eta ctx) := by
  refine ⟨(finalCarry_close.mp accepted.terminal).1, ?_, bad.1⟩
  show (run.map Invocation.ops).length ≤ _
  rw [List.length_map, accepted.steps]
  exact accepted.stepsRange.2

/-- A run view exists whenever a digest does. -/
instance View.nonempty [Nonempty Digest] : Nonempty (View Digest) :=
  ⟨⟨(Classical.arbitrary Digest, Classical.arbitrary Digest), [], ⟨[], []⟩⟩⟩

variable [Fintype K]

open Classical in
/-- The challenges on which the round goes wrong for the view `v`. -/
noncomputable def roundBadSet (ctx : Context (Fin copies → K) Digest) (v : View Digest) :
    Finset (Fin copies → K) :=
  Finset.univ.filter (RoundBad ctx v)

/-- The whole-run memory round: the prover names a run view, then the run's challenge is drawn,
bad on `roundBadSet`. -/
noncomputable def memoryRound [Nonempty Digest] (ctx : Context (Fin copies → K) Digest) :
    Game (View Digest × (Fin copies → K)) :=
  .recv (View Digest) fun v =>
    .draw (Fin copies → K) (roundBadSet ctx v) fun η => .pure (v, η)

/-- A path of the round that avoids the bad set does not go wrong. -/
theorem memoryRound_avoids [Nonempty Digest] (ctx : Context (Fin copies → K) Digest) :
    (memoryRound ctx).Avoids fun r => ¬ RoundBad ctx r.1 r.2 := by
  classical
  intro v η out bad
  exact out (Finset.mem_filter.mpr ⟨Finset.mem_univ _, bad⟩)

variable [IsDomain K] [DecidableEq K] {q : ℕ} [CharP K q]

/-- On every view, at most a `(m_run / |K|)^copies` share of the challenges is bad. -/
theorem memoryRound_density [Nonempty Digest] (ctx : Context (Fin copies → K) Digest)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q) :
    (memoryRound ctx).DensityLe (((ctx.plan.runMaxTuples : ℝ) / Fintype.card K) ^ copies) := by
  classical
  intro v
  refine ⟨?_, fun _ => trivial⟩
  rcases (roundBadSet ctx v).eq_empty_or_nonempty with empty | ⟨η₀, member⟩
  · rw [empty, Finset.card_empty, Nat.cast_zero, zero_div]
    positivity
  obtain ⟨closes, steps, unbalanced⟩ := (Finset.mem_filter.mp member).2
  obtain ⟨sizeA, sizeB⟩ := View.multisets_card valid closes steps
  set M := (v.multisets ctx.plan.toGeometry).withPads (runPads v.ops) with hM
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
        (View.multisets_small valid closes) sizeA sizeB

/-- The whole-run memory round under state restoration: a prover that asks for at most `Q`
challenges names a view and a challenge on which the round goes wrong with probability at most
`Q (m_run / |K|)^copies`. -/
theorem memoryRound_sound [Nonempty Digest] (ctx : Context (Fin copies → K) Digest)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q)
    (s : Strategy (Option (View Digest × (Fin copies → K)))) (Q : ℕ) :
    prob s (restore (memoryRound ctx) Q [])
        (fun r => ¬ ∀ a, r = some a → ¬ RoundBad ctx a.1 a.2) ≤
      Q * (((ctx.plan.runMaxTuples : ℝ) / Fintype.card K) ^ copies) :=
  restore_sound _ s _ _ (memoryRound_avoids ctx) (memoryRound_density ctx valid fits)
    (by positivity) Q

end Round

end ProtogaLattice.Protocols.Memory.WholeRun
