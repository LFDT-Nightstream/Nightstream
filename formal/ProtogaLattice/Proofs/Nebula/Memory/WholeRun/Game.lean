import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Round

/-!
# The whole-run challenge game and its bound

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. Ported from
Nightstream at `4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/Game.lean`
(Apache-2.0; see `NOTICE`), for the whole-run check.
An outcome is the prover's coins and the run's one uniform challenge. Before the challenge, the
prover commits the challenge's transcript input from its coins alone. After it, the extractor
returns a statement, a proposal, a run and a scan, so the records can depend on the challenge. The
run is consistent when its transcript input (`etaInput`) is the committed one. The run has one
challenge, so a call's prefix is the coins alone, and no challenges are spliced.

* `View.eq_or_collision`: two views that close with the same proposal are equal, or their chains
  collide.
* `fingerprint_bound`: calls from one committed input that return closing views of at most
  `S_max · N` steps err at most `(m_run / |K|)^copies` of the time plus the frequency of an error
  whose retry disagrees, and each disagreement is a collision among the two views' chain inputs.
* `ChallengeGame.bad_frequency`: an accepted and consistent run passes the product test with
  unbalanced multisets at most `(m_run / |K|)^copies` plus the average retry-disagreement term of
  the time.
* `ChallengeGame.disagreement_collision`, `ChallengeGame.play_canonical`: each retry disagreement
  exhibits a collision among the chain inputs of two accepted runs, and those inputs are canonical
  below `S_max · N` (`runInputs_canonical`), the input range of the transcript framing.

The memory round is a premise of the end-to-end bound; this game only motivates the value of its
error. -/

namespace ProtogaLattice.Protocols.Memory

open Classical

/-- The frequency of an event over a finite outcome space. -/
noncomputable def freq {Ω : Type} [Fintype Ω] (event : Ω → Prop) : ℚ≥0 :=
  ((Finset.univ.filter event).card : ℚ≥0) / Fintype.card Ω

theorem ChallengeGame.card_filter_prod {α β : Type} [Fintype α] [Fintype β] (p : α × β → Prop) :
    (Finset.univ.filter p).card = ∑ a, (Finset.univ.filter fun b => p (a, b)).card := by
  simp only [Finset.card_filter, Fintype.sum_prod_type]

/-- A bound for every coins, averaged: if from every coins `c` at most `(ε + d c) |K|` of the
challenges give the event, then its frequency is at most `ε` plus the average of `d`. -/
theorem freq_le_of_perCoins {Coins K : Type} [Fintype Coins] [Fintype K] [Nonempty K]
    (event : Coins × K → Prop) (ε : ℚ≥0) (d : Coins → ℚ≥0)
    (perCoins : ∀ c, ((Finset.univ.filter fun η => event (c, η)).card : ℚ≥0) ≤
      (ε + d c) * Fintype.card K) :
    freq event ≤ ε + (∑ c, d c) / Fintype.card Coins := by
  set C : ℚ≥0 := (Fintype.card K : ℚ≥0)
  have positive : 0 < C := Nat.cast_pos.mpr Fintype.card_pos
  have count : ((Finset.univ.filter event).card : ℚ≥0) ≤ ∑ c : Coins, (ε + d c) * C := by
    rw [ChallengeGame.card_filter_prod]
    push_cast
    exact Finset.sum_le_sum fun c _ => perCoins c
  unfold freq
  rcases Nat.eq_zero_or_pos (Fintype.card Coins) with empty | full
  · simp [empty]
  have full : (0 : ℚ≥0) < Fintype.card Coins := by exact_mod_cast full
  rw [← Finset.sum_mul, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul] at count
  rw [Fintype.card_prod, Nat.cast_mul, div_le_iff₀ (mul_pos full positive)]
  calc ((Finset.univ.filter event).card : ℚ≥0)
      ≤ (Fintype.card Coins * ε + ∑ c : Coins, d c) * C := count
    _ = (ε + (∑ c : Coins, d c) / Fintype.card Coins) * (Fintype.card Coins * C) := by
      rw [add_mul, add_mul, div_mul_eq_mul_div, mul_div_assoc, mul_div_cancel_left₀ _ full.ne']
      ring

end ProtogaLattice.Protocols.Memory

namespace ProtogaLattice.Protocols.Memory.WholeRun

open Classical

variable {E Digest σ Coins : Type}

/-- The multisets of a view are not balanced. -/
def Unbalanced (ctx : Context E Digest) (v : View Digest) : Prop :=
  ¬ (v.multisets ctx.plan.toGeometry).Balanced

/-- The context of one outcome: the run's challenge is the sampled `η`. -/
def withChallenge (ctx : Context E Digest) (η : E) : Context E Digest :=
  { ctx with eta := fun _ _ => η }

/-- The prover's commitment and the extracted outcome of the whole-run challenge game, as
functions of the coins and the challenge. The commitment reads only the coins. -/
structure ChallengeGame (E Digest σ Coins : Type) where
  commit : Coins → EtaInput Digest
  statement : Coins → E → Statement σ Digest
  proposal : Coins → E → Digest × Digest
  run : Coins → E → List (Invocation σ)
  scan : Coins → E → Scan

variable [CommRing E]

/-- Two views that close with the same proposal are equal, or their chains collide. -/
theorem View.eq_or_collision {ctx : Context E Digest} {v w : View Digest} {η η' : E}
    (closesV : v.ClosesAt ctx η) (closesW : w.ClosesAt ctx η') (same : v.proposal = w.proposal) :
    v = w ∨ CollisionIn ctx.hash (v.chainInputs ctx) (w.chainInputs ctx) := by
  have ops := ops_eq_or_collision ctx.hash ctx.plan.toGeometry ctx.planDigest
    (runRows_shaped closesV.rows) (runRows_shaped closesW.rows)
    ((closesV.opsRoot.trans (congrArg Prod.fst same)).trans closesW.opsRoot.symm)
  have initial := scans_eq_or_collision ctx.hash ctx.plan.toGeometry ctx.planDigest
    closesV.shaped.initial closesW.shaped.initial
    (closesV.initialRoot.trans closesW.initialRoot.symm)
  have final := scans_eq_or_collision ctx.hash ctx.plan.toGeometry ctx.planDigest
    closesV.shaped.final closesW.shaped.final
    ((closesV.finalRoot.trans (congrArg Prod.snd same)).trans closesW.finalRoot.symm)
  rcases ops with ops | ops
  · rcases initial with initial | initial
    · rcases final with final | final
      · obtain ⟨proposal, _, ⟨_, _⟩⟩ := v
        obtain ⟨_, _, ⟨_, _⟩⟩ := w
        dsimp only at same ops initial final
        subst same ops initial final
        exact Or.inl rfl
      · exact Or.inr (final.mono (fun _ member => List.mem_append_right _ member)
          (fun _ member => List.mem_append_right _ member))
    · exact Or.inr (initial.mono
        (fun _ member => List.mem_append_left _ (List.mem_append_right _ member))
        (fun _ member => List.mem_append_left _ (List.mem_append_right _ member)))
  · exact Or.inr (ops.mono
      (fun _ member => List.mem_append_left _ (List.mem_append_left _ member))
      (fun _ member => List.mem_append_left _ (List.mem_append_left _ member)))

/-- The close checks do not read the challenge function. -/
theorem View.ClosesAt.of_withChallenge {ctx : Context E Digest} {η η' : E} {v : View Digest}
    (closes : v.ClosesAt (withChallenge ctx η') η) : v.ClosesAt ctx η :=
  ⟨closes.rows, closes.shaped, closes.opsRoot, closes.initialRoot, closes.finalRoot,
    closes.products⟩

namespace ChallengeGame

variable (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ)
  (g : ChallengeGame E Digest σ Coins)

/-- The view of the extracted run. -/
def extracted (q : Coins × E) : View Digest :=
  view (g.proposal q.1 q.2) (g.run q.1 q.2) (g.scan q.1 q.2)

/-- The extracted run is accepted with the sampled challenge. -/
def Accepted (q : Coins × E) : Prop :=
  Accepts (withChallenge ctx q.2) app (g.statement q.1 q.2) (g.proposal q.1 q.2) (g.run q.1 q.2)
    (g.scan q.1 q.2)

/-- The run's transcript input is the one committed before the challenge. -/
def Consistent (q : Coins × E) : Prop :=
  etaInput ctx (g.proposal q.1 q.2) = g.commit q.1

/-- An accepted and consistent run passes the product test at the sampled challenge with
unbalanced multisets. -/
def Bad (q : Coins × E) : Prop :=
  g.Accepted ctx app q ∧ g.Consistent ctx q ∧ BadChallenge (withChallenge ctx q.2) (g.extracted q)

/-- One call of the game from the coins `c`, on the challenge: the view of the extracted run when
the run is accepted and consistent. -/
noncomputable def play (c : Coins) : E → Option (View Digest) := fun η =>
  if g.Accepted ctx app (c, η) ∧ g.Consistent ctx (c, η) then some (g.extracted (c, η)) else none

/-- The retry-disagreement term of the fingerprint bound from the coins `c`. -/
noncomputable def disagreement [Fintype E] (c : Coins) : ℚ≥0 :=
  ((disagreements (g.play ctx app c) (Unbalanced ctx)).card : ℚ≥0) /
    ((Fintype.card E : ℚ≥0) * (successes (g.play ctx app c)).card)

/-- The average retry-disagreement term. -/
noncomputable def retryTerm [Fintype E] [Fintype Coins] : ℚ≥0 :=
  (∑ c : Coins, g.disagreement ctx app c) / Fintype.card Coins

/-- Every view that a call returns has the committed transcript input, closes at the call's
challenge, and has at most `S_max · N` steps. -/
theorem play_closes (c : Coins) :
    ∀ η v, g.play ctx app c η = some v →
      etaInput ctx v.proposal = g.commit c ∧ v.ClosesAt ctx η ∧
        v.ops.length ≤ ctx.plan.sMax * ctx.plan.n := by
  intro η v returns
  unfold play at returns
  split_ifs at returns with checks
  obtain ⟨accepted, consistent⟩ := checks
  cases returns
  refine ⟨consistent, (finalCarry_close.mp accepted.terminal).1.of_withChallenge, ?_⟩
  show ((g.run c η).map Invocation.ops).length ≤ _
  rw [List.length_map, accepted.steps]
  exact accepted.stepsRange.2

/-- The chain inputs of every view that a call returns are canonical below `S_max · N`. -/
theorem play_canonical (valid : ctx.plan.Valid) (c : Coins) :
    ∀ η v, g.play ctx app c η = some v →
      ∀ x ∈ v.chainInputs ctx, x.Canonical ctx.plan.laneLength (ctx.plan.sMax * ctx.plan.n) := by
  intro η v returns
  unfold play at returns
  split_ifs at returns with checks
  cases returns
  exact fun x member => runInputs_canonical (ctx := withChallenge ctx η) valid checks.1 x
    (List.mem_append_right _ member)

/-- A bad outcome is an erroneous call from its coins. -/
theorem bad_error [Fintype E] {c : Coins} {η : E} (bad : g.Bad ctx app (c, η)) :
    η ∈ errors (g.play ctx app c) (Unbalanced ctx) := by
  obtain ⟨accepted, consistent, unbalanced, -⟩ := bad
  simp only [errors, Finset.mem_filter, Finset.mem_univ, true_and]
  exact ⟨_, ite_eq_left ⟨accepted, consistent⟩, unbalanced⟩

end ChallengeGame

section Copies

variable {K : Type} [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] {q : ℕ} [CharP K q]
  {copies : ℕ}

/-- The fingerprint bound for the whole-run game with independent copies, the fingerprint over
`Fin copies → K`. Calls from one committed transcript input that return closing views of at most
`S_max · N` steps give `Pr[Err] ≤ (m_run / |K|)^copies + Pr[Err and the retry disagrees]`, and every
disagreeing pair gives a collision among the two views' chain inputs. -/
theorem fingerprint_bound {ctx : Context (Fin copies → K) Digest} (valid : ctx.plan.Valid)
    (fits : ctx.plan.FitsWord q) (inp : EtaInput Digest)
    (play : (Fin copies → K) → Option (View Digest))
    (closes : ∀ η v, play η = some v →
      etaInput ctx v.proposal = inp ∧ v.ClosesAt ctx η ∧
        v.ops.length ≤ ctx.plan.sMax * ctx.plan.n) :
    ((errors play (Unbalanced ctx)).card : ℚ≥0) / Fintype.card (Fin copies → K) ≤
      ((ctx.plan.runMaxTuples : ℚ≥0) / Fintype.card K) ^ copies +
        ((disagreements play (Unbalanced ctx)).card : ℚ≥0) /
          ((Fintype.card (Fin copies → K) : ℚ≥0) * (successes play).card) ∧
      ∀ r ∈ disagreements play (Unbalanced ctx),
        ∃ v v', play r.1 = some v ∧ play r.2 = some v' ∧
          CollisionIn ctx.hash (v.chainInputs ctx) (v'.chainInputs ctx) := by
  refine ⟨(retry_frequency play (Unbalanced ctx) (bound := ctx.plan.runMaxTuples ^ copies)
    fun v bad => ?_).trans (add_le_add (le_of_eq ?_) le_rfl), fun r member => ?_⟩
  · by_cases hit : ∃ η, play η = some v
    · obtain ⟨η₀, returns⟩ := hit
      obtain ⟨-, closes₀, steps⟩ := closes η₀ v returns
      obtain ⟨sizeA, sizeB⟩ := View.multisets_card valid closes₀ steps
      set M := (v.multisets ctx.plan.toGeometry).withPads (runPads v.ops)
      have different : M.initial + M.write ≠ M.read + M.final :=
        fun balanced => bad ((Multisets.withPads_balanced _ _).mp balanced)
      refine (Finset.card_le_card (t := BadChallenges (E := Fin copies → K) ctx.plan.toGeometry
          (M.initial + M.write) (M.read + M.final)) fun η member => ?_).trans
        (copiesBadChallenges_card fits different (View.multisets_small valid closes₀) sizeA sizeB)
      exact Finset.mem_filter.2 ⟨Finset.mem_univ _,
        (productEq_iff _ η M).1 (closes η v (mem_filter_any.1 member).2).2.1.products⟩
    · refine (Finset.card_eq_zero.2 (Finset.eq_empty_of_forall_notMem fun η member => ?_)).trans_le
        (Nat.zero_le _)
      exact hit ⟨η, (mem_filter_any.1 member).2⟩
  · simp only [Fintype.card_fun, Fintype.card_fin]
    push_cast
    rw [div_pow]
  · obtain ⟨pair, differ⟩ := mem_filter_any.1 member
    obtain ⟨err, succ⟩ := Finset.mem_product.1 pair
    obtain ⟨-, v, returns, -⟩ := mem_filter_any.1 err
    obtain ⟨v', returns'⟩ := Option.isSome_iff_exists.1 (mem_filter_any.1 succ).2
    obtain ⟨input, closesV, -⟩ := closes _ _ returns
    obtain ⟨input', closesW, -⟩ := closes _ _ returns'
    have inputs := input.trans input'.symm
    have proposals : v.proposal = v'.proposal :=
      Prod.ext (congrArg EtaInput.opsRoot inputs) (congrArg EtaInput.finalRoot inputs)
    refine ⟨v, v', returns, returns', (View.eq_or_collision closesV closesW proposals).resolve_left
      fun same => differ (by rw [returns, returns', same])⟩

namespace ChallengeGame

variable (ctx : Context (Fin copies → K) Digest) (app : Application ctx.plan.toGeometry σ)
  (g : ChallengeGame (Fin copies → K) Digest σ Coins)

/-- Every retry disagreement from the coins `c` exhibits a collision among the chain inputs of two
accepted runs with the committed transcript input. -/
theorem disagreement_collision (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q) (c : Coins) :
    ∀ r ∈ disagreements (g.play ctx app c) (Unbalanced ctx),
      ∃ v v', g.play ctx app c r.1 = some v ∧ g.play ctx app c r.2 = some v' ∧
        CollisionIn ctx.hash (v.chainInputs ctx) (v'.chainInputs ctx) :=
  (fingerprint_bound valid fits (g.commit c) (g.play ctx app c) (g.play_closes ctx app c)).2

/-- The fingerprint bound for the whole-run game, averaged over the coins:
`Pr[bad] ≤ (m_run / |K|)^copies + E[retry disagreement]` with independent copies. -/
theorem bad_frequency [Fintype Coins] (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q) :
    freq (g.Bad ctx app) ≤
      ((ctx.plan.runMaxTuples : ℚ≥0) / Fintype.card K) ^ copies + g.retryTerm ctx app := by
  refine freq_le_of_perCoins _ _ _ fun c => ?_
  have errorsBound :=
    (fingerprint_bound valid fits (g.commit c) (g.play ctx app c) (g.play_closes ctx app c)).1
  rw [div_le_iff₀ (Nat.cast_pos.mpr Fintype.card_pos)] at errorsBound
  refine le_trans ?_ errorsBound
  exact_mod_cast Finset.card_le_card fun η member =>
    g.bad_error ctx app (Finset.mem_filter.1 member).2

end ChallengeGame

end Copies

end ProtogaLattice.Protocols.Memory.WholeRun
