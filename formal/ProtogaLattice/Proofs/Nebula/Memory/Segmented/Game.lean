import ProtogaLattice.Proofs.Nebula.Memory.Segmented.Context
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Game

/-!
# DR-038's segment challenge game and its bound

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A, "The segments' challenge
game". It is DR-037's whole-run game (`WholeRun.ChallengeGame`) for one segment of a chain. Before
the segment's challenge the prover commits, from its coins alone, the segment's index `k`, the
values `mem` it opens from and the challenge's transcript input. After the challenge, the extractor
returns the segment's statement, proposal, run and scan. The segment is DR-037's run under
`segmentContext ctx k mem`, so DR-037's bound holds for every coins.

* `ChallengeGame.bad_frequency`: when the opened values are words, an accepted and consistent
  segment passes the product test with unbalanced multisets at most `(m_run / |K|)^copies` plus the
  average retry-disagreement term of the time.
* `ChallengeGame.disagreement_collision`, `ChallengeGame.play_canonical`: each retry disagreement
  exhibits a collision among the chain inputs of two accepted segments for the same committed
  input, and those inputs are canonical below `S_max · N`.
-/

namespace ProtogaLattice.Protocols.Memory.Segmented

open Classical WholeRun

variable {E Digest σ Coins : Type}

/-- DR-038's challenge game for one segment: DR-037's game, with the segment's index and the values
it opens from committed from the coins alone. -/
structure ChallengeGame (E Digest σ Coins : Type) extends
    WholeRun.ChallengeGame E Digest σ Coins where
  index : Coins → ℕ
  opening : Coins → Mem

namespace ChallengeGame

variable (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ)
  (g : ChallengeGame E Digest σ Coins)

/-- The context of the segment that the coins `c` open: index `k` from the values `mem`. -/
def context (c : Coins) : Context E Digest :=
  segmentContext ctx (g.index c) (g.opening c)

variable [CommRing E]

/-- An accepted and consistent segment passes the product test at the sampled challenge with
unbalanced multisets, in the context its coins open. -/
def Bad (q : Coins × E) : Prop :=
  g.toChallengeGame.Bad (g.context ctx q.1) app q

/-- One call of the game from the coins `c`, in the context they open. -/
noncomputable def play (c : Coins) : E → Option (View Digest) :=
  g.toChallengeGame.play (g.context ctx c) app c

/-- The average retry-disagreement term, each coins in the context they open. -/
noncomputable def retryTerm [Fintype E] [Fintype Coins] : ℚ≥0 :=
  (∑ c : Coins, g.toChallengeGame.disagreement (g.context ctx c) app c) / Fintype.card Coins

end ChallengeGame

variable {K : Type} [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] {q : ℕ} [CharP K q]
  {copies : ℕ}

namespace ChallengeGame

variable (ctx : Context (Fin copies → K) Digest) (app : Application ctx.plan.toGeometry σ)
  (g : ChallengeGame (Fin copies → K) Digest σ Coins)

/-- Every retry disagreement from the coins `c` exhibits a collision among the chain inputs of two
accepted segments with the committed transcript input. -/
theorem disagreement_collision (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q)
    (words : ∀ c, ∀ a < ctx.plan.cells, (g.opening c a).value < 2 ^ 32) (c : Coins) :
    ∀ r ∈ disagreements (g.play ctx app c) (Unbalanced (g.context ctx c)),
      ∃ v v', g.play ctx app c r.1 = some v ∧ g.play ctx app c r.2 = some v' ∧
        CollisionIn ctx.hash (v.chainInputs (g.context ctx c))
          (v'.chainInputs (g.context ctx c)) :=
  g.toChallengeGame.disagreement_collision (g.context ctx c) app
    (handoffPlan_valid valid (words c)) fits c

omit [IsDomain K] [Fintype K] [DecidableEq K] in
/-- The chain inputs of every segment that a call returns are canonical below `S_max · N`. -/
theorem play_canonical (valid : ctx.plan.Valid)
    (words : ∀ c, ∀ a < ctx.plan.cells, (g.opening c a).value < 2 ^ 32) (c : Coins) :
    ∀ η v, g.play ctx app c η = some v →
      ∀ x ∈ v.chainInputs (g.context ctx c),
        x.Canonical ctx.plan.laneLength (ctx.plan.sMax * ctx.plan.n) :=
  g.toChallengeGame.play_canonical (g.context ctx c) app (handoffPlan_valid valid (words c)) c

/-- The fingerprint bound for the segment game, averaged over the coins. When every opening's
values are words, `Pr[bad] ≤ (m_run / |K|)^copies + E[retry disagreement]` with independent copies,
whatever index and values the coins open. -/
theorem bad_frequency [Fintype Coins] (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q)
    (words : ∀ c, ∀ a < ctx.plan.cells, (g.opening c a).value < 2 ^ 32) :
    Memory.freq (g.Bad ctx app) ≤
      ((ctx.plan.runMaxTuples : ℚ≥0) / Fintype.card K) ^ copies + g.retryTerm ctx app := by
  refine Memory.freq_le_of_perCoins _ _ _ fun c => ?_
  have errorsBound := (fingerprint_bound (ctx := g.context ctx c)
    (handoffPlan_valid valid (words c)) fits
    (g.commit c) (g.play ctx app c) (g.toChallengeGame.play_closes (g.context ctx c) app c)).1
  rw [div_le_iff₀ (Nat.cast_pos.mpr Fintype.card_pos)] at errorsBound
  refine le_trans ?_ errorsBound
  exact_mod_cast Finset.card_le_card fun η member =>
    g.toChallengeGame.bad_error (g.context ctx c) app (Finset.mem_filter.1 member).2

end ChallengeGame

end ProtogaLattice.Protocols.Memory.Segmented
