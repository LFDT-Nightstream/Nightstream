import ProtogaLattice.Spec.Parameters.Binding
import ProtogaLattice.Proofs.Folding.Stack.Bind
import ProtogaLattice.Foundations.Field.Fq2.Field
import tests.Meta.AxiomAudit

/-!
# The binding route: v1's step at `k = 1` from a fraction of the challenges

DR-002 (`paper/decisions/DR-002-v1-scope.md`) leaves v1 without a concrete knowledge-soundness
claim: AFK22's extractor needs a tree with one branch per value of each challenge, and one step's
tree has between `2^{127}` and `2^{128}` leaves (`V1LaneKnowledgeErrors`). The binding route
rewinds only `c`. Binding fixes the openings of both commitments before the step's other
challenges are drawn, so the remaining steps count the zeros of fixed polynomials and the accepting
paths of sum-checks on fixed claims, with no rewinding. DR-015
(`paper/decisions/DR-015-merged-sumcheck.md`, section 6) set it out, DR-027 ran it on the stacked
light step, and DR-030 runs it on v1's step on the lane cube (`tests/V1/LaneStep.lean`). This file
holds the counting lemmas and the arithmetic every shape within the budget shares.

Each `def … : Prop` is a target stated with Mathlib notions, in the conventions of
`tests/V1/Corollary1.lean`; counts are `Finset` cardinalities over the challenge sets, and a
fraction of challenges is a count divided by the size of the set. Each `theorem` proves its target
from the library (`Foundations.Sumcheck.Count`, `Proofs.Security.Oracle.Collision`, `Proofs.Folding.SlackFold.Count`,
`Spec/Folding/Merged/`, `Spec.Parameters.Binding`).

* `SumcheckCount`, `SeedCount`, `AccCount`: the counting lemmas. On a false claim every sum-check
  prover passes on at most an `ℓD/|S|` fraction of the paths; on a fixed opening that violates a
  row, at most `(n − 1 + t)|C|` of the `|C|²` pairs `(δ, α)` satisfy the constraint identity; on
  one that violates the accumulator equation, at most `t` values of `α` per `δ` satisfy the
  accumulator identity.
* `V1BindMSIS`: comparing accepted outputs breaks binding against `MSIS_{6Tγ}`, `6291456` at v1,
  on the fold's key. `MSISPadWidth`: a solution on a narrower key pads to one on v1's.
* The expected-time extractor: ACK21's collision game finds two accepting transcripts that differ
  only in `c`, and a capped search finds a binding break if the extracted openings are not valid.
  `CollisionGameModel` pins the game, `CollisionGameQueries` (ACK21 Lemma 4: an expected number of
  at most `2` queries), `CollisionGameWins` and `SearchBounds` are its proved counts. No named
  assumption is left on this route.
* `V1BindArithmetic`: the extractor's arithmetic at v1, the threshold `τ_U = U/q² + 23/5^64 +
  2^{−121}` below `3/2^{121}` and `2 + τ_U M` below `365` for every shape within the `255`-unit
  budget. v1's step on the lane cube and its `236` units are `tests/V1/LaneStep.lean`'s.
-/

namespace ProtogaLattice.Tests.Binding

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params
open scoped Matrix

universe u v

/-! ## Counting on fixed openings -/

open Classical in
/-- The sumcheck on a false claim, counted (adaptive prover, fixed claim). Let `S` be a sampling
set and `Q` of degree at most `D` in each variable, with `c ≠ ∑_{x ∈ {0,1}^ℓ} Q(x)`. For every
prover, whose round-`i` message is a function of `r_0, …, r_{i−1}`, at most `ℓ D |S|^{ℓ−1}` of the
paths `r ∈ S^ℓ` pass the round checks with a true output claim `Q(r) = v`. -/
def SumcheckCount : Prop :=
  ∀ (R : Type u) [CommRing R] (S : Finset R) (ℓ D : ℕ) (Q : MvPolynomial (Fin ℓ) R) (c : R)
    (P : (i : Fin ℓ) → (Fin i → R) → Polynomial R),
    (∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors R) → (∀ i, Q.degreeOf i ≤ D) →
    c ≠ ∑ x : Fin ℓ → Bool, eval (fun j => if x j then 1 else 0) Q →
    #{r ∈ piFinset (fun _ : Fin ℓ => S) |
        let g : Fin ℓ → Polynomial R := fun i => P i (Fin.take i i.isLt.le r)
        let v : Fin (ℓ + 1) → R := Fin.cons c fun i => (g i).eval (r i)
        (∀ i, (g i).natDegree ≤ D ∧ (g i).eval 0 + (g i).eval 1 = v i.castSucc) ∧
          v (Fin.last ℓ) = eval r Q} ≤ ℓ * D * #S ^ (ℓ - 1)

theorem sumcheckCount : SumcheckCount.{u} := by
  intro R _ S ℓ D Q c P hS hdeg hc
  classical
  refine le_trans (card_le_card fun r hr => ?_) (sumcheck_count (P := P) hS hdeg hc)
  rw [mem_filter] at hr ⊢
  exact hr

open Classical in
/-- D.4's `(α, δ)` step on fixed rows, counted. Let `C` be a sampling set, `n ≤ 2^t` and let some
row `v_{i₀}` be nonzero. Then at most `(n − 1 + t)|C|` of the `|C|²` pairs `(δ, α)` satisfy
`∑_i pow_i(β + α δ⃗) v_i = 0`, with `δ⃗_ℓ = δ^{2^ℓ}`: degree `n − 1` in `δ`, `t` in `α`. -/
def SeedCount : Prop :=
  ∀ (R : Type u) [CommRing R] (C : Finset R) (n t : ℕ),
    (∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) → n ≤ 2 ^ t →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    ∀ (β : Fin t → R) (v : Fin n → R), (∃ i, v i ≠ 0) →
      #{p ∈ C ×ˢ C | ∑ i : Fin n, pw (fun l => β l + p.2 * p.1 ^ 2 ^ (l : ℕ)) i * v i = 0} ≤
        (n - 1 + t) * #C

theorem seedCount : SeedCount.{u} := by
  intro R _ C n t hC hn pw β v ⟨i₀, hv⟩
  classical
  refine le_trans (card_le_card fun p hp => ?_) (card_seed_zeros_le hC hn β hv)
  rw [mem_filter] at hp ⊢
  exact hp

open Classical in
/-- The accumulator's `α` step on a fixed opening, counted. If the values `a_i = g_i(ω)` violate
`∑_i pow_i(β) a_i = e`, then at every `δ` and for every `F_1, …, F_t`, at most `t` values
`α ∈ C` satisfy `∑_i pow_i(β + α δ⃗) a_i = e + ∑_{i=1}^t F_i α^i`. -/
def AccCount : Prop :=
  ∀ (R : Type u) [CommRing R] (C : Finset R) (σ : Type u) (n t : ℕ),
    (∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    ∀ (β : Fin t → R) (g : Fin n → MvPolynomial σ R) (ω : σ → R) (e : R),
      ∑ i : Fin n, pw β i * eval ω (g i) ≠ e → ∀ (δ : R) (F : Fin t → R),
        #{α ∈ C | ∑ i : Fin n, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * eval ω (g i) =
          e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1)} ≤ t

theorem accCount : AccCount.{u} := by
  intro R _ C σ n t hC pw β g ω e he δ F
  classical
  refine le_trans (card_le_card fun α hα => ?_) (card_acc_zeros_le hC β g ω he δ F)
  rw [mem_filter] at hα ⊢
  exact hα

/-! ## The binding break's MSIS instance -/

/-- The binding route's MSIS bound at v1: comparing accepted outputs gives
`6Tγ = 6 · 128 · 8192 = 6291456` at the largest accumulator bound of a run of `64` folds,
between `2^{22}` and `2^{23}`. It is below the fold's `8Tγ = 8388608` (`StepSound`'s
`2(k + 1)(2T)^k γ` at `k = 1`) and below the run's chain bound `16777216`. Its instance is the
fold's key, `κ = 17`, `m = 2^19`, `N = 64`, `q = 2^64 − 59`, with that bound. At the deferred
boot's profile (`Params.v1Boot`, DR-004) the bound is `6 · 128 · 92207 = 70814976`. -/
def V1BindMSIS : Prop :=
  Params.v1.bindMSIS = 6291456 ∧ 2 ^ 22 < Params.v1.bindMSIS ∧ Params.v1.bindMSIS < 2 ^ 23 ∧
    Params.v1.foldMSIS = 8 * Params.v1.T * Params.v1.foldOut ∧
    Params.v1.bindMSIS < Params.v1.foldMSIS ∧ Params.v1.bindMSIS < Params.v1.chainMSIS ∧
    Params.v1.bindMSISInstance = ⟨17, 2 ^ 19, 64, 2 ^ 64 - 59, 6291456⟩ ∧
    Params.v1.bindMSISInstance = { Params.v1.msis .fold with β := Params.v1.bindMSIS } ∧
    Params.v1Boot.bindMSIS = 70814976

theorem v1BindMSIS : V1BindMSIS := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := Params.v1_bindMSIS
  rw [Params.v1Modulus_eq] at h7
  exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, Params.v1Boot_bindMSIS.1⟩

/-! ## The expected-time extractor

The probabilistic step is modelled by its coins, uniform over finite sets: a probability is a count
divided by the number of coins, an expected number of prover calls a sum of costs divided by it.
These targets name the library's model of the extractor (`Proofs.Security.Oracle.Collision`,
`Proofs.Folding.Merged.Extractor`): `gameCoins`, `gameCost`, `GameWins`, `gameSecond`, `extractCost`,
`ExtractWins`, with `CollisionGameModel` pinning the collision game to explicit formulas. ACK21
Lemma 4's bound of `2` on the collision game's expected number of queries is proved
(`CollisionGameQueries`), so these targets take no named assumption. -/

open Classical in
/-- The collision game's model: its coins are a first entry `(τ, c₁) ∈ T × C` and an order of the
columns, a bijection `σ : Fin |C| → C`; it wins when `(τ, c₁)` is a `1` and so is `(τ, σ_j)` for
some `σ_j ≠ c₁`; and it queries the first entry and, if that is a `1`, the columns `σ_i ≠ c₁` up to
and including the first `1`. -/
def CollisionGameModel : Prop :=
  ∀ (α β : Type u) [DecidableEq β] (T : Finset α) (C : Finset β) (H : α → β → Prop)
    [DecidableRel H],
    gameCoins T C = T ×ˢ C ×ˢ {σ ∈ piFinset (fun _ : Fin #C => C) | Function.Injective σ} ∧
      (∀ ω : α × β × (Fin #C → β), GameWins H ω ↔
        H ω.1 ω.2.1 ∧ ∃ j, ω.2.2 j ≠ ω.2.1 ∧ H ω.1 (ω.2.2 j)) ∧
      ∀ ω : α × β × (Fin #C → β), gameCost H ω = 1 + if H ω.1 ω.2.1 then
        #{i : Fin #C | ω.2.2 i ≠ ω.2.1 ∧ ∀ j < i, ω.2.2 j = ω.2.1 ∨ ¬ H ω.1 (ω.2.2 j)} else 0

theorem collisionGameModel : CollisionGameModel.{u} :=
  fun _ _ _ _ _ _ _ => ⟨rfl, fun _ => Iff.rfl, fun _ => rfl⟩

/-- ACK21 Lemma 4, proved: the collision game's queries sum to at most twice its number of coins,
so it makes an expected number of at most `2` queries. -/
def CollisionGameQueries : Prop :=
  ∀ (α β : Type u) [DecidableEq β] (T : Finset α) (C : Finset β) (H : α → β → Prop)
    [DecidableRel H], ∑ ω ∈ gameCoins T C, gameCost H ω ≤ 2 * #(gameCoins T C)

theorem collisionGameQueries : CollisionGameQueries.{u} :=
  fun _ _ _ T C H _ => sum_gameCost_le H T C

open Classical in
/-- The second part of ACK21 Lemma 4: with `K` column orders and `#ones` the `1`-entries of `H`,
the game wins on at most `#ones · K` and at least `(#ones − |T|) K` of its `|T||C|K` coins, so with
probability between `ε − 1/|C|` and `ε`. On a win its second column `c₂` lies in `C`, differs from
`c₁` and is a `1` of row `τ`. -/
def CollisionGameWins : Prop :=
  ∀ (α β : Type u) [DecidableEq β] (T : Finset α) (C : Finset β) (H : α → β → Prop)
    [DecidableRel H],
    #(gameCoins T C) = #T * #C * #(colOrders C) ∧ 0 < #(colOrders C) ∧
      #{ω ∈ gameCoins T C | GameWins H ω} ≤ #{p ∈ T ×ˢ C | H p.1 p.2} * #(colOrders C) ∧
      #{p ∈ T ×ˢ C | H p.1 p.2} * #(colOrders C) ≤
        #{ω ∈ gameCoins T C | GameWins H ω} + #T * #(colOrders C) ∧
      ∀ ω ∈ gameCoins T C, GameWins H ω →
        gameSecond H ω ∈ C ∧ gameSecond H ω ≠ ω.2.1 ∧ H ω.1 (gameSecond H ω)

theorem collisionGameWins : CollisionGameWins.{u} := by
  intro α β _ T C H _
  classical
  refine ⟨card_gameCoins T C, card_pos.mpr (colOrders_nonempty C), ?_, ?_,
    fun ω hω hw => gameSecond_spec H hω hw⟩
  · refine le_trans (card_le_card fun ω hω => ?_) (card_gameWins_le H T C)
    rw [mem_filter] at hω ⊢
    exact hω
  · refine (card_gameWins_ge H T C).trans (Nat.add_le_add_right (card_le_card fun ω hω => ?_) _)
    rw [mem_filter] at hω ⊢
    exact hω

open Classical in
/-- The capped search: among the `|X|^M` sample tuples, all `M` samples miss `B` on
`|X ∖ B|^M` (`(1 − Δ)^M` with `Δ = |B|/|X|`), and the number of samples queried, up to the first
hit, sums to at most `M |X|^M` and to at most `|X|^{M+1}/|B|`. -/
def SearchBounds : Prop :=
  ∀ (γ : Type u) (B : γ → Prop) [DecidablePred B] (X : Finset γ) (M : ℕ),
    #{xs ∈ piFinset (fun _ : Fin M => X) | ∀ i, ¬ B (xs i)} = #{x ∈ X | ¬ B x} ^ M ∧
      ∑ xs ∈ piFinset (fun _ : Fin M => X), #{i : Fin M | ∀ j < i, ¬ B (xs j)} ≤ M * #X ^ M ∧
      #{x ∈ X | B x} * ∑ xs ∈ piFinset (fun _ : Fin M => X), #{i : Fin M | ∀ j < i, ¬ B (xs j)} ≤
        #X ^ (M + 1)

theorem searchBounds : SearchBounds.{u} := by
  intro γ B _ X M
  classical
  refine ⟨?_, sum_searchCost_le B X M, mul_sum_searchCost_le B X M⟩
  rw [← card_search_miss B X M]

/-! ## The extractor's arithmetic at v1 (DR-015 section 6, DR-027 section 8) -/

/-- The extractor's arithmetic for v1's step, with the cap `M = 121 · 2^{121}`: the
threshold `τ_U = U/q² + 23/5^64 + 2^{−121}` for a front end of `U` units is below `3/2^{121}` and
`2 + τ_U M` below `365` for `U ≤ 255`. v1's step on the lane cube spends `236` units
(`V1LaneBindArithmetic`). -/
def V1BindArithmetic : Prop :=
  let q2 : ℚ := ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2
  Params.v1BindCap = 121 * 2 ^ 121 ∧
    (∀ U : ℕ, Params.v1BindThreshold U = U / q2 + 23 / 5 ^ 64 + 1 / 2 ^ 121) ∧
    (∀ U : ℕ, U ≤ 255 → Params.v1BindThreshold U < 3 / 2 ^ 121 ∧
      2 + Params.v1BindThreshold U * Params.v1BindCap < 365)

theorem v1BindArithmetic : V1BindArithmetic := by
  refine ⟨rfl, fun U => ?_, fun U hU => ⟨(v1_bindThreshold_le hU).2.2.1,
    (v1_bindThreshold_le hU).2.2.2⟩⟩
  rw [v1BindThreshold, v1_bindStepError, v1Modulus_eq]

/-- A solution of MSIS on the first `n` columns of a key, padded with zeros, is a solution on the
whole key, at the same rank, ring and bound: `V1LaneBindKnowledge`'s alternative on a narrower
key gives one at v1's instance. -/
def MSISPadWidth : Prop :=
  ∀ (R : Type) [CommRing R] (N : Math.NormModel R) (κ n m β : ℕ) (h : n ≤ m)
    (A : Matrix (Fin κ) (Fin m) R) (v : Fin n → R),
    IsMSISSolution N (A.submatrix id (Fin.castLE h)) β v →
      IsMSISSolution N A β (fun j => if hj : j.val < n then v ⟨j.val, hj⟩ else 0)

theorem mSISPadWidth : MSISPadWidth :=
  fun _ _ N _ _ _ _ h _ _ hv => isMSISSolution_padZero N h hv

/-! ## Axiom audit: targets and every exported library theorem -/

#audit_axioms ProtogaLattice.Tests.Binding.sumcheckCount
#audit_axioms ProtogaLattice.Tests.Binding.seedCount
#audit_axioms ProtogaLattice.Tests.Binding.accCount
#audit_axioms ProtogaLattice.Tests.Binding.v1BindMSIS
#audit_axioms ProtogaLattice.Tests.Binding.mSISPadWidth
#audit_axioms ProtogaLattice.Tests.Binding.collisionGameModel
#audit_axioms ProtogaLattice.Tests.Binding.collisionGameQueries
#audit_axioms ProtogaLattice.Tests.Binding.collisionGameWins
#audit_axioms ProtogaLattice.Tests.Binding.searchBounds
#audit_axioms ProtogaLattice.Tests.Binding.v1BindArithmetic
#audit_axioms ProtogaLattice.Relations.isMSISSolution_padZero

#audit_axioms ProtogaLattice.RoK.card_filter_product
#audit_axioms ProtogaLattice.RoK.card_filter_piFinset_succ
#audit_axioms ProtogaLattice.RoK.sum_le_card_filter_mul_add
#audit_axioms ProtogaLattice.RoK.mul_mul_pow_pred
#audit_axioms ProtogaLattice.RoK.sumcheckPasses_cons
#audit_axioms ProtogaLattice.RoK.sumcheck_count

#audit_axioms ProtogaLattice.Protocols.sampling_field
#audit_axioms ProtogaLattice.Protocols.card_batch_zeros_le
#audit_axioms ProtogaLattice.Protocols.card_zeroCheck_zeros_le

#audit_axioms ProtogaLattice.Protocols.sampling_image_C
#audit_axioms ProtogaLattice.Protocols.card_seed_zeros_le
#audit_axioms ProtogaLattice.Protocols.card_acc_zeros_le
#audit_axioms ProtogaLattice.Protocols.update_fin_one
#audit_axioms ProtogaLattice.Protocols.update_const_fin_one
#audit_axioms ProtogaLattice.Protocols.rewindCollision_one
#audit_axioms ProtogaLattice.Protocols.vecNorm_rewindCollision_one_le
#audit_axioms ProtogaLattice.Protocols.rewindCollision_one_spec
#audit_axioms ProtogaLattice.Protocols.rewindExtract_one_of_collision
#audit_axioms ProtogaLattice.Protocols.vecNorm_gap_smul_sub_le

#audit_axioms ProtogaLattice.RoK.card_gameCoins
#audit_axioms ProtogaLattice.RoK.colOrders_nonempty
#audit_axioms ProtogaLattice.RoK.exists_eq_of_mem_colOrders
#audit_axioms ProtogaLattice.RoK.gameSecond_spec
#audit_axioms ProtogaLattice.RoK.existsUnique_firstIn
#audit_axioms ProtogaLattice.RoK.sum_card_firstIn
#audit_axioms ProtogaLattice.RoK.firstIn_swap
#audit_axioms ProtogaLattice.RoK.card_mul_card_firstIn
#audit_axioms ProtogaLattice.RoK.card_gameQueries_eq
#audit_axioms ProtogaLattice.RoK.sum_gameCost_le
#audit_axioms ProtogaLattice.RoK.card_gameWins_le
#audit_axioms ProtogaLattice.RoK.card_gameWins_ge
#audit_axioms ProtogaLattice.RoK.card_miss_before
#audit_axioms ProtogaLattice.RoK.card_search_miss
#audit_axioms ProtogaLattice.RoK.sum_searchCost_le
#audit_axioms ProtogaLattice.RoK.geom_telescope
#audit_axioms ProtogaLattice.RoK.mul_sum_searchCost_le
#audit_axioms ProtogaLattice.RoK.card_extractWins_ge
#audit_axioms ProtogaLattice.RoK.sum_extractCost_le
#audit_axioms ProtogaLattice.RoK.mul_sum_extractCost_le

-- Proofs.Folding.Merged.Extractor
#audit_axioms ProtogaLattice.Protocols.card_stepTuples
#audit_axioms ProtogaLattice.Protocols.card_filter_stepTuples_le
#audit_axioms ProtogaLattice.Protocols.exists_pair_of_card_lt
#audit_axioms ProtogaLattice.Protocols.bindCount_div
#audit_axioms ProtogaLattice.Protocols.bindCollision_eq_zero_iff
#audit_axioms ProtogaLattice.Protocols.card_ones_eq
#audit_axioms ProtogaLattice.Protocols.aff_collision_spec
#audit_axioms ProtogaLattice.Protocols.mulVec_affExtract
#audit_axioms ProtogaLattice.Protocols.aff_bind_extract
#audit_axioms ProtogaLattice.Protocols.aff_bind_extractor
#audit_axioms ProtogaLattice.Protocols.aff_bind_extractor_frac
#audit_axioms ProtogaLattice.Protocols.aff_bind_extractor_any
-- Proofs.Folding.Merged.Fold
#audit_axioms ProtogaLattice.Protocols.count_inexact
-- Proofs.Folding.Stack.Count
#audit_axioms ProtogaLattice.Protocols.card_stackPaths
#audit_axioms ProtogaLattice.Protocols.stack_count
-- Proofs.Folding.Stack.Bind
#audit_axioms ProtogaLattice.Protocols.stack_bindError_eq
#audit_axioms ProtogaLattice.Protocols.stack_count_inexact
#audit_axioms ProtogaLattice.Protocols.stack_step_bind_count
#audit_axioms ProtogaLattice.Protocols.stack_bind_extractor
-- Spec.Parameters.Binding
#audit_axioms ProtogaLattice.Params.v1_bindMSIS
#audit_axioms ProtogaLattice.Params.v1Boot_bindMSIS
#audit_axioms ProtogaLattice.Params.one_sub_pow_mul_le
#audit_axioms ProtogaLattice.Params.v1_bindCap_miss
#audit_axioms ProtogaLattice.Params.bindCost_large
#audit_axioms ProtogaLattice.Params.v1_bindStepError
#audit_axioms ProtogaLattice.Params.v1_bindThreshold_le
#audit_axioms ProtogaLattice.Params.bind_success_of

end ProtogaLattice.Tests.Binding
