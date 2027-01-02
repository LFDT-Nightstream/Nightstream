import ProtogaLattice.Proofs.Compression.Game.NamedRestoration
import ProtogaLattice.Proofs.Compression.Game.ExtraDraws
import ProtogaLattice.Proofs.Transcript.Duplex.PermOracle
import ProtogaLattice.Proofs.Security.Oracle.Trace

/-!
# The value of the provers with positions that query the permutation

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`restoreValue` (`Proofs.Compression.Game.ExtraDraws`) is the best probability of a strategy of
the state-restoration experiment of a game. Its strategies ask no oracle, so an event that reads
a permutation's queries is outside it. Here the provers are those with positions and an oracle
(`Restorer`, `Proofs.Compression.Game.NamedRestoration`), the oracle is a uniform permutation
queried forwards and backwards, and the event reads the pairs that the queries revealed, the
prover's output and the game's result on the named path.

* `agreeing hr`, `restorerScore E hr log X`: the permutations that agree with the pairs `hr`,
  and the probability, over a uniform one of them and the coins, that the prover `X` from the
  log `log` has the event `E` of the pairs known after its queries, its output and the game's
  result.
* `jointValue E nq nr hr log`: the supremum of the score over the provers of at most `nq`
  queries and `nr` restorations.
* `jointValue_nonneg`, `jointValue_le_one`, `jointValue_mono`, `jointValue_congr`: the first
  facts.
* `expect_jointValue_draw_le`: **one restoration** at a draw of the game averages the value over
  its coin.
* `expect_jointValue_query_le`: **one fresh query** averages the value over a uniform answer:
  the permutation's answer is uniform among the states that the pairs leave, and each of them
  has at most a `1/|S|` share more than a uniform state has.
* `one_le_jointValue`: the value is one when the log counts a path whose result has the event
  with some output.
* `jointValue_le_of_forall`: a bound for every prover bounds the value.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {S α Out : Type} [Fintype S] [DecidableEq S] {g : Game α}

/-- The permutations that agree with the pairs `hr`. -/
def agreeing (hr : List (S × S)) : Finset (Perm S) := univ.filter fun σ => Agrees σ hr

/-- The probability, over a uniform permutation that agrees with `hr` and the coins, that the
prover `X` from the log `log` has the event `E` of the pairs known after its queries, its output
and the game's result on its path. -/
noncomputable def restorerScore (E : List (S × S) → Out → Option α → Prop) (hr : List (S × S))
    (log : Log α) (X : Restorer (PermQuery S) S g Out) : ℝ :=
  𝔼 σ ∈ agreeing hr, Interaction.prob (PermQuery.answer σ) (X.erase log) fun tr y => E (known hr tr) y.1 y.2

/-- **The value of the provers with positions**: the supremum, over the provers of at most `nq`
queries and `nr` restorations, of the probability of the event `E` from the pairs `hr` and the
log `log`. -/
noncomputable def jointValue (g : Game α) (E : List (S × S) → Out → Option α → Prop)
    (nq nr : ℕ) (hr : List (S × S)) (log : Log α) : ℝ :=
  ⨆ X : {X : Restorer (PermQuery S) S g Out // X.AtMost nr ∧ X.Asks nq},
    restorerScore E hr log X.1

theorem Restorer.AtMost.mono {T F : Type} {X : Restorer T F g Out} {n m : ℕ}
    (atMost : X.AtMost n) (le : n ≤ m) : X.AtMost m := by
  induction atMost generalizing m with
  | query h ih => exact .query fun u => ih u le
  | restore h ih =>
      obtain ⟨m, rfl⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by omega⟩
      exact .restore fun c => ih c (by omega)
  | name p a n => exact .name p a m

section Facts

variable (E : List (S × S) → Out → Option α → Prop)

theorem restorerScore_nonneg (hr : List (S × S)) (log : Log α)
    (X : Restorer (PermQuery S) S g Out) : 0 ≤ restorerScore E hr log X :=
  expect_nonneg fun _ _ => Interaction.prob_nonneg _ _ _

theorem restorerScore_le_one (hr : List (S × S)) (log : Log α)
    (X : Restorer (PermQuery S) S g Out) : restorerScore E hr log X ≤ 1 := by
  by_cases some : (agreeing hr).Nonempty
  · exact expect_le some fun _ _ => Interaction.prob_le_one _ _ _
  · rw [not_nonempty_iff_eq_empty] at some
    simp [restorerScore, some]

theorem bddAbove_restorerScore (nq nr : ℕ) (hr : List (S × S)) (log : Log α) :
    BddAbove (Set.range fun X : {X : Restorer (PermQuery S) S g Out // X.AtMost nr ∧ X.Asks nq} =>
      restorerScore E hr log X.1) :=
  ⟨1, by rintro _ ⟨X, rfl⟩; exact restorerScore_le_one E hr log X.1⟩

theorem jointValue_nonneg (nq nr : ℕ) (hr : List (S × S)) (log : Log α) :
    0 ≤ jointValue g E nq nr hr log :=
  Real.iSup_nonneg fun X => restorerScore_nonneg E hr log X.1

theorem jointValue_le_one (nq nr : ℕ) (hr : List (S × S)) (log : Log α) :
    jointValue g E nq nr hr log ≤ 1 :=
  Real.iSup_le (fun X => restorerScore_le_one E hr log X.1) zero_le_one

theorem restorerScore_le_jointValue {nq nr : ℕ} (hr : List (S × S)) (log : Log α)
    {X : Restorer (PermQuery S) S g Out} (atMost : X.AtMost nr) (asks : X.Asks nq) :
    restorerScore E hr log X ≤ jointValue g E nq nr hr log :=
  le_ciSup (bddAbove_restorerScore E nq nr hr log)
    (⟨X, atMost, asks⟩ : {X : Restorer (PermQuery S) S g Out // X.AtMost nr ∧ X.Asks nq})

/-- **A bound for every prover bounds the value.** -/
theorem jointValue_le_of_forall {nq nr : ℕ} {hr : List (S × S)} {log : Log α} {δ : ℝ}
    (nonneg : 0 ≤ δ)
    (each : ∀ X : Restorer (PermQuery S) S g Out, X.AtMost nr → X.Asks nq →
      restorerScore E hr log X ≤ δ) :
    jointValue g E nq nr hr log ≤ δ :=
  Real.iSup_le (fun X => each X.1 X.2.1 X.2.2) nonneg

/-- More queries and more restorations do not lower the value. -/
theorem jointValue_mono {nq nq' nr nr' : ℕ} (hq : nq ≤ nq') (hn : nr ≤ nr')
    (hr : List (S × S)) (log : Log α) :
    jointValue g E nq nr hr log ≤ jointValue g E nq' nr' hr log :=
  Real.iSup_le (fun X => restorerScore_le_jointValue E hr log (X.2.1.mono hn) (X.2.2.mono hq))
    (jointValue_nonneg E nq' nr' hr log)

theorem mem_drawn_log {n : Game α} (c : n.Drawn) {log log' : Log α}
    (same : ∀ e, e ∈ log ↔ e ∈ log') (e : Game α × Game α) :
    e ∈ Drawn.log n c log ↔ e ∈ Drawn.log n c log' := by
  cases n with
  | pure b => exact same e
  | draw C bad next =>
      simp only [Drawn.log, List.mem_cons, same e]
  | recv M next => exact same e

/-- The experiment of a prover reads the entries of the log and not their order. -/
theorem prob_erase_congr {T F : Type} (O : T → F) (X : Restorer T F g Out) :
    ∀ {log log' : Log α} (_ : ∀ e, e ∈ log ↔ e ∈ log')
      (W : List (T × F) → Out × Option α → Prop),
      Interaction.prob O (X.erase log) W = Interaction.prob O (X.erase log') W := by
  induction X with
  | query t k ih => exact fun same W => ih (O t) same _
  | restore p next ih =>
      intro log log' same W
      exact le_antisymm
        (Drawn.prob_into_le O _ fun c => (ih c (mem_drawn_log c same) W).le)
        (Drawn.prob_into_le O _ fun c => (ih c (mem_drawn_log c same) W).ge)
  | name p a =>
      intro log log' same W
      simp only [Restorer.erase, walk_congr same g p]

/-- The value depends on the entries of the log and not on their order. -/
theorem jointValue_congr (nq nr : ℕ) (hr : List (S × S)) {log log' : Log α}
    (same : ∀ e, e ∈ log ↔ e ∈ log') :
    jointValue g E nq nr hr log = jointValue g E nq nr hr log' := by
  unfold jointValue
  refine congrArg iSup (funext fun X => ?_)
  exact expect_congr rfl fun σ _ => prob_erase_congr (PermQuery.answer σ) X.1 same _

variable [Nonempty Out]

omit [Fintype S] [DecidableEq S] in
theorem nonempty_restorer_within (nq nr : ℕ) :
    Nonempty {X : Restorer (PermQuery S) S g Out // X.AtMost nr ∧ X.Asks nq} :=
  ⟨⟨.name (Pos.leaf g) (Classical.arbitrary Out), .name _ _ _, .name _ _ _⟩⟩

/-- Some prover within the bounds has a score within `ε` of the value. -/
theorem exists_near_jointValue (nq nr : ℕ) (hr : List (S × S)) (log : Log α) {ε : ℝ}
    (pos : 0 < ε) :
    ∃ X : Restorer (PermQuery S) S g Out, X.AtMost nr ∧ X.Asks nq ∧
      jointValue g E nq nr hr log - ε ≤ restorerScore E hr log X := by
  have := nonempty_restorer_within (g := g) (S := S) (Out := Out) nq nr
  obtain ⟨X, near⟩ := exists_lt_of_lt_ciSup
    (show jointValue g E nq nr hr log - ε < jointValue g E nq nr hr log by linarith)
  exact ⟨X.1, X.2.1, X.2.2, near.le⟩

/-- **One restoration at a draw averages the value over its coin.** -/
theorem expect_jointValue_draw_le (nq nr : ℕ) (hr : List (S × S)) (log : Log α) {C : Type}
    [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game α} {p : Pos g}
    (node : Pos.node g p = .draw C bad next) :
    𝔼 c, jointValue g E nq nr hr ((Game.draw C bad next, next c) :: log) ≤
      jointValue g E nq (nr + 1) hr log := by
  refine le_of_forall_pos_le_add fun ε pos => ?_
  choose X atMost asks near using fun c =>
    exists_near_jointValue (g := g) E nq nr hr ((Game.draw C bad next, next c) :: log) pos
  let after : (Game.draw C bad next).Drawn → Restorer (PermQuery S) S g Out := X
  have score : restorerScore E hr log (Restorer.restoreAs p _ node after) =
      𝔼 c, restorerScore E hr ((Game.draw C bad next, next c) :: log) (X c) := by
    simp only [restorerScore, Restorer.erase_restoreAs]
    exact expect_comm _ _ _
  have within := restorerScore_le_jointValue E hr log (nq := nq) (nr := nr + 1)
    (X := Restorer.restoreAs p _ node after) (.restore fun _ => atMost _)
    (Restorer.asks_restoreAs p _ node asks)
  rw [score] at within
  have each : 𝔼 c, (jointValue g E nq nr hr ((Game.draw C bad next, next c) :: log) - ε) ≤
      𝔼 c, restorerScore E hr ((Game.draw C bad next, next c) :: log) (X c) :=
    expect_le_expect fun c _ => near c
  rw [expect_sub_distrib, Fintype.expect_const] at each
  linarith

omit [Nonempty Out] in
/-- The value is one when the log counts a path whose result has the event with some output, among
pairs that some permutation agrees with. -/
theorem one_le_jointValue (nq nr : ℕ) {hr : List (S × S)} {log : Log α} {p : Pos g} {out : Out}
    (consistent : ∃ σ : Perm S, Agrees σ hr) (holds : E hr out (walk log g p)) :
    1 ≤ jointValue g E nq nr hr log := by
  classical
  obtain ⟨σ₀, hσ₀⟩ := consistent
  have some : (agreeing hr).Nonempty := ⟨σ₀, by simp [agreeing, hσ₀]⟩
  refine le_of_eq_of_le ?_ (restorerScore_le_jointValue E hr log (X := .name p out)
    (.name p out nr) (.name p out nq))
  have one : ∀ σ : Perm S, Interaction.prob (PermQuery.answer σ)
      ((Restorer.name p out : Restorer (PermQuery S) S g Out).erase log)
      (fun tr y => E (known hr tr) y.1 y.2) = 1 := by
    intro σ
    simp only [Restorer.erase, Interaction.prob]
    exact ite_eq_left (by simpa [known] using holds)
  simp only [restorerScore, one]
  exact (expect_const some (1 : ℝ)).symm

end Facts

section Query

variable (E : List (S × S) → Out → Option α → Prop) [Nonempty Out]

theorem agreeing_reveal (hr : List (S × S)) (t : PermQuery S) (u : S) :
    agreeing (reveal t u :: hr) = (agreeing hr).filter fun σ => PermQuery.answer σ t = u := by
  ext σ
  simp [agreeing, agrees_reveal_cons]

/-- The pairs with one more leave at least a `1/|S|` share of the permutations, when they leave
any. -/
theorem card_agreeing_le_mul {hr : List (S × S)} {t : PermQuery S} (fresh : ¬ Known hr t)
    {u : S} (some : (agreeing (reveal t u :: hr)).Nonempty) :
    #(agreeing hr) ≤ Fintype.card S * #(agreeing (reveal t u :: hr)) := by
  obtain ⟨τ, hτ⟩ := some
  have hτ' : Agrees τ (reveal t u :: hr) := by simpa [agreeing] using hτ
  have room : #(dom hr) + 1 ≤ Fintype.card S := by
    rw [← card_dom_reveal_of_fresh fresh hτ']
    exact card_le_univ _
  show #{σ : Perm S | Agrees σ hr} ≤ Fintype.card S * #{σ : Perm S | Agrees σ (reveal t u :: hr)}
  rw [card_agrees hτ', card_agrees (agrees_cons.mp hτ').2, card_dom_reveal_of_fresh fresh hτ',
    show Fintype.card S - #(dom hr) = (Fintype.card S - (#(dom hr) + 1)) + 1 by omega,
    Nat.factorial_succ]
  exact Nat.mul_le_mul_right _ (by omega)

/-- **One fresh query averages the value over a uniform answer.** -/
theorem expect_jointValue_query_le [Nonempty S] (nq nr : ℕ) {hr : List (S × S)} (log : Log α)
    {t : PermQuery S} (fresh : ¬ Known hr t) :
    𝔼 u, jointValue g E nq nr (reveal t u :: hr) log ≤ jointValue g E (nq + 1) nr hr log := by
  refine le_of_forall_pos_le_add fun ε pos => ?_
  choose X atMost asks near using fun u =>
    exists_near_jointValue (g := g) E nq nr (reveal t u :: hr) log pos
  have within := restorerScore_le_jointValue E hr log (nq := nq + 1) (nr := nr)
    (X := .query t X) (.query atMost) (.query asks)
  refine le_trans ?_ (add_le_add_left within ε)
  set M : ℝ := (Fintype.card S : ℝ) with hM
  have Mpos : 0 < M := by
    rw [hM]
    exact_mod_cast Fintype.card_pos
  have total : 0 ≤ (#(agreeing hr) : ℝ) := Nat.cast_nonneg _
  let G : S → Perm S → ℝ := fun u σ =>
    Interaction.prob (PermQuery.answer σ) ((X u).erase log) fun tr y => E (known (reveal t u :: hr) tr) y.1 y.2
  have unfold : restorerScore E hr log (.query t X) =
      (∑ u, ∑ σ ∈ agreeing (reveal t u :: hr), G u σ) / #(agreeing hr) := by
    rw [restorerScore, expect_eq_sum_div_card]
    congr 1
    rw [← sum_fiberwise (agreeing hr) (fun σ => PermQuery.answer σ t)]
    refine sum_congr rfl fun u _ => ?_
    rw [agreeing_reveal]
    refine sum_congr rfl fun σ hσ => ?_
    obtain rfl := (mem_filter.mp hσ).2
    rfl
  have term : ∀ u, (#(agreeing hr) : ℝ) / M *
        (jointValue g E nq nr (reveal t u :: hr) log - ε) ≤
      ∑ σ ∈ agreeing (reveal t u :: hr), G u σ := by
    intro u
    have scoreEq : restorerScore E (reveal t u :: hr) log (X u) =
        (∑ σ ∈ agreeing (reveal t u :: hr), G u σ) / #(agreeing (reveal t u :: hr)) :=
      expect_eq_sum_div_card _ _
    have sumNonneg : 0 ≤ ∑ σ ∈ agreeing (reveal t u :: hr), G u σ :=
      sum_nonneg fun σ _ => Interaction.prob_nonneg _ _ _
    by_cases some : (agreeing (reveal t u :: hr)).Nonempty
    · have cardPos : (0 : ℝ) < #(agreeing (reveal t u :: hr)) := by
        exact_mod_cast card_pos.mpr some
      have count : (#(agreeing hr) : ℝ) ≤ M * #(agreeing (reveal t u :: hr)) := by
        rw [hM]
        exact_mod_cast card_agreeing_le_mul fresh some
      have lower := near u
      rw [scoreEq, le_div_iff₀ cardPos] at lower
      by_cases sign : 0 ≤ jointValue g E nq nr (reveal t u :: hr) log - ε
      · calc (#(agreeing hr) : ℝ) / M * (jointValue g E nq nr (reveal t u :: hr) log - ε)
            ≤ M * #(agreeing (reveal t u :: hr)) / M *
                (jointValue g E nq nr (reveal t u :: hr) log - ε) := by gcongr
          _ = (jointValue g E nq nr (reveal t u :: hr) log - ε) *
                #(agreeing (reveal t u :: hr)) := by field_simp
          _ ≤ _ := lower
      · exact (mul_nonpos_of_nonneg_of_nonpos (div_nonneg total Mpos.le)
          (le_of_not_ge sign)).trans sumNonneg
    · rw [not_nonempty_iff_eq_empty] at some
      have zero : jointValue g E nq nr (reveal t u :: hr) log = 0 := by
        refine le_antisymm (Real.iSup_le (fun Y => ?_) le_rfl) (jointValue_nonneg E _ _ _ _)
        simp [restorerScore, some]
      rw [zero, some, sum_empty]
      exact mul_nonpos_of_nonneg_of_nonpos (div_nonneg total Mpos.le) (by linarith)
  by_cases none : #(agreeing hr) = 0
  · have empty : ∀ u, jointValue g E nq nr (reveal t u :: hr) log = 0 := by
      intro u
      have sub : agreeing (reveal t u :: hr) = ∅ := by
        rw [agreeing_reveal, card_eq_zero.mp none, filter_empty]
      refine le_antisymm (Real.iSup_le (fun Y => ?_) le_rfl) (jointValue_nonneg E _ _ _ _)
      simp [restorerScore, sub]
    simp only [empty, Fintype.expect_const]
    exact add_nonneg (restorerScore_nonneg E hr log _) pos.le
  · have cardPos : (0 : ℝ) < #(agreeing hr) := by
      exact_mod_cast Nat.pos_of_ne_zero none
    rw [unfold, ← sub_le_iff_le_add, le_div_iff₀ cardPos]
    calc (𝔼 u, jointValue g E nq nr (reveal t u :: hr) log - ε) * #(agreeing hr)
        = ∑ u, (#(agreeing hr) : ℝ) / M *
            (jointValue g E nq nr (reveal t u :: hr) log - ε) := by
          rw [Fintype.expect_eq_sum_div_card, ← hM, ← mul_sum, sum_sub_distrib, sum_const,
            card_univ, nsmul_eq_mul, ← hM]
          field_simp
      _ ≤ ∑ u, ∑ σ ∈ agreeing (reveal t u :: hr), G u σ := sum_le_sum fun u _ => term u

end Query

end ProtogaLattice.Compression.Game
