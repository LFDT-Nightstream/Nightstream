import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.JointSound
import ProtogaLattice.Proofs.Compression.Game.CoinRestorer

/-!
# The score of a prover with coins, and the mean over the rates it holds back

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The simulator of a compiled verifier (Chiesa and Orrù, ePrint 2025/536, Section 5.4, D2SQuery)
draws a challenge of the game when a squeeze starts and holds back the rates that later
permutation answers give (its list `Cache_p`). This module has what the analysis of such a
prover reads.

* `coinScore E hr log X`: the probability, over a uniform permutation that agrees with the pairs
  `hr` and the coins, that the prover with coins `X` from the log `log` has the event `E`.
  `coinScore_flip`, `coinScore_restoreAs`, `coinScore_name`: the score at a coin, at a
  restoration at a draw and at a final path. `expect_coinScore_query_le`: one fresh query
  averages the score over a uniform answer. `coinScore_congr`: the score reads the entries of
  the log and not their order.
* `hidMean ps k`: the mean of `k` over uniform elements for the rest of each pending draw of
  `ps`, each draw paired with its elements. `takePending`, `hidMean_take`: the elements of one
  pending draw may be averaged first.
* `elogOf log pw`: the log of the experiment: the draws of the public log and the draw of each
  pending draw, which the experiment has answered already.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

section Score

variable {S α Out : Type} [Fintype S] [DecidableEq S] {g : Game α}

/-- The probability, over a uniform permutation that agrees with `hr` and the coins, that the
prover with coins `X` from the log `log` has the event `E` of the pairs known after its queries,
its output and the game's result on its path. -/
noncomputable def coinScore (E : List (S × S) → Out → Option α → Prop) (hr : List (S × S))
    (log : Log α) (X : CoinRestorer (PermQuery S) S g Out) : ℝ :=
  𝔼 σ ∈ agreeing hr,
    Interaction.prob (PermQuery.answer σ) (X.erase log) fun tr y => E (known hr tr) y.1 y.2

variable (E : List (S × S) → Out → Option α → Prop)

theorem coinScore_nonneg (hr : List (S × S)) (log : Log α)
    (X : CoinRestorer (PermQuery S) S g Out) : 0 ≤ coinScore E hr log X :=
  expect_nonneg fun _ _ => Interaction.prob_nonneg _ _ _

theorem coinScore_flip (hr : List (S × S)) (log : Log α) (C : Type) [Fintype C] [Nonempty C]
    (next : C → CoinRestorer (PermQuery S) S g Out) :
    coinScore E hr log (.flip C next) = 𝔼 c, coinScore E hr log (next c) :=
  expect_comm _ _ _

theorem coinScore_restoreAs (hr : List (S × S)) (log : Log α) {C : Type} [Fintype C]
    [Nonempty C] {bad : Finset C} {after : C → Game α} (p : Pos g)
    (node : Pos.node g p = .draw C bad after)
    (next : C → CoinRestorer (PermQuery S) S g Out) :
    coinScore E hr log (CoinRestorer.restoreAs p _ node next) =
      𝔼 c, coinScore E hr ((Game.draw C bad after, after c) :: log) (next c) := by
  unfold coinScore
  rw [Finset.expect_comm]
  refine expect_congr rfl fun σ _ => ?_
  have erased := CoinRestorer.erase_restoreAs p _ node next log
  rw [erased]
  rfl

open Classical in
theorem coinScore_name {hr : List (S × S)} (log : Log α) (p : Pos g) (out : Out)
    (consistent : ∃ σ : Perm S, Agrees σ hr) (holds : E hr out (walk log g p)) :
    coinScore E hr log (.name p out) = 1 := by
  obtain ⟨σ₀, hσ₀⟩ := consistent
  have some : (agreeing hr).Nonempty := ⟨σ₀, by simp [agreeing, hσ₀]⟩
  have one : ∀ σ : Perm S, Interaction.prob (PermQuery.answer σ)
      ((CoinRestorer.name p out : CoinRestorer (PermQuery S) S g Out).erase log)
      (fun tr y => E (known hr tr) y.1 y.2) = 1 := by
    intro σ
    simp only [CoinRestorer.erase, Interaction.prob]
    exact ite_eq_left (by simpa [known] using holds)
  simp only [coinScore, one]
  exact expect_const some (1 : ℝ)

/-- The experiment of a prover with coins reads the entries of the log and not their order. -/
theorem CoinRestorer.prob_erase_congr {T F : Type} (O : T → F)
    (X : CoinRestorer T F g Out) :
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
  | flip C next ih =>
      intro log log' same W
      exact expect_congr rfl fun c _ => ih c same W
  | name p a =>
      intro log log' same W
      simp only [CoinRestorer.erase, walk_congr same g p]

theorem coinScore_congr (hr : List (S × S)) {log log' : Log α}
    (same : ∀ e, e ∈ log ↔ e ∈ log') (X : CoinRestorer (PermQuery S) S g Out) :
    coinScore E hr log X = coinScore E hr log' X :=
  expect_congr rfl fun σ _ => CoinRestorer.prob_erase_congr (PermQuery.answer σ) X same _

/-- **One fresh query averages the score over a uniform answer.** -/
theorem expect_coinScore_query_le [Nonempty S] {hr : List (S × S)} (log : Log α)
    {t : PermQuery S} (fresh : ¬ Known hr t) (X : S → CoinRestorer (PermQuery S) S g Out) :
    𝔼 u, coinScore E (reveal t u :: hr) log (X u) ≤ coinScore E hr log (.query t X) := by
  set M : ℝ := (Fintype.card S : ℝ) with hM
  have Mpos : 0 < M := by
    rw [hM]
    exact_mod_cast Fintype.card_pos
  let G : S → Perm S → ℝ := fun u σ =>
    Interaction.prob (PermQuery.answer σ) ((X u).erase log)
      fun tr y => E (known (reveal t u :: hr) tr) y.1 y.2
  have unfold : coinScore E hr log (.query t X) =
      (∑ u, ∑ σ ∈ agreeing (reveal t u :: hr), G u σ) / #(agreeing hr) := by
    rw [coinScore, expect_eq_sum_div_card]
    congr 1
    rw [← sum_fiberwise (agreeing hr) (fun σ => PermQuery.answer σ t)]
    refine sum_congr rfl fun u _ => ?_
    rw [agreeing_reveal]
    refine sum_congr rfl fun σ hσ => ?_
    obtain rfl := (mem_filter.mp hσ).2
    rfl
  have total : 0 ≤ (#(agreeing hr) : ℝ) := Nat.cast_nonneg _
  have term : ∀ u, (#(agreeing hr) : ℝ) / M * coinScore E (reveal t u :: hr) log (X u) ≤
      ∑ σ ∈ agreeing (reveal t u :: hr), G u σ := by
    intro u
    have scoreEq : coinScore E (reveal t u :: hr) log (X u) =
        (∑ σ ∈ agreeing (reveal t u :: hr), G u σ) / #(agreeing (reveal t u :: hr)) :=
      expect_eq_sum_div_card _ _
    by_cases some : (agreeing (reveal t u :: hr)).Nonempty
    · have cardPos : (0 : ℝ) < #(agreeing (reveal t u :: hr)) := by
        exact_mod_cast card_pos.mpr some
      have count : (#(agreeing hr) : ℝ) ≤ M * #(agreeing (reveal t u :: hr)) := by
        rw [hM]
        exact_mod_cast card_agreeing_le_mul fresh some
      have value := coinScore_nonneg E (reveal t u :: hr) log (X u)
      have exact : coinScore E (reveal t u :: hr) log (X u) * #(agreeing (reveal t u :: hr)) =
          ∑ σ ∈ agreeing (reveal t u :: hr), G u σ := by
        rw [scoreEq, div_mul_cancel₀ _ cardPos.ne']
      calc (#(agreeing hr) : ℝ) / M * coinScore E (reveal t u :: hr) log (X u)
          ≤ M * #(agreeing (reveal t u :: hr)) / M *
              coinScore E (reveal t u :: hr) log (X u) := by gcongr
        _ = coinScore E (reveal t u :: hr) log (X u) * #(agreeing (reveal t u :: hr)) := by
            field_simp
        _ = _ := exact
    · rw [not_nonempty_iff_eq_empty] at some
      simp [coinScore, some]
  by_cases none : #(agreeing hr) = 0
  · have empty : ∀ u, coinScore E (reveal t u :: hr) log (X u) = 0 := by
      intro u
      have sub : agreeing (reveal t u :: hr) = ∅ := by
        rw [agreeing_reveal, card_eq_zero.mp none, filter_empty]
      simp [coinScore, sub]
    simp only [empty, Fintype.expect_const]
    exact coinScore_nonneg E hr log _
  · have cardPos : (0 : ℝ) < #(agreeing hr) := by
      exact_mod_cast Nat.pos_of_ne_zero none
    rw [unfold, le_div_iff₀ cardPos]
    calc (𝔼 u, coinScore E (reveal t u :: hr) log (X u)) * #(agreeing hr)
        = ∑ u, (#(agreeing hr) : ℝ) / M * coinScore E (reveal t u :: hr) log (X u) := by
          rw [Fintype.expect_eq_sum_div_card, ← hM, ← mul_sum]
          field_simp
      _ ≤ ∑ u, ∑ σ ∈ agreeing (reveal t u :: hr), G u σ := sum_le_sum fun u _ => term u

end Score

section Hidden

variable {α F : Type} [Fintype F] {r c : ℕ}

/-- The mean of `k` over uniform elements for the rest of each pending draw, each draw paired
with its elements. -/
noncomputable def hidMean :
    (ps : List (PendingDraw α F r c)) → (List (PendingDraw α F r c × List F) → ℝ) → ℝ
  | [], k => k []
  | p :: ps, k => 𝔼 w : Fin p.rem → F, hidMean ps fun pw => k ((p, List.ofFn w) :: pw)

theorem hidMean_mono : ∀ (ps : List (PendingDraw α F r c))
    {k k' : List (PendingDraw α F r c × List F) → ℝ}, (∀ pw, k pw ≤ k' pw) →
    hidMean ps k ≤ hidMean ps k'
  | [], _, _, le => le []
  | _ :: ps, _, _, le => expect_le_expect fun _ _ => hidMean_mono ps fun _ => le _

theorem hidMean_congr (ps : List (PendingDraw α F r c))
    {k k' : List (PendingDraw α F r c × List F) → ℝ} (same : ∀ pw, k pw = k' pw) :
    hidMean ps k = hidMean ps k' :=
  congrArg (hidMean ps) (funext same)

theorem hidMean_const [Nonempty F] : ∀ (ps : List (PendingDraw α F r c)) (a : ℝ),
    hidMean ps (fun _ => a) = a
  | [], _ => rfl
  | _ :: ps, a => by
    simp only [hidMean, hidMean_const ps a]
    exact Fintype.expect_const _

theorem hidMean_expect {ι : Type} [Fintype ι] : ∀ (ps : List (PendingDraw α F r c))
    (k : ι → List (PendingDraw α F r c × List F) → ℝ),
    hidMean ps (fun pw => 𝔼 i, k i pw) = 𝔼 i, hidMean ps (k i)
  | [], _ => rfl
  | _ :: ps, k => by
    simp only [hidMean]
    rw [expect_comm]
    exact expect_congr rfl fun w _ => hidMean_expect ps fun i pw => k i _

variable [Zero F]

/-- The log of the experiment: the public log and the draw of each pending draw. -/
def elogOf (log : Log α) (pw : List (PendingDraw α F r c × List F)) : Log α :=
  pw.map (fun q => q.1.edge q.2) ++ log

open Classical in
/-- The elements held back for the pending draw `p`, the first that the list pairs with it, and
the list without that pair. -/
noncomputable def takePending (p : PendingDraw α F r c) :
    List (PendingDraw α F r c × List F) → Option (List F × List (PendingDraw α F r c × List F))
  | [] => none
  | q :: pw =>
    if q.1 = p then some (q.2, pw)
    else (takePending p pw).map fun found => (found.1, q :: found.2)

open Classical in
omit [Fintype F] in
theorem mem_elogOf_of_take {p : PendingDraw α F r c} (log : Log α) :
    ∀ {pw : List (PendingDraw α F r c × List F)} {w : List F}
      {pw' : List (PendingDraw α F r c × List F)}, takePending p pw = some (w, pw') →
      ∀ e, e ∈ elogOf log pw ↔ e ∈ p.edge w :: elogOf log pw'
  | [], _, _, taken => by cases taken
  | q :: pw, w, pw', taken => by
    intro e
    simp only [takePending] at taken
    split at taken
    next same =>
      obtain ⟨rfl, rfl⟩ : q.2 = w ∧ pw = pw' := by simpa using taken
      simp [elogOf, same]
    next =>
      obtain ⟨found, inner, eq⟩ := Option.map_eq_some_iff.mp taken
      obtain ⟨rfl, rfl⟩ : found.1 = w ∧ q :: found.2 = pw' := by simpa using eq
      have rest := mem_elogOf_of_take log (pw := pw) (w := found.1) (pw' := found.2)
        (by rw [inner]) e
      simp only [elogOf, List.map_cons, List.cons_append, List.mem_cons] at rest ⊢
      rw [rest]
      tauto

open Classical in
omit [Zero F] in
/-- **The elements of one pending draw may be averaged first.** -/
theorem hidMean_take (p : PendingDraw α F r c) :
    ∀ (ps : List (PendingDraw α F r c)), p ∈ ps →
      ∀ (K : List F → List (PendingDraw α F r c × List F) → ℝ)
        (Kf : List (PendingDraw α F r c × List F) → ℝ),
        (∀ pw w pw', takePending p pw = some (w, pw') → Kf pw = K w pw') →
        hidMean ps Kf = 𝔼 w : Fin p.rem → F, hidMean (ps.erase p) (K (List.ofFn w))
  | [], mem, _, _, _ => absurd mem List.not_mem_nil
  | q :: ps, mem, K, Kf, reads => by
    by_cases same : q = p
    · subst same
      rw [List.erase_cons_head]
      simp only [hidMean]
      refine expect_congr rfl fun w _ => hidMean_congr ps fun pw => ?_
      exact reads _ _ _ (by simp [takePending])
    · have tail : p ∈ ps := (List.mem_cons.mp mem).resolve_left fun h => same h.symm
      rw [List.erase_cons_tail (by simpa using same)]
      simp only [hidMean]
      rw [expect_comm]
      refine expect_congr rfl fun v _ => ?_
      refine hidMean_take p ps tail (fun w pw => K w ((q, List.ofFn v) :: pw)) _ ?_
      intro pw w pw' taken
      exact reads _ _ _ (by simp [takePending, same, taken])

end Hidden

end ProtogaLattice.Compression.Game
