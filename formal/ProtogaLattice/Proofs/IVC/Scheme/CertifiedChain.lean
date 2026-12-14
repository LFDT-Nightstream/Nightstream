import ProtogaLattice.Proofs.IVC.Scheme.Paired
import ProtogaLattice.Proofs.IVC.Scheme.SplitExtractionPath
import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening

/-! # Certified replay of the reverse fold extractors -/

namespace ProtogaLattice.Protocols.IVC.Chain

open Finset ProtogaLattice.Compression.Game

variable {T : Types} {P : Type} {S : Scheme T} {R : Relations T} {st : Stage T P} {k : ℕ}

theorem chance_root (ch : Chain S R st k) (p : st.Tape → Prop) :
    chance (fun d => p (ch.root d)) = chance p := by
  classical
  unfold chance
  rw [Fintype.expect_eq_sum_div_card, Fintype.expect_eq_sum_div_card, sum_boole, sum_boole,
    div_eq_div_iff (by positivity) (by positivity)]
  exact ch.card_root p

theorem chance_union {Ω : Type} [Fintype Ω] (p a b : Ω → Prop)
    (cover : ∀ d, p d → a d ∨ b d) :
    chance p ≤ chance a + chance b := by
  classical
  unfold chance
  rw [← expect_add_distrib]
  apply expect_le_expect
  intro d _
  have := cover d
  split_ifs <;> norm_num
  tauto

/-- DR-018. The chain's actual terminal output has a replay from the submitted split,
    with an extracted response at every pending fold until the first terminal result. -/
def Replays (ch : Chain S R st k) (d : ch.last.Tape) : Prop :=
  let start := st.pending (ch.root d)
  let claim := st.claim (ch.root d)
  start.Good S R k claim →
    ∃ responses result, responses.length ≤ k ∧ start.ValidResponses S R responses ∧
      responses.foldl (Pending.advance S R) start = .done result ∧
      ch.last.pending d = .done result ∧ result.Valid S R claim

theorem replays_cons (circuit : S.CircuitSound R) (E : NifsExtractor st.nifs)
    (rest : Chain S R (st.next S R E) k) (d : rest.last.Tape)
    (next : rest.Replays d) (ok : rest.root d ∉ E.failures S R) :
    (Chain.cons st E rest).Replays d := by
  classical
  let t := (rest.root d).1
  let response := E.run t (rest.root d).2
  intro good
  change (st.pending t).Good S R (k+1) (st.claim t) at good
  have extracted (i z0 zi ws f) (eq : st.pending t = .fold i z0 zi ws f) :
      f.Accepted S R ∧ f.Extracted R response := by
    have accepted : f.Accepted S R := by
      rw [eq] at good
      exact good.2.2.2.2.1
    refine ⟨accepted, ?_⟩
    by_contra failed
    have names : st.nifs.claim t = some f := by simp only [Stage.nifs, eq]
    exact ok (mem_filter.mpr ⟨mem_univ _, f, names, accepted, failed⟩)
  obtain ⟨tail, result, size, valid, replay, finished, terminal⟩ :=
    next (Pending.good_advance (o := response) circuit good
      (fun i z0 zi ws f eq => (extracted i z0 zi ws f eq).2))
  change Pending.ValidResponses S R ((st.pending t).advance S R response) tail at valid
  change tail.foldl (Pending.advance S R) ((st.pending t).advance S R response) = .done result at replay
  change ∃ responses result, responses.length ≤ k + 1 ∧ (st.pending t).ValidResponses S R responses ∧
    responses.foldl (Pending.advance S R) (st.pending t) = .done result ∧
    rest.last.pending d = .done result ∧ result.Valid S R (st.claim t)
  cases hp : st.pending t with
  | done r =>
    rw [hp] at valid replay
    exact ⟨tail, result, Nat.le_succ_of_le size, valid, replay, finished, terminal⟩
  | fold i z0 zi ws f =>
    rw [hp] at valid replay
    obtain ⟨accepted, responseOk⟩ := extracted i z0 zi ws f hp
    exact ⟨response :: tail, result, Nat.succ_le_succ size,
      ⟨accepted, responseOk, valid⟩, replay, finished, terminal⟩

theorem certified {Admitted : NifsAdversary T → Prop} {StageAdmitted : Stage T P → Prop}
    {Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop} {ε : ℝ}
    (a1 : Assumption1 S R Admitted Efficient ε) (circuit : S.CircuitSound R)
    (closed : Closed S R Admitted StageAdmitted Efficient) (k : ℕ) (st : Stage T P)
    (admitted : StageAdmitted st) :
    ∃ ch : Chain S R st k, ch.Efficient Efficient ∧ chance (fun d => ¬ ch.Replays d) ≤ k * ε := by
  classical
  induction k generalizing st with
  | zero =>
    refine ⟨.nil st, trivial, ?_⟩
    have good (d : st.Tape) : (Chain.nil st : Chain S R st 0).Replays d := by
      intro start
      have valid : (st.pending d).Valid S R (st.claim d) := start.valid
      change ∃ responses result, responses.length ≤ 0 ∧ (st.pending d).ValidResponses S R responses ∧
        responses.foldl (Pending.advance S R) (st.pending d) = .done result ∧
        st.pending d = .done result ∧ result.Valid S R (st.claim d)
      cases eq : st.pending d with
      | done result =>
        rw [eq] at valid
        exact ⟨[], result, le_rfl, trivial, rfl, rfl, valid⟩
      | fold i z0 zi ws f =>
        rw [eq] at valid
        exact False.elim valid
    rw [Nat.cast_zero, zero_mul, chance]
    refine le_of_eq (Eq.trans ?_ (expect_const_zero (univ : Finset st.Tape)))
    apply expect_congr rfl
    intro t _
    exact ite_eq_right (not_not.mpr (good t))
  | succ k ih =>
    obtain ⟨E, efficient, failures⟩ := a1 _ (closed.nifs _ admitted)
    obtain ⟨rest, efficientRest, bound⟩ := ih _ (closed.next _ E admitted efficient)
    refine ⟨.cons st E rest, ⟨efficient, efficientRest⟩, ?_⟩
    have first : chance (fun d => rest.root d ∈ E.failures S R) ≤ ε := by
      rw [rest.chance_root (fun t => t ∈ E.failures S R)]
      change chance (fun t : st.nifs.Tape × E.Coins => t ∈ E.failures S R) ≤ ε
      unfold chance
      refine le_trans (le_of_eq (Eq.trans ?_ (expect_mem _ (E.failures S R))))
        ((div_le_iff₀ (by positivity)).mpr failures)
      apply expect_congr rfl
      intro t _
      by_cases h : t ∈ E.failures S R <;> simp [h]
    have cover := chance_union (fun d => ¬ (Chain.cons st E rest).Replays d)
      (fun d => ¬ rest.Replays d) (fun d => rest.root d ∈ E.failures S R)
      (fun d fail => by
        by_cases h : rest.Replays d
        · exact .inr (Classical.byContradiction fun ok => fail (replays_cons circuit E rest d h ok))
        · exact .inl h)
    rw [Nat.cast_succ, add_mul, one_mul]
    exact cover.trans (add_le_add bound first)

end ProtogaLattice.Protocols.IVC.Chain
