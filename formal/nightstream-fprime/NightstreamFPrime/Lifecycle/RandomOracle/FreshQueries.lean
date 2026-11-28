import NightstreamFPrime.Lifecycle.RandomOracle.Budgeted
import NightstreamFPrime.Lifecycle.RandomOracle.LineFinder

set_option autoImplicit false

namespace NightstreamFPrime.Lifecycle.RandomOracle.FreshQueries

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle
open scoped BigOperators
open Classical

theorem prefix_before_update {P A O : Type} [DecidableEq P] (c : OracleComp P A O)
    (o : P → A) (p : P) (v : A) :
    ((c.queries (Function.update o p v)).takeWhile (· != p)) =
      ((c.queries o).takeWhile (· != p)) := by
  induction c with
  | done => rfl
  | query x next ih =>
    by_cases same : x = p
    · simp [OracleComp.queries, same]
    · simpa [OracleComp.queries, same, Function.update_of_ne same] using
        congrArg (x :: ·) (ih (o x))

section Reachability

variable {P A : Type} [Fintype P] [DecidableEq P] [Fintype A] [Nonempty A]
  (hit : P → (P → A) → Prop)

noncomputable def reachableCount : ℝ :=
  𝔼 o : P → A, ∑ p, if mass (lineSet hit p o) = 0 then 0 else 1

theorem retries_eq_reachable :
    (𝔼 o, ∑ p, if hit p o then retryCount hit p o else 0) = reachableCount hit := by
  unfold reachableCount
  rw [Finset.expect_sum_comm, Finset.expect_sum_comm]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [expect_update p (fun o => if hit p o then retryCount hit p o else 0)]
  refine Finset.expect_congr rfl fun o _ => ?_
  change (𝔼 a, if a ∈ lineSet hit p o then 1 / mass (lineSet hit p (Function.update o p a)) else 0) = _
  simp only [lineSet_update]
  by_cases zero : mass (lineSet hit p o) = 0
  · simp [zero]
  · rw [ite_eq_right zero]
    calc
      _ = (1 / mass (lineSet hit p o)) * mass (lineSet hit p o) := by
        unfold mass
        rw [Finset.mul_expect]
        exact Finset.expect_congr rfl fun a _ => by split <;> simp
      _ = _ := by field_simp

theorem repeated_scalar_le {Key : Type} (key : A → Key) (ε : ℝ)
    (fiber : ∀ k, mass {a | key a = k} ≤ ε) :
    (𝔼 o, ∑ p, if hit p o then repeatChance hit key p o else 0) ≤ ε * reachableCount hit := by
  rw [← retries_eq_reachable, Finset.mul_expect]
  refine Finset.expect_le_expect fun o _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun p _ => ?_
  by_cases wins : hit p o
  · simp only [ite_eq_left wins, repeatChance, retryCount, mul_one_div]
    exact div_le_div_of_nonneg_right ((mass_mono Set.inter_subset_right).trans (fiber _)) (mass_nonnegative _)
  · simp [wins]

omit [Nonempty A] in
theorem reachable_le_distinct {O : Type} (c : OracleComp P A O)
    (queried : ∀ p o, hit p o → p ∈ c.queries o) :
    reachableCount hit ≤ 𝔼 o, ((c.queries o).toFinset.card : ℝ) := by
  unfold reachableCount
  refine Finset.expect_le_expect fun o _ => ?_
  calc
    _ ≤ ∑ p, if p ∈ c.queries o then (1 : ℝ) else 0 := by
      refine Finset.sum_le_sum fun p _ => ?_
      by_cases zero : mass (lineSet hit p o) = 0
      · simp only [ite_eq_left zero]; split <;> norm_num
      · simp [zero, queried_of_mass hit queried p o zero]
    _ = _ := by
      rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul, mul_one]
      congr 2
      ext p
      simp

end Reachability

section Fold

open NightstreamFPrime.Lifecycle.RandomOracle.Test (Point Answer)

variable {schedule : Schedule} {width : Nat} {Out Start : Type}
  (game : Fork.Game schedule width Out Start) (a : OracleComp (Point schedule width) Answer Out)

private theorem line_live_iff {P A : Type} [DecidableEq P] [Fintype A] [Nonempty A]
    (hit : P → (P → A) → Prop) (p : P) (o : P → A) :
    mass (lineSet hit p o) ≠ 0 ↔ ∃ v, hit p (Function.update o p v) := by
  constructor
  · contrapose!
    intro dead
    unfold mass
    exact Finset.expect_eq_zero fun v _ => ite_eq_right (dead v)
  · rintro ⟨v, hv⟩
    unfold mass
    exact ne_of_gt (expect_pos (fun x => by split <;> norm_num)
      (item := v) (by simpa only [ite_eq_left (show v ∈ lineSet hit p o from hv)] using
        (zero_lt_one : (0 : ℝ) < 1)))

private theorem cardinal_indicator {P : Type} [Fintype P] (s : Finset P) :
    (∑ p, if p ∈ s then (1 : ℝ) else 0) = s.card := by
  simp

noncomputable def acceptedAlternatives (i : Fin schedule.rhoCount)
    (o : Point schedule width → Answer) :=
  ((a.queries o).toFinset.erase (Fork.rhoPoint game a i o)).filter fun p =>
    ∃ v, Fork.Hits game a i p (Function.update o p v)

private theorem live_queried_or_selected (i : Fin schedule.rhoCount)
    (o : Point schedule width → Answer) (p : Point schedule width)
    (live : ∃ v, Fork.Hits game a i p (Function.update o p v)) :
    p ∈ a.queries o ∨ p = Fork.rhoPoint game a i o := by
  rcases live with ⟨v, hv⟩
  by_cases read : p ∈ a.queries o
  · exact Or.inl read
  · have same := OracleComp.run_congr o (Function.update o p v) a fun x hx =>
      (Function.update_of_ne (fun (eq : x = p) => read (eq ▸ hx)) _ _).symm
    exact Or.inr (by simpa only [Fork.rhoPoint, same] using hv.2.symm)

theorem reachable_eq_accepted_alternatives (i : Fin schedule.rhoCount) :
    reachableCount (Fork.Hits game a i) = 𝔼 o, (
      ((acceptedAlternatives game a i o).card : ℝ) +
        (if ∃ v, Fork.Hits game a i (Fork.rhoPoint game a i o)
          (Function.update o (Fork.rhoPoint game a i o) v) then 1 else 0)) := by
  unfold reachableCount
  refine Finset.expect_congr rfl fun o _ => ?_
  let base := Fork.rhoPoint game a i o
  let alt := acceptedAlternatives game a i o
  have alt_mem (p) : p ∈ alt ↔ p ≠ base ∧ ∃ v, Fork.Hits game a i p (Function.update o p v) := by
    simp only [alt, acceptedAlternatives, Finset.mem_filter, Finset.mem_erase, List.mem_toFinset, base]
    exact ⟨fun h => ⟨h.1.1, h.2⟩, fun h => ⟨⟨h.1,
      (live_queried_or_selected game a i o p h.2).resolve_right h.1⟩, h.2⟩⟩
  rw [← cardinal_indicator alt]
  have single : (if ∃ v, Fork.Hits game a i base (Function.update o base v) then (1 : ℝ) else 0) =
      ∑ p : Point schedule width, if p = base ∧ ∃ v, Fork.Hits game a i p (Function.update o p v)
        then 1 else 0 := by
    rw [Finset.sum_eq_single base (fun p _ hp => ite_eq_right (fun h => hp h.1)) (by simp)]
    simp
  rw [single, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun p _ => ?_
  by_cases live : ∃ v, Fork.Hits game a i p (Function.update o p v)
  · have nonzero := (line_live_iff (Fork.Hits game a i) p o).2 live
    by_cases equal : p = base
    · subst p
      simp [nonzero, alt_mem, live]
    · simp [nonzero, alt_mem, equal, live]
  · have zero := not_ne_iff.mp ((line_live_iff (Fork.Hits game a i) p o).not.mpr live)
    simp [zero, alt_mem, live]

theorem reachable_le_accepted_targets (i : Fin schedule.rhoCount) (targets : Finset (Point schedule width))
    (covers : ∀ o, Fork.Succeeds game a o → Fork.rhoPoint game a i o ∈ targets) :
    reachableCount (Fork.Hits game a i) ≤ targets.card := by
  unfold reachableCount
  refine (Finset.expect_le_expect fun o _ => ?_).trans
    (Finset.expect_const Finset.univ_nonempty (targets.card : ℝ)).le
  rw [← cardinal_indicator targets]
  refine Finset.sum_le_sum fun p _ => ?_
  by_cases zero : mass (lineSet (Fork.Hits game a i) p o) = 0
  · simp only [ite_eq_left zero]
    split <;> norm_num
  · obtain ⟨v, hit⟩ := (line_live_iff (Fork.Hits game a i) p o).mp zero
    have member := hit.2 ▸ covers _ hit.1
    simp [zero, member]

theorem reachable_le_of_density (i : Fin schedule.rhoCount) (δ : ℝ) (positive : 0 < δ)
    (dense : ∀ o, Fork.Succeeds game a o → δ ≤ mass (Fork.retrySets game a o i)) :
    reachableCount (Fork.Hits game a i) ≤
      (𝔼 o, if Fork.Succeeds game a o then (1 : ℝ) else 0) / δ := by
  rw [← retries_eq_reachable, div_eq_mul_inv, Finset.expect_mul]
  simp_rw [Fork.sum_hits]
  refine Finset.expect_le_expect fun o _ => ?_
  by_cases ok : Fork.Succeeds game a o
  · simpa [ok, retryCount, Fork.retrySets, one_div] using inv_anti₀ positive (dense o ok)
  · simp [ok]

theorem reachable_le_answer_card (i : Fin schedule.rhoCount) :
    reachableCount (Fork.Hits game a i) ≤
      (𝔼 o, if Fork.Succeeds game a o then (1 : ℝ) else 0) *
        (fieldModulus : ℝ) ^ NightstreamFPrime.Spec.Poseidon2.rate := by
  have card : (Fintype.card Answer : ℝ) =
      (fieldModulus : ℝ) ^ NightstreamFPrime.Spec.Poseidon2.rate := by
    simp [Test.Answer, Sponge.Call, NightstreamFPrime.Spec.F]
  have pos : 0 < (Fintype.card Answer : ℝ) := by exact_mod_cast Fintype.card_pos
  have bound := reachable_le_of_density game a i ((Fintype.card Answer : ℝ)⁻¹) (inv_pos.mpr pos)
    (fun o ok => by
      have inside := Fork.base_mem_retrySets game a ok i
      unfold mass
      rw [Finset.expect_eq_sum_div_card, ← one_div, Finset.card_univ]
      apply div_le_div_of_nonneg_right _ pos.le
      calc
        (1 : ℝ) = (if o (Fork.rhoPoint game a i o) ∈ Fork.retrySets game a o i then 1 else 0) :=
          (ite_eq_left inside).symm
        _ ≤ _ := Finset.single_le_sum (f := fun v => if v ∈ Fork.retrySets game a o i then (1 : ℝ) else 0)
          (fun _ _ => by split <;> norm_num) (Finset.mem_univ _))
  simpa only [div_inv_eq_mul, card] using bound

theorem fork_failure_le_reachable :
    (𝔼 o, if Fork.Succeeds game a o then ∑ r, retryWeight (Fork.retrySets game a o) r *
      (if ∀ i, Fork.ForkValid game a o r i then 0 else 1) else 0) ≤
      (∑ i, Fork.sampleError * reachableCount (Fork.Hits game a i)) +
        𝔼 o, (if Fork.Succeeds game a o then ∑ i, Fork.mismatchChance game a i o else 0) :=
  Fork.fork_failure_le_of_repeat game a _ fun i =>
    repeated_scalar_le (Fork.Hits game a i) Fork.scalar Fork.sampleError Fork.fiber_mass_le

theorem expected_retries_eq :
    (𝔼 o, if Fork.Succeeds game a o then ∑ i,
      retryCount (Fork.Hits game a i) (Fork.rhoPoint game a i o) o else 0) =
      ∑ i, reachableCount (Fork.Hits game a i) := by
  simp_rw [← retries_eq_reachable]
  rw [← Finset.expect_sum_comm]
  refine Finset.expect_congr rfl fun o _ => ?_
  simp_rw [Fork.sum_hits]
  split <;> simp

variable (base : Reduction.Run (Point schedule width → Answer) (RunRecord (Point schedule width) Out))
  (forks : Reduction.Forks (Fin schedule.rhoCount) Answer (RunRecord (Point schedule width) Out))
  (fresh : Point schedule width → Answer)

theorem solver_rerun_sources :
    let kept := Reduction.contextOf game (Reduction.forkIndexOf game base.record.output base.record.queries)
      base.record.output base.record.queries
    let oracle := Reduction.query game (.rerun base forks) fresh
    let visited := ((Test.checked a game.statement game.messages).queries oracle).toFinset
    (∀ p, oracle p = if p ∈ kept then base.oracle p else fresh p) ∧
      (visited \ kept).card + (visited ∩ kept).card = visited.card := by
  exact ⟨fun _ => rfl, Finset.card_sdiff_add_card_inter _ _⟩

theorem line_retry_sources (i : Fin schedule.rhoCount) (p : Point schedule width) :
    LineFinder.lineQuery game i (.retry base) fresh p =
      if p = Reduction.rhoPointAt game base i then fresh p else base.oracle p := by
  by_cases same : p = Reduction.rhoPointAt game base i <;> simp [LineFinder.lineQuery, same]

variable {Sample Result : Type} [Fintype Sample] [Nonempty Sample]
  (pick : Sample → Point schedule width → Answer)
  (extracts : (Point schedule width → Answer) → (Fin schedule.rhoCount → Answer) → Prop)
  (uniform : ∀ (p : Point schedule width) (f : Answer → ℝ), (𝔼 s, f (pick s p) : ℝ) = 𝔼 v, f v)

include uniform in
theorem failure_le_reachable (budget : Nat) (positive : 0 < budget)
    (extracted : Out → Result → Prop) (answer : (Point schedule width → Answer) →
      (Fin schedule.rhoCount → Answer) → Result) (fallback : (Point schedule width → Answer) → Result)
    (holds : ∀ {o r}, extracts o r → extracted (a.run o) (answer o r))
    (succeeds : ∀ {o r}, extracts o r → Fork.Succeeds game a o) (error : ℝ)
    (knowledge : (𝔼 o, if Fork.Succeeds game a o then (1 : ℝ) else 0) ≤
      (𝔼 o, ∑ r, Uniqueness.weight game a o r * (if extracts o r then 1 else 0)) + error) :
    (𝔼 o, 𝔼 tape : Fin budget → Sample, if Fork.Succeeds game a o ∧ ¬ extracted (a.run o)
      (Budgeted.extract game a pick answer fallback budget o tape) then (1 : ℝ) else 0) ≤
      error + (∑ i, reachableCount (Fork.Hits game a i)) / budget := by
  rw [← expected_retries_eq]
  exact Budgeted.failure_le_expected game a pick extracts uniform budget positive extracted answer fallback
    holds succeeds error knowledge

end Fold

end NightstreamFPrime.Lifecycle.RandomOracle.FreshQueries
