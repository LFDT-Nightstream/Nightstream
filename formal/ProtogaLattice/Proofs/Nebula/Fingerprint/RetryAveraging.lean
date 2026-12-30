import Mathlib.Data.Fintype.Prod
import Mathlib.Data.NNRat.Lemmas
import Mathlib.Tactic.Positivity
import ProtogaLattice.Proofs.Nebula.Fingerprint.Fingerprint
import ProtogaLattice.Proofs.Nebula.Memory.Binding

/-!
# The second part of the fingerprint bound: records after the challenges

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/RetryAveraging.lean`
and `Game.lean` (Apache-2.0, see `NOTICE`).

Owns the second part of the fingerprint bound: the records come after `η`,
so they can depend on it. One call of the challenge game runs from a fixed
transcript input with fresh uniform coins `(η, rest)` and returns closing
records or nothing. The uniqueness adversary of SuperNeo v1.2 Appendix B
repeats calls after an erroneous one until one succeeds. The averaging is a
count: agreeing retries lie in the fiber of the erroneous records, which the first
part bounds, and disagreeing retries give a collision among the two calls' own
chain inputs. The game itself and its uniformity stay premises. -/

namespace ProtogaLattice.Protocols.Memory

section Count

open Classical

/-- The frequency of an event over a finite outcome space. -/
noncomputable def freq {Ω : Type} [Fintype Ω] (event : Ω → Prop) : ℚ≥0 :=
  ((Finset.univ.filter event).card : ℚ≥0) / Fintype.card Ω

theorem ChallengeGame.card_filter_prod {α β : Type} [Fintype α] [Fintype β] (p : α × β → Prop) :
    (Finset.univ.filter p).card = ∑ a, (Finset.univ.filter fun b => p (a, b)).card := by
  simp only [Finset.card_filter, Fintype.sum_prod_type]

variable {C R : Type} [Fintype C] (play : C → Option R) (bad : R → Prop)

/-- Calls that return a result (`Succ`). -/
noncomputable def successes : Finset C := Finset.univ.filter fun c => (play c).isSome

/-- Calls that return a bad result (`Err`). -/
noncomputable def errors : Finset C :=
  Finset.univ.filter fun c => ∃ r, play c = some r ∧ bad r

/-- An erroneous first call and a successful retry with a different result. -/
noncomputable def disagreements : Finset (C × C) :=
  (errors play bad ×ˢ successes play).filter fun q => play q.1 ≠ play q.2

theorem errors_subset_successes : errors play bad ⊆ successes play := by
  intro c hc
  obtain ⟨r, hr, -⟩ : ∃ r, play c = some r ∧ bad r := by simpa [errors] using hc
  simp [successes, hr]

/-- The averaging step of SuperNeo v1.2 Appendix B, count form. If every bad
result has at most `bound` calls that return it, then
`#Err · #Succ ≤ #Err · bound + #disagree`. -/
theorem retry_count {bound : ℕ}
    (fiber : ∀ r, bad r → (Finset.univ.filter fun c => play c = some r).card ≤ bound) :
    (errors play bad).card * (successes play).card ≤
      (errors play bad).card * bound + (disagreements play bad).card := by
  have agree : ((errors play bad ×ˢ successes play).filter fun q => play q.1 = play q.2).card ≤
      (errors play bad).card * bound := by
    rw [Finset.card_filter, Finset.sum_product]
    calc _ ≤ ∑ _c ∈ errors play bad, bound := Finset.sum_le_sum fun c hc => ?_
      _ = _ := by rw [Finset.sum_const, smul_eq_mul]
    obtain ⟨r, hr, hbad⟩ : ∃ r, play c = some r ∧ bad r := by simpa [errors] using hc
    rw [← Finset.card_filter]
    refine le_trans (Finset.card_le_card fun c' hc' => ?_) (fiber r hbad)
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hc' ⊢
    rw [← hc'.2, hr]
  have cover : errors play bad ×ˢ successes play ⊆
      (errors play bad ×ˢ successes play).filter (fun q => play q.1 = play q.2) ∪
        disagreements play bad := by
    intro q hq
    by_cases same : play q.1 = play q.2
    · exact Finset.mem_union_left _ (Finset.mem_filter.2 ⟨hq, same⟩)
    · exact Finset.mem_union_right _ (Finset.mem_filter.2 ⟨hq, same⟩)
  calc (errors play bad).card * (successes play).card
      = (errors play bad ×ˢ successes play).card := (Finset.card_product _ _).symm
    _ ≤ _ := (Finset.card_le_card cover).trans (Finset.card_union_le _ _)
    _ ≤ _ := Nat.add_le_add_right agree _

/-- The same bound as frequencies:
`Pr[Err] ≤ bound / |C| + Pr[Err and the retry disagrees]`. -/
theorem retry_frequency {bound : ℕ}
    (fiber : ∀ r, bad r → (Finset.univ.filter fun c => play c = some r).card ≤ bound) :
    ((errors play bad).card : ℚ≥0) / Fintype.card C ≤
      (bound : ℚ≥0) / Fintype.card C +
        ((disagreements play bad).card : ℚ≥0) /
          ((Fintype.card C : ℚ≥0) * (successes play).card) := by
  have count := retry_count play bad fiber
  have subset := Finset.card_le_card (errors_subset_successes play bad)
  generalize (errors play bad).card = e at count subset ⊢
  generalize (successes play).card = s at count subset ⊢
  generalize (disagreements play bad).card = d at count ⊢
  rcases Nat.eq_zero_or_pos s with hs | hs
  · obtain rfl : e = 0 := by omega
    simp
  rcases Nat.eq_zero_or_pos (Fintype.card C) with hC | hC
  · simp [hC]
  have key : e * s ≤ bound * s + d :=
    calc e * s ≤ e * bound + d := count
      _ ≤ s * bound + d := by gcongr
      _ = bound * s + d := by rw [Nat.mul_comm]
  have hs' : (s : ℚ≥0) ≠ 0 := by exact_mod_cast hs.ne'
  rw [← mul_div_mul_right (e : ℚ≥0) _ hs', ← mul_div_mul_right (bound : ℚ≥0) _ hs', ← add_div]
  exact div_le_div_of_nonneg_right (by exact_mod_cast key) zero_le

/-- The uniqueness adversary of SuperNeo v1.2 Appendix B makes one call and,
after an erroneous call, repeats calls until one succeeds. This is the
arithmetic step of its call count: `1 + #Err/#Succ ≤ 2`, because `Err` is the
part of `Succ` with a bad result (`errors_subset_successes`). The retry
process itself is not modelled here. -/
theorem retry_expected_calls :
    (1 : ℚ≥0) + ((errors play bad).card : ℚ≥0) / (successes play).card ≤ 2 := by
  have subset := Finset.card_le_card (errors_subset_successes play bad)
  rcases Nat.eq_zero_or_pos (successes play).card with none | some
  · simp [none]
  have ratio : ((errors play bad).card : ℚ≥0) / (successes play).card ≤ 1 := by
    rw [div_le_one₀ (by exact_mod_cast some)]
    exact_mod_cast subset
  calc (1 : ℚ≥0) + ((errors play bad).card : ℚ≥0) / (successes play).card ≤ 1 + 1 := by
        gcongr
    _ = 2 := by norm_num

end Count

section Segment

variable {E Digest : Type} [CommRing E]

theorem scanTuplesFrom_length (base : ℕ) (cs : List ScanSlot) :
    (scanTuplesFrom base cs).length = cs.length := by
  induction cs generalizing base with
  | nil => rfl
  | cons c cs ih => simp [scanTuplesFrom, ih]

theorem chunkTuples_card (p : Geometry) (idx : ℕ) (cs : List (List ScanSlot))
    (shaped : ∀ c ∈ cs, c.length = p.bScan) :
    Multiset.card (chunkTuples p idx cs) = cs.length * p.bScan := by
  induction cs generalizing idx with
  | nil => simp [chunkTuples]
  | cons c cs ih =>
    rw [chunkTuples, Multiset.card_add, Multiset.coe_card, scanTuples, scanTuplesFrom_length,
      shaped c (by simp), ih _ fun c' hc' => shaped c' (by simp [hc']), List.length_cons]
    ring

theorem all_add (a b : Multisets) : (a + b).all = a.all + b.all := by
  change a.read + b.read + (a.write + b.write) + (a.initial + b.initial) + (a.final + b.final) =
    a.read + a.write + a.initial + a.final + (b.read + b.write + b.initial + b.final)
  abel

/-- `Finset.mem_filter` for any decision instance: the filters of the retry
count use classical decisions that instance search does not rebuild. -/
theorem mem_filter_any {α : Type} {p : α → Prop} {inst : DecidablePred p}
    {s : Finset α} {a : α} : a ∈ @Finset.filter α p inst s ↔ a ∈ s ∧ p a :=
  Finset.mem_filter

end Segment

end ProtogaLattice.Protocols.Memory
