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
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. A tuple is
small in the geometry's ranges (`segment_multisets_small`), each side of the padded check has at
most `m_mem` tuples, and the segment's bound is for independent copies, the fingerprint over
`Fin copies → K`: `(m_mem / |K|)^copies` in place of SuperNeo's `2 · m_mem / |E|`
(`segment_fingerprint_bound`).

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

/-- The segment view of records closed against a fixed transcript input. -/
def EtaInput.view (inp : EtaInput Digest) (k : ℕ) (records : List StepRecords) :
    SegmentView Digest :=
  ⟨k, inp.ts, inp.memRoot, (inp.opsRoot, inp.finalRoot), records⟩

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

/-- The slots of consecutive steps of `B_ops` slots each are their active slots and their pad
slots. -/
theorem segment_slots {p : Geometry} : ∀ rs : List StepRecords, (∀ z ∈ rs, z.ops.length = p.bOps) →
    (rs.map activeCount).sum + segmentPads rs = rs.length * p.bOps
  | [], _ => by simp [segmentPads]
  | z :: rs, shaped => by
    have step := activeCount_add_padCount z
    have rest := segment_slots rs fun z' member => shaped z' (List.mem_cons_of_mem _ member)
    rw [shaped z List.mem_cons_self] at step
    simp only [segmentPads, List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul] at rest ⊢
    omega

/-- Each side of a closing segment's padded check has at most `R + M + N · B_ops` tuples: a slot
adds one tuple to each of RS and WS, active or not. -/
theorem segment_multisets_card {ctx : Context E Digest} {η : E} {v : SegmentView Digest}
    (valid : ctx.plan.Valid) (closes : v.ClosesAt ctx η) :
    Multiset.card (((v.multisets ctx.plan.toGeometry).withPads v.pads).initial +
        ((v.multisets ctx.plan.toGeometry).withPads v.pads).write) ≤ ctx.plan.maxTuples ∧
      Multiset.card (((v.multisets ctx.plan.toGeometry).withPads v.pads).read +
        ((v.multisets ctx.plan.toGeometry).withPads v.pads).final) ≤ ctx.plan.maxTuples := by
  have scans (cs : List (List ScanSlot)) (shaped : ScansShaped ctx.plan.toGeometry cs)
      (length : cs.length = ctx.plan.n) : Multiset.card (chunkTuples ctx.plan.toGeometry 0 cs) =
        ctx.plan.cells := by
    rw [chunkTuples_card _ _ _ fun c hc => (shaped c hc).1, length, valid.exactCover]
  have initial : Multiset.card (v.multisets ctx.plan.toGeometry).initial = ctx.plan.cells := by
    rw [SegmentView.multisets, segmentMultisets_initial]
    exact scans _ closes.initialShaped (by rw [List.length_map, closes.length])
  have final : Multiset.card (v.multisets ctx.plan.toGeometry).final = ctx.plan.cells := by
    rw [SegmentView.multisets, segmentMultisets_final]
    exact scans _ closes.finalShaped (by rw [List.length_map, closes.length])
  have read : Multiset.card (v.multisets ctx.plan.toGeometry).read =
      (segmentOps v.openTs v.records).length := by
    rw [SegmentView.multisets, segmentMultisets_read, Multiset.coe_card, List.length_map]
  have write : Multiset.card (v.multisets ctx.plan.toGeometry).write =
      (segmentOps v.openTs v.records).length := by
    rw [SegmentView.multisets, segmentMultisets_write, Multiset.coe_card, List.length_map]
  have slots : (segmentOps v.openTs v.records).length + v.pads = ctx.plan.n * ctx.plan.bOps := by
    rw [segmentOps_length, SegmentView.pads,
      segment_slots v.records fun z hz => (closes.opsShaped z.ops (List.mem_map.2 ⟨z, hz, rfl⟩)).1,
      closes.length]
  unfold Geometry.maxTuples
  simp only [Multisets.withPads, Multiset.card_add, Multiset.card_replicate]
  rw [initial, final, read, write]
  omega

theorem all_add (a b : Multisets) : (a + b).all = a.all + b.all := by
  change a.read + b.read + (a.write + b.write) + (a.initial + b.initial) + (a.final + b.final) =
    a.read + a.write + a.initial + a.final + (b.read + b.write + b.initial + b.final)
  abel

theorem segmentMultisets_small {p : Geometry} (valid : p.Valid)
    {ts idx : ℕ} {rs : List StepRecords} (rows : SegmentRows p ts rs)
    (fits : idx + rs.length ≤ p.n) : ∀ τ ∈ (segmentMultisets p ts idx rs).all, τ.Small p := by
  induction rs generalizing ts idx with
  | nil =>
    intro τ hτ
    change τ ∈ (0 : Multiset Tuple) + 0 + 0 + 0 at hτ
    simp at hτ
  | cons z rest ih =>
    obtain ⟨step, rows⟩ := rows
    rw [List.length_cons] at fits
    intro τ hτ
    rw [segmentMultisets, all_add, Multiset.mem_add] at hτ
    rcases hτ with hτ | hτ
    · exact stepMultisets_small valid step (by omega) τ hτ
    · exact ih rows (by omega) τ hτ

/-- Every tuple of a closing segment's padded check is a tuple of the geometry. -/
theorem segment_multisets_small {ctx : Context E Digest} {η : E} {v : SegmentView Digest}
    (valid : ctx.plan.Valid) (closes : v.ClosesAt ctx η) :
    ∀ τ ∈ (((v.multisets ctx.plan.toGeometry).withPads v.pads).initial +
        ((v.multisets ctx.plan.toGeometry).withPads v.pads).write) +
      (((v.multisets ctx.plan.toGeometry).withPads v.pads).read +
        ((v.multisets ctx.plan.toGeometry).withPads v.pads).final), τ.Small ctx.plan.toGeometry := by
  intro τ hτ
  have positive : 0 < ctx.plan.cells := by
    rw [← valid.exactCover]
    exact Nat.mul_pos valid.positive.2.2.1 valid.positive.2.1
  have all : ∀ σ ∈ (v.multisets ctx.plan.toGeometry).all, σ.Small ctx.plan.toGeometry :=
    segmentMultisets_small valid.toValid closes.rows (by simp [closes.length])
  simp only [Multisets.withPads, Multiset.mem_add] at hτ
  have pad : ∀ σ ∈ Multiset.replicate v.pads padTuple, σ.Small ctx.plan.toGeometry := by
    intro σ hσ
    rw [Multiset.eq_of_mem_replicate hσ]
    exact padTuple_small positive
  unfold Multisets.all at all
  simp only [Multiset.mem_add] at all
  rcases hτ with (hτ | hτ | hτ) | (hτ | hτ) | hτ
  · exact all τ (Or.inl (Or.inr hτ))
  · exact all τ (Or.inl (Or.inl (Or.inr hτ)))
  · exact pad τ hτ
  · exact all τ (Or.inl (Or.inl (Or.inl hτ)))
  · exact pad τ hτ
  · exact all τ (Or.inr hτ)

/-- `Finset.mem_filter` for any decision instance: the filters of the retry
count use classical decisions that instance search does not rebuild. -/
theorem mem_filter_any {α : Type} {p : α → Prop} {inst : DecidablePred p}
    {s : Finset α} {a : α} : a ∈ @Finset.filter α p inst s ↔ a ∈ s ∧ p a :=
  Finset.mem_filter

end Segment

section Copies

variable {K Digest : Type} [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] {q : ℕ}
  [CharP K q] {copies : ℕ}

/-- The fingerprint bound for one segment of the challenge game with independent copies, the
fingerprint over `Fin copies → K`: `Pr[Err] ≤ (m_mem / |K|)^copies + Pr[Err and the retry
disagrees]`, and every disagreeing pair gives a collision among the two calls' chain inputs. -/
theorem segment_fingerprint_bound {ctx : Context (Fin copies → K) Digest} (valid : ctx.plan.Valid)
    (fits : ctx.plan.FitsWord q) (inp : EtaInput Digest) (k : ℕ)
    {Coins : Type} [Fintype Coins]
    (play : (Fin copies → K) × Coins → Option (List StepRecords))
    (closes : ∀ c z, play c = some z → (inp.view k z).ClosesAt ctx c.1) :
    ((errors play fun z => ¬ ((inp.view k z).multisets ctx.plan.toGeometry).Balanced).card : ℚ≥0) /
        Fintype.card ((Fin copies → K) × Coins) ≤
      ((ctx.plan.maxTuples : ℚ≥0) / Fintype.card K) ^ copies +
        ((disagreements play fun z => ¬ ((inp.view k z).multisets ctx.plan.toGeometry).Balanced).card :
            ℚ≥0) /
          ((Fintype.card ((Fin copies → K) × Coins) : ℚ≥0) * (successes play).card) ∧
      ∀ q ∈ disagreements play (fun z => ¬ ((inp.view k z).multisets ctx.plan.toGeometry).Balanced),
        ∃ z z', play q.1 = some z ∧ play q.2 = some z' ∧
          CollisionIn ctx.hash ((inp.view k z).chainInputs ctx) ((inp.view k z').chainInputs ctx) := by
  refine ⟨(retry_frequency play (fun z => ¬ ((inp.view k z).multisets ctx.plan.toGeometry).Balanced)
    (bound := ctx.plan.maxTuples ^ copies * Fintype.card Coins)
    fun z bad => ?_).trans (add_le_add ?_ le_rfl), fun q hq => ?_⟩
  · by_cases hit : ∃ c, play c = some z
    · obtain ⟨c₀, hc₀⟩ := hit
      have size := segment_multisets_card valid (closes c₀ z hc₀)
      have small := segment_multisets_small valid (closes c₀ z hc₀)
      have unbalanced : (((inp.view k z).multisets ctx.plan.toGeometry).withPads
            (inp.view k z).pads).initial +
          (((inp.view k z).multisets ctx.plan.toGeometry).withPads (inp.view k z).pads).write ≠
        (((inp.view k z).multisets ctx.plan.toGeometry).withPads (inp.view k z).pads).read +
          (((inp.view k z).multisets ctx.plan.toGeometry).withPads (inp.view k z).pads).final :=
        fun balanced => bad ((Multisets.withPads_balanced _ _).mp balanced)
      refine (Finset.card_le_card (t := BadChallenges (E := Fin copies → K) ctx.plan.toGeometry
          ((((inp.view k z).multisets ctx.plan.toGeometry).withPads (inp.view k z).pads).initial +
            (((inp.view k z).multisets ctx.plan.toGeometry).withPads (inp.view k z).pads).write)
          ((((inp.view k z).multisets ctx.plan.toGeometry).withPads (inp.view k z).pads).read +
            (((inp.view k z).multisets ctx.plan.toGeometry).withPads (inp.view k z).pads).final) ×ˢ
          (Finset.univ : Finset Coins)) fun c hc => ?_).trans ?_
      · have product := (productEq_iff _ c.1 _).1 (closes c z (mem_filter_any.1 hc).2).products
        exact Finset.mem_product.2
          ⟨Finset.mem_filter.2 ⟨Finset.mem_univ _, product⟩, Finset.mem_univ _⟩
      rw [Finset.card_product, Finset.card_univ]
      exact Nat.mul_le_mul_right _ (copiesBadChallenges_card fits unbalanced small size.1 size.2)
    · refine (Finset.card_eq_zero.2 (Finset.eq_empty_of_forall_notMem fun c hc => ?_)).trans_le
        (Nat.zero_le _)
      exact hit ⟨c, (mem_filter_any.1 hc).2⟩
  · simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin]
    push_cast
    rcases Nat.eq_zero_or_pos (Fintype.card Coins) with empty | hCoins
    · simp [empty]
    have hK : (0 : ℚ≥0) < Fintype.card K := by exact_mod_cast Fintype.card_pos
    have hCoins : (0 : ℚ≥0) < Fintype.card Coins := by exact_mod_cast hCoins
    rw [div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
    exact le_of_eq (by ring)
  · obtain ⟨pair, differ⟩ := mem_filter_any.1 hq
    obtain ⟨err, succ⟩ := Finset.mem_product.1 pair
    obtain ⟨-, z, hz, -⟩ := mem_filter_any.1 err
    obtain ⟨z', hz'⟩ := Option.isSome_iff_exists.1 (mem_filter_any.1 succ).2
    refine ⟨z, z', hz, hz', ?_⟩
    refine (records_eq_or_collision (closes _ _ hz) (closes _ _ hz') rfl).resolve_left
      fun same => ?_
    exact differ (by rw [hz, hz']; exact congrArg some same)

end Copies

end ProtogaLattice.Protocols.Memory
