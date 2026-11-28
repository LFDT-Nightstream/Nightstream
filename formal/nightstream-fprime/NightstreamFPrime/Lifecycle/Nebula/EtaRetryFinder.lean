import NightstreamFPrime.Lifecycle.Nebula.EtaRound

/-! The memory retry term of SPEC.md section 7.3, reduced to one rerun at the chosen input. -/

set_option autoImplicit false

namespace NightstreamFPrime.Lifecycle.Nebula.EtaRound

open NightstreamFPrime.Spec NightstreamFPrime.Spec.Nebula NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd NightstreamFPrime.Lifecycle.Nebula.EtaOracle
open scoped BigOperators
open scoped NightstreamFPrime.Spec.FieldExtensionRing
open Classical

private abbrev Call := (K × K) × Unit

variable {p : Plan} {app : PortApp p.toGeometry} {Sample : Type} {x : Experiment app.width Sample}

private noncomputable def pairs (c : OracleComp Point (K × K) Sample) (pt : Point) (o : Oracle) :=
  disagreements (play app x c pt o) (UnbalancedAt (p := p) pt)

private noncomputable def pairChance (c : OracleComp Point (K × K) Sample) (pt : Point) (o : Oracle) : ℝ :=
  ((pairs (x := x) c pt o).card : ℝ) / (Fintype.card Call : ℝ)^2

private theorem pair_eq_expect {A : Type} [Fintype A] (s : Finset ((A × Unit) × (A × Unit))) :
    (s.card : ℝ) / (Fintype.card (A × Unit) : ℝ)^2 =
      𝔼 a : A, 𝔼 b : A × Unit, if ((a, ()), b) ∈ s then (1 : ℝ) else 0 := by
  have pairsum : (s.card : ℝ) = ∑ ab : (A × Unit) × (A × Unit), if ab ∈ s then (1 : ℝ) else 0 := by simp
  rw [pairsum, Fintype.sum_prod_type, Fintype.sum_prod_type]
  simp only [Fintype.expect_eq_sum_div_card, Finset.sum_div, Fintype.card_prod, Fintype.card_unit,
    Nat.mul_one, Fintype.sum_unique]
  apply Finset.sum_congr rfl; intro i _
  apply Finset.sum_congr rfl; intro j _
  ring

private theorem return_of_success {C R : Type} [Fintype C] {f : C → Option R} {a : C}
    (mem : a ∈ successes f) : (f a).isSome = true :=
  (Finset.mem_filter.mp mem).2

private theorem err_of_pair {C R : Type} [Fintype C] {f : C → Option R} {bad : R → Prop} {a b : C}
    (mem : (a,b) ∈ disagreements f bad) : ∃ r, f a = some r ∧ bad r :=
  (Finset.mem_filter.mp (Finset.mem_product.mp (Finset.mem_filter.mp mem).1).1).2

private theorem succ_of_pair {C R : Type} [Fintype C] {f : C → Option R} {bad : R → Prop} {a b : C}
    (mem : (a,b) ∈ disagreements f bad) : (f b).isSome = true ∧ f a ≠ f b :=
  ⟨return_of_success (Finset.mem_product.mp (Finset.mem_filter.mp mem).1).2, (Finset.mem_filter.mp mem).2⟩

attribute [local irreducible] Hit records chosen successes disagreements play

private theorem unqueried_update (c : OracleComp Point (K × K) Sample) (pt : Point) (o : Oracle)
    (b : K × K) (absent : pt ∉ c.queries o) :
    c.run (Function.update o pt b) = c.run o ∧ c.queries (Function.update o pt b) = c.queries o := by
  induction c with
  | done => exact ⟨rfl, rfl⟩
  | query asked next ih =>
    simp only [OracleComp.queries, List.mem_cons, not_or] at absent
    have agree := Function.update_of_ne (Ne.symm absent.1) b o
    simpa only [OracleComp.run, OracleComp.queries, agree, List.cons.injEq, true_and] using ih (o asked) absent.2

private theorem pair_hits (c : OracleComp Point (K × K) Sample) (pt : Point) (o : Oracle) (a b : Call)
    (wins : (a,b) ∈ pairs (x := x) c pt o) :
    Hit app x c pt (Function.update o pt a.1) ∧ Hit app x c pt (Function.update o pt b.1) ∧
      c.run (Function.update o pt a.1) ≠ c.run (Function.update o pt b.1) := by
  change (a,b) ∈ disagreements _ _ at wins
  obtain ⟨r, ha, _⟩ := @err_of_pair Call (List StepRecords) _ (play app x c pt o) (UnbalancedAt (p := p) pt) a b wins
  obtain ⟨hb, diff⟩ := @succ_of_pair Call (List StepRecords) _ (play app x c pt o) (UnbalancedAt (p := p) pt) a b wins
  by_cases ah : Hit app x c pt (Function.update o pt a.1)
  · by_cases bh : Hit app x c pt (Function.update o pt b.1)
    · refine ⟨ah, bh, fun same => diff ?_⟩
      simp only [play, ite_eq_left ah, ite_eq_left bh, records, same]
    · simp only [play, ite_eq_right bh, Option.isSome_none, Bool.false_eq_true] at hb
  · simp only [play, ite_eq_right ah, reduceCtorEq] at ha

private theorem pair_queried (c : OracleComp Point (K × K) Sample) (pt : Point) (o : Oracle) (a b : Call)
    (wins : (a,b) ∈ pairs (x := x) c pt o) : pt ∈ c.queries o := by
  by_contra absent
  exact (pair_hits c pt o a b wins).2.2 (((unqueried_update c pt o a.1 absent).1).trans
    (unqueried_update c pt o b.1 absent).1.symm)

private theorem small_ratio {a s d : ℕ} (ha : 0 < a) (hp : 0 < s) (dp : d ≤ s*s)
    {t : ℝ} (ht : 0 < t) :
    (d : ℝ) / ((a : ℝ)*s) ≤ t + (d / (a : ℝ)^2) / (4*t) := by
  have ha' : (0 : ℝ) < a := by exact_mod_cast ha
  have hs' : (0 : ℝ) < s := by exact_mod_cast hp
  have hd : (d : ℝ) ≤ (s : ℝ)^2 := by exact_mod_cast (by simpa [pow_two] using dp : d ≤ s^2)
  have sq : ((d : ℝ) / ((a : ℝ)*s))^2 ≤ d / (a : ℝ)^2 := by
    rw [div_pow, mul_pow, ← div_div]
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    field_simp
    nlinarith [mul_nonneg (show (0:ℝ) ≤ d from Nat.cast_nonneg _) (sub_nonneg.mpr hd)]
  have h := sq_nonneg ((d : ℝ) / ((a : ℝ)*s) - 2*t)
  have upper : (d : ℝ) / ((a : ℝ)*s) - t ≤ (d / (a : ℝ)^2) / (4*t) := by
    apply (le_div_iff₀ (by positivity)).2
    nlinarith
  linarith

private theorem card_pairs {C R : Type} [Fintype C] (f : C → Option R) (bad : R → Prop) :
    (disagreements f bad).card ≤ (successes f).card * (successes f).card := by
  classical
  calc
    _ ≤ (errors f bad ×ˢ successes f).card := by
      unfold disagreements; exact Finset.card_le_card (Finset.filter_subset _ _)
    _ ≤ _ := by rw [Finset.card_product]; exact Nat.mul_le_mul_right _ (Finset.card_le_card (errors_subset_successes f _))

private theorem retry_le_pair (c : OracleComp Point (K × K) Sample) (pt : Point) (o : Oracle)
    (t : ℝ) (ht : 0 < t) :
    retryChance app x c pt o ≤ (if pt ∈ c.queries o then t else 0) +
      pairChance (x := x) c pt o / (4*t) := by
  let f := play app x c pt o
  let s := (successes f).card
  let d := (pairs (x := x) c pt o).card
  let a := Fintype.card Call
  have dp : d ≤ s*s := card_pairs f _
  change (d : ℝ) / ((a : ℝ)*s) ≤ _ + (d / (a : ℝ)^2) / (4*t)
  rcases Nat.eq_zero_or_pos d with hz | hp
  · rw [hz]; push_cast
    simp only [zero_div, add_zero]; split <;> positivity
  · obtain ⟨⟨u,v⟩, pair⟩ := Finset.card_pos.mp hp
    rw [ite_eq_left (pair_queried c pt o u v pair)]
    exact small_ratio Fintype.card_pos (Nat.pos_of_ne_zero fun h => by simp [h] at dp; omega) dp ht

private noncomputable def pointWin (c : OracleComp Point (K × K) Sample) (pt : Point)
    (o : Oracle) (b : Call) : ℝ :=
  if ((o pt, ()), b) ∈ pairs (x := x) c pt o then 1 else 0

private theorem pairs_update (c : OracleComp Point (K × K) Sample) (pt : Point) (o : Oracle) (a : K × K) :
    pairs (x := x) c pt (Function.update o pt a) = pairs (x := x) c pt o := by
  have h : play app x c pt (Function.update o pt a) = play app x c pt o := by
    funext b; simp only [play, Function.update_idem]
  unfold pairs
  rw [h]

attribute [local irreducible] pairs pointWin pairChance

private theorem expect_pair (c : OracleComp Point (K × K) Sample) (pt : Point) :
    (𝔼 o : Oracle, pairChance (x := x) c pt o) = 𝔼 o : Oracle, 𝔼 b, pointWin (x := x) c pt o b := by
  trans 𝔼 o : Oracle, 𝔼 a : K × K, 𝔼 b : Call, pointWin (x := x) c pt (Function.update o pt a) b
  · refine Finset.expect_congr rfl fun o _ => ?_
    unfold pairChance
    rw [pair_eq_expect (A := K × K)]
    refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun b _ => ?_
    rw [pointWin, pairs_update, Function.update_self]
    split_ifs <;> rfl
  · exact (expect_update pt (fun o : Oracle => 𝔼 b : Call, pointWin (x := x) c pt o b)).symm

private theorem pointWin_off (c : OracleComp Point (K × K) Sample) (pt : Point) (o : Oracle)
    (b : Call) (away : pt ≠ chosen app x (c.run o)) : pointWin (x := x) c pt o b = 0 := by
  unfold pointWin
  apply ite_eq_right
  intro wins
  unfold pairs at wins
  have returned : ∃ r, play app x c pt o (o pt, ()) = some r ∧ UnbalancedAt (p := p) pt r :=
    @err_of_pair Call (List StepRecords) _ (play app x c pt o) (UnbalancedAt (p := p) pt) (o pt, ()) b wins
  have hit : Hit app x c pt o := by
    by_contra miss
    obtain ⟨r, hr, _⟩ := returned
    rw [play, Function.update_eq_self, ite_eq_right miss] at hr
    contradiction
  unfold Hit at hit
  exact away (by simpa only [chosen] using hit.1.symm)

def TwoRunDisagreement (c : OracleComp Point (K × K) Sample) (o : Oracle) (fresh : K × K) : Prop :=
  let pt := chosen app x (c.run o)
  ((o pt, ()), (fresh, ())) ∈ pairs (x := x) c pt o

theorem twoRun_disagreement_collision (valid : p.Valid) (c : OracleComp Point (K × K) Sample)
    (o : Oracle) (fresh : K × K) (wins : TwoRunDisagreement (x := x) c o fresh) :
    let pt := chosen app x (c.run o)
    let inputs := fun oracle => ((inputOf pt).view 0 (records app x c oracle)).chainInputs (context p)
    ∃ a ∈ inputs o, ∃ b ∈ inputs (Function.update o pt fresh), TranscriptCollision (blocks a) (blocks b) := by
  let pt := chosen app x (c.run o)
  change ((o pt, ()), (fresh, ())) ∈ pairs (x := x) c pt o at wins
  unfold pairs at wins
  obtain ⟨z, z', firstPlay, secondPlay, collision⟩ :=
    retry_collision (app := app) (x := x) valid c pt o _ wins
  simp only [play, Function.update_eq_self] at firstPlay secondPlay
  split at firstPlay <;> simp_all only [Option.some.injEq, reduceCtorEq]
  split at secondPlay <;> simp_all only [Option.some.injEq, reduceCtorEq]
  subst_vars
  exact collision

noncomputable def twoRunChance {queries : ℕ} (sampler : EtaSampler Sample queries) : ℝ :=
  𝔼 coin, 𝔼 o : Oracle, 𝔼 b : (K × K) × Unit,
    if TwoRunDisagreement (x := x) (sampler.run coin) o b.1 then 1 else 0

def QueriedHit (c : OracleComp Point (K × K) Sample) (o : Oracle) : Prop :=
  let pt := chosen app x (c.run o)
  pt ∈ c.queries o ∧ Hit app x c pt o

private theorem win_requires_change (c : OracleComp Point (K × K) Sample) (o : Oracle) (b : Call)
    (wins : TwoRunDisagreement (x := x) c o b.1) :
    QueriedHit (x := x) c o ∧ b ≠ (o (chosen app x (c.run o)), ()) := by
  let pt := chosen app x (c.run o)
  change ((o pt, ()), (b.1, ())) ∈ pairs (x := x) c pt o at wins
  obtain ⟨hit, _, distinct⟩ := pair_hits c pt o _ _ wins
  refine ⟨⟨pair_queried c pt o _ _ wins, ?_⟩, ?_⟩
  · simpa only [Function.update_eq_self] using hit
  · rintro rfl
    exact distinct rfl

private theorem change_chance {A : Type} [Fintype A] [Nonempty A] [DecidableEq A] (a : A) :
    (𝔼 b, if b ≠ a then (1 : ℝ) else 0) = 1 - 1 / (Fintype.card A : ℝ) := by
  rw [Fintype.expect_eq_sum_div_card, Finset.sum_boole, Finset.filter_ne',
    Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Nat.cast_sub (Fintype.card_pos : 0 < Fintype.card A),
    Nat.cast_one, sub_div, div_self (by exact_mod_cast Fintype.card_pos.ne')]

private theorem selected_change {A : Type} [Fintype A] [Nonempty A] [DecidableEq A] (a : A)
    (hit : Prop) (win : A → Prop) (requires : ∀ b, win b → hit ∧ b ≠ a) :
    (𝔼 b, if win b then (1 : ℝ) else 0) ≤
      (if hit then 1 else 0) * (1 - 1 / (Fintype.card A : ℝ)) := by
  by_cases h : hit
  · rw [ite_eq_left h, one_mul, ← change_chance a]
    refine Finset.expect_le_expect fun b _ => ?_
    by_cases w : win b
    · rw [ite_eq_left w, ite_eq_left (requires b w).2]
    · rw [ite_eq_right w]
      split <;> norm_num
  · rw [ite_eq_right h, zero_mul]
    apply Finset.expect_le Finset.univ_nonempty fun b _ => ?_
    rw [ite_eq_right fun w => h (requires b w).1]

private theorem sampled_change {C O A : Type} [Fintype C] [Fintype O] [Fintype A]
    [Nonempty A] [DecidableEq A] (old : C → O → A) (hit : C → O → Prop)
    (win : C → O → A → Prop) (requires : ∀ c o a, win c o a → hit c o ∧ a ≠ old c o) :
    (𝔼 c, 𝔼 o, 𝔼 a, if win c o a then (1 : ℝ) else 0) ≤
      (𝔼 c, 𝔼 o, if hit c o then 1 else 0) * (1 - 1 / (Fintype.card A : ℝ)) := by
  rw [Finset.expect_mul]
  refine Finset.expect_le_expect fun c _ => ?_
  rw [Finset.expect_mul]
  exact Finset.expect_le_expect fun o _ => selected_change _ _ _ (requires c o)

private theorem card_eta_call : Fintype.card Call = fieldModulus^4 := by
  rw [Fintype.card_prod, Fintype.card_unit, Nat.mul_one, Fintype.card_prod, FieldExtensionRing.card_K]
  ring

theorem twoRunChance_le_queriedHit {q : ℕ} (sampler : EtaSampler Sample q) :
    twoRunChance (x := x) sampler ≤
      (𝔼 coin, 𝔼 o : Oracle, if QueriedHit (x := x) (sampler.run coin) o then (1 : ℝ) else 0) *
        (1 - 1 / (fieldModulus : ℝ)^4) := by
  have bound := sampled_change (C := sampler.Coins) (O := Oracle) (A := Call)
    (fun coin o => (o (chosen app x ((sampler.run coin).run o)), ()))
    (fun coin o => QueriedHit (x := x) (sampler.run coin) o)
    (fun coin o b => TwoRunDisagreement (x := x) (sampler.run coin) o b.1)
    (fun coin o => win_requires_change (x := x) (sampler.run coin) o)
  rw [card_eta_call, Nat.cast_pow] at bound
  exact bound

private theorem pointWin_chosen (c : OracleComp Point (K × K) Sample) (o : Oracle) (b : Call) :
    pointWin (x := x) c (chosen app x (c.run o)) o b =
      if TwoRunDisagreement (x := x) c o b.1 then 1 else 0 := by
  obtain ⟨b, ⟨⟩⟩ := b
  unfold pointWin TwoRunDisagreement
  dsimp only
  split_ifs <;> rfl

private theorem pair_sum (c : OracleComp Point (K × K) Sample) :
    (∑ pt, 𝔼 o : Oracle, pairChance (x := x) c pt o) =
      𝔼 o : Oracle, 𝔼 b, pointWin (x := x) c (chosen app x (c.run o)) o b := by
  simp_rw [expect_pair]
  rw [← Finset.expect_sum_comm]
  refine Finset.expect_congr rfl fun o _ => ?_
  rw [← Finset.expect_sum_comm]
  exact Finset.expect_congr rfl fun b _ =>
    Finset.sum_eq_single _ (fun pt _ away => pointWin_off c pt o b away) (by simp)

noncomputable def recordClasses (c : OracleComp Point (K × K) Sample) (pt : Point) (o : Oracle) :=
  let f := play app x c pt o
  (successes f).image f

private theorem closing_fiber_card {E D : Type} [CommRing E] [IsDomain E] [Fintype E] [DecidableEq E]
    [CharP E fieldModulus] {ctx : Context E D} (valid : ctx.plan.Valid) (inp : EtaInput D)
    (f : (E × E) × Unit → Option (List StepRecords)) (z : List StepRecords)
    (unbalanced : ¬ ((inp.view 0 z).multisets ctx.plan.toGeometry).Balanced)
    (closes : ∀ b, f b = some z → (inp.view 0 z).ClosesAt ctx b.1)
    {a : (E × E) × Unit} (occurs : f a = some z) :
    (Finset.univ.filter fun b => f b = some z).card ≤ 2 * ctx.plan.maxTuples * Fintype.card E := by
  let m := (inp.view 0 z).multisets ctx.plan.toGeometry
  have sizes := segment_multisets_card valid (closes _ occurs)
  have roots := badChallenges_card (E := E) unbalanced (segment_multisets_small valid (closes _ occurs))
    sizes.1 sizes.2
  refine (Finset.card_le_card (t := BadChallenges (E := E)
    (m.initial + m.write) (m.read + m.final) ×ˢ (Finset.univ : Finset Unit)) ?_).trans ?_
  · intro b hb
    have h := (closes b (Finset.mem_filter.mp hb).2).products
    exact Finset.mem_product.mpr ⟨Finset.mem_filter.mpr
      ⟨Finset.mem_univ _, (productEq_iff b.1 _).mp h⟩, Finset.mem_univ _⟩
  · simpa only [Finset.card_product, Finset.card_univ, Fintype.card_unit, Nat.mul_one] using roots

private theorem record_fiber_card (valid : p.Valid) (c : OracleComp Point (K × K) Sample)
    (pt : Point) (o : Oracle) (r : Option (List StepRecords))
    (reachable : r ∈ recordClasses (x := x) c pt o) :
    (Finset.univ.filter fun a : Call => play app x c pt o a = r).card ≤
      2 * p.maxTuples * Fintype.card K := by
  obtain ⟨a, ha, rfl⟩ := Finset.mem_image.mp reachable
  have someA := return_of_success ha
  cases ret : play app x c pt o a with
  | none => simp only [ret, Option.isSome_none, Bool.false_eq_true] at someA
  | some z =>
    exact closing_fiber_card (ctx := context p) valid (inputOf pt) _ z
      (play_closes valid c pt o a z ret).2 (fun b h => (play_closes valid c pt o b z h).1) ret

private theorem disagreement_class_card {C R : Type} [Fintype C] [DecidableEq (Option R)] (f : C → Option R) (bad : R → Prop)
    (B : ℕ) (bounded : ∀ r ∈ (successes f).image f, (Finset.univ.filter fun a => f a = r).card ≤ B) :
    (disagreements f bad).card ≤ B^2 * ((successes f).image f).offDiag.card := by
  let pack := fun ab : C × C => (f ab.1, f ab.2)
  apply Finset.card_le_mul_card_image_of_maps_to (f := pack)
  · intro ab hab
    simp only [disagreements, Finset.mem_filter] at hab
    obtain ⟨membership, different⟩ := hab
    obtain ⟨ha, hb⟩ := Finset.mem_product.mp membership
    exact Finset.mem_offDiag.mpr ⟨Finset.mem_image_of_mem _ (errors_subset_successes _ _ ha),
      Finset.mem_image_of_mem _ hb, different⟩
  · intro rs hrs
    let fiber := fun r => Finset.univ.filter fun b : C => f b = r
    have h₁ := bounded rs.1 (Finset.mem_offDiag.mp hrs).1
    have h₂ := bounded rs.2 (Finset.mem_offDiag.mp hrs).2.1
    refine (Finset.card_le_card (t := fiber rs.1 ×ˢ fiber rs.2) ?_).trans ?_
    · intro ab hab
      have h : pack ab = rs := (Finset.mem_filter.mp hab).2
      exact Finset.mem_product.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, congrArg Prod.fst h⟩,
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, congrArg Prod.snd h⟩⟩
    · rw [Finset.card_product, pow_two]
      exact Nat.mul_le_mul h₁ h₂

private theorem pair_class_card (valid : p.Valid) (c : OracleComp Point (K × K) Sample)
    (pt : Point) (o : Oracle) :
    (pairs (x := x) c pt o).card ≤ (2 * p.maxTuples * Fintype.card K)^2 *
      (recordClasses (x := x) c pt o).offDiag.card := by
  unfold pairs recordClasses
  exact disagreement_class_card (play app x c pt o) (UnbalancedAt (p := p) pt)
    (2 * p.maxTuples * Fintype.card K) (record_fiber_card (x := x) valid c pt o)

private theorem pair_le_classes (valid : p.Valid) (c : OracleComp Point (K × K) Sample)
    (pt : Point) (o : Oracle) :
    pairChance (x := x) c pt o ≤
      (if pt ∈ c.queries o then ((recordClasses (x := x) c pt o).offDiag.card : ℝ) else 0) *
      (2 * (p.maxTuples : ℝ) / (fieldModulus ^ 2 : ℕ))^2 := by
  unfold pairChance
  by_cases asked : pt ∈ c.queries o
  · rw [ite_eq_left asked]
    have count : ((pairs (x := x) c pt o).card : ℝ) ≤
        ((2 * p.maxTuples * Fintype.card K : ℕ) : ℝ)^2 *
          ((recordClasses (x := x) c pt o).offDiag.card : ℝ) := by
      exact_mod_cast pair_class_card (x := x) valid c pt o
    have card := NightstreamFPrime.Spec.FieldExtensionRing.card_K
    have domain : Fintype.card Call = Fintype.card K * Fintype.card K := by
      rw [Fintype.card_prod, Fintype.card_unit, Nat.mul_one, Fintype.card_prod]
    rw [domain, card]
    rw [card] at count
    push_cast at count ⊢
    refine (div_le_div_of_nonneg_right count (sq_nonneg _)).trans_eq ?_
    have positive : (fieldModulus : ℝ) ≠ 0 := by exact_mod_cast (by decide : fieldModulus ≠ 0)
    field_simp
  · have empty : pairs (x := x) c pt o = ∅ := Finset.eq_empty_of_forall_notMem
      fun ab h => asked (pair_queried c pt o ab.1 ab.2 h)
    simp only [empty, Finset.card_empty, Nat.cast_zero, zero_div, ite_eq_right asked, zero_mul, le_refl]

private theorem sum_mem_trace {P : Type} [Fintype P] [DecidableEq P] (trace : List P) (f : P → ℝ) :
    (∑ pt, if pt ∈ trace then f pt else 0) = ∑ pt ∈ trace.toFinset, f pt := by
  rw [← Finset.sum_filter]
  have same : Finset.univ.filter (fun pt => pt ∈ trace) = trace.toFinset := by ext; simp
  rw [same]

theorem twoRunChance_le_recordClasses (valid : p.Valid) {q : ℕ} (sampler : EtaSampler Sample q) :
    twoRunChance (x := x) sampler ≤
      (𝔼 coin, 𝔼 o : Oracle, ∑ pt ∈ ((sampler.run coin).queries o).toFinset,
        ((recordClasses (x := x) (sampler.run coin) pt o).offDiag.card : ℝ)) *
      (2 * (p.maxTuples : ℝ) / (fieldModulus ^ 2 : ℕ))^2 := by
  unfold twoRunChance
  simp_rw [← pointWin_chosen, ← pair_sum]
  rw [Finset.expect_mul]
  refine Finset.expect_le_expect fun coin _ => ?_
  rw [← Finset.expect_sum_comm, Finset.expect_mul]
  refine Finset.expect_le_expect fun o _ => ?_
  rw [Finset.sum_mul]
  calc
    _ ≤ ∑ pt, (if pt ∈ (sampler.run coin).queries o then
          ((recordClasses (x := x) (sampler.run coin) pt o).offDiag.card : ℝ) else 0) *
          (2 * (p.maxTuples : ℝ) / (fieldModulus ^ 2 : ℕ))^2 :=
      Finset.sum_le_sum fun pt _ => pair_le_classes (x := x) valid _ pt o
    _ = _ := by
      simp only [ite_mul, zero_mul]
      exact sum_mem_trace _ _

theorem twoRunChance_le_of_class_cap (valid : p.Valid) {q : ℕ} (sampler : EtaSampler Sample q)
    (limit : ℕ) (cap : ∀ coin o pt, pt ∈ (sampler.run coin).queries o →
      (recordClasses (x := x) (sampler.run coin) pt o).card ≤ limit) :
    twoRunChance (x := x) sampler ≤ ((q * (limit * (limit-1)) : ℕ) : ℝ) *
      (2 * (p.maxTuples : ℝ) / (fieldModulus ^ 2 : ℕ))^2 := by
  apply (twoRunChance_le_recordClasses (x := x) valid sampler).trans
  apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
  have per (coin : sampler.Coins) (o : Oracle) :
      (∑ pt ∈ ((sampler.run coin).queries o).toFinset,
        ((recordClasses (x := x) (sampler.run coin) pt o).offDiag.card : ℝ)) ≤
        ((q * (limit*(limit-1)) : ℕ) : ℝ) := by
    let pts := ((sampler.run coin).queries o).toFinset
    have count : pts.card ≤ q := (List.toFinset_card_le _).trans ((sampler.bounded coin).queries_length_le o)
    calc
      _ ≤ ∑ _pt ∈ pts, ((limit * (limit-1) : ℕ) : ℝ) := by
        refine Finset.sum_le_sum fun pt hpt => ?_
        have n := cap coin o pt (List.mem_toFinset.mp hpt)
        rw [Finset.offDiag_card, ← Nat.mul_sub_one]
        exact_mod_cast Nat.mul_le_mul n (Nat.sub_le_sub_right n 1)
      _ = ((pts.card * (limit*(limit-1)) : ℕ) : ℝ) := by simp
      _ ≤ _ := by exact_mod_cast Nat.mul_le_mul_right _ count
  simpa only [Finset.expect_const Finset.univ_nonempty] using Finset.expect_le_expect
    (s := Finset.univ) fun coin _ => Finset.expect_le_expect (s := Finset.univ) fun o _ => per coin o

private theorem cutoff_line_sum (c : OracleComp Point (K × K) Sample)
    (t : ℝ) (ht : 0 < t) :
    (∑ pt, 𝔼 o : Oracle, retryChance app x c pt o) ≤
      (𝔼 o : Oracle, ((c.queries o).toFinset.card : ℝ)) * t +
        (𝔼 o : Oracle, 𝔼 b, pointWin (x := x) c (chosen app x (c.run o)) o b) / (4*t) := by
  let visits := fun pt (o : Oracle) => if pt ∈ c.queries o then (1 : ℝ) else 0
  calc
    _ ≤ ∑ pt, 𝔼 o : Oracle, (visits pt o * t + pairChance (x := x) c pt o / (4*t)) := by
      refine Finset.sum_le_sum fun pt _ => Finset.expect_le_expect fun o _ => ?_
      simpa [visits, ite_mul] using retry_le_pair c pt o t ht
    _ = (𝔼 o : Oracle, ∑ pt, visits pt o)*t + (∑ pt, 𝔼 o : Oracle, pairChance (x := x) c pt o)/(4*t) := by
      simp only [Finset.expect_add_distrib, Finset.sum_add_distrib, Finset.expect_sum_comm,
        Finset.sum_mul, Finset.expect_mul, div_eq_mul_inv]
    _ = _ := by
      rw [pair_sum]
      apply congrArg₂ (· + ·) _ rfl
      apply congrArg₂ (· * ·) _ rfl
      refine Finset.expect_congr rfl fun o _ => ?_
      simp only [visits, Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul, mul_one]
      apply congrArg (fun z : Finset Point => (z.card : ℝ))
      ext pt
      simp

theorem retryCollision_le_distinct {q : ℕ} (sampler : EtaSampler Sample q) (t : ℝ) (ht : 0 < t) :
    sampler.retryCollision app x ≤
      (𝔼 coin, 𝔼 o : Oracle, (((sampler.run coin).queries o).toFinset.card : ℝ)) * t +
        twoRunChance (x := x) sampler / (4*t) := by
  unfold EtaSampler.retryCollision twoRunChance
  simp_rw [← pointWin_chosen]
  simpa only [Finset.expect_add_distrib, Finset.expect_div, Finset.expect_mul] using
    Finset.expect_le_expect (s := Finset.univ) (fun coin _ => cutoff_line_sum (x := x) _ t ht)

theorem retryCollision_le_twoRun {q : ℕ} (sampler : EtaSampler Sample q) (t : ℝ) (ht : 0 < t) :
    sampler.retryCollision app x ≤ q * t + twoRunChance (x := x) sampler / (4*t) := by
  apply (retryCollision_le_distinct (x := x) sampler t ht).trans
  gcongr
  apply (Finset.expect_le_expect fun coin _ => Finset.expect_le_expect fun o _ =>
    (show ((((sampler.run coin).queries o).toFinset.card : ℕ) : ℝ) ≤ q by
      exact_mod_cast (List.toFinset_card_le _).trans ((sampler.bounded coin).queries_length_le o))).trans
  simp

theorem retryCollision_le_of_twoRun {q : ℕ} (sampler : EtaSampler Sample q) {ε : ℝ}
    (positive : 0 < ε) (bound : twoRunChance (x := x) sampler * q ≤ ε^2) :
    sampler.retryCollision app x ≤ ε := by
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · let P := twoRunChance (x := x) sampler
    let t := (|P| + 1)/(4*ε)
    have ht : 0 < t := by dsimp [t]; positivity
    have h := retryCollision_le_twoRun (x := x) sampler t ht
    simp only [Nat.cast_zero, zero_mul, zero_add] at h
    apply h.trans ((div_le_iff₀ (by positivity : 0 < 4*t)).2 ?_)
    calc
      P ≤ |P| + 1 := by linarith [le_abs_self P]
      _ = ε * (4*t) := by dsimp [t]; field_simp
  · have hq' : (0 : ℝ) < q := by exact_mod_cast hq
    have ht : 0 < ε / (2*q) := by positivity
    apply (retryCollision_le_twoRun (x := x) sampler (ε/(2*q)) ht).trans
    field_simp
    nlinarith

theorem closing_chainInputs_length {v : SegmentView Digest} {η : K × K}
    (closes : v.ClosesAt (context p) η) :
    (v.chainInputs (context p)).length = 3*(p.n+1) := by
  have h := closes.length
  change v.records.length = p.n at h
  simp [SegmentView.chainInputs, Nebula.chainInputs, SegmentView.opsLanes, SegmentView.initialLanes,
    SegmentView.finalLanes, h, List.length_zipWith]
  omega

theorem twoRun_etaQueries {q : ℕ} (c : OracleComp Point (K × K) Sample) (bounded : c.QueryBound q)
    (o : Oracle) (b : K × K) :
    let checked := c.thenQuery (chosen app x)
    (checked.queries o).length +
      (checked.queries (Function.update o (chosen app x (c.run o)) b)).length ≤ 2*(q+1) := by
  have h := bounded.thenQuery (point := chosen app x)
  dsimp only
  have first := h.queries_length_le o
  have second := h.queries_length_le (Function.update o (chosen app x (c.run o)) b)
  omega

private theorem checked_points (c : OracleComp Point (K × K) Sample) (o : Oracle) :
    ((c.thenQuery (chosen app x)).queries o).toFinset =
      insert (chosen app x (c.run o)) (c.queries o).toFinset := by
  induction c with
  | done => simp [OracleComp.thenQuery, OracleComp.queries, OracleComp.run]
  | query asked next ih =>
    simp only [OracleComp.thenQuery, OracleComp.queries, OracleComp.run, List.toFinset_cons, ih]
    exact Finset.insert_comm _ _ _

noncomputable def twoRunPoints (c : OracleComp Point (K × K) Sample) (o : Oracle) (b : K × K) :
    Finset Point :=
  let pt := chosen app x (c.run o)
  let checked := c.thenQuery (chosen app x)
  (checked.queries o).toFinset ∪ (checked.queries (Function.update o pt b)).toFinset

theorem twoRun_distinctPoints {q : ℕ} (c : OracleComp Point (K × K) Sample) (bounded : c.QueryBound q)
    (o : Oracle) (b : K × K) :
    let pt := chosen app x (c.run o)
    let retry := Function.update o pt b
    (twoRunPoints (x := x) c o b).card ≤
      if pt ∈ c.queries o then
        if chosen app x (c.run retry) = pt then 2*q-1 else 2*q
      else q+1 := by
  let pt := chosen app x (c.run o)
  let retry := Function.update o pt b
  let first := (c.queries o).toFinset
  let second := (c.queries retry).toFinset
  have ha : first.card ≤ q := (List.toFinset_card_le _).trans (bounded.queries_length_le _)
  have hb : second.card ≤ q := (List.toFinset_card_le _).trans (bounded.queries_length_le _)
  unfold twoRunPoints
  simp only [checked_points]
  change (insert pt first ∪ insert (chosen app x (c.run retry)) second).card ≤ _
  by_cases asked : pt ∈ c.queries o
  · have memA : pt ∈ first := List.mem_toFinset.mpr asked
    have memB : pt ∈ second := List.mem_toFinset.mpr ((OracleComp.mem_queries_update_iff o pt b c).mpr asked)
    have inter : 0 < (first ∩ second).card := Finset.card_pos.mpr ⟨pt, Finset.mem_inter.mpr ⟨memA,memB⟩⟩
    have sum := Finset.card_union_add_card_inter first second
    rw [Finset.insert_eq_of_mem memA, ite_eq_left asked]
    split
    · rename_i same
      rw [show chosen app x (c.run retry) = pt from same, Finset.insert_eq_of_mem memB]
      omega
    · rw [Finset.union_insert]
      have extra := Finset.card_insert_le (chosen app x (c.run retry)) (first ∪ second)
      omega
  · obtain ⟨same, trace⟩ := unqueried_update c pt o b asked
    have hs : second = first := congrArg List.toFinset trace
    change c.run retry = c.run o at same
    rw [same, hs, ite_eq_right asked]
    change (insert pt first ∪ insert pt first).card ≤ q+1
    rw [Finset.union_self]
    exact (Finset.card_insert_le _ _).trans (Nat.succ_le_succ ha)

theorem twoRun_winning_points {q : ℕ} (c : OracleComp Point (K × K) Sample) (bounded : c.QueryBound q)
    (o : Oracle) (b : K × K) (wins : TwoRunDisagreement (x := x) c o b) :
    let pt := chosen app x (c.run o)
    pt ∈ c.queries o ∧ chosen app x (c.run (Function.update o pt b)) = pt ∧
      (twoRunPoints (x := x) c o b).card ≤ 2*q-1 := by
  let pt := chosen app x (c.run o)
  change ((o pt, ()), (b, ())) ∈ pairs (x := x) c pt o at wins
  have asked := pair_queried c pt o _ _ wins
  have hit := (pair_hits c pt o _ _ wins).2.1
  have same : chosen app x (c.run (Function.update o pt b)) = pt := by
    unfold Hit at hit
    simpa only [chosen] using hit.1
  have count := twoRun_distinctPoints (x := x) c bounded o b
  change _ ≤ (if pt ∈ c.queries o then if chosen app x (c.run (Function.update o pt b)) = pt
    then 2*q-1 else 2*q else q+1) at count
  exact ⟨asked, same, by simpa only [ite_eq_left asked, ite_eq_left same] using count⟩

theorem expected_retry_runs_le {q : ℕ} (sampler : EtaSampler Sample q) :
    (𝔼 coin, 𝔼 o : Oracle, ∑ pt, if Hit app x (sampler.run coin) pt o then
      retryCount (Hit app x (sampler.run coin)) pt o else 0) ≤ (q+1 : ℕ) := by
  refine (Finset.expect_le_expect fun coin _ =>
    retries_le (Hit app x (sampler.run coin)) ((sampler.bounded coin).thenQuery (point := chosen app x))
      (hit_queried (sampler.run coin))).trans ?_
  exact (Finset.expect_const Finset.univ_nonempty _).le

end NightstreamFPrime.Lifecycle.Nebula.EtaRound
