import ProtogaLattice.Foundations.Ring.Rq.Setup
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# Ideal-word padding bound for DR-011
-/

namespace ProtogaLattice.Exec.IdealDR011

open scoped BigOperators

abbrev Word := Fin (2^64)
abbrev Position := Fin 84
abbrev Stream := Position → Word
abbrev Entry := Fin 17 × Fin (2^19)
abbrev Matrix := Entry → Stream

def kept (words : List ℕ) : List ℕ := words.filter (· < Params.v1Modulus)

def words (s : Stream) : List ℕ := List.ofFn fun i => (s i).val

def rejected (s : Stream) : Finset Position :=
  Finset.univ.filter (fun i => Params.v1Modulus ≤ (s i).val)

def short : Finset Stream :=
  Finset.univ.filter (fun s => (kept (words s)).length < 64)

theorem getD_uses_padding (ws : List ℕ) :
    (∃ t : Fin 64, (kept ws)[t.val]? = none) ↔ (kept ws).length < 64 := by
  simp only [List.getElem?_eq_none_iff]
  constructor
  · rintro ⟨t,h⟩
    exact lt_of_le_of_lt h t.isLt
  · intro h
    exact ⟨⟨_, h⟩, le_rfl⟩

theorem keyElement_padding (seed : List UInt8) (i j : ℕ) (t : Fin 64)
    (h : (kept (keyStream seed i j))[t.val]? = none) :
    (keyElement Params.v1Modulus 64 seed i j).coeff t = 0 := by
  rw [coeff_keyElement]
  change Fin.ofNat _ ((kept (keyStream seed i j)).getD t.val 0) = _
  rw [List.getD_eq_getElem?_getD, h]
  rfl

theorem kept_rejected (s : Stream) : (kept (words s)).length + (rejected s).card = 84 := by
  let good := (List.finRange 84).filter (fun i => decide ((s i).val < Params.v1Modulus))
  have hlen : (kept (words s)).length = good.length := by
    simp only [kept, words, good, List.ofFn_eq_map, List.filter_map, Function.comp_def, List.length_map]
  have hfin : (List.finRange 84).toFinset = Finset.univ := by
    ext i
    simp
  have hcard : good.length = (Finset.univ.filter (fun i => (s i).val < Params.v1Modulus)).card := by
    rw [← List.toFinset_card_of_nodup ((List.nodup_finRange 84).filter _)]
    simp [List.toFinset_filter, hfin]
  rw [hlen, hcard]
  simpa [rejected, not_lt] using
    (Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset Position))
      (fun i => (s i).val < Params.v1Modulus))

def rejectWords : Finset Word :=
  Finset.Ici (⟨Params.v1Modulus, by decide⟩ : Word)

theorem rejectWords_card : rejectWords.card = 59 := by
  rw [rejectWords, Fin.card_Ici]
  decide

def rejectOn (positions : Finset Position) : Finset Stream :=
  Fintype.piFinset fun i => if i ∈ positions then rejectWords else Finset.univ

theorem mem_rejectOn (s : Stream) (positions : Finset Position) :
    s ∈ rejectOn positions ↔ positions ⊆ rejected s := by
  rw [rejectOn, Fintype.mem_piFinset]
  constructor
  · intro h i hi
    simpa [hi, rejectWords, rejected, Fin.le_def] using h i
  · intro h i
    by_cases hi : i ∈ positions
    · simpa [hi, rejectWords, rejected, Fin.le_def] using h hi
    · simp [hi]

theorem rejectOn_card (positions : Finset Position) (h : positions.card = 21) :
    (rejectOn positions).card = 59^21 * (2^64)^63 := by
  rw [rejectOn, Fintype.card_piFinset]
  simp only [apply_ite Finset.card, rejectWords_card, Finset.card_univ, Fintype.card_fin]
  rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const]
  have p : (Finset.univ.filter (· ∈ positions)) = positions := by ext; simp
  rw [p, h]
  have eq : (Finset.univ.filter (· ∉ positions)).card = 63 := by
    have sum := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset Position))
      (· ∈ positions)
    rw [p, h] at sum
    simp only [Finset.card_univ, Fintype.card_fin] at sum
    omega
  rw [eq]

theorem mem_short (s : Stream) : s ∈ short ↔ (kept (words s)).length < 64 := by
  simp only [short, Finset.mem_filter, Finset.mem_univ, true_and]

theorem card_of_rejection_cover {X I : Type} [DecidableEq X] [DecidableEq I] [Fintype I]
    (bad : Finset X) (rejectedBy : X → Finset I) (rejecting : Finset I → Finset X)
    (k bound : ℕ) (enough : ∀ x ∈ bad, k ≤ (rejectedBy x).card)
    (covered : ∀ x p, p ⊆ rejectedBy x → x ∈ rejecting p)
    (size : ∀ p, p.card = k → (rejecting p).card ≤ bound) :
    bad.card ≤ (Fintype.card I).choose k * bound := by
  let sets : Finset (Finset I) := Finset.univ.powersetCard k
  have incl : bad ⊆ sets.biUnion rejecting := by
    intro x hx
    obtain ⟨p, sub, card⟩ := Finset.exists_subset_card_eq (enough x hx)
    exact Finset.mem_biUnion.mpr
      ⟨p, Finset.mem_powersetCard.mpr ⟨Finset.subset_univ _, card⟩, covered x p sub⟩
  calc
    bad.card ≤ (sets.biUnion rejecting).card := Finset.card_le_card incl
    _ ≤ ∑ p ∈ sets, (rejecting p).card := Finset.card_biUnion_le
    _ ≤ ∑ _p ∈ sets, bound := Finset.sum_le_sum fun p hp => size p (Finset.mem_powersetCard.mp hp).2
    _ = _ := by
      have cnt : sets.card = (Fintype.card I).choose k := by
        simp only [sets, Finset.card_powersetCard, Finset.card_univ]
      simp only [Finset.sum_const, nsmul_eq_mul, cnt, Nat.cast_id]

attribute [local irreducible] short

theorem short_card : short.card ≤ (84).choose 21 * 59^21 * (2^64)^63 := by
  have h := card_of_rejection_cover short rejected rejectOn 21 (59^21 * (2^64)^63)
    (fun s hs => calc
      21 = 84 - 63 := rfl
      _ ≤ 84 - (kept (words s)).length := Nat.sub_le_sub_left (Nat.le_of_lt_succ ((mem_short s).mp hs)) _
      _ = (rejected s).card := by rw [← kept_rejected s, Nat.add_sub_cancel_left])
    (fun s ps => (mem_rejectOn s ps).mpr)
    (fun p h => (rejectOn_card p h).le)
  simpa only [Fintype.card_fin, Nat.mul_assoc] using h

def atCoordinate {E A : Type} [DecidableEq E] [Fintype E] [Fintype A]
    (event : Finset A) (e : E) : Finset (E → A) :=
  Fintype.piFinset fun j => if j = e then event else Finset.univ

theorem atCoordinate_card {E A : Type} [DecidableEq E] [Fintype E] [Fintype A]
    (event : Finset A) (e : E) :
    (atCoordinate event e).card = event.card * (Fintype.card A)^(Fintype.card E - 1) := by
  rw [atCoordinate, Fintype.card_piFinset]
  simp only [apply_ite Finset.card, Finset.card_univ]
  rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const]
  have one : Finset.univ.filter (· = e) = {e} := by ext; simp
  rw [one, Finset.card_singleton, pow_one]
  have remaining : Finset.univ.filter (· ≠ e) = ({e} : Finset E)ᶜ := by ext; simp
  rw [remaining, Finset.card_compl, Finset.card_singleton]

def anyCoordinate {E A : Type} [DecidableEq E] [Fintype E] [Fintype A]
    [DecidableEq (E → A)] (event : Finset A) : Finset (E → A) :=
  Finset.univ.biUnion (atCoordinate event)

theorem mem_anyCoordinate {E A : Type} [DecidableEq E] [Fintype E] [Fintype A]
    [DecidableEq (E → A)] (event : Finset A) (m : E → A) :
    m ∈ anyCoordinate event ↔ ∃ e, m e ∈ event := by
  simp only [anyCoordinate, Finset.mem_biUnion, Finset.mem_univ, true_and, atCoordinate, Fintype.mem_piFinset]
  constructor
  · rintro ⟨e, h⟩
    exact ⟨e, by simpa using h e⟩
  · rintro ⟨e, h⟩
    refine ⟨e, fun j => ?_⟩
    by_cases eq : j = e
    · subst j
      simpa using h
    · simp [eq]

def uniformMass {α : Type} [Fintype α] (outcomes : Finset α) : ℚ :=
  (outcomes.card : ℚ) / Fintype.card α

theorem mass_anyCoordinate {E A : Type} [DecidableEq E] [Fintype E] [Nonempty E] [Fintype A]
    [Nonempty A] [DecidableEq (E → A)] (event : Finset A) :
    uniformMass (anyCoordinate (E := E) event) ≤ (Fintype.card E : ℚ) * uniformMass event := by
  let D : ℕ := Fintype.card E
  let B : ℚ := Fintype.card A
  have count : (anyCoordinate (E := E) event).card ≤ D * event.card * (Fintype.card A)^(D-1) := by
    unfold anyCoordinate
    refine Finset.card_biUnion_le.trans ?_
    simp only [atCoordinate_card, Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Nat.mul_assoc, Nat.cast_id, D, le_refl]
  have countQ : ((anyCoordinate (E := E) event).card : ℚ) ≤ (D : ℚ) * (event.card : ℚ) * B^(D-1) := by
    dsimp only [B]
    exact_mod_cast count
  have epos : 0 < D := Fintype.card_pos
  have bpos : 0 < B := by
    dsimp only [B]
    exact_mod_cast (Fintype.card_pos : 0 < Fintype.card A)
  unfold uniformMass
  rw [show (Fintype.card (E → A) : ℚ) = B^D by simp only [Fintype.card_fun, Nat.cast_pow, B, D]]
  calc
    _ ≤ ((D : ℚ) * (event.card : ℚ) * B^(D-1)) / B^D :=
      div_le_div_of_nonneg_right countQ (by positivity)
    _ = _ := by
      conv_lhs => arg 2; rw [show D = (D-1)+1 by omega, pow_succ]
      change ((D : ℚ) * (event.card : ℚ) * B^(D-1)) / (B^(D-1)*B) =
        (D : ℚ) * ((event.card : ℚ) / B)
      field_simp [bpos.ne']

def matrixShort : Finset Matrix := anyCoordinate short

theorem mem_matrixShort (m : Matrix) :
    m ∈ matrixShort ↔ ∃ e, (kept (words (m e))).length < 64 := by
  simp only [matrixShort, mem_anyCoordinate, mem_short]

theorem mem_matrixShort_uses_padding (m : Matrix) :
    m ∈ matrixShort ↔ ∃ (e : Entry) (t : Fin 64), (kept (words (m e)))[t.val]? = none := by
  simp only [mem_matrixShort, getD_uses_padding]

theorem single_count_cancel (B C R : ℚ) (hB : B ≠ 0) :
    (C * R^21 * B^63) / B^84 = C * (R / B)^21 := by
  rw [div_pow]
  conv_lhs => arg 2; rw [show (84 : ℕ) = 21+63 by decide, pow_add]
  field_simp [hB]

theorem short_bound : uniformMass short ≤ ((84).choose 21 : ℚ) * (59 / (2^64 : ℚ))^21 := by
  unfold uniformMass
  rw [show (Fintype.card Stream : ℚ) = ((2^64 : ℚ)^84) by
    simp only [Fintype.card_fun, Fintype.card_fin, Nat.cast_pow, Nat.cast_ofNat]]
  rw [← single_count_cancel _ _ _ (by positivity)]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast short_card

theorem matrixShort_bound :
    uniformMass matrixShort ≤ (17 * 2^19 : ℚ) * ((84).choose 21 : ℚ) * (59 / (2^64 : ℚ))^21 := by
  have h := mass_anyCoordinate (E := Entry) short
  change uniformMass matrixShort ≤ (Fintype.card Entry : ℚ) * uniformMass short at h
  have cnt : (Fintype.card Entry : ℚ) = 17 * 2^19 := by
    simp only [Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat]
  rw [cnt] at h
  rw [mul_assoc]
  exact h.trans (mul_le_mul_of_nonneg_left short_bound (by positivity))

set_option exponentiation.threshold 1400 in
set_option maxRecDepth 5000 in
theorem matrixShort_lt_two_neg1132 : uniformMass matrixShort < 1 / (2^1132 : ℚ) := by
  apply matrixShort_bound.trans_lt
  have choose : (84 : ℕ).choose 21 = 32719234717090658880 := by
    rw [Nat.choose_eq_factorial_div_factorial (by decide : 21 ≤ 84)]
    decide
  rw [choose, div_pow, ← mul_div_assoc, div_lt_div_iff₀ (by positivity) (by positivity), one_mul]
  have numeric : 17 * 2^19 * 32719234717090658880 * 59^21 * 2^1132 <
      ((2^64)^21 : ℕ) := by decide
  exact_mod_cast numeric

def keepWords : Finset Word :=
  Finset.Iio (⟨Params.v1Modulus, by decide⟩ : Word)

theorem keepWords_card : keepWords.card = Params.v1Modulus := by
  rw [keepWords, Fin.card_Iio]

def maskEvent (r : Finset Position) : Finset Stream :=
  Fintype.piFinset fun i => if i ∈ r then rejectWords else keepWords

def retainedEvent (r : Finset Position) (values : Position → Fin Params.v1Modulus) : Finset Stream :=
  Fintype.piFinset fun i =>
    if i ∈ r then rejectWords else {⟨(values i).val, (values i).isLt.trans (by decide)⟩}

theorem maskEvent_spec (r : Finset Position) (s : Stream) :
    s ∈ maskEvent r ↔ rejected s = r := by
  rw [maskEvent, Fintype.mem_piFinset]
  constructor
  · intro h
    ext i
    by_cases hi : i ∈ r
    · simp only [rejected, Finset.mem_filter, Finset.mem_univ, true_and, hi, iff_true]
      simpa only [hi, ite_true, rejectWords, Finset.mem_Ici, Fin.le_def] using h i
    · simp only [rejected, Finset.mem_filter, Finset.mem_univ, true_and, hi, iff_false, not_le]
      simpa only [hi, ite_false, keepWords, Finset.mem_Iio, Fin.lt_def] using h i
  · intro h i
    have hi := Finset.ext_iff.mp h i
    simp only [rejected, Finset.mem_filter, Finset.mem_univ, true_and] at hi
    by_cases mem : i ∈ r
    · simpa only [mem, ite_true, rejectWords, Finset.mem_Ici, Fin.le_def] using hi.mpr mem
    · simpa only [mem, ite_false, keepWords, Finset.mem_Iio, Fin.lt_def, not_le] using mt hi.mp mem

theorem retainedEvent_spec (r : Finset Position) (values : Position → Fin Params.v1Modulus)
    (s : Stream) :
    s ∈ retainedEvent r values ↔ rejected s = r ∧ ∀ i ∉ r, (s i).val = (values i).val := by
  rw [retainedEvent, Fintype.mem_piFinset]
  constructor
  · intro h
    refine ⟨(maskEvent_spec r s).mp ?_, fun i hi => ?_⟩
    · rw [maskEvent, Fintype.mem_piFinset]
      intro i
      by_cases hi : i ∈ r
      · simpa only [hi, ite_true] using h i
      · have eq : (s i).val = (values i).val := by
          simpa only [hi, ite_false, Finset.mem_singleton, Fin.ext_iff] using h i
        simpa only [hi, ite_false, keepWords, Finset.mem_Iio, Fin.lt_def, eq] using (values i).isLt
    · simpa only [hi, ite_false, Finset.mem_singleton, Fin.ext_iff] using h i
  · rintro ⟨hm,hv⟩ i
    by_cases hi : i ∈ r
    · have e := (maskEvent_spec r s).mpr hm
      rw [maskEvent, Fintype.mem_piFinset] at e
      simpa only [hi, ite_true] using e i
    · simpa only [hi, ite_false, Finset.mem_singleton, Fin.ext_iff] using hv i hi

theorem maskEvent_card (r : Finset Position) :
    (maskEvent r).card = 59 ^ r.card * Params.v1Modulus ^ (84 - r.card) := by
  rw [maskEvent, Fintype.card_piFinset]
  simp only [apply_ite Finset.card, rejectWords_card, keepWords_card]
  rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const]
  have yes : Finset.univ.filter (· ∈ r) = r := by ext; simp
  have no : Finset.univ.filter (· ∉ r) = rᶜ := by ext; simp
  rw [yes, no, Finset.card_compl, Fintype.card_fin]

theorem retainedEvent_card (r : Finset Position) (values : Position → Fin Params.v1Modulus) :
    (retainedEvent r values).card = 59 ^ r.card := by
  rw [retainedEvent, Fintype.card_piFinset]
  simp only [apply_ite Finset.card, rejectWords_card, Finset.card_singleton]
  rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const, one_pow, mul_one]
  have yes : Finset.univ.filter (· ∈ r) = r := by ext; simp
  rw [yes]

theorem conditional_retained (r : Finset Position) (values : Position → Fin Params.v1Modulus) :
    ((retainedEvent r values).card : ℚ) / (maskEvent r).card =
      1 / (Params.v1Modulus : ℚ) ^ (84 - r.card) := by
  rw [retainedEvent_card, maskEvent_card]
  push_cast
  field_simp

end ProtogaLattice.Exec.IdealDR011
