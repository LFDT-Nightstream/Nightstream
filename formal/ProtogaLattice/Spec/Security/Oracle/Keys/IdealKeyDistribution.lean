import ProtogaLattice.Implementation.Machines.Security.Oracle.Keys.IdealKeySampler
import Mathlib.Data.List.Nodup

/-!
# Coupling the ideal DR-011 sampler to uniform coefficients
-/

namespace ProtogaLattice.Exec.IdealDR011

abbrev Coeff := Fin Params.v1Modulus
abbrev Coefficients := Fin 64 → Coeff
abbrev KeyCoefficients := Entry → Coefficients

def accepted (r : Finset Position) : List Position :=
  (List.finRange 84).filter (fun i => decide (i ∉ r))

theorem kept_eq_map (s : Stream) :
    kept (words s) = (accepted (rejected s)).map (fun i => (s i).val) := by
  rw [kept, words, List.ofFn_eq_map, List.filter_map, accepted]
  congr 1
  apply List.filter_congr
  intro i _
  simp [rejected, not_le]

def selected (r : Finset Position) (h : 64 ≤ (accepted r).length) :
    Fin 64 ↪ Position where
  toFun t := (accepted r)[t.val]'(t.isLt.trans_le h)
  inj' := by
    intro i j eq
    apply Fin.ext
    exact (List.Nodup.getElem_inj_iff ((List.nodup_finRange 84).filter _) ..).mp eq

theorem selected_accepted (r : Finset Position) (h : 64 ≤ (accepted r).length) (t : Fin 64) :
    selected r h t ∉ r := by
  have member : selected r h t ∈ accepted r := List.getElem_mem ..
  exact of_decide_eq_true (List.mem_filter.mp member).2

def readCoefficients (s : Stream) : Coefficients :=
  fun t => Fin.ofNat _ ((kept (words s)).getD t.val 0)

theorem read_selected (s : Stream) (h : 64 ≤ (accepted (rejected s)).length) (t : Fin 64) :
    (readCoefficients s t).val = (s (selected (rejected s) h t)).val := by
  have good := selected_accepted (rejected s) h t
  have lt : (s (selected (rejected s) h t)).val < Params.v1Modulus := by
    simpa [rejected, not_le] using good
  unfold readCoefficients
  rw [kept_eq_map, List.getD_eq_getElem _ _ (by simpa using t.isLt.trans_le h), List.getElem_map]
  exact Nat.mod_eq_of_lt lt

theorem read_keyElement (s : Stream) (seed : List UInt8) (i j : ℕ)
    (input : words s = keyStream seed i j) (t : Fin 64) :
    readCoefficients s t = (keyElement Params.v1Modulus 64 seed i j).coeff t := by
  rw [readCoefficients, coeff_keyElement, input]
  rfl

def liftCoeff (v : Coeff) : Word := ⟨v.val, v.isLt.trans (by decide)⟩

noncomputable def swapStream (s : Stream) (v : Coefficients) : Stream := fun i =>
  if h : 64 ≤ (accepted (rejected s)).length then
    if p : ∃ t, selected (rejected s) h t = i then liftCoeff (v p.choose) else s i
  else s i

noncomputable def swapEntry (p : Stream × Coefficients) : Stream × Coefficients :=
  (swapStream p.1 p.2,
    if 64 ≤ (accepted (rejected p.1)).length then readCoefficients p.1 else p.2)

theorem swap_mask (s : Stream) (v : Coefficients) : rejected (swapStream s v) = rejected s := by
  ext i
  simp only [rejected, Finset.mem_filter, Finset.mem_univ, true_and]
  unfold swapStream
  by_cases h : 64 ≤ (accepted (rejected s)).length
  · rw [dite_eq_left h]
    by_cases p : ∃ t, selected (rejected s) h t = i
    · rw [dite_eq_left p]
      have no : i ∉ rejected s := p.choose_spec ▸ selected_accepted (rejected s) h p.choose
      have good : (s i).val < Params.v1Modulus := by simpa [rejected, not_le] using no
      simp only [liftCoeff, not_le.mpr (v p.choose).isLt, not_le.mpr good]
    · rw [dite_eq_right p]
  · rw [dite_eq_right h]

theorem swap_selected (s : Stream) (v : Coefficients) (h : 64 ≤ (accepted (rejected s)).length)
    (t : Fin 64) : swapStream s v (selected (rejected s) h t) = liftCoeff (v t) := by
  unfold swapStream
  rw [dite_eq_left h]
  have p : ∃ j, selected (rejected s) h j = selected (rejected s) h t := ⟨t, rfl⟩
  rw [dite_eq_left p, (selected (rejected s) h).injective p.choose_spec]

theorem swap_unselected (s : Stream) (v : Coefficients) (h : 64 ≤ (accepted (rejected s)).length)
    (i : Position) (absent : ¬ ∃ t, selected (rejected s) h t = i) :
    swapStream s v i = s i := by
  simp only [swapStream, dite_eq_left h, dite_eq_right absent]

theorem read_swap (s : Stream) (v : Coefficients) (h : 64 ≤ (accepted (rejected s)).length) :
    readCoefficients (swapStream s v) = v := by
  funext t
  apply Fin.ext
  rw [read_selected _ (swap_mask s v ▸ h), show selected (rejected (swapStream s v)) (swap_mask s v ▸ h) t =
    selected (rejected s) h t by simp only [swap_mask], swap_selected s v h t]
  rfl

theorem swapEntry_involutive : Function.Involutive swapEntry := by
  rintro ⟨s, v⟩
  by_cases h : 64 ≤ (accepted (rejected s)).length
  · have h' : 64 ≤ (accepted (rejected (swapStream s v))).length := by simpa only [swap_mask] using h
    change (swapStream (swapStream s v) (if 64 ≤ _ then readCoefficients s else v),
      if 64 ≤ (accepted (rejected (swapStream s v))).length then readCoefficients (swapStream s v)
      else if 64 ≤ _ then readCoefficients s else v) = _
    rw [ite_eq_left h, ite_eq_left h', read_swap s v h]
    refine Prod.ext ?_ rfl
    funext i
    by_cases p : ∃ t, selected (rejected s) h t = i
    · obtain ⟨t, rfl⟩ := p
      have pos : selected (rejected (swapStream s v)) h' t = selected (rejected s) h t := by
        simp only [swap_mask]
      change swapStream (swapStream s v) (readCoefficients s) (selected (rejected s) h t) =
        s (selected (rejected s) h t)
      calc
        _ = swapStream (swapStream s v) (readCoefficients s) (selected (rejected (swapStream s v)) h' t) :=
          congrArg (swapStream (swapStream s v) (readCoefficients s)) pos.symm
        _ = liftCoeff (readCoefficients s t) := swap_selected _ _ h' t
        _ = _ := Fin.ext (read_selected s h t)
    · have p' : ¬ ∃ t, selected (rejected (swapStream s v)) h' t = i := by
        simpa only [swap_mask] using p
      exact (swap_unselected (swapStream s v) (readCoefficients s) h' i p').trans
        (swap_unselected s v h i p)
  · have id : swapStream s v = s := by funext i; simp only [swapStream, dite_eq_right h]
    have fix : swapEntry (s,v) = (s,v) := by simp only [swapEntry, id, ite_eq_right h]
    rw [fix, fix]

noncomputable def swapMatrix (p : Matrix × KeyCoefficients) : Matrix × KeyCoefficients :=
  (fun e => (swapEntry (p.1 e, p.2 e)).1, fun e => (swapEntry (p.1 e, p.2 e)).2)

theorem swapMatrix_involutive : Function.Involutive swapMatrix := by
  intro p
  apply Prod.ext <;> funext e
  · exact congrArg Prod.fst (swapEntry_involutive (p.1 e, p.2 e))
  · exact congrArg Prod.snd (swapEntry_involutive (p.1 e, p.2 e))

noncomputable def coupling : (Matrix × KeyCoefficients) ≃ Matrix × KeyCoefficients :=
  swapMatrix_involutive.toPerm

def sample (m : Matrix) : KeyCoefficients := fun e => readCoefficients (m e)

attribute [local irreducible] matrixShort

theorem coupling_agrees (m : Matrix) (v : KeyCoefficients) (good : m ∉ matrixShort) :
    (coupling (m, v)).2 = sample m := by
  have enough (e : Entry) : 64 ≤ (accepted (rejected (m e))).length := by
    have notShort : ¬ (kept (words (m e))).length < 64 := fun h =>
      good ((mem_matrixShort m).mpr ⟨e, h⟩)
    simpa only [kept_eq_map, List.length_map] using Nat.le_of_not_gt notShort
  funext e
  change (if 64 ≤ (accepted (rejected (m e))).length then readCoefficients (m e) else v e) = _
  rw [ite_eq_left (enough e)]
  rfl

open Classical in
noncomputable def eventMass {A : Type} [Fintype A] (event : A → Prop) : ℚ :=
  uniformMass (Finset.univ.filter event)

open Classical in
theorem eventMass_congr {A B : Type} [Fintype A] [Fintype B] (e : A ≃ B) (event : B → Prop) :
    eventMass (fun a => event (e a)) = eventMass event := by
  unfold eventMass uniformMass
  rw [Fintype.card_congr e]
  have cards : (Finset.univ.filter fun a => event (e a)).card = (Finset.univ.filter event).card := by
    apply Finset.card_bij' (fun a _ => e a) (fun b _ => e.symm b)
    · intro a h
      simpa only [Finset.mem_filter, Finset.mem_univ, true_and] using h
    · intro b h
      simpa only [Finset.mem_filter, Finset.mem_univ, true_and, e.apply_symm_apply] using h
    · simp
    · simp
  rw [cards]

open Classical in
theorem eventMass_fst {A B : Type} [Fintype A] [Fintype B] [Nonempty B] (event : A → Prop) :
    eventMass (fun p : A × B => event p.1) = eventMass event := by
  unfold eventMass uniformMass
  have eq : Finset.univ.filter (fun p : A × B => event p.1) =
      (Finset.univ.filter event) ×ˢ (Finset.univ : Finset B) := by
    ext p
    simp
  rw [eq, Finset.card_product, Finset.card_univ, Fintype.card_prod, Nat.cast_mul, Nat.cast_mul]
  exact mul_div_mul_right _ _ (by exact_mod_cast (Fintype.card_ne_zero : Fintype.card B ≠ 0))

theorem eventMass_snd {A B : Type} [Fintype A] [Fintype B] [Nonempty A] (event : B → Prop) :
    eventMass (fun p : A × B => event p.2) = eventMass event :=
  (eventMass_congr (Equiv.prodComm A B) (fun p => event p.1)).trans (eventMass_fst event)

open Classical in
theorem eventMass_le_add {A : Type} [Fintype A] (p q bad : A → Prop)
    (cover : ∀ a, p a → q a ∨ bad a) :
    eventMass p ≤ eventMass q + eventMass bad := by
  have sub : Finset.univ.filter p ⊆ (Finset.univ.filter q) ∪ (Finset.univ.filter bad) := by
    intro a ha
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_union] at ha ⊢
    exact cover a ha
  have card := (Finset.card_le_card sub).trans (Finset.card_union_le _ _)
  unfold eventMass uniformMass
  rw [← add_div]
  exact div_le_div_of_nonneg_right (by exact_mod_cast card) (Nat.cast_nonneg _)

open Classical in
theorem eventMass_mem {A : Type} [Fintype A] (set : Finset A) :
    eventMass (fun m => m ∈ set) = uniformMass set := by
  unfold eventMass
  congr 1
  ext m
  simp

attribute [local irreducible] eventMass sample coupling

set_option maxRecDepth 5000 in
theorem sampler_event_bound (event : KeyCoefficients → Prop) :
    eventMass (event ∘ sample) ≤ eventMass event + uniformMass matrixShort ∧
      eventMass event ≤ eventMass (event ∘ sample) + uniformMass matrixShort := by
  let left := fun p : Matrix × KeyCoefficients => (event ∘ sample) p.1
  let right := fun p : Matrix × KeyCoefficients => event (coupling p).2
  let bad := fun p : Matrix × KeyCoefficients => p.1 ∈ matrixShort
  have ml : eventMass left = eventMass (event ∘ sample) := eventMass_fst (B := KeyCoefficients) (event ∘ sample)
  have mr : eventMass right = eventMass event :=
    (eventMass_congr coupling (fun p => event p.2)).trans (eventMass_snd (A := Matrix) event)
  have mb : eventMass bad = uniformMass matrixShort := (eventMass_fst (B := KeyCoefficients) (fun m => m ∈ matrixShort)).trans (eventMass_mem matrixShort)
  have agrees (p : Matrix × KeyCoefficients) (h : ¬ bad p) : left p ↔ right p := by
    obtain ⟨m,v⟩ := p
    change event (sample m) ↔ event (coupling (m,v)).2
    rw [coupling_agrees m v h]
  have one := eventMass_le_add left right bad fun p h => by
    by_cases hb : bad p
    · exact Or.inr hb
    · exact Or.inl ((agrees p hb).mp h)
  have two := eventMass_le_add right left bad fun p h => by
    by_cases hb : bad p
    · exact Or.inr hb
    · exact Or.inl ((agrees p hb).mpr h)
  rw [ml, mr, mb] at one two
  exact ⟨one,two⟩

set_option exponentiation.threshold 1400 in
theorem sampler_event_error (event : KeyCoefficients → Prop) :
    |eventMass (event ∘ sample) - eventMass event| < 1 / (2^1132 : ℚ) := by
  have both := sampler_event_bound event
  exact abs_lt.mpr ⟨by linarith [both.2, matrixShort_lt_two_neg1132],
    by linarith [both.1, matrixShort_lt_two_neg1132]⟩

end ProtogaLattice.Exec.IdealDR011
