import ProtogaLattice.Proofs.Folding.Lane.Bind

/-! # Initial field challenges for a fixed pair of predecessor witnesses -/

namespace ProtogaLattice.Protocols.FoldSegment
open Math Relations RoK Finset Fintype
open scoped Classical

variable {E : Type*} [Field E] (S : Finset E) {n : ℕ}
abbrev Table (E : Type*) (n : ℕ) := (Fin n → Bool) → E

def check (f : Table E n) (a : Fin n → E) := ∑ y, eqVal a (cube y) * f y

noncomputable def hide (f g : Table E n) :=
  (piFinset fun _ : Fin n => S).filter fun a =>
    (f ≠ 0 ∨ g ≠ 0) ∧ check f a = 0 ∧ check g a = 0

theorem hide_bound (f g : Table E n) : (hide S f g).card ≤ n * S.card ^ (n-1) := by
  by_cases left : f = 0
  · by_cases right : g = 0
    · simp [hide,left,right]
    · obtain ⟨i,hi⟩ := Function.ne_iff.mp right
      refine le_trans (card_le_card ?_) (card_zeroCheck_zeros_le S (h := g) hi)
      exact fun _ h => mem_filter.mpr ⟨(mem_filter.mp h).1,(mem_filter.mp h).2.2.2⟩
  · obtain ⟨i,hi⟩ := Function.ne_iff.mp left
    refine le_trans (card_le_card ?_) (card_zeroCheck_zeros_le S (h := f) hi)
    exact fun _ h => mem_filter.mpr ⟨(mem_filter.mp h).1,(mem_filter.mp h).2.2.1⟩

noncomputable def batchBad (u : Fin 3 → E) :=
  S.filter fun γ => u ≠ 0 ∧ ∑ i : Fin 3, γ ^ (i : ℕ) * u i = 0

theorem batch_bound (u : Fin 3 → E) : (batchBad S u).card ≤ 2 := by
  by_cases eq : u = 0
  · simp [batchBad,eq]
  obtain ⟨i,hi⟩ := Function.ne_iff.mp eq
  refine le_trans (card_le_card ?_) (card_batch_zeros_le (k := 3) S (show u i ≠ 0 from hi))
  exact fun _ h => mem_filter.mpr ⟨(mem_filter.mp h).1,(mem_filter.mp h).2.2⟩

theorem initial_hit {k : ℕ} (f g : Table E n) (h : Table E k) (a : Fin n → E)
    (b : Fin k → E) (γ : E) (ma : a ∈ piFinset fun _ => S) (mb : b ∈ piFinset fun _ => S)
    (mg : γ ∈ S) (wrong : ¬ (f = 0 ∧ g = 0 ∧ h = 0))
    (eq : ∑ i : Fin 3, γ ^ (i : ℕ) * (![check f a,check g a,check h b] : Fin 3 → E) i = 0) :
    a ∈ hide S f g ∨ b ∈ hide S h 0 ∨
      γ ∈ batchBad S ![check f a,check g a,check h b] := by
  by_cases zero : (![check f a,check g a,check h b] : Fin 3 → E) = 0
  · have x : check f a = 0 := congrFun zero 0
    have y : check g a = 0 := congrFun zero 1
    have z : check h b = 0 := congrFun zero 2
    by_cases fg : f = 0 ∧ g = 0
    · exact .inr (.inl (mem_filter.mpr ⟨mb,.inl fun e => wrong ⟨fg.1,fg.2,e⟩,z,by simp [check]⟩))
    · exact .inl (mem_filter.mpr ⟨ma,not_and_or.mp fg,x,y⟩)
  · exact .inr (.inr (mem_filter.mpr ⟨mg,zero,eq⟩))

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

noncomputable def coeffs (z : R) : Table E ℓ₀ :=
  fun y => algebraMap (ZMod q) E ((cr.rep z).coeff (idx y))

theorem coeffs_zero (hDM : D ≤ M) (z : R) (eq : coeffs cr idx (E := E) z = 0) : z = 0 := by
  apply cr.injective
  rw [map_zero]
  ext k
  rw [Polynomial.coeff_zero]
  by_cases hk : k < D
  · have e := congrFun eq (idx.symm ⟨k,hk.trans_le hDM⟩)
    simp only [coeffs,Equiv.apply_symm_apply,Pi.zero_apply] at e
    exact (map_eq_zero_iff _ (algebraMap (ZMod q) E).injective).mp e
  · exact Polynomial.coeff_eq_zero_of_natDegree_lt ((cr.natDegree_lt _).trans_le (not_lt.mp hk))

variable (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν))
    (w0 w1 : Fin m → R)

theorem initial_check (set : Finset E) (hDM : D ≤ M) (α : Fin (ℓ₀+ℓ₁) → E) (β : Fin ℓ₀ → E)
    (γ : E) (ma : α ∈ piFinset fun _ => set) (mb : β ∈ piFinset fun _ => set) (mg : γ ∈ set)
    (wrong : ¬LaneValid cr idx bE rt pos lay b cs P x L w0 w1)
    (eq : γ^2 * vAccL cr ctw idx β L.c0 = cubeSum (laneQ cr ctw idx bE rt pos lay b cs P x L α β γ w0 w1)) :
    let f := fun y => algebraMap (ZMod q) E (freshNC cr idx pos b w1 y)
    let g := fun y => algebraMap (ZMod q) E (laneCCS cr lay cs P x w1 y)
    let h := coeffs cr idx (E := E) (laneAccZ bE rt pos lay (cs.priv P) L.r L.ω L.c0 L.u w0)
    α ∈ hide set f g ∨ β ∈ hide set h 0 ∨
      γ ∈ batchBad set ![check f α,check g α,check h β] := by
  intro f g h
  apply initial_hit set f g h α β γ ma mb mg
  · rintro ⟨ef,eg,eh⟩
    have inj := (algebraMap (ZMod q) E).injective
    apply wrong
    refine ⟨fun y => (map_eq_zero_iff _ inj).mp (congrFun ef y),?_,
      sub_eq_zero.mp (coeffs_zero cr idx hDM _ eh)⟩
    apply (cs.inst_sat_iff P x (decodeLane_zero cr lay w1)).mp
    exact fun y => (map_eq_zero_iff _ inj).mp (congrFun eg y)
  · have acc : cubeSum (laneAccPoly bE rt pos lay ctw idx (cs.priv P) L.r L.ω β L.u w0) -
        vAccL cr ctw idx β L.c0 = check h β := by
      rw [cubeSum_laneAccPoly_sub_vAccL bE rt pos lay ctw idx hDM,
        ctAt_eqLo_eq_sum_cube cr ctw idx hDM]
      rfl
    rw [cubeSum_laneQ] at eq
    simp only [Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two, pow_zero,
      pow_one, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons, one_mul, f,g,check]
    unfold check at acc
    linear_combination -eq - γ ^ 2 * acc

end ProtogaLattice.Protocols.FoldSegment
