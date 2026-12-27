import tests.Whiteout.Verification

/-! # Unique and repeated labels in unsuccessful replay samples -/

namespace Whiteout.Forking

open Finset Function ProtogaLattice.Compression.Game
open scoped Classical BigOperators
noncomputable section

variable {K A I L : Type} [DecidableEq I] [DecidableEq L]

def flag (p : Prop) : ℝ := if p then 1 else 0

theorem flag_nonneg (p : Prop) : 0 ≤ flag p := by unfold flag; split <;> simp

theorem flag_mono {p q : Prop} (h : p → q) : flag p ≤ flag q := by
  by_cases hp : p
  · simp [flag,hp,h hp]
  · simpa [flag,hp] using flag_nonneg q

theorem mean_sum [Fintype A] (s : Finset K) (f : A → K → ℝ) :
    (𝔼 x, ∑ k ∈ s, f x k) = ∑ k ∈ s, 𝔼 x, f x k := by
  simp only [Fintype.expect_eq_sum_div_card,← sum_div]
  rw [sum_comm]

def swapOne (i : I) : (I → A) × A ≃ (I → A) × A :=
  let move := fun p : (I → A) × A => (update p.1 i p.2,p.1 i)
  have inv : Involutive move := by
    intro p
    simp [move,update_idem]
  ⟨move,move,inv,inv⟩

variable [Fintype I] [Fintype A] [Nonempty A]

theorem resample (i : I) (g : (I → A) → ℝ) :
    (𝔼 v, g v) = 𝔼 v, 𝔼 a, g (update v i a) := by
  have e := Fintype.expect_equiv (swapOne (A := A) i)
    (fun p => g (update p.1 i p.2)) (fun p => g p.1) (fun _ => rfl)
  rw [← univ_product_univ,expect_product,expect_product] at e
  simpa only [Fintype.expect_const] using e.symm

def seen (f : A → Option L) (v : I → A) (s : Finset I) :=
  (s.image fun j => f (v j)).erase none

omit [DecidableEq I] [Fintype I] [Fintype A] [Nonempty A] in
theorem seen_mem {f : A → Option L} {v : I → A} {s : Finset I} {l : Option L} :
    l ∈ seen f v s ↔ l ≠ none ∧ ∃ j ∈ s, f (v j) = l := by
  simp only [seen,mem_erase,mem_image]

variable (f : A → Option L)

def Miss (v : I → A) (i : I) :=
  f (v i) ≠ none ∧ (seen f v univ).card ≤ 2

def Isolated (v : I → A) (i : I) :=
  Miss f v i ∧ f (v i) ∉ seen f v (univ.erase i)

omit [Fintype A] [Nonempty A] in
theorem isolated_count (v : I → A) : ∑ i, flag (Isolated f v i) ≤ 2 := by
  rw [show (∑ i, flag (Isolated f v i)) =
      ((univ.filter (Isolated f v)).card : ℝ) from sum_boole _ _]
  by_cases few : (seen f v univ).card ≤ 2
  · have count : (univ.filter (Isolated f v)).card ≤ (seen f v univ).card := by
      apply card_le_card_of_injOn (fun i => f (v i))
      · exact fun i hi => seen_mem.mpr ⟨(mem_filter.mp hi).2.1.1,i,mem_univ _,rfl⟩
      intro i hi j hj same
      by_contra ne
      exact (mem_filter.mp hj).2.2 (seen_mem.mpr
        ⟨(mem_filter.mp hj).2.1.1,i,mem_erase.mpr ⟨ne,mem_univ _⟩,same⟩)
    exact_mod_cast count.trans few
  · have empty : univ.filter (Isolated f v) = ∅ := by
      ext j; simp [Isolated,Miss,few]
    simp [empty]

omit [Nonempty A] in
theorem isolated_symmetry (i j : I) :
    (𝔼 v, flag (Isolated f v i)) = 𝔼 v, flag (Isolated f v j) := by
  let e := Equiv.swap i j
  apply Fintype.expect_equiv (Equiv.arrowCongr e (Equiv.refl A))
  intro v
  let w := (Equiv.arrowCongr e (Equiv.refl A)) v
  have atKey (k : I) : w (e k) = v k := by simp [w]
  have atI : w j = v i := by simpa [e] using atKey i
  have all : seen f w univ = seen f v univ := by
    ext l
    simp only [seen_mem,mem_univ,true_and]
    rw [← e.exists_congr_right]
    simp only [atKey]
  have rest : seen f w (univ.erase j) = seen f v (univ.erase i) := by
    ext l
    simp only [seen_mem,mem_erase,mem_univ,and_true]
    rw [← e.exists_congr_right]
    have diff (k : I) : e k ≠ j ↔ k ≠ i := by
      rw [← show e i = j by simp [e],ne_eq,e.injective.eq_iff]
    simp only [atKey,diff]
  change _ = flag (Isolated f w j)
  rw [Isolated,Isolated,Miss,Miss,atI,all,rest]

theorem isolated_bound (i : I) :
    (𝔼 v, flag (Isolated f v i)) ≤ 2 / Fintype.card I := by
  have : Nonempty I := ⟨i⟩
  rw [le_div_iff₀ (by positivity),mul_comm,← nsmul_eq_mul,← card_univ,← sum_const]
  rw [sum_congr rfl (fun j _ => isolated_symmetry f i j)]
  rw [← mean_sum]
  exact expect_le univ_nonempty (fun v _ => isolated_count f v)

def Repeat (v : I → A) (i : I) :=
  Miss f v i ∧ f (v i) ∈ seen f v (univ.erase i)

variable {μ : ℝ}

def Light (μ : ℝ) :=
  ∀ l, chance (fun a => f a = some l) ≤ μ

omit [Nonempty A] in
theorem small_set (light : Light f μ) (pos : 0 ≤ μ)
    (s : Finset (Option L)) (clean : none ∉ s) (few : s.card ≤ 2) :
    (𝔼 a, flag (f a ∈ s)) ≤ 2 * μ := by
  calc
    _ ≤ 𝔼 a, ∑ l ∈ s, flag (f a = l) := by
      apply expect_le_expect
      intro a _
      by_cases h : f a ∈ s
      · have := single_le_sum (f := fun l => flag (f a = l)) (fun _ _ => flag_nonneg _) h
        simpa [flag,h] using this
      · rw [flag,ite_eq_right h]
        exact sum_nonneg (fun _ _ => flag_nonneg _)
    _ ≤ ∑ _ ∈ s, μ := by
      rw [mean_sum]
      apply sum_le_sum
      rintro (_|l) hl
      · exact (clean hl).elim
      · exact light l
    _ ≤ _ := by
      rw [sum_const,nsmul_eq_mul]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast few) pos

theorem repeat_bound (light : Light f μ) (pos : 0 ≤ μ) (i : I) :
    (𝔼 v, flag (Repeat f v i)) ≤ 2 * μ := by
  rw [resample i]
  apply expect_le univ_nonempty
  intro v _
  let s := seen f v (univ.erase i)
  have same (a : A) : seen f (update v i a) (univ.erase i) = s := by
    unfold s seen
    congr 1
    apply image_congr
    exact fun j hj => by rw [update_of_ne (mem_erase.mp hj).1]
  have repeat_imp (a : A) (h : Repeat f (update v i a) i) :
      s.card ≤ 2 ∧ f a ∈ s := by
    rw [← same a]
    refine ⟨le_trans (card_le_card ?_) h.1.2,by simpa using h.2⟩
    intro l hl
    obtain ⟨ne,j,_,eq⟩ := seen_mem.mp hl
    exact seen_mem.mpr ⟨ne,j,mem_univ _,eq⟩
  by_cases few : s.card ≤ 2
  · apply le_trans _ (small_set f light pos s (by simp [s,seen]) few)
    exact expect_le_expect fun a _ => flag_mono (fun h => (repeat_imp a h).2)
  · apply expect_le univ_nonempty
    intro a _
    rw [flag,ite_eq_right (fun h => few (repeat_imp a h).1)]
    positivity

theorem miss_bound (light : Light f μ) (pos : 0 ≤ μ) (i : I) :
    (𝔼 v, flag (Miss f v i)) ≤ 2 / Fintype.card I + 2 * μ := by
  apply le_trans _ (add_le_add (isolated_bound f i) (repeat_bound f light pos i))
  rw [← expect_add_distrib]
  apply expect_le_expect
  intro v _
  by_cases h : f (v i) ∈ seen f v (univ.erase i) <;> simp [flag,Repeat,Isolated,h]

end
end Whiteout.Forking
