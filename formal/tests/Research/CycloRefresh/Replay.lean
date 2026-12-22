import ProtogaLattice.Proofs.Security.Oracle.Collision

/-! # Finite counting bounds for sparse replay searches -/

open Finset Fintype ProtogaLattice.RoK
namespace ProtogaLattice.Research.CycloRefresh.Replay
open Classical
noncomputable section
set_option maxHeartbeats 1100000
variable {X : Type} (D : Finset X) (M : ℕ)

theorem power_bound (r b k : ℕ) : (r + k*b) * r^k ≤ r * (r+b)^k := by
  induction k with
  | zero => simp
  | succ k ih =>
    calc
      _ ≤ ((r+k*b) * r^k) * (r+b) := by
        rw [pow_succ]
        nlinarith [Nat.zero_le (k*b*b*r^k)]
      _ ≤ _ := by rw [pow_succ, ← mul_assoc]; exact Nat.mul_le_mul_right _ ih

theorem cap_bound {a r b n t : ℕ} (cap : n ≤ t*M) (split : b+r = n) (ha : a ≤ t+b) :
    a * r^M ≤ t * n^M := by
  by_cases zero : r = 0
  · by_cases empty : M = 0
    · rw [empty,mul_zero] at cap
      have : a ≤ t := by omega
      simpa [empty] using this
    simp [zero,zero_pow (Nat.pos_of_ne_zero empty).ne']
  apply Nat.le_of_mul_le_mul_left _ (Nat.pos_of_ne_zero zero)
  calc
    _ = (r*a)*r^M := by ring
    _ ≤ (t*(r+M*b))*r^M := by
      apply Nat.mul_le_mul_right
      have rb := Nat.mul_le_mul_right b ((show r ≤ n by omega).trans cap)
      nlinarith [Nat.mul_le_mul_left r ha]
    _ ≤ _ := by
      rw [mul_assoc,show n = r+b by omega,mul_left_comm r t]
      exact Nat.mul_le_mul_left _ (power_bound r b M)

def samples := piFinset fun _ : Fin M => D
theorem sample_count : #(samples D M) = #D^M := by
  rw [samples,card_piFinset,prod_const,card_univ,Fintype.card_fin]

def miss (B : X → Prop) : ℕ :=
  #{xs ∈ samples D M | ∀ i, ¬ B (xs i)}
def calls (B : X → Prop) : ℕ :=
  ∑ xs ∈ samples D M, searchCost B xs

theorem one_fault {a t : ℕ} (cap : #D ≤ t*M) (B : X → Prop)
    (few : a ≤ t + #{x ∈ D | B x}) :
    a * miss D M B ≤ t * #D^M ∧ a * calls D M B ≤ (#D+t*M) * #D^M := by
  constructor
  · rw [miss,samples,card_search_miss]
    exact cap_bound M cap (card_filter_add_card_filter_not B) few
  · have first := mul_sum_searchCost_le B D M
    have second := sum_searchCost_le B D M
    unfold calls samples
    calc
      _ ≤ (t + #{x ∈ D | B x}) * _ := Nat.mul_le_mul_right _ few
      _ ≤ _ := by
        rw [add_mul]
        refine (Nat.add_le_add (Nat.mul_le_mul_left t second) first).trans ?_
        rw [pow_succ]
        exact le_of_eq (by ring)

theorem charge (A : X → Prop) (f : X → ℕ) (k : ℕ)
    (h : ∀ x ∈ D, A x → #{y ∈ D | A y} * f x ≤ k) :
    ∑ x ∈ D, (if A x then f x else 0) ≤ k := by
  rw [← sum_filter]
  by_cases zero : #{x ∈ D | A x} = 0
  · simp [card_eq_zero.mp zero]
  apply Nat.le_of_mul_le_mul_left _ (Nat.pos_of_ne_zero zero)
  rw [mul_sum,← smul_eq_mul,← sum_const]
  exact sum_le_sum fun x hx => h _ (mem_filter.mp hx).1 (mem_filter.mp hx).2

theorem slice (t : ℕ) (cap : #D ≤ t*M) (A : X → Prop) (B : X → X → Prop)
    (few : ∀ x ∈ D, A x → #{y ∈ D | A y ∧ ¬ B x y} ≤ t) :
    (∑ x ∈ D, if A x then miss D M (B x) else 0) ≤ t * #D^M ∧
    (∑ x ∈ D, if A x then calls D M (B x) else 0) ≤ (#D+t*M) * #D^M := by
  have row (x : X) (hx : x ∈ D) (h : A x) :=
    one_fault D M (a := #{y ∈ D | A y}) cap (B x) (by
      have inc : {y ∈ D | A y} ⊆ {y ∈ D | A y ∧ ¬ B x y} ∪ {y ∈ D | B x y} := by
        intro y hy
        simp only [mem_filter,mem_union] at *
        tauto
      exact (card_le_card inc).trans ((card_union_le _ _).trans (Nat.add_le_add (few x hx h) le_rfl)))
  exact ⟨charge D A _ _ fun x hx h => (row x hx h).1, charge D A _ _ fun x hx h => (row x hx h).2⟩

end
end ProtogaLattice.Research.CycloRefresh.Replay

open Function
namespace ProtogaLattice.Research.CycloRefresh.Replay
open Classical
noncomputable section
set_option maxHeartbeats 1400000
variable {I X : Type} [Fintype I] [DecidableEq I] (D : Finset X) (M t : ℕ)
def tapes (I : Type) [Fintype I] [DecidableEq I] (D : Finset X) := piFinset fun _ : I => D
def exchange (i : I) (p : (I → X) × X) := (update p.1 i p.2,p.1 i)

theorem exchange_in (i : I) (p : (I → X) × X)
    (hp : p ∈ tapes I D ×ˢ D) : exchange i p ∈ tapes I D ×ˢ D := by
  simp only [tapes,mem_product,mem_piFinset,exchange] at *
  refine ⟨fun j => ?_,hp.1 i⟩
  by_cases h : j = i
  · simpa [h] using hp.2
  simpa [h] using hp.1 j

theorem amortize (i : I) (k : ℕ) (f : (I → X) → ℕ)
    (bound : ∀ w ∈ tapes I D, ∑ x ∈ D, f (update w i x) ≤ k) :
    (∑ w ∈ tapes I D, f w) * #D ≤ #(tapes I D) * k := by
  have same : (∑ p ∈ tapes I D ×ˢ D, f p.1) =
      ∑ p ∈ tapes I D ×ˢ D, f (exchange i p).1 := by
    have invol : Involutive (exchange (X := X) i) := by
      rintro ⟨w,x⟩
      simp [exchange]
    exact sum_bij' (fun p _ => exchange i p) (fun p _ => exchange i p) (exchange_in D i)
      (exchange_in D i) (fun p _ => invol p) (fun p _ => invol p) (fun p _ => by rw [invol p])
  rw [sum_product,sum_product] at same
  simp only [sum_const,smul_eq_mul,← mul_sum] at same
  rw [mul_comm,same,← smul_eq_mul,← sum_const]
  exact sum_le_sum bound

variable (A : I → (I → X) → Prop) (B : I → (I → X) → X → Prop)
def windows := tapes I D ×ˢ samples D M
def lost (w : (I → X) × (Fin M → X)) := ∃ i, A i w.1 ∧ ∀ j, ¬ B i w.1 (w.2 j)
def extra (i : I) (w : (I → X) × (Fin M → X)) :=
  if A i w.1 then searchCost (B i w.1) w.2 else 0
def work (w : (I → X) × (Fin M → X)) := 1 + ∑ i, extra M A B i w

def Sparse : Prop := ∀ i, ∀ w ∈ tapes I D, ∀ x ∈ D, A i (update w i x) →
  #{y ∈ D | A i (update w i y) ∧ ¬ B i (update w i x) y} ≤ t

theorem one_index (cap : #D ≤ t*M) (few : Sparse D t A B) (i : I) :
    #{w ∈ windows (I := I) D M | A i w.1 ∧ ∀ j, ¬ B i w.1 (w.2 j)} * #D ≤
      #(windows (I := I) D M) * t ∧
    (∑ w ∈ windows (I := I) D M, extra M A B i w) * #D ≤
      #(windows (I := I) D M) * (#D + t*M) := by
  have rows (w : I → X) (hw : w ∈ tapes I D) :=
    slice D M t cap (fun x => A i (update w i x)) (fun x => B i (update w i x)) (few i w hw)
  constructor
  · rw [windows,card_filter_product,card_product,sample_count,mul_assoc,mul_comm (#D^M)]
    have eq (w : I → X) :
        #{xs ∈ samples D M | A i w ∧ ∀ j, ¬ B i w (xs j)} =
          if A i w then miss D M (B i w) else 0 := by
      by_cases h : A i w <;> simp [h,miss]
    simp_rw [eq]
    exact amortize D i _ _ (fun w hw => (rows w hw).1)
  · rw [windows,sum_product,card_product,sample_count,mul_assoc,mul_comm (#D^M)]
    have eq (w : I → X) :
        (∑ xs ∈ samples D M, extra M A B i (w,xs)) =
          if A i w then calls D M (B i w) else 0 := by
      by_cases h : A i w <;> simp [extra,h,calls]
    simp_rw [eq]
    exact amortize D i _ _ (fun w hw => (rows w hw).2)

theorem global_bound (cap : #D ≤ t*M) (few : Sparse D t A B) :
    let Ω := windows (I := I) D M
    #{w ∈ Ω | lost M A B w} * #D ≤ #Ω * (Fintype.card I * t) ∧
    (∑ w ∈ Ω, work M A B w) * #D ≤ #Ω * (#D + Fintype.card I * (#D+t*M)) := by
  intro Ω
  constructor
  · let S := fun i => {w ∈ Ω | A i w.1 ∧ ∀ j, ¬ B i w.1 (w.2 j)}
    have incl : {w ∈ Ω | lost M A B w} ⊆ univ.biUnion S := by
      intro w hw
      obtain ⟨h,i,hi⟩ := mem_filter.mp hw
      exact mem_biUnion.mpr ⟨i,mem_univ _,mem_filter.mpr ⟨h,hi⟩⟩
    refine (Nat.mul_le_mul_right _ ((card_le_card incl).trans card_biUnion_le)).trans ?_
    rw [sum_mul]
    refine (sum_le_sum (fun i _ => (one_index D M t A B cap few i).1)).trans ?_
    rw [sum_const,smul_eq_mul,card_univ]
    exact le_of_eq (by unfold Ω; ring)
  · simp only [work,sum_add_distrib,sum_const,smul_eq_mul,mul_one]
    rw [sum_comm,add_mul,mul_add #Ω, sum_mul]
    refine Nat.add_le_add le_rfl ?_
    refine (sum_le_sum (fun i _ => (one_index D M t A B cap few i).2)).trans ?_
    rw [sum_const,smul_eq_mul,card_univ]
    exact le_of_eq (by unfold Ω; ring)
end
end ProtogaLattice.Research.CycloRefresh.Replay
