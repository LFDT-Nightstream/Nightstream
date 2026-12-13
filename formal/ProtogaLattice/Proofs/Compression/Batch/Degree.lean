import Mathlib.FieldTheory.Finite.Basic

/-! # Scalar checks restricted to lines -/

namespace ProtogaLattice.RoK.Batch

open Polynomial Finset

variable {F I : Type} [Field F] {a b : ℕ} {f g : F → F}

def HasDegree (n : ℕ) (f : F → F) : Prop :=
  ∃ p : F[X], p.natDegree ≤ n ∧ ∀ t, p.eval t = f t

namespace HasDegree

theorem mono (h : HasDegree a f) (le : a ≤ b) : HasDegree b f := by
  obtain ⟨p,d,e⟩ := h
  exact ⟨p,d.trans le,e⟩

theorem congr (h : HasDegree a f) (e : ∀ t, f t = g t) : HasDegree a g :=
  funext e ▸ h

theorem const (c : F) : HasDegree a (fun _ : F => c) :=
  ⟨C c,by simp,fun _ => eval_C⟩

theorem affine (c d : F) : HasDegree 1 (fun t : F => c + t*d) := by
  refine ⟨C c + X * C d, ?_, by simp only [eval_add,eval_C,eval_mul,eval_X,forall_const]⟩
  exact natDegree_add_le _ _ |>.trans (max_le (by simp)
    ((natDegree_mul_le.trans (by simp))))

theorem add (h : HasDegree a f) (k : HasDegree a g) : HasDegree a (fun t => f t + g t) := by
  obtain ⟨p,d,e⟩ := h
  obtain ⟨q,r,s⟩ := k
  exact ⟨p + q,(natDegree_add_le _ _).trans (max_le d r),by simp [e,s]⟩

theorem sub (h : HasDegree a f) (k : HasDegree a g) : HasDegree a (fun t => f t - g t) := by
  obtain ⟨p,d,e⟩ := h
  obtain ⟨q,r,s⟩ := k
  exact ⟨p - q,(natDegree_sub_le _ _).trans (max_le d r),by simp [e,s]⟩

theorem mul (h : HasDegree a f) (k : HasDegree b g) : HasDegree (a+b) (fun t => f t * g t) := by
  obtain ⟨p,d,e⟩ := h
  obtain ⟨q,r,s⟩ := k
  exact ⟨p * q,natDegree_mul_le.trans (Nat.add_le_add d r),by simp [e,s]⟩

theorem scale (c : F) (h : HasDegree a f) : HasDegree a (fun t => c * f t) := by
  obtain ⟨p,d,e⟩ := h
  exact ⟨C c * p,(natDegree_C_mul_le c p).trans d,by simp [e]⟩

theorem sum (S : Finset I) (u : I → F → F) (h : ∀ i, HasDegree a (u i)) :
    HasDegree a (fun t => ∑ i ∈ S, u i t) := by
  choose p d e using h
  exact ⟨∑ i ∈ S, p i,natDegree_sum_le_of_forall_le _ _ (fun i _ => d i),
    fun t => by simp [eval_finsetSum,e]⟩

theorem prod (S : Finset I) (u : I → F → F) (h : ∀ i, HasDegree 1 (u i)) :
    HasDegree S.card (fun t => ∏ i ∈ S, u i t) := by
  choose p d e using h
  refine ⟨∏ i ∈ S, p i,(natDegree_prod_le S p).trans ?_,fun t => by simp [eval_prod,e]⟩
  simpa using sum_le_sum (s := S) (fun i _ => d i)

end HasDegree

structure Code (F : Type) [Field F] where
  poly : F[X]
  small : poly.natDegree ≤ 7
  zero : poly.eval 0 = 0

def Code.words (p : Code F) (i : Fin 8) := p.poly.coeff i.val

theorem Code.words_injective : Function.Injective (Code.words (F := F)) := by
  rintro ⟨p,d,e⟩ ⟨q,u,v⟩ h
  suffices p = q by subst q; rfl
  ext n
  by_cases hn : n < 8
  · exact congrFun h ⟨n,hn⟩
  · rw [coeff_eq_zero_of_natDegree_lt (show p.natDegree < n by omega),
        coeff_eq_zero_of_natDegree_lt (show q.natDegree < n by omega)]

instance [Finite F] : Finite (Code F) := Finite.of_injective _ Code.words_injective

theorem Code.at_zero {D : Type} (c : Code F) (h : HasDegree 7 f)
    (sample : D → F) (inj : Function.Injective sample) (S : Finset D) (many : 7 < S.card)
    (matchesAt : ∀ i ∈ S, f (sample i) = c.poly.eval (sample i)) : f 0 = 0 := by
  obtain ⟨p,d,e⟩ := h
  have eq : p = c.poly := Polynomial.eq_of_natDegree_lt_card_of_eval_eq _ _
    (f := fun i : S => sample i.val) (inj.comp Subtype.val_injective)
    (fun i => (e _).trans (matchesAt _ i.property))
    (by rw [Fintype.card_coe]; exact (max_le d c.small).trans_lt many)
  rw [← e,eq,c.zero]

end ProtogaLattice.RoK.Batch
