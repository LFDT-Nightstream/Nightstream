import ProtogaLattice.Proofs.Transcript.Duplex.PermOracle
import ProtogaLattice.Proofs.Security.Oracle.Trace
import Mathlib.Data.Nat.Choose.Basic

/-! # Ordered hits on fresh forward replies of a two-sided permutation oracle -/

namespace ProtogaLattice.RoK.OrderedReplies
open Equiv Finset PermQuery
open scoped Classical BigOperators
variable {S α : Type} [Fintype S] [DecidableEq S]
private noncomputable def mass (h : List (S × S)) (E : Perm S → Prop) : ℚ :=
  (univ.filter fun p => Agrees p h ∧ E p).card

private theorem splitMass (h : List (S × S)) (t : PermQuery S) (E : S → Perm S → Prop) :
    mass h (fun p => E (answer p t) p) = ∑ u, mass (reveal t u :: h) (E u) := by
  unfold mass
  rw [card_eq_sum_card_fiberwise (f := fun p : Perm S => answer p t) (t := univ)
    (fun _ _ => mem_coe.mpr (mem_univ _))]
  push_cast
  refine sum_congr rfl fun u _ => congrArg (fun s : Finset (Perm S) => (#s : ℚ)) ?_
  ext p
  simp only [mem_filter,mem_univ,true_and,agrees_reveal_cons]
  constructor <;> rintro ⟨⟨h,e⟩,a⟩
  · subst u; exact ⟨⟨h,rfl⟩,e⟩
  · subst u; exact ⟨⟨h,a⟩,rfl⟩

private theorem fiberMass (h : List (S × S)) (t : PermQuery S) (fresh : ¬Known h t)
    (F : Finset S) (d : ℕ) (pos : 0 < d) (room : d ≤ Fintype.card S - (dom h).card) :
    ∑ u ∈ F, mass (reveal t u :: h) (fun _ => True) ≤
      (#F : ℚ) / d * mass h (fun _ => True) := by
  have each (u : S) : mass (reveal t u :: h) (fun _ => True) ≤ mass h (fun _ => True) / d := by
    apply (le_div_iff₀ (by exact_mod_cast pos)).mpr
    simp only [mass,and_true]
    exact (mul_le_mul_of_nonneg_left (by exact_mod_cast room) (Nat.cast_nonneg _)).trans
      (card_agrees_reveal_le fresh u)
  calc
    _ ≤ ∑ _u ∈ F, mass h (fun _ => True) / d := sum_le_sum fun u _ => each u
    _ = _ := by simp; ring

def FreshForward (h : List (S × S)) (t : PermQuery S) : Prop :=
  ∃ x, t = Sum.inl x ∧ ¬ Known h t

noncomputable def ordered (targets : List (Finset S)) (h : List (S × S)) :
    List (PermQuery S × S) → Prop
  | [] => targets = []
  | (t,u)::tr =>
    let h' := reveal t u :: h
    match targets with
    | [] => True
    | F::Fs => ordered (F::Fs) h' tr ∨ (FreshForward h t ∧ u ∈ F ∧ ordered Fs h' tr)

private def coeff (n k : ℕ) (r : ℚ) := (n.choose k : ℚ) * r^k

private theorem pascal (n k : ℕ) (r : ℚ) :
    coeff n (k+1) r + coeff n k r * r = coeff (n+1) (k+1) r := by
  simp only [coeff,Nat.choose_succ_succ,Nat.cast_add,pow_succ]; ring

private theorem count {A : OracleComp (PermQuery S) S α} {n : ℕ} (budget : A.QueryBound n)
    (h : List (S × S)) (fs : List (Finset S)) (B d : ℕ) (width : ∀ F ∈ fs, #F ≤ B)
    (pos : 0 < d) (room : (dom h).card + n ≤ Fintype.card S + 1 - d)
    (available : d ≤ Fintype.card S) :
    mass h (fun p => ordered fs h (A.trace (answer p))) ≤
      coeff n fs.length ((B : ℚ)/d) * mass h (fun _ => True) := by
  induction budget generalizing h fs with
  | pure a n =>
    cases fs with
    | nil => simp [OracleComp.trace,ordered,coeff]
    | cons F fs => simp [OracleComp.trace,ordered,mass,coeff]; positivity
  | @query t k n _ ih =>
    cases fs with
    | nil => simp [OracleComp.trace,ordered,coeff]
    | cons F fs =>
      let H := fun u => reveal t u :: h
      let r : ℚ := (B : ℚ)/d
      let total := fun u => mass (H u) (fun _ => True)
      let check := fun (xs : List (Finset S)) u p => ordered xs (H u) ((k u).trace (answer p))
      have room' (u : S) : (dom (H u)).card + n ≤ Fintype.card S + 1 - d := by
        have step : (dom (H u)).card ≤ (dom h).card + 1 := by
          simpa [H,dom] using card_insert_le (reveal t u).1 (dom h)
        omega
      have skip (u : S) := ih u (H u) (F::fs) width (room' u)
      have take' (u : S) := ih u (H u) fs (fun f hf => width f (.tail _ hf)) (room' u)
      have allMass : ∑ u, total u = mass h (fun _ => True) := (splitMass h t (fun _ _ => True)).symm
      let good := if FreshForward h t then F else ∅
      have hit : ∑ u ∈ good, total u ≤ r * mass h (fun _ => True) := by
        by_cases fresh : FreshForward h t
        · simp only [good,fresh,↓reduceIte]
          exact (fiberMass h t fresh.choose_spec.2 F d pos (by omega)).trans
            (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (by exact_mod_cast width F (.head _))
              (Nat.cast_nonneg _)) (Nat.cast_nonneg _))
        · simp only [good,fresh,↓reduceIte,sum_empty]; exact mul_nonneg (by positivity) (Nat.cast_nonneg _)
      have branch (u : S) : mass (H u) (fun p => check (F::fs) u p ∨
          (FreshForward h t ∧ u ∈ F ∧ check fs u p)) ≤
          coeff n (fs.length+1) r * total u + (if u ∈ good then coeff n fs.length r * total u else 0) := by
        by_cases hu : u ∈ good
        · simp only [hu,↓reduceIte]
          refine le_trans ?_ (add_le_add (skip u) (take' u))
          unfold mass
          rw [← Nat.cast_add]
          apply Nat.cast_le.mpr
          refine le_trans (card_le_card ?_) (card_union_le _ _)
          intro p hp
          simp only [mem_filter,mem_univ,true_and] at hp
          obtain ⟨ha,hm | ⟨_,_,hm⟩⟩ := hp
          · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _,ha,hm⟩)
          · exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _,ha,hm⟩)
        · simp only [hu,↓reduceIte,add_zero]
          have no : ¬(FreshForward h t ∧ u ∈ F) := by
            rintro ⟨hf,hm⟩; exact hu (by simpa [good,hf] using hm)
          simp only [← and_assoc,no,false_and,or_false]
          exact skip u
      change mass h (fun p => check (F::fs) (answer p t) p ∨
        (FreshForward h t ∧ answer p t ∈ F ∧ check fs (answer p t) p)) ≤ _
      rw [splitMass h t (fun u p => check (F::fs) u p ∨ (FreshForward h t ∧ u ∈ F ∧ check fs u p))]
      calc
        _ ≤ _ := sum_le_sum fun u _ => branch u
        _ = coeff n (fs.length+1) r * mass h (fun _ => True) + coeff n fs.length r * ∑ u ∈ good, total u := by
          rw [sum_add_distrib,← mul_sum,allMass,mul_sum,← sum_filter]
          simp
        _ ≤ _ := add_le_add_right (mul_le_mul_of_nonneg_left hit (by dsimp [coeff,r]; positivity)) _
        _ = _ := by rw [← mul_assoc,← add_mul,pascal]; rfl
theorem rate {A : OracleComp (PermQuery S) S α} {n : ℕ} (budget : A.QueryBound n)
    (h : List (S × S)) (fs : List (Finset S)) (B d : ℕ) (width : ∀ F ∈ fs, #F ≤ B)
    (pos : 0 < d) (room : (dom h).card + n ≤ Fintype.card S + 1 - d) (available : d ≤ Fintype.card S) :
    (#{p : Perm S | Agrees p h ∧ ordered fs h (A.trace (answer p))} : ℚ) /
      #{p : Perm S | Agrees p h} ≤ (n.choose fs.length : ℚ) * ((B : ℚ)/d)^fs.length := by
  by_cases nz : 0 < #{p : Perm S | Agrees p h}
  · apply (div_le_iff₀ (by exact_mod_cast nz)).mpr
    simpa only [mass,and_true,coeff] using count budget h fs B d width pos room available
  · simp only [Nat.not_lt, Nat.le_zero] at nz
    rw [nz,Nat.cast_zero,div_zero]
    positivity

end ProtogaLattice.RoK.OrderedReplies
