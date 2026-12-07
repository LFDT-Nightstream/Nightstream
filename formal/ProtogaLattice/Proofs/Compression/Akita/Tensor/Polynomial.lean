import ProtogaLattice.Proofs.Compression.Akita.Terminal.Relation.Packing
import ProtogaLattice.Foundations.Sumcheck.Tree

/-!
# Individual degrees of the terminal source and extension factors

Akita Lemma 10.28 (ePrint 2026/1983). The native extension factor and terminal source
polynomial each have degree at most one in every scalar challenge. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTensorPolynomial

open CompressedArgument AkitaRecursiveExtension MvPolynomial
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Poly (n : ℕ) := MvPolynomial (Fin n) E

noncomputable def affine {n} (i : Fin n) (a b : E) : Poly n :=
  C a + X i * C (b-a)

theorem affine_eval {n} (r : Fin n → E) (i : Fin n) (a b : E) :
    eval r (affine i a b) = interp (r i) a b := by
  simp [affine,interp]
  ring

theorem affine_degree {n} (j i : Fin n) (a b : E) :
    (affine i a b).degreeOf j ≤ if j=i then 1 else 0 := by
  refine (degreeOf_add_le ..).trans (max_le ?_ ?_)
  · simp
  · apply (degreeOf_mul_le ..).trans
    rw [degreeOf_C,Nat.add_zero,degreeOf_X]

noncomputable def step {n} (v : Poly n × Poly n) (p : Fin n × E) : Poly n × Poly n :=
  let a := affine p.1 ⟨(1-p.2).re,0⟩ ⟨p.2.re,0⟩
  let b := affine p.1 ⟨(1-p.2).im,0⟩ ⟨p.2.im,0⟩
  (v.1*a + 2*v.2*b,v.1*b + v.2*a)

theorem step_eval {n} (r : Fin n → E) (v : Poly n × Poly n) (p : Fin n × E) :
    (eval r (step v p).1,eval r (step v p).2) =
      tensorStep (eval r v.1,eval r v.2) (p.2,r p.1) := by
  simp [step,tensorStep,affine_eval]

def occurrences {n} (j : Fin n) (xs : List (Fin n × E)) : ℕ :=
  xs.countP fun p => p.1 = j

theorem step_degree {n d} (j : Fin n) (v : Poly n × Poly n) (p : Fin n × E)
    (h : v.1.degreeOf j ≤ d ∧ v.2.degreeOf j ≤ d) :
    (step v p).1.degreeOf j ≤ d + (if j=p.1 then 1 else 0) ∧
    (step v p).2.degreeOf j ≤ d + (if j=p.1 then 1 else 0) := by
  have two : (2 * v.2).degreeOf j ≤ d := by
    rw [show (2 : Poly n) = C (2 : E) by exact (map_ofNat C 2).symm]
    exact (degreeOf_C_mul_le ..).trans h.2
  constructor <;> apply (degreeOf_add_le ..).trans <;> apply max_le
  all_goals apply (degreeOf_mul_le ..).trans
  all_goals exact add_le_add (by first | exact h.1 | exact h.2 | exact two) (affine_degree ..)

theorem fold_degree {n} (j : Fin n) (xs : List (Fin n × E)) (d : ℕ) (v : Poly n × Poly n)
    (h : v.1.degreeOf j ≤ d ∧ v.2.degreeOf j ≤ d) :
    (xs.foldl step v).1.degreeOf j ≤ d + occurrences j xs ∧
    (xs.foldl step v).2.degreeOf j ≤ d + occurrences j xs := by
  induction xs generalizing v d with
  | nil => simpa [occurrences] using h
  | cons p xs ih =>
    have next := ih _ _ (step_degree j v p h)
    simpa [occurrences,List.countP_cons,eq_comm,Nat.add_assoc,Nat.add_left_comm,Nat.add_comm] using next

theorem fold_eval {n} (r : Fin n → E) (xs : List (Fin n × E)) (v : Poly n × Poly n) :
    (eval r (xs.foldl step v).1,eval r (xs.foldl step v).2) =
      (xs.map fun p => (p.2,r p.1)).foldl tensorStep (eval r v.1,eval r v.2) := by
  induction xs generalizing v with
  | nil => rfl
  | cons p xs ih =>
    simp only [List.foldl_cons,List.map_cons,ih,step_eval]

def coordinates {n} (u : Fin n → E) : List (Fin n × E) :=
  List.ofFn fun i => (i,u i)

noncomputable def polynomial {n} (u : Fin n → E) (eta : E) : Poly n :=
  let v := (coordinates u).foldl step (1,0)
  C (1-eta) * v.1 + C eta * v.2

theorem polynomial_eval {n} (u r : Fin n → E) (eta : E) :
    eval r (polynomial u eta) = factor (List.ofFn u) eta (List.ofFn r) := by
  have h := fold_eval r (coordinates u) (1,0)
  simp only [coordinates,List.map_ofFn,Function.comp_def,map_one,map_zero] at h
  have zip : (List.ofFn u).zip (List.ofFn r) = List.ofFn (fun i => (u i,r i)) := by
    apply List.ext_getElem <;> simp
  rw [factor,zip]
  simpa only [polynomial,coordinates,map_add,map_mul,eval_C,interp] using
    congrArg (fun v : E × E => interp eta v.1 v.2) h

theorem coordinates_once {n} (j : Fin n) (u : Fin n → E) : occurrences j (coordinates u) = 1 := by
  classical
  change (List.ofFn fun i => (i,u i)).countP _ = 1
  rw [List.ofFn_eq_map,List.countP_map]
  simpa [List.count,Function.comp_def,Bool.beq_eq_decide_eq] using List.count_eq_one_of_mem (List.nodup_finRange n) (List.mem_finRange j)

theorem polynomial_degree {n} (u : Fin n → E) (eta : E) (j : Fin n) :
    (polynomial u eta).degreeOf j ≤ 1 := by
  have bound := fold_degree j (coordinates u) 0 (1,0) (by simp)
  rw [coordinates_once,Nat.zero_add] at bound
  apply (degreeOf_add_le ..).trans (max_le ?_ ?_)
  · exact (degreeOf_C_mul_le ..).trans bound.1
  · exact (degreeOf_C_mul_le ..).trans bound.2

open AkitaTerminalCheck AkitaTerminalPacking

noncomputable def basis {n} (ks : List (Fin n)) (index : ℕ) (start : ℕ := 0) : Poly n :=
  ((ks.zipIdx start).map fun (k,t) => if index.testBit t then X k else 1-X k).prod

theorem basis_eval {n} (r : Fin n → E) (ks : List (Fin n)) (index : ℕ) :
    eval r (basis ks index) = lagrange (ks.map r) index := by
  unfold basis lagrange
  rw [List.zipIdx_map,List.map_map,map_list_prod,List.map_map]
  congr 1
  apply List.map_congr_left
  intro p _
  cases p with
  | mk k t => cases h : index.testBit t <;> simp [h]

theorem basis_degree {n} (j : Fin n) (ks : List (Fin n)) (index start : ℕ) :
    (basis ks index start).degreeOf j ≤ ks.count j := by
  induction ks generalizing start with
  | nil => simp [basis]
  | cons k ks ih =>
    change ((if index.testBit start then X k else 1-X k) * basis ks index (start+1)).degreeOf j ≤ _
    have one : ((if index.testBit start then X k else 1-X k) : Poly n).degreeOf j ≤ if j=k then 1 else 0 := by
      split
      · rw [degreeOf_X]
      · exact (degreeOf_sub_le ..).trans (by simp only [degreeOf_one,degreeOf_X]; omega)
    apply (degreeOf_mul_le ..).trans
    have h := add_le_add one (ih (start+1))
    by_cases eqn : j=k
    · subst k
      rw [List.count_cons_self]
      simpa only [ite_true,Nat.add_comm 1] using h
    · rw [List.count_cons_of_ne (Ne.symm eqn)]
      simpa only [ite_eq_right eqn,Nat.zero_add] using h

abbrev slots := (List.finRange 16).take 5
abbrev positions := ((List.finRange 16).drop 5).take 8
abbrev blocks := (List.finRange 16).drop 13

noncomputable def innerPoly (z : Ring) : Poly 16 :=
  ∑ i : Fin 16, (C (psiSlot z i false) * basis slots (slot i false).val +
                 C (psiSlot z i true) * basis slots (slot i true).val)

noncomputable def blockPoly (z : Z) : Poly 16 :=
  ∑ j, basis positions j.val * innerPoly (z j)

noncomputable def sourcePoly (source : Fin 5 → Z) : Poly 16 :=
  ∑ b, basis blocks b.val * blockPoly (source b)

theorem source_eval (source : Fin 5 → Z) (r : Fin 16 → E) :
    eval r (sourcePoly source) = blockEvaluation (List.ofFn r) source := by
  simp only [sourcePoly,blockPoly,innerPoly,map_sum,map_add,map_mul,eval_C,basis_eval,
    blockEvaluation,evaluateBlock,List.ofFn_eq_map,blocks,positions,slots,List.map_drop,List.map_take]

theorem source_degree (source : Fin 5 → Z) (i : Fin 16) : (sourcePoly source).degreeOf i ≤ 1 := by
  have boundInner (z : Ring) : (innerPoly z).degreeOf i ≤ slots.count i := by
    apply (degreeOf_sum_le ..).trans (Finset.sup_le fun k _ => ?_)
    apply (degreeOf_add_le ..).trans (max_le ?_ ?_)
    all_goals exact (degreeOf_C_mul_le ..).trans (basis_degree ..)
  have boundBlock (z : Z) : (blockPoly z).degreeOf i ≤ positions.count i + slots.count i :=
    (degreeOf_sum_le ..).trans (Finset.sup_le fun j _ =>
      (degreeOf_mul_le ..).trans (add_le_add (basis_degree ..) (boundInner (z j))))
  have unique : ∀ j : Fin 16, blocks.count j + (positions.count j + slots.count j) = 1 := by decide +kernel
  rw [← unique i]
  exact (degreeOf_sum_le ..).trans (Finset.sup_le fun b _ =>
    (degreeOf_mul_le ..).trans (add_le_add (basis_degree ..) (boundBlock (source b))))

end ProtogaLattice.Exec.IVC.Lane.AkitaTensorPolynomial
