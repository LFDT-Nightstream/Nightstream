import ProtogaLattice.Proofs.Compression.Akita.Physical.Norm
import ProtogaLattice.Proofs.Compression.Game.SumCheck
import ProtogaLattice.Proofs.Compression.Lib.Combination

/-! # Soundness of the fused physical norm sumcheck
Akita d50f700, `stages/physical_l2_norm.rs` and `stages/stage1.rs`.
The uniform game checks both endpoint evaluations against fixed tables. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalSumcheck

open Compression Compression.Lib Compression.Game CompressedArgument AkitaTerminalPhysicalRange
open MvPolynomial
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev P := MvPolynomial (Fin 3) E
noncomputable def quartet (j : Nat) : P :=
  ((List.range 4).map fun k => X 1 - C (((4*j+k)*(4*j+k+1) : Nat) : E)).prod

noncomputable def leaves (indices : List Nat) (gamma : E) : P :=
  indices.foldr (fun j acc => acc * C gamma + quartet j) 0

noncomputable def fusedPolynomial (quartets : Nat) (gamma merge : E) : P :=
  X 0 * leaves (List.range quartets) gamma + C merge * (X 2)^2

theorem quartet_degree (j : Nat) : (quartet j).totalDegree ≤ 4 := by
  apply (totalDegree_list_prod _).trans
  have d (c : E) : (X (1 : Fin 3) - C c).totalDegree ≤ 1 :=
    (totalDegree_sub_C_le ..).trans (by simp)
  simp only [List.range_succ,List.range_zero,List.map_nil,List.map_cons,List.nil_append,
    List.cons_append,List.sum_cons,List.sum_nil]
  grind

theorem leaves_degree (indices : List Nat) (gamma : E) : (leaves indices gamma).totalDegree ≤ 4 := by
  induction indices with
  | nil => simp [leaves]
  | cons j js ih =>
    change (leaves js gamma * C gamma + quartet j).totalDegree ≤ 4
    apply (totalDegree_add _ _).trans
    exact max_le ((totalDegree_mul _ _).trans (by simpa using ih)) (quartet_degree j)

theorem degree (quartets : Nat) (gamma merge : E) : (fusedPolynomial quartets gamma merge).totalDegree ≤ 5 := by
  unfold fusedPolynomial
  apply (totalDegree_add _ _).trans
  refine max_le ((totalDegree_mul _ _).trans ?_) ((totalDegree_mul _ _).trans ?_)
  · simp only [totalDegree_X]
    have := leaves_degree (List.range quartets) gamma
    omega
  · have := totalDegree_pow (X (R := E) (2 : Fin 3)) 2
    simp only [totalDegree_C,totalDegree_X,Nat.zero_add,mul_one] at *
    omega

theorem leaves_eval (indices : List Nat) (gamma : E) (r : Fin 3 → E) :
    eval r (leaves indices gamma) = AkitaFactored.horner (indices.map fun j =>
      ((List.range 4).map fun k => r 1 - ((4*j+k)*(4*j+k+1) : Nat)).prod) gamma := by
  induction indices with
  | nil => simp [leaves,AkitaFactored.horner]
  | cons j js ih =>
    change eval r (leaves js gamma * C gamma + quartet j) = _
    rw [map_add,map_mul,eval_C,ih]
    congr 1
    simp [quartet, show List.range 4 = [0,1,2,3] from rfl]

theorem eval_fused (quartets : Nat) (gamma merge : E) (r : Fin 3 → E) :
    eval r (fusedPolynomial quartets gamma merge) = r 0 * leafValueAt quartets gamma (r 1) + merge * (r 2)^2 := by
  simp [fusedPolynomial,leaves_eval,leafValueAt]

structure Tables where
  image : Nat → E
  response : Nat → E

def Tables.slots (t : Tables) (point : List E) : Fin 3 → Nat → E :=
  ![eqAt point,t.image,t.response]

def Tables.norm (t : Tables) (n : Nat) := cubeSum n fun j => (t.response j)^2

def Tables.rangeClaim (t : Tables) (point : List E) (quartets : Nat) (gamma : E) :=
  mle point fun j => leafValueAt quartets gamma (t.image j)

noncomputable def truth (t : Tables) (point : List E) (quartets : Nat) (gamma merge : E) :=
  combTruth point.length (t.slots point) (fusedPolynomial quartets gamma merge)

noncomputable def rounds (t : Tables) (point : List E) (quartets : Nat) (gamma merge : E) :=
  combRound point.length (t.slots point) (fusedPolynomial quartets gamma merge)

theorem model (t : Tables) (point : List E) (quartets : Nat) (gamma merge : E) :
    RoundTruth 5 point.length (truth t point quartets gamma merge) (rounds t point quartets gamma merge) :=
  combRound_truth _ _ _ _ (degree quartets gamma merge)

theorem initial (t : Tables) (point : List E) (quartets : Nat) (gamma merge : E) :
    truth t point quartets gamma merge [] = t.rangeClaim point quartets gamma + merge * t.norm point.length := by
  rw [truth,combTruth_nil,Tables.rangeClaim,mle_eq_cubeSum,Tables.norm,← cubeSum_mul_left,← cubeSum_add]
  congr 1
  funext i
  rw [eval_fused]
  rfl

theorem final (t : Tables) (point next : List E) (quartets : Nat) (gamma merge : E)
    (len : next.length = point.length) :
    truth t point quartets gamma merge next = eqEval point next * leafValueAt quartets gamma (mle next t.image) +
      merge * (mle next t.response)^2 := by
  unfold truth
  rw [← len,combTruth_final,eval_fused,← mle_eqAt point next len]
  rfl

noncomputable def batchRoots (t : Tables) (point : List E) (quartets : Nat) (gamma range norm : E) :=
  zeros (linePoly (range - t.rangeClaim point quartets gamma) (norm - t.norm point.length))

theorem inputs_root (t : Tables) (point : List E) (quartets : Nat) (gamma range norm merge : E)
    (wrong : range ≠ t.rangeClaim point quartets gamma ∨ norm ≠ t.norm point.length)
    (eqn : range + merge * norm = truth t point quartets gamma merge []) :
    merge ∈ batchRoots t point quartets gamma range norm := by
  rw [initial] at eqn
  rw [batchRoots,zeros,ite_eq_right (linePoly_ne_zero (wrong.imp sub_ne_zero.mpr sub_ne_zero.mpr))]
  simp only [Finset.mem_filter,Finset.mem_univ,true_and,linePoly_eval]
  linear_combination eqn

theorem batch_root (t : Tables) (point : List E) (quartets : Nat) (gamma range norm merge : E)
    (wrong : norm ≠ t.norm point.length)
    (eqn : range + merge * norm = truth t point quartets gamma merge []) :
    merge ∈ batchRoots t point quartets gamma range norm :=
  inputs_root t point quartets gamma range norm merge (Or.inr wrong) eqn

def Checks (t : Tables) (point : List E) (quartets : Nat) (gamma merge : E) (out : Option (List E × E)) : Prop :=
  ∃ next value, out = some (next,value) ∧ next.length = point.length ∧
    value = eqEval point next * leafValueAt quartets gamma (mle next t.image) + merge * (mle next t.response)^2

theorem rounds_avoid (t : Tables) (point : List E) (quartets : Nat) (gamma merge claim : E)
    (wrong : claim ≠ truth t point quartets gamma merge []) :
    (sumcheck 5 (rounds t point quartets gamma merge) point.length [] claim).Avoids
      (fun out => ¬ Checks t point quartets gamma merge out) := by
  have fits : ([] : List E).length + point.length ≤ point.length := by simp
  apply (sumcheck_avoids 5 _ _ _ (model t point quartets gamma merge) _ [] claim fits).mono
  rintro out off ⟨next,value,accepted,len,eqn⟩
  apply off next value accepted wrong
  rw [final t point next quartets gamma merge len]
  exact eqn

open Classical in
noncomputable def game (t : Tables) (leaf : Leaf) (quartets : Nat) (reported : E) : Game Bool :=
  .draw E (batchRoots t leaf.point quartets leaf.gamma leaf.input reported) fun merge =>
    (sumcheck 5 (rounds t leaf.point quartets leaf.gamma merge) leaf.point.length []
      (leaf.input + merge * reported)).bind fun out =>
        .pure (decide (Checks t leaf.point quartets leaf.gamma merge out))

theorem uniform_loss (t : Tables) (leaf : Leaf) (quartets : Nat) (reported : E)
    (wrong : reported ≠ t.norm leaf.point.length) (s : Strategy Bool) :
    prob s (game t leaf quartets reported) (· = true) ≤
      (1 + 5 * (leaf.point.length : ℝ)) / (Params.v1Modulus : ℝ)^2 := by
  classical
  have avoid : (game t leaf quartets reported).Avoids (· = false) := by
    intro merge outside
    rw [avoids_bind]
    apply (rounds_avoid _ _ _ _ _ _ (fun eqn => outside (batch_root _ _ _ _ _ _ _ wrong eqn))).mono
    intro out absent
    exact decide_eq_false absent
  let rest : ℝ := leaf.point.length * (5 / (Fintype.card E : ℝ))
  have cost : (game t leaf quartets reported).CostLe ((1 + 5 * (leaf.point.length : ℝ)) / Fintype.card E) := by
    refine ⟨rest,?_,?_⟩
    · have charge : density (batchRoots t leaf.point quartets leaf.gamma leaf.input reported) ≤
          1 / (Fintype.card E : ℝ) := density_linePoly_le ..
      exact (add_le_add_left charge rest).trans_eq (by unfold rest; ring)
    · intro merge
      have fits : ([] : List E).length + leaf.point.length ≤ leaf.point.length := by simp
      have bound := sumcheck_costLe 5 _ _ (model t leaf.point quartets leaf.gamma merge).degree _ []
        (leaf.input + merge * reported) fits
      rw [← add_zero rest]
      apply costLe_bind bound
      intro out
      exact le_refl 0
  simpa only [Bool.not_eq_false,E,Fq2.card,Nat.cast_pow] using prob_not_le s _ _ _ avoid cost

open AkitaPhysicalNorm in
def paddedResponse (shape : Shape) (digits : Fin shape.count → Fin shape.digits → E) (i : Nat) : E :=
  if h : i < shape.count then ∑ j, digits ⟨i,h⟩ j * (shape.basis : E)^j.val else 0

open AkitaPhysicalNorm in
theorem padded_norm (shape : Shape) (digits : Fin shape.count → Fin shape.digits → E) (image : Nat → E)
    (n : Nat) (fits : shape.count ≤ 2^n) :
    (Tables.mk image (paddedResponse shape digits)).norm n = shape.fieldNorm digits := by
  unfold Tables.norm
  rw [cubeSum_eq_sum_range]
  let f := fun i => (paddedResponse shape digits i)^2
  change ∑ i ∈ Finset.range (2^n), f i = _
  have pad : ∑ i ∈ Finset.range shape.count, f i = ∑ i ∈ Finset.range (2^n), f i := by
    apply Finset.sum_subset (Finset.range_mono fits)
    intro i _ outside
    simp only [Finset.mem_range] at outside
    simp [f,paddedResponse,outside]
  rw [← pad,← Fin.sum_univ_eq_sum_range]
  apply Finset.sum_congr rfl
  intro i _
  simp [f,paddedResponse,i.isLt]

open AkitaPhysicalNorm in
theorem integer_or_loss (row : Nat × Nat) (level : Nat) (shape : Shape)
    (profile : registered row level = some shape) (leaf : Leaf) (quartets cap : Nat) (out : DirectRange)
    (accepted : readDirectRange quartets leaf cap = some out)
    (digits : Fin shape.count → Fin shape.digits → E) (rangeValid : ∀ i j, roots (shape.basis/2) (digits i j) = 0)
    (image : Nat → E) (fits : shape.count ≤ 2^leaf.point.length) (strategy : Strategy Bool) :
    let reported := wordValue (leaf.remaining.take 16)
    let t := Tables.mk image (paddedResponse shape digits)
    (∃ z : Fin shape.count → Fin shape.digits → Int,
      (∀ i j, -((shape.basis/2 : Nat) : Int) ≤ z i j ∧ z i j < (shape.basis/2 : Nat) ∧ digits i j = (z i j : E)) ∧
      shape.squaredNorm z = reported ∧ shape.squaredNorm z ≤ cap) ∨
    prob strategy (game t leaf quartets (reported : E)) (· = true) ≤
      (1 + 5 * (leaf.point.length : ℝ)) / (Params.v1Modulus : ℝ)^2 := by
  dsimp only
  by_cases eqn : (wordValue (leaf.remaining.take 16) : E) = shape.fieldNorm digits
  · exact Or.inl (accepted_integer_norm row level shape profile leaf quartets cap out accepted digits rangeValid eqn)
  · apply Or.inr
    apply uniform_loss
    rwa [padded_norm shape digits image leaf.point.length fits]

end ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalSumcheck
