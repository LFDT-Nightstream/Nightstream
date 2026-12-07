import ProtogaLattice.Implementation.Compression.Akita.Digits.Range
import ProtogaLattice.Proofs.Compression.Lib.Combination
import ProtogaLattice.Proofs.Compression.Game.SumCheck

/-!
# Akita's Stage 2 relation for the coefficient-packing, infinity-norm route

Akita, ePrint 2026/1983 §6.1; d50f700 `stages/stage1.rs::verify_stage1`,
`stages/stage2.rs::{replay_stage2, expected_output_claim}`. The range-image claim, relation
claim and opening claim precede the Stage 2 batching challenge. The claimed witness evaluation
arrives after the cubic sumcheck challenges. Successful terminal validation carries it into the next fold.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoRelation

open Compression Compression.Lib Compression.Game AkitaDigitRange
open scoped BigOperators

variable {K : Type} [Field K]

def input (beta imageEval relationClaim openingClaim : K) : K :=
  beta * imageEval + relationClaim + openingClaim

def output (beta equality relationWeight binaryWeight witness : K) : K :=
  witness * relationWeight + (beta * equality + binaryWeight) * image witness

/-- `linear` adds the relation, packing and compression linear weights. `binary` includes
the earlier binary batching challenge and its support selector; it is zero for raw payloads. -/
structure Tables (K : Type) where
  witness : ℕ → K
  linear : ℕ → K
  binary : ℕ → K

def slots (t : Tables K) (stage1 : List K) : Fin 4 → ℕ → K :=
  ![t.witness,t.linear,eqAt stage1,t.binary]

noncomputable def cubic (beta : K) : MvPolynomial (Fin 4) K :=
  let x := MvPolynomial.X (R := K)
  x 0 * x 1 + (MvPolynomial.C beta * x 2 + x 3) * (x 0 * (x 0 + 1))

theorem cubic_degree (beta : K) : (cubic beta).totalDegree ≤ 3 := by
  open MvPolynomial in
    unfold cubic
    refine (totalDegree_add _ _).trans (max_le ?_ ?_)
    · exact (totalDegree_mul _ _).trans (by simp)
    · refine (totalDegree_mul _ _).trans ?_
      have weight := totalDegree_add (C beta * X (2 : Fin 4)) (X 3)
      have factor := totalDegree_add (X (R := K) (0 : Fin 4)) 1
      have binary := totalDegree_mul (C beta) (X (2 : Fin 4))
      have quad := totalDegree_mul (X (R := K) (0 : Fin 4)) (X 0 + 1)
      simp only [totalDegree_C,totalDegree_X,totalDegree_one] at *
      omega

theorem cubic_eval (beta : K) (row : Fin 4 → K) :
    MvPolynomial.eval row (cubic beta) = output beta (row 2) (row 1) (row 3) (row 0) := by
  simp [cubic,output,image]

def otherClaim (t : Tables K) (n : ℕ) : K :=
  cubeSum n fun i => t.witness i * t.linear i + t.binary i * image (t.witness i)

noncomputable def truth (t : Tables K) (stage1 : List K) (beta : K) :=
  combTruth stage1.length (slots t stage1) (cubic beta)

noncomputable def rounds (t : Tables K) (stage1 : List K) (beta : K) :=
  combRound stage1.length (slots t stage1) (cubic beta)

theorem model (t : Tables K) (stage1 : List K) (beta : K) :
    RoundTruth 3 stage1.length (truth t stage1 beta) (rounds t stage1 beta) :=
  combRound_truth _ _ _ _ (cubic_degree beta)

theorem initial (t : Tables K) (stage1 : List K) (beta : K) :
    truth t stage1 beta [] = beta * mle stage1 (fun i => image (t.witness i)) + otherClaim t stage1.length := by
  rw [truth,combTruth_nil,mle_eq_cubeSum,← cubeSum_mul_left,otherClaim,← cubeSum_add]
  congr 1
  funext i
  rw [cubic_eval]
  simp only [slots,output,Matrix.cons_val_zero,Matrix.cons_val_one,Matrix.cons_val]
  ring

theorem final (t : Tables K) (stage1 point : List K) (beta : K) (len : point.length = stage1.length) :
    truth t stage1 beta point = output beta (eqEval stage1 point) (mle point t.linear)
      (mle point t.binary) (mle point t.witness) := by
  unfold truth
  rw [← len,combTruth_final,cubic_eval,← mle_eqAt stage1 point len]
  rfl

variable [Fintype K] [DecidableEq K]

noncomputable def batchRoots (t : Tables K) (stage1 : List K) (imageEval relationClaim openingClaim : K) :=
  zeros (linePoly (relationClaim + openingClaim - otherClaim t stage1.length)
    (imageEval - mle stage1 (fun i => image (t.witness i))))

theorem batch_charge (t : Tables K) (stage1 : List K) (imageEval relationClaim openingClaim : K) :
    density (batchRoots t stage1 imageEval relationClaim openingClaim) ≤ 1 / Fintype.card K :=
  density_linePoly_le ..

theorem batch_root (t : Tables K) (stage1 : List K) (imageEval relationClaim openingClaim beta : K)
    (wrong : imageEval ≠ mle stage1 (fun i => image (t.witness i)))
    (same : input beta imageEval relationClaim openingClaim = truth t stage1 beta []) :
    beta ∈ batchRoots t stage1 imageEval relationClaim openingClaim := by
  rw [input,initial] at same
  rw [batchRoots,zeros,ite_eq_right (linePoly_ne_zero (Or.inr (sub_ne_zero.mpr wrong)))]
  refine Finset.mem_filter.mpr ⟨Finset.mem_univ _,?_⟩
  rw [linePoly_eval]
  linear_combination same

theorem batch_loss (t : Tables K) (stage1 : List K) (imageEval relationClaim openingClaim : K)
    (wrong : imageEval ≠ mle stage1 (fun i => image (t.witness i))) :
    density (Finset.univ.filter fun beta : K =>
      input beta imageEval relationClaim openingClaim = truth t stage1 beta []) ≤ 1 / Fintype.card K := by
  exact (density_mono fun beta inside => batch_root t stage1 imageEval relationClaim openingClaim beta wrong
    (Finset.mem_filter.mp inside).2).trans (batch_charge ..)

def Checks (t : Tables K) (stage1 : List K) (beta : K) (out : Option (List K × K)) : Prop :=
  ∃ point value, out = some (point,value) ∧ point.length = stage1.length ∧
    value = output beta (eqEval stage1 point) (mle point t.linear) (mle point t.binary) (mle point t.witness)

theorem rounds_avoid (t : Tables K) (stage1 : List K) (beta claim : K)
    (wrong : claim ≠ truth t stage1 beta []) :
    (sumcheck 3 (rounds t stage1 beta) stage1.length [] claim).Avoids (fun out => ¬ Checks t stage1 beta out) := by
  have fits : ([] : List K).length + stage1.length ≤ stage1.length := by simp
  have clear := sumcheck_avoids 3 _ _ _ (model t stage1 beta) _ [] claim fits
  apply clear.mono
  rintro out off ⟨point,value,accepted,len,eq⟩
  apply off point value accepted wrong
  rw [final t stage1 point beta len]
  exact eq

theorem wrong_input_loss (t : Tables K) (stage1 : List K) (beta claim : K)
    (wrong : claim ≠ truth t stage1 beta []) (s : Strategy (Option (List K × K))) :
    prob s (sumcheck 3 (rounds t stage1 beta) stage1.length [] claim) (Checks t stage1 beta) ≤
      stage1.length * (3 / (Fintype.card K : ℝ)) := by
  have fits : ([] : List K).length + stage1.length ≤ stage1.length := by simp
  simpa only [not_not,Nat.cast_ofNat] using
    prob_not_le s _ _ _ (rounds_avoid t stage1 beta claim wrong)
      (sumcheck_costLe 3 _ _ (model t stage1 beta).degree _ [] claim fits)

open Classical in
noncomputable def game (t : Tables K) (stage1 : List K) (imageEval relationClaim openingClaim : K) : Game Bool :=
  .draw K (batchRoots t stage1 imageEval relationClaim openingClaim) fun beta =>
    (sumcheck 3 (rounds t stage1 beta) stage1.length [] (input beta imageEval relationClaim openingClaim)).bind
      fun out => .pure (decide (Checks t stage1 beta out))

theorem avoids (t : Tables K) (stage1 : List K) (imageEval relationClaim openingClaim : K)
    (wrong : imageEval ≠ mle stage1 (fun i => image (t.witness i))) :
    (game t stage1 imageEval relationClaim openingClaim).Avoids (· = false) := by
  classical
  intro beta outside
  rw [avoids_bind]
  apply (rounds_avoid t stage1 beta _ (fun eq => outside (batch_root _ _ _ _ _ _ wrong eq))).mono
  intro out absent
  exact decide_eq_false absent

theorem cost (t : Tables K) (stage1 : List K) (imageEval relationClaim openingClaim : K) :
    (game t stage1 imageEval relationClaim openingClaim).CostLe ((1 + 3 * (stage1.length : ℝ)) / Fintype.card K) := by
  let rest := (stage1.length : ℝ) * (3 / (Fintype.card K : ℝ))
  refine ⟨rest,?_,?_⟩
  · have charge := batch_charge t stage1 imageEval relationClaim openingClaim
    exact (add_le_add_left charge rest).trans_eq (by unfold rest; ring)
  · intro beta
    let claim := input beta imageEval relationClaim openingClaim
    have fits : ([] : List K).length + stage1.length ≤ stage1.length := by simp
    have roundCost := sumcheck_costLe 3 _ _ (model t stage1 beta).degree _ [] claim fits
    have bound : (sumcheck 3 (rounds t stage1 beta) stage1.length [] claim).CostLe rest := roundCost
    rw [← add_zero rest]
    apply costLe_bind bound
    intro out
    exact le_refl 0

/-- A uniform Stage 2 batch coefficient is followed by sequential uniform sumcheck
challenges. The table and input claims are fixed before the batch; each subsequent
prover strategy can depend on that batch. The endpoint checks the same table's witness
evaluation and prepared weights, as required of the downstream opening and setup checks. -/
theorem uniform_loss (t : Tables K) (stage1 : List K) (imageEval relationClaim openingClaim : K)
    (wrong : imageEval ≠ mle stage1 (fun i => image (t.witness i)))
    (s : K → Strategy (Option (List K × K))) :
    (𝔼 beta : K, prob (s beta) (sumcheck 3 (rounds t stage1 beta) stage1.length []
      (input beta imageEval relationClaim openingClaim)) (Checks t stage1 beta)) ≤
      (1 + 3 * (stage1.length : ℝ)) / Fintype.card K := by
  classical
  let masked := Finset.univ.filter fun beta : K =>
    input beta imageEval relationClaim openingClaim = truth t stage1 beta []
  let cost : ℝ := stage1.length * (3 / (Fintype.card K : ℝ))
  have each (beta : K) : prob (s beta) (sumcheck 3 (rounds t stage1 beta) stage1.length []
      (input beta imageEval relationClaim openingClaim)) (Checks t stage1 beta) ≤
        (if beta ∈ masked then (1 : ℝ) else 0) + cost := by
    by_cases mem : beta ∈ masked
    · rw [ite_eq_left mem]
      exact (prob_le_one ..).trans (le_add_of_nonneg_right (by dsimp [cost]; positivity))
    · rw [ite_eq_right mem,zero_add]
      apply wrong_input_loss
      simpa only [masked,Finset.mem_filter,Finset.mem_univ,true_and] using mem
  apply (Finset.expect_le_expect fun beta _ => each beta).trans
  rw [Finset.expect_add_distrib,Fintype.expect_const,Finset.expect_eq_sum_div_card,Finset.sum_boole,Finset.card_univ]
  simp only [Finset.filter_mem_eq_inter,Finset.univ_inter]
  have rare := batch_loss t stage1 imageEval relationClaim openingClaim wrong
  calc
    _ ≤ 1 / (Fintype.card K : ℝ) + cost := add_le_add_left rare _
    _ = _ := by unfold cost; ring

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoRelation
