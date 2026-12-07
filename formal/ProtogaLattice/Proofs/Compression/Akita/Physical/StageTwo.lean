import ProtogaLattice.Proofs.Compression.Akita.Physical.DigitLayout
import ProtogaLattice.Spec.Compression.Akita.StageTwo.Relation

/-! # Binding the two fused openings to the Stage 2 witness table
Akita d50f700, `stages/stage2.rs::expected_output_claim`. The game fixes both opening
claims and both base tables before sampling the virtual and Stage 2 batching coefficients. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalStageTwo

open Compression Compression.Lib Finset CompressedArgument AkitaPhysicalNorm AkitaPhysicalSumcheck
attribute [local instance] Circuit.fact_nonSquare_v1

def augmented (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E) (eta : E) :
    AkitaStageTwoRelation.Tables E :=
  { t with linear := fun j => t.linear j + eta * weightAt shape stride p j }

theorem other_claim (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E) (eta : E)
    (fits : shape.count ≤ 2^p.length)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^p.length) :
    AkitaStageTwoRelation.otherClaim (augmented t shape stride p eta) p.length =
      AkitaStageTwoRelation.otherClaim t p.length + eta * mle p (virtualTable shape stride t.witness) := by
  unfold AkitaStageTwoRelation.otherClaim
  rw [← virtual_claim shape stride p p.length t.witness fits inside,← cubeSum_mul_left,← cubeSum_add]
  congr 1
  funext i
  simp only [augmented]
  ring

theorem initial (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E) (eta beta : E)
    (fits : shape.count ≤ 2^p.length)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^p.length) :
    AkitaStageTwoRelation.truth (augmented t shape stride p eta) p beta [] =
      beta * mle p (fun j => AkitaDigitRange.image (t.witness j)) + AkitaStageTwoRelation.otherClaim t p.length +
      eta * mle p (virtualTable shape stride t.witness) := by
  rw [AkitaStageTwoRelation.initial,other_claim _ _ _ _ _ fits inside,add_assoc]
  rfl

theorem bad_line {K : Type} [Field K] [Fintype K] [DecidableEq K] (a b : K) (nonzero : b ≠ 0) :
    density (univ.filter fun x : K => a + x*b = 0) ≤ 1 / Fintype.card K := by
  have same : univ.filter (fun x : K => a + x*b = 0) = zeros (linePoly a b) := by
    rw [zeros,ite_eq_right (linePoly_ne_zero (Or.inr nonzero))]
    simp only [linePoly_eval]
  rw [same]
  exact density_linePoly_le ..

theorem affine_pair {K : Type} [Field K] [Fintype K] [DecidableEq K] (a b c : K)
    (nonzero : b ≠ 0 ∨ c ≠ 0) :
    density (univ.filter fun xy : K × K => a + xy.1*b + xy.2*c = 0) ≤ 1 / Fintype.card K := by
  classical
  let S := univ.filter fun xy : K × K => a + xy.1*b + xy.2*c = 0
  change density S ≤ _
  rcases nonzero with left|right
  · have h := density_prod_le S ∅ (1 / (Fintype.card K : ℝ)) (by positivity) (by
      intro y _
      have eqn : (univ.filter fun x : K => (x,y) ∈ S) = univ.filter fun x : K => (a+y*c)+x*b=0 := by
        ext x; simp [S,add_right_comm]
      rw [eqn]
      exact bad_line _ _ left)
    simpa [density] using h
  · have h := density_prod_le' S ∅ (1 / (Fintype.card K : ℝ)) (by positivity) (by
      intro x _
      simpa [S] using bad_line (a+x*b) c right)
    simpa [density] using h

theorem affine_loss_of {K : Type} [Field K] [Fintype K] [DecidableEq K]
    (P : K × K → Prop) [DecidablePred P] (a b c : K) (nonzero : b ≠ 0 ∨ c ≠ 0)
    (root : ∀ xy, P xy → a + xy.1*b + xy.2*c = 0) :
    density (univ.filter P) ≤ 1 / Fintype.card K :=
  (density_mono (monotone_filter_right _ (fun xy _ => root xy))).trans (affine_pair a b c nonzero)

theorem batch_loss (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E)
    (image virtual relation opening : E) (fits : shape.count ≤ 2^p.length)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^p.length)
    (wrong : image ≠ mle p (fun j => AkitaDigitRange.image (t.witness j)) ∨
      virtual ≠ mle p (virtualTable shape stride t.witness)) :
    density (univ.filter fun draws : E × E =>
      AkitaStageTwoRelation.input draws.2 image relation opening + virtual*draws.1 =
      AkitaStageTwoRelation.truth (augmented t shape stride p draws.1) p draws.2 []) ≤ 1 / (Params.v1Modulus : ℝ)^2 := by
  let a := relation + opening - AkitaStageTwoRelation.otherClaim t p.length
  let b := virtual - mle p (virtualTable shape stride t.witness)
  let c := image - mle p (fun j => AkitaDigitRange.image (t.witness j))
  have nz : b ≠ 0 ∨ c ≠ 0 := wrong.elim (fun h => Or.inr (sub_ne_zero.mpr h)) (fun h => Or.inl (sub_ne_zero.mpr h))
  rw [← show (Fintype.card E : ℝ) = (Params.v1Modulus : ℝ)^2 by simp [E,Fq2.card]]
  apply affine_loss_of _ a b c nz
  intro xy mem
  rw [initial t shape stride p xy.1 xy.2 fits inside] at mem
  unfold AkitaStageTwoRelation.input at mem
  dsimp only [a,b,c]
  linear_combination mem

structure Claims where
  image : E
  virtual : E
  relation : E
  opening : E

def Claims.input (claims : Claims) (eta beta : E) :=
  AkitaStageTwoRelation.input beta claims.image claims.relation claims.opening + claims.virtual*eta

def Wrong (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E) (claims : Claims) : Prop :=
  claims.image ≠ mle p (fun j => AkitaDigitRange.image (t.witness j)) ∨
    claims.virtual ≠ mle p (virtualTable shape stride t.witness)

open Classical in
noncomputable def masked (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E)
    (claims : Claims) : Finset (E × E) :=
  if Wrong t shape stride p claims then univ.filter fun draws => claims.input draws.1 draws.2 =
    AkitaStageTwoRelation.truth (augmented t shape stride p draws.1) p draws.2 [] else ∅

open Compression.Game Classical in
noncomputable def game (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E)
    (claims : Claims) : Game Bool :=
  .draw (E × E) (masked t shape stride p claims) fun draws =>
      let tables := augmented t shape stride p draws.1
      (sumcheck 3 (AkitaStageTwoRelation.rounds tables p draws.2) p.length [] (claims.input draws.1 draws.2)).bind
        fun out => .pure (decide (AkitaStageTwoRelation.Checks tables p draws.2 out))

open Compression.Game in
theorem avoids (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E) (claims : Claims)
    (wrong : Wrong t shape stride p claims) : (game t shape stride p claims).Avoids (· = false) := by
  classical
  intro draws outside
  rw [avoids_bind]
  have different : claims.input draws.1 draws.2 ≠
      AkitaStageTwoRelation.truth (augmented t shape stride p draws.1) p draws.2 [] := by
    simpa only [masked,ite_eq_left wrong,mem_filter,mem_univ,true_and] using outside
  apply (AkitaStageTwoRelation.rounds_avoid _ _ _ _ different).mono
  intro out absent
  exact decide_eq_false absent

open Compression.Game in
theorem cost (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E)
    (claims : Claims) (fits : shape.count ≤ 2^p.length)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^p.length)
    : (game t shape stride p claims).CostLe ((1 + 3*(p.length : ℝ)) / Fintype.card E) := by
  classical
  let rest : ℝ := p.length * (3 / (Fintype.card E : ℝ))
  refine ⟨rest,?_,?_⟩
  · have charge : density (masked t shape stride p claims) ≤ 1 / (Params.v1Modulus : ℝ)^2 := by
      by_cases wrong : Wrong t shape stride p claims
      · rw [masked,ite_eq_left wrong]
        exact batch_loss t shape stride p claims.image claims.virtual claims.relation claims.opening fits inside wrong
      · rw [masked,ite_eq_right wrong,density_empty]
        positivity
    rw [← show (Fintype.card E : ℝ) = (Params.v1Modulus : ℝ)^2 by simp [E,Fq2.card]] at charge
    exact (add_le_add_left charge rest).trans_eq (by unfold rest; ring)
  · intro draws
    have within : ([] : List E).length + p.length ≤ p.length := by simp
    have roundsCost := sumcheck_costLe 3 _ _
      (AkitaStageTwoRelation.model (augmented t shape stride p draws.1) p draws.2).degree _ []
      (claims.input draws.1 draws.2) within
    rw [← add_zero rest]
    apply costLe_bind roundsCost
    intro out
    exact le_refl 0

open Compression.Game in
theorem uniform_loss (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E)
    (claims : Claims) (fits : shape.count ≤ 2^p.length)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^p.length)
    (wrong : claims.image ≠ mle p (fun j => AkitaDigitRange.image (t.witness j)) ∨
      claims.virtual ≠ mle p (virtualTable shape stride t.witness)) (strategy : Strategy Bool) :
    prob strategy (game t shape stride p claims) (· = true) ≤
      (1 + 3*(p.length : ℝ)) / (Params.v1Modulus : ℝ)^2 := by
  simpa only [Bool.not_eq_false,E,Fq2.card,Nat.cast_pow] using
    prob_not_le strategy _ _ _ (avoids t shape stride p claims wrong) (cost t shape stride p claims fits inside)

end ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalStageTwo
