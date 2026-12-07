import ProtogaLattice.Implementation.Compression.Argument.Final

/-!
# Akita's root coefficient-packing scalar opening

Akita d50f700, `akita-types/src/subring_coefficient_packing.rs`,
`akita-cpu-backend/src/arithmetic/coefficient_packing_fold.rs` and
`akita-verifier/src/stages/opening_claims/mod.rs::finalize_claims`.
The root uses the Lagrange basis and the three public evaluations in group order.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaCoefficientPacking

open CompressedArgument Compression.Lib

attribute [local instance] Circuit.fact_nonSquare_v1

structure Shape where
  packBits : ℕ
  tailBits : ℕ
  positionBits : ℕ
  blockBits : ℕ

def Shape.bits (s : Shape) := s.packBits + s.tailBits + s.positionBits + s.blockBits

structure Axes where
  pack : List E
  tail : List E
  position : List E
  block : List E

def Axes.point (a : Axes) := a.pack ++ (a.tail ++ (a.position ++ a.block))

def Shape.prepare (s : Shape) (point : List E) : Axes :=
  let padded := point ++ List.replicate (s.bits - point.length) 0
  let tail := padded.drop s.packBits
  let pos := tail.drop s.tailBits
  ⟨padded.take s.packBits, tail.take s.tailBits, pos.take s.positionBits, (pos.drop s.positionBits).take s.blockBits⟩

theorem Shape.prepared_point (s : Shape) (point : List E) (arity : point.length ≤ s.bits) :
    (s.prepare point).point = point ++ List.replicate (s.bits - point.length) 0 := by
  let padded := point ++ List.replicate (s.bits - point.length) (0 : E)
  have len : padded.length = s.bits := by simp [padded]; omega
  have fits : (((padded.drop s.packBits).drop s.tailBits).drop s.positionBits).length ≤ s.blockBits := by
    simp only [List.length_drop,len,Shape.bits]
    omega
  change padded.take s.packBits ++ ((padded.drop s.packBits).take s.tailBits ++
    (((padded.drop s.packBits).drop s.tailBits).take s.positionBits ++
      (((padded.drop s.packBits).drop s.tailBits).drop s.positionBits).take s.blockBits)) = padded
  rw [List.take_of_length_le fits,List.take_append_drop,List.take_append_drop,List.take_append_drop]

/-- Dense source addresses have low coefficient, subring coefficient, position, then block
in little-endian order. A source with a short live prefix uses zero coefficients past that prefix. -/
def Axes.partial (a : Axes) (table : ℕ → E) (block tail : ℕ) : E :=
  mle a.position fun pos => mle a.pack fun low =>
    table (low + 2^a.pack.length * (tail + 2^a.tail.length * (pos + 2^a.position.length * block)))

/-- The physical partial coordinates are indexed by block, extension coordinate and subring coefficient. -/
def Axes.wordPair (a : Axes) (words : ℕ → Fin Params.v1Modulus) (block tail : ℕ) : E :=
  let width := 2 ^ a.tail.length
  ⟨words (block*(2*width) + tail), words (block*(2*width) + width + tail)⟩

def Axes.scalar (a : Axes) (words : ℕ → Fin Params.v1Modulus) : E :=
  mle a.block fun block => mle a.tail (a.wordPair words block)

def Axes.Binds (a : Axes) (words : ℕ → Fin Params.v1Modulus) (table : ℕ → E) : Prop :=
  ∀ block < 2 ^ a.block.length, ∀ tail < 2 ^ a.tail.length,
    a.wordPair words block tail = a.partial table block tail

theorem Axes.partial_opening (a : Axes) (table : ℕ → E) :
    mle a.block (fun block => mle a.tail (a.partial table block)) = mle a.point table := by
  simp only [Axes.point,mle_append_split]
  apply congrArg (mle a.block)
  funext block
  exact mle_swap a.tail a.position _

theorem Shape.scalar_opening (s : Shape) (point : List E) (arity : point.length ≤ s.bits)
    (words : ℕ → Fin Params.v1Modulus) (table : ℕ → E) (bound : (s.prepare point).Binds words table) :
    (s.prepare point).scalar words = mle point table := by
  let a := s.prepare point
  calc
    a.scalar words = mle a.block (fun b => mle a.tail (a.partial table b)) :=
      mle_congr _ (fun b hb => mle_congr _ (bound b hb))
    _ = mle a.point table := a.partial_opening table
    _ = mle point table := by rw [s.prepared_point point arity,mle_append_zeros]

def batch (γ values : Fin 3 → E) : E := ∑ i, γ i * values i

/-- For a nonzero residual in slot i, at most this value of its row coefficient
cancels the other two residuals. The coefficients are those drawn at EvaluationBatch 0. -/
noncomputable def cancelling (γ diff : Fin 3 → E) (i : Fin 3) : E :=
  -(∑ j ∈ Finset.univ.erase i, γ j * diff j) / diff i

theorem batch_implies_cancelling (γ diff : Fin 3 → E) (i : Fin 3)
    (different : diff i ≠ 0) (zero : batch γ diff = 0) : γ i = cancelling γ diff i := by
  apply (eq_div_iff different).mpr
  apply eq_neg_of_add_eq_zero_left
  unfold batch at zero
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)] at zero
  exact zero

/-- With the discrepancies and the other two coefficients fixed, the bad section for
a nonzero discrepancy contains exactly one extension-field element. -/
theorem bad_coefficient_iff (γ diff : Fin 3 → E) (i : Fin 3) (different : diff i ≠ 0) (x : E) :
    batch (Function.update γ i x) diff = 0 ↔ x = cancelling γ diff i := by
  unfold batch cancelling
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i),Function.update_self]
  have rest : (∑ j ∈ Finset.univ.erase i, Function.update γ i x j * diff j) =
      ∑ j ∈ Finset.univ.erase i, γ j * diff j := by
    apply Finset.sum_congr rfl
    intro j hj
    rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
  rw [rest,eq_div_iff different]
  exact add_eq_zero_iff_eq_neg

/-- Among uniform triples of extension-field coefficients a fixed false vector passes
the scalar batch equation on at most a `1/q²` fraction. -/
theorem uniform_false_batch (claimed actual : Fin 3 → E) (wrong : ∃ i, claimed i ≠ actual i) :
    density (Finset.univ.filter fun γ : Fin 3 → E => batch γ claimed = batch γ actual) ≤
      1 / (Params.v1Modulus : ℝ)^2 := by
  let diff := fun i => claimed i - actual i
  have nonzero : ∃ i, diff i ≠ 0 := wrong.imp fun i hi => sub_ne_zero.mpr hi
  have bad := density_linear_le 3 diff 0 nonzero
  have same : (Finset.univ.filter fun γ : Fin 3 → E => batch γ claimed = batch γ actual) =
      Finset.univ.filter fun γ : Fin 3 → E => ∑ i, γ i * diff i = 0 := by
    ext γ
    rw [Finset.mem_filter, Finset.mem_filter]
    simp only [Finset.mem_univ,true_and,batch,diff,mul_sub,Finset.sum_sub_distrib,sub_eq_zero]
  rw [same]
  simpa only [E,Fq2.card,Nat.cast_pow] using bad

/-- A checked root batch with true packed partials gives all three requested openings
when the fixed row coefficients avoid cancellation of any false scalar. -/
theorem openings_of_packing (req : Fin 3 → OpeningRequest) (shape : Fin 3 → Shape)
    (table : Fin 3 → ℕ → E) (words : Fin 3 → ℕ → Fin Params.v1Modulus) (γ : Fin 3 → E)
    (arity : ∀ i, (req i).point.length ≤ (shape i).bits)
    (bound : ∀ i, ((shape i).prepare (req i).point).Binds (words i) (table i))
    (agrees : batch γ (fun i => (req i).value) =
      batch γ (fun i => ((shape i).prepare (req i).point).scalar (words i)))
    (outside : ∀ i, let diff := fun j => (req j).value - mle (req j).point (table j)
      diff i ≠ 0 → γ i ≠ cancelling γ diff i) :
    ∀ i, (req i).value = mle (req i).point (table i) := by
  have zero : batch γ (fun j => (req j).value - mle (req j).point (table j)) = 0 := by
    simp only [batch,mul_sub,Finset.sum_sub_distrib]
    apply sub_eq_zero.mpr
    simpa only [batch,Shape.scalar_opening _ _ (arity _) _ _ (bound _)] using agrees
  intro i
  by_contra ne
  exact outside i (sub_ne_zero.mpr ne) (batch_implies_cancelling _ _ i (sub_ne_zero.mpr ne) zero)

end ProtogaLattice.Exec.IVC.Lane.AkitaCoefficientPacking
