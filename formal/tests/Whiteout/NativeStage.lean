import tests.Whiteout.NativeLayout
import tests.Whiteout.NativeEndpoint

/-! # Range and stage-two oracle checks of the three masked levels -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

structure ClaimForm where
  offset : E
  terms : List (Fin 816 × E)

structure Stage where
  rangeMasked : E
  squareMasked : E
  evalMasked : E
  c : Fin 5 → E
  binary : E
  linear : E
  rangeClaim : ClaimForm
  evalClaim : ClaimForm

structure Prefix where
  level : Fin 3 → Stage
  point : List E

variable {n : ℕ}

def ClaimForm.term (a : ClaimForm) : Term n :=
  constant a.offset + (a.terms.map fun t => times t.2 (slotTerm t.1.val)).sum

def ClaimForm.decode (a : ClaimForm) (s : Vec n) :=
  a.offset + (a.terms.map fun t => t.2 * value s (slotTerm t.1.val)).sum

theorem ClaimForm.decoded (a : ClaimForm) (s : Vec n) :
    value s a.term = a.decode s := by
  rw [term,value_add,constant_value,decode]
  congr 1
  induction a.terms with
  | nil => simp [value]
  | cons t ts ih =>
    rw [List.map_cons,List.sum_cons,value_add,value_scale,ih,List.map_cons,List.sum_cons]

variable (a : Stage) (i : Fin 3)

def Stage.image : Term n := constant a.rangeMasked - packed 99 (15 + 3*i.val)
def Stage.squareTerm : Term n := constant a.squareMasked - packed 99 (16 + 3*i.val)
def Stage.w : Term n := constant a.evalMasked - packed 99 (17 + 3*i.val)

def Stage.leaf (x : E) :=
  a.c 0 + a.c 1 * x + a.c 2 * x^2 + a.c 3 * x^3 + a.c 4 * x^4

def Stage.oracle (x : E) := x * (a.binary * (x + 1) + a.linear)

-- akita-types/src/stage_checks.rs, check_range_leaf and check_stage2_oracle.
def Stage.row (j : ℕ) : Quad n :=
  if j = 0 then product (a.image i) (a.image i) - affine (a.squareTerm i)
  else if j = 1 then
    product (a.squareTerm i) (times (a.c 4) (a.squareTerm i) + times (a.c 3) (a.image i) + constant (a.c 2)) -
    affine (a.rangeClaim.term - times (a.c 1) (a.image i) - constant (a.c 0))
  else
    product (a.w i) (times a.binary (a.w i) + constant (a.binary + a.linear)) -
    affine a.evalClaim.term

structure Stage.Holds (s : Vec n) : Prop where
  square_ok : value s (a.squareTerm i) = value s (a.image i)^2
  range_ok : a.rangeClaim.decode s = a.leaf (value s (a.image i))
  eval_ok : a.evalClaim.decode s = a.oracle (value s (a.w i))

theorem Stage.holds {s : Vec n} (sc : ∀ k, k < 24 → IsScalar s (packed 99 k))
    (rows : ∀ j, j < 3 → atWitness s (a.row i j) = 0) : a.Holds i s := by
  have r : IsScalar s (a.image i) := masked_scalar (sc _ (by omega)) _
  have u : IsScalar s (a.squareTerm i) := masked_scalar (sc _ (by omega)) _
  have w' : IsScalar s (a.w i) := masked_scalar (sc _ (by omega)) _
  have sq := rows 0 (by decide)
  have range := rows 1 (by decide)
  have ev := rows 2 (by decide)
  simp only [row, ite_true, ite_false, Nat.one_ne_zero, Nat.reduceEqDiff,
    map_sub (atWitness s),product_ct r,product_ct u,product_ct w',affine_ct, value_add,
    value_sub,value_scale,constant_value,ClaimForm.decoded,sub_eq_zero] at sq range ev
  rw [← pow_two] at sq
  refine ⟨sq.symm,?_,?_⟩
  · rw [← sq] at range
    unfold leaf
    linear_combination -range
  · rw [← ev,oracle]
    ring

def Prefix.cut (pre : Prefix) : Quad n :=
  affine (cutTerm pre.point - (pre.level 2).w 2)

theorem Prefix.cut_match (pre : Prefix) (s : Vec n) (h : atWitness s pre.cut = 0) :
    value s ((pre.level 2).w 2) = mle pre.point (cutTable s) := by
  rw [cut,affine_ct,value_sub,cut_value,sub_eq_zero] at h
  exact h.symm

end
end Whiteout.Native
