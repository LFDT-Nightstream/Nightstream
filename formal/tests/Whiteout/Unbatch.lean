import tests.Whiteout.Batching

/-! # Separation of the fused completion equation -/

namespace Whiteout.Completion

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument ProtogaLattice.Exec.Circuit
open ProtogaLattice.Compression ProtogaLattice.Compression.Lib
attribute [local instance] fact_nonSquare_v1
noncomputable section

def reportedNorm (p : Opening.Payload) : E :=
  ((wordValue p.completion.projection.val >>> 5600 : Nat) : E)

def reported (p : Opening.Payload) (i : Fin 160) : E :=
  let bits := wordValue p.completion.projection.val
  ((Int.ofNat ((bits >>> (35*i.val)) % 2^35) - 9855725433 : Int) : E)

def dot (f g : ℕ → E) := cubeSum 21 fun i => f i * g i

def tailTable (k : ℕ) (t : ℕ → E) (i : ℕ) := if i < k then 0 else t i

def tailValue (k : ℕ) (t : ℕ → E) (c : Challenges) :=
  mle (List.ofFn c.tauPad) (tailTable k t)

def binaryTable (w : Columns) (i : ℕ) := w.aux i * (w.aux i + 1)

def affine (w : Columns) := dot w.linearZ w.z + dot w.linearAux w.aux

def combined (w : Columns) (c : Challenges) :=
  affine w + (1-c.tauGroup) * tailValue 1410304 w.z c + c.tauGroup * tailValue 1666944 w.aux c

theorem tail_dot (k : ℕ) (t : ℕ → E) (c : Challenges) :
    dot (suffixTable k c.tauPad) t = tailValue k t c := by
  rw [tailValue,mle_eq_cubeSum,List.length_ofFn]
  unfold dot
  refine congrArg (cubeSum (M := E) 21) ?_
  funext i
  simp only [suffixTable,tailTable]
  split <;> simp

theorem fused_split (w : Columns) (c : Challenges) :
    cubeSum 21 (fun j => fusedCombination c.gamma c.zeta (fun i => (w.tables c).fused i j)) =
      (dot w.z w.z + dot w.projection w.z) + c.gamma * combined w c +
      c.zeta * mle (List.ofFn c.tauAux) (binaryTable w) := by
  let a := suffixTable 1410304 c.tauPad
  let b := suffixTable 1666944 c.tauPad
  let f := eqAt (List.ofFn c.tauAux)
  calc
    _ = cubeSum 21 (fun j => (w.z j * w.z j + w.projection j * w.z j) +
        c.gamma * ((w.linearZ j * w.z j + w.linearAux j * w.aux j) +
        (1-c.tauGroup) * (a j * w.z j) + c.tauGroup * (b j * w.aux j)) +
        c.zeta * (f j * binaryTable w j)) := by
          refine congrArg (cubeSum (M := E) 21) ?_
          funext j
          simp [Columns.tables,fusedCombination,binaryTable,a,b,f]
          ring
    _ = _ := by
      unfold combined affine dot
      rw [← tail_dot, ← tail_dot, mle_eq_cubeSum,List.length_ofFn]
      simp only [cubeSum_add,cubeSum_mul_left]
      rfl

abbrev Projection := Fin 160 → ℕ → E

def project (w : Columns) (π : Projection) (i : Fin 160) := dot (π i) w.z

def Transpose (w : Columns) (π : Projection) (c : Challenges) : Prop :=
  ∀ j, j < 2^21 → w.projection j = ∑ i, c.weights i * π i j

theorem transpose_dot {w : Columns} {π : Projection} {c : Challenges}
    (h : Transpose w π c) : dot w.projection w.z = ∑ i, c.weights i * project w π i := by
  simp only [project,dot,cubeSum_eq_sum_range,Finset.mul_sum]
  rw [Finset.sum_comm (s := Finset.univ)]
  apply Finset.sum_congr rfl
  intro j hj
  rw [h j (Finset.mem_range.mp hj),Finset.sum_mul]
  exact Finset.sum_congr rfl fun _ _ => mul_assoc ..

def normDelta (p : Opening.Payload) (w : Columns) := dot w.z w.z - reportedNorm p

def projectionDelta (p : Opening.Payload) (w : Columns) (π : Projection) (i : Fin 160) :=
  project w π i - reported p i

def projectionError (p : Opening.Payload) (w : Columns) (π : Projection) (c : Challenges) :=
  normDelta p w + ∑ i, c.weights i * projectionDelta p w π i

def errors (w : Columns) (c : Challenges) : Chunk 2 :=
  ![combined w c - c.bEta, mle (List.ofFn c.tauAux) (binaryTable w)]

def tailDiff (w : Columns) (c : Challenges) : Chunk 1 :=
  ![tailValue 1666944 w.aux c - tailValue 1410304 w.z c]

structure OutsideBatch (p : Opening.Payload) (w : Columns) (π : Projection) (c : Challenges) : Prop where
  fused : ¬LinearMiss (projectionError p w π c) (errors w c) ![c.gamma,c.zeta]
  projection : ¬LinearMiss (normDelta p w) (projectionDelta p w π) c.weights
  binary : ¬CubeMiss (binaryTable w) 0 c.tauAux
  group : ¬LinearMiss (tailValue 1410304 w.z c - (c.bEta - affine w)) (tailDiff w c) ![c.tauGroup]
  z : ¬CubeMiss (tailTable 1410304 w.z) (c.bEta - affine w) c.tauPad
  aux : ¬CubeMiss (tailTable 1666944 w.aux) (c.bEta - affine w) c.tauPad

structure Separate (p : Opening.Payload) (w : Columns) (π : Projection) (c : Challenges) : Prop where
  product : p.completion.claim = cubeSum 5 (fun i => w.product 0 i * w.product 1 i)
  norm : dot w.z w.z = reportedNorm p
  projection : ∀ i, project w π i = reported p i
  linear : affine w = c.bEta
  z : ∀ j, 1410304 ≤ j → j < 2^21 → w.z j = 0
  aux : ∀ j, 1666944 ≤ j → j < 2^21 → w.aux j = 0
  binary : ∀ j, j < 2^21 → w.aux j = 0 ∨ w.aux j = -1

variable {p : Opening.Payload} {w : Columns} {π : Projection} {c : Challenges}

theorem split_equation (tr : Transpose w π c) (claims : Claims p c (w.tables c)) :
    projectionError p w π c + ∑ i, ![c.gamma,c.zeta] i * errors w c i = 0 := by
  have h := claims.2
  rw [fused_split,transpose_dot tr] at h
  change reportedNorm p + (∑ i, c.weights i * reported p i) + c.gamma * c.bEta = _ at h
  rw [Fin.sum_univ_two]
  simp only [errors,Matrix.cons_val_zero,Matrix.cons_val_one,projectionError,normDelta,
    projectionDelta,mul_sub,Finset.sum_sub_distrib]
  linear_combination -h

theorem unbatch (tr : Transpose w π c) (good : OutsideBatch p w π c)
    (claims : Claims p c (w.tables c)) : Separate p w π c := by
  obtain ⟨proj,both⟩ := separate good.fused (split_equation tr claims)
  obtain ⟨norm,outputs⟩ := separate good.projection proj
  have first : combined w c - c.bEta = 0 := both 0
  have second : mle (List.ofFn c.tauAux) (binaryTable w) = 0 := both 1
  obtain ⟨left,group⟩ := separate good.group (by
    simp [tailDiff]
    unfold combined at first
    linear_combination first)
  have diff : tailValue 1666944 w.aux c - tailValue 1410304 w.z c = 0 := group 0
  have zs := pointwise good.z (sub_eq_zero.mp left)
  have as := pointwise good.aux ((sub_eq_zero.mp diff).trans (sub_eq_zero.mp left))
  have val : (0 : E) = c.bEta - affine w := zs 0 (by decide)
  rw [← val] at zs as
  refine ⟨claims.1,sub_eq_zero.mp norm,fun i => sub_eq_zero.mp (outputs i),
    (sub_eq_zero.mp val.symm).symm,?_,?_,?_⟩
  · intro j lo hi
    simpa only [tailTable,ite_eq_right (not_lt.mpr lo)] using zs j hi
  · intro j lo hi
    simpa only [tailTable,ite_eq_right (not_lt.mpr lo)] using as j hi
  · intro j hj
    exact (mul_eq_zero.mp (pointwise good.binary second j hj)).imp_right eq_neg_of_add_eq_zero_left

theorem transfer_separate (checked : check p c = true) (opened : Opened p c w)
    (safe : Good p c (w.tables c)) (tr : Transpose w π c) (good : OutsideBatch p w π c) :
    Separate p w π c :=
  unbatch tr good (transfer_opened checked opened safe)

private theorem empty_tail {k : ℕ} {t : ℕ → E} (c : Challenges)
    (zero : ∀ j, k ≤ j → j < 2^21 → t j = 0) : tailValue k t c = 0 := by
  apply mle_zero_on
  intro j hj
  unfold tailTable
  split
  · rfl
  · exact zero _ (by omega) hj

theorem Separate.claims (h : Separate p w π c) (tr : Transpose w π c) :
    Claims p c (w.tables c) := by
  have binary : mle (List.ofFn c.tauAux) (binaryTable w) = 0 := by
    apply mle_zero_on
    intro j hj
    unfold binaryTable
    rcases h.binary j hj with a|a <;> simp [a]
  refine ⟨h.product,?_⟩
  rw [fused_split,transpose_dot tr,h.norm,combined,h.linear,empty_tail c h.z,
    empty_tail c h.aux,binary]
  simp only [h.projection,mul_zero,add_zero]
  rfl

theorem honest_separate (h : Separate p w π c) (tr : Transpose w π c) (opened : Opened p c w) :
    ∃ a b, check (withRounds p a b) c = true :=
  honest_opened (h.claims tr) opened

end
end Whiteout.Completion
