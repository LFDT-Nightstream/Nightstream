import tests.Whiteout.LinearRows

/-! # Outer residual transpose on the live create blocks -/

namespace Whiteout.LinearOuter
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearTensor `Whiteout.Tensor
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearRows `Whiteout.LinearRows
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open Finset

private theorem low_mle (x p : List E) (hlen : p.length ≤ x.length) :
    mle x (eqAt p) = eqEval x p := by
  induction x generalizing p with
  | nil =>
    obtain rfl : p = [] := List.length_eq_zero_iff.mp (by simpa using hlen)
    rfl
  | cons a x ih =>
    cases p with
    | nil =>
      change mle (a :: x) (fun _ => (1:E)) = 1
      exact mle_const _ _
    | cons b p =>
      have step : bindLow a (eqAt (b :: p)) =
          fun i => (a * b + (1 - a) * (1 - b)) * eqAt p i := by
        funext i
        simp only [bindLow,eqAt,show 2*i%2 = 0 by omega,show (2*i+1)%2 = 1 by omega,
          show 2*i/2 = i by omega,show (2*i+1)/2 = i by omega]
        simp only [Nat.zero_ne_one,↓reduceIte]
        ring
      rw [mle_cons,step,mle_mul_left,ih p (by simpa using hlen),eqEval]

private theorem low_dot (eta : Chunk 15) (p : List E) :
    eqEval ((List.ofFn eta).take 8) (p.take 8) =
      ∑ t ∈ range 256, eqAt ((List.ofFn eta).take 8) t * eqAt (p.take 8) t := by
  have len : ((List.ofFn eta).take 8).length = 8 := by simp
  rw [← low_mle _ _ (by rw [len,List.length_take]; exact min_le_left _ _),
    mle_eq_cubeSum,cubeSum_eq_sum_range,len]
  rfl

private theorem radix_fold (f : ℕ → E) (n : ℕ) (acc : E) :
    (List.range n).foldr (fun j a => a * 16 + f j) acc =
      (∑ j ∈ range n, (16:E)^j * f j) + (16:E)^n * acc := by
  induction n generalizing acc with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ,List.foldr_append,List.foldr_cons,List.foldr_nil,ih,sum_range_succ,pow_succ]
    ring

-- crates/akita-zk-common/src/sigma/residual.rs, eval_g_outer_transpose_mle_le.
private def radix (p : List E) (start : ℕ) : E :=
  (List.range 16).foldr (fun j a => a * 16 + eqAt p (start + j)) 0

private theorem radix_eq (p : List E) (start : ℕ) :
    radix p start = ∑ j ∈ range 16, (16:E)^j * eqAt p (start + j) := by
  rw [radix,radix_fold (fun j => eqAt p (start+j)),mul_zero,add_zero]

private def outerAt (eta : Chunk 15) (p : List E) : E :=
  let x := List.ofFn eta
  ∑ b ∈ range 15, eqEval (x.take 8) (p.take 8) *
    ∑ r ∈ range 5, radix (p.drop 8) (3840 + b*80 + r*16) * eqAt (x.drop 8) (b*5 + r)

private theorem digit_at (p : List E) (k : Fin 2) (j : ℕ) (live : j < 1410304) :
    digit (zPoint p k) j = component p k j := by
  have h : sliceIndex j < slices := by unfold sliceIndex slices; omega
  rw [digit,dite_eq_left h,zPoint,LinearEquiv.apply_symm_apply]
  have inv : physical ⟨sliceIndex j,h⟩ (coordinate j) = j := by
    simp only [physical,Cut.position,sliceIndex,coordinate]
    omega
  rw [inv]

private theorem outer_row (p : List E) (i : ℕ) (hi : i < 19200) :
    (∑ k, basis k * outer (zPoint p k) i) =
      ∑ j ∈ range 16, (16:E)^j * eqAt p (983040 + (i / 256 * 16 + j)*256 + i%256) := by
  simp only [outer,ite_eq_left hi,mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j hj => ?_
  have jlt := mem_range.mp hj
  have live : 983040 + (i / 256 * 16 + j)*256 + i%256 < 1410304 := by omega
  simp only [digit_at p _ _ live,component,mul_left_comm (basis _) ((16:E)^j),← mul_sum,restore]

private theorem weighted_eq (eta : Chunk 15) (p : List E) :
    weighted eta (fun k => outer (zPoint p k)) =
      ∑ i ∈ range 19200, eqAt (List.ofFn eta) i *
        ∑ j ∈ range 16, (16:E)^j * eqAt p (983040 + (i / 256 * 16 + j)*256 + i%256) := by
  conv_lhs => simp only [weighted,contract,mle_eq_cubeSum,List.length_ofFn,cubeSum_eq_sum_range,mul_sum]
  rw [sum_comm]
  symm
  refine Eq.trans ?_ (sum_subset (range_mono (show 19200 ≤ 2^15 by decide)) ?_)
  · refine sum_congr rfl fun i hi => ?_
    rw [← outer_row _ _ (mem_range.mp hi)]
    simp only [mul_sum,mul_left_comm (basis _) (eqAt _ _)]
  · intro i _ hi
    rw [mem_range] at hi
    simp [outer,hi]

private theorem split8 (p : List E) (n t : ℕ) (ht : t < 256) :
    eqAt p (256*n+t) = eqAt (p.take 8) t * eqAt (p.drop 8) n := by
  rw [← ProtogaLattice.Compression.Verifier.eqAt_split 8 p,
    show (256*n+t) % 2^8 = t by omega,show (256*n+t) / 2^8 = n by omega]

private theorem outerAt_eq (eta : Chunk 15) (p : List E) :
    outerAt eta p = weighted eta (fun k => outer (zPoint p k)) := by
  rw [weighted_eq,show 19200 = 256*(5*15) by decide,
    ProtogaLattice.Compression.Algebra.sum_range_mul 256,
    ProtogaLattice.Compression.Algebra.sum_range_mul 5]
  dsimp only [outerAt]
  refine sum_congr rfl fun b _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun r _ => ?_
  rw [low_dot,sum_mul]
  refine sum_congr rfl fun t ht => ?_
  have small := mem_range.mp ht
  rw [radix_eq,sum_mul,mul_sum,split8 _ _ _ small,mul_sum]
  refine sum_congr rfl fun j _ => ?_
  have addr : 983040 + ((256*(5*b+r)+t) / 256 * 16 + j)*256 + (256*(5*b+r)+t)%256 =
      256*(3840 + b*80 + r*16 + j) + t := by omega
  rw [addr,split8 _ _ _ small,mul_comm b 5]
  ring

end
end Whiteout.LinearOuter
