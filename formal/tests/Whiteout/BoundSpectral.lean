import tests.Whiteout.BoundProduct
import tests.Whiteout.BoundLag
import tests.Whiteout.BoundPolicy

/-! # From the checked integer margins to the response policy -/

namespace Whiteout.BoundSpectral
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingLift `Whiteout.BindingLift
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundLag `Whiteout.BoundLag
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundRoots `Whiteout.BoundRoots
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundFrame `Whiteout.BoundFrame
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundProduct `Whiteout.BoundProduct
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundPolicy `Whiteout.BoundPolicy
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupExecution `Whiteout.SetupExecution
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open AkitaFrequencyProduct (Coordinates product)
open AkitaFrequencyTable (Frequency Index)
open AkitaIntegerFrame Finset Whiteout.FiatShamir

private theorem spectral_bound (c v : Coordinates)
    (hc : ∀ i, |c i| ≤ 31)
    (ok : ∀ e, value (autocorrelation c) e ≤ 192^2 * 2^62 - 2^23) :
    2^62 * power (spectralImage c v) ≤
      (192^2*2^62 - 2^22)*S^2*power (applyMatrix frame v) := by
  rw [power,power,Fintype.sum_prod_type,Fintype.sum_prod_type,mul_sum,mul_sum]
  apply sum_le_sum
  intro k _
  have h : 2^62 * ((applyMatrix frame c (k,false))^2 + (applyMatrix frame c (k,true))^2) ≤
      (192^2*2^62-2^22)*S^2 :=
    energy c (fun i => (root k i).1) (fun i => (root k i).2) k
      (comparison k) hc (ok k)
  simp only [Fintype.sum_bool]
  delta spectralImage
  simp only [ite_true,Bool.false_eq_true,ite_false]
  calc
    _ = 2^62 * ((applyMatrix frame c (k,false))^2 + (applyMatrix frame c (k,true))^2) *
        ((applyMatrix frame v (k,true))^2 + (applyMatrix frame v (k,false))^2) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right h (by positivity)

private theorem split_power (t : ℤ) (a b : Frequency → ℤ) :
    t * power (fun i => a i + b i) ≤
      (t+1)*power a + (t+t^2)*power b := by
  simp only [power,mul_sum,← sum_add_distrib]
  apply sum_le_sum
  intro i _
  linarith only [sq_nonneg (a i - t*b i)]

private theorem integer_margin (m n a b d e : ℤ)
    (pos : 0 ≤ m)
    (lo : (32*S^2-8192*S)*n ≤ b)
    (hi : a ≤ (32*S^2+8192*S)*m)
    (h : 2^62*d ≤ (192^2*2^62-2^22)*S^2*a)
    (g : e ≤ 4096*(4*S*1984)^2*m)
    (split : 2^64*(S^2*b) ≤ (2^64+1)*d + (2^64+(2^64)^2)*e) :
    n ≤ 192^2*m := by
  unfold S at *
  linarith only [pos,lo,hi,h,g,split]

private theorem lift_power (c : Coordinates)
    (hc : ∀ i, |c i| ≤ 31)
    (ok : ∀ e, value (autocorrelation c) e ≤ 192^2 * 2^62 - 2^23)
    (v : Coordinates) : power (product c v) ≤ 192^2*power v := by
  have bounds (x : Coordinates) := frame_bounds frame (32*S^2) (8192*S) x row_bound
  have mass : ∑ i, |c i| ≤ 1984 := calc
    _ ≤ ∑ _i : Index, (31:ℤ) := sum_le_sum fun i _ => hc i
    _ = 1984 := by norm_num [Index]
  have small : power (discrepancy c v) ≤ 4096*(4*S*1984)^2*power v := by
    have r (i : Frequency) : |discrepancy c v i| ≤ (4*S*1984)*∑ j, |v j| := by
      apply (discrepancy_row c v i).trans
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left mass (by decide))
        (sum_nonneg fun _ _ => abs_nonneg _)
    simpa only [show (Fintype.card Frequency : ℤ) * (Fintype.card Index : ℤ) = 4096 by
      norm_num [Frequency,Index]] using error_energy _ v _ r
  have split := split_power (2^64) (spectralImage c v) (discrepancy c v)
  have exact_sum : (fun i => spectralImage c v i + discrepancy c v i) =
      fun i => S*applyMatrix frame (product c v) i := by
    funext i
    delta discrepancy
    ring
  rw [exact_sum,power_scale] at split
  exact integer_margin _ _ _ _ _ _ (sum_nonneg fun _ _ => sq_nonneg _)
    (bounds _).1 (bounds _).2 (spectral_bound c v hc ok) small split

private theorem concrete_policy : Admissible policy := by
  refine Admissible.mk ?_ le_rfl
  intro reply lift ok
  rw [embed_lifted]
  obtain ⟨hc,h⟩ := (liftCheck_iff reply lift).mp ok
  exact admitted _ (lift_power _ hc h)

end Whiteout.BoundSpectral
