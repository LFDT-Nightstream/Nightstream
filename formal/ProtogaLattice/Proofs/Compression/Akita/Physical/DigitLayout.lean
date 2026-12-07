import ProtogaLattice.Proofs.Compression.Akita.Physical.Sumcheck
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Physical.Weight

/-! # The physical response table and its linear weight in the cubic endpoint
Akita d50f700, `proof/relation_range_image.rs::virtualization_families`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalStageTwo

open Compression Compression.Lib Finset CompressedArgument AkitaPhysicalNorm AkitaPhysicalSumcheck
attribute [local instance] Circuit.fact_nonSquare_v1

def address (stride depth i d : Nat) := i%stride + stride*((i/stride)*depth+d)

def digitsAt (shape : Shape) (stride : Nat) (witness : Nat → E) (i : Fin shape.count) (d : Fin shape.digits) :=
  witness (address stride shape.digits i.val d.val)

def weightAt (shape : Shape) (stride : Nat) (point : List E) (addressIndex : Nat) : E :=
  ∑ i : Fin shape.count, ∑ d : Fin shape.digits,
    if address stride shape.digits i.val d.val = addressIndex then eqAt point i.val * (shape.basis : E)^d.val else 0

def virtualTable (shape : Shape) (stride : Nat) (witness : Nat → E) :=
  paddedResponse shape (digitsAt shape stride witness)

theorem scatter {I : Type} [Fintype I] (n : Nat) (site : I → Nat) (v : I → E) (w : Nat → E)
    (inside : ∀ i, site i < 2^n) :
    cubeSum n (fun a => w a * ∑ i, if site i = a then v i else 0) = ∑ i, w (site i) * v i := by
  rw [cubeSum_eq_sum_range]
  simp only [mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  simp [mul_ite,inside i]

theorem scatter_digits (shape : Shape) (stride : Nat) (p : List E) (n : Nat) (w : Nat → E)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^n) :
    cubeSum n (fun a => w a * weightAt shape stride p a) =
      ∑ i : Fin shape.count, ∑ d : Fin shape.digits,
        w (address stride shape.digits i d) * (eqAt p i * (shape.basis : E)^d.val) := by
  let site := fun (z : Fin shape.count × Fin shape.digits) => address stride shape.digits z.1 z.2
  let v := fun (z : Fin shape.count × Fin shape.digits) => eqAt p z.1 * (shape.basis : E)^z.2.val
  simpa only [site,v,Fintype.sum_prod_type,weightAt] using scatter n site v w (fun z => inside z.1 z.2)

theorem padded_mle (shape : Shape) (digits : Fin shape.count → Fin shape.digits → E) (p : List E)
    (fits : shape.count ≤ 2^p.length) :
    mle p (paddedResponse shape digits) =
      ∑ i : Fin shape.count, eqAt p i * ∑ d, digits i d * (shape.basis : E)^d.val := by
  rw [mle_eq_cubeSum,cubeSum_eq_sum_range]
  let f := fun i => eqAt p i * paddedResponse shape digits i
  change ∑ i ∈ range (2^p.length), f i = _
  have pad : ∑ i ∈ range shape.count, f i = ∑ i ∈ range (2^p.length), f i := by
    apply sum_subset (range_mono fits)
    intro i _ outside
    simp only [mem_range] at outside
    simp [f,paddedResponse,outside]
  rw [← pad,← Fin.sum_univ_eq_sum_range]
  apply sum_congr rfl
  intro i _
  simp [f,paddedResponse,i.isLt]

theorem virtual_claim (shape : Shape) (stride : Nat) (p : List E) (n : Nat) (w : Nat → E)
    (fits : shape.count ≤ 2^p.length)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^n) :
    cubeSum n (fun a => w a * weightAt shape stride p a) = mle p (virtualTable shape stride w) := by
  rw [scatter_digits _ _ _ _ _ inside,virtualTable,padded_mle _ _ _ fits]
  apply sum_congr rfl
  intro i _
  rw [mul_sum]
  apply sum_congr rfl
  intro d _
  unfold digitsAt
  ring

open AkitaTerminalPhysicalWeight in
theorem endpoint_weight (bits blocks depth basis : Nat) (eta : E) (xlo xhi ylo yhi : List E)
    (xl : xlo.length = bits) (yl : ylo.length = bits)
    (inside : ∀ (i : Fin (blocks*2^bits)) (d : Fin depth),
      address (2^bits) depth i d < 2^(ylo++yhi).length) :
    eta * mle (ylo++yhi) (weightAt ⟨blocks*2^bits,basis,depth⟩ (2^bits) (xlo++xhi)) =
      digitWeight blocks depth (basis : E) eta xlo xhi ylo yhi := by
  rw [mle_eq_cubeSum,scatter_digits _ _ _ _ _ inside,← indexed_digits bits blocks depth (basis : E) eta xlo xhi ylo yhi xl yl]
  let g := fun (i : Fin (blocks*2^bits)) =>
    ∑ d : Fin depth, eqAt (ylo++yhi) (address (2^bits) depth i d) * (eqAt (xlo++xhi) i * (basis : E)^d.val)
  change eta * ∑ i, g i = _
  rw [← finProdFinEquiv.sum_comp g,Fintype.sum_prod_type,mul_sum,← Fin.sum_univ_eq_sum_range]
  apply sum_congr rfl
  intro b _
  dsimp only [g,finProdFinEquiv,Equiv.coe_fn_mk]
  simp only [mul_sum]
  rw [sum_comm,← Fin.sum_univ_eq_sum_range]
  apply sum_congr rfl
  intro d _
  rw [← Fin.sum_univ_eq_sum_range]
  apply sum_congr rfl
  intro k _
  simp only [address,Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt k.isLt,Nat.add_mul_div_left _ _ (show 0 < 2^bits by positivity),
    Nat.div_eq_of_lt k.isLt,Nat.zero_add]
  ring

end ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalStageTwo
