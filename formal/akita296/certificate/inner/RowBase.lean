import RowChecker
open NightstreamFPrime.Spec.Compression.Akita.Replay
namespace Inner32
set_option maxRecDepth 10000
set_option maxHeartbeats 2000000
private theorem sumSize (d : Nat) (f : Nat → Array Fq) (g : Nat) : (Poly.sum d f g).size = d := by
  cases g with
  | zero => exact Poly.size_ofFn _ _
  | succ _ => exact Poly.size_ofFn _ _

private theorem coeff_get (b r i : Nat) (hi : i<512) :
    Poly.get (InnerData.image b r) i = ⟨(Kron.digit (InnerData.packed b r) i).toUInt64⟩ := by
  rw [InnerData.image,PackedView.coeffs,Poly.get_ofFn _ hi]

private theorem polyExt {a b : Array Fq} {d : Nat} (ha : a.size=d) (hb : b.size=d)
    (get : ∀ i<d, Poly.get a i = Poly.get b i) : a=b := by
  apply Array.ext (ha.trans hb.symm)
  intro i h h'
  rw [Array.getElem_eq_getD Fq.zero,Array.getElem_eq_getD Fq.zero]; exact get i (ha ▸ h)

attribute [local irreducible] reduced InnerData.image InnerData.packed
theorem reducedRow (b r : Nat) (pos neg : Nat → Nat) (ok : ∀ n < 32, rowOk b r pos neg n = true) :
    Poly.sum 512 (fun k => Poly.ofFn 512 (reduced (pos k) (neg k))) 4 = InnerData.image b r := by
  apply polyExt (sumSize _ _ _) (by rw [InnerData.image,PackedView.coeffs,Poly.size_ofFn])
  intro i hi
  have c := (List.all_eq_true.mp (ok (i/16) (by omega))) (i%16) (List.mem_range.mpr (by omega))
  have chk : sumAt pos neg i 4 = ⟨(Kron.digit (InnerData.packed b r) i).toUInt64⟩ := by
    simpa only [Nat.div_add_mod,decide_eq_true_eq] using c
  have val := (sumGet pos neg i 4 hi).trans chk

  exact val.trans (coeff_get b r i hi).symm
end Inner32
