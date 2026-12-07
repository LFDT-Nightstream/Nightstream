import OuterCommon
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24
open SeedCommit FinalRows
namespace OuterReceipt

def fromImages (img : Nat → Nat → Array Fq) (c j : Nat) : Int :=
  let x := prefixShape.outerSetupCode.symm (Fin.ofNat 4096 c)
  balancedDigit 16 (lift 16 16 (Poly.get (img x.1.val x.2.1.val) (x.2.2.1.val*128+j)).toZq) x.2.2.2.val

theorem coords (c : Nat) (hc : c < 4096) :
    let x := prefixShape.outerSetupCode.symm (Fin.ofNat 4096 c)
    x.1.val = c/128 ∧ x.2.1.val = c/64%2 ∧ x.2.2.1.val = c/16%4 ∧ x.2.2.2.val = c%16 := by
  change c % 4096 / 128 = _ ∧ c % 4096 % 128 / 64 = _ ∧
    c % 4096 % 128 % 64 / 16 = _ ∧ c % 4096 % 128 % 64 % 16 = _
  omega

theorem digit_eq (c j : Nat) (hc : c < 4096) (hj : j < 128) :
    fromImages InnerData.image c j = fastDigit c j := by
  obtain ⟨h₀,h₁,h₂,h₃⟩ := coords c hc
  simp only [fromImages, h₀,h₁,h₂,h₃,InnerData.image,PackedView.coeffs]
  rw [Poly.get_ofFn _ (by omega), center_eq, nibble_eq _ (⟨c%16, by omega⟩ : Fin 16)]
  rfl

theorem offsetProduct (matrix : Array Fq) (cols : Nat → Nat) (d w n s : Nat)
    (z z' : Nat → Nat → Nat)
    (keys : ∀ i < (s+n)*d, Poly.get matrix i = access cols i)
    (digits : ∀ c < n, ∀ j < d, z (s+c) j = z' (s+c) j) :
    packedProduct d n (fun c => viewEntry matrix d w 0 (s+c)) (fun c => z (s+c))
      = portion (term d (access cols) z') s n := by
  simp only [packedProduct,portion,term,Kron.sumNat_eq]
  apply Finset.sum_congr rfl
  intro c hc
  have lt := Finset.mem_range.mp hc
  apply congrArg₂ Nat.mul
  · simp only [Kron.packFast_eq,Nat.mul_zero,Nat.add_zero]
    apply Finset.sum_congr rfl
    intro j hj
    have inside := Finset.mem_range.mp hj
    have up := Nat.mul_le_mul_right d (show s+c+1 ≤ s+n by omega)
    rw [Nat.succ_mul] at up
    rw [viewEntry,Poly.ring,Poly.get_ofFn _ inside,Nat.zero_mul,Nat.zero_add,keys _ (by omega)]
  · simp only [Kron.packFast_eq,Nat.mul_zero,Nat.add_zero]
    exact Finset.sum_congr rfl fun j hj => congrArg (fun x => x * _) (digits c lt j (Finset.mem_range.mp hj))

end OuterReceipt
