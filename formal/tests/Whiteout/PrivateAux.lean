import tests.Whiteout.Authentication

/-! # Encoding the first message and the auxiliary witness -/

namespace Whiteout.PrivateAux

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def encode {n : ℕ} (v : Words n) : Bits n :=
  fun b i => -(((-v i).val / 2^b.val % 2 : ℕ) : B)

private theorem binary_sum (x n : ℕ) :
    ∑ b : Fin n, 2^b.val * (x / 2^b.val % 2) = x % 2^n := by
  rw [Fin.sum_univ_eq_sum_range (fun b => 2^b * (x / 2^b % 2))]
  induction n with
  | zero => simp [Nat.mod_one]
  | succ n ih => rw [Finset.sum_range_succ, ih, pow_succ, Nat.mod_mul]

private theorem gadget_encode {n : ℕ} (v : Words n) : gadget (encode v) = v := by
  funext i
  have fits : (-v i).val < 2^64 := (ZMod.val_lt _).trans (by decide)
  have h := binary_sum (-v i).val 64
  rw [Nat.mod_eq_of_lt fits] at h
  have sum := congrArg (fun x : ℕ => (x : B)) h
  simp only [Nat.cast_sum, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat, ZMod.natCast_zmod_val] at sum
  simp only [gadget, encode, mul_neg, Finset.sum_neg_distrib, sum, neg_neg]

private theorem encode_binary {n : ℕ} (v : Words n) (b : Fin 64) (i : Fin n) :
    encode v b i = 0 ∨ encode v b i = -1 := by
  let z := (-v i).val / 2^b.val
  have h : z % 2 = 0 ∨ z % 2 = 1 := by omega
  change -((z % 2 : ℕ) : B) = 0 ∨ -((z % 2 : ℕ) : B) = -1
  rcases h with h | h <;> simp [h]

private def writeExt {n : ℕ} (x : Fin n → E) (j : ℕ) : B :=
  if h : j / 2 < n then Fq2.coordEquiv (x ⟨j / 2, h⟩) ⟨j % 2, by omega⟩ else 0

private theorem writeExt_at {n : ℕ} (x : Fin n → E) (i : Fin n) (k : Fin 2) :
    writeExt x (2*i.val + k.val) = Fq2.coordEquiv (x i) k := by
  rw [writeExt, dite_eq_left (by omega)]
  simp only [show (2*i.val + k.val) / 2 = i.val by omega,
    show (2*i.val + k.val) % 2 = k.val by omega, Fin.eta]

private def firstWords (a : Native.First (Native.Vec 340)) : Words 22144 :=
  fun i =>
    if i.val < 21760 then digit a.image i.val
    else if i.val < 21888 then writeExt (Nega.cf E 64 a.e0) (i.val - 21760)
    else if i.val < 22016 then writeExt (Nega.cf E 64 a.e1) (i.val - 21888)
    else writeExt (Nega.cf E 64 a.e2) (i.val - 22016)

private def encodeFirst (a : Native.First (Native.Vec 340)) : Bits 22144 :=
  encode (firstWords a)

private theorem image_roundtrip (a : Native.First (Native.Vec 340)) :
    readImage (fun i => firstWords a ⟨i.val, by omega⟩) = a.image := by
  funext i
  apply (Nega.cf B 64).injective
  funext k
  let j := Cut.position 4 (i.val / 4) (i.val % 4) k.val
  have bound : j < 21760 := by unfold j Cut.position; omega
  have hs : sliceIndex j = i.val := by unfold j sliceIndex Cut.position; omega
  have ht : coordinate j = k :=
    (Cut.layout (s := 4) (r := i.val%4) (Nat.mod_lt _ (by decide)) (i.val/4) k).2
  rw [readImage, LinearEquiv.apply_symm_apply]
  change firstWords a ⟨j, by omega⟩ = _
  rw [firstWords, ite_eq_left bound, digit, dite_eq_left (by rw [hs]; exact i.isLt), ht]
  simp only [hs, Fin.eta]

private theorem ring_roundtrip (v : Words 22144) (x : ExtRing) (start : ℕ)
    (h : start + 128 ≤ 22144)
    (atWord : ∀ j, ∀ hj : j < 128,
      v ⟨start + j, by omega⟩ = writeExt (Nega.cf E 64 x) j) :
    readRing v start h = x := by
  apply (Nega.cf E 64).injective
  delta readRing
  rw [LinearEquiv.apply_symm_apply]
  funext i
  apply (Fq2.coordEquiv (q := Q) (r := 2)).injective
  delta readExt
  rw [LinearEquiv.apply_symm_apply]
  funext k
  simp only [Nat.add_assoc, atWord _ (show 2*i.val + k.val < 128 by omega), writeExt_at]

private def thetaWords (t : Fin 63 → E) : Words 126 :=
  fun j => writeExt t j.val

private def flatten {n : ℕ} (v : Bits n) (j : ℕ) : B :=
  if h : j / n < 64 ∧ j % n < n then v ⟨j / n, h.1⟩ ⟨j % n, h.2⟩ else 0

private theorem planes_flatten {n : ℕ} (u : Fin 1666944 → B) (start : ℕ) (v : Bits n)
    (fit : start + 64*n ≤ 1666944)
    (entry : ∀ j : Fin 1666944, start ≤ j.val → j.val < start + 64*n →
      u j = flatten v (j.val - start)) :
    planes u start n = v := by
  funext b i
  have within : start + b.val * n + i.val < start + 64*n := by
    have h := Nat.mul_le_mul_right n (show b.val + 1 ≤ 64 from b.isLt)
    rw [Nat.succ_mul] at h
    omega
  have pos : 0 < n := Nat.zero_lt_of_lt i.isLt
  rw [planes, padAux, dite_eq_left (within.trans_le fit), entry _ (by simp; omega) within]
  have div : (b.val * n + i.val) / n = b.val := by
    rw [Nat.mul_comm, Nat.mul_add_div pos, Nat.div_eq_of_lt i.isLt, Nat.add_zero]
  have rem : (b.val * n + i.val) % n = i.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt i.isLt]
  simp only [Nat.add_assoc, Nat.add_sub_cancel_left, flatten, div, rem, b.isLt, i.isLt,
    and_self, dite_true, Fin.eta]

variable (a : Native.First (Native.Vec 340)) (t : Fin 63 → E) (res pad : ChainBits 1280)
  (fm : ChainBits 1024)

private def assemble : Fin 1666944 → B :=
  fun j =>
    if j.val < 1417216 then flatten (encodeFirst a) j.val
    else if j.val < 1425280 then flatten (encode (thetaWords t)) (j.val - 1417216)
    else if j.val < 1507200 then flatten (ChainBits.low res) (j.val - 1425280)
    else if j.val < 1511296 then flatten (ChainBits.high res) (j.val - 1507200)
    else if j.val < 1593216 then flatten (ChainBits.low pad) (j.val - 1511296)
    else if j.val < 1597312 then flatten (ChainBits.high pad) (j.val - 1593216)
    else if j.val < 1662848 then flatten (ChainBits.low fm) (j.val - 1597312)
    else flatten (ChainBits.high fm) (j.val - 1662848)

private theorem firstBits_assemble :
    firstBits (assemble a t res pad fm) = encodeFirst a := by
  apply planes_flatten _ _ _ (by decide)
  intro j _ hj
  rw [assemble, ite_eq_left hj, Nat.sub_zero]

private theorem theta_assemble :
    theta (assemble a t res pad fm) = t := by
  have packed : planes (assemble a t res pad fm) 1417216 126 = encode (thetaWords t) := by
    apply planes_flatten _ _ _ (by decide)
    intro j lo hi
    rw [assemble, ite_eq_right (by omega), ite_eq_left hi]
  funext i
  rw [theta, packed, gadget_encode]
  apply (Fq2.coordEquiv (q := Q) (r := 2)).injective
  delta readExt
  rw [LinearEquiv.apply_symm_apply]
  funext k
  exact writeExt_at t i k

private theorem first_assemble :
    first (assemble a t res pad fm) = a := by
  simp only [first, firstBits_assemble, encodeFirst, gadget_encode, image_roundtrip]
  congr 1
  all_goals
    apply ring_roundtrip
    intro j hj
    dsimp only [firstWords]
    split_ifs <;> first | omega | rw [Nat.add_sub_cancel_left]

private theorem chains_assemble :
    resBits (assemble a t res pad fm) = res ∧
    padBits (assemble a t res pad fm) = pad ∧
    fmBits (assemble a t res pad fm) = fm := by
  unfold resBits padBits fmBits chainBits
  refine ⟨?_, ?_, ?_⟩
  all_goals congr 1
  all_goals
    apply planes_flatten _ _ _ (by decide)
    intro j lo hi
    unfold assemble
    split_ifs <;> first | omega | rfl

private theorem resBits_assemble :
    resBits (assemble a t res pad fm) = res :=
  (chains_assemble a t res pad fm).1

private theorem padBits_assemble :
    padBits (assemble a t res pad fm) = pad :=
  (chains_assemble a t res pad fm).2.1

private theorem fmBits_assemble :
    fmBits (assemble a t res pad fm) = fm :=
  (chains_assemble a t res pad fm).2.2

private def Binary {n : ℕ} (v : Bits n) := ∀ b i, v b i = 0 ∨ v b i = -1

private def BinaryChain {n : ℕ} (v : ChainBits n) :=
  Binary (ChainBits.low v) ∧ Binary (ChainBits.high v)

private theorem flatten_binary {n : ℕ} {v : Bits n} (hv : Binary v) (j : ℕ) :
    flatten v j = 0 ∨ flatten v j = -1 := by
  unfold flatten
  split
  · exact hv _ _
  · exact Or.inl rfl

private theorem assemble_binary (hr : BinaryChain res) (hp : BinaryChain pad)
    (hf : BinaryChain fm) (j : Fin 1666944) :
    assemble a t res pad fm j = 0 ∨ assemble a t res pad fm j = -1 := by
  unfold assemble
  split_ifs
  · exact flatten_binary (encode_binary _) _
  · exact flatten_binary (encode_binary _) _
  · exact flatten_binary hr.1 _
  · exact flatten_binary hr.2 _
  · exact flatten_binary hp.1 _
  · exact flatten_binary hp.2 _
  · exact flatten_binary hf.1 _
  · exact flatten_binary hf.2 _

end
end Whiteout.PrivateAux
