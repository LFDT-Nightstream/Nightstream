import scripts.Create.Types
import ProtogaLattice.Proofs.FPrime.V1
import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2Fast

namespace CreateHistory

open ProtogaLattice ProtogaLattice.Exec
open Poseidon2.Fast (W16 permute16 round16)

@[inline] private def specializedMul :
    {f : UInt64 → UInt64 → UInt64 // f = Native.mulmod} := by
  have low (x y : UInt64) : (Native.mulWide x y).2 = x * y := by
    apply UInt64.toNat_inj.mp
    rw [UInt64.toNat_mul, ← Native.mulWide_spec]
    have := (Native.mulWide x y).2.toNat_lt
    omega
  simp -zeta only [funext_iff, Native.mulmod, low]
  exact ⟨_, fun _ _ => rfl⟩

@[inline] private def mul (a b : UInt64) : UInt64 := specializedMul.val a b

private theorem mul_eq (a b : UInt64) : Native.mulmod a b = mul a b :=
  congrFun (congrFun specializedMul.property.symm a) b

@[inline] private def pow7 (x : UInt64) : UInt64 :=
  let x2 := mul x x
  let x4 := mul x2 x2
  mul (mul x4 x2) x

private theorem powAlpha (x : UInt64) : Poseidon2.Fast.pow x Poseidon2.v1.alpha = pow7 x := by
  have mulOne (y : UInt64) : Native.mulmod 1 (Native.mulmod y y) = Native.mulmod y y := by
    apply UInt64.toNat_inj.mp
    rw [Native.mulmod_toNat, UInt64.toNat_one, one_mul, Nat.mod_eq_of_lt (Native.mulmod_lt y y)]
  simp [mulOne, show Poseidon2.v1.alpha = 7 from rfl, Poseidon2.Fast.pow, pow7, ← mul_eq]

private theorem mulNeg (x y : UInt64) (hy : y ≤ 18446744073709551557) :
    Native.mulmod (18446744073709551557 - y) x = Native.submod 0 (Native.mulmod y x) := by
  have h : ((Native.P - y.toNat) * x.toNat + y.toNat * x.toNat) % Native.P = 0 := by
    have hy' : y.toNat ≤ Native.P := UInt64.le_iff_toNat_le.mp hy
    rw [← Nat.add_mul, Nat.sub_add_cancel hy', Nat.mul_mod_right]
  rw [Nat.add_mod] at h
  apply UInt64.toNat_inj.mp
  rw [Native.mulmod_toNat, UInt64.toNat_sub_of_le _ _ hy, Native.submod_toNat _ _ (by decide)
    (Native.mulmod_lt _ _), Native.mulmod_toNat]
  simp only [UInt64.reduceToNat, Native.P] at h ⊢
  omega

private def diagonal : W16 :=
  let p : UInt64 := 18446744073709551557
  ⟨1, 2, p - 2, 3, p - 3, 4, p - 4, p - 5, 6, p - 6, 7, p - 7, 8, p - 8, 9, p - 9⟩

private theorem diagonal_eq : (Poseidon2.Fast.tablesOf Poseidon2.v1).2 = diagonal := by
  rw [Poseidon2.Fast.tablesOf_eq]
  rfl

private theorem mulSum (a b c : UInt64) (h : a.toNat = b.toNat + c.toNat) (x : UInt64) :
    Native.mulmod a x = Native.addmod (Native.mulmod b x) (Native.mulmod c x) := by
  apply UInt64.toNat_inj.mp
  rw [Native.addmod_toNat _ _ (Native.mulmod_lt _ _) (Native.mulmod_lt _ _),
    Native.mulmod_toNat, Native.mulmod_toNat, Native.mulmod_toNat, ← Nat.add_mod, ← Nat.add_mul, h]

private def external :
    {f : W16 → W16 // f = Poseidon2.Fast.external16} := by
  simp -zeta only [funext_iff, Poseidon2.Fast.external16, Poseidon2.Fast.m4w,
    mulSum 2 1 1 rfl, mulSum 3 2 1 rfl]
  simp -zeta only [mul_eq]
  exact ⟨_, fun _ => rfl⟩

private def specializedRound :
    {f : Array W16 → Nat → W16 → W16 // f = fun rc r w => round16 Poseidon2.v1 rc diagonal r w} := by
  simp only [round16, powAlpha, Poseidon2.Fast.internal16, Poseidon2.Fast.sum16, diagonal,
    show Poseidon2.v1.fullRounds = 8 from rfl, show Poseidon2.v1.partialRounds = 22 from rfl,
    Nat.reduceDiv, Nat.reduceAdd, mulNeg, UInt64.reduceLE, ← external.property,
    mulSum 2 1 1 rfl, mulSum 3 2 1 rfl]
  simp -zeta only [mul_eq]
  exact ⟨_, rfl⟩

private def permuteV1 : W16 → W16 := permute16 Poseidon2.v1

private def permuteFast (w : W16) : W16 :=
  let T := Poseidon2.Fast.tablesOf Poseidon2.v1
  (List.range (Poseidon2.v1.fullRounds + Poseidon2.v1.partialRounds)).foldl
    (fun s r => specializedRound.val T.1 r s) (external.val w)

@[csimp] private theorem permuteV1_eq : permuteV1 = permuteFast := by
  funext w
  unfold permuteFast
  rw [specializedRound.property, ← diagonal_eq, external.property]
  rfl

private def seed := (List.range 32).map Nat.toUInt8

private structure DuplexState where
  state : W16
  rate : Array UInt64

private def absorbBlock (s : W16) (x : Array UInt64) : W16 :=
  permuteV1
    ⟨Native.addmod s.x0 x[0]!, Native.addmod s.x1 x[1]!, Native.addmod s.x2 x[2]!,
     Native.addmod s.x3 x[3]!, Native.addmod s.x4 x[4]!, Native.addmod s.x5 x[5]!,
     Native.addmod s.x6 x[6]!, Native.addmod s.x7 x[7]!, Native.addmod s.x8 x[8]!,
     Native.addmod s.x9 x[9]!, Native.addmod s.x10 x[10]!, Native.addmod s.x11 x[11]!,
     s.x12, s.x13, s.x14, s.x15⟩

private def absorb (s : DuplexState) (n : Nat) : DuplexState :=
  let words := s.rate.push n.toUInt64
  if words.size == 12 then ⟨absorbBlock s.state words, Array.emptyWithCapacity 12⟩
  else ⟨s.state, words⟩

/-- DR-011's `ppDigest` for a v1 assembly. The span at column zero marks the constant.
The assembled matrices and spans omit the power-of-two padding. For a batch,
pass the largest assignment length to every lane (`LaneAssembly::batch`). -/
def parameterDigest (cells : Matrices) (spans : Array Nat) (batchWidth : Nat := 0) : IO (Array Nat) := do
  let head := Circuit.v1LaneFirstColumn
  unless cells.size == 4 && spans.size ≥ head && spans[0]? == some 0 do
    throw (IO.userError "expected a v1 assembly with four matrices")
  let columns := 2 ^ (max 17 (Nat.clog 2 (max spans.size batchWidth)))
  let header := [2^25, columns, 4, 3, 1, 2, 0, 1, Native.P - 1, 1, 2, 1, 7] ++ List.replicate 7 3
  let ccsLen := cells.foldl (fun n m => n + 1 + 3 * m.size) (header.length + 1)
  let tag := Duplex.tag (q := Native.P) ppDomainLabel Params.v1.words
    [Duplex.absorbPattern "pp/setup" 10, Duplex.absorbPattern "pp/ccs" ccsLen,
     Duplex.absorbPattern "pp/layout" (1 + spans.size - head), Duplex.squeezePattern "pp/digest" kindF 4]
  let initial := W16.ofList (List.replicate 12 0 ++ [tag.1.val.toUInt64, tag.2.val.toUInt64, 0, 0])
  let mut sponge := (seedWords seed ++ [17, 2^19] ++ header).foldl absorb ⟨initial, #[]⟩
  for m in cells do
    sponge := absorb sponge m.size
    for c in m do
      sponge := absorb (absorb (absorb sponge c.row) c.col) c.value
  sponge := absorb (absorb sponge 4) head
  for i in [head:spans.size] do
    let width := spans[i]!
    unless width == 1 || width == 41 do throw (IO.userError "invalid v1 span")
    sponge := absorb sponge (if width == 1 then 0 else 1)
  let s := if sponge.rate.isEmpty then sponge.state else
    absorbBlock sponge.state (sponge.rate ++ Array.replicate (12 - sponge.rate.size) 0)
  return #[s.x0.toNat, s.x1.toNat, s.x2.toNat, s.x3.toNat]

end CreateHistory
