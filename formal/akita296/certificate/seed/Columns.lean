import Gather
import SeedAll
import MatrixWords
open Sweep ProtogaLattice.Compression.Akita.AjtaiSetupV1 ProtogaLattice.Compression.Akita.Replay
namespace MatrixLink
set_option maxRecDepth 12000
set_option maxHeartbeats 1600000
set_option exponentiation.threshold 100000

def rate (s : WState) : Array Nat := #[s.a00.toNat, s.a10.toNat, s.a20.toNat, s.a30.toNat, s.a40.toNat, s.a01.toNat, s.a11.toNat, s.a21.toNat, s.a31.toNat, s.a41.toNat, s.a02.toNat, s.a12.toNat, s.a22.toNat, s.a32.toNat, s.a42.toNat, s.a03.toNat, s.a13.toNat]

def fieldAt (p j : Nat) : UInt64 :=
  (gather ((rate (blockMap (j/17))).getD (j%17) 0) p).toUInt64

def fieldSource (c j : Nat) : UInt64 := (MatrixWords.source c >>> (96*j)).toUInt64

theorem sourceWord (c j : Nat) : (Kron.digit (MatrixWords.source c) j).toUInt64 = fieldSource c j := by
  apply UInt64.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  change (BitVec.ofNat 64 (MatrixWords.source c / (2^96)^j % (2^96))).getLsbD i =
    (BitVec.ofNat 64 (MatrixWords.source c >>> (96*j))).getLsbD i
  simp only [BitVec.getLsbD_ofNat,hi,decide_true,Bool.true_and]
  rw [← Nat.pow_mul, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow, Nat.testBit_shiftRight]
  simp [show i < 96 by omega, Nat.add_comm]

def same (c j : Nat) : Bool := fieldAt (c/8) (512*(c%8)+j) == fieldSource c j

def run (c start count : Nat) : Bool := (List.range' start count).all (same c)

theorem lookup (c start count j : Nat) (h : run c start count = true) (lo : start ≤ j) (hi : j < start+count) :
    fieldAt (c/8) (512*(c%8)+j) = fieldSource c j := by
  exact beq_iff_eq.mp (List.all_eq_true.mp h j (List.mem_range'.mpr ⟨j-start,by omega,by simp;omega⟩))
end MatrixLink
