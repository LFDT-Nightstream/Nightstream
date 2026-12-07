import ProtogaLattice.Implementation.Transcript.Keccak.Machine.ByteMachine
import ProtogaLattice.Implementation.Transcript.Hash.Keccak

/-!
# The nonlinear layer of the DR-011 SHAKE128 permutation

FIPS 202 Algorithm 4 defines χ on the full 25-lane state. The finite machine takes
and returns the 200-byte little-endian state used by `Keccak.rateBytes`.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine

open ByteProgram Protocols.IVC

def laneByte (w : UInt64) (k : Fin 8) : UInt8 := (w >>> (8*k.val).toUInt64).toUInt8

theorem laneByte_chi (a b c : UInt64) (k : Fin 8) :
    laneByte (a ^^^ (~~~b &&& c)) k =
      laneByte a k ^^^ (~~~(laneByte b k) &&& laneByte c k) := by
  rw [← UInt8.toBitVec_inj, BitVec.eq_of_getLsbD_eq_iff]
  intro i hi
  have hk : (8*k.val + i) < 64 := by omega
  have h : 8*k.val < 18446744073709551616 := by omega
  simp [laneByte,BitVec.ushiftRight_eq',hi,hk,Nat.mod_eq_of_lt h,
    Nat.mod_eq_of_lt (show 8*k.val < 64 by omega)]

def stateReg (a : Array UInt64) (i : Fin 200) := laneByte a[i.val/8]! ⟨i.val%8,by omega⟩

theorem stateBytes (a : Array UInt64) : List.ofFn (stateReg a) = Keccak.rateBytes 200 a := by
  apply List.ext_getElem
  · simp only [Keccak.rateBytes,List.length_ofFn,List.length_map,List.length_range]
  · intro i _ _
    simp only [Keccak.rateBytes,List.getElem_ofFn,List.getElem_map,List.getElem_range,stateReg,laneByte]

def regAt (x y k : ℕ) : Fin 200 := ⟨8 * (x%5 + 5 * (y%5)) + k%8,by omega⟩

def chiExpr (i : Fin 200) : Expr 200 :=
  let x := (i.val/8)%5
  let y := i.val/8/5
  let k := i.val%8
  .binary (· ^^^ ·) (.reg (regAt x y k))
    (.binary (· &&& ·) (.unary (~~~·) (.reg (regAt (x+1) y k))) (.reg (regAt (x+2) y k)))

theorem sourceReg (a : Array UInt64) (x y : ℕ) (k : Fin 8) :
    stateReg a (regAt x y k.val) = laneByte (Keccak.lane a x y) k := by
  simp only [stateReg,regAt,Keccak.lane]
  congr 2 <;> omega

theorem lanesAt (f : ℕ → ℕ → UInt64) (i : ℕ) (hi : i < 25) :
    (Keccak.lanes f)[i]! = f (i%5) (i/5) := by
  have h : i < (Keccak.lanes f).size := by simpa [Keccak.lanes] using hi
  rw [getElem!_pos (Keccak.lanes f) i h]
  simp [Keccak.lanes]

theorem chi_correct (a : Array UInt64) (i : Fin 200) :
    eval (stateReg a) (chiExpr i) = stateReg (Keccak.chi a) i := by
  let k : Fin 8 := ⟨i.val%8,by omega⟩
  change stateReg a (regAt _ _ k.val) ^^^
    (~~~(stateReg a (regAt _ _ k.val)) &&& stateReg a (regAt _ _ k.val)) =
      laneByte (Keccak.chi a)[i.val/8]! k
  rw [Keccak.chi,lanesAt _ _ (by omega),laneByte_chi,sourceReg,sourceReg,sourceReg]

def chiProgram := List.ofFn chiExpr

theorem chi_cost : controlSize (machine chiProgram) = 54773 := by
  rw [control_size,chiProgram,List.map_ofFn]
  have size : (fun e => nodes e + 1) ∘ chiExpr = fun _ => 9 := by funext i; rfl
  rw [size,List.ofFn_const,List.sum_replicate_nat]

theorem chi_machine :
    computesWithin 54773 (Keccak.rateBytes 200)
      (fun a => Keccak.rateBytes 200 (Keccak.chi a)) (fun _ => 1) := by
  rw [← chi_cost]
  obtain ⟨tm,finite,cost,run⟩ := byte_time chiProgram
  refine ⟨tm,finite,cost,fun a => ?_⟩
  have out : chiProgram.map (eval (stateReg a)) = Keccak.rateBytes 200 (Keccak.chi a) := by
    rw [chiProgram,List.map_ofFn,← stateBytes]
    exact congrArg List.ofFn (funext (chi_correct a))
  simpa only [List.append_nil,stateBytes,out] using run (stateReg a,[])

end ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine
