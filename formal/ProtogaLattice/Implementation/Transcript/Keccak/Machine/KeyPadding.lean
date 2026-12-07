import ProtogaLattice.Implementation.Transcript.Keccak.Machine.PermutationMachine
import ProtogaLattice.Implementation.IVC.Verifier.Key.Sampler

/-!
# Absorbing the single SHAKE128 input block in DR-011

DR-011's 41-byte domain, 32-byte seed, row and column occupy 85 bytes. SHAKE128 appends
the FIPS 202 delimiter, pads to 168 bytes, and starts with a zero 32-byte capacity.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine

open ByteProgram Protocols.IVC

theorem loadLane_byte (buf : Array UInt8) (off : ℕ) (k : Fin 8) :
    laneByte (Keccak.loadLane buf off) k = buf[off+k.val]! := by
  rw [← UInt8.toBitVec_inj,BitVec.eq_of_getLsbD_eq_iff]
  intro i hi
  rw [lane_bit _ _ ⟨i,hi⟩]
  have rg : List.range 8 = [0,1,2,3,4,5,6,7] := rfl
  simp only [Keccak.loadLane,rg,List.foldl_cons,List.foldl_nil]
  interval_cases i <;> fin_cases k <;> simp [BitVec.shiftLeft_eq',hi]

def fill (data : Array UInt8) (n : ℕ) :=
  (List.range n).foldl (fun (s : Array UInt64) j => s.modify j (· ^^^ Keccak.loadLane data (8*j)))
    (Array.replicate 25 0)

theorem fill_succ (data : Array UInt8) (n : ℕ) :
    fill data (n+1) = (fill data n).modify n (· ^^^ Keccak.loadLane data (8*n)) := by
  rw [fill,List.range_succ,List.foldl_append]; rfl

theorem fill_size (data : Array UInt8) (n : ℕ) : (fill data n).size = 25 := by
  induction n with
  | zero => simp [fill]
  | succ n ih => rw [fill_succ,Array.size_modify,ih]

theorem fill_lane (data : Array UInt8) (n j : ℕ) (hj : j<25) :
    (fill data n)[j]! = if j < n then Keccak.loadLane data (8*j) else 0 := by
  induction n with
  | zero => simp [fill,getElem!_pos (Array.replicate 25 (0 : UInt64)) j (by simpa using hj)]
  | succ n ih =>
    have hv : j < (fill data n).size := by simpa [fill_size] using hj
    rw [getElem!_pos (fill data n) j hv] at ih
    rw [getElem!_pos (fill data (n+1)) j (by simpa [fill_size] using hj)]
    simp only [fill_succ,Array.getElem_modify,ih]
    by_cases eq : n = j
    · subst j; simp
    · by_cases b : j < n <;> simp [eq,b,show (j<n+1) ↔ j<n by omega]

def padded (raw : List UInt8) : Array UInt8 :=
  (raw.toArray.push 31 ++ Array.replicate 82 0).modify 167 (· ||| 128)

theorem padded_size {raw : List UInt8} (h : raw.length = 85) : (padded raw).size = 168 := by
  simp [padded,h]

def padExpr (i : Fin 200) : Expr 85 :=
  if h : i.val < 85 then .reg ⟨i.val,h⟩ else
    .const (if i.val = 85 then 31 else if i.val = 167 then 128 else 0)

theorem padded_at (xs : List UInt8) (hx : xs.length = 85) (j : ℕ) (hj : j<168) :
    (padded xs)[j]! = if j < 85 then xs[j]! else if j = 85 then 31 else if j = 167 then 128 else 0 := by
  rw [getElem!_pos (padded xs) j (by simpa only [padded_size hx] using hj)]
  simp only [padded,Array.getElem_modify,Array.getElem_append,Array.size_push,List.size_toArray,
    Array.getElem_push,Array.getElem_replicate,List.getElem_toArray,hx]
  by_cases a : j<85
  · simp [a,show j<85+1 by omega,show 167≠j by omega,getElem!_pos xs j (by omega)]
  · by_cases b : j=85
    · subst j; rfl
    · by_cases c : j=167
      · subst j; norm_num
      · simp [a,b,c,Ne.symm c,show ¬j<85+1 by omega]

theorem padded_get (r : Fin 85 → UInt8) (j : ℕ) (hj : j<168) :
    (padded (List.ofFn r))[j]! = eval r (padExpr ⟨j,by omega⟩) := by
  rw [padded_at _ List.length_ofFn _ hj]
  by_cases h : j<85
  · have hi : j < (List.ofFn r).length := by simpa only [List.length_ofFn] using h
    simp only [h,ite_true,padExpr,dite_true,eval,getElem!_pos (List.ofFn r) j hi,List.getElem_ofFn]
  · simp only [h,ite_false,padExpr,dite_false,eval]

theorem pad_correct (r : Fin 85 → UInt8) (i : Fin 200) :
    eval r (padExpr i) = stateReg (fill (padded (List.ofFn r)) 21) i := by
  rw [stateReg,fill_lane _ _ _ (by omega)]
  by_cases h : i.val/8 < 21
  · rw [ite_eq_left h,loadLane_byte]
    have e : 8*(i.val/8) + i.val%8 = i.val := by omega
    rw [e,padded_get r i.val (by omega)]
  · rw [ite_eq_right h]
    simp [padExpr,eval,laneByte,show ¬i.val<85 by omega,show i.val ≠ 85 by omega,show i.val ≠ 167 by omega]

def padProgram := List.ofFn padExpr

theorem pad_cost : controlSize (machine padProgram) = 23358 := by
  rw [control_size,padProgram,List.map_ofFn]
  have size : (fun e => nodes e + 1) ∘ padExpr = fun _ => 2 := by
    funext i
    dsimp only [Function.comp,padExpr]
    split <;> rfl
  rw [size,List.ofFn_const,List.sum_replicate_nat]

theorem pad_machine :
    computesWithin 23358 (fun r : Fin 85 → UInt8 => List.ofFn r)
      (fun r => Keccak.rateBytes 200 (fill (padded (List.ofFn r)) 21)) (fun _ => 1) := by
  rw [← pad_cost]
  obtain ⟨tm,finite,cost,run⟩ := byte_time padProgram
  refine ⟨tm,finite,cost,fun r => ?_⟩
  have out : padProgram.map (eval r) = Keccak.rateBytes 200 (fill (padded (List.ofFn r)) 21) := by
    rw [padProgram,List.map_ofFn,← stateBytes]
    exact congrArg List.ofFn (funext (pad_correct r))
  simpa only [List.append_nil,out] using run (r,[])

theorem byteArray_length (bs : ByteArray) (i : ℕ) (r : List UInt8) :
    (ByteArray.toList.loop bs i r).length = bs.size - i + r.length := by
  rw [ByteArray.toList.loop]
  split
  next hi => rw [byteArray_length]; simp only [List.length_cons]; omega
  next hi => simp; omega
termination_by bs.size-i

theorem shake_address (raw : List UInt8) (len : raw.length = 85) :
    shake128 raw 672 = Keccak.squeeze 168 4 (Keccak.keccakF (fill (padded raw) 21)) := by
  have sz := padded_size len
  have absorb : Keccak.absorbBlock 168 (Array.replicate 25 0) (padded raw) 0 =
      Keccak.keccakF (fill (padded raw) 21) := by simp [Keccak.absorbBlock,fill]
  change Keccak.shake 168 raw 672 = _
  simp only [Keccak.shake,len]
  change ((Keccak.squeeze 168 4 ((List.range ((padded raw).size / 168)).foldl _ _)).take 672) = _
  rw [sz]
  change (Keccak.squeeze 168 4 (Keccak.absorbBlock 168 (Array.replicate 25 0) (padded raw) 0)).take 672 = _
  rw [absorb,List.take_of_length_le (by rw [KeySampler.squeeze_length])]

theorem shake_input (s : KeyInput) (i : Fin 17) (j : Fin (2^19)) :
    let raw := keyInput (List.ofFn s.seed) i.val j.val
    KeySampler.shakeBytes s i j = Keccak.squeeze 168 4 (Keccak.keccakF (fill (padded raw) 21)) := by
  apply shake_address
  have dom : setupId.toUTF8.toList.length = 41 := by rw [ByteArray.toList,byteArray_length]; rfl
  simp only [keyInput,List.length_append,List.length_ofFn,length_wordBytes,dom]

end ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine
