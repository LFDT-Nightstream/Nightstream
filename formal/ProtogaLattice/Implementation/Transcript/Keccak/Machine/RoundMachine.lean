import ProtogaLattice.Implementation.Transcript.Keccak.Machine.Rotation

/-!
# Byte machine for Keccak-f[1600] rounds

FIPS 202 Algorithms 1–5 transform 25 little-endian lanes. Each round consumes and
produces the 200-byte state used by DR-011's SHAKE128.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine

open ByteProgram Protocols.IVC

abbrev Words := ℕ → ℕ → Fin 8 → Expr 200

def represents (a : Array UInt64) (regs : Fin 200 → UInt8) (w : Words) :=
  ∀ x y k, eval regs (w x y k) = laneByte (Keccak.lane a x y) k

def source : Words := fun x y k => .reg (regAt x y k.val)

theorem source_correct (a : Array UInt64) : represents a (stateReg a) source := sourceReg a

theorem lane_lanes (f : ℕ → ℕ → UInt64) (x y : ℕ) :
    Keccak.lane (Keccak.lanes f) x y = f (x%5) (y%5) := by
  rw [Keccak.lane,lanesAt _ _ (by omega)]
  congr 1 <;> omega

theorem laneByte_xor (a b : UInt64) (k : Fin 8) :
    laneByte (a ^^^ b) k = laneByte a k ^^^ laneByte b k := by
  simp [laneByte,UInt64.shiftRight_xor]

def xor (a b : Expr 200) : Expr 200 := .binary (· ^^^ ·) a b

def column (w : Words) (x : ℕ) (k : Fin 8) : Expr 200 :=
  xor (xor (xor (xor (w x 0 k) (w x 1 k)) (w x 2 k)) (w x 3 k)) (w x 4 k)

def parity (a : Array UInt64) (x : ℕ) := Keccak.lane a x 0 ^^^ Keccak.lane a x 1 ^^^
  Keccak.lane a x 2 ^^^ Keccak.lane a x 3 ^^^ Keccak.lane a x 4

theorem column_correct {a regs w} (h : represents a regs w) (x : ℕ) (k : Fin 8) :
    eval regs (column w x k) = laneByte (parity a x) k := by
  unfold represents at h
  simp only [column,xor,eval,h,parity,laneByte_xor]

def theta (w : Words) : Words := fun x y k =>
  xor (xor (w (x%5) (y%5) k) (column w ((x%5+4)%5) k))
    (rotatedByte (column w ((x%5+1)%5)) 1 k)

theorem parity_lookup (a : Array UInt64) (x : ℕ) (hx : x < 5) :
    ((Array.range 5).map (parity a))[x]! = parity a x := by
  rw [getElem!_pos ((Array.range 5).map (parity a)) x (by simpa using hx)]
  simp

theorem theta_correct {a regs w} (h : represents a regs w) : represents (Keccak.theta a) regs (theta w) := by
  intro x y k
  change _ = laneByte (Keccak.lane (Keccak.lanes fun x y => Keccak.lane a x y ^^^
    ((Array.range 5).map (parity a))[(x+4)%5]! ^^^ Keccak.rotl ((Array.range 5).map (parity a))[(x+1)%5]! 1) x y) k
  rw [lane_lanes,parity_lookup _ _ (by omega),parity_lookup _ _ (by omega)]
  have cols := column_correct h
  unfold represents at h
  simp only [theta,xor,eval,h,cols,laneByte_xor]
  congr 1
  exact rotatedByte_correct _ _ _ (column_correct h _) 1 k

def srcX (x y : ℕ) := (x%5 + 3*(y%5))%5
def srcIndex (x y : ℕ) := srcX x y + 5*(x%5)

theorem offset_bound : ∀ i : Fin 25, Keccak.rotationOffsets[i.val]!.toNat < 64 := by decide

def offset (x y : ℕ) : Fin 64 :=
  ⟨Keccak.rotationOffsets[srcIndex x y]!.toNat,
   offset_bound ⟨srcIndex x y, by unfold srcIndex srcX; omega⟩⟩

def rhoPi (w : Words) : Words := fun x y => rotatedByte (w (srcX x y) (x%5)) (offset x y)

theorem rhoPi_correct {a regs w} (h : represents a regs w) :
    represents (Keccak.rhoPi a) regs (rhoPi w) := by
  intro x y k
  rw [Keccak.rhoPi,lane_lanes]
  rw [rhoPi,rotatedByte_correct _ _ _ (h _ _) (offset x y)]
  simp [Keccak.lane,srcX,srcIndex,offset]

def chi (w : Words) : Words := fun x y k =>
  xor (w (x%5) (y%5) k) (.binary (· &&& ·) (.unary (~~~·) (w (x%5+1) (y%5) k)) (w (x%5+2) (y%5) k))

theorem chi_words_correct {a regs w} (h : represents a regs w) : represents (Keccak.chi a) regs (chi w) := by
  intro x y k
  rw [Keccak.chi,lane_lanes,laneByte_chi]
  unfold represents at h
  simp only [chi,xor,eval,h]

def iotaExpr (w : Words) (rc : UInt64) (i : Fin 200) : Expr 200 :=
  let e := w (i.val/8%5) (i.val/8/5) ⟨i.val%8,by omega⟩
  if i.val/8 = 0 then .unary (· ^^^ laneByte rc ⟨i.val%8,by omega⟩) e else e

theorem iota_correct {a regs w} (h : represents a regs w) (ha : a.size = 25) (rc : UInt64) (i : Fin 200) :
    eval regs (iotaExpr w rc i) = stateReg (Keccak.iota a rc) i := by
  have hi : i.val/8 < a.size := by omega
  have hl : (i.val/8%5)%5 + 5*((i.val/8/5)%5) = i.val/8 := by omega
  have hm : i.val/8 < (a.modify 0 (· ^^^ rc)).size := by simpa using hi
  unfold represents at h
  simp only [iotaExpr,stateReg,Keccak.iota,getElem!_pos (a.modify 0 (· ^^^ rc)) (i.val/8) hm,Array.getElem_modify]
  by_cases hz : i.val/8 = 0
  · rw [ite_eq_left hz,ite_eq_left hz.symm]
    simp only [eval,h,Keccak.lane,hl,getElem!_pos a (i.val/8) hi,laneByte_xor]
  · rw [ite_eq_right hz,ite_eq_right (Ne.symm hz)]
    simp only [h,Keccak.lane,hl,getElem!_pos a (i.val/8) hi]

def roundExpr (rc : UInt64) : Fin 200 → Expr 200 := iotaExpr (chi (rhoPi (theta source))) rc

theorem round_correct (a : Array UInt64) (rc : UInt64) (i : Fin 200) :
    eval (stateReg a) (roundExpr rc i) = stateReg (Keccak.keccakRound a rc) i := by
  exact iota_correct (chi_words_correct (rhoPi_correct (theta_correct (source_correct a))))
    (by simp [Keccak.chi,Keccak.lanes]) rc i

def roundProgram (rc : UInt64) := List.ofFn (roundExpr rc)

theorem rotation_nodes {n : ℕ} (w : Fin 8 → Expr n) {m : ℕ} (hw : ∀ k, nodes (w k) ≤ m)
    (r : Fin 64) (k : Fin 8) : nodes (rotatedByte w r k) ≤ 2 + 2*m := by
  simp only [rotatedByte]
  have h₀ := hw (previousByte k r 0)
  have h₁ := hw (previousByte k r 1)
  split
  · omega
  · simp only [nodes]; omega

theorem round_nodes (rc : UInt64) (i : Fin 200) : nodes (roundExpr rc i) ≤ 288 := by
  have col (x : ℕ) (k : Fin 8) : nodes (column source x k) = 13 := rfl
  have th (x y : ℕ) (k : Fin 8) : nodes (theta source x y k) ≤ 46 := by
    have rot := rotation_nodes (column source ((x%5+1)%5)) (m := 13) (fun k => (col _ k).le) 1 k
    simp only [theta,xor,nodes,col,source]; omega
  have rp (x y : ℕ) (k : Fin 8) : nodes (rhoPi (theta source) x y k) ≤ 94 :=
    rotation_nodes _ (th _ _) _ _
  have ch (x y : ℕ) (k : Fin 8) : nodes (chi (rhoPi (theta source)) x y k) ≤ 287 := by
    simp only [chi,xor,nodes]
    have := rp (x%5) (y%5) k
    have := rp (x%5+1) (y%5) k
    have := rp (x%5+2) (y%5) k
    omega
  unfold roundExpr iotaExpr
  split <;> simp only [nodes] <;> grind

theorem round_cost (rc : UInt64) : controlSize (machine (roundProgram rc)) ≤ 110773 := by
  have sumBound (is : List (Fin 200)) :
      (is.map (fun i => nodes (roundExpr rc i) + 1)).sum ≤ 289*is.length := by
    induction is with
    | nil => simp
    | cons i is ih => simp only [List.map_cons,List.sum_cons,List.length_cons]; have := round_nodes rc i; omega
  have bound := sumBound (List.finRange 200)
  rw [List.length_finRange] at bound
  rw [control_size,roundProgram,List.ofFn_eq_map,List.map_map]
  exact Nat.add_le_add_left bound _

theorem round_machine (rc : UInt64) :
    computesWithin 110773 (Keccak.rateBytes 200)
      (fun a => Keccak.rateBytes 200 (Keccak.keccakRound a rc)) (fun _ => 1) := by
  obtain ⟨tm,finite,cost,run⟩ := byte_time (roundProgram rc)
  refine ⟨tm,finite,cost.trans (round_cost rc),fun a => ?_⟩
  have out : (roundProgram rc).map (eval (stateReg a)) = Keccak.rateBytes 200 (Keccak.keccakRound a rc) := by
    rw [roundProgram,List.map_ofFn,← stateBytes]
    exact congrArg List.ofFn (funext (round_correct a rc))
  simpa only [List.append_nil,stateBytes,out] using run (stateReg a,[])

end ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine
