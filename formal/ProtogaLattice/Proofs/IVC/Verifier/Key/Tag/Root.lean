import ProtogaLattice.Proofs.IVC.Verifier.Key.Tag.Reduce

/-!
# The Poseidon2 initial state from the DR-011 public parameter pattern
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyTagRoot

open Protocols.IVC BytePipeline ByteProgram CompilerModel KeyTagReduce

def base (high : Bool) := if high then 8 else 0

def get (high : Bool) (i : Fin 8) : Expr 16 := .reg ⟨base high + i.val,by cases high <;> dsimp [base] <;> omega⟩

def word (r : Fin 16 → UInt8) (high : Bool) (i : Fin 8) := eval r (get high i)

def hash (s : KeyInput) := shake256 (KeyTagFrames.raw s) 16

theorem hash_size (s : KeyInput) : (hash s).length=16 := by
  rw [hash,KeyTagHash.shake,List.length_take,KeyTagKeccak.state,KeySponge.rate_len]; rfl

def regs (s : KeyInput) := registers (hash s) (hash_size s)

theorem word_bytes (s : KeyInput) (high : Bool) :
    KeySampler.raw (word (regs s) high) = ((hash s).drop (base high)).take 8 := by
  change List.ofFn (word (regs s) high) = _
  apply List.ext_getElem
  · rw [List.length_ofFn,List.length_take,List.length_drop,hash_size]; cases high <;> rfl
  · intro i _ _; simp only [List.getElem_ofFn,word,get,eval,regs,registers,List.getElem_take,List.getElem_drop]

theorem tag (s : KeyInput) : KeyDigestInput.tag s = (field (word (regs s) false),field (word (regs s) true)) := by
  rw [KeyTagHash.tag]
  simp only [field,word_bytes,base,Bool.false_eq_true,ite_false,ite_true,List.drop_zero]
  have lim : (List.drop 8 (hash s)).length ≤ 8 := by rw [List.length_drop,hash_size]
  rw [List.take_of_length_le lim]; rfl

def readBit (high : Bool) (i : Fin 1024) : Expr 16 := .unary (fun b => CompilerAig.ascii (b.toNat.testBit (i.val%8)))
  (octet (get high) ⟨(i.val%64)/8,by omega⟩)

def rootExpr (i : Fin 1024) : Expr 16 := if i.val/64=12 then readBit false i
  else if i.val/64=13 then readBit true i else .const 48

theorem read_bit (r : Fin 16 → UInt8) (high : Bool) (i : Fin 1024) :
    eval r (readBit high i) = CompilerAig.ascii ((field (word r high)).val.testBit (i.val%64)) := by
  rw [readBit,eval,octet_ok]
  apply congrArg CompilerAig.ascii
  have h := bit (word r high) ⟨(i.val%64)/8,by omega⟩ ⟨i.val%8,by omega⟩
  rwa [show 8*((i.val%64)/8)+i.val%8=i.val%64 by omega] at h

theorem elem (s : KeyInput) (i : Fin 16) : KeyDigestRate.state (KeyDigestChunks.initial s) i =
    if i.val=12 then field (word (regs s) false) else if i.val=13 then field (word (regs s) true) else 0 := by
  rw [KeyDigestRate.state_val]
  simp only [KeyDigestChunks.initial,Duplex.rootOf,tag]
  by_cases a : i.val<12
  · simp only [dite_eq_left a,ite_eq_right (by omega : i.val≠12),ite_eq_right (by omega : i.val≠13)]; rfl
  · rw [dite_eq_right a]
    simp only [show (i.val-12=0) ↔ i.val=12 by omega,show (i.val-12=1) ↔ i.val=13 by omega]

theorem root_at (s : KeyInput) (i : Fin 1024) : eval (regs s) (rootExpr i) =
    CompilerAig.ascii (KeyFieldProgram.input (KeyDigestRate.state (KeyDigestChunks.initial s)) i) := by
  simp only [rootExpr,KeyFieldProgram.input,elem]
  split
  · exact read_bit ..
  · split
    · exact read_bit ..
    · simp [eval,CompilerAig.ascii]

def program := List.ofFn rootExpr

theorem score : controlSize (machine program) ≤ 66000 := by
  rw [control_size,program,List.map_ofFn,List.sum_ofFn]
  have bound : (∑ i : Fin 1024, ((fun e => nodes e+1) ∘ rootExpr) i) ≤ ∑ _ : Fin 1024, 59 := by
    apply Finset.sum_le_sum; intro i _
    dsimp only [Function.comp,rootExpr]
    have c (b : Bool) : nodes (readBit b i) + 1 = 35 := rfl
    split
    · rw [c]; decide
    · split
      · rw [c]; decide
      · decide
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul] at bound; omega

theorem initial_state : Feasible 66000 1 hash (fun s => KeyFieldProgram.encode (KeyDigestRate.state (KeyDigestChunks.initial s))) := by
  have h := feasible program score hash (fun _ => []) (fun s => KeyFieldProgram.encode (KeyDigestRate.state (KeyDigestChunks.initial s))) hash_size
    (by intro s; rw [program,List.map_ofFn,KeyFieldProgram.encode]; exact congrArg List.ofFn (funext (root_at s)))
  simpa only [List.append_nil] using h

theorem root : Feasible 3039097 72 KeyTagFrames.src (fun s => KeyFieldProgram.encode (KeyDigestRate.state (KeyDigestChunks.initial s))) := by
  have h : Feasible 2973091 69 KeyTagFrames.src hash := KeyTagHash.hash.thenRun KeyTagHash.output
  exact h.thenRun initial_state

end ProtogaLattice.Exec.IVC.LaneCost.KeyTagRoot
