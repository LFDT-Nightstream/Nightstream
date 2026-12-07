import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.Output

/-!
# Absorbing a 12-element DR-011 rate block before the Poseidon2 permutation
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyDigestRate

open Protocols.IVC BytePipeline ByteProgram CompilerModel Turing

open KeyFieldProgram (encode)

abbrev Block := Duplex.Block Params.v1Modulus
abbrev Rate := Fin 12 → F
abbrev Input := Rate × Block

def state (b : Block) := KeyPoseidonRound.state (Duplex.ofBlock b)
def sumBlock (p : Input) : Block := (fun i => p.2.1 i + p.1 i,p.2.2)
def addend (p : Input) (i : Fin 16) := if h : i.val<12 then p.1 ⟨i.val,h⟩ else 0
def pairs (p : Input) := List.ofFn fun i : Fin 16 => (state p.2 i,addend p i)

theorem state_val (b : Block) (i : Fin 16) : state b i = if h : i.val<12 then b.1 ⟨i.val,h⟩ else b.2 ⟨i.val-12,by change i.val-12 < 4; omega⟩ := by
  simp only [state,KeyPoseidonRound.state,Duplex.ofBlock,List.getD_eq_getElem?_getD,List.getElem?_ofFn,
    Duplex.rate,Duplex.capacity,dite_eq_left i.isLt,Option.getD_some]

theorem add_state (p : Input) (i : Fin 16) : state p.2 i + addend p i = state (sumBlock p) i := by
  rw [state_val,state_val,addend]; split <;> simp_all [sumBlock]

def encodedPair (p : F × F) := CompilerCCS.FieldMachine.packed p.1 ++ CompilerCCS.FieldMachine.packed p.2

def wire (i : Fin 16) (j : Fin 128) : Expr 1792 :=
  if h : j.val<64 then .reg ⟨768+64*i.val+j.val,by omega⟩
  else if v : i.val<12 then .reg ⟨64*i.val+(j.val-64),by omega⟩ else .const 48

def program := (List.ofFn fun i : Fin 16 => List.ofFn (wire i)).flatten

def src (p : Input) := encode p.1 ++ encode (state p.2)

theorem src_len (p : Input) : (src p).length = 1792 := by simp only [src,encode,List.length_append,List.length_ofFn]

theorem wire_byte (p : Input) (i : Fin 16) (j : Fin 128) :
    eval (registers (src p) (src_len p)) (wire i j) =
      CompilerAig.ascii (CompilerCCS.FieldMachine.input (state p.2 i) (addend p i) j) := by
  by_cases h : j.val<64
  · let k : Fin 64 := ⟨j.val,h⟩
    rw [show j=k.castAdd 64 from Fin.ext rfl,CompilerCCS.FieldMachine.input_left]
    simp only [wire,Fin.val_castAdd,dite_eq_left k.isLt,eval]
    change (encode p.1 ++ encode (state p.2))[768+64*i.val+k.val]'_ = _
    refine (List.getElem_append_right (as:=encode p.1) (bs:=encode (state p.2)) (i:=768+64*i.val+k.val) (by simp only [encode,List.length_ofFn]; omega)).trans ?_
    simp only [encode,List.length_ofFn,List.getElem_ofFn]
    have idx : (⟨(768+64*i.val+k.val-64*12)/64,by omega⟩ : Fin 16) = i := Fin.ext (by dsimp; omega)
    rw [idx,show (768+64*i.val+k.val-64*12)%64=k.val by omega]
  · let k : Fin 64 := ⟨j.val-64,by omega⟩
    rw [show j=Fin.natAdd 64 k from Fin.ext (by dsimp [k]; omega),CompilerCCS.FieldMachine.input_right]
    simp only [wire,Fin.val_natAdd,dite_eq_right (by omega : ¬64+k.val<64)]
    by_cases h : i.val<12
    · simp only [dite_eq_left h,eval,addend]
      change (encode p.1 ++ encode (state p.2))[64*i.val+(64+k.val-64)]'_ = _
      refine (List.getElem_append_left (as:=encode p.1) (bs:=encode (state p.2)) (i:=64*i.val+(64+k.val-64)) (by simp only [encode,List.length_ofFn]; omega)).trans ?_
      simp only [encode,List.getElem_ofFn]
      have idx : (⟨(64*i.val+(64+k.val-64))/64,by omega⟩ : Fin 12) = ⟨i.val,h⟩ := Fin.ext (by dsimp; omega)
      rw [idx,show (64*i.val+(64+k.val-64))%64=k.val by omega]
    · simp only [dite_eq_right h,eval,addend,Fin.val_zero,Nat.zero_testBit,CompilerAig.ascii,Bool.false_eq_true,ite_false]

theorem prepare : Feasible 472581 1 src (fun p => (pairs p).flatMap encodedPair) := by
  have score : controlSize (machine program) = 472581 := by
    rw [control_size,program,List.map_flatten,List.sum_flatten,List.map_map]
    have every (i : Fin 16) : (List.ofFn (fun j => nodes (wire i j)+1)).sum = 256 := by
      have eqn : (fun j => nodes (wire i j)+1) = fun _ => 2 := by
        funext j; dsimp only [Function.comp,wire]; split <;> first | rfl | split <;> rfl
      rw [eqn,List.ofFn_const,List.sum_replicate_nat]
    simp only [List.map_ofFn,Function.comp_def,every,List.ofFn_const,List.sum_replicate_nat]
  have h := feasible program score.le src (fun _ => []) (fun p => (pairs p).flatMap encodedPair) src_len (by
    intro p
    rw [program,List.map_flatten,List.map_ofFn,pairs,List.flatMap_def,List.map_ofFn]
    apply congrArg List.flatten
    apply congrArg List.ofFn
    funext i
    dsimp only [Function.comp,encodedPair]
    rw [← CompilerCCS.FieldMachine.pack_input,List.map_ofFn]
    exact congrArg List.ofFn (funext (wire_byte p i)))
  simpa only [List.append_nil] using h

def adder : Routine := ⟨(⟨io,(),0,(CompilerCCS.FieldMachine.machine false).m⟩ :
    Program (StackId ((CompilerCCS.FieldCircuit.graph false).aig.decls.size+128)) Unit UInt8)⟩

noncomputable def addCost := controlSize adder.machine

theorem scalar : Feasible addCost 1 encodedPair (fun p => CompilerCCS.FieldMachine.packed (p.1+p.2)) := by
  refine ⟨adder,le_rfl,fun p => ⟨{ steps:=1, steps_le_m:=le_rfl, evals_in_steps:=?_ }⟩⟩
  change (CompilerCCS.FieldMachine.machine false).step (initList _ (encodedPair p)) = some (haltList _ _)
  simpa only [encodedPair,List.append_nil,CompilerCCS.FieldCircuit.value,Bool.false_eq_true,ite_false] using CompilerCCS.FieldMachine.steps false p.1 p.2 []

theorem packed_state (r : KeyFieldProgram.Lanes) :
    (List.ofFn r).flatMap CompilerCCS.FieldMachine.packed = encode r := by
  rw [List.flatMap_def,List.map_ofFn,encode]
  rw [List.ofFn_mul (m := 16) (n := 64)]
  apply congrArg List.flatten; apply congrArg List.ofFn; funext i
  apply congrArg List.ofFn; funext j
  have idx : (⟨(i.val*64+j.val)/64,by omega⟩ : Fin 16) = i := Fin.ext (by dsimp; omega)
  simp only [idx,show (i.val*64+j.val)%64=j.val by omega]

theorem additions : Feasible (addCost + 4*128 + 2*64 + 1046) (16*(1+3)+16*64+2)
    (fun p => (pairs p).flatMap encodedPair) (fun p => encode (state (sumBlock p))) := by
  have h := BlockMap.feasible scalar (w:=128) (z:=64) (n:=16)
    (by intro; simp only [encodedPair,CompilerCCS.FieldMachine.packed,List.length_append,List.length_ofFn]) (by decide)
    (by intro; apply List.length_ofFn) pairs (fun _ => List.length_ofFn)
  have out (p : Input) : (pairs p).flatMap (fun a => CompilerCCS.FieldMachine.packed (a.1+a.2)) = encode (state (sumBlock p)) := by
    rw [← packed_state,pairs,List.flatMap_def,List.flatMap_def,List.map_ofFn,List.map_ofFn]
    simp only [Function.comp_def,add_state]
  simpa only [out] using h

noncomputable def cost := 472581 + (addCost+4*128+2*64+1046) + 6 + KeyPoseidon.permutationCost + 6

set_option maxRecDepth 8192 in
theorem rate_block : Feasible cost 1186 src (fun p => encode (state (Duplex.v1.permute (sumBlock p)))) := by
  have perm : Feasible KeyPoseidon.permutationCost 91 (fun p : Input => encode (state (sumBlock p)))
      (fun p => encode (state (Duplex.v1.permute (sumBlock p)))) := by
    simpa only [Function.comp_def,state] using KeyPoseidon.duplex_feasible.reindex sumBlock
  let c := (addCost + 4*128 + 2*64 + 1046)
  have mid : Feasible (472581+c+6) (1+(16*(1+3)+16*64+2)+2) src (fun p => encode (state (sumBlock p))) :=
    prepare.thenRun additions
  exact mid.thenRun perm

end ProtogaLattice.Exec.IVC.LaneCost.KeyDigestRate
