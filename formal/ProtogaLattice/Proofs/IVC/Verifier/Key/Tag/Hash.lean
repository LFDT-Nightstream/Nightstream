import ProtogaLattice.Implementation.IVC.Verifier.Key.Tag.Frames
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockFold

/-!
# SHAKE256 of the DR-011 tag frames from the two encoded word counts
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyTagHash

open Protocols.IVC BytePipeline ByteProgram KeyTagKeccak

def zero : St := ⟨Array.replicate 25 0,Array.size_replicate⟩

def chunks (s : KeyInput) : List Chunk := [(0,KeyTagFrames.array s),(136,KeyTagFrames.array s)]

theorem zero_bytes : state zero = List.replicate 200 0 := by
  rw [state,← KeccakMachine.stateBytes]
  have all (i : Fin 200) : KeccakMachine.stateReg zero.val i = 0 := by
    simp only [zero,KeccakMachine.stateReg,KeccakMachine.laneByte,getElem!_pos (Array.replicate 25 (0:UInt64)) (i.val/8)
      (by rw [Array.size_replicate]; omega),Array.getElem_replicate,UInt64.zero_shiftRight]; rfl
  rw [funext all,List.ofFn_const]

theorem chunk_bytes (s : KeyInput) : (chunks s).flatMap bytes = (KeyTagFrames.array s).toList := by
  let a := KeyTagFrames.array s
  have whole : (List.ofFn fun i : Fin 272 => a[i.val]!) = a.toList := by
    apply List.ext_getElem
    · simp only [List.length_ofFn,Array.length_toList,KeyTagFrames.array_size,a]
    · intro j _ hj; rw [List.getElem_ofFn,Array.getElem_toList,getElem!_pos a j (by simpa using hj)]
  rw [← whole]
  rw [List.ofFn_add (m:=136) (n:=136)]
  simp only [chunks,List.flatMap_cons,List.flatMap_nil,List.append_nil,bytes,Fin.val_castLE,
    Fin.val_natAdd,a]
  apply congrArg₂ List.append
  · apply congrArg List.ofFn; funext j; simp only [byte,Nat.zero_add]
  · rfl

def last (s : KeyInput) := (chunks s).foldl step zero

theorem shake (s : KeyInput) : shake256 (KeyTagFrames.raw s) 16 = (state (last s)).take 16 := by
  change Keccak.shake 136 (KeyTagFrames.raw s) 16 = _
  rw [Keccak.shake,KeyTagFrames.raw_len]
  change (Keccak.squeeze 136 1 ((List.range ((KeyTagFrames.array s).size/136)).foldl _ _)).take 16 = _
  rw [KeyTagFrames.array_size]
  have eqn (a : Array UInt64) : (Keccak.rateBytes 136 a ++ []).take 16 = (Keccak.rateBytes 200 a).take 16 := by
    simp only [List.append_nil,Keccak.rateBytes,← List.map_take,List.take_range]; rfl
  simp only [show List.range (272/136) = [0,1] by rfl,List.foldl_cons,List.foldl_nil,Keccak.squeeze,Nat.zero_mul,Nat.one_mul,eqn]
  change (Keccak.rateBytes 200 (Keccak.absorbBlock 136 (Keccak.absorbBlock 136 (Array.replicate 25 0) (KeyTagFrames.array s) 0) (KeyTagFrames.array s) 136)).take 16 = _
  simp only [state,last,chunks,List.foldl_cons,List.foldl_nil,step,zero]

theorem tag (s : KeyInput) : KeyDigestInput.tag s =
    let h := shake256 (KeyTagFrames.raw s) 16
    (Fin.ofNat Params.v1Modulus (wordValue (h.take 8)), Fin.ofNat Params.v1Modulus (wordValue (h.drop 8))) := by
  exact congrArg (fun bs => let h := shake256 bs 16; (Fin.ofNat Params.v1Modulus (wordValue (h.take 8)), Fin.ofNat Params.v1Modulus (wordValue (h.drop 8)))) (KeyTagFrames.frame_list s)

theorem hash : Feasible 2920080 66 KeyTagFrames.src (fun s => state (last s)) := by
  have run := BlockFold.feasible bytes state step block (w:=136) (z:=200) (n:=2)
    (fun _ => List.length_ofFn) (by decide) (fun _ => KeySponge.rate_len ..) (fun _ => zero) chunks (fun _ => rfl)
  have h : Feasible (2910995 +4*136+8*200+1042) (2*(28+2)+3)
      (fun s => List.replicate 200 0 ++ (KeyTagFrames.array s).toList) (fun s => state (last s)) := by
    simpa only [zero_bytes,chunk_bytes,last] using run
  exact KeyTagFrames.prepare.thenRun h

def extract := window 200 0 16 (by decide)

theorem cost : controlSize (machine extract) = 53005 := by rw [control_size,extract,window_nodes]

theorem output : Feasible 53005 1 (fun s => state (last s)) (fun s => shake256 (KeyTagFrames.raw s) 16) := by
  have length (s : KeyInput) : (state (last s)).length=200 := KeySponge.rate_len ..
  have h := feasible extract cost.le (fun s => state (last s)) (fun _ => []) (fun s => shake256 (KeyTagFrames.raw s) 16)
    length (by intro s; rw [extract,window_bytes,List.drop_zero,registers_bytes,shake])
  simpa only [List.append_nil] using h

theorem tag_hash : computesWithin 2973091 KeyTagFrames.src (fun s => shake256 (KeyTagFrames.raw s) 16) (fun _ => 69) :=
  realizes (hash.thenRun output)

end ProtogaLattice.Exec.IVC.LaneCost.KeyTagHash
