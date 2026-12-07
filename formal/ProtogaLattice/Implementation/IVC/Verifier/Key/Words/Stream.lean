import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.ParameterDigest
import ProtogaLattice.Proofs.Compiler.Field.Codec
import ProtogaLattice.Implementation.Machines.Bytecode.BytePrefixMap

/-!
# Transcoding comma-delimited field words into the canonical DR-011 preimage
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyWordStream

open Turing Protocols.IVC BytePipeline CompilerModel CompilerCCS ByteTime

def bits (xs : List F) := CompilerModel.bits (xs.map Fin.val)

def packed (xs : List F) := xs.flatMap FieldMachine.packed

def record := PrefixMap.program (FieldCodec.program true) 64

theorem pack_words : Timed (controlSize record.tm) (fun xs => 261*xs.length+2) bits packed := by
  refine ⟨⟨record⟩,le_rfl,fun xs => ?_⟩
  have h := PrefixMap.time (FieldCodec.program true) 64 195 (fun x : F => MatrixReader.word x.val) FieldMachine.packed
    (fun _ => by simp [MatrixReader.word]) (fun _ => List.length_ofFn) FieldCodec.pack_time xs
  have len : (xs.flatMap FieldMachine.packed).length = xs.length*64 :=
    SeededKeyMatrix.uniform_length _ _ 64 fun _ => List.length_ofFn
  rw [len,show xs.length*(195+2)+xs.length*64+2=261*xs.length+2 by omega] at h
  have srcEq : bits xs = xs.flatMap (fun x => MatrixReader.word x.val) := by
    simp only [bits,CompilerModel.bits,List.flatMap_map,MatrixReader.word,CellReader.digits]
  let out (input : List UInt8) := Nonempty (TM2OutputsInTime record.tm input (some (packed xs)) (261*xs.length+2))
  change out (bits xs)
  exact Eq.mpr (congrArg out srcEq) h

def byteProgram : List (ByteProgram.Expr 8) := [KeyDigestOutput.pack id]

theorem one_byte : Feasible (controlSize (ByteProgram.machine byteProgram)) 1 KeyDigestWire.bits (fun b => [b]) := by
  have h := ByteProgram.feasible byteProgram le_rfl KeyDigestWire.bits (fun _ => []) (fun b => [b])
    (fun _ => List.length_ofFn) (fun b => by
      simp only [byteProgram,List.map_cons,List.map_nil,List.cons.injEq,and_true]
      apply KeyDigestOutput.pack_eval
      intro i; simp only [ByteProgram.registers,KeyDigestWire.bits,id_eq,List.getElem_ofFn])
  simpa only [List.append_nil] using h

noncomputable def byteCost := controlSize (ByteProgram.machine byteProgram) + 4*8+2+1046

theorem pack_bytes : Timed byteCost (fun xs => 5*xs.length+2) (fun xs => xs.flatMap KeyDigestWire.bits) id := by
  obtain ⟨a,bound,run⟩ := one_byte
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨⟨BlockMap.program a.program 8 1⟩,?_,fun xs => ?_⟩
  · rw [show (⟨BlockMap.program a.program 8 1⟩ : Routine).machine=(BlockMap.program a.program 8 1).tm by rfl,BlockMap.control]
    change controlSize a.program.tm ≤ _ at bound
    unfold byteCost; omega
  have h := BlockMap.map_time a.program 8 1 1 KeyDigestWire.bits (fun b => [b])
    (fun _ => List.length_ofFn) (fun _ => rfl) (by decide) run xs
  have same : xs.flatMap (fun b => [b]) = xs := by simp
  rw [show xs.length*(1+3)+(xs.flatMap (fun b => [b])).length+2=5*xs.length+2 by rw [same]; omega] at h
  change Nonempty (TM2OutputsInTime (BlockMap.program a.program 8 1).tm (xs.flatMap KeyDigestWire.bits) (some xs) (5*xs.length+2))
  let out (ys : List UInt8) := Nonempty (TM2OutputsInTime (BlockMap.program a.program 8 1).tm (xs.flatMap KeyDigestWire.bits) (some ys) (5*xs.length+2))
  exact Eq.mp (congrArg out same) h

noncomputable def control := controlSize record.tm + byteCost + 6

theorem raw : Timed control (fun xs => 301*xs.length+6) bits Duplex.bytesOfElems := by
  obtain ⟨a,bound,run⟩ := pack_bytes
  have second : Timed byteCost (fun xs : List F => 40*xs.length+2) packed Duplex.bytesOfElems := by
    refine ⟨a,bound,fun xs => ?_⟩
    have h := run (Duplex.bytesOfElems xs)
    change Nonempty (TM2OutputsInTime a.machine ((Duplex.bytesOfElems xs).flatMap KeyDigestWire.bits) (some (Duplex.bytesOfElems xs)) (5*(Duplex.bytesOfElems xs).length+2)) at h
    let result (input : List UInt8) := Nonempty (TM2OutputsInTime a.machine input (some (Duplex.bytesOfElems xs)) (5*(Duplex.bytesOfElems xs).length+2))
    have k := Eq.mp (congrArg result (KeyDigestWords.unpack xs)) h
    change Nonempty (TM2OutputsInTime a.machine (packed xs) (some (Duplex.bytesOfElems xs)) (5*(Duplex.bytesOfElems xs).length+2)) at k
    have size : (Duplex.bytesOfElems xs).length=xs.length*8 :=
      SeededKeyMatrix.uniform_length _ _ 8 fun _ => length_wordBytes ..
    rw [size,show 5*(xs.length*8)+2=40*xs.length+2 by omega] at k
    exact k
  apply Timed.enlarge (pack_words.thenRun second)
  intro xs; omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyWordStream
