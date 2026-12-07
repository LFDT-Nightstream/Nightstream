import ProtogaLattice.Implementation.Machines.Security.StateHash.Machine
import ProtogaLattice.Proofs.Security.StateHash.Framing.Projection
import ProtogaLattice.Implementation.Machines.Bytecode.AfterBytePrefix

/-!
# DR-008 state binding on the canonical DR-018 field record
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.StateRecordHash

open Protocols.IVC BytePipeline AdaptiveFoldGame FramedStateHash Circuit
attribute [local instance] fact_nonSquare_v1

def headWords (d : Data) :=
  List.ofFn d.1 ++ [d.2.1] ++ List.ofFn d.2.2.1 ++ List.ofFn d.2.2.2.1

def head (d : Data) := Duplex.bytesOfElems (headWords d)

theorem head_size (d : Data) : (head d).length = 104 := by
  simp only [head,headWords,length_bytesOfElems,List.length_append,List.length_ofFn,List.length_singleton]

theorem record (d : Data) : fields.encode d = head d ++ laneAccBytes d.2.2.2.2 := by
  simp only [head,headWords,FramedStateHash.fields,LaneAccCodec.Fixed.pair,
    LaneAccCodec.Fixed.vector,ClearProofCodec.coefficient,ClearProofCodec.accumulator,Duplex.bytesOfElems,
    encodeFn,List.flatMap_def,List.append_assoc]
  rfl

theorem record_words (d : Data) : Duplex.bytesOfElems (words d) =
    head d ++ Duplex.bytesOfElems (laneAccDigest 2 Params.v1.words d.2.2.2.2) :=
  bytesOfElems_append ..

theorem message : Feasible (StateHashMachine.hashControl+4*104+520) 338600 fields.encode (fun d => Duplex.bytesOfElems (words d)) := by
  have h : Feasible StateHashMachine.hashControl 338598 (fun d : Data => laneAccBytes d.2.2.2.2)
      (fun d => Duplex.bytesOfElems (laneAccDigest 2 Params.v1.words d.2.2.2.2)) := by
    obtain ⟨p,bound,exec⟩ := StateHashMachine.accumulator
    exact ⟨p,bound,fun d => exec d.2.2.2.2⟩
  have lifted := AfterBytePrefix.feasible h head head_size
  simp only [← record,← record_words] at lifted
  exact lifted

theorem digest : Feasible (StateHashMachine.hashControl+4*104+520+StateHashMachine.hashControl+6) 342724 fields.encode
    (fun d => Duplex.bytesOfElems (Duplex.hash Duplex.v1 HashDomain.state.tag (words d) 4)) := by
  have len (d : Data) : (words d).length = HashDomain.state.words := by
    simp only [words,List.length_append,List.length_ofFn,List.length_singleton,laneAccDigest,length_hash]
    rfl
  obtain ⟨p,bound,exec⟩ := StateHashMachine.run .state
  have h : Feasible StateHashMachine.hashControl 4122 (fun d => Duplex.bytesOfElems (words d))
      (fun d => Duplex.bytesOfElems (Duplex.hash Duplex.v1 HashDomain.state.tag (words d) 4)) := by
    refine ⟨p,bound,fun d => ?_⟩
    have output := exec (StateHashIdeal.atWidth _ (words d) (len d))
    simp only [StateHashMachine.raw,StateHashIdeal.atWidth_list] at output
    exact output
  rw [show 342724 = 338600+4122+2 by decide]
  exact @Feasible.thenRun Data (StateHashMachine.hashControl+4*104+520) StateHashMachine.hashControl
    338600 4122 fields.encode (fun d => Duplex.bytesOfElems (words d))
    (fun d => Duplex.bytesOfElems (Duplex.hash Duplex.v1 HashDomain.state.tag (words d) 4)) message h

theorem scheme_words (a : Application) (seed : List UInt8) (x : HashInput (a.lane seed).types) :
    List.ofFn ((a.lane seed).scheme.hash x) =
      Duplex.hash Duplex.v1 HashDomain.state.tag (words (parts x).2) 4 := by
  let X := a.lane seed
  have sponge : X.sponge = Duplex.v1 := rfl
  have tag : X.stateTag = HashDomain.state.tag := rfl
  have width : X.dk.cs.w = 4 := rfl
  simp only [LaneIVC.scheme,LaneIVC.schemeWithEquality,words_parts]
  change List.ofFn (fun j : Fin X.dk.cs.w => (Duplex.hash X.sponge X.stateTag (X.stateElems x) X.dk.cs.w).getD j.val 0) =
    Duplex.hash Duplex.v1 HashDomain.state.tag (X.stateElems x) 4
  rw [sponge,tag]
  generalize X.dk.cs.w = n at width ⊢
  subst n
  apply List.ext_getElem
  · rw [List.length_ofFn,length_hash]
  · intro i _ hi
    simp only [List.getElem_ofFn,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,Option.getD_some]

theorem scheme (a : Application) (seed : List UInt8) :
    Feasible (StateHashMachine.hashControl+4*104+520+StateHashMachine.hashControl+6) 342724
      (fun x : HashInput (a.lane seed).types => fields.encode (parts x).2)
      (fun x => Duplex.bytesOfElems (List.ofFn ((a.lane seed).scheme.hash x))) := by
  obtain ⟨p,bound,exec⟩ := digest
  refine ⟨p,bound,fun x => ?_⟩
  dsimp only
  rw [scheme_words]
  exact exec (parts x).2

end ProtogaLattice.Exec.IVC.LaneCost.StateRecordHash
