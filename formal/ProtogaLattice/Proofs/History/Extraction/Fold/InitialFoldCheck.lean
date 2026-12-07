import ProtogaLattice.Proofs.History.Extraction.Adaptive.ChildStage
import ProtogaLattice.Implementation.Folding.Lane.Verifier.Compact.Verifier

/-! # The fold verifier at the start of reverse history extraction
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.InitialFoldCheck

open Protocols.IVC LaneCost Circuit LaneAccCodec PhysicalBitProgram
open FoldProjectionMachine (frame)
attribute [local instance] fact_nonSquare_v1

abbrev Proof (s : KeyInput) := FinalProof s.lane.types s.lane.types.RunningWitness
abbrev Header := VerifierCompact.Acc × VerifierCompact.Fresh × VerifierCompact.State ×
  StackProof Params.v1Modulus 2 64 6 19 8 8 6 1

def codec : Fixed Header :=
  let msg : Fixed (StackProof Params.v1Modulus 2 64 6 19 8 8 6 1) :=
    ⟨_,encodeStackProof,decodeStackProof 64 6 19 8 8 6 1,length_encodeStackProof,
      decodeStackProof_eq_some_iff (by decide)⟩
  (ClearProofCodec.accumulator (by decide)).pair <| ((ringWord (by decide)).vector 17).pair <|
    ((ClearProofCodec.coefficient (by decide)).vector 8).pair msg

def header (s : KeyInput) (p : Proof s) : Header := (p.running,p.fresh.1,p.fresh.2,p.proof)

theorem clear_bytes (s : KeyInput) (p : Proof s) :
    s.lane.clearProofBytes p = codec.encode (header s p) ++ RqC.encodeVec p.decider := by
  simp only [LaneIVC.clearProofBytes,codec,header,Fixed.pair,Fixed.vector,ClearProofCodec.accumulator,
    ringWord,ClearProofCodec.coefficient,RqC.encodeVec,List.append_assoc]
  rfl

def headerBits := (1+codec.width)*8

theorem header_prefix (s : KeyInput) (p : Option (Proof s)) :
    (seedBits (CompilerModel.optionalBytes s.lane.clearProofBytes p)).take headerBits =
      seedBits (CompilerModel.optionalBytes codec.encode (p.map (header s))) := by
  cases p with
  | none => exact List.take_of_length_le (by change (seedBits [0]).length ≤ _; rw [seedBits_length]; change 1*8 ≤ (1+codec.width)*8; omega)
  | some p =>
    let xs := (1 : UInt8) :: codec.encode (header s p)
    have width : (seedBits xs).length = headerBits := by
      rw [seedBits_length,List.length_cons,codec.size]; simp [headerBits,Nat.add_comm]
    change (seedBits (1 :: s.lane.clearProofBytes p)).take headerBits = seedBits xs
    rw [clear_bytes]
    change (seedBits (xs ++ RqC.encodeVec p.decider)).take headerBits = _
    rw [← width]; simp only [seedBits,List.flatMap_append,List.take_left]

def checked (digest : List UInt8) (steps : ℕ) (h : Header) : Option VerifierCompact.Acc :=
  (laneFsVerify VerifierCompact.hash VerifierCompact.cs 2 64 VerifierCompact.idx VerifierCompact.selectors
    ⟨digest,steps-1,h.1,h.2.1,h.2.2.1⟩ (encodeStackProof h.2.2.2)).map Prod.fst

theorem verified (s : KeyInput) (steps : ℕ) (p : Proof s) :
    checked s.lane.pp steps (header s p) =
      s.lane.scheme.verify s.lane.scheme.key (steps-1) p.running p.fresh p.proof := by
  rw [show s.lane.scheme.key = s.lane.ppElems from rfl,s.lane.scheme_verify]
  exact congrArg (Option.map Prod.fst) (VerifierCompact.check_fold s
    ⟨s.lane.pp,steps-1,p.running,p.fresh.1,p.fresh.2⟩ (encodeStackProof p.proof)).symm

def verdict (steps : ℕ) : Option VerifierCompact.Acc → List Bool
  | none => [false]
  | some u => true :: frame (seedBits (laneAccBytes u)) (CanonicalStageWire.nat.encode (steps-1))

def packet (counter digest body : List Bool) := frame counter (frame digest body)

def evaluate (bs : List Bool) : List Bool := ((do
  let n ← CanonicalStageWire.nat.decode (Split.fst bs)
  let pp ← readOctets (Split.fst (Split.snd bs))
  let (1 :: body) ← readOctets (Split.snd (Split.snd bs)) | none
  let h ← codec.decode body
  return verdict n (checked pp n h)) : Option (List Bool)).getD [false]

theorem evaluate_packet (pp : List UInt8) (n : ℕ) (h : Option Header) :
    evaluate (packet (CanonicalStageWire.nat.encode n) (seedBits pp)
      (seedBits (CompilerModel.optionalBytes codec.encode h))) = verdict n (h.bind (checked pp n)) := by
  cases h <;> simp [evaluate,packet,Split.fst_frame,Split.snd_frame,readOctets_seedBits,
    (CanonicalStageWire.nat.canonical _ n).mpr rfl,CompilerModel.optionalBytes,
    (codec.canonical _ _).mpr rfl,verdict]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.InitialFoldCheck
