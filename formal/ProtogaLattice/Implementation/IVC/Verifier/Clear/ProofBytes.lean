import ProtogaLattice.Implementation.IVC.Scheme.Update.Encoding.AccumulatorBytes
import ProtogaLattice.Proofs.IVC.Scheme.Update.Size

/-!
# Reading the prior clear proof in the ordinary v1 update request
-/

namespace ProtogaLattice.Exec.IVC.ClearProofCodec

open LaneAccCodec Protocols.IVC

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]

def accumulator (hq : q ≤ 2^64) :
    Fixed (Acc (q:=q) (r:=r) (N:=N) (κ:=κ) (ℓ₀:=ℓ₀) (ℓ₁:=ℓ₁) (s:=s) (ℓ₂:=ℓ₂) (t:=t)) :=
  ⟨_,laneAccBytes,parse hq,LaneCost.accumulator_size,LaneAccCodec.canonical hq⟩

def coefficient (hq : q ≤ 2^64) : Fixed (Fin q) :=
  ⟨8,fun x => wordBytes 8 x.val,decodeCoeff q,fun x => length_wordBytes 8 x.val,decodeCoeff_eq_some hq⟩

def proofFields (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) :=
  let acc := accumulator (κ:=κ) (ℓ₀:=ℓ₀) (ℓ₁:=ℓ₁) (s:=s) (ℓ₂:=ℓ₂) (t:=t) (N:=N) (r:=r) hq
  let R := ringWord (N:=N) hq
  let cut := mergedKh X.b X.dk.cs.degree
  let msg : Fixed (StackProof q r N ℓ₀ ℓ₁ cut cut (s+2) t) :=
    ⟨_,encodeStackProof,decodeStackProof N ℓ₀ ℓ₁ cut cut (s+2) t,length_encodeStackProof,decodeStackProof_eq_some_iff hq⟩
  acc.pair <| (R.vector κ).pair <| ((coefficient hq).vector (X.dk.cs.w + X.dk.cs.w)).pair <|
    msg.pair (R.vector (2^ℓ₁))

def read (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (bs : List UInt8) :
    Option (FinalProof X.types X.types.RunningWitness) :=
  ((proofFields X hq).decode bs).map fun (running,cm,words,pi,decider) =>
    ⟨running,(cm,words),pi,decider⟩

theorem canonical (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (bs : List UInt8)
    (p : FinalProof X.types X.types.RunningWitness) : read X hq bs = some p ↔ X.clearProofBytes p = bs := by
  let f := proofFields X hq
  let a := (p.running,p.fresh.1,p.fresh.2,p.proof,p.decider)
  have enc : f.encode a = X.clearProofBytes p := by
    simp only [f,a,proofFields,accumulator,ringWord,coefficient,Fixed.pair,Fixed.vector,
      LaneIVC.clearProofBytes,RqC.encodeVec,List.append_assoc]
  rw [← enc,← f.canonical bs a]
  unfold read
  change Option.map _ (f.decode bs) = _ ↔ _
  cases h : f.decode bs with
  | none => simp
  | some row =>
    rcases row with ⟨running,cm,words,pi,decider⟩
    rcases p with ⟨x,⟨c,w⟩,v,d⟩
    simp [a,and_assoc]

def tagged (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) :
    List UInt8 → Option (Option (FinalProof X.types X.types.RunningWitness))
  | [] => none
  | tag :: rest =>
    if tag = 0 then if rest.isEmpty then some none else none
    else if tag = 1 then (read X hq rest).map some else none

theorem tagged_canonical (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64)
    (bs : List UInt8) (p : Option (FinalProof X.types X.types.RunningWitness)) :
    tagged X hq bs = some p ↔ CompilerModel.optionalBytes X.clearProofBytes p = bs := by
  cases bs with
  | nil => cases p <;> simp [tagged,CompilerModel.optionalBytes]
  | cons tag tail =>
    by_cases zero : tag = 0
    · subst tag; cases tail <;> cases p <;> simp [tagged,CompilerModel.optionalBytes]
    · by_cases one : tag = 1
      · subst tag
        cases p with
        | none => simp [tagged,CompilerModel.optionalBytes,Option.map_eq_some_iff]
        | some proof =>
          simp [tagged,CompilerModel.optionalBytes,Option.map_eq_some_iff]
          exact canonical X hq tail proof
      · cases p <;> simp [tagged,CompilerModel.optionalBytes,zero,one,Ne.symm zero,Ne.symm one]

theorem update (c : CompilerModel.Configuration) (bs : List UInt8)
    (p : Option (FinalProof c.lane.types c.lane.types.RunningWitness)) :
    tagged c.lane (by decide) bs = some p ↔ CompilerModel.optionalBytes c.lane.clearProofBytes p = bs :=
  tagged_canonical c.lane (by decide) bs p

end ProtogaLattice.Exec.IVC.ClearProofCodec
