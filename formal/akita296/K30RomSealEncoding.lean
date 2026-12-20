import K30RomSealProfile

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding

open NightstreamFPrime.Spec.Compression.Akita
open Exec Exec.IVC.AdaptiveFoldGame
attribute [local instance] Circuit.fact_nonSquare_v1

def payload (d n : ℕ) : Option ChainShape → ℕ
  | none => d * n
  | some x => x.secondRank * x.secondDegree

def commitment (s : Shape) := payload s.outerDegree (s.slices * s.outerRank) s.chain

def packed {s : Shape} (o : OpeningShape s) :=
  2 * (Nat.log 2 o.stride + Nat.log 2 o.carrierDegree + Nat.log 2 s.blockLength + Nat.clog 2 s.blocks + 1)

def tensor (s : Shape) :=
  2 * (Nat.log 2 (s.innerDegree / 2) + Nat.log 2 s.blockLength + Nat.clog 2 s.blocks + 1)

def batchWords {g : Type} (b : Batch g) := payload b.openDegree b.openRank b.chain

open K30V29W29

def foldWords (i : Fin 5) :=
  let l := Readers.level .v29w29 i
  commitment l.shape + payload l.opening.openDegree l.opening.openRank l.opening.chain +
    if Readers.traceFrom .v29w29 ≤ i.val + 2 then tensor l.shape + 2 else packed l.opening

def openingWords :=
  ((List.finRange 3).map fun g => commitment (root.shape g)).sum + batchWords root +
  ((List.finRange 3).map fun g => packed (root.opening g)).sum + 2 * 3 +
  commitment (level₁.shape 1) + batchWords level₁ +
  ((List.finRange 2).map fun g => packed (level₁.opening g)).sum + 2 * 2 +
  ((List.finRange 5).map foldWords).sum +
  terminal.blocks * terminal.innerRank * terminal.innerDegree + tensor terminal + 2 +
  terminal.blocks * terminal.innerDegree +
  terminal.blockLength * terminal.sourceDigits * terminal.innerDegree

theorem opening_size : openingWords = 20834 := by decide

def headerBytes (a : Application) (seed : List UInt8) :=
  let X := a.lane seed
  32 + (17 * 64 + 2 * X.dk.cs.w) * 8 + mergedKh X.b X.dk.cs.degree * 16 + 64

def overhead (a : Application) (seed : List UInt8) :=
  5 + 4 + 4 * headerBytes a seed + (4 * 64 + 29 * 4 + 6 + 25 * 3 + 1) * 16 +
    4 + openingWords * 8 + 569 * (3 * (8 * 16 + 4) + 4)

theorem envelope_size (a : Application) (seed : List UInt8) :
    headerBytes a seed = 8992 ∧ overhead a seed = 437517 := by
  have width : (a.lane seed).dk.cs.w = 4 := rfl
  have count : mergedKh (a.lane seed).b (a.lane seed).dk.cs.degree = 8 := rfl
  simp only [overhead, opening_size, headerBytes, width, count]
  decide

end ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.payload
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.commitment
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.packed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.tensor
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.batchWords
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.foldWords
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.openingWords
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.opening_size
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.headerBytes
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.overhead
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Encoding.envelope_size
