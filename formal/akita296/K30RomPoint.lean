import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game
import ProtogaLattice.Implementation.Folding.Lane.Computation.GammaFork
import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Change.Rom.Point

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)

abbrev Round := Fin (mergedKh (a.lane seed).b (a.lane seed).dk.cs.degree) → Fq2 Params.v1Modulus 2

def round (proof : (a.lane seed).types.Proof) : Round a seed := proof.lo 0

variable (k : ℕ) (running : (a.lane seed).types.Running) (fresh : (a.lane seed).types.Fresh)

def challenge (msg : Round a seed) : Fq2 Params.v1Modulus 2 :=
  let X := a.lane seed
  let st : LaneStatement Params.v1Modulus 2 64 17 6 19 4 3 1 X.dk.cs.w :=
    ⟨Duplex.bytesOfElems (List.ofFn X.ppElems), k, running, fresh.1, fresh.2⟩
  let H := X.xof.toFS.oracle
  let tr := ((LaneGammaFork.before X.xof st).squeeze H "sum/gamma" kindE 1 16).2
  sampleE Params.v1Modulus 2 ((tr.absorb "sum/round" (encodeRound msg)).squeeze H "sum/r" kindE 1 16).1

theorem verified (proof : (a.lane seed).types.Proof) (acc : (a.lane seed).types.Running)
    (ok : (a.scheme seed).verify (a.scheme seed).key k running fresh proof = some acc) :
    acc.r 0 = challenge a seed k running fresh (round a seed proof) := by
  have out := (((a.lane seed).scheme_verify_eq_some_iff_holds (by decide)
    (a.scheme seed).key k running fresh proof acc).mp ok).2.2
  rw [out]
  rfl

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Point.Round
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Point.round
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Point.challenge
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Point.verified

end ProtogaLattice.Akita.K30.Change.Rom.Point
