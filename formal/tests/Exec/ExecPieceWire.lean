import ProtogaLattice.Implementation.Compression.Piecewise.Wire
import tests.Meta.AxiomAudit

/-!
# Checks for the linked create proof envelope
-/


namespace ProtogaLattice.Tests.ExecPieceWire

open ProtogaLattice.Exec.IVC.PieceWire

/-- The mocked interfaces isolate framing from the trusted nested decoders. -/
def mockCodec : Interfaces Unit Unit where
  ledgerFields := fun bs => match bs with
    | _ :: _ :: _ :: _ :: rest => some ((), rest)
    | _ => none
  innerProof := fun bs => match bs with
    | b :: rest => if b.toNat = 246 then some ((), rest) else none
    | [] => none
  skip := fun bs => match bs with
    | _ :: rest => some rest
    | [] => none
  standaloneEmpty := fun _ => true

def definite : Bytes :=
  [133, 0, 0, 0, 0, 131, 1, 246, 130, 132, 1, 2, 3, 4, 132, 5, 6, 7, 8]

def indefinite : Bytes :=
  [159, 0, 0, 0, 0, 159, 24, 1, 246, 159, 159, 1, 2, 3, 4, 255,
    132, 5, 6, 7, 8, 255, 255, 255]

def withExtras : Bytes :=
  [134, 0, 0, 0, 0, 132, 1, 246, 130, 132, 1, 2, 3, 4, 132, 5, 6, 7, 8, 246, 246]

#guard (decodeEnvelope mockCodec 17 definite).isSome
#guard (decodeEnvelope mockCodec 17 indefinite).isSome
#guard (decodeEnvelope mockCodec 17 withExtras).isSome
#guard (decodeEnvelope mockCodec 17 (definite ++ [0])).isNone
#guard (decodeEnvelope mockCodec 17 [133, 0, 0, 0, 0, 131, 2, 246, 130, 132, 1, 2, 3, 4, 132, 5, 6, 7, 8]).isNone
#guard (decodeEnvelope mockCodec 17 [133, 0, 0, 0, 0, 131, 1, 246, 130, 132, 17, 2, 3, 4, 132, 5, 6, 7, 8]).isNone
#guard (decodeEnvelope mockCodec 17 [133, 0, 0, 0, 0, 131, 1, 246, 130, 132, 1, 2, 3, 4]).isNone
#guard (readUInt [27, 0, 0, 0, 0, 0, 0, 0, 1]).map Prod.fst == some 1
#guard (readUInt [28]).isNone
#guard (readArray [156]).isNone
#guard (readMidpoints 17 [130, 132, 1, 2, 3, 4, 132, 5, 6, 7, 8]).map
  (fun x => ((x.1.1 0).val, (x.1.2 3).val, x.2.length)) == some (1, 8, 0)

#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.decodeEnvelope_version
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.decodeEnvelope_consumes
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.statementOrder
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.midpoint_carry_or_collision
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.Checked.interleavingShape
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.Checked.links
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.Envelope.noStandaloneProofs
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.VerifiedBytes.links
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.VerifiedBytes.noStandalone
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.VerifiedBytes.version
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.VerifiedBytes.consumes
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.VerifiedBytes.validated
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.VerifiedBytes.carryLinks
#audit_axioms ProtogaLattice.Exec.IVC.PieceWire.VerifiedBytes.midpointsCanonical

end ProtogaLattice.Tests.ExecPieceWire
