import ProtogaLattice.Implementation.Compression.Piecewise.Inner
import tests.Meta.AxiomAudit

/-!
# Checks for the linked create's inner CBOR fields
-/

namespace ProtogaLattice.Tests.ExecPieceInner

open ProtogaLattice.Exec.IVC.PieceWire ProtogaLattice.Exec.IVC.PieceInner

def skipNone : Skip := fun _ => none

def header (i : UInt8) : Bytes := [132, i, 132, 0, 0, 0, 0, 0, 2]
def run : Bytes := [134, 2, 132, 1, 2, 3, 4, 132, 5, 6, 7, 8, 128, 9, 132, 10, 11, 12, 13]
def indefRun : Bytes := [159, 24, 2, 159, 1, 2, 3, 4, 255, 132, 5, 6, 7, 8, 159, 255, 9, 159, 10, 11, 12, 13, 255, 255]
def inner : Bytes := [133, 130] ++ header 0 ++ header 1 ++ [128, 131] ++ run ++ run ++ run ++ [64, 128]
def midpoint : Bytes := [130, 132, 1, 2, 3, 4, 132, 5, 6, 7, 8]
def ledger : Decoder Unit := fun bs => match bs with
  | _ :: _ :: _ :: _ :: rest => some ((), rest)
  | _ => none

def envelope : Bytes := [133, 0, 0, 0, 0, 131, 2] ++ inner ++ midpoint

#guard (readClaim 17 skipNone indefRun).isSome
#guard (readInner 17 skipNone inner).isSome
#guard (readInner 17 skipNone inner).map (fun x => (x.1.headers.length, x.1.runs.length, x.1.joint.length, x.2.length)) == some (2, 3, 0, 0)
#guard (readClaim 17 skipNone run).map (fun x => (x.1.steps.toNat, (x.1.z0 0).val, (x.1.zn 3).val, x.1.finalTs.val, (x.1.finalRoot 3).val)) == some (2, 1, 8, 9, 13)
#guard (decodeEnvelope (codec 17 ledger skipNone) 17 envelope).isSome
#guard (decodeEnvelope (codec 17 ledger skipNone) 17 (envelope ++ [0])).isNone
#guard (readInner 17 skipNone ([133, 129] ++ header 0 ++ [128, 131] ++ run ++ run ++ run ++ [64, 128])).isNone
#guard (readInner 17 skipNone ([133, 130] ++ header 0 ++ header 1 ++ [128, 130] ++ run ++ run ++ [64, 128])).isNone
#guard (readClaim 17 skipNone [134, 2, 132, 17, 2, 3, 4, 132, 5, 6, 7, 8, 128, 9, 132, 10, 11, 12, 13]).isNone
#guard (readClaim 17 skipNone [134, 2, 132, 1, 2, 3, 4, 132, 5, 6, 7, 8, 128, 17, 132, 10, 11, 12, 13]).isNone
#guard (readClaim 17 skipNone [134, 2, 132, 1, 2, 3, 4, 132, 5, 6, 7, 8, 128, 9, 131, 10, 11, 12]).isNone
#guard (readU32 [27, 0, 0, 0, 1, 0, 0, 0, 0]).isNone
#guard (readByteString [95, 255]).isNone

#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.readN_reads
#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.readIndef_reads
#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.readVec_reads
#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.accepted_claim_bytes
#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.accepted_header_bytes
#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.readHeader_fields
#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.readClaim_fields
#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.readInnerRaw_fields
#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.readInner_fields
#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.accepted_inner_and_statements
#audit_axioms ProtogaLattice.Exec.IVC.PieceInner.accepted_public_fields

end ProtogaLattice.Tests.ExecPieceInner
