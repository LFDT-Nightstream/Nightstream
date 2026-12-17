import ProtogaLattice.Implementation.Compression.Piecewise.Metadata
import tests.Meta.AxiomAudit
import tests.Exec.ExecPieceInner

/-!
# Canonical create metadata decoder checks
-/

namespace ProtogaLattice.Tests.ExecPieceMetadata

open ProtogaLattice.Exec.IVC.PieceWire ProtogaLattice.Exec.IVC.PieceInner ProtogaLattice.Exec.IVC.PieceMetadata

def zeroContract : Bytes := [152, 32] ++ List.replicate 32 0

def metadataBytes : Bytes := zeroContract ++ [102, 99, 114, 101, 97, 116, 101, 132, 0, 0, 0, 0, 128]

#guard (readMetadata metadataBytes).map (fun x => (x.1.contract.length, x.1.arguments.length, x.1.outputs.length, x.2.length)) == some (32, 4, 0, 0)
#guard (readCreate [120, 6, 99, 114, 101, 97, 116, 101, 9]) == some ((), [9])
#guard (readCreate [102, 100, 114, 101, 97, 116, 101]).isNone
#guard (readCreate [127, 102, 99, 114, 101, 97, 116, 101, 255]).isNone
#guard (readMetadata ([152, 31] ++ List.replicate 31 0 ++ [102, 99, 114, 101, 97, 116, 101, 132, 0, 0, 0, 0, 128])).isNone
#guard (readOutput [130, 1, 129, 136, 0, 0, 0, 0, 0, 0, 0, 0]).map
  (fun x => (x.1.utxo.toNat, x.1.methods.map List.length, x.2.length)) == some (1, [8], 0)
#guard (readOutput [159, 1, 159, 159, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255]).isNone
#guard (readOutput [152, 2, 1, 159, 159, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255]).isSome
#guard (readOutput [130, 1, 129, 135, 0, 0, 0, 0, 0, 0, 0]).isNone

private def skipZero : Skip := fun bs => match bs with
  | b :: rest => if b.toNat = 0 then some rest else none
  | [] => none

private def expectedZero : Metadata := ⟨List.replicate 32 0, [0, 0, 0, 0], []⟩
private def noSkip : Skip := fun _ => none
private def inner := ProtogaLattice.Tests.ExecPieceInner.inner
private def midpoint := ProtogaLattice.Tests.ExecPieceInner.midpoint
private def extraEnvelope : Bytes := [134] ++ metadataBytes ++ [131, 2] ++ inner ++ midpoint ++ [0]
private def indefiniteEnvelope : Bytes := [159] ++ metadataBytes ++ [159, 2] ++ inner ++ midpoint ++ [255, 255]

#guard (decodeExpected 17 skipZero expectedZero extraEnvelope).isSome
#guard (decodeExpected 17 noSkip expectedZero extraEnvelope).isNone
#guard (decodeExpected 17 noSkip expectedZero indefiniteEnvelope).isSome
#guard (decodeExpected 17 noSkip ⟨List.replicate 32 0, [1, 0, 0, 0], []⟩ indefiniteEnvelope).isNone

#audit_axioms ProtogaLattice.Exec.IVC.PieceMetadata.readOutput_fields
#audit_axioms ProtogaLattice.Exec.IVC.PieceMetadata.readOutput_method_widths
#audit_axioms ProtogaLattice.Exec.IVC.PieceMetadata.readMetadata_fields
#audit_axioms ProtogaLattice.Exec.IVC.PieceMetadata.expected_consumes
#audit_axioms ProtogaLattice.Exec.IVC.PieceMetadata.expected_widths
#audit_axioms ProtogaLattice.Exec.IVC.PieceMetadata.verified_expected_metadata

end ProtogaLattice.Tests.ExecPieceMetadata
