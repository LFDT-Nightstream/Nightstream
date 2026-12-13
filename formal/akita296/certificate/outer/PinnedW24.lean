import W24RegisteredKnowledge
import W24HistorySecurity
import W24LinkedSecurity
import W24ShortSecurity
import W24EnvelopeSecurity
import FlatPinned
import InnerAll
import OuterChecked
import BinaryChecked
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24
namespace W24Certificate
set_option maxRecDepth 14000
set_option maxHeartbeats 3000000
private def pieces (matrix : Array Fq) (images : Nat → Nat → Array Fq) (group : Nat) :=
  SeedCommit.smallProduct 128 512 (fun c => viewEntry matrix 128 4096 0 (group*512+c))
    (fun c => OuterReceipt.fromImages images (group*512+c))

private theorem finishPieces (matrix : Array Fq) (images : Nat → Nat → Array Fq) :
    SeedCommit.finish matrix images = BinaryReceipt.afterBinary 64 32 matrix
      (BinaryReceipt.afterBinary 128 64 matrix (Poly.sum 128 (pieces matrix images) 8)) := by rfl

private theorem folded : Poly.sum 128 (pieces OuterRows.matrix InnerData.image) 8 = BinaryReceipt.outer :=
  OuterRows.sum8

attribute [local irreducible] MatrixWords.whole InnerData.image BinaryReceipt.outer BinaryReceipt.afterBinary
  pieces SeedCommit.finish

private theorem evaluation : SeedCommit.finish OuterRows.matrix InnerData.image = verifierRows :=
  (finishPieces OuterRows.matrix InnerData.image).trans
    ((congrArg (fun v => BinaryReceipt.afterBinary 64 32 OuterRows.matrix
        (BinaryReceipt.afterBinary 128 64 OuterRows.matrix v)) folded).trans
        (BinaryReceipt.checked OuterRows.matrix (fun i hi => OuterRows.matrixWords i (by omega))))

theorem coefficients :
    SeedCommit.payload (MatrixWords.whole.extract 0 524288) MatrixWords.whole = verifierRows := by
  have rows := SeedCommit.payload_of_rows (MatrixWords.whole.extract 0 524288) MatrixWords.whole
    InnerData.image (fun b hb r hr => Inner32.allImages b r hb hr)
  exact rows.trans evaluation

theorem registry : SeedCommit.checkRegistry = true :=
  SeedCommit.checkRegistry_of_payload MatrixLink.seededWords coefficients

theorem uniqueSetup : ∃! s, Factored.Small.Sealed.Pinned s := by
  obtain ⟨s, pin⟩ := Factored.Small.Sealed.pin_exists registry
  exact ⟨s, pin, fun t other => Option.some.inj (other.1.symm.trans pin.1)⟩

theorem pin :
    ∃ s, Factored.Small.Sealed.Pinned s ∧ Factored.Small.Sealed.SoundAt s :=
  Factored.Small.Sealed.pinned_ten registry

theorem idealPin :
    ∃ s, Factored.Small.Sealed.Pinned s ∧ Factored.Small.Ideal.SoundAt s :=
  Factored.Small.Ideal.pinned_ten registry

theorem measuredPin :
    ∃! s, Factored.Small.Sealed.Pinned s ∧ Transaction.Wire.SoundAt s := by
  obtain ⟨s, valid, unique⟩ := uniqueSetup
  exact ⟨s, ⟨valid, Transaction.Wire.sound valid⟩, fun t h => unique t h.1⟩

theorem mediumPin :
    ∃! s, Factored.Small.Sealed.Pinned s ∧ Transaction.Wire.Medium.SoundAt s := by
  obtain ⟨s, valid, unique⟩ := uniqueSetup
  exact ⟨s, ⟨valid, Transaction.Wire.Medium.sound valid⟩, fun t h => unique t h.1⟩

theorem knowledge : ∃! s, Transaction.Wire.Deployed.KnowledgeAt s :=
  Transaction.Wire.Deployed.knowledge registry

theorem registeredCreate :
    ∃! s, Factored.Small.Sealed.Pinned s ∧ Transaction.Wire.Deployed.SmallAt s ∧
      Transaction.Wire.Deployed.MediumAt s :=
  Transaction.Wire.Deployed.registered registry

theorem historyPin :
    ∃ s, Factored.Small.Sealed.Pinned s ∧ History.SoundAt s :=
  History.pinned_ten registry

theorem linkedPacketPin :
    ∃ s, Factored.Small.Sealed.Pinned s ∧ Pieces.V2.Linked.Verifier.SoundAt s :=
  Pieces.V2.Linked.Verifier.pinned_ten registry

theorem shortPin :
    ∃ s, Factored.Small.Sealed.Pinned s ∧ Factored.Small.Ideal.Short.SoundAt s :=
  Factored.Small.Ideal.Short.pinned_ten registry

theorem envelopePin :
    ∃ s, Factored.Small.Sealed.Pinned s ∧ Factored.Small.Ideal.Raw.SoundAt s :=
  Factored.Small.Ideal.Raw.pinned_ten registry

theorem registered :
    ∃ whole matrix, seededPrefix = some whole ∧
      Setup.expand Setup.sampleSeed (fold24 1).setupCount = some matrix ∧
      Batch.Registered (Key.ofSetup (flatOf matrix) prefixShape) (selectedPayload verifierRows)
        (prefixShape.pad (prefixTable whole))
        (commit (Key.ofSetup (flatOf matrix) prefixShape) (prefixTable whole)).2 :=
  SeedCommit.registered registry

#audit_axioms W24Certificate.coefficients
#audit_axioms W24Certificate.registry
#audit_axioms W24Certificate.uniqueSetup
#audit_axioms W24Certificate.pin
#audit_axioms W24Certificate.idealPin
#audit_axioms W24Certificate.measuredPin
#audit_axioms W24Certificate.mediumPin
#audit_axioms W24Certificate.knowledge
#audit_axioms W24Certificate.registeredCreate
#audit_axioms W24Certificate.historyPin
#audit_axioms W24Certificate.linkedPacketPin
#audit_axioms W24Certificate.shortPin
#audit_axioms W24Certificate.envelopePin
#audit_axioms W24Certificate.registered
end W24Certificate
