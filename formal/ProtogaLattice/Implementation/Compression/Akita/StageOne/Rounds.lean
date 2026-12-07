import ProtogaLattice.Implementation.Compression.Akita.Transcript.SumcheckWire

/-!
# Root Stage 1 round messages

Akita d50f700 `akita-sumcheck/src/proof_stream.rs::verify_eq_factored_sumcheck_rounds`
absorbs the public zero claim before round zero. Each round absorbs four canonical
extension coefficients and its work nonce before squeezing one extension challenge.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageOne

open CompressedArgument CompressedPrefix

abbrev wire : AkitaSumcheckWire.Format := ⟨4,1024,3,true,by decide,by decide⟩
abbrev Body := AkitaSumcheckWire.Body wire
abbrev absorbElement := AkitaSumcheckWire.absorbElement
abbrev bodyCodec := AkitaSumcheckWire.bodyCodec wire
abbrev roundState := AkitaSumcheckWire.roundState wire
abbrev Round := AkitaSumcheckWire.Round wire
abbrev Round.mk := @AkitaSumcheckWire.Round.mk wire
abbrev Round.body : Round → Body := AkitaSumcheckWire.Round.body
abbrev Round.nonce : Round → Fin 1024 := AkitaSumcheckWire.Round.nonce
abbrev Round.remaining : Round → Bytes := AkitaSumcheckWire.Round.remaining
abbrev Round.state : Round → Array UInt64 := AkitaSumcheckWire.Round.state
abbrev Round.challenge : Round → E := AkitaSumcheckWire.Round.challenge
abbrev readRound := AkitaSumcheckWire.readRound wire
abbrev Trace := AkitaSumcheckWire.Trace wire
abbrev Trace.mk := @AkitaSumcheckWire.Trace.mk wire
abbrev Trace.rounds : Trace → List Round := AkitaSumcheckWire.Trace.rounds
abbrev Trace.remaining : Trace → Bytes := AkitaSumcheckWire.Trace.remaining
abbrev Trace.state : Trace → Array UInt64 := AkitaSumcheckWire.Trace.state
def readRounds : ℕ → Bool → Array UInt64 → Bytes → Option Trace := AkitaSumcheckWire.readRounds wire
abbrev Replayed := AkitaSumcheckWire.Replayed wire

theorem readRound_iff (first : Bool) (state : Array UInt64) (proof : Bytes) (r : Round) :
    readRound first state proof = some r ↔ state.size = 25 ∧
      proof = bodyCodec.encode r.body ++ (AkitaFoldResponseNonce.leb 3 r.nonce.val ++ r.remaining) ∧
      roundState first state r.body r.nonce = r.state ∧ AkitaRingSwitch.workPasses 3 r.state = true ∧
      AkitaSuccessor.alphaAt r.state = some r.challenge :=
  AkitaSumcheckWire.readRound_iff wire first state proof r

theorem readRounds_iff (n : ℕ) (first : Bool) (state : Array UInt64) (raw : Bytes) (t : Trace) :
    readRounds n first state raw = some t ↔ t.rounds.length = n ∧
      Replayed first state raw t.rounds t.state t.remaining :=
  AkitaSumcheckWire.readRounds_iff wire n first state raw t

end ProtogaLattice.Exec.IVC.Lane.AkitaStageOne
