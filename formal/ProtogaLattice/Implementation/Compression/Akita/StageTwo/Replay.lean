import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Input
import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Rounds

/-!
# Parsing the root Stage 2 sumcheck and its late witness evaluation

Akita d50f700 `stages/stage2.rs::replay_stage2` reads the cubic rounds followed
by a witness evaluation. Its separate `validate_stage2_replay` requires the prepared
relation, compression and setup weights to check that witness against the output.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoReplay

open CompressedArgument CompressedPrefix AkitaStageTwoRounds
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev wire : AkitaSumcheckWire.Format := ⟨3,512,2,false,by decide,by decide⟩
abbrev bodyCodec := AkitaSumcheckWire.bodyCodec wire
abbrev roundState := AkitaSumcheckWire.roundState wire
abbrev Round := AkitaSumcheckWire.Round wire
abbrev Round.challenge : Round → E := AkitaSumcheckWire.Round.challenge
abbrev readRound := AkitaSumcheckWire.readRound wire
abbrev Trace := AkitaSumcheckWire.Trace wire
def readRounds : ℕ → Bool → Array UInt64 → Bytes → Option Trace := AkitaSumcheckWire.readRounds wire
abbrev Replayed := AkitaSumcheckWire.Replayed wire

theorem readRound_iff (first : Bool) (state : Array UInt64) (proof : Bytes) (r : Round) :
    readRound first state proof = some r ↔ state.size = 25 ∧
      proof = bodyCodec.encode r.body ++ (AkitaFoldResponseNonce.leb 3 r.nonce.val ++ r.remaining) ∧
      roundState first state r.body r.nonce = r.state ∧ AkitaRingSwitch.workPasses 2 r.state = true ∧
      AkitaSuccessor.alphaAt r.state = some r.challenge :=
  AkitaSumcheckWire.readRound_iff wire first state proof r

theorem readRounds_iff (n : ℕ) (first : Bool) (state : Array UInt64) (raw : Bytes) (t : Trace) :
    readRounds n first state raw = some t ↔ t.rounds.length = n ∧
      Replayed first state raw t.rounds t.state t.remaining :=
  AkitaSumcheckWire.readRounds_iff wire n first state raw t

structure Checkpoint where
  trace : Trace
  outputClaim : E
  witness : E
  state : Array UInt64
  remaining : Bytes

def Checkpoint.rounds (c : Checkpoint) := c.trace.rounds
def Checkpoint.steps (c : Checkpoint) := c.rounds.map (fun r => (r.body,r.challenge))
def Checkpoint.point (c : Checkpoint) := c.rounds.map Round.challenge

def readClaim (rounds : ℕ) (absorbed : Array UInt64) (raw : Bytes) (claim : E) : Option AkitaStageTwoReplay.Checkpoint := do
  let trace ← AkitaStageTwoReplay.readRounds rounds true absorbed raw
  let (witness, tail) ← readFixed element trace.remaining
  let total := AkitaStageTwoRounds.finish (trace.rounds.map fun r => (r.body,r.challenge)) claim
  return ⟨trace,total,witness,AkitaSumcheckWire.absorbElement trace.state 0 witness,tail⟩

theorem readClaim_iff (rounds : ℕ) (absorbed : Array UInt64) (raw : Bytes) (claim : E) (out : AkitaStageTwoReplay.Checkpoint) :
    readClaim rounds absorbed raw claim = some out ↔
      AkitaStageTwoReplay.readRounds rounds true absorbed raw = some out.trace ∧
      out.trace.remaining = element.encode out.witness ++ out.remaining ∧
      AkitaStageTwoRounds.finish out.steps claim = out.outputClaim ∧
      AkitaSumcheckWire.absorbElement out.trace.state 0 out.witness = out.state := by
  rcases out with ⟨trace,total,witness,state,tail⟩
  dsimp only [AkitaStageTwoReplay.Checkpoint.steps,AkitaStageTwoReplay.Checkpoint.rounds]
  constructor
  · intro ok
    obtain ⟨_, replayed, hk⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩, decoded, ht⟩ := Option.bind_eq_some_iff.mp hk
    cases ht
    exact ⟨replayed,(readFixed_iff ..).mp decoded,rfl,rfl⟩
  · rintro ⟨replayed,bytes,rfl,rfl⟩
    have decoded := (readFixed_iff element trace.remaining tail witness).mpr bytes
    simp [readClaim,replayed,decoded]

def read (row : ℕ × ℕ) (input : AkitaStageTwoInput.Checkpoint) : Option Checkpoint := do
  let g ← AkitaRingSwitch.shape row
  readClaim g.tau0Vars input.state input.remaining input.inputClaim

attribute [local irreducible] readRounds AkitaRingSwitch.shape finish

theorem read_iff (row : ℕ × ℕ) (input : AkitaStageTwoInput.Checkpoint) (c : Checkpoint) :
    read row input = some c ↔ ∃ g, AkitaRingSwitch.shape row = some g ∧
      readRounds g.tau0Vars true input.state input.remaining = some c.trace ∧
      c.trace.remaining = element.encode c.witness ++ c.remaining ∧
      finish c.steps input.inputClaim = c.outputClaim ∧ AkitaStageOne.absorbElement c.trace.state 0 c.witness = c.state := by
  constructor
  · intro ok
    obtain ⟨g,reg,done⟩ := Option.bind_eq_some_iff.mp ok
    exact ⟨g, reg, (readClaim_iff ..).mp done⟩
  · rintro ⟨g, reg, done⟩
    exact Option.bind_eq_some_iff.mpr ⟨g, reg, (readClaim_iff ..).mpr done⟩

theorem verified (row : ℕ × ℕ) (input : AkitaStageTwoInput.Checkpoint) (c : Checkpoint)
    (ok : read row input = some c) : ∃ g, AkitaRingSwitch.shape row = some g ∧
      c.steps.length = g.tau0Vars ∧ c.steps.map Prod.snd = c.point ∧
      Replayed true input.state input.remaining c.rounds c.trace.state c.trace.remaining ∧
      finish c.steps input.inputClaim = c.outputClaim := by
  obtain ⟨g,reg,chain,_,conclusion,_⟩ := (read_iff ..).mp ok
  obtain ⟨len,replayed⟩ := (readRounds_iff ..).mp chain
  exact ⟨g,reg,by simpa [Checkpoint.steps,Checkpoint.rounds] using len,
    by simp [Checkpoint.steps,Checkpoint.point,Function.comp_def],replayed,conclusion⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoReplay
