import ProtogaLattice.Implementation.Compression.Akita.StageThree.Slot
import ProtogaLattice.Implementation.Compression.Akita.StageThree.Rounds
import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Replay

/-!
# Ordinary root setup sumcheck, from the Stage 2 witness to the setup-prefix evaluation

Akita d50f700 `stages/stage3.rs::{bind_setup_prefix_slot,verify_setup_sumcheck}` and
`stage3_sites.rs`. The singleton has coefficient one. The site identifiers are diagnostic.
The public slot is word-padded by `proof_stream/channel.rs::public`. The successor opens
the selected commitment at the challenge point returned here.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageThree

open CompressedArgument CompressedPrefix
attribute [local instance] Circuit.fact_nonSquare_v1

/-- Absorb the 235-byte slot and its five zero padding bytes after the Stage 2 witness.
The first fifteen words fill the current rate block, the next fifteen start the next block. -/
def slotState (start : Array UInt64) (slot : Slot) : Array UInt64 :=
  let data := (AkitaRootSponge.padded 240 slot.bytes).toArray
  let full := (List.range 15).foldl (fun s i => s.set! (2+i) (Keccak.loadLane data (8*i))) start
  (List.range 15).foldl (fun s i => s.set! i (Keccak.loadLane data (8*(15+i)))) (Keccak.keccakF full)

/-- The received extension element fills the last two lanes. Its public copy is the
sumcheck input and occupies the first two lanes of the following block. -/
def inputState (start : Array UInt64) (slot : Slot) (claim : E) : Array UInt64 :=
  let filled := AkitaSumcheckWire.absorbElement (slotState start slot) 15 claim
  AkitaSumcheckWire.absorbElement (Keccak.keccakF filled) 0 claim

structure Checkpoint where
  selected : Selected
  setupClaim : E
  trace : AkitaSumcheckWire.Trace wire
  prefixEval : E
  remaining : Bytes

def Checkpoint.steps (c : Checkpoint) : List Step := c.trace.rounds.map fun r => (r.body,r.challenge)
def Checkpoint.point (c : Checkpoint) : List E := c.trace.rounds.map (·.challenge)
def Checkpoint.outputClaim (c : Checkpoint) : E := finish c.steps c.setupClaim
def Checkpoint.state (c : Checkpoint) : Array UInt64 :=
  AkitaSumcheckWire.absorbElement c.trace.state 0 c.prefixEval

def read (key : CompressedTranscript.Key) (row : Nat × Nat) (two : AkitaStageTwoReplay.Checkpoint) :
    Option Checkpoint := do
  let selected ← select key row
  let (claim,proof) ← readFixed element two.remaining
  let trace ← AkitaSumcheckWire.readRounds wire selected.slot.rounds true
    (inputState two.state selected.slot claim) proof
  let (value,tail) ← readFixed element trace.remaining
  return ⟨selected,claim,trace,value,tail⟩

attribute [local irreducible] select AkitaSumcheckWire.readRounds inputState readFixed

theorem read_iff (key : CompressedTranscript.Key) (row : Nat × Nat) (two : AkitaStageTwoReplay.Checkpoint)
    (c : Checkpoint) : read key row two = some c ↔
      select key row = some c.selected ∧ ∃ proof,
      two.remaining = element.encode c.setupClaim ++ proof ∧
      AkitaSumcheckWire.readRounds wire c.selected.slot.rounds true
        (inputState two.state c.selected.slot c.setupClaim) proof = some c.trace ∧
      c.trace.remaining = element.encode c.prefixEval ++ c.remaining := by
  cases c with | mk sel claim trace value tail =>
    constructor
    · intro ok
      obtain ⟨_,keyOk,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨⟨_,proof⟩,start,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨_,rounds,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨⟨_,_⟩,last,ok⟩ := Option.bind_eq_some_iff.mp ok
      cases ok
      exact ⟨keyOk,proof,(readFixed_iff ..).mp start,rounds,(readFixed_iff ..).mp last⟩
    · rintro ⟨keyOk,proof,start,rounds,last⟩
      dsimp only at keyOk start rounds last
      have hs := (readFixed_iff element two.remaining proof claim).mpr start
      have hl := (readFixed_iff element trace.remaining tail value).mpr last
      simp [read,keyOk,hs,rounds,hl]

theorem verified (key : CompressedTranscript.Key) (row : Nat × Nat) (two : AkitaStageTwoReplay.Checkpoint)
    (c : Checkpoint) (ok : read key row two = some c) :
    c.steps.length = c.selected.slot.rounds ∧ c.steps.map Prod.snd = c.point ∧
      ∃ proof, two.remaining = element.encode c.setupClaim ++ proof ∧
      AkitaSumcheckWire.Replayed wire true (inputState two.state c.selected.slot c.setupClaim)
        proof c.trace.rounds c.trace.state c.trace.remaining ∧
      c.trace.remaining = element.encode c.prefixEval ++ c.remaining := by
  obtain ⟨_,proof,bytes,rounds,last⟩ := (read_iff ..).mp ok
  obtain ⟨len,replayed⟩ := (AkitaSumcheckWire.readRounds_iff ..).mp rounds
  exact ⟨by simpa [Checkpoint.steps] using len,
    by simp [Checkpoint.steps,Checkpoint.point,Function.comp_def],proof,bytes,replayed,last⟩

theorem finished (c : Checkpoint) : finish c.steps c.setupClaim = c.outputClaim := rfl

/-- The caller evaluates the prepared setup-contribution query at the decoded point.
The endpoint equation is checked before handing the prefix opening to the successor. -/
def checked (weight : List E → Option E) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (two : AkitaStageTwoReplay.Checkpoint) : Option Checkpoint := do
  let c ← read key row two
  let w ← weight c.point
  guard (c.outputClaim = c.prefixEval*w)
  return c

theorem checked_iff (weight : List E → Option E) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (two : AkitaStageTwoReplay.Checkpoint) (c : Checkpoint) :
    checked weight key row two = some c ↔ read key row two = some c ∧
      ∃ w, weight c.point = some w ∧ finish c.steps c.setupClaim = c.prefixEval*w := by
  constructor
  · intro ok
    obtain ⟨_,replayed,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨w,query,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,gate,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    refine ⟨replayed,w,query,?_⟩
    change c.outputClaim = _
    by_contra bad
    simp [guard,bad] at gate
  · rintro ⟨replayed,w,query,gate⟩
    change c.outputClaim = _ at gate
    simp [checked,replayed,query,gate]

end ProtogaLattice.Exec.IVC.Lane.AkitaStageThree
