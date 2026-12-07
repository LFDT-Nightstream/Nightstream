import ProtogaLattice.Implementation.Compression.Akita.Terminal.Handoff.Witness
import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Replay

/-! # Level-six cubic replay and the terminal predecessor

Akita d50f700, `stages/stage2.rs::replay_stage2` and `fold/suffix.rs`.
The caller supplies the state before the public cubic claim, that claim including
the physical L2 term, and the prior grinding status. The handoff is for the
terminal path with no intervening inherited setup draw. The supplied expected-output evaluator represents the equation checked by
`stages/stage2.rs::validate_stage2_replay`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalHandoff

open CompressedArgument CompressedPrefix AkitaTerminalCheck AkitaTerminalReplay
attribute [local instance] Circuit.fact_nonSquare_v1

def entry (row : ℕ × ℕ) (sw : AkitaTerminalWitness.Checkpoint)
    (c : AkitaStageTwoReplay.Checkpoint) (invalid : Bool) : Entrance :=
  ⟨⟨row,witnessLength,c.point,false,AkitaTerminalWitness.rows sw.payload,sw.payload.2.val⟩,
    c.witness,⟨c.state,2⟩,c.remaining,invalid⟩

def read (initial : Array UInt64) (raw : Bytes) (claim : E) :=
  AkitaStageTwoReplay.readClaim openingArity (AkitaSumcheckWire.absorbElement initial 0 claim) raw claim

theorem verified (initial : Array UInt64) (raw : Bytes) (claim : E)
    (c : AkitaStageTwoReplay.Checkpoint) (ok : read initial raw claim = some c) :
    c.point.length = openingArity ∧
    AkitaStageTwoReplay.Replayed true (AkitaSumcheckWire.absorbElement initial 0 claim)
      raw c.rounds c.trace.state c.trace.remaining ∧
    c.trace.remaining = element.encode c.witness ++ c.remaining ∧
    AkitaStageTwoRounds.finish c.steps claim = c.outputClaim ∧
    AkitaSumcheckWire.absorbElement c.trace.state 0 c.witness = c.state := by
  obtain ⟨rounds,bytes,output,state⟩ := (AkitaStageTwoReplay.readClaim_iff ..).mp ok
  obtain ⟨len,trace⟩ := (AkitaStageTwoReplay.readRounds_iff ..).mp rounds
  exact ⟨by simpa [AkitaStageTwoReplay.Checkpoint.point,AkitaStageTwoReplay.Checkpoint.rounds] using len,
    trace,bytes,output,state⟩

/-- Verify the suffix of a terminal path without inherited setup draws, starting
before the level-six cubic. Earlier stages supply its input and authenticated
expected output evaluator, the parsed switch, and the remaining grinding plan. -/
def verifyFrom (row : ℕ × ℕ) (sw : AkitaTerminalWitness.Checkpoint)
    (initial : Array UInt64) (raw : Bytes) (claim : E) (expected : List E → E → Option E)
    (invalid : Bool) (plan : List Run) (offset budget : ℕ) : Option Response := do
  let c ← read initial raw claim
  guard (expected c.point c.witness = some c.outputClaim)
  verify (entry row sw c invalid) plan offset budget

theorem verifyFrom_iff (row : ℕ × ℕ) (sw : AkitaTerminalWitness.Checkpoint)
    (initial : Array UInt64) (raw : Bytes) (claim : E) (expected : List E → E → Option E)
    (invalid : Bool) (plan : List Run) (offset budget : ℕ) (r : Response) :
    verifyFrom row sw initial raw claim expected invalid plan offset budget = some r ↔
      ∃ c, read initial raw claim = some c ∧ expected c.point c.witness = some c.outputClaim ∧
      verify (entry row sw c invalid) plan offset budget = some r := by
  constructor
  · intro h
    obtain ⟨c,parsed,h⟩ := Option.bind_eq_some_iff.mp h
    by_cases ok : expected c.point c.witness = some c.outputClaim
    · exact ⟨c,parsed,ok,by simpa [guard,ok] using h⟩
    · simp [guard,ok] at h
  · rintro ⟨c,parsed,ok,accepted⟩
    simp [verifyFrom,parsed,ok,accepted]

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalHandoff
