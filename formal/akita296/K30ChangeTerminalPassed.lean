import K30ChangeFinalChecks

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 290000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open CompressedArgument
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

def lastReader {W : Type} (s : Supply) (read : Reader W) (data : W → Msg) :
    Terminal Key30.terminal E W Coord (Replay.CodeSlot E) maxStages
      (.euclidean Key30.normTerminal.operator Key30.normTerminal.limit) where
  matrix := (Key.ofSetup (supply .v29w29 s) Key30.terminal).inner
  read p := (data (p.wire 734)).terminalStatement (supply .v29w29 s)
  partials p := (data (p.wire 734)).partials
  response w := (data w).response
  nonce := read.nonce
  block := terminalIndex
  decode := Replay.CodeSlot.kept64
  weight := 53
  bound := 0
  start := 734

theorem tower_last {W : Type} (s : Supply) (read : Reader W) (data : W → Msg) :
    (tower s read data).terminal = lastReader s read data := by
  rw [tower_eq]
  rfl

variable {W : Type} {s : Supply} {read : Reader W} {data : W → Msg}
  {p : Path E W maxStages} {x : ℕ → Page} {m : Msg} {answers : Replies} {c : Challenge}

theorem terminalPassed (a : PresentedAt read data p x m answers)
    (h : FinalChecks s m answers c) : (tower s read data).terminal.Passed p := by
  rw [tower_last]
  obtain ⟨paid, decoded, equations, short⟩ := h
  have answered := a.recorded 734 (by decide)
  have challenge : (lastReader s read data).challenge p = c := by
    funext i
    change ((p.reply 734).bind fun r => Replay.CodeSlot.kept64 (r (some (terminalIndex i)))).getD 0 = c i
    rw [answered, Option.bind_some, decoded]
    rfl
  have l734 := a.released 734 (by decide)
  have z := (a.released 735 (by decide)).trans (reveal m)
  refine ⟨⟨answers 734, answered, paid, ?_⟩, ?_, ?_, ?_⟩
  · intro i
    change (Replay.CodeSlot.kept64 (answers 734 (some (terminalIndex i)))).isSome
    exact congrArg Option.isSome (decoded i)
  · erw [challenge]
    change ((data ((p.take 734).wire 734)).terminalStatement (supply .v29w29 s)).Accepts
      (data ((p.take 734).wire 734)).partials c (data (p.wire 735)).response
    rw [Prefix.wire_take (level := 734) le_rfl p, l734, z]
    exact equations
  · change vecNormSq (data (p.wire 735)).response ≤ Key30.normTerminal.limit
    rw [z]
    exact short
  · change read.nonce (p.wire 734) < responseTries
    rw [a.counts 734 (by decide) (by decide)]
    exact nonce_bound _

end
end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tower_last
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.terminalPassed
