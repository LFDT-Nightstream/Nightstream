import W24ReplayFoldPacking

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (p : Path E Wire) (pub : Public) (proof : ByteArray) (messages : Array Message)

local notation "state" => foldState pub proof messages
local notation "setup" => foldSetup pub
local notation "tailState" => tensorState pub proof messages

def traceStatementIn (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (stage : TraceStage) :
    TraceStatement stage.spec.opening E :=
  let ℓ := stage.level
  let F := fold24 ℓ
  traceStatementFor stage.spec.opening (by cases stage <;> decide) (setup ℓ) (traceValuesIn (state ℓ) ℓ F)
    (dataIn pub (state ℓ) ℓ) .witness (rowsIn (state ℓ) ℓ F) (claimsIn (state ℓ) ℓ F)

variable {pub proof messages} {full : Array Fq} {z : Array ℤ}

theorem traceRun₃ {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    (st : traceStatementIn pub proof messages E .third =
      (claim₃ d (p.wire 310)).statement (Key.ofSetup s trace₃.shape) (OpeningKey.ofSetup s trace₃.opening)) :
    ((tier₃ s read d).check (p.wire 310) (traceChallenge (state 3) 3 trace₃.shape) (fun _ => 0)).Runs
      (joinedMoves pub proof messages E (some .fourth)) (some (tensorResult E (tailState (some .fourth)) 3)) := by
  have run := cp.traces .third (fun _ => 0)
  dsimp only [tracePassed] at run
  rw [ite_eq_left (by decide : (fold24 TraceStage.third.level).euclidean = true)] at run
  dsimp only [traceStatementIn] at st
  rw [st] at run
  exact tensor_of_checkpoints layout scripted cp (some .fourth) run

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.traceRun₃

theorem traceRun₄ {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    (st : traceStatementIn pub proof messages E .fourth =
      (claim₄ d (p.wire 395)).statement (Key.ofSetup s trace₄.shape) (OpeningKey.ofSetup s trace₄.opening)) :
    ((tier₄ s read d).check (p.wire 395) (traceChallenge (state 4) 4 trace₄.shape) (fun _ => 0)).Runs
      (joinedMoves pub proof messages E (some .fifth)) (some (tensorResult E (tailState (some .fifth)) 4)) := by
  have run := cp.traces .fourth (fun _ => 0)
  dsimp only [tracePassed] at run
  rw [ite_eq_right (by decide : ¬ (fold24 TraceStage.fourth.level).euclidean = true)] at run
  dsimp only [traceStatementIn] at st
  rw [st] at run
  exact tensor_of_checkpoints layout scripted cp (some .fifth) run

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.traceRun₄

theorem traceRun₅ {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    (st : traceStatementIn pub proof messages E .fifth =
      (claim₅ d (p.wire 473)).statement (Key.ofSetup s trace₅.shape) (OpeningKey.ofSetup s trace₅.opening)) :
    ((tier₅ s read d).check (p.wire 473) (traceChallenge (state 5) 5 trace₅.shape) (fun _ => 0)).Runs
      (joinedMoves pub proof messages E none) (some (tensorResult E (tailState none) 5)) := by
  have run := cp.traces .fifth (fun _ => 0)
  dsimp only [tracePassed] at run
  rw [ite_eq_left (by decide : (fold24 TraceStage.fifth.level).euclidean = true)] at run
  dsimp only [traceStatementIn] at st
  rw [st] at run
  exact tensor_of_checkpoints layout scripted cp none run

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.traceRun₅

end
end ProtogaLattice.Akita.Fresh24.W24Link
