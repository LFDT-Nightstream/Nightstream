import W22DriveFold

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Fresh24.W24Link (foldResult tensorResult)

noncomputable section

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (s : Supply) (read : Reader Wire) (d : Wire → Data E)
    (payload : Wire → (g : Fin 1) → (W22.root.shape g).Payload)
    (p : Path E Wire) (pub : Public) (state : Fin 6 → Replayer) (last : Replayer)

structure FoldRuns : Prop where
  run₀ : ((tier₀ s read d payload).check (p.wire 71)
      (fun b => rootChallenge (state 0) b.1 b.2) (fun _ => 0)).Runs
    (foldMovesAt E pub state 0) (some (foldResult E (state 0) 0))
  run₁ : ((tier₁ s read d).check (p.wire 123) (packingChallenge .first (state 1)) (fun _ => 0)).Runs
    (foldMovesAt E pub state 1) (some (foldResult E (state 1) 1))
  run₂ : ((tier₂ s read d).check (p.wire 171) (packingChallenge .second (state 2)) (fun _ => 0)).Runs
    (joinedMovesAt E pub state last (some .third)) (some (tensorResult E (state 3) 2))
  run₃ : ((tier₃ s read d).check (p.wire 237) (traceChallenge (state 3) 3 trace₃.shape) (fun _ => 0)).Runs
    (joinedMovesAt E pub state last (some .fourth)) (some (tensorResult E (state 4) 3))
  run₄ : ((tier₄ s read d).check (p.wire 318) (traceChallenge (state 4) 4 trace₄.shape) (fun _ => 0)).Runs
    (joinedMovesAt E pub state last (some .fifth)) (some (tensorResult E (state 5) 4))
  run₅ : ((tier₅ s read d).check (p.wire 412) (traceChallenge (state 5) 5 trace₅.shape) (fun _ => 0)).Runs
    (joinedMovesAt E pub state last none) (some (tensorResult E last 5))

variable {s d payload p pub state last} {full : Array Fq} {z : Array ℤ}

theorem ReplayChecks.foldRuns (checks : ReplayChecks E pub state last full z)
    (tensors : TensorChecks E state last) (st : FoldStatements s d payload p pub state) :
    FoldRuns s read d payload p pub state last where
  run₀ := by
    have run := checks.root (fun _ => 0)
    have eq := st.statement₀
    dsimp only [rootPassed] at run
    unfold rootStatementIn at eq
    rw [eq] at run
    exact run
  run₁ := by
    have run := checks.packing .first (fun _ => 0)
    have eq := st.statement₁
    dsimp only [packingPassed] at run
    dsimp only [packingStatementIn] at eq
    rw [eq] at run
    exact run
  run₂ := by
    have run := checks.packing .second (fun _ => 0)
    have eq := st.statement₂
    dsimp only [packingPassed] at run
    dsimp only [packingStatementIn] at eq
    rw [eq] at run
    exact tensors.join (some .third) run
  run₃ := by
    have run := checks.traces .third (fun _ => 0)
    have eq := st.statement₃
    dsimp only [tracePassed] at run
    dsimp only [traceStatementIn] at eq
    rw [eq] at run
    exact tensors.join (some .fourth) run
  run₄ := by
    have run := checks.traces .fourth (fun _ => 0)
    have eq := st.statement₄
    dsimp only [tracePassed] at run
    dsimp only [traceStatementIn] at eq
    rw [eq] at run
    exact tensors.join (some .fifth) run
  run₅ := by
    have run := checks.traces .fifth (fun _ => 0)
    have eq := st.statement₅
    dsimp only [tracePassed] at run
    dsimp only [traceStatementIn] at eq
    rw [eq] at run
    exact tensors.join none run

theorem Checkpoints.foldRuns {proof : ByteArray} {messages : Array Message}
    (cp : Checkpoints E pub proof messages full z)
    (st : FoldStatements s d payload p pub (foldState pub proof messages)) :
    FoldRuns s read d payload p pub (foldState pub proof messages) (lastState pub proof messages) :=
  cp.toReplayChecks.foldRuns read cp.tensorChecks st

end
end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.ReplayChecks.foldRuns
#audit_axioms ProtogaLattice.Akita.W22.Native.Checkpoints.foldRuns
