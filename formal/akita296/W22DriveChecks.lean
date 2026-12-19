import W22DriveRuns

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {s : Supply} {read : Reader Wire} {d : Wire → Data E}
    {payload : Wire → (g : Fin 1) → (W22.root.shape g).Payload}
    {value : Wire → Fin 1 → E} {point : Wire → Fin 1 → List E}
    {p : Path E Wire} {pub : Public} {state : Fin 6 → Replayer} {last : Replayer}
    {full : Array Fq} {z : Array ℤ}

theorem FoldRuns.checks (runs : FoldRuns s read d payload p pub state last)
    (slices : FoldPresentation s read d payload p pub state last)
    (results : FoldResults d p state last) (links : FoldLinks d p)
    (rootPoint : point (p.wire 71) 0 = (d (p.wire 71)).row₀.coords)
    (rootValue : value (p.wire 71) 0 = (d (p.wire 71)).row₀.value)
    (terminal : terminalChecks s read d p) :
    Checks s read d payload value point p where
  complete := slices.complete
  rootPoint := rootPoint
  rootValue := rootValue
  rootFold := by
    rw [results.result₀]
    exact verifyFold_of_run _ _ slices.complete (by decide : 123 ≤ 507) slices.slice₀
      (Fresh24.W24Link.DrawCount.fold ..) runs.run₀
  firstHandle := links.firstHandle
  firstFold := by
    rw [results.result₁]
    exact verifyFold_of_run _ _ slices.complete (by decide : 171 ≤ 507) slices.slice₁
      (Fresh24.W24Link.DrawCount.fold ..) runs.run₁
  secondHandle := links.secondHandle
  packingFold := by
    rw [results.result₂]
    exact verifyFold_of_run _ _ slices.complete (by decide : 237 ≤ 507) slices.slice₂
      (Fresh24.W24Link.DrawCount.joined (Fresh24.W24Link.DrawCount.fold ..) 19 _) runs.run₂
  thirdHandle := links.thirdHandle
  traceFold₃ := by
    rw [results.result₃]
    exact verifyFold_of_run _ _ slices.complete (by decide : 318 ≤ 507) slices.slice₃
      (Fresh24.W24Link.DrawCount.joined (Fresh24.W24Link.DrawCount.foldSq ..) 17 _) runs.run₃
  fourthHandle := links.fourthHandle
  traceFold₄ := by
    rw [results.result₄]
    exact verifyFold_of_run _ _ slices.complete (by decide : 412 ≤ 507) slices.slice₄
      (Fresh24.W24Link.DrawCount.joined (Fresh24.W24Link.DrawCount.foldSq ..) 16 _) runs.run₄
  fifthHandle := links.fifthHandle
  traceFold₅ := by
    rw [results.result₅]
    exact verifyFold_of_run _ _ slices.complete (by decide : 506 ≤ 507) slices.slice₅
      (Fresh24.W24Link.DrawCount.joined (Fresh24.W24Link.DrawCount.foldSq ..) 16 _) runs.run₅
  innerState := links.innerState
  terminalRun := terminal

theorem checks_of_replay (checks : ReplayChecks E pub state last full z)
    (tensors : TensorChecks E state last) (st : FoldStatements s d payload p pub state)
    (slices : FoldPresentation s read d payload p pub state last)
    (results : FoldResults d p state last) (links : FoldLinks d p)
    (rootPoint : point (p.wire 71) 0 = (d (p.wire 71)).row₀.coords)
    (rootValue : value (p.wire 71) 0 = (d (p.wire 71)).row₀.value)
    (terminal : terminalChecks s read d p) :
    Checks s read d payload value point p :=
  (checks.foldRuns read tensors st).checks slices results links rootPoint rootValue terminal

theorem checks_of_checkpoints {proof : ByteArray} {messages : Array Message}
    (cp : Checkpoints E pub proof messages full z)
    (st : FoldStatements s d payload p pub (foldState pub proof messages))
    (slices : FoldPresentation s read d payload p pub (foldState pub proof messages)
      (lastState pub proof messages))
    (results : FoldResults d p (foldState pub proof messages) (lastState pub proof messages))
    (links : FoldLinks d p)
    (rootPoint : point (p.wire 71) 0 = (d (p.wire 71)).row₀.coords)
    (rootValue : value (p.wire 71) 0 = (d (p.wire 71)).row₀.value)
    (terminal : terminalChecks s read d p) :
    Checks s read d payload value point p :=
  checks_of_replay cp.toReplayChecks cp.tensorChecks st slices results links rootPoint rootValue terminal

end
end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.FoldRuns.checks
#audit_axioms ProtogaLattice.Akita.W22.Native.checks_of_replay
#audit_axioms ProtogaLattice.Akita.W22.Native.checks_of_checkpoints
