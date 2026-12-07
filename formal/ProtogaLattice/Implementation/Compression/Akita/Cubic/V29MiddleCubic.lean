import ProtogaLattice.Implementation.Compression.Akita.Cubic.EvaluationCubic

/-! # Evaluation-trace cubics in the two key30 v29 schedules

Akita d50f700, `stages/stage2.rs`, `proof/relation_range_image.rs`,
and the recursive profiles from `crates/protogalattice/artifacts/key30_v29.aks`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaV29MiddleCubic

open CompressedArgument CompressedPrefix Compression.Lib AkitaRecursiveSecondCubic.Trace
open AkitaCompressionLinear (sumRange)
attribute [local instance] Circuit.fact_nonSquare_v1

open AkitaEvaluationCubic

def thirdCap : Nat × Nat → Option Nat
  | (28,29) => some 599063652
  | (29,29) => some 603892647
  | _ => none

def thirdLayout : Layout128 := ⟨4,10,20,2,⟨13,5⟩⟩

abbrev thirdOutput := thirdLayout.output

def fourthOutput (matrix : Array Field) (red : AkitaRecursiveExtension.Prefix) (alpha : E)
    (tau : List E) (supports : List AkitaRecursiveGroups.Support) (range : AkitaMiddlePhysicalRange.Output)
    (c : AkitaStageTwoReplay.Checkpoint) : E :=
  let y := c.point
  let x := range.point
  let mat := matrixAtLayout 6 2 8 9 14 3 ⟨13,5⟩ matrix alpha tau y red.point supports
  let packed := AkitaTerminalCheck.packPsi fun i => eqAt (red.point.take 5) i.val
  let inner := ∑ i : Fin 64, eqAt (y.take 6) i.val * AkitaTerminalCubicOutput.innerCoefficient packed i
  let tr := eqAt tau 17 * red.weight * inner * sumRange 14 fun b =>
    eqAt (red.point.drop 15) b * sumRange 13 fun j => (32:E)^j * eqAt (y.drop 6) (1536+13*b+j)
  let support : AkitaBinaryWeight.Support := ⟨203136,219520,219520,227712⟩
  let mask := range.binary.challenge * support.eval x y
  let rows : List AkitaCompressionLinear.Row :=
    [⟨13,203136,0,6,⟨9,2,64⟩⟩,⟨14,211328,0,6,⟨11,2,64⟩⟩,
     ⟨15,219520,0,5,⟨13,1,64⟩⟩,⟨16,223616,0,5,⟨14,1,64⟩⟩]
  let lin := (rows.map fun r => compressionRow r matrix alpha tau y).sum
  let phys := AkitaTerminalPhysicalWeight.digitWeight 512 3 32 range.virtualChallenge
    (x.take 6) (x.drop 6) (y.take 6) (y.drop 6)
  AkitaStageTwoRelation.output range.batch.challenge (eqEval x y) (mat+tr+lin+phys) mask c.witness

def third : Geometry := ⟨3,7,21,4*1024*128,19,4,9,fun row => (thirdCap row).map RangeMode.quarticPhysical,thirdOutput⟩
def fourth : Geometry := ⟨4,6,18,8*512*64,18,5,15,fun row => (thirdCap row).map fun _ => RangeMode.quarticPhysical 3010495410,fourthOutput⟩

def terminal (row : Nat × Nat) (sw : AkitaRecursiveSecondSwitch.Switch) (second : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) := do
  let matrix ← AkitaMiddleCubic.setupPages 128 budget
  let t ← readCubic third row matrix sw second
  let f ← readCubic fourth row matrix t.switch t.cubic
  AkitaFifthCubic.verify row f.signed f.cubic invalid plan offset budget

attribute [local irreducible] AkitaMiddleCubic.setupPages readCubic AkitaFifthCubic.verify

theorem linked (row : Nat × Nat) (sw : AkitaRecursiveSecondSwitch.Switch) (second : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (result : AkitaTerminalCheck.Response) :
    terminal row sw second invalid plan offset budget = some result ↔ ∃ matrix t f,
      AkitaMiddleCubic.setupPages 128 budget = some matrix ∧
      readCubic third row matrix sw second = some t ∧ readCubic fourth row matrix t.switch t.cubic = some f ∧
      AkitaFifthCubic.verify row f.signed f.cubic invalid plan offset budget = some result := by
  constructor
  · intro h
    unfold terminal at h
    obtain ⟨matrix,hm,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨t,ht,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨f,hf,h⟩ := Option.bind_eq_some_iff.mp h
    exact ⟨matrix,t,f,hm,ht,hf,h⟩
  · rintro ⟨matrix,t,f,hm,ht,hf,h⟩
    simp [terminal,hm,ht,hf,h]

theorem finish {row : Nat × Nat} {sw : AkitaRecursiveSecondSwitch.Switch} {second : AkitaStageTwoReplay.Checkpoint}
    {invalid : Bool} {plan : List AkitaTerminalReplay.Run} {offset budget : Nat} {result : AkitaTerminalCheck.Response}
    (ok : terminal row sw second invalid plan offset budget = some result) :
    (row = (28,29) ∨ row = (29,29)) ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
    plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) := by
  obtain ⟨matrix,t,f,_,ht,_,last⟩ := (linked ..).mp ok
  obtain ⟨cap,_,_,_,_,hcap,_⟩ := cubic_checked third row matrix sw second t ht
  have chosen : row = (28,29) ∨ row = (29,29) := by
    change (thirdCap row).map RangeMode.quarticPhysical = some cap at hcap
    unfold thirdCap at hcap
    split at hcap <;> simp_all
  obtain ⟨_,_,s,_,_,c,_,_,_,_,_,_,_,_,_,raw⟩ :=
    AkitaFifthCubic.checked row f.signed f.cubic invalid plan offset budget result last
  obtain ⟨_,_,_,sw6,_,c6,_,_,_,_,_,_,_,_,_,_,_,checked⟩ :=
    AkitaTerminalRawMatrix.checked row s c invalid plan offset budget result raw
  obtain ⟨ok,eof,_⟩ := AkitaTerminalReplay.verified_terminal _ _ _ _ _ checked
  have context : (invalid = false ∧ offset = 0) ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) := by
    simpa [AkitaTerminalReplay.finish,AkitaTerminalHandoff.entry] using ok
  exact ⟨chosen,eof,context.1.1,context.1.2,context.2⟩

def afterSecond (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) :
    AkitaRecursiveSecondCubic.PackedNext :=
  fun _ row sw c => (terminal row sw c invalid plan offset budget).isSome

def verify (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) : CompressedVerifiedFile.VerifyOpening :=
  AkitaRecursiveSecondCubic.verify (afterSecond invalid plan offset budget) (fun _ _ _ => false)

open Circuit Compression CompressedVerifiedFile

theorem file {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      CompressedTranscript.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (bs : Bytes) (f : File st)
    (accepted : CompressedVerifiedFile.checked st h8 seed B spans S four span key (verify invalid plan offset budget) bs = some f) :
    ∃ signed sw r d matrix out result,
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (r,d) ∧ AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay (afterSecond invalid plan offset budget) (fun _ _ _ => false)
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed sw r d matrix out ∧
      terminal f.row sw out.2.1 invalid plan offset budget = some result ∧
      (f.row = (28,29) ∨ f.row = (29,29)) ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) := by
  classical
  obtain ⟨signed,sw,r,d,matrix,out,hs,hr,hm,reached⟩ := AkitaRecursiveSecondCubic.file st h8 seed B spans S
    four span key (afterSecond invalid plan offset budget) (fun _ _ _ => false) bs f accepted
  refine ⟨signed,sw,r,d,matrix,out,?_⟩
  have copy := reached
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,handoff⟩ := copy
  rcases handoff with ⟨_,_,_,_,pass⟩ | ⟨_,_,_,_,pass⟩
  · have good := (of_decide_eq_true pass).2
    obtain ⟨result,ok⟩ := Option.isSome_iff_exists.mp good
    exact ⟨result,hs,hr,hm,reached,ok,finish ok⟩
  · exact False.elim (Bool.noConfusion (of_decide_eq_true pass).2)

end ProtogaLattice.Exec.IVC.Lane.AkitaV29MiddleCubic
