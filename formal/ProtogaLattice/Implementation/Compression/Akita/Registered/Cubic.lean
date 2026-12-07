import ProtogaLattice.Implementation.Compression.Akita.Cubic.V29MiddleCubic

/-! # Complete kind-15 opening replay for the six registered key30 schedules
Akita d50f700, `stages/stage2.rs`, and the third and fourth recursive profiles in
`crates/protogalattice/artifacts/key30_v30.aks`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRegisteredCubic

open CompressedArgument CompressedPrefix AkitaEvaluationCubic
attribute [local instance] Circuit.fact_nonSquare_v1

def geometry (level : Nat) (l : Layout128) (mode : RangeMode) : Geometry :=
  ⟨level,7,if level = 3 then 20 else 18,l.rank * 2^l.positionBits * 128,
    if level = 3 then 19 else 18,4,l.rank+5,fun _ => some mode,l.output⟩

def v30Layouts : Nat × Nat → Option (Geometry × Geometry)
  | (29,30) => some (geometry 3 ⟨4,9,26,3,⟨16,4⟩⟩ (.binaryPhysical 1488202348),
                     geometry 4 ⟨4,8,15,2,⟨13,5⟩⟩ .quartic)
  | (30,30) => some (geometry 3 ⟨5,9,24,3,⟨16,4⟩⟩ .binary,
                     geometry 4 ⟨4,9,8,2,⟨13,5⟩⟩ .quartic)
  | _ => none

def v30 (row : Nat × Nat) (sw : AkitaRecursiveSecondSwitch.Switch) (c : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) := do
  let (g,h) ← v30Layouts row
  let matrix ← AkitaMiddleCubic.setupPages 80 budget
  let t ← readCubic g row matrix sw c
  let f ← readCubic h row matrix t.switch t.cubic
  AkitaFifthCubic.verify row f.signed f.cubic invalid plan offset budget

attribute [local irreducible] AkitaMiddleCubic.setupPages AkitaEvaluationCubic.readCubic AkitaFifthCubic.verify

theorem v30_linked {row : Nat × Nat} {sw : AkitaRecursiveSecondSwitch.Switch} {c : AkitaStageTwoReplay.Checkpoint}
    {invalid : Bool} {plan : List AkitaTerminalReplay.Run} {offset budget : Nat} {r : AkitaTerminalCheck.Response}
    (accepted : v30 row sw c invalid plan offset budget = some r) :
    ∃ g h matrix t f, v30Layouts row = some (g,h) ∧ AkitaMiddleCubic.setupPages 80 budget = some matrix ∧
      readCubic g row matrix sw c = some t ∧ readCubic h row matrix t.switch t.cubic = some f ∧
      AkitaFifthCubic.verify row f.signed f.cubic invalid plan offset budget = some r := by
  unfold v30 at accepted
  obtain ⟨⟨g,h⟩,rows,rest⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨m,hm,rest⟩ := Option.bind_eq_some_iff.mp rest
  obtain ⟨t,ht,rest⟩ := Option.bind_eq_some_iff.mp rest
  obtain ⟨f,hf,last⟩ := Option.bind_eq_some_iff.mp rest
  exact ⟨g,h,m,t,f,rows,hm,ht,hf,last⟩

def terminal (row : Nat × Nat) (sw : AkitaRecursiveSecondSwitch.Switch) (c : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) :=
  match row.2 with
  | 27 | 28 => AkitaMiddleCubic.terminal row sw c invalid plan offset budget
  | 29 => AkitaV29MiddleCubic.terminal row sw c invalid plan offset budget
  | _ => v30 row sw c invalid plan offset budget

theorem finish {row : Nat × Nat} {sw : AkitaRecursiveSecondSwitch.Switch} {second : AkitaStageTwoReplay.Checkpoint}
    {invalid : Bool} {plan : List AkitaTerminalReplay.Run} {offset budget : Nat} {result : AkitaTerminalCheck.Response}
    (accepted : terminal row sw second invalid plan offset budget = some result) :
    row ∈ CompressedSchedule.rows ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
    plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) := by
  unfold terminal at accepted
  split at accepted
  · obtain ⟨rowOk,rest⟩ := AkitaMiddleCubic.finish accepted
    exact ⟨by rcases rowOk with rfl | rfl <;> decide,rest⟩
  · obtain ⟨rowOk,rest⟩ := AkitaMiddleCubic.finish accepted
    exact ⟨by rcases rowOk with rfl | rfl <;> decide,rest⟩
  · obtain ⟨rowOk,rest⟩ := AkitaV29MiddleCubic.finish accepted
    exact ⟨by rcases rowOk with rfl | rfl <;> decide,rest⟩
  · obtain ⟨g,h,_,_,f,rows,_,_,_,last⟩ := v30_linked accepted
    have chosen : row ∈ CompressedSchedule.rows := by
      unfold v30Layouts at rows
      split at rows <;> first | decide | contradiction
    obtain ⟨_,_,s,_,_,c,_,_,_,_,_,_,_,_,_,raw⟩ :=
      AkitaFifthCubic.checked row f.signed f.cubic invalid plan offset budget result last
    obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,checked⟩ :=
      AkitaTerminalRawMatrix.checked row s c invalid plan offset budget result raw
    obtain ⟨ok,eof,_⟩ := AkitaTerminalReplay.verified_terminal _ _ _ _ _ checked
    have ctx : (invalid = false ∧ offset = 0) ∧
        plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) := by
      simpa [AkitaTerminalReplay.finish,AkitaTerminalHandoff.entry] using ok
    exact ⟨chosen,eof,ctx.1.1,ctx.1.2,ctx.2⟩

def afterSecond (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) :
    AkitaRecursiveSecondCubic.PackedNext :=
  fun _ row sw c => (terminal row sw c invalid plan offset budget).isSome

def verify (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) : CompressedVerifiedFile.VerifyOpening :=
  AkitaRecursiveSecondCubic.verify (afterSecond invalid plan offset budget) (fun key => afterSecond invalid plan offset budget key (30,30))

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
      AkitaRecursiveSecondCubic.FileReplay (afterSecond invalid plan offset budget) (fun key => afterSecond invalid plan offset budget key (30,30))
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed sw r d matrix out ∧
      terminal f.row sw out.2.1 invalid plan offset budget = some result ∧
      f.row ∈ CompressedSchedule.rows ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) := by
  classical
  obtain ⟨signed,sw,r,d,matrix,out,hs,hr,hm,reached⟩ := AkitaRecursiveSecondCubic.file st h8 seed B spans S
    four span key (afterSecond invalid plan offset budget) (fun key => afterSecond invalid plan offset budget key (30,30)) bs f accepted
  refine ⟨signed,sw,r,d,matrix,out,?_⟩
  have copy := reached
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,handoff⟩ := copy
  rcases handoff with ⟨_,_,_,_,pass⟩ | ⟨rowEq,_,_,_,pass⟩
  · have good := (of_decide_eq_true pass).2
    obtain ⟨result,ok⟩ := Option.isSome_iff_exists.mp good
    exact ⟨result,hs,hr,hm,reached,ok,finish ok⟩
  · have good := (of_decide_eq_true pass).2
    obtain ⟨result,ok⟩ := Option.isSome_iff_exists.mp good
    have applied : terminal f.row sw out.2.1 invalid plan offset budget = some result := by rw [rowEq]; exact ok
    exact ⟨result,hs,hr,hm,reached,applied,finish applied⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRegisteredCubic
