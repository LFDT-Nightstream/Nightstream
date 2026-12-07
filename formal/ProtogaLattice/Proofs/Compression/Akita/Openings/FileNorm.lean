import ProtogaLattice.Proofs.Compression.Akita.Terminal.Openings.Reference
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Relation.SourceTable
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Relation.WeightTable
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Range.Integer
import ProtogaLattice.Implementation.Compression.Akita.Registered.Cubic

/-! # False field norm targets for the six registered opening routes
Akita d50f700, `stages/{physical_l2_norm,stage2}.rs` and the key30 recursive profiles. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFileNorm
open AkitaRegisteredCubic AkitaEvaluationCubic CompressedArgument CompressedPrefix
attribute [local instance] Circuit.fact_nonSquare_v1

def Middle (row : Nat × Nat) (sw : AkitaRecursiveSecondSwitch.Switch) (second : AkitaStageTwoReplay.Checkpoint)
    (budget : Nat) (signed : AkitaRecursiveFold.Checkpoint) (fourth : AkitaStageTwoReplay.Checkpoint) : Prop :=
  match row.2 with
  | 27 | 28 =>
    ∃ next thirdSigned matrix cm third, AkitaRecursiveSecondCubic.preparePackedNext row sw second = some next ∧
      AkitaRecursiveFold.readAt row 3 next.cursor next.remaining = some thirdSigned ∧ AkitaMiddleCubic.setup budget = some matrix ∧
      AkitaMiddleCubic.readThird row matrix next thirdSigned = some (cm,third) ∧
      AkitaMiddleCubic.readFourth row matrix cm third = some (signed,fourth)
  | 29 =>
    ∃ matrix t f, AkitaMiddleCubic.setupPages 128 budget = some matrix ∧
      readCubic AkitaV29MiddleCubic.third row matrix sw second = some t ∧
      readCubic AkitaV29MiddleCubic.fourth row matrix t.switch t.cubic = some f ∧ (f.signed,f.cubic) = (signed,fourth)
  | _ =>
    ∃ g h matrix t f, v30Layouts row = some (g,h) ∧ AkitaMiddleCubic.setupPages 80 budget = some matrix ∧
      readCubic g row matrix sw second = some t ∧ readCubic h row matrix t.switch t.cubic = some f ∧
      (f.signed,f.cubic) = (signed,fourth)

theorem v30_width (row : Nat × Nat) (g h : Geometry) (picked : v30Layouts row = some (g,h)) : row.2 = 30 := by
  unfold v30Layouts at picked
  split at picked <;> first | rfl | contradiction

attribute [local irreducible] AkitaMiddleCubic.terminal AkitaV29MiddleCubic.terminal v30 AkitaFifthCubic.read

theorem checkpoints (row : Nat × Nat) (sw : AkitaRecursiveSecondSwitch.Switch) (second : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (result : AkitaTerminalCheck.Response)
    (accepted : terminal row sw second invalid plan offset budget = some result) :
    ∃ s4 c4 s5 c5, Middle row sw second budget s4 c4 ∧ AkitaFifthCubic.read row s4 c4 budget = some (s5,c5) ∧
      AkitaTerminalCubicOutput.verify row s5 c5 (AkitaTerminalRawMatrix.fixed budget) invalid plan offset budget = some result := by
  suffices ∃ s c, Middle row sw second budget s c ∧ AkitaFifthCubic.verify row s c invalid plan offset budget = some result by
    obtain ⟨s,c,mid,ok⟩ := this
    obtain ⟨⟨s5,c5⟩,read,final⟩ := Option.bind_eq_some_iff.mp ok
    exact ⟨s,c,s5,c5,mid,read,final⟩
  unfold terminal at accepted
  unfold Middle
  generalize rowKey : row.2 = lane at accepted ⊢
  split at accepted
  all_goals try
    obtain ⟨n,s,m,cm,t,s4,c4,hn,hs,hm,ht,hf,last⟩ :=
      (AkitaMiddleCubic.linked row sw second invalid plan offset budget result).mp accepted
    exact ⟨s4,c4,⟨n,s,m,cm,t,hn,hs,hm,ht,hf⟩,last⟩
  · obtain ⟨m,t,f,hm,ht,hf,last⟩ := (AkitaV29MiddleCubic.linked row sw second invalid plan offset budget result).mp accepted
    exact ⟨f.signed,f.cubic,⟨m,t,f,hm,ht,hf,rfl⟩,last⟩
  · have last := accepted
    obtain ⟨g,h,m,t,f,rows,hm,ht,hf,ok⟩ := v30_linked last
    refine ⟨f.signed,f.cubic,?_,ok⟩
    rw [rowKey.symm.trans (v30_width _ _ _ rows)]
    exact ⟨g,h,m,t,f,rows,hm,ht,hf,rfl⟩

open AkitaPhysicalRoundRoots AkitaPhysicalTerminal AkitaPhysicalStageTwo AkitaTerminalPhysicalRange
  AkitaTerminalCubicOutput AkitaRecursiveStageOne Compression.Lib in
def CheckedNorm (row : Nat × Nat) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (result : AkitaTerminalCheck.Response) : Prop :=
    ∃ prior p s sw range c weight matrix product leaf cap,
      AkitaRecursiveSwitch.readAt row 5 signed = some ⟨AkitaTerminalRawRelation.priorShape,prior⟩ ∧
      AkitaTerminalRawRelation.prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 6 p.cursor p.remaining = some s ∧
      AkitaRecursiveSwitch.readAt row 6 s = some ⟨AkitaTerminalWitness.lastSwitch,sw⟩ ∧
      normCap row = some cap ∧ readProduct (equality sw.tau0.point) sw.tau1.continuation.state sw.tau1.remaining = some product ∧
      readQuartic product = some leaf ∧ readDirect leaf cap = some range ∧ leaf.point.length = 17 ∧
      AkitaTerminalHandoff.read range.batch.state range.batch.remaining
        (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c ∧
      AkitaTerminalCheck.loadMatrix budget = some matrix ∧
      AkitaTerminalRawMatrix.evaluate matrix (matrixContext p s sw) c.point = some weight ∧
      AkitaTerminalReplay.verify (AkitaTerminalHandoff.entry row sw c invalid) plan offset budget = some result ∧
      (∀ (S : Finset E) (C : Finset AkitaTerminalCheck.Ring) (fixed : AkitaTerminalDensity.Fixed)
          (ref : AkitaTerminalReference.Reference fixed budget)
          (g : AkitaTerminalGroupDensity.ScalarPath → AkitaTerminalGroupDensity.GroupPrefix),
        AkitaTerminalSourceTable.Matches fixed (AkitaTerminalHandoff.entry row sw c invalid) → S.Nonempty → C.Nonempty →
        AkitaTerminalInteger.Classified (AkitaTerminalSourceTable.witnessTable ref.source)
          (AkitaTerminalWeightTable.baseTable matrix (matrixContext p s sw) p sw.tau1.point) p sw product leaf cap range c ∨
        AkitaTerminalReference.Accounted S C fixed budget ref matrix g) ∧
      (∀ (reference : AkitaTerminalReplay.Entrance) (fixed : AkitaTerminalSourceTable.OpeningForest reference budget)
          (forest : AkitaTerminalSourceTable.OpeningForest (AkitaTerminalHandoff.entry row sw c invalid) budget),
        (AkitaTerminalHandoff.entry row sw c invalid).predecessor.tPrefix = reference.predecessor.tPrefix →
        (AkitaTerminalHandoff.entry row sw c invalid).predecessor.tDigest = reference.predecessor.tDigest →
        forest.CrossFailure fixed matrix ∨ AkitaTerminalInteger.Classified (AkitaTerminalSourceTable.witnessTable fixed.source)
          (AkitaTerminalWeightTable.baseTable matrix (matrixContext p s sw) p sw.tau1.point) p sw product leaf cap range c) ∧
      (∀ forest : AkitaTerminalSourceTable.OpeningForest (AkitaTerminalHandoff.entry row sw c invalid) budget,
        forest.BindingFailure matrix ∨ AkitaTerminalInteger.Classified (AkitaTerminalSourceTable.witnessTable forest.source)
          (AkitaTerminalWeightTable.baseTable matrix (matrixContext p s sw) p sw.tau1.point) p sw product leaf cap range c) ∧
      (∀ witness : Nat → E, c.witness = mle c.point witness →
        AkitaTerminalInteger.Classified witness
          (AkitaTerminalWeightTable.baseTable matrix (matrixContext p s sw) p sw.tau1.point) p sw product leaf cap range c) ∧
      ∀ witness baseWeight : Nat → E,
        weight + traceWeight p sw c.point = mle c.point baseWeight →
        c.witness = mle c.point witness →
        ((wordValue (leaf.remaining.take 16) : E) ≠ (physicalTables (rawTables witness baseWeight) terminalShape 64).norm 17 →
        NativeTargets (rawTables witness baseWeight) leaf cap range c (p.fields.relation sw.alpha sw.tau1.point)
          (p.fields.openingClaim sw.tau1.point)) ∧
        AkitaTerminalInteger.Classified witness baseWeight p sw product leaf cap range c

theorem cap_registered (row : Nat × Nat) (cap : Nat) (hc : AkitaTerminalPhysicalRange.normCap row = some cap) :
    row ∈ CompressedSchedule.rows := by
  unfold AkitaTerminalPhysicalRange.normCap at hc
  split at hc <;> first | decide | contradiction

open AkitaPhysicalRoundRoots AkitaPhysicalTerminal AkitaTerminalPhysicalRange in
theorem checked_norm (row : Nat × Nat) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (result : AkitaTerminalCheck.Response)
    (accepted : AkitaTerminalCubicOutput.verify row signed previous (AkitaTerminalRawMatrix.fixed budget) invalid plan offset budget = some result) :
    CheckedNorm row signed previous invalid plan offset budget result := by
  obtain ⟨prior,p,s,sw,range,c,weight,matrix,hp,prep,folded,switched,ranged,cubic,pages,evaluated,output,last⟩ :=
    AkitaTerminalRawMatrix.checked _ _ _ _ _ _ _ _ accepted
  obtain ⟨product,leaf,cap,hcap,prod,quartic,direct,hlen,rlen⟩ := read_width row sw range ranged
  have reg := cap_registered row cap hcap
  refine ⟨prior,p,s,sw,range,c,weight,matrix,product,leaf,cap,hp,prep,folded,switched,hcap,prod,quartic,direct,hlen,cubic,pages,evaluated,last,?_⟩
  have bound (witness : Nat → E) (opened : c.witness = Compression.Lib.mle c.point witness) :=
    AkitaTerminalInteger.classify_report row reg witness _ p sw product leaf cap range c prod quartic direct hlen rlen
      cubic weight (AkitaTerminalWeightTable.endpoint matrix _ p _ _ weight evaluated).symm opened output
  refine ⟨fun S C f ref g same hs hc =>
    (AkitaTerminalReference.entry_alternative S C f budget ref matrix pages g _ same hs hc).imp_left (bound _),
    fun _ fixed forest hp hd => (forest.bound_to fixed matrix pages hp hd).imp_right (bound _),
    fun forest => (forest.bound matrix pages).imp_right (bound _), bound, ?_⟩
  intro witness baseWeight weights opened
  constructor
  · intro wrong
    exact false_norm_targets witness baseWeight p sw leaf cap range c direct rlen cubic (by rwa [hlen]) weight weights opened output
  · exact AkitaTerminalInteger.classify_report row reg witness baseWeight p sw product leaf cap range c prod quartic direct hlen rlen
        cubic weight weights opened output

open Circuit Compression CompressedVerifiedFile in
theorem norm_file {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      CompressedTranscript.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (bs : Bytes) (f : File st)
    (accepted : CompressedVerifiedFile.checked st h8 seed B spans S four span key (verify invalid plan offset budget) bs = some f) :
    ∃ signed sw r d matrix out result s4 c4 s5 c5,
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (r,d) ∧ AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay (afterSecond invalid plan offset budget) (fun key => afterSecond invalid plan offset budget key (30,30))
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed sw r d matrix out ∧
      terminal f.row sw out.2.1 invalid plan offset budget = some result ∧
      Middle f.row sw out.2.1 budget s4 c4 ∧ AkitaFifthCubic.read f.row s4 c4 budget = some (s5,c5) ∧
      CheckedNorm f.row s5 c5 invalid plan offset budget result ∧
      f.row ∈ CompressedSchedule.rows ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) := by
  obtain ⟨signed,sw,r,d,matrix,out,result,hs,hr,hm,linked,terminalOk,finish⟩ :=
    AkitaRegisteredCubic.file st h8 seed B spans S four span key invalid plan offset budget bs f accepted
  obtain ⟨s4,c4,s5,c5,mid,fifth,last⟩ := checkpoints _ _ _ _ _ _ _ _ terminalOk
  exact ⟨signed,sw,r,d,matrix,out,result,s4,c4,s5,c5,hs,hr,hm,linked,terminalOk,mid,fifth,checked_norm _ _ _ _ _ _ _ _ last,finish⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaFileNorm
