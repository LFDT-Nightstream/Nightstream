import ProtogaLattice.Implementation.Compression.Akita.Recursive.SecondStage.Switch

/-!
# Checking the second recursive fold's range subproof

Akita d50f700, `stages/stage1.rs::verify_stage1`. The level-two rows have
L-infinity security and use either a quartic leaf or a binary product followed
by a quartic leaf. The equality point puts the relation coefficient bits first.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveSecondRange

open Circuit CompressedArgument CompressedTranscript CompressedVerifiedFile
open AkitaRecursiveStageOne

attribute [local instance] fact_nonSquare_v1

structure Shape where
  rounds : ℕ
  low : ℕ
  product : Bool
  deriving DecidableEq, Repr

def shape : ℕ × ℕ → Option Shape
  | (26,27) | (27,28) | (29,30) => some ⟨21,6,true⟩
  | (28,29) | (29,29) => some ⟨22,6,false⟩
  | (30,30) => some ⟨21,7,true⟩
  | _ => none

def Shape.equality (g : Shape) (tau : List E) : List E :=
  tau.drop (tau.length-g.low) ++ tau.take (tau.length-g.low)

theorem equality_length (g : Shape) (tau : List E) : (g.equality tau).length = tau.length := by
  simp [Shape.equality]

def prepare (g : Shape) (sw : AkitaRecursiveSecondSwitch.Switch) : Option LeafStart := do
  let tau := sw.2.tau0.point
  guard (tau.length = g.rounds)
  let eq := g.equality tau
  let state := sw.2.tau1.continuation.state
  let raw := sw.2.tau1.remaining
  if g.product then return .batched (← readProduct eq state raw)
  else return .direct eq state raw

def read (row : ℕ × ℕ) (sw : AkitaRecursiveSecondSwitch.Switch) : Option Checkpoint := do
  let g ← shape row
  readLeaf (← prepare g sw)

theorem verified (row : ℕ × ℕ) (sw : AkitaRecursiveSecondSwitch.Switch) (c : Checkpoint)
    (ok : read row sw = some c) :
    ∃ g, shape row = some g ∧ prepare g sw = some c.start ∧
      c.trace.rounds.length = g.rounds ∧
      AkitaSumcheckWire.Replayed leafFormat true (AkitaSumcheckWire.absorbElement c.start.state 0 c.start.claim)
        c.start.remaining c.trace.rounds c.trace.state c.trace.remaining ∧
      c.trace.remaining = element.encode c.rangeImage ++ c.remaining ∧
      AkitaFactored.finish (steps c.start.equality c.trace) c.start.claim = c.start.terminal c.rangeImage ∧
      AkitaSumcheckWire.absorbElement c.trace.state 0 c.rangeImage = c.state := by
  obtain ⟨g, selected, yes⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v, prepared, parsed⟩ := Option.bind_eq_some_iff.mp yes
  obtain ⟨start, rounds, bytes, checked, state⟩ := (readLeaf_iff v c).mp parsed
  subst v
  obtain ⟨length, replay⟩ := (AkitaSumcheckWire.readRounds_iff ..).mp rounds
  have eq : c.start.equality.length = g.rounds := by
    obtain ⟨_, test, h⟩ := Option.bind_eq_some_iff.mp prepared
    have width : sw.2.tau0.point.length = g.rounds := by
      by_contra bad
      simp [guard,bad] at test
    split at h
    · obtain ⟨p,hp,eq⟩ := Option.bind_eq_some_iff.mp h
      rw [←Option.some.inj eq]
      have same := ((readProduct_iff ..).mp hp).1
      exact (List.length_map _).trans (((AkitaSumcheckWire.readRounds_iff ..).mp same).1.trans
        ((equality_length g _).trans width))
    · rw [←Option.some.inj h]
      simpa only [LeafStart.equality,equality_length] using width
  exact ⟨g,selected,prepared,length.trans eq,replay,bytes,checked,state⟩

structure Draws where
  binary : AkitaStageTwoInput.WorkDraw
  batch : AkitaStageTwoInput.WorkDraw

def draws (c : Checkpoint) : Option Draws := do
  let binary ← AkitaStageTwoInput.draw .compressionBinary c.state c.remaining
  let batch ← AkitaStageTwoInput.draw .stageTwoBatch binary.state binary.remaining
  return ⟨binary,batch⟩

theorem draws_iff (c : Checkpoint) (d : Draws) :
    draws c = some d ↔
      AkitaStageTwoInput.draw .compressionBinary c.state c.remaining = some d.binary ∧
      AkitaStageTwoInput.draw .stageTwoBatch d.binary.state d.binary.remaining = some d.batch := by
  cases d
  simp [draws,Option.bind_eq_some_iff]

def readThrough (row : ℕ × ℕ) (sw : AkitaRecursiveSecondSwitch.Switch) : Option (Checkpoint × Draws) := do
  let c ← read row sw
  return (c,← draws c)

theorem readThrough_iff (row : ℕ × ℕ) (sw : AkitaRecursiveSecondSwitch.Switch)
    (c : Checkpoint) (d : Draws) :
    readThrough row sw = some (c,d) ↔ read row sw = some c ∧ draws c = some d := by
  simp [readThrough,Option.bind_eq_some_iff]

abbrev OrdinaryNext := Key → (ℕ × ℕ) → AkitaRecursiveHandoff.Batch →
  AkitaRecursiveFold.Checkpoint → AkitaRecursiveSecondSwitch.Switch → Checkpoint → Draws → Bool

abbrev ExtensionNext := Key → AkitaRecursiveExtension.Batch →
  AkitaRecursiveFold.Checkpoint → AkitaRecursiveSecondSwitch.Switch → Checkpoint → Draws → Bool

def ordinary (next : OrdinaryNext) : AkitaRecursiveSecondSwitch.OrdinaryNext :=
  fun key row batch signed sw => ((readThrough row sw).map (fun p => next key row batch signed sw p.1 p.2)).getD false

def extension (next : ExtensionNext) : AkitaRecursiveSecondSwitch.ExtensionNext :=
  fun key batch signed sw => ((readThrough (30,30) sw).map (fun p => next key batch signed sw p.1 p.2)).getD false

def verify (regular : OrdinaryNext) (trace : ExtensionNext) : VerifyOpening :=
  AkitaRecursiveSecondSwitch.verify (ordinary regular) (extension trace)

theorem ordinary_iff (next : OrdinaryNext) (key : Key) (row : ℕ × ℕ)
    (batch : AkitaRecursiveHandoff.Batch) (signed : AkitaRecursiveFold.Checkpoint) (sw : AkitaRecursiveSecondSwitch.Switch) :
    ordinary next key row batch signed sw = true ↔
      ∃ c d, readThrough row sw = some (c,d) ∧ next key row batch signed sw c d = true := by
  unfold ordinary
  cases readThrough row sw with
  | none => simp
  | some pair => cases pair; simp

theorem extension_iff (next : ExtensionNext) (key : Key)
    (batch : AkitaRecursiveExtension.Batch) (signed : AkitaRecursiveFold.Checkpoint) (sw : AkitaRecursiveSecondSwitch.Switch) :
    extension next key batch signed sw = true ↔
      ∃ c d, readThrough (30,30) sw = some (c,d) ∧ next key batch signed sw c d = true := by
  unfold extension
  cases readThrough (30,30) sw with
  | none => simp
  | some pair => cases pair; simp

theorem reached_range (regular : OrdinaryNext) (trace : ExtensionNext) (key : Key)
    (row : ℕ × ℕ) (session : Bytes) (requests : Fin 3 → OpeningRequest) (proof : Bytes)
    (signed : AkitaRecursiveFold.Checkpoint)
    (reached : AkitaRecursiveFile.Reached (AkitaRecursiveSecondSwitch.ordinary (ordinary regular))
      (AkitaRecursiveSecondSwitch.extension (extension trace)) key row session requests proof signed) :
    ∃ sw c d, AkitaRecursiveSecondSwitch.read row signed = some sw ∧ readThrough row sw = some (c,d) := by
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,handoff⟩ := reached
  rcases handoff with ⟨_,batch,_,_,pass⟩ | ⟨selected,batch,_,_,pass⟩
  · obtain ⟨sw,checked,next⟩ := (AkitaRecursiveSecondSwitch.ordinary_iff ..).mp pass
    obtain ⟨c,d,parsed,_⟩ := (ordinary_iff ..).mp next
    exact ⟨sw,c,d,checked,parsed⟩
  · obtain ⟨sw,checked,next⟩ := (AkitaRecursiveSecondSwitch.extension_iff ..).mp pass
    obtain ⟨c,d,parsed,_⟩ := (extension_iff ..).mp next
    exact ⟨sw,c,d,selected ▸ checked,selected ▸ parsed⟩

theorem file {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : Key)
    (regular : OrdinaryNext) (trace : ExtensionNext) (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key (verify regular trace) bs = some f) :
    ∃ signed sw c d,
      AkitaRecursiveFile.Reached (AkitaRecursiveSecondSwitch.ordinary (ordinary regular))
        (AkitaRecursiveSecondSwitch.extension (extension trace)) key f.row f.draws.sessionBytes
        (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed ∧
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧ readThrough f.row sw = some (c,d) := by
  obtain ⟨signed,reached⟩ := AkitaRecursiveFile.file st h8 seed B spans S four span key
    (AkitaRecursiveSecondSwitch.ordinary (ordinary regular)) (AkitaRecursiveSecondSwitch.extension (extension trace)) bs f ok
  obtain ⟨sw,c,d,switched,checked⟩ := reached_range regular trace key f.row f.draws.sessionBytes _ _ signed reached
  exact ⟨signed,sw,c,d,reached,switched,checked⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveSecondRange
