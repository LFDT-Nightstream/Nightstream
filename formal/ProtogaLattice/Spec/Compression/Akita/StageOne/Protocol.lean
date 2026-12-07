import ProtogaLattice.Implementation.Compression.Akita.StageOne.Rounds
import ProtogaLattice.Implementation.Compression.Akita.Digits.Range
import ProtogaLattice.Spec.Compression.Akita.Factorization.Relation

/-!
# Accepted root digit-range leaf

At d50f700 each standard key30 root selects the infinity-norm route and a
basis-eight digit plan. `stages/stage1.rs::verify` starts at zero, permutes the
last seven Tau0 coordinates to the front, and checks the final normalized claim
against the quartic on the transmitted range image.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageOne

open CompressedArgument CompressedPrefix
attribute [local instance] Circuit.fact_nonSquare_v1

def equalityPoint (tau0 : List E) := tau0.drop (tau0.length-7) ++ tau0.take (tau0.length-7)

theorem equalityPoint_length (tau0 : List E) : (equalityPoint tau0).length = tau0.length := by
  simp [equalityPoint]

def steps (tau0 : List E) (rounds : List Round) : List (AkitaFactored.Step E 4) :=
  (equalityPoint tau0).zipWith (fun tau r => (tau,r.body,r.challenge)) rounds

structure Checkpoint where
  trace : Trace
  outputClaim : E
  rangeImage : E
  remaining : Bytes
  state : Array UInt64

def Checkpoint.rounds (c : Checkpoint) := c.trace.rounds
def Checkpoint.point (c : Checkpoint) := c.rounds.map Round.challenge

/-- The continuation is in absorb mode at byte 16 after the terminal extension element. -/
def read (row : ℕ × ℕ) (t : AkitaRingSwitch.Checkpoint) : Option Checkpoint := do
  let g ← AkitaRingSwitch.shape row
  guard (t.tau0.length = g.tau0Vars ∧ 7 ≤ t.tau0.length)
  let trace ← readRounds g.tau0Vars true t.continuation.state t.remaining
  let (image,tail) ← readFixed element trace.remaining
  let claim := AkitaFactored.finish (steps t.tau0 trace.rounds) 0
  guard (claim = AkitaDigitRange.leaf image)
  return ⟨trace,claim,image,tail,absorbElement trace.state 0 image⟩

attribute [local irreducible] readRounds readFixed AkitaFactored.finish AkitaRingSwitch.shape AkitaDigitRange.leaf

theorem read_iff (row : ℕ × ℕ) (t : AkitaRingSwitch.Checkpoint) (c : Checkpoint) :
    read row t = some c ↔ ∃ g, AkitaRingSwitch.shape row = some g ∧
      (t.tau0.length = g.tau0Vars ∧ 7 ≤ t.tau0.length) ∧
      readRounds g.tau0Vars true t.continuation.state t.remaining = some c.trace ∧
      c.trace.remaining = element.encode c.rangeImage ++ c.remaining ∧
      AkitaFactored.finish (steps t.tau0 c.rounds) 0 = c.outputClaim ∧
      c.outputClaim = AkitaDigitRange.leaf c.rangeImage ∧
      absorbElement c.trace.state 0 c.rangeImage = c.state := by
  rcases c with ⟨trace,claim,image,tail,state⟩
  dsimp only [Checkpoint.rounds]
  constructor
  · intro ok
    obtain ⟨g,reg,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,width,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,chain,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,terminal,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,checked,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    have dims : t.tau0.length = g.tau0Vars ∧ 7 ≤ t.tau0.length := by by_contra h; simp [guard,h] at width
    have passed : AkitaFactored.finish (steps t.tau0 trace.rounds) 0 = AkitaDigitRange.leaf image := by
      by_contra h; simp [guard,h] at checked
    exact ⟨g,reg,dims,chain,(readFixed_iff ..).mp terminal,rfl,passed,rfl⟩
  · rintro ⟨g,reg,dims,chain,bytes,rfl,passed,rfl⟩
    have terminal := (readFixed_iff element trace.remaining tail image).mpr bytes
    simp only [read,reg,guard,ite_eq_left dims,pure,Option.bind_eq_bind,Option.bind_some,chain,terminal,
      ite_eq_left passed]

theorem verified (row : ℕ × ℕ) (t : AkitaRingSwitch.Checkpoint) (c : Checkpoint)
    (accepted : read row t = some c) :
    c.rounds.length = t.tau0.length ∧ (steps t.tau0 c.rounds).length = t.tau0.length ∧
    Replayed true t.continuation.state t.remaining c.rounds c.trace.state c.trace.remaining ∧
    AkitaFactored.finish (steps t.tau0 c.rounds) 0 = AkitaDigitRange.leaf c.rangeImage := by
  obtain ⟨_,_,⟨width,_⟩,parsed,_,output,terminal,_⟩ := (read_iff ..).mp accepted
  obtain ⟨count,chain⟩ := (readRounds_iff ..).mp parsed
  have same : c.rounds.length = t.tau0.length := count.trans width.symm
  exact ⟨same,by simp [steps,equalityPoint_length,same],chain,output.trans terminal⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaStageOne
