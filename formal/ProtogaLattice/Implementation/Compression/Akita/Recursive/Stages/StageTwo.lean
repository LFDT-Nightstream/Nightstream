import ProtogaLattice.Spec.Compression.Akita.Recursive.Relation
import ProtogaLattice.Proofs.Compression.Akita.Recursive.Stages.StageOneVerifier

/-! # First recursive child's public cubic sumcheck input

Akita d50f700 `stages/stage1.rs::verify_stage1` and `stages/stage2.rs::replay_stage2`.
The six key30 first children all take the infinity-norm, quotient-lift route.
CompressionBinary and Stage2Batch each have one work bit and eight nonce bits.
`akita-sumcheck/src/proof_stream.rs::verify_sumcheck_rounds` absorbs the mixed
public claim before receiving the first cubic message. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveStageTwo

open CompressedArgument
open AkitaStageTwoInput (draw)
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Checkpoint := AkitaStageTwoInput.Checkpoint

def read (p : AkitaRecursiveRelation.Base) (one : AkitaRecursiveStageOne.Checkpoint) : Option Checkpoint := do
  let a ← draw .compressionBinary one.state one.remaining
  let b ← draw .stageTwoBatch a.state a.remaining
  let claim := AkitaStageTwoRelation.input b.challenge one.rangeImage p.relation p.opening
  return ⟨a,b,p.opening,claim,AkitaStageOne.absorbElement b.state 0 claim⟩

attribute [local irreducible] draw AkitaStageTwoRelation.input

theorem read_iff (p : AkitaRecursiveRelation.Base) (one : AkitaRecursiveStageOne.Checkpoint) (c : Checkpoint) :
    read p one = some c ↔ draw .compressionBinary one.state one.remaining = some c.binary ∧
      draw .stageTwoBatch c.binary.state c.binary.remaining = some c.batch ∧ p.opening = c.openingClaim ∧
      AkitaStageTwoRelation.input c.batch.challenge one.rangeImage p.relation p.opening = c.inputClaim ∧
      AkitaStageOne.absorbElement c.batch.state 0 c.inputClaim = c.state := by
  cases c with | mk a b op claim state =>
    dsimp only
    constructor
    · intro ok
      obtain ⟨_,ha,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨_,hb,ok⟩ := Option.bind_eq_some_iff.mp ok
      cases ok
      exact ⟨ha,hb,rfl,rfl,rfl⟩
    · rintro ⟨ha,hb,rfl,rfl,rfl⟩
      simp [read,ha,hb]

theorem transcript (p : AkitaRecursiveRelation.Base) (one : AkitaRecursiveStageOne.Checkpoint) (c : Checkpoint)
    (h : read p one = some c) :
    one.remaining = AkitaFoldResponseNonce.leb 3 c.binary.nonce.val ++
      (AkitaFoldResponseNonce.leb 3 c.batch.nonce.val ++ c.remaining) ∧
    AkitaRingSwitch.workPasses 1 c.binary.state = true ∧ AkitaSuccessor.alphaAt c.binary.state = some c.binary.challenge ∧
    AkitaRingSwitch.workPasses 1 c.batch.state = true ∧ AkitaSuccessor.alphaAt c.batch.state = some c.batch.challenge ∧
    c.inputClaim = c.batch.challenge * one.rangeImage + p.total ∧
    AkitaStageOne.absorbElement c.batch.state 0 c.inputClaim = c.state := by
  obtain ⟨ha,hb,_,claim,state⟩ := (read_iff ..).mp h
  obtain ⟨_,xa,_,pa,ca⟩ := (AkitaStageTwoInput.draw_iff ..).mp ha
  obtain ⟨_,xb,_,pb,cb⟩ := (AkitaStageTwoInput.draw_iff ..).mp hb
  exact ⟨xa.trans (congrArg _ xb),pa,ca,pb,cb,by rw [←claim,AkitaStageTwoRelation.input,AkitaRecursiveRelation.Base.total,add_assoc],state⟩

open AkitaRecursiveRelation Compression.Lib Compression.Algebra in
theorem initial_value (row : Nat × Nat) (s : AkitaSuccessor.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint)
    (three : AkitaStageThree.Checkpoint) (b : AkitaOrdinaryChild.Checkpoint) {g : AkitaRecursiveSwitch.Shape}
    (sw : AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint) (p : AkitaRecursiveRelation.Base) (c : AkitaRecursiveStageTwo.Checkpoint)
    (child : AkitaOrdinaryChild.read row s two three = some b) (base : prepare row b sw = some p)
    (input : read p one = some c) :
    ∃ first, rows.lookup row = some first ∧ c.inputClaim = c.batch.challenge * one.rangeImage +
      (eqAt sw.tau1.point first * value 32 sw.alpha (coefficient s.payload) +
       eqAt sw.tau1.point (first+1) * value 32 sw.alpha (coefficient three.selected.commitment) +
       eqAt sw.tau1.point (first+2) * value 32 sw.alpha (coefficient b.payload) +
       eqAt sw.tau1.point (first+3) * (b.weights.1*three.prefixEval + b.weights.2*two.witness)) := by
  obtain ⟨i,atRow,total⟩ := total_from_handoff row s two three b sw p child base
  obtain ⟨_,_,_,_,_,valueEq,_⟩ := transcript p one c input
  exact ⟨i,atRow,valueEq.trans (congrArg (c.batch.challenge * one.rangeImage + ·) total)⟩

abbrev Next := CompressedTranscript.Key → (Nat × Nat) → AkitaOrdinaryChild.Checkpoint → AkitaRecursiveFold.Checkpoint →
  ((g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) → AkitaRecursiveStageOne.Checkpoint →
  AkitaRecursiveRelation.Base → Checkpoint → Bool

def afterStageOne (next : Next) : AkitaRecursiveStageOne.Next := fun key row batch response sw one =>
  (AkitaRecursiveRelation.prepare row batch sw.2).any fun p => (read p one).any (next key row batch response sw one p)

def verify (next : Next) : CompressedVerifiedFile.VerifyOpening := AkitaRecursiveStageOne.verify (afterStageOne next)

theorem child_input (next : Next) (key : CompressedTranscript.Key) (row : Nat × Nat) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (v : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (AkitaRecursiveOpening.afterBatch
      (AkitaRecursiveSwitch.afterResponse (AkitaRecursiveStageOne.afterSwitch (afterStageOne next)))) key row s t two)
      key row d s t two = some v) :
    ∃ three batch response sw one p c, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      AkitaRecursiveSwitch.readAt row 1 response = some sw ∧ AkitaRecursiveStageOne.read row sw = some one ∧
      AkitaRecursiveRelation.prepare row batch sw.2 = some p ∧ read p one = some c ∧
      next key row batch response sw one p c = true := by
  obtain ⟨three,batch,response,sw,one,ht,hb,hf,hs,ho,ok⟩ :=
    AkitaRecursiveStageOne.child_stage_one (afterStageOne next) key row d s t two v resolved
  unfold afterStageOne at ok
  cases hp : AkitaRecursiveRelation.prepare row batch sw.2 with
  | none => simp [hp] at ok
  | some p =>
    cases hc : read p one with
    | none => simp [hp,hc] at ok
    | some c => exact ⟨three,batch,response,sw,one,p,c,ht,hb,hf,hs,ho,hp,hc,by simpa [hp,hc] using ok⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveStageTwo
