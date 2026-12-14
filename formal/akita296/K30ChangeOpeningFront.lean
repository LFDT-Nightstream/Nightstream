import K30ChangePrefixRequests
import ProtogaLattice.Proofs.Compression.Akita.Registered.Join

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

attribute [local irreducible] CompressedTranscript.key30Bytes RegisteredReplay.rounds
  RegisteredReplay.opening CompressedVerifiedFile.read

theorem registered_iff {key : CompressedTranscript.Key} {pp ends : Ends} {bs : Bytes}
    {f : File ends} {budget : ℕ} :
    RegisteredReplay.read (statements ends) pp key budget bs = some f ↔
      Wire.read key pp ends bs = some f ∧ RegisteredReplay.rounds f = true ∧
        RegisteredReplay.opening key budget f = true := by
  unfold RegisteredReplay.read Wire.read
  split
  · rw [Option.filter_eq_some_iff, Bool.and_eq_true]
  · simp

abbrev row : ℕ × ℕ := (29, 29)
abbrev plan := AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1)

structure Front where
  root : AkitaRootVerifier.Root
  draw : AkitaRootSponge.Draw
  decoded : AkitaFoldChallengeVerifier.Decoded root
  successor : AkitaSuccessor.Checkpoint
  points : AkitaRingSwitch.Checkpoint
  leaf : AkitaStageOne.Checkpoint
  mix : AkitaStageTwoInput.Checkpoint
  cubic : AkitaStageTwoReplay.Checkpoint
  setup : AkitaStageThree.Checkpoint
  first : AkitaOrdinaryChild.Checkpoint
  signed : AkitaRecursiveFold.Checkpoint
  switch : AkitaRecursiveSecondSwitch.Switch
  range : AkitaRecursiveStageOne.Checkpoint
  input : AkitaRecursiveStageTwo.Checkpoint
  next : AkitaRecursiveCubic.Checkpoint
  batch : AkitaRecursiveHandoff.Batch
  second : AkitaRecursiveFold.Checkpoint
  points₂ : AkitaRecursiveSecondSwitch.Switch
  range₂ : AkitaRecursiveStageOne.Checkpoint
  draws₂ : AkitaRecursiveSecondRange.Draws
  resolved : AkitaRecursiveSecondCubic.Resolved

def front (key : CompressedTranscript.Key) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) : Option Front := do
  let root ← AkitaRootVerifier.read row req proof
  let draw ← AkitaReplayedRoot.draw row session root
  let decoded ← AkitaFoldChallengeVerifier.decode root draw
  let successor ← AkitaSuccessor.read decoded
  let points ← AkitaRingSwitch.read row successor
  let leaf ← AkitaStageOne.read row points
  let mix ← AkitaStageTwoInput.read root draw points (AkitaRingSwitchVerifier.publicClaim root successor points) leaf
  let cubic ← AkitaStageTwoReplay.read row mix
  let setup ← AkitaStageThree.read key row cubic
  let first ← AkitaOrdinaryChild.read row successor cubic setup
  let signed ← AkitaRecursiveFold.child row first
  let sw ← AkitaRecursiveSwitch.readAt row 1 signed
  let range ← AkitaRecursiveStageOne.read row sw
  let base ← AkitaRecursiveRelation.prepare row first sw.2
  let input ← AkitaRecursiveStageTwo.read base range
  let next ← AkitaRecursiveCubic.read row input
  let batch ← AkitaRecursiveHandoff.prepare row sw.2 next
  let second ← AkitaRecursiveFold.readAt row 2 batch.cursor batch.remaining
  let points₂ ← AkitaRecursiveSecondSwitch.read row second
  let (range₂, draws₂) ← AkitaRecursiveSecondRange.readThrough row points₂
  let matrix ← AkitaRecursiveMatrixSetup.derive 4096
  let resolved ← AkitaRecursiveSecondCubic.checkedPacked matrix row batch second points₂ range₂ draws₂
  return ⟨root, draw, decoded, successor, points, leaf, mix, cubic, setup, first, signed, sw, range,
    input, next, batch, second, points₂, range₂, draws₂, resolved⟩

attribute [local irreducible] AkitaRegisteredCubic.verify AkitaRecursiveMatrixSetup.derive
  AkitaRecursiveSecondCubic.checkedPacked AkitaV29MiddleCubic.terminal

theorem bind_some_result {α β : Type} {x : Option α} {a : α} {f : α → Option β} {y : Option β}
    (h : x = some a) (next : f a = y) : (x >>= f) = y := by rw [h]; exact next

theorem front_of_verify (key : CompressedTranscript.Key) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) (budget : ℕ)
    (ok : AkitaRegisteredCubic.verify false plan 0 budget key row session req proof = true) :
    ∃ t result, front key session req proof = some t ∧
      AkitaV29MiddleCubic.terminal row t.points₂ t.resolved.2.1 false plan 0 budget = some result ∧
      result.remaining = [] := by
  classical
  obtain ⟨second, points₂, range₂, draws₂, matrix, out, result, hp₂, hr₂, hm, reached, done, _, eof, _⟩ :=
    AkitaRegisteredJoin.registered_opening_replay key row session req proof false plan 0 budget ok
  obtain ⟨_,root,draw,decoded,succ,points,leaf,mix,two,three,first,response,sw,one,base,mix₁,c,_,_,
    hroot,hdraw,hdecoded,hsucc,hpoints,hleaf,hmix,htwo,hthree,hfirst,hresponse,hsw,hone,hbase,
    hmix₁,hc,_,_,_,handoff⟩ := reached
  rcases handoff with ⟨_,batch,hbatch,hsigned,pass⟩ | ⟨bad,_⟩
  · have check := (of_decide_eq_true pass).1
    refine ⟨⟨root,draw,decoded,succ,points,leaf,mix,two,three,first,response,sw,one,mix₁,c,
      batch,second,points₂,range₂,draws₂,out⟩, result, ?_, done, eof⟩
    unfold front
    refine bind_some_result hroot ?_
    refine bind_some_result hdraw ?_
    refine bind_some_result hdecoded ?_
    refine bind_some_result hsucc ?_
    refine bind_some_result hpoints ?_
    refine bind_some_result hleaf ?_
    refine bind_some_result hmix ?_
    refine bind_some_result htwo ?_
    refine bind_some_result hthree ?_
    refine bind_some_result hfirst ?_
    refine bind_some_result hresponse ?_
    refine bind_some_result hsw ?_
    refine bind_some_result hone ?_
    refine bind_some_result hbase ?_
    refine bind_some_result hmix₁ ?_
    refine bind_some_result hc ?_
    refine bind_some_result hbatch ?_
    refine bind_some_result hsigned ?_
    refine bind_some_result hp₂ ?_
    refine bind_some_result hr₂ ?_
    refine bind_some_result hm ?_
    refine bind_some_result check ?_
    rfl
  · exact False.elim ((by decide : row ≠ (30,30)) bad)

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.registered_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Front
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.front
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.front_of_verify

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.bind_some_result
