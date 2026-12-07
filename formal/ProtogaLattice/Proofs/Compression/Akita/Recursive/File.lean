import ProtogaLattice.Implementation.Compression.Akita.Recursive.Extension

/-! # The second signed response reached from a checked kind-15 file

Akita d50f700 `fold/suffix.rs::prepare_fold_replay` selects coefficient packing or the
extension-opening reduction. Both paths pass the unread proof to their supplied continuation. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveFile

open Circuit CompressedArgument CompressedTranscript CompressedVerifiedFile
attribute [local instance] fact_nonSquare_v1

def Handoff (ordinary : AkitaRecursiveHandoff.Next) (extension : AkitaRecursiveExtension.Next)
    (key : Key) (row : Nat × Nat) {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g)
    (c : AkitaRecursiveCubic.Checkpoint) (signed : AkitaRecursiveFold.Checkpoint) : Prop :=
  (row ≠ (30,30) ∧ ∃ m, AkitaRecursiveHandoff.prepare row sw c = some m ∧
    AkitaRecursiveFold.readAt row 2 m.cursor m.remaining = some signed ∧ ordinary key row m signed = true) ∨
  (row = (30,30) ∧ ∃ m, AkitaRecursiveExtension.prepare sw c = some m ∧
    AkitaRecursiveFold.readAt row 2 m.cursor m.remaining = some signed ∧ extension key m signed = true)

attribute [local irreducible] AkitaRecursiveLinear.fixed AkitaRecursiveHandoff.prepare
  AkitaRecursiveExtension.prepare AkitaRecursiveFold.readAt

theorem extension_resolved (linear : AkitaRecursiveCubic.Resolve) (next : AkitaRecursiveExtension.Next) (key : Key)
    (row : Nat × Nat) (first : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (base : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (l : E)
    (selected : row = (30,30)) :
    AkitaRecursiveExtension.resolve linear next key row first response sw one base mix c = some l ↔
    linear key row first response sw one base mix c = some l ∧ ∃ m signed, AkitaRecursiveExtension.prepare sw.2 c = some m ∧
      AkitaRecursiveFold.readAt row 2 m.cursor m.remaining = some signed ∧ next key m signed = true := by
  simp [AkitaRecursiveExtension.resolve,selected,Option.bind_eq_some_iff]

theorem continued (ordinary : AkitaRecursiveHandoff.Next) (extension : AkitaRecursiveExtension.Next) (key : Key)
    (row : Nat × Nat) (first : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (base : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (l : E)
    (ok : AkitaRecursiveExtension.dispatch ordinary extension key row first response sw one base mix c = some l) :
    AkitaRecursiveLinear.fixed key row first response sw one base mix c = some l ∧
      ∃ signed, Handoff ordinary extension key row sw.2 c signed := by
  unfold AkitaRecursiveExtension.dispatch at ok
  split at ok
  · rename_i h
    obtain ⟨hl,m,signed,hm,hs,hn⟩ := (extension_resolved AkitaRecursiveLinear.fixed extension key row first response sw one base mix c l h).mp ok
    exact ⟨hl,signed,Or.inr ⟨h,m,hm,hs,hn⟩⟩
  · rename_i h
    obtain ⟨hl,m,signed,hm,hs,hn⟩ := (AkitaRecursiveHandoff.resolve_iff ..).mp ok
    exact ⟨hl,signed,Or.inl ⟨h,m,hm,hs,hn⟩⟩

def Reached (ordinary : AkitaRecursiveHandoff.Next) (extension : AkitaRecursiveExtension.Next) (key : Key)
    (row : Nat × Nat) (session : Bytes) (requests : Fin 3 → OpeningRequest) (proof : Bytes)
    (signed : AkitaRecursiveFold.Checkpoint) : Prop :=
  (requests 0).commitment = key.commitment.2.val ∧
  ∃ root draw decoded successor points rootStage rootMix two three first response sw one base mix c b l,
    AkitaRootVerifier.read row requests proof = some root ∧ AkitaReplayedRoot.draw row session root = some draw ∧
    AkitaFoldChallengeVerifier.decode root draw = some decoded ∧ AkitaSuccessor.read decoded = some successor ∧
    AkitaRingSwitch.read row successor = some points ∧ AkitaStageOne.read row points = some rootStage ∧
    AkitaStageTwoInput.read root draw points (AkitaRingSwitchVerifier.publicClaim root successor points) rootStage = some rootMix ∧
    AkitaStageTwoReplay.read row rootMix = some two ∧ AkitaStageThree.read key row two = some three ∧
    AkitaOrdinaryChild.read row successor two three = some first ∧ AkitaRecursiveFold.child row first = some response ∧
    AkitaRecursiveSwitch.readAt row 1 response = some sw ∧ AkitaRecursiveStageOne.read row sw = some one ∧
    AkitaRecursiveRelation.prepare row first sw.2 = some base ∧ AkitaRecursiveStageTwo.read base one = some mix ∧
    AkitaRecursiveCubic.read row mix = some c ∧ AkitaRecursiveCubic.binary row mix.binary.challenge one.point c.point = some b ∧
    AkitaRecursiveLinear.fixed key row first response sw one base mix c = some l ∧
    c.outputClaim = AkitaStageTwoRelation.output mix.batch.challenge (Compression.Lib.eqEval one.point c.point) l b c.witness ∧
    Handoff ordinary extension key row sw.2 c signed

theorem opening (ordinary : AkitaRecursiveHandoff.Next) (extension : AkitaRecursiveExtension.Next) (key : Key)
    (row : Nat × Nat) (session : Bytes) (requests : Fin 3 → OpeningRequest) (proof : Bytes)
    (ok : AkitaRecursiveExtension.verify ordinary extension key row session requests proof = true) :
    ∃ signed, Reached ordinary extension key row session requests proof signed := by
  let resolver := AkitaRecursiveExtension.dispatch ordinary extension
  let next := AkitaRecursiveOpening.afterBatch (AkitaRecursiveSwitch.afterResponse
    (AkitaRecursiveStageOne.afterSwitch (AkitaRecursiveStageTwo.afterStageOne (AkitaRecursiveCubic.afterInput resolver))))
  let matrix := AkitaOrdinaryRoot.relation (AkitaOrdinarySetup.prepare next)
  change AkitaRegisteredWeights.fixed matrix key row session requests proof = true at ok
  obtain ⟨_,_,hkey,root,draw,decoded,s,t,stage,input,hr,hd,_,hc,hs,ht,hst,hi,two,h2,_,_,v,_,_,_,hm,_,_⟩ :=
    (AkitaRegisteredWeights.accepted matrix key row session requests proof).mp ok
  obtain ⟨three,first,response,sw,one,base,mix,c,b,l,h3,hf,hres,hsw,hone,hbase,hmix,hrc,hb,hl,eq⟩ :=
    AkitaRecursiveCubic.child_cubic resolver key row decoded s t two v hm
  obtain ⟨fixed,signed,handoff⟩ := continued ordinary extension key row first response sw one base mix c l hl
  exact ⟨signed,hkey,root,draw,decoded,s,t,stage,input,two,three,first,response,sw,one,base,mix,c,b,l,
    hr,hd,hc,hs,ht,hst,hi,h2,h3,hf,hres,hsw,hone,hbase,hmix,hrc,hb,fixed,eq,handoff⟩

theorem file {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : Key)
    (ordinary : AkitaRecursiveHandoff.Next) (extension : AkitaRecursiveExtension.Next) (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key (AkitaRecursiveExtension.verify ordinary extension) bs = some f) :
    ∃ signed, Reached ordinary extension key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key)
      f.arg.opening.2.val signed := by
  have pass := (Option.filter_eq_some_iff.mp ok).2
  simp only [CompressedVerifiedFile.accepted,Bool.and_eq_true] at pass
  exact opening ordinary extension key f.row f.draws.sessionBytes _ _ pass.2

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveFile
