import ProtogaLattice.Implementation.Compression.Akita.Recursive.Cubic

/-! # Second recursive fold with a singleton coefficient-packed opening

Akita d50f700 `fold/suffix.rs::{verify_suffix,prepare_fold_replay}` carries the
outer commitment from the preceding ring switch. This is the ordinary setup path
with no inherited setup batch at level one. With no setup-prefix group,
`verify_coefficient_packing_suffix_prefix` absorbs the cubic point and witness.
The proof supplies a new opening payload. `akita-types::row_coefficients` returns
one for a singleton. (30,30) uses the extension evaluation-trace prefix instead. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveHandoff

open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

def arity (row : Nat × Nat) : Option Nat :=
  if row = (30,30) then none else (AkitaRecursiveStageOne.route row).map AkitaRecursiveStageOne.Route.variables

theorem registered : CompressedSchedule.rows.map arity = [some 24,some 24,some 25,some 25,some 24,none] := by decide

def outer : (kind : AkitaRecursiveSwitch.Successor) → AkitaRecursiveSwitch.Payload kind → Option AkitaRootPayload.Payload
  | .outer32,p => some p.1
  | _,_ => none

def batchCursor (c : AkitaRecursiveCubic.Checkpoint) (payload : AkitaRootPayload.Payload) : AkitaOrdinaryChild.Cursor :=
  let publicPoint := c.point.foldl AkitaOrdinaryChild.Cursor.element ⟨c.state,2⟩
  AkitaOrdinaryChild.payloadState (publicPoint.element c.witness) payload

structure Batch where
  group : AkitaOrdinaryChild.Group
  openingPayload : AkitaRootPayload.Payload
  cursor : AkitaOrdinaryChild.Cursor
  remaining : Bytes

def prepare (row : Nat × Nat) {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g)
    (c : AkitaRecursiveCubic.Checkpoint) : Option Batch := do
  guard (arity row = some c.point.length)
  let cm ← outer g.successor sw.payload
  let (p,tail) ← AkitaRootPayload.read c.remaining
  return ⟨⟨c.point,c.witness,cm⟩,p,batchCursor c p,tail⟩

attribute [local irreducible] AkitaRootPayload.read outer batchCursor

theorem prepare_iff (row : Nat × Nat) {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g)
    (c : AkitaRecursiveCubic.Checkpoint) (m : Batch) : prepare row sw c = some m ↔
    arity row = some c.point.length ∧ outer g.successor sw.payload = some m.group.commitment ∧
    m.group.point = c.point ∧ m.group.claim = c.witness ∧
    c.remaining = CompressedProfile.coefficients.encode m.openingPayload ++ m.remaining ∧
    batchCursor c m.openingPayload = m.cursor := by
  rcases m with ⟨⟨pt,w,cm⟩,p,st,tail⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨_,h,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,hs,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,hp,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    have fit : arity row = some c.point.length := by by_contra bad; simp [guard,bad] at h
    exact ⟨fit,hs,rfl,rfl,(AkitaRootPayload.read_iff ..).mp hp,rfl⟩
  · rintro ⟨h,hs,rfl,rfl,bytes,rfl⟩
    simp [prepare,h,hs,(AkitaRootPayload.read_iff ..).mpr bytes]

theorem outer_bytes (kind : AkitaRecursiveSwitch.Successor) (p : AkitaRecursiveSwitch.Payload kind)
    (cm : AkitaRootPayload.Payload) (h : outer kind p = some cm) :
    (AkitaRecursiveSwitch.payloadCodec kind).encode p = CompressedProfile.coefficients.encode cm := by
  cases kind <;> simp only [outer] at h <;> cases h
  change CompressedProfile.coefficients.encode p.1 ++ p.2.val = _
  have empty : p.2.val = [] := List.length_eq_zero_iff.mp p.2.property
  rw [empty,List.append_nil]

theorem inherited (row : Nat × Nat) (previous : AkitaRecursiveFold.Checkpoint)
    {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g) (c : AkitaRecursiveCubic.Checkpoint)
    (m : Batch) (decoded : AkitaRecursiveSwitch.readAt row 1 previous = some ⟨g,sw⟩)
    (prepared : prepare row sw c = some m) :
    ∃ tail, previous.remaining = CompressedProfile.coefficients.encode m.group.commitment ++ tail ∧
      m.group.point = c.point ∧ m.group.claim = c.witness := by
  obtain ⟨shape,read⟩ := (AkitaRecursiveSwitch.readAt_iff ..).mp decoded
  obtain ⟨_,cm,point,claim,_⟩ := (prepare_iff ..).mp prepared
  have source := (AkitaRecursiveSwitch.transcript row 0 g previous sw shape read).1
  rw [outer_bytes g.successor sw.payload _ cm] at source
  exact ⟨_,source,point,claim⟩

abbrev Next := CompressedTranscript.Key → (Nat × Nat) → Batch → AkitaRecursiveFold.Checkpoint → Bool

/-- The resolver supplies the first child's matrix, packing and compression linear weight.
The continuation receives the singleton second-child statement and its signed response. -/
def resolve (linear : AkitaRecursiveCubic.Resolve) (next : Next) : AkitaRecursiveCubic.Resolve :=
  fun key row first response sw one p input c => do
    let l ← linear key row first response sw one p input c
    let m ← prepare row sw.2 c
    let signed ← AkitaRecursiveFold.readAt row 2 m.cursor m.remaining
    guard (next key row m signed)
    return l

def verify (linear : AkitaRecursiveCubic.Resolve) (next : Next) : CompressedVerifiedFile.VerifyOpening :=
  AkitaRecursiveCubic.verify (resolve linear next)

theorem resolve_iff (linear : AkitaRecursiveCubic.Resolve) (next : Next) (key : CompressedTranscript.Key)
    (row : Nat × Nat) (first : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (input : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint)
    (l : E) : resolve linear next key row first response sw one p input c = some l ↔
    linear key row first response sw one p input c = some l ∧ ∃ m signed, prepare row sw.2 c = some m ∧
      AkitaRecursiveFold.readAt row 2 m.cursor m.remaining = some signed ∧ next key row m signed = true := by
  simp [resolve,Option.bind_eq_some_iff]

theorem checked (linear : AkitaRecursiveCubic.Resolve) (next : Next) (key : CompressedTranscript.Key)
    (row : Nat × Nat) (first : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) :
    AkitaRecursiveCubic.afterInput (resolve linear next) key row first response sw one p mix = true ↔
      ∃ c b l m signed, AkitaRecursiveCubic.read row mix = some c ∧
        AkitaRecursiveCubic.binary row mix.binary.challenge one.point c.point = some b ∧
        linear key row first response sw one p mix c = some l ∧ c.outputClaim =
          AkitaStageTwoRelation.output mix.batch.challenge (Compression.Lib.eqEval one.point c.point) l b c.witness ∧
        prepare row sw.2 c = some m ∧ AkitaRecursiveFold.readAt row 2 m.cursor m.remaining = some signed ∧
        next key row m signed = true := by
  rw [AkitaRecursiveCubic.checked]
  constructor
  · rintro ⟨c,b,l,hc,hb,h,eq⟩
    obtain ⟨hl,m,signed,hm,hs,hn⟩ := (resolve_iff ..).mp h
    exact ⟨c,b,l,m,signed,hc,hb,hl,eq,hm,hs,hn⟩
  · rintro ⟨c,b,l,m,signed,hc,hb,hl,eq,hm,hs,hn⟩
    exact ⟨c,b,l,hc,hb,(resolve_iff ..).mpr ⟨hl,m,signed,hm,hs,hn⟩,eq⟩

theorem response_bytes (row : Nat × Nat) {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g)
    (c : AkitaRecursiveCubic.Checkpoint) (m : Batch) (signed : AkitaRecursiveFold.Checkpoint)
    (prepared : prepare row sw c = some m) (ok : AkitaRecursiveFold.readAt row 2 m.cursor m.remaining = some signed) :
    ∃ levels level, AkitaRecursiveFold.schedule row = some levels ∧ levels[1]? = some level ∧
      signed.draws.map AkitaRecursiveFold.Drawn.group = level.groups ∧
      c.remaining = CompressedProfile.coefficients.encode m.openingPayload ++
        (AkitaFoldResponseNonce.leb 3 signed.responseNonce.val ++ (AkitaFoldResponseNonce.leb 3 signed.workNonce ++ signed.remaining)) ∧
      AkitaRingSwitch.workPasses level.workBits
        (AkitaRecursiveFold.afterWork (batchCursor c m.openingPayload) signed.responseNonce signed.workNonce) = true := by
  obtain ⟨_,_,_,_,payload,st⟩ := (prepare_iff ..).mp prepared
  obtain ⟨levels,level,rows,atLevel,groups,nonces,work⟩ := AkitaRecursiveFold.selected_response row 1 _ _ _ ok
  exact ⟨levels,level,rows,atLevel,groups,payload.trans (congrArg _ nonces),st ▸ work⟩

theorem second_response (linear : AkitaRecursiveCubic.Resolve) (next : Next) (key : CompressedTranscript.Key)
    (row : Nat × Nat) {r : AkitaRootVerifier.Root} (d : AkitaFoldChallengeVerifier.Decoded r)
    (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) (v : E)
    (ok : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (AkitaRecursiveOpening.afterBatch
      (AkitaRecursiveSwitch.afterResponse (AkitaRecursiveStageOne.afterSwitch (AkitaRecursiveStageTwo.afterStageOne
        (AkitaRecursiveCubic.afterInput (resolve linear next)))))) key row s t two) key row d s t two = some v) :
    ∃ three batch response sw one p mix c b l m signed, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      AkitaRecursiveSwitch.readAt row 1 response = some sw ∧ AkitaRecursiveStageOne.read row sw = some one ∧
      AkitaRecursiveRelation.prepare row batch sw.2 = some p ∧ AkitaRecursiveStageTwo.read p one = some mix ∧
      AkitaRecursiveCubic.read row mix = some c ∧ AkitaRecursiveCubic.binary row mix.binary.challenge one.point c.point = some b ∧
      linear key row batch response sw one p mix c = some l ∧
      c.outputClaim = AkitaStageTwoRelation.output mix.batch.challenge (Compression.Lib.eqEval one.point c.point) l b c.witness ∧
      prepare row sw.2 c = some m ∧ AkitaRecursiveFold.readAt row 2 m.cursor m.remaining = some signed ∧
      next key row m signed = true := by
  obtain ⟨three,batch,response,sw,one,p,mix,c,b,l,ht,hb,hf,hs,ho,hp,hm,hc,hbin,hr,eqn⟩ :=
    AkitaRecursiveCubic.child_cubic (resolve linear next) key row d s t two v ok
  obtain ⟨hv,m,signed,prep,decoded,last⟩ := (resolve_iff ..).mp hr
  exact ⟨three,batch,response,sw,one,p,mix,c,b,l,m,signed,ht,hb,hf,hs,ho,hp,hm,hc,hbin,hv,eqn,prep,decoded,last⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveHandoff
