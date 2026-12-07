import ProtogaLattice.Spec.Compression.Akita.StageThree.Protocol

/-!
# First recursive child of the ordinary key30 root

Akita d50f700 `fold/suffix.rs::{prepare_fold_replay,suffix_commitment_payloads}` passes the
Stage 3 setup-prefix opening first, then the Stage 2 witness opening. The relation uses the
final commitment group first. All six first children take the coefficient-packing branch
and receive 32 opening-payload coefficients before the level-one evaluation-batch draw.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaOrdinaryChild

open CompressedArgument CompressedPrefix
attribute [local instance] Circuit.fact_nonSquare_v1

structure Group where
  point : List E
  claim : E
  commitment : AkitaRootPayload.Payload

structure Statement where
  setup : Group
  witness : Group

def statement (s : AkitaSuccessor.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint)
    (three : AkitaStageThree.Checkpoint) : Statement :=
  ⟨⟨three.point,three.prefixEval,three.selected.commitment⟩,⟨two.point,two.witness,s.payload⟩⟩

def Statement.messages (m : Statement) : List E :=
  m.setup.point ++ m.witness.point ++ [m.setup.claim,m.witness.claim]

def Statement.relationCommitments (m : Statement) : AkitaRootPayload.Payload × AkitaRootPayload.Payload :=
  (m.witness.commitment,m.setup.commitment)

def Statement.target (m : Statement) (weights : E × E) : E :=
  weights.1*m.setup.claim + weights.2*m.witness.claim

structure Cursor where
  state : Array UInt64
  lane : Nat

def Cursor.word (c : Cursor) (w : UInt64) : Cursor :=
  if c.lane = 17 then ⟨(Keccak.keccakF c.state).set! 0 w,1⟩
  else ⟨c.state.set! c.lane w,c.lane+1⟩

def Cursor.element (c : Cursor) (v : E) : Cursor :=
  (c.word v.re.val.toUInt64).word v.im.val.toUInt64

def publicState (start : Array UInt64) (m : Statement) : Cursor :=
  m.messages.foldl Cursor.element ⟨start,2⟩

def payloadState (c : Cursor) (p : AkitaRootPayload.Payload) : Cursor :=
  (List.finRange 32).foldl (fun s i => s.word (p i).val.toUInt64) c

def workState (c : Cursor) (nonce : Fin 512) := Keccak.keccakF (c.word nonce.val.toUInt64).state

def weightsAt (state : Array UInt64) : Option (E × E) := do
  let [a,b] ← AkitaRingSwitch.decodePoint 2 6 ((Keccak.rateBytes 56 state).drop 8) | none
  return (a,b)

theorem pool_width : AkitaRingSwitch.poolWords 2 = some 6 := by decide

structure Checkpoint where
  groups : Statement
  payload : AkitaRootPayload.Payload
  nonce : Fin 512
  weights : E × E
  state : Array UInt64
  remaining : Bytes

def Checkpoint.target (c : Checkpoint) := c.groups.target c.weights
def Checkpoint.continuation (c : Checkpoint) : AkitaFoldResponse.Stream := ⟨c.state,56⟩

def Fits (row : ℕ × ℕ) (two : AkitaStageTwoReplay.Checkpoint) (three : AkitaStageThree.Checkpoint) : Prop :=
  AkitaStageThree.schedule.lookup row = some (three.selected.slot,three.selected.ringDimension) ∧
  three.point.length = three.selected.slot.rounds ∧
  two.point.length = (if row = (30,30) then 29 else 28) ∧ three.state.size = 25

instance (row : ℕ × ℕ) (two : AkitaStageTwoReplay.Checkpoint) (three : AkitaStageThree.Checkpoint) :
    Decidable (Fits row two three) := by unfold Fits; infer_instance

def read (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint)
    (three : AkitaStageThree.Checkpoint) : Option Checkpoint := do
  guard (Fits row two three)
  let m := statement s two three
  let (p,rest) ← AkitaRootPayload.read three.remaining
  let (n,tail) ← AkitaFoldResponseNonce.read 512 rest
  let work := workState (payloadState (publicState three.state m) p) n
  guard (AkitaRingSwitch.workPasses 2 work = true)
  let weights ← weightsAt work
  return ⟨m,p,n,weights,work,tail⟩

attribute [local irreducible] workState payloadState publicState weightsAt AkitaFoldResponseNonce.read AkitaRootPayload.read

theorem read_iff (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint)
    (three : AkitaStageThree.Checkpoint) (c : Checkpoint) :
    read row s two three = some c ↔ Fits row two three ∧ c.groups = statement s two three ∧
      three.remaining = CompressedProfile.coefficients.encode c.payload ++
        (AkitaFoldResponseNonce.leb 3 c.nonce.val ++ c.remaining) ∧
      workState (payloadState (publicState three.state c.groups) c.payload) c.nonce = c.state ∧
      AkitaRingSwitch.workPasses 2 c.state = true ∧ weightsAt c.state = some c.weights := by
  cases c with | mk m p n w state tail =>
    dsimp only
    constructor
    · intro ok
      obtain ⟨_,fits,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨⟨_,_⟩,payload,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨⟨_,_⟩,nonce,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨_,work,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨_,weights,ok⟩ := Option.bind_eq_some_iff.mp ok
      cases ok
      refine ⟨?_,rfl,((AkitaRootPayload.read_iff ..).mp payload).trans
        (congrArg (_ ++ ·) ((AkitaFoldResponseNonce.read_iff 512 (by decide) ..).mp nonce)),rfl,?_,weights⟩
      · by_contra bad
        simp [guard,bad] at fits
      · by_contra bad
        simp_all [guard]
    · rintro ⟨fits,rfl,bytes,rfl,work,weights⟩
      have hn := (AkitaFoldResponseNonce.read_iff 512 (by decide) (AkitaFoldResponseNonce.leb 3 n.val ++ tail) tail n).mpr rfl
      have hp := (AkitaRootPayload.read_iff ..).mpr bytes
      simp [read,guard,fits,hp,hn,work,weights]

def verify (next : Checkpoint → Bool) (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (three : AkitaStageThree.Checkpoint) : Bool :=
  (read row s two three).any next

theorem verify_iff (next : Checkpoint → Bool) (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (three : AkitaStageThree.Checkpoint) :
    verify next row s two three = true ↔ ∃ c, read row s two three = some c ∧ next c = true := by
  cases h : read row s two three <;> simp [verify,h]

theorem linked (key : CompressedTranscript.Key) (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (three : AkitaStageThree.Checkpoint) (c : Checkpoint)
    (setup : AkitaStageThree.read key row two = some three) (ok : read row s two three = some c) :
    ∃ registry, AkitaStageThree.registryCodec.encode registry = key.setupPrefixes.2.val ∧
      c.groups.relationCommitments = (s.payload,three.selected.slot.commitment registry) ∧
      c.groups.messages = three.point ++ two.point ++ [three.prefixEval,two.witness] ∧
      c.target = c.weights.1*three.prefixEval + c.weights.2*two.witness := by
  obtain ⟨_,registry,encoded,cm⟩ := (AkitaStageThree.select_iff ..).mp ((AkitaStageThree.read_iff ..).mp setup).1
  have hm := ((read_iff ..).mp ok).2.1
  exact ⟨registry,encoded,by simp [hm,Statement.relationCommitments,statement,cm],
    by simp [hm,Statement.messages,statement],by simp [Checkpoint.target,Statement.target,hm,statement]⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaOrdinaryChild
