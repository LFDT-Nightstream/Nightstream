import ProtogaLattice.Proofs.Compression.Akita.Fold.ResponseNonce
import ProtogaLattice.Spec.Compression.Profile

/-!
# Akita's root fold response, proof of work and three sparse challenge messages

For the standard key30 rows, d50f700 `transcript_grinding/replay.rs::read_fold_response`
absorbs a 12-bit response and a 17-bit work nonce, then checks ten low zero bits of the
first squeeze word. `fold/challenges.rs::derive_multi_group_stage1_challenges` continues
the same squeeze in key, witness, inverse order. Group site records consume no proof bytes.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFoldResponse

open CompressedArgument CompressedProfile

structure Response where
  responseNonce : Fin 4096
  workNonce : Fin 131072
  remaining : Bytes
  state : Array UInt64

def afterNonces (state : Array UInt64) (response : Fin 4096) (work : Fin 131072) : Array UInt64 :=
  Keccak.keccakF ((state.set! 0 response.val.toUInt64).set! 1 work.val.toUInt64)

def passes (state : Array UInt64) : Bool := state[0]!.toNat % 1024 == 0

def replay (d : AkitaRootSponge.Draw) : Option Response := do
  guard (d.state.size = 25)
  let (r,rest) ← AkitaFoldResponseNonce.read 4096 d.remaining
  let (w,suffix) ← AkitaFoldResponseNonce.read 131072 rest
  let s := afterNonces d.state r w
  guard (passes s)
  return ⟨r,w,suffix,s⟩

attribute [local irreducible] afterNonces passes AkitaFoldResponseNonce.read

theorem replay_iff (d : AkitaRootSponge.Draw) (r : Response) :
    replay d = some r ↔ d.state.size = 25 ∧
      d.remaining = AkitaFoldResponseNonce.leb 3 r.responseNonce.val ++
        (AkitaFoldResponseNonce.leb 3 r.workNonce.val ++ r.remaining) ∧
      afterNonces d.state r.responseNonce r.workNonce = r.state ∧ passes r.state = true := by
  rcases r with ⟨response,work,rest,state⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨_,ready,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨r,mid⟩,hr,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨w,suffix⟩,hw,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,pass,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    have size : d.state.size = 25 := by by_contra h; simp [guard,h] at ready
    have checked : passes (afterNonces d.state response work) = true := by by_contra h; simp [guard,h] at pass
    exact ⟨size,(AkitaFoldResponseNonce.read_iff _ (by decide) ..).mp hr |>.trans (congrArg
      (AkitaFoldResponseNonce.leb 3 response.val ++ ·) ((AkitaFoldResponseNonce.read_iff _ (by decide) ..).mp hw)),rfl,checked⟩
  · rintro ⟨size,bytes,rfl,pass⟩
    have first := (AkitaFoldResponseNonce.read_iff 4096 (by decide) d.remaining
      (AkitaFoldResponseNonce.leb 3 work.val ++ rest) response).mpr bytes
    have second := (AkitaFoldResponseNonce.read_iff 131072 (by decide) _ rest work).mpr rfl
    simp only [replay,guard,ite_eq_left size,pure,Option.bind_eq_bind,Option.bind_some,first,second,
      pass,ite_true]

structure Stream where
  state : Array UInt64
  offset : Fin 137

def blocks : ℕ → Array UInt64 → Bytes × Array UInt64
  | 0, s => ([],s)
  | n+1, s =>
    let next := Keccak.keccakF s
    let (bytes,last) := blocks n next
    (Keccak.rateBytes 136 next ++ bytes,last)

theorem blocks_length (n : ℕ) (s : Array UInt64) : (blocks n s).1.length = n*136 := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih => simp [blocks,Keccak.rateBytes,ih,Nat.succ_mul,Nat.add_comm]

/-- Read from the current squeeze block and permute only when another byte must be drawn. -/
def Stream.take (s : Stream) (n : ℕ) : Bytes × Stream :=
  let available := 136 - s.offset.val
  let unread := (Keccak.rateBytes 136 s.state).drop s.offset.val
  if fits : n ≤ available then
    (unread.take n, ⟨s.state, ⟨s.offset.val + n, by have := s.offset.isLt; dsimp [available] at fits; omega⟩⟩)
  else
    let extra := n - available
    let more := blocks ((extra-1)/136 + 1) s.state
    (unread ++ more.1.take extra, ⟨more.2, ⟨(extra-1)%136+1, by omega⟩⟩)

theorem Stream.take_length (s : Stream) (n : ℕ) : (s.take n).1.length = n := by
  unfold Stream.take
  dsimp only
  split
  · simp [Keccak.rateBytes, Nat.min_eq_left ‹_›]
  · simp only [List.length_append,List.length_take,blocks_length,List.length_drop,Keccak.rateBytes,
      List.length_map,List.length_range]
    have := s.offset.isLt
    omega

def endOffset (start n : ℕ) := if n = 0 then start else (start + n - 1) % 136 + 1

theorem Stream.take_offset (s : Stream) (n : ℕ) :
    (s.take n).2.offset.val = endOffset s.offset.val n := by
  have := s.offset.isLt
  unfold Stream.take endOffset
  dsimp only
  split <;> dsimp only <;> split <;> omega

def messageBytes (p : Profile) := 8 * ((129 * p.geometry.blocks + 63) / 64)

structure GroupDraw where
  messages : Fin 3 → Bytes
  continuation : Stream

def groups (w v : Profile) (r : Response) : GroupDraw :=
  let key := (Stream.mk r.state 8).take (messageBytes key30)
  let witness := key.2.take (messageBytes w)
  let inverse := witness.2.take (messageBytes v)
  ⟨![key.1,witness.1,inverse.1],inverse.2⟩

theorem group_lengths (w v : Profile) (r : Response) (i : Fin 3) :
    ((groups w v r).messages i).length = messageBytes (![key30,w,v] i) := by
  fin_cases i <;> simp [groups, Stream.take_length]

structure Layout where
  keyCount : ℕ
  witnessCount : ℕ
  inverseCount : ℕ
  keyBytes : ℕ
  witnessBytes : ℕ
  inverseBytes : ℕ
  finalOffset : ℕ
  deriving DecidableEq

def layout (w v : Profile) : Layout :=
  let key := messageBytes key30
  let witness := messageBytes w
  let inverse := messageBytes v
  ⟨key30.geometry.blocks, w.geometry.blocks, v.geometry.blocks, key, witness, inverse,
    endOffset (endOffset (endOffset 8 key) witness) inverse⟩

/-- The three groups use the unfiltered 129-bit sparse stream in each of the six
key30 schedules, with one challenge per live block. The cursor counts bytes in the
136-byte rate block after the third squeeze. -/
def layouts : List ((ℕ × ℕ) × Layout) :=
  let a : Layout := ⟨512,256,512,8256,4128,8256,112⟩
  let b : Layout := ⟨512,512,256,8256,8256,4128,112⟩
  let c : Layout := ⟨512,512,1024,8256,8256,16512,120⟩
  [((26,27),a), ((27,28),a), ((28,29),b), ((29,29),b), ((29,30),c), ((30,30),c)]

theorem selected_layout (row : ℕ × ℕ) (w v : Profile) (selected : catalog.lookup row = some (w,v)) :
    (row,layout w v) ∈ layouts := by
  have frozen : catalog.map (fun e => (e.1,layout e.2.1 e.2.2)) = layouts := by decide
  obtain ⟨pre,post,h,_⟩ := List.lookup_eq_some_iff.mp selected
  have member : (row,w,v) ∈ catalog := by rw [h]; exact List.mem_append_right _ (List.mem_cons_self ..)
  rw [← frozen]
  exact List.mem_map.mpr ⟨_,member,rfl⟩

theorem group_cursor (w v : Profile) (r : Response) :
    (groups w v r).continuation.offset.val = (layout w v).finalOffset := by
  simp only [groups,Stream.take_offset,layout]
  rfl

end ProtogaLattice.Exec.IVC.Lane.AkitaFoldResponse
