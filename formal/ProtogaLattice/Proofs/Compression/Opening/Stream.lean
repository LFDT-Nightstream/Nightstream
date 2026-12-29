import ProtogaLattice.Spec.Compression.Profile
import ProtogaLattice.Proofs.Compression.Akita.Fold.ResponseNonce
import ProtogaLattice.Proofs.Transcript.Encoding.Spec

/-!
# The byte format of an opening proof, for any schedule row

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, sections 2 and 3.

An opening proof is one byte string with no frame. The verifier reads it front to back, and
the schedule row fixes which item comes next (Akita `d50f700`,
`akita-transcript/src/proof_stream.rs:40-44`: "No message carries a label; its place in the
schedule identifies it"). Four kinds of item are read.

| Item | Bytes | Source |
|---|---|---|
| `count` field elements | 8 each, little-endian, below `q` | `proof_stream.rs:727-742`, `receive_field_group` |
| a byte string of a fixed length | its length | `proof_stream.rs:559-576`, `receive_byte_group` |
| a bounded payload | 4 of length, then at most `max` | `proof_stream.rs:619-633`, `receive_bounded_bytes` |
| a nonce | canonical LEB128 | `proof_stream/nonce.rs:87-113`; Jolt `25d87ba`, `pow.rs:80-98` |

An extension element is two field elements (`proof_stream.rs:389-427`, `ExtensionAtom`), so a group of
extension elements is a `fields` slot of twice the count.

* `Slot`, `Slot.Val`, `Slot.codec`: one item, its decoded value and its canonical codec.
* `Values`, `stream`: the values and the codec of a list of slots.
* `encode_injective`, `stream_exact`: the encoder is injective, and the decoder that requires
  the end of the string (`check_eof`, `akita-types/src/transcript_grinding/replay.rs:542`) returns exactly
  the value whose encoding the string is.
* `Slot.maxBytes`, `stream_length_le`: the encoding of a list of slots is at most the sum of
  the slots' largest sizes.
* `fixedBytes`, `payloadCap`, `nonceCap`, `maxBytes_split`, `fixedBytes_le_length`: that sum
  as the bytes that no value changes, the payloads' caps and the nonces' largest sizes.
  Akita's `expanded_schedule_proof_bound` (`akita-schedules/src/runtime.rs:690-701`) adds the
  same items in another grouping: its terminal term holds the terminal's field elements,
  digest and length beside the payload's cap (`akita-params/src/layout/proof_size.rs:25-62`).

Read from source: the four item formats. Assumed: nothing. The list of slots of a row is an
input; no row's list is derived here.
-/

namespace ProtogaLattice.Exec.IVC.Lane.OpeningStream

open ProtogaLattice.Exec ProtogaLattice.Exec.LaneAccCodec CompressedArgument CompressedPrefix
  AkitaFoldResponseNonce

/-- **One item of the proof stream.** A nonce slot holds the number `width` of bytes that its
largest value takes and the exclusive bound on its value. -/
inductive Slot where
  | fields (count : ℕ)
  | bytes (length : ℕ)
  | bounded (max : ℕ) (fits : max < 2 ^ 32)
  | nonce (width bound : ℕ) (wide : 0 < width) (positive : 0 < bound) (fits : bound ≤ 128 ^ width)
  deriving DecidableEq

/-- The decoded value of a slot. -/
def Slot.Val : Slot → Type
  | .fields count => Fin count → Field
  | .bytes length => {bs : Bytes // bs.length = length}
  | .bounded max _ => {bs : Bytes // bs.length ≤ max}
  | .nonce _ bound _ _ _ => Fin bound

instance : Nonempty Field := ⟨⟨0, by decide⟩⟩

instance (s : Slot) : Nonempty s.Val := by
  cases s with
  | fields count => exact ⟨fun _ => ⟨0, by decide⟩⟩
  | bytes length => exact ⟨⟨List.replicate length 0, List.length_replicate⟩⟩
  | bounded max fits => exact ⟨⟨[], Nat.zero_le _⟩⟩
  | nonce width bound wide positive fits => exact ⟨⟨0, positive⟩⟩

def readBytes (n : ℕ) (bs : Bytes) : Option ({b : Bytes // b.length = n} × Bytes) :=
  if h : n ≤ bs.length then some (⟨bs.take n, by rw [List.length_take]; omega⟩, bs.drop n)
  else none

theorem readBytes_iff (n : ℕ) (bs : Bytes) (v : {b : Bytes // b.length = n}) (tail : Bytes) :
    readBytes n bs = some (v, tail) ↔ bs = v.val ++ tail := by
  constructor
  · intro h
    unfold readBytes at h
    split at h
    · cases h
      exact (List.take_append_drop n bs).symm
    · contradiction
  · rintro rfl
    have len : n ≤ (v.val ++ tail).length := by rw [List.length_append, v.property]; omega
    unfold readBytes
    rw [dite_eq_left len]
    exact congrArg some (Prod.ext (Subtype.ext (List.take_left' v.property))
      (List.drop_left' v.property))

/-- A bounded payload on the wire: its length as 4 little-endian bytes, then the payload
(`proof_stream.rs:593-615`, `send_bounded_bytes`). -/
def encodeBounded (payload : Bytes) : Bytes := wordBytes 4 payload.length ++ payload

def readBounded (max : ℕ) (bs : Bytes) : Option ({b : Bytes // b.length ≤ max} × Bytes) :=
  if h : 4 ≤ bs.length ∧ wordValue (bs.take 4) ≤ max ∧ 4 + wordValue (bs.take 4) ≤ bs.length then
    some (⟨(bs.drop 4).take (wordValue (bs.take 4)), by
      rw [List.length_take, List.length_drop]; omega⟩, (bs.drop 4).drop (wordValue (bs.take 4)))
  else none

theorem readBounded_iff (max : ℕ) (fits : max < 2 ^ 32) (bs : Bytes)
    (v : {b : Bytes // b.length ≤ max}) (tail : Bytes) :
    readBounded max bs = some (v, tail) ↔ bs = encodeBounded v.val ++ tail := by
  constructor
  · intro h
    unfold readBounded at h
    split at h
    · rename_i ok
      cases h
      have four : (bs.take 4).length = 4 := by rw [List.length_take]; omega
      have head : wordBytes 4 (wordValue (bs.take 4)) = bs.take 4 := by
        have := wordBytes_wordValue (bs.take 4)
        rwa [four] at this
      have size : ((bs.drop 4).take (wordValue (bs.take 4))).length = wordValue (bs.take 4) := by
        rw [List.length_take, List.length_drop]; omega
      show bs = wordBytes 4 ((bs.drop 4).take (wordValue (bs.take 4))).length ++
        (bs.drop 4).take (wordValue (bs.take 4)) ++ (bs.drop 4).drop (wordValue (bs.take 4))
      rw [size, head, List.append_assoc, List.take_append_drop, List.take_append_drop]
    · contradiction
  · rintro rfl
    have small : v.val.length % 256 ^ 4 = v.val.length :=
      Nat.mod_eq_of_lt (lt_of_le_of_lt v.property (fits.trans_le (by norm_num)))
    have head : (encodeBounded v.val ++ tail).take 4 = wordBytes 4 v.val.length := by
      rw [encodeBounded, List.append_assoc]
      exact List.take_left' (length_wordBytes 4 _)
    have rest : (encodeBounded v.val ++ tail).drop 4 = v.val ++ tail := by
      rw [encodeBounded, List.append_assoc]
      exact List.drop_left' (length_wordBytes 4 _)
    have value : wordValue ((encodeBounded v.val ++ tail).take 4) = v.val.length := by
      rw [head, wordValue_wordBytes, small]
    have ok : 4 ≤ (encodeBounded v.val ++ tail).length ∧
        wordValue ((encodeBounded v.val ++ tail).take 4) ≤ max ∧
        4 + wordValue ((encodeBounded v.val ++ tail).take 4) ≤
          (encodeBounded v.val ++ tail).length := by
      rw [value, encodeBounded, List.length_append, List.length_append, length_wordBytes]
      exact ⟨by omega, v.property, by omega⟩
    unfold readBounded
    rw [dite_eq_left ok]
    refine congrArg some (Prod.ext (Subtype.ext ?_) ?_)
    · show ((encodeBounded v.val ++ tail).drop 4).take
        (wordValue ((encodeBounded v.val ++ tail).take 4)) = v.val
      rw [value, rest]
      exact List.take_left' rfl
    · show ((encodeBounded v.val ++ tail).drop 4).drop
        (wordValue ((encodeBounded v.val ++ tail).take 4)) = tail
      rw [value, rest]
      exact List.drop_left' rfl

def readNonce (width bound : ℕ) (bs : Bytes) : Option (Fin bound × Bytes) := do
  let (n, tail) ← parse width bs
  if h : n < bound then some (⟨n, h⟩, tail) else none

theorem readNonce_iff (width bound : ℕ) (wide : 0 < width) (fits : bound ≤ 128 ^ width)
    (bs : Bytes) (n : Fin bound) (tail : Bytes) :
    readNonce width bound bs = some (n, tail) ↔ bs = leb width n.val ++ tail := by
  constructor
  · intro ok
    obtain ⟨⟨m, rest⟩, parsed, ok⟩ := Option.bind_eq_some_iff.mp ok
    dsimp only at ok
    split at ok
    · cases ok
      exact (parse_canonical width _ _ _ parsed).2
    · contradiction
  · rintro rfl
    simp [readNonce, parse_encoded width n.val wide (n.isLt.trans_le fits), n.isLt]

theorem length_leb_le (width n : ℕ) : (leb width n).length ≤ width := by
  induction width generalizing n with
  | zero => simp [leb]
  | succ k ih =>
    unfold leb
    split
    · simp
    · have := ih (n / 128)
      simp only [List.length_cons]
      omega

/-- **The canonical codec of one slot.** -/
def Slot.codec : (s : Slot) → Codec s.Val
  | .fields count => fixed (word.vector count)
  | .bytes length => ⟨fun v => v.val, readBytes length, readBytes_iff length⟩
  | .bounded max fits => ⟨fun v => encodeBounded v.val, readBounded max, readBounded_iff max fits⟩
  | .nonce width bound wide _ fits =>
      ⟨fun n => leb width n.val, readNonce width bound, readNonce_iff width bound wide fits⟩

/-- The most bytes that a slot takes. -/
def Slot.maxBytes : Slot → ℕ
  | .fields count => count * 8
  | .bytes length => length
  | .bounded max _ => 4 + max
  | .nonce width _ _ _ _ => width

theorem Slot.length_le (s : Slot) (v : s.Val) : (s.codec.encode v).length ≤ s.maxBytes := by
  cases s with
  | fields count => exact ((word.vector count).size v).le
  | bytes length => exact v.property.le
  | bounded max fits =>
    show (wordBytes 4 v.val.length ++ v.val).length ≤ 4 + max
    rw [List.length_append, length_wordBytes]
    exact Nat.add_le_add_left v.property 4
  | nonce width bound wide positive fits => exact length_leb_le width v.val

/-- The values of a list of slots, in order. -/
def Values : List Slot → Type
  | [] => Unit
  | s :: rest => s.Val × Values rest

/-- **The codec of a proof stream**: each slot's item, in order. -/
def stream : (slots : List Slot) → Codec (Values slots)
  | [] => ⟨fun _ => [], fun bs => some ((), bs), fun bs _ tail =>
      ⟨fun h => (congrArg Prod.snd (Option.some.inj h)), fun h => by rw [h]; rfl⟩⟩
  | s :: rest => s.codec.pair (stream rest)

theorem encode_injective {α : Type} (c : Codec α) : Function.Injective c.encode := by
  intro x y same
  have hx : c.read (c.encode x ++ []) = some (x, []) := (c.canonical _ _ _).mpr rfl
  have hy : c.read (c.encode y ++ []) = some (y, []) := (c.canonical _ _ _).mpr rfl
  rw [same] at hx
  exact (Prod.mk.inj (Option.some.inj (hx.symm.trans hy))).1

/-- **A string is read as a value, with nothing left, exactly when it is that value's
encoding.** Two values with one encoding are equal, and a string with one more byte, or one
byte less, is refused (`Codec.trailing`, `Codec.truncated`). -/
theorem stream_exact (slots : List Slot) (bs : Bytes) (v : Values slots) :
    (stream slots).exact bs = some v ↔ bs = (stream slots).encode v :=
  (stream slots).exact_iff bs v

/-- The sum of the slots' largest sizes. -/
def maxBytes (slots : List Slot) : ℕ := (slots.map Slot.maxBytes).sum

/-- **The format bound of a proof stream**: no encoding is longer than the sum of its slots'
largest sizes. It bounds every string the decoder accepts, by `stream_exact`. -/
theorem stream_length_le : ∀ (slots : List Slot) (v : Values slots),
    ((stream slots).encode v).length ≤ maxBytes slots
  | [], _ => Nat.zero_le _
  | s :: rest, v => by
    show (s.codec.encode v.1 ++ (stream rest).encode v.2).length ≤
      s.maxBytes + (rest.map Slot.maxBytes).sum
    rw [List.length_append]
    exact Nat.add_le_add (s.length_le v.1) (stream_length_le rest v.2)

/-- The bytes of a slot that no value changes: the field elements, the fixed strings and the
4 bytes of a payload's length. -/
def Slot.fixedBytes : Slot → ℕ
  | .fields count => count * 8
  | .bytes length => length
  | .bounded _ _ => 4
  | .nonce _ _ _ _ _ => 0

/-- The cap of a slot's payload. -/
def Slot.payloadCap : Slot → ℕ
  | .bounded max _ => max
  | _ => 0

/-- The most bytes of a slot's nonce. -/
def Slot.nonceCap : Slot → ℕ
  | .nonce width _ _ _ _ => width
  | _ => 0

def fixedBytes (slots : List Slot) : ℕ := (slots.map Slot.fixedBytes).sum
def payloadCap (slots : List Slot) : ℕ := (slots.map Slot.payloadCap).sum
def nonceCap (slots : List Slot) : ℕ := (slots.map Slot.nonceCap).sum

/-- **The format bound is the fixed bytes, the payloads' caps and the nonces' largest
sizes.** -/
theorem maxBytes_split : ∀ slots : List Slot,
    maxBytes slots = fixedBytes slots + payloadCap slots + nonceCap slots
  | [] => rfl
  | s :: rest => by
    have ih := maxBytes_split rest
    unfold maxBytes fixedBytes payloadCap nonceCap at ih ⊢
    simp only [List.map_cons, List.sum_cons]
    cases s <;> simp only [Slot.maxBytes, Slot.fixedBytes, Slot.payloadCap, Slot.nonceCap] <;> omega

/-- **Every encoding holds the fixed bytes.** They are a function of the row. What an honest
prover's payloads and nonces take beyond them is not: it is measured. -/
theorem fixedBytes_le_length : ∀ (slots : List Slot) (v : Values slots),
    fixedBytes slots ≤ ((stream slots).encode v).length
  | [], _ => Nat.zero_le _
  | s :: rest, v => by
    show s.fixedBytes + (rest.map Slot.fixedBytes).sum ≤
      (s.codec.encode v.1 ++ (stream rest).encode v.2).length
    rw [List.length_append]
    refine Nat.add_le_add ?_ (fixedBytes_le_length rest v.2)
    cases s with
    | fields count => exact ((word.vector count).size v.1).ge
    | bytes length => exact v.1.property.ge
    | bounded max fits =>
      show 4 ≤ (wordBytes 4 v.1.val.length ++ v.1.val).length
      rw [List.length_append, length_wordBytes]
      exact Nat.le_add_right 4 _
    | nonce width bound wide positive fits => exact Nat.zero_le _

end ProtogaLattice.Exec.IVC.Lane.OpeningStream
