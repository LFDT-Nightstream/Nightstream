import ProtogaLattice.Proofs.Compression.Opening.Stream
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseAlignedOutput

/-!
# The bytes of the final proof of the two-slot direct close

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 4.

The final proof is the output outside the opening argument (`AlignedWire`, with the byte of
the hosted kinds), the two commitments and the opening proof. Here it is a type with a
canonical decoder from bytes.

| Item | Bytes | Source |
|---|---|---|
| header | 5 | read: `support/wire.rs:77-80` |
| hosted kinds | 1 | assumed |
| the messages before the main sum-check | 8 for each element of `ℤ_q` | read: `write_es`, `lifecycle/compressed/codec.rs:219-222` |
| each commitment | 8 of length, then 471 | read: `write_bytes`, `codec.rs:235-238`; `GroupProfile.encode` |
| the main sum-check | 8 of count, then 32 a round | read: `write_rounds`, `codec.rs:224-229` |
| the tables' values | 16 each | read: `write_es` |
| the opening proof | 8 of length, then the stream | read: `write_bytes`; `OpeningStream.stream` |

The Rust tree has no codec for the two-slot direct close. The item formats are those of the
codec of kinds 15 to 17, read from `codec.rs`. The order of the items follows `to_bytes` for
kind 17 (`codec.rs:77-104`) and is assumed, as is the byte of hosted kinds.

* `after`, `framed`: a constant prefix, and a length word before a value.
* `GroupProfile`, `GroupProfile.header`, `GroupProfile.header_one`: the profile of a commitment
  to a group of polynomials, and that a group of one has the header of `CompressedProfile`.
* `Format`, `FinalProof`, `codec`, `encode`, `decode`: the format and its decoder.
* `decode_iff`, `encode_injective`: **the decoder returns a proof exactly on that proof's
  encoding**, and two proofs with one encoding are equal.
* `length_encode`: **the length is `alignedWireBytes`, 1, 958 and the opening's bytes.**
* `length_encode_le`, `length_encode_ge`: **the format bound**, and the bytes that every
  proof holds.
* `Within`, `within_limit`: the fact about a proof that puts it within a limit.
* `FinalProof.wire`: the output outside the opening argument that a decoded proof holds.
-/

namespace ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof

open ProtogaLattice.Exec ProtogaLattice.Exec.LaneAccCodec CompressedArgument CompressedPrefix
  OpeningStream ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

/-- A value after a constant prefix. -/
def after {α : Type} (pre : Bytes) (c : Codec α) : Codec α where
  encode a := pre ++ c.encode a
  read bs := if bs.take pre.length = pre then c.read (bs.drop pre.length) else none
  canonical bs a tail := by
    constructor
    · intro h
      split at h
      · rename_i head
        rw [← List.take_append_drop pre.length bs, head, (c.canonical _ _ _).mp h,
          List.append_assoc]
      · contradiction
    · rintro rfl
      rw [List.append_assoc, List.take_left' rfl, ite_eq_left rfl, List.drop_left' rfl]
      exact (c.canonical _ _ _).mpr rfl

/-- A value after the canonical word of its encoding's length (`write_bytes`,
`lifecycle/compressed/codec.rs:235-238`; `read_bytes`, `codec.rs:263-266`). -/
def framed {α : Type} (c : Codec α) (small : ∀ a, (c.encode a).length < Params.v1Modulus) :
    Codec α where
  encode a := word.encode ⟨(c.encode a).length, small a⟩ ++ c.encode a
  read bs := do
    let (n, rest) ← (fixed word).read bs
    if n.val ≤ rest.length then
      let a ← c.exact (rest.take n.val)
      some (a, rest.drop n.val)
    else none
  canonical bs a tail := by
    constructor
    · intro h
      obtain ⟨⟨n, rest⟩, hn, h⟩ := Option.bind_eq_some_iff.mp h
      dsimp only at h
      split at h
      · rename_i fits
        obtain ⟨b, hb, h⟩ := Option.bind_eq_some_iff.mp h
        cases h
        have body := (c.exact_iff _ _).mp hb
        have len : (c.encode a).length = n.val := by rw [← body, List.length_take]; omega
        have same : (⟨(c.encode a).length, small a⟩ : Field) = n := Fin.ext len
        have whole := ((fixed word).canonical _ _ _).mp hn
        rw [whole, same, ← body, List.append_assoc, List.take_append_drop]
        rfl
      · contradiction
    · rintro rfl
      have hn : (fixed word).read (word.encode ⟨(c.encode a).length, small a⟩ ++
          (c.encode a ++ tail)) = some (⟨(c.encode a).length, small a⟩, c.encode a ++ tail) :=
        ((fixed word).canonical _ _ _).mpr rfl
      have fits : (c.encode a).length ≤ (c.encode a ++ tail).length := by
        rw [List.length_append]; omega
      have body : c.exact ((c.encode a ++ tail).take (c.encode a).length) = some a := by
        rw [List.take_left' rfl]; exact (c.exact_iff _ _).mpr rfl
      rw [List.append_assoc]
      simp only [hn, Option.bind_eq_bind, Option.bind_some, ite_eq_left fits, body,
        List.drop_left' rfl]

/-- **The profile of a commitment to a group of polynomials**: a profile of
`CompressedProfile` and the number of polynomials of the group, the second word of the
commitment's header (Akita `d50f700`, `akita-types/src/proof/commitment.rs`, `write_group`).
`CompressedProfile.header` has that word at 1, as every registered v1 row has it. The first
commitment of the direct close's map with two tables is one commitment to 2 polynomials. -/
structure GroupProfile where
  profile : CompressedProfile.Profile
  polynomials : ℕ

/-- A profile of `CompressedProfile` as the profile of a group of one polynomial. -/
instance : Coe CompressedProfile.Profile GroupProfile := ⟨fun p => ⟨p, 1⟩⟩

namespace GroupProfile

/-- **The 215 bytes before a commitment's coefficients**: `CompressedProfile.header` with the
group's number of polynomials as its second word, the bytes 9 to 16. -/
def header (g : GroupProfile) : Bytes :=
  (CompressedProfile.header g.profile).take 9 ++ wordBytes 8 g.polynomials ++
    (CompressedProfile.header g.profile).drop 17

theorem header_size (g : GroupProfile) : g.header.length = 215 := by
  simp only [header, List.length_append, List.length_take, List.length_drop,
    CompressedProfile.header_size, length_wordBytes]
  rfl

/-- **A group of one polynomial has the header of `CompressedProfile`.** -/
theorem header_one (p : CompressedProfile.Profile) :
    header ⟨p, 1⟩ = CompressedProfile.header p := by
  have second : ((CompressedProfile.header p).drop 9).take 8 = wordBytes 8 1 := by
    have split : CompressedProfile.header p =
        ([4] ++ wordBytes 8 p.numVars) ++ (wordBytes 8 1 ++
          ((CompressedProfile.header p).drop 17)) := by
      conv_lhs => rw [← List.take_append_drop 17 (CompressedProfile.header p)]
      rw [← List.append_assoc]
      congr 1
    rw [split, List.drop_left' (by simp only [List.length_append, length_wordBytes]; rfl),
      List.take_left' (length_wordBytes 8 1)]
  have rest : (CompressedProfile.header p).drop 17 =
      ((CompressedProfile.header p).drop 9).drop 8 := by
    rw [List.drop_drop]
  show (CompressedProfile.header p).take 9 ++ wordBytes 8 1 ++
    (CompressedProfile.header p).drop 17 = CompressedProfile.header p
  rw [← second, rest, List.append_assoc, List.take_append_drop, List.take_append_drop]

def encode (g : GroupProfile) (xs : Fin 32 → Field) : Bytes :=
  g.header ++ CompressedProfile.coefficients.encode xs

def read (g : GroupProfile) (bs : Bytes) : Option (Fin 32 → Field) :=
  if bs.take 215 = g.header then CompressedProfile.coefficients.decode (bs.drop 215) else none

theorem read_iff (g : GroupProfile) (bs : Bytes) (xs : Fin 32 → Field) :
    g.read bs = some xs ↔ bs = g.encode xs := by
  constructor
  · intro h
    unfold read at h
    split at h
    · rename_i head
      have tail := (CompressedProfile.coefficients.canonical _ _).mp h
      rw [encode, ← head, tail, List.take_append_drop]
    · contradiction
  · rintro rfl
    rw [read, encode, List.take_left' (header_size g), List.drop_left' (header_size g),
      ite_eq_left rfl]
    exact (CompressedProfile.coefficients.canonical ..).mpr rfl

theorem encoded_size (g : GroupProfile) (xs : Fin 32 → Field) : (g.encode xs).length = 471 := by
  rw [encode, List.length_append, header_size, CompressedProfile.coefficients.size]
  rfl

end GroupProfile

/-- A commitment under a group's profile as 471 bytes. -/
def profileBytes (g : GroupProfile) : Fixed (Fin 32 → Field) :=
  ⟨471, g.encode, g.read, g.encoded_size, fun bs xs => (g.read_iff bs xs).trans eq_comm⟩

/-- A commitment on the wire: the word of its length, then its 471 bytes. -/
def commitment (g : GroupProfile) : Codec (Fin 32 → Field) :=
  after (wordBytes 8 471) (fixed (profileBytes g))

/-- A number below a bound as `w` little-endian bytes. -/
def small (w bound : ℕ) (fits : bound ≤ 256 ^ w) : Fixed (Fin bound) where
  width := w
  encode n := wordBytes w n.val
  decode bs := if h : bs.length = w ∧ wordValue bs < bound then some ⟨wordValue bs, h.2⟩ else none
  size n := length_wordBytes w n.val
  canonical bs n := by
    constructor
    · intro h
      split at h
      · rename_i ok
        cases h
        show wordBytes w (wordValue bs) = bs
        rw [← ok.1]
        exact wordBytes_wordValue bs
      · contradiction
    · rintro rfl
      have value : wordValue (wordBytes w n.val) = n.val := by
        rw [wordValue_wordBytes]
        exact Nat.mod_eq_of_lt (n.isLt.trans_le fits)
      have ok : (wordBytes w n.val).length = w ∧ wordValue (wordBytes w n.val) < bound :=
        ⟨length_wordBytes w n.val, by rw [value]; exact n.isLt⟩
      rw [dite_eq_left ok]
      exact congrArg some (Fin.ext value)

/-- **The parameters of the format.** `kinds` is the number of hosted kinds, `tables` the
number of committed tables whose values are sent, `first` and `main` the profiles of the two
commitments, `slots` the items of the opening proof, and `r` the non-residue of the opening
field. -/
structure Format where
  header : Bytes
  headerSize : header.length = 5
  kinds : ℕ
  kindsFit : kinds ≤ 8
  shape : SplitShape
  tables : ℕ
  first : GroupProfile
  main : GroupProfile
  slots : List Slot
  slotsFit : maxBytes slots < Params.v1Modulus
  r : ℕ

variable (f : Format)

/-- The opening field of the format. -/
abbrev Format.E : Type := Fq2 Params.v1Modulus f.r

/-- The messages before the main sum-check, in the order of `SplitOutside.fields`. -/
abbrev Front : Type :=
  Field × (Fin f.shape.state → Field) × (Fin f.shape.state → Field) ×
    (Fin f.shape.shown → Field) × (Fin f.shape.accumulators → Fin f.shape.accShown → Field) ×
    (Fin f.shape.headRounds → Fin f.shape.headElements → f.E) × f.E ×
    (Fin f.shape.tailRounds → Fin f.shape.tailElements → f.E) × (Fin f.shape.named → f.E)

/-- **The decoded final proof**: the hosted kinds, the messages before the main sum-check,
the two commitments, the main sum-check's rounds, the tables' values and the opening proof. -/
abbrev FinalProof : Type :=
  Fin (2 ^ f.kinds) × Front f × (Fin 32 → Field) × (Fin 32 → Field) ×
    (Fin f.shape.mainRounds → Fin 2 → f.E) × (Fin f.tables → f.E) × Values f.slots

def ext : Fixed f.E := extWord (r := f.r) (by decide)

def front : Fixed (Front f) :=
  word.pair <| (word.vector _).pair <| (word.vector _).pair <| (word.vector _).pair <|
    ((word.vector _).vector _).pair <| (((ext f).vector _).vector _).pair <| (ext f).pair <|
    (((ext f).vector _).vector _).pair ((ext f).vector _)

def rounds : Fixed (Fin f.shape.mainRounds → Fin 2 → f.E) := ((ext f).vector 2).vector _

def values : Fixed (Fin f.tables → f.E) := (ext f).vector f.tables

theorem slots_small (v : Values f.slots) :
    ((stream f.slots).encode v).length < Params.v1Modulus :=
  (stream_length_le f.slots v).trans_lt f.slotsFit

/-- **The codec of the final proof.** -/
def codec : Codec (FinalProof f) :=
  after f.header <|
    (fixed (small 1 (2 ^ f.kinds) (Nat.pow_le_pow_right (by norm_num) f.kindsFit))).pair <|
    (fixed (front f)).pair <| (commitment f.first).pair <| (commitment f.main).pair <|
    (after (wordBytes 8 f.shape.mainRounds) (fixed (rounds f))).pair <|
    (fixed (values f)).pair <| framed (stream f.slots) (slots_small f)

/-- The bytes of a final proof. -/
def encode (p : FinalProof f) : Bytes := (codec f).encode p

/-- **The decoder of the final proof**: it reads the whole string. -/
def decode (bs : Bytes) : Option (FinalProof f) := (codec f).exact bs

/-- The opening proof's bytes inside a final proof. -/
def openingBytes (p : FinalProof f) : Bytes := (stream f.slots).encode p.2.2.2.2.2.2

/-- **The decoder returns a proof exactly on that proof's encoding.** A string with a byte
more or a byte less than an encoding is refused (`Codec.trailing`, `Codec.truncated`). -/
theorem decode_iff (bs : Bytes) (p : FinalProof f) : decode f bs = some p ↔ bs = encode f p :=
  (codec f).exact_iff bs p

/-- **The round trip.** -/
theorem decode_encode (p : FinalProof f) : decode f (encode f p) = some p :=
  (decode_iff f _ p).mpr rfl

/-- **Two proofs with one encoding are equal.** -/
theorem encode_injective : Function.Injective (encode f) := OpeningStream.encode_injective (codec f)

theorem front_rounds_width : (front f).width + (rounds f).width = f.shape.elements * 8 := by
  simp only [front, rounds, ext, Fixed.pair, Fixed.vector, extWord, word,
    ClearProofCodec.coefficient, SplitShape.elements]
  ring

/-- **The length of a final proof**: the bytes outside the opening argument of
`alignedWireBytes`, the byte of hosted kinds, 958 bytes of the two commitments with their
lengths, and the opening proof. -/
theorem length_encode (p : FinalProof f) :
    (encode f p).length =
      alignedWireBytes f.shape f.tables + 1 + 958 + (openingBytes f p).length := by
  obtain ⟨kinds, head, first, main, mainRounds, vals, opening⟩ := p
  have widths := front_rounds_width f
  have valuesWidth : (values f).width = f.tables * 16 := rfl
  simp only [encode, codec, after, Codec.pair, fixed, framed, commitment, openingBytes,
    List.length_append, Fixed.size, length_wordBytes, f.headerSize, alignedWireBytes]
  have one : (small 1 (2 ^ f.kinds) (Nat.pow_le_pow_right (by norm_num) f.kindsFit)).width = 1 :=
    rfl
  have com : ∀ q, (profileBytes q).width = 471 := fun _ => rfl
  have wordWidth : word.width = 8 := rfl
  rw [one, com, com, valuesWidth, wordWidth]
  omega

/-- **The format bound**: no final proof is longer than the bytes outside the opening
argument, 959, and the sum of the opening's largest items. -/
theorem length_encode_le (p : FinalProof f) :
    (encode f p).length ≤ alignedWireBytes f.shape f.tables + 959 + maxBytes f.slots := by
  have := stream_length_le f.slots p.2.2.2.2.2.2
  rw [length_encode]
  unfold openingBytes
  omega

/-- **Every final proof holds the opening's fixed bytes.** -/
theorem length_encode_ge (p : FinalProof f) :
    alignedWireBytes f.shape f.tables + 959 + fixedBytes f.slots ≤ (encode f p).length := by
  have := fixedBytes_le_length f.slots p.2.2.2.2.2.2
  rw [length_encode]
  unfold openingBytes
  omega

/-- **The fact about a proof that a limit asks for**: the bytes of its payloads and of its
nonces beyond the opening's fixed bytes are at most what the limit leaves. The format does
not give it: a payload may be as long as its cap and a nonce as long as its largest value. -/
def Within (limit : ℕ) (p : FinalProof f) : Prop :=
  (openingBytes f p).length - fixedBytes f.slots ≤
    limit - (alignedWireBytes f.shape f.tables + 959 + fixedBytes f.slots)

/-- **A proof within the fact is within the limit**, when the limit covers the fixed bytes. -/
theorem within_limit (limit : ℕ) (p : FinalProof f)
    (covers : alignedWireBytes f.shape f.tables + 959 + fixedBytes f.slots ≤ limit)
    (within : Within f limit p) : (encode f p).length ≤ limit := by
  have := fixedBytes_le_length f.slots p.2.2.2.2.2.2
  rw [length_encode]
  unfold Within openingBytes at *
  omega

/-- **A proof within the limit has the fact.** -/
theorem within_of_limit (limit : ℕ) (p : FinalProof f) (short : (encode f p).length ≤ limit) :
    Within f limit p := by
  rw [length_encode] at short
  unfold Within
  omega

def bytesFn (bs : Bytes) (n : ℕ) (size : bs.length = n) : Fin n → Fin 256 :=
  fun i => ⟨(bs[i.val]'(size ▸ i.isLt)).toNat, UInt8.toNat_lt _⟩

/-- The hosted kinds of a decoded proof: kind `i` is hosted when bit `i` of the byte is set. -/
def FinalProof.hosted {f : Format} (p : FinalProof f) : Fin f.kinds → Bool :=
  fun i => p.1.val.testBit i.val

/-- **The output outside the opening argument that a decoded proof holds**, in the type of
`AlignedWire`: the lengths are those of the proof's own items. -/
def FinalProof.wire {f : Format} (p : FinalProof f) : AlignedWire Field f.E f.shape f.tables where
  header := bytesFn f.header 5 f.headerSize
  values := p.2.2.2.2.2.1
  openingLength := bytesFn (wordBytes 8 (openingBytes f p).length) 8 (length_wordBytes _ _)
  mainCount := bytesFn (wordBytes 8 f.shape.mainRounds) 8 (length_wordBytes _ _)
  outside :=
    { steps := p.2.1.1
      z0 := p.2.1.2.1
      zn := p.2.1.2.2.1
      shown := p.2.1.2.2.2.1
      accs := p.2.1.2.2.2.2.1
      headRounds := p.2.1.2.2.2.2.2.1
      hint := p.2.1.2.2.2.2.2.2.1
      tailRounds := p.2.1.2.2.2.2.2.2.2.1
      named := p.2.1.2.2.2.2.2.2.2.2
      mainRounds := p.2.2.2.2.1 }

end ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof
