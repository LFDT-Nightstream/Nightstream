import ProtogaLattice.Implementation.Transcript.Encoding.Bytes
import ProtogaLattice.Foundations.Field.Fq2.Basic
import ProtogaLattice.Implementation.Transcript.Hash.Keccak

/-!
# v1's Fiat–Shamir transcript: operations, frames, requests and samplers

DR-007 (`paper/decisions/DR-007-fiat-shamir-transcript.md`) and DR-008
(`paper/decisions/DR-008-recursion-transcript.md`). A transcript is a list of operations (`Op`):
an absorb carries bytes, a squeeze requests challenges. `Op.frame` encodes an operation as its kind
byte, its label's length and bytes, its payload's length in 8 little-endian bytes, and its payload.
A transcript's bytes are its frames, in order (`frames`), and `unframes` reads them back, so two
transcripts with the same bytes are equal (`Proofs.Transcript.FiatShamir.Spec`). DR-008 uses the frames for the
domain tag of its sponge (`Implementation.Transcript.FiatShamir.Duplex`).

`Transcript.absorb` appends an absorb. `Transcript.squeeze` appends a squeeze, whose payload names
the sample kind and count, and returns `len` bytes of an oracle `H` on the new transcript. So a
request's bytes are a function of everything before it, the request included. v1's oracle is
DR-008's Poseidon2 duplex (`Duplex.oracle`), which returns the squeezed field elements as 8-byte
little-endian words.

The samplers read challenges from those bytes. `sampleChallenge` maps five field elements to
`C = [−2, 2]^N` by `challengeOfDraw` (DR-023), lane 0 least significant, whatever `N` is.
`sampleE` reads `F_q[u]/(u^2 − r)` from two field elements, the constant coordinate first, and
`sampleEs` reads `n` of them. Core Lean only, like `Implementation.Transcript.Encoding.Bytes`.
-/

namespace ProtogaLattice.Exec

/-- The kind of a transcript operation: an absorb carries bytes, a squeeze requests challenges. -/
inductive OpKind
  | absorb
  | squeeze
  deriving DecidableEq, Repr

/-- DR-007's kind byte: `1` for an absorb, `2` for a squeeze. -/
def OpKind.code : OpKind → UInt8
  | .absorb => 1
  | .squeeze => 2

/-- The kind with kind byte `b`, if there is one. -/
def OpKind.ofCode? (b : UInt8) : Option OpKind :=
  if b = 1 then some .absorb else if b = 2 then some .squeeze else none

/-- A transcript operation: its kind, its label and its payload. -/
structure Op where
  kind : OpKind
  label : List UInt8
  payload : List UInt8
  deriving DecidableEq, Repr

/-- DR-007's frame of an operation: the kind byte, the label's length, the label, the payload's
length in 8 little-endian bytes, and the payload. -/
def Op.frame (o : Op) : List UInt8 :=
  o.kind.code :: UInt8.ofNat o.label.length ::
    (o.label ++ (wordBytes 8 o.payload.length ++ o.payload))

/-- The bytes of a transcript: the frames of its operations, oldest first. -/
def frames (os : List Op) : List UInt8 :=
  (os.map Op.frame).flatten

/-- The first frame of `bs` and the bytes after it, if `bs` starts with a frame. -/
def unframe : List UInt8 → Option (Op × List UInt8)
  | k :: n :: rest =>
    match OpKind.ofCode? k with
    | none => none
    | some kind =>
      let rest₁ := rest.drop n.toNat
      let len := wordValue (rest₁.take 8)
      let rest₂ := rest₁.drop 8
      if n.toNat + 8 ≤ rest.length ∧ len ≤ rest₂.length then
        some (⟨kind, rest.take n.toNat, rest₂.take len⟩, rest₂.drop len)
      else none
  | _ => none

/-- `bs` read as at most `fuel` frames. -/
def unframesFuel : Nat → List UInt8 → Option (List Op)
  | _, [] => some []
  | 0, _ :: _ => none
  | fuel + 1, b :: bs =>
    match unframe (b :: bs) with
    | none => none
    | some (o, rest) => (unframesFuel fuel rest).map (o :: ·)

/-- `bs` read as frames. A frame has at least ten bytes, so `bs.length` frames are enough. -/
def unframes (bs : List UInt8) : Option (List Op) :=
  unframesFuel bs.length bs

/-- A Fiat–Shamir transcript: its operations, oldest first. -/
abbrev Transcript := List Op

/-- The bytes of a label. -/
def labelBytes (s : String) : List UInt8 :=
  s.toUTF8.toList

/-- DR-007's sample kind for challenges of `C`. -/
def kindC : UInt8 := 1

/-- DR-007's sample kind for elements of `E = F_q[u]/(u^2 − r)`. -/
def kindE : UInt8 := 2

/-- DR-008's sample kind for elements of `F_q`, as in a digest. -/
def kindF : UInt8 := 3

/-- The field elements a request reads per sample (DR-008, DR-023): one for `F_q`, two for `E`,
and five for `C`. -/
def sampleElems (sk : UInt8) : Nat :=
  if sk = kindF then 1 else if sk = kindE then 2 else 5

namespace Transcript

/-- Append an absorb of `payload` under `label`. -/
def absorb (tr : Transcript) (label : String) (payload : List UInt8) : Transcript :=
  tr ++ [⟨.absorb, labelBytes label, payload⟩]

/-- Append a request for `count` samples of kind `sk` under `label`, and return `len` bytes of
the oracle `H` on the new transcript. -/
def squeeze (H : Transcript → Nat → List UInt8) (tr : Transcript) (label : String) (sk : UInt8)
    (count len : Nat) : List UInt8 × Transcript :=
  let tr' := tr ++ [⟨.squeeze, labelBytes label, sk :: wordBytes 4 count⟩]
  (H tr' len, tr')

end Transcript

/-- An element of `F_q[u]/(u^2 − r)` from two squeezed field elements, given as 16 bytes: two
8-byte little-endian words, the constant coordinate first (DR-008). -/
def sampleE (q r : Nat) [NeZero q] (bs : List UInt8) : Fq2 q r :=
  ⟨Fin.ofNat q (wordValue (bs.take 8)), Fin.ofNat q (wordValue ((bs.drop 8).take 8))⟩

/-- `n` elements of `F_q[u]/(u^2 − r)` from `16 n` bytes, 16 each. -/
def sampleEs (q r : Nat) [NeZero q] (n : Nat) (bs : List UInt8) : Fin n → Fq2 q r :=
  fun i => sampleE q r ((bs.drop (16 * i.val)).take 16)

/-- A challenge of `C = [−2, 2]^N` from five field elements given as 8-byte little-endian words,
each reduced mod `q` (`challengeOfDraw`): with `n = Σ_k q^k x_k`, coefficient `h` is digit `h` of
`n mod 5^N` in base 5, minus 2. -/
def sampleChallenge (q N : Nat) [NeZero q] (bs : List UInt8) : RqC q N :=
  challengeOfDraw fun k : Fin 5 => Fin.ofNat q (wordValue ((bs.drop (8 * k.val)).take 8))

end ProtogaLattice.Exec
