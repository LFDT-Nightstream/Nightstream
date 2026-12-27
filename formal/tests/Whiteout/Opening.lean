import tests.Whiteout.Envelope

/-! # Parsing and framing the Akita opening -/

namespace Whiteout.Opening

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument LaneAccCodec

private def tagged {α : Type} (tag : Bytes) (c : Fixed α) : Fixed α where
  width := tag.length + c.width
  encode x := tag ++ c.encode x
  decode bs := if bs.take tag.length = tag then c.decode (bs.drop tag.length) else none
  size x := by rw [List.length_append, c.size]
  canonical bs x := by
    constructor
    · intro ok
      split at ok
      · rename_i eq
        have body := (c.canonical ..).mp ok
        calc
          tag ++ c.encode x = bs.take tag.length ++ bs.drop tag.length :=
            congrArg₂ List.append eq.symm body
          _ = bs := List.take_append_drop ..
      · contradiction
    · rintro rfl
      simp only [List.take_left, List.drop_left, ite_true, (c.canonical ..).mpr rfl]

private def countedFixed {α : Type} (n : Nat) (c : Fixed α) := tagged (wordBytes 8 n) c

abbrev Octets (n : CompressedPrefix.Field) := List.Vector UInt8 n.val

abbrev Pad := Octets 32 × (Fin 32 → CompressedPrefix.Field)

private def pad : Fixed Pad :=
  (byteVector 32).pair (countedFixed 32 (word.vector 32))

private def nonce := tagged [1] (byteVector 8)

structure Sumcheck (n width : Nat) where
  rounds : Fin n → Chunk width
  nonces : Fin n → Octets 8
  terminal : Chunk 2

private def sumcheck (n width : Nat) : Codec (Sumcheck n width) :=
  let rounds := countedFixed n ((element.vector width).vector n)
  let nonces := countedFixed n (nonce.vector n)
  (fixed (rounds.pair (nonces.pair (element.vector 2)))).transport {
    toFun := fun ⟨r, p, t⟩ => ⟨r, p, t⟩
    invFun := fun x => (x.rounds, x.nonces, x.terminal)
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

structure Sigma where
  rhoNonce : Octets 8
  first : Fin 32 → CompressedPrefix.Field
  attempt : Octets 32
  lift : Octets 32

private def sigma : Codec Sigma :=
  let fm := countedFixed 32 (word.vector 32)
  (fixed (nonce.pair (fm.pair ((byteVector 32).pair (byteVector 32))))).transport {
    toFun := fun ⟨r, f, a, l⟩ => ⟨r, f, a, l⟩
    invFun := fun x => (x.rhoNonce, x.first, x.attempt, x.lift)
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

structure Completion where
  zRoot : Octets 471
  auxRoot : Octets 471
  projection : Octets 707
  alphaNonce : Octets 8
  claim : E
  product : Sumcheck 5 2
  batching : Fin 4 → Octets 8
  fused : Sumcheck 21 3
  opening : Blob

private def completion : Codec Completion :=
  let root := fixed (countedFixed 471 (byteVector 471))
  let projection := fixed (countedFixed 707 (byteVector 707))
  let claim := fixed (tagged [1] element)
  let fields := root.pair <| root.pair <| projection.pair <| (fixed nonce).pair <|
    claim.pair <| (sumcheck 5 2).pair <| (fixed (nonce.vector 4)).pair <|
    (sumcheck 21 3).pair blob
  fields.transport {
    toFun := fun ⟨z, a, p, n, v, prod, b, f, o⟩ => ⟨z, a, p, n, v, prod, b, f, o⟩
    invFun := fun x => (x.zRoot, x.auxRoot, x.projection, x.alphaNonce, x.claim,
      x.product, x.batching, x.fused, x.opening)
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

structure Payload where
  aux : Chunk 12
  pads : Pad
  evaluation : E
  maskedPrefix : Blob
  maskedAuxiliary : Chunk 3
  sigma : Sigma
  completion : Completion

def Payload.padCommitment (p : Payload) : ByteArray := (pad.encode p.pads).toByteArray

private def afterEvaluation :=
  blob.pair <| (fixed (countedFixed 3 (element.vector 3))).pair <| sigma.pair completion

def codec : Codec Payload :=
  let fields := (fixed (element.vector 12)).pair <| (fixed pad).pair <|
    (fixed (countedFixed 1 element)).pair afterEvaluation
  fields.transport {
    toFun := fun ⟨a, p, y, r, z, s, c⟩ => ⟨a, p, y, r, z, s, c⟩
    invFun := fun x => (x.aux, x.pads, x.evaluation, x.maskedPrefix,
      x.maskedAuxiliary, x.sigma, x.completion)
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

private def coordinate (bits : Nat) (g : Fin 4) (i : Fin 40) : Int :=
  let value : Nat := (bits >>> (35 * (40*g.val + i.val))) % 2^35
  (value : Int) - 9855725433

/-- `akita-projection/src/codec.rs::ProjectionResponse::decode_packed` under the cut-2,
ring-dimension-256 setup in `adapter/src/setup.rs::build`. -/
def ProjectionBounds (bytes : Octets 707) : Prop :=
  let bits := wordValue bytes.val
  bits >>> 5600 ≤ 913991147879040 ∧
    ∀ g : Fin 4, (∀ i : Fin 40, (coordinate bits g i).natAbs ≤ 9855725433) ∧
      (∑ i : Fin 40, (coordinate bits g i).natAbs ^ 2) ≤ 97135323819075439184

private instance (bytes : Octets 707) : Decidable (ProjectionBounds bytes) := by
  unfold ProjectionBounds
  dsimp only
  infer_instance

theorem zero_padding {bytes : Octets 707} (h : ProjectionBounds bytes) :
    wordValue bytes.val >>> 5650 = 0 := by
  have high : wordValue bytes.val >>> 5600 < 2^50 := lt_of_le_of_lt h.1 (by decide)
  rw [show 5650 = 5600 + 50 from rfl, Nat.shiftRight_add, Nat.shiftRight_eq_div_pow]
  exact Nat.div_eq_of_lt high

def Valid (p : Payload) : Prop :=
  0 < p.maskedPrefix.1.val ∧ 0 < p.completion.opening.1.val ∧
    ProjectionBounds p.completion.projection

private instance (p : Payload) : Decidable (Valid p) := by
  unfold Valid
  infer_instance

/-- Parse the fixed two-round Whiteout payload. The nested Akita proofs and root commitments
remain opaque. Native verification must check them, the lift, nonces and sumcheck claims. -/
def decode (bs : Bytes) : Option Payload := do
  guard (bs.length ≤ 256 * 1024)
  let p ← codec.exact bs
  guard (Valid p)
  return p

theorem decode_iff (bs : Bytes) (p : Payload) :
    decode bs = some p ↔ bs.length ≤ 256 * 1024 ∧ bs = codec.encode p ∧ Valid p := by
  constructor
  · intro h
    obtain ⟨_, hsize, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, wire, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, valid, h⟩ := Option.bind_eq_some_iff.mp h
    cases Option.some.inj h
    simp only [guard, Option.ite_none_right_eq_some, pure, failure] at hsize valid
    exact ⟨hsize.1, (codec.exact_iff ..).mp wire, valid.1⟩
  · rintro ⟨size, rfl, valid⟩
    simp [decode, size, valid, (codec.exact_iff _ p).mpr rfl]

theorem pad_size (p : Payload) : p.padCommitment.size = 296 := by
  rw [Payload.padCommitment, List.size_toByteArray, pad.size]
  rfl

private def remaining (p : Payload) :=
  afterEvaluation.encode (p.maskedPrefix, p.maskedAuxiliary, p.sigma, p.completion)

private theorem framing (p : Payload) :
    codec.encode p = (element.vector 12).encode p.aux ++
      (pad.encode p.pads ++ (wordBytes 8 1 ++ element.encode p.evaluation)) ++ remaining p := by
  simp only [List.append_assoc]
  change _ = (element.vector 12).encode p.aux ++
    (pad.encode p.pads ++ (wordBytes 8 1 ++ (element.encode p.evaluation ++ remaining p)))
  rw [← List.append_assoc (wordBytes 8 1)]
  rfl

theorem pad_bytes (p : Payload) :
    (((codec.encode p).drop 192).take 296).toByteArray = p.padCommitment := by
  rw [framing, List.append_assoc, List.drop_left' (i:=192) ((element.vector 12).size p.aux),
    List.append_assoc, List.take_left' (i:=296) (pad.size p.pads)]
  rfl

private theorem sections {f : Envelope.Outer} {p : Payload}
    (wire : f.opening.2.val = codec.encode p) :
    Envelope.products f = some p.aux ∧ Envelope.innerCopy f = some p.evaluation := by
  unfold Envelope.products Envelope.innerCopy
  rw [wire, framing, Codec.exact_iff, Codec.exact_iff]
  constructor
  · rw [List.append_assoc, List.take_left' (i:=192) ((element.vector 12).size p.aux)]
    rfl
  · let head := (element.vector 12).encode p.aux ++ pad.encode p.pads ++ wordBytes 8 1
    have size : head.length = 496 := by
      simp only [head, List.length_append, Fixed.size, length_wordBytes]
      rfl
    rw [← List.append_assoc, ← List.append_assoc, List.append_assoc _ (element.encode p.evaluation),
      List.drop_left' size, List.take_left' (i:=16) (element.size p.evaluation)]
    rfl

/-- Check the inner payload and its evaluation copy against the outer proof, then expose
the 359 logical slots and the parsed opening. -/
def parse (f : Envelope.Outer) : Option (Slots E × Payload) := do
  let p ← decode f.opening.2.val
  if h : f.main.1.val = 22 then
    guard (p.evaluation = f.witnessValue)
    return (pack (Envelope.masked f h) (Envelope.auxAt p.aux), p)
  else none

theorem parse_pins {f : Envelope.Outer} {s : Slots E} {p : Payload}
    (h : parse f = some (s, p)) :
    Envelope.project f = some s ∧ p.evaluation = s 358 ∧ Envelope.auxAt p.aux = decodeAux s ∧
    decode f.opening.2.val = some p ∧
    ((f.opening.2.val.drop 192).take 296).toByteArray = p.padCommitment := by
  obtain ⟨_, parsed, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨len, h⟩ := Option.dite_none_right_eq_some.mp h
  obtain ⟨_, eq, h⟩ := Option.bind_eq_some_iff.mp h
  cases Option.some.inj h
  simp only [guard, Option.ite_none_right_eq_some, pure, failure] at eq
  have wire := ((decode_iff ..).mp parsed).2.1
  obtain ⟨products, copy⟩ := sections wire
  refine ⟨(Envelope.project_iff ..).mpr ⟨len, _, products, copy.trans (congrArg some eq.1),
    decode_pack .., decodeAux_pack ..⟩, ?_, (decodeAux_pack ..).symm, parsed, ?_⟩
  · exact eq.1
  · rw [wire, pad_bytes]

end Whiteout.Opening
