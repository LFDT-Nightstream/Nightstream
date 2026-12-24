import ProtogaLattice.Claims.Fold.LaneKeyCodec
import tests.Meta.AxiomAudit

/-! # Full and compact LaneKey envelopes -/

namespace ProtogaLattice.Tests.ExecLaneKeyCodec

open Exec.LaneKey

/-- Kind 11 decodes exactly the valid canonical keys, injectively within each protocol and disjointly across protocols. -/
def LaneKeyWireCodec : Prop :=
  (∀ p bs key, decode p bs = some key ↔ bs = encode p key ∧ key.Valid) ∧
  (∀ p key, key.Valid → decode p (encode p key) = some key) ∧
  (∀ p a b, a.Valid → b.Valid → encode p a = encode p b → a = b) ∧
  ∀ p q, p ≠ q → ∀ bs key, decode p bs = some key → decode q bs = none

theorem laneKeyWireCodec : LaneKeyWireCodec :=
  ⟨Claims.Fold.laneKey_canonical, Claims.Fold.laneKey_decode_encode,
    fun p _ _ => Claims.Fold.laneKey_injective p,
    fun _ _ h bs _ => Claims.Fold.laneKey_disjoint h bs⟩

private def sample (op : U64) : Key :=
  ⟨16, 4, 64, op, 18, 17,
    ⟨1, ⟨1, fun _ => (7, ⟨1, fun _ => 0⟩)⟩, 4, fun _ => ⟨1, fun _ => (2, 3, 9)⟩⟩,
    ![10,11,12,13]⟩

private def checks (p q : Protocol) (op : U64) (v : UInt8) : Bool :=
  let bs := encode p (sample op)
  bs.take 5 == [80,71,76,11,v] && (decode p bs).any (fun k => encode p k == bs) &&
    (decode q bs).isNone && (decode p (bs ++ [0])).isNone

#guard checks .full .compact 128 1
#guard checks .compact .full 128 2
#guard checks .full .compact 27 3
#guard checks .compact .full 27 4
#guard (encode .compact (sample 27)).take 29 ==
  [80,71,76,11,4,16,0,0,0,4,0,0,0,64,0,0,0,27,0,0,0,0,0,0,0,18,0,0,0]

#guard [Protocol.full, .compact].all fun p =>
  let bs := encode p (sample 27)
  (decode p (bs.set 17 128)).isNone && (decode p (bs.set 17 21)).isNone &&
    (decode p (bs.set 17 28)).isNone &&
    (decode p (bs.set 5 18)).isNone && (decode p (bs.set 4 5)).isNone &&
    (decode p (bs.set 53 1)).isNone && (decode p (bs.set 69 9)).isNone &&
    (decode p (bs.take 41 ++ Exec.wordBytes 8 Params.v1Modulus ++ bs.drop 49)).isNone &&
    (decode p bs.dropLast).isNone

#guard
  let le4 := Exec.wordBytes 4
  let le8 := Exec.wordBytes 8
  encode .full (sample 27) == [[80,71,76,11,3], le4 16, le4 4, le4 64, le8 27, le4 18, le4 17,
    le4 1, le4 1, le8 7, le4 1, le4 0, le4 4, le4 1, le4 2, le4 3, le8 9,
    le8 10, le8 11, le8 12, le8 13].flatten

end ProtogaLattice.Tests.ExecLaneKeyCodec

#audit_axioms ProtogaLattice.Exec.LaneKey.body_iff
#audit_axioms ProtogaLattice.Exec.LaneKey.canonical
#audit_axioms ProtogaLattice.Exec.LaneKey.decode_encode
#audit_axioms ProtogaLattice.Exec.LaneKey.injective
#audit_axioms ProtogaLattice.Exec.LaneKey.cross_protocol
#audit_axioms ProtogaLattice.Exec.LaneKey.disjoint
#audit_axioms ProtogaLattice.Tests.ExecLaneKeyCodec.laneKeyWireCodec
