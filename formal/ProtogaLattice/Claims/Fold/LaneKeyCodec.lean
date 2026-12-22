import ProtogaLattice.Proofs.Folding.Lane.KeyCodec

/-! # Kind-11 verifier key round trip, uniqueness and protocol separation -/

namespace ProtogaLattice.Claims.Fold

open Exec.LaneKey

theorem laneKey_canonical (p : Protocol) (bs : List UInt8) (key : Key) :
    decode p bs = some key ↔ bs = encode p key ∧ key.Valid :=
  Exec.LaneKey.canonical p bs key

theorem laneKey_decode_encode (p : Protocol) (key : Key) (valid : key.Valid) :
    decode p (encode p key) = some key :=
  Exec.LaneKey.decode_encode p key valid

theorem laneKey_injective (p : Protocol) {a b : Key} (ha : a.Valid) (hb : b.Valid)
    (eq : encode p a = encode p b) : a = b :=
  Exec.LaneKey.injective p ha hb eq

theorem laneKey_disjoint {p q : Protocol} (h : p ≠ q) (bs : List UInt8) {key : Key}
    (ok : decode p bs = some key) : decode q bs = none :=
  Exec.LaneKey.disjoint h bs ok

end ProtogaLattice.Claims.Fold
