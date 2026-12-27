import tests.Whiteout.Adapter
import tests.Whiteout.CompletionProof

/-! # Completion checks at the verifier boundary -/

namespace Whiteout.Completion
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

def capture (x : Chunk 241) : Challenges where
  product i := x ⟨i.val, by omega⟩
  fused i := x ⟨6 + i.val, by omega⟩
  weights i := x ⟨27 + i.val, by omega⟩
  tauPad i := x ⟨187 + i.val, by omega⟩
  tauAux i := x ⟨208 + i.val, by omega⟩
  bEta := x 229
  gamma := x 230
  zeta := x 231
  tauGroup := x 232
  projectionAt := x 233
  linearZ := x 234
  linearAux := x 235

def Consistent (p : Opening.Payload) (v : Chunk 241) : Prop :=
  let c := capture v
  productClaim p c = v 5 ∧ fusedInput p c = v 236 ∧ zPad c = v 237 ∧
    auxPad c = v 238 ∧ auxEq c = v 239 ∧ fusedClaim p c = v 240

private instance (p : Opening.Payload) (v : Chunk 241) : Decidable (Consistent p v) := by
  unfold Consistent
  infer_instance

def SamePayload (x : Adapter.Instance) (p : Opening.Payload) : Prop :=
  p.padCommitment = x.padCommitment ∧ p.evaluation = x.wire 358 ∧
    Envelope.auxAt p.aux = decodeAux x.wire

private instance (x : Adapter.Instance) (p : Opening.Payload) : Decidable (SamePayload x p) := by
  unfold SamePayload
  infer_instance

def gate (x : Adapter.Instance) (p : Opening.Payload) (v : Chunk 241) : Bool :=
  decide (SamePayload x p) && decide (Consistent p v) && check p (capture v)

theorem gate_iff (x : Adapter.Instance) (p : Opening.Payload) (v : Chunk 241) :
    gate x p v = true ↔ SamePayload x p ∧ Consistent p v ∧ check p (capture v) = true := by
  simp [gate, and_assoc]

theorem gate_claims {x : Adapter.Instance} {p : Opening.Payload} {v : Chunk 241} {t : Tables}
    (ok : gate x p v = true) (aligned : Aligned p (capture v) t) (good : Good p (capture v) t) :
    SamePayload x p ∧ Claims p (capture v) t :=
  ⟨((gate_iff ..).mp ok).1, transfer ((gate_iff ..).mp ok).2.2 aligned good⟩

def run (bs : Bytes) : Option ByteArray := do
  match bs with
  | 0 :: input => Adapter.run input
  | 1 :: input =>
    let x ← Adapter.read (input.take 9771)
    let (v, wire) ← CompressedPrefix.readFixed (element.vector 241) (input.drop 9771)
    let p ← Opening.decode wire
    guard (gate x p v)
    let (t,rows) ← x.prepare
    return Adapter.encode x.registration t rows
  | _ => none

end Whiteout.Completion
