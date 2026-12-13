import W24ReplayPass

/-! DR-034 experiment with both terminal hash inputs disclosed.
The original kind-17 encoding is a strict prefix of this envelope. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Terminal W24Link
open W24Link.PrefixLaw (K)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

noncomputable section

structure Packet (Id : Type) where
  entry : Id
  bytes : ByteArray

namespace Packet
variable {Id : Type} (cfg : Protocol Id) (p : Packet Id)

def body := p.bytes.extract 0 (p.bytes.size - 4672)

def terminalBytes := p.bytes.extract (p.bytes.size - 4672) p.bytes.size

def wrap (entry : Id) (raw : ByteArray) (pair : Pair) : Packet Id := ⟨entry, raw ++ pair.encode⟩

theorem split (entry : Id) (raw : ByteArray) {pair : Pair} (valid : pair.Valid) :
    (wrap entry raw pair).body = raw ∧
    Pair.parse (wrap entry raw pair).terminalBytes = some pair := by
  simp only [wrap, body, terminalBytes, ByteArray.size_append, Pair.size_encode valid,
    Nat.add_sub_cancel]
  rw [ByteArray.extract_append_eq_left rfl, ByteArray.extract_append_eq_right rfl
    (by rw [Pair.size_encode valid])]
  exact ⟨rfl, Pair.parse_encode valid⟩

theorem unique {pair : Pair} (parsed : Pair.parse p.terminalBytes = some pair) :
    p = wrap p.entry p.body pair := by
  have same := (Pair.parse_iff.mp parsed).2
  unfold wrap
  rw [← same, body, terminalBytes, ByteArray.extract_append_extract]
  simp

attribute [local irreducible] compact Pair.parse Pair.log

private def decode (entry : Id) (raw : ByteArray) (last : Option Pair) : Option (Input cfg × Pair) :=
  match last, compact (cfg.registry entry) raw with
  | some pair, some a => some (⟨entry, raw, a⟩, pair)
  | _, _ => none

def parse := decode cfg p.entry p.body (Pair.parse p.terminalBytes)

attribute [local irreducible] parse decode

theorem parse_sound {x : Input cfg} {pair : Pair} (ok : p.parse cfg = some (x, pair)) :
    x.entry = p.entry ∧ x.raw = p.body ∧ compact (cfg.registry x.entry) x.raw = some x.body ∧
    Pair.parse p.terminalBytes = some pair ∧ p = wrap x.entry x.raw pair := by
  cases last : Pair.parse p.terminalBytes with
  | none => simp [parse, decode, last] at ok
  | some pair' =>
    cases first : compact (cfg.registry p.entry) p.body with
    | none => simp [parse, decode, last, first] at ok
    | some a =>
      unfold parse decode at ok
      rw [last, first] at ok
      cases ok
      exact ⟨rfl, rfl, first, rfl, p.unique last⟩

theorem parse_wrap (x : Input cfg) {pair : Pair} (valid : pair.Valid)
    (parsed : compact (cfg.registry x.entry) x.raw = some x.body) :
    (wrap x.entry x.raw pair).parse cfg = some (x, pair) := by
  obtain ⟨h, tail⟩ := split x.entry x.raw valid
  rw [parse, h, tail]
  change decode cfg x.entry x.raw (some pair) = _
  unfold decode
  rw [parsed]

def Valid (fs : Source Id) : Prop :=
  ∃ (x : Input cfg) (pair : Pair), p.parse cfg = some (x, pair) ∧
    x.Verified (pair.log Keccak.sha3_256) fs

def fallback : Submission Id where
  raw := p.body
  pages _ := ⟨((p.entry, fun _ _ => 0), CanonicalData.initial (blank K)), fun _ => (0, 0), 0⟩

def verify : Ideal.Strategy Id :=
  match p.parse cfg with
  | none => .done p.fallback
  | some (x, pair) => x.collect (pair.log Keccak.sha3_256)

attribute [local irreducible] verify Input.collect

theorem budget : (p.verify cfg).Bound 568 := by
  unfold verify
  split
  · exact .done _ _
  · exact Input.collect_bound ..

theorem query_count (fs : Source Id) : ((p.verify cfg).queries fs).length =
    if (p.parse cfg).isSome then 568 else 0 := by
  unfold verify
  cases parsed : p.parse cfg with
  | none => rfl
  | some v => exact Input.collect_queries ..

theorem accepted {s : Supply} (pin : Sealed.Pinned s) {fs : Source Id} (ok : p.Valid cfg fs) :
    Ideal.Accepts cfg s ((p.verify cfg).run fs) fs ∧ idOf ((p.verify cfg).run fs) = p.entry := by
  obtain ⟨x, pair, parsed, checked⟩ := ok
  have obs : p.verify cfg = x.collect (pair.log Keccak.sha3_256) := by
    unfold verify
    rw [parsed]
  rw [obs]
  refine ⟨x.accepts _ _ pin checked, ?_⟩
  rw [Input.collected, Input.identity]
  exact (p.parse_sound cfg parsed).1

end Packet
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Packet.split
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Packet.unique
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Packet.parse_sound
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Packet.parse_wrap
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Packet.budget
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Packet.query_count
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Packet.accepted
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw
