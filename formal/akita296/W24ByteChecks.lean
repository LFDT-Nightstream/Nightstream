import W24ByteEncoding
import W24ByteLaw
import W24ByteProgram

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.ByteChecks

open NightstreamFPrime.Spec.Compression.Akita.Digest
open ByteOracle
open scoped BigOperators

noncomputable section

variable (x : ByteArray) (choose : DigestValue → Input)

def prover : Run Unit Bool ByteArray DigestValue (DigestValue × DigestValue × DigestValue) :=
  .digest x fun a => .challenge () fun _ => .digest (encodeInput (choose a)) fun b =>
    .digest x fun c => .done (a, b, c)

abbrev Replies := DigestValue × DigestValue × DigestValue × DigestValue

def verifier (v : DigestValue × DigestValue × DigestValue) : Run Unit Bool Input DigestValue Replies :=
  .digest (choose v.1) fun d => .done (v.1, v.2.1, v.2.2, d)

def experiment := (prover x choose).follow fun v => encode encoding (verifier choose v)

variable (fs : Unit → Bool) (score : Replies → ℝ)

theorem calls (hash : ByteArray → DigestValue) :
    (experiment x choose).trace fs hash =
      [.inr x, .inl (), .inr (encodeInput (choose (hash x))), .inr x, .inr (encodeInput (choose (hash x)))] :=
  rfl

theorem charge (n : ℕ) : (prover x choose).Total n ↔ 4 ≤ n := by
  constructor
  · intro paid
    simpa [prover, Run.trace] using paid.length_le (fun _ => false) (fun _ => Classical.arbitrary DigestValue)
  · intro le
    have bound : (prover x choose).Total 4 :=
      .digest _ _ _ fun _ => .challenge _ _ _ fun _ => .digest _ _ _ fun _ => .digest _ _ _ fun _ => .done _ _
    exact bound.mono le

theorem malformed (miss : encoding.read x = none) :
    mean fs score (experiment x choose) empty =
      𝔼 a : DigestValue, 𝔼 b : DigestValue, score (a, b, a, b) := by
  have disjoint (a : DigestValue) : encodeInput (choose a) ≠ x :=
    fun eq => (encoding_read_none x).mp miss ⟨_, eq⟩
  change mean fs score ((prover x choose).follow fun v => encode encoding (verifier choose v)) empty = _
  simp [prover, verifier, Run.follow, encode, mean, empty, store, encoding, disjoint, Ne.symm (disjoint _)]

theorem empty_bytes :
    mean fs score (experiment ByteArray.empty choose) empty =
      𝔼 a : DigestValue, 𝔼 b : DigestValue, score (a, b, a, b) :=
  malformed _ choose fs score (encoding_read_bad_length _ (by decide) (by decide))

def extraQuery : Run Unit Bool ByteArray DigestValue DigestValue :=
  .challenge () fun b =>
    if b then .digest ⟨#[1]⟩ fun _ => .digest ByteArray.empty .done
    else .digest ByteArray.empty .done

theorem rewind (outside : ByteArray → DigestValue) (hash : Input → DigestValue) (b : Bool) :
    (supply encoding outside extraQuery).eval (fun _ => b) hash = outside ByteArray.empty := by
  cases b <;> rfl

theorem repeated (m : Input) :
    mean fs score (experiment (encodeInput m) (fun _ => m)) empty =
      𝔼 d : DigestValue, score (d, d, d, d) := by
  simp [experiment, prover, verifier, Run.follow, encode, mean, empty, store, encoding]

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.ByteChecks
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.ByteChecks.calls
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.ByteChecks.charge
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.ByteChecks.malformed
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.ByteChecks.empty_bytes
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.ByteChecks.repeated
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.ByteChecks.rewind
