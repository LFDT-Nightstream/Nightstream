import W24MaskedAddressComplete
import W24Padded

/-! Akita Lemma 10.47. The two terminal hash domains are disjoint by
length. The oracle returns the 32 bytes transmitted by the verifier. -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal

noncomputable section

def atom (x : ByteArray) : Atom := eFound [(x, ByteArray.empty)] ByteArray.empty
def stripe (x : ByteArray) : Stripe := fun i => tFound [(x, ByteArray.empty)] ByteArray.empty i

theorem atom_input (v : Atom) : atom (eInput v) = v := by
  apply eFound_eq (eLast := v)
  · exact List.mem_singleton_self _
  · exact fun _ h => (Prod.mk.inj (List.mem_singleton.mp h)).1

theorem stripe_input (v : ℕ → Atom) : stripe (tInput terminal v) = fun i : Fin terminal.innerRank => v i := by
  have row := tFound_eq (tLast := v) (record := [(tInput terminal v, ByteArray.empty)])
    (digest := ByteArray.empty) (by exact List.mem_singleton_self _) (by
      intro a ha
      exact (Prod.mk.inj (List.mem_singleton.mp ha)).1)
  funext i
  exact (congrFun row i).trans (ite_eq_left i.isLt)

def tag (x : ByteArray) : DigestValue := fun i =>
  ⟨(x[i.val]?.getD 0).toNat, UInt8.toNat_lt _⟩

attribute [local irreducible] Bytes.array

theorem tag_array (d : DigestValue) : tag (Bytes.array d) = d := by
  funext i
  simp only [tag, Bytes.getD_array, Bytes.byteAt, dite_eq_left i.isLt]

def digest (hash : Hash) (x : ByteArray) : ByteArray :=
  Bytes.array (hash (if x.size = 544 then .inl (atom x) else .inr (stripe x)))

theorem digest_e (hash : Hash) (e : Atom) :
    digest hash (eInput e) = Bytes.array (hash (.inl e)) := by
  rw [digest, size_eInput, ite_eq_left (by decide), atom_input]

theorem digest_t (hash : Hash) (t : ℕ → Atom) :
    digest hash (tInput terminal t) = Bytes.array (hash (.inr (fun r => t r))) := by
  rw [digest, size_tInput, ite_eq_right (by decide), stripe_input]

def inputs (pub : Public) (s : Replayer) (full : Array Fq) : Atom × Stripe :=
  match lastBlocks terminal pub.layout.terminal.limit pub.layout.terminal.params full
      (terminalMessagesIn s 6) (terminalChallengesIn s 6) with
  | some (e, t) => (atom (eBytes terminal e), stripe (tBytes terminal t))
  | none => (0, 0)

theorem inputs_eq {pub : Public} {s : Replayer} {full : Array Fq} {b : Last}
    (ok : Reconstructed pub s full b) :
    inputs pub s full = (b.e, fun r : Fin terminal.innerRank => b.t r) := by
  obtain ⟨e, t, found, he, ht⟩ := ok
  unfold inputs
  rw [found]
  exact Prod.ext ((congrArg atom he.symm).trans (atom_input _))
    ((congrArg stripe ht.symm).trans (stripe_input _))

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.atom_input
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.stripe_input
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.tag_array
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.digest_e
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.digest_t
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.inputs_eq
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
