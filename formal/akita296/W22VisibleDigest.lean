import W22VisibleLog

/-! # W22 visible terminal blocks and their authenticated digests -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (Row)
open Fresh24.W24Terminal (Last)

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
    {pub : Public} {proof : ByteArray} {ms : Array Message} {k : ℕ}
    {full : Array Fq} {z : Array ℤ} {b sent : Last}

theorem pages_t (x : Source E) (le : 413 ≤ k) :
    (pages x k).state ⟨4, by decide⟩ = fun i : Fin terminal.innerRank => x.hidden.t i := by
  change (if 413 ≤ k then stateOf terminal (terminalMessagesIn x.last 6) x.hidden.t else 0) ⟨4, by decide⟩ = _
  rw [ite_eq_left le]
  rfl

theorem pages_e (x : Source E) (le : 506 ≤ k) :
    (pages x k).partials ⟨4, by decide⟩ = x.hidden.e := by
  change (if 506 ≤ k then partialsOf terminal (terminalMessagesIn x.last 6) x.hidden.e else 0) ⟨4, by decide⟩ = _
  rw [ite_eq_left le]
  rfl

theorem localPages_t (row : Row E 4 6 5 7) (le : 413 ≤ k) :
    (localPages pub proof ms row b k).state ⟨4, by decide⟩ = fun i : Fin terminal.innerRank => b.t i :=
  pages_t ⟨localFold pub proof ms k, localLast pub proof ms k, row, b, #[]⟩ le

theorem localPages_e (row : Row E 4 6 5 7) (le : 506 ≤ k) :
    (localPages pub proof ms row b k).partials ⟨4, by decide⟩ = b.e :=
  pages_e ⟨localFold pub proof ms k, localLast pub proof ms k, row, b, #[]⟩ le

def Transmitted (pub : Public) (proof : ByteArray) (ms : Array Message) (sent : Last) : Prop :=
  pub.digest (tInput terminal sent.t) = (terminalMessagesIn (localLast pub proof ms 413) 6).tDigest ∧
  pub.digest (eInput sent.e) = (terminalMessagesIn (localLast pub proof ms 506) 6).eDigest

def Conflict (pub : Public) (x y : ByteArray) : Prop :=
  x.size = y.size ∧ x ≠ y ∧ pub.digest x = pub.digest y

def PairConflict (pub : Public) (sent b : Last) : Prop :=
  Conflict pub (eInput sent.e) (eInput b.e) ∨
    Conflict pub (tInput terminal sent.t) (tInput terminal b.t)

variable [Fintype E] [DecidableEq E]
    (cp : Checkpoints E pub proof ms full z)
    (ev : TerminalEvidence E pub (lastState pub proof ms) full z b)

include cp ev

theorem digest_pair :
    ((terminalMessagesIn (localLast pub proof ms 506) 6).eDigest,
      (terminalMessagesIn (localLast pub proof ms 413) 6).tDigest) =
      (pub.digest (eInput b.e), pub.digest (tInput terminal b.t)) :=
  Prod.ext (digest_e cp ev (k := 506) (by decide) le_rfl)
    (digest_t cp ev (k := 413) (by decide) le_rfl)

theorem transmitted_iff :
    Transmitted pub proof ms sent ↔
      pub.digest (tInput terminal sent.t) = pub.digest (tInput terminal b.t) ∧
      pub.digest (eInput sent.e) = pub.digest (eInput b.e) := by
  rw [Transmitted, digest_t cp ev (k := 413) (by decide) le_rfl,
    digest_e cp ev (k := 506) (by decide) le_rfl]

theorem transmitted : Transmitted pub proof ms b :=
  (transmitted_iff cp ev).mpr ⟨rfl, rfl⟩

theorem transmitted_eq_or_collision (valid : Transmitted pub proof ms sent) :
    (eInput sent.e = eInput b.e ∧ tInput terminal sent.t = tInput terminal b.t) ∨
      PairConflict pub sent b := by
  obtain ⟨ht, he⟩ := (transmitted_iff cp ev).mp valid
  by_cases e : eInput sent.e = eInput b.e
  · by_cases t : tInput terminal sent.t = tInput terminal b.t
    · exact .inl ⟨e, t⟩
    · exact .inr (.inr ⟨(hidden_sizes sent).2.trans (hidden_sizes b).2.symm, t, ht⟩)
  · exact .inr (.inl ⟨(hidden_sizes sent).1.trans (hidden_sizes b).1.symm, e, he⟩)

end
end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.pages_t
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.pages_e
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.transmitted_iff
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.transmitted
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.transmitted_eq_or_collision
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localPages_t
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localPages_e
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.digest_pair
