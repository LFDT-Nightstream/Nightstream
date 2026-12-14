import W22Visible
import W22StageTerminal

/-! # W22 hidden terminal rows from digest queries visible before each draw -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (Row)
open Fresh24.W24Link.Work (state)
open Fresh24.W24Terminal (Last Log Collision lookup)

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
    {pub other : Public} {proof : ByteArray} {ms : Array Message} {k : ℕ}
    {full : Array Fq} {z : Array ℤ} {b : Last} {log : Log}
    {ideal : Option (List Duplex.Event → ℕ → ByteArray)}

def localLogged (pub : Public) (proof : ByteArray) (ms : Array Message)
    (row : Row E 4 6 5 7) (log : Log) (k : ℕ) :=
  localPages pub proof ms row (lookup log (localLast pub proof ms k)) k

theorem localLogged_replace (row : Row E 4 6 5 7) (log : Log)
    (same : ∀ off ≤ index k, state other proof ms off = reideal (state pub proof ms off) ideal) :
    localLogged other proof ms row log k = localLogged pub proof ms row log k := by
  have last : localLast other proof ms k = reideal (localLast pub proof ms k) ideal := same _ le_rfl
  unfold localLogged
  rw [last]
  exact localPages_replace row same (fun _ => rfl) (fun _ => rfl)

theorem localLogged_withDigest (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (digest : ByteArray → ByteArray) (proof : ByteArray) (ms : Array Message)
    (row : Row E 4 6 5 7) (log : Log) (k : ℕ) :
    localLogged (pub.withDigest digest) proof ms row log k = localLogged pub proof ms row log k := by
  have last : localLast (pub.withDigest digest) proof ms k = localLast pub proof ms k :=
    state_withDigest layout scripted digest proof ms (index_le k)
  rw [localLogged, localLogged, last, localPages_withDigest layout scripted]

theorem hidden_sizes (b : Last) :
    (eInput b.e).size = 544 ∧ (tInput terminal b.t).size = 4128 :=
  ⟨size_eInput20 b.e, size_tInput20 b.t⟩

def ListedAt (log : Log) (s : Replayer) (b : Last) (k : ℕ) : Prop :=
  (413 ≤ k → (tInput terminal b.t, (terminalMessagesIn s 6).tDigest) ∈ log) ∧
    (506 ≤ k → (eInput b.e, (terminalMessagesIn s 6).eDigest) ∈ log)

theorem lookup_or_collision {s : Replayer} (listed : ListedAt log s b k) :
    ((413 ≤ k → (lookup log s).t = rowsOf terminal b.t) ∧
      (506 ≤ k → (lookup log s).e = b.e)) ∨ Collision log := by
  by_cases bad : Collision log
  · exact .inr bad
  have one : ∀ a c h, (a, h) ∈ log → (c, h) ∈ log → a.size = c.size → a = c :=
    fun a c h ha hc size => Classical.byContradiction fun ne => bad ⟨a, c, h, ha, hc, size, ne⟩
  left
  constructor
  · intro h
    have found : ∃ rows, (tInput Key20.terminal rows, (terminalMessagesIn s 6).tDigest) ∈ log :=
      ⟨b.t, listed.1 h⟩
    have eq := one _ _ _ found.choose_spec (listed.1 h)
      ((size_tInput20 _).trans (size_tInput20 _).symm)
    simp only [lookup, tFound, dite_eq_left found]
    exact rowsOf_of_input (S := terminal) eq
  · intro h
    have found : ∃ e : Rq Key20.terminal.innerDegree,
        (eInput e, (terminalMessagesIn s 6).eDigest) ∈ log := ⟨b.e, listed.2 h⟩
    simp only [lookup, eFound, dite_eq_left found]
    exact eInput_injective (one _ _ _ found.choose_spec (listed.2 h)
      ((size_eInput20 _).trans (size_eInput20 _).symm))

theorem localLogged_eq_or_collision (row : Row E 4 6 5 7)
    (listed : ListedAt log (localLast pub proof ms k) b k) :
    localLogged pub proof ms row log k = localPages pub proof ms row b k ∨ Collision log := by
  rcases lookup_or_collision listed with ⟨rows, partialEq⟩ | bad
  · left
    let normalized : Last := ⟨b.e, rowsOf terminal b.t⟩
    trans localPages pub proof ms row normalized k
    · apply causal
      exact ⟨fun _ => ⟨rfl, rfl⟩, fun _ => rfl, fun _ => ⟨rfl, rfl⟩,
        fun _ => rfl, fun _ => ⟨rfl, rfl⟩, fun _ => rfl, fun _ => ⟨rfl, rfl⟩,
        fun _ => rfl, fun _ => ⟨rfl, rfl⟩, fun _ => rfl, fun _ => ⟨rfl, rfl⟩,
        fun h => ⟨rfl, rows h⟩, fun h => ⟨rfl, rfl, partialEq h⟩, fun _ => rfl⟩
    · simp only [localPages, pages, normalized]
      erw [stateOf_rows (S := terminal) (terminalMessagesIn (localLast pub proof ms k) 6) b.t]
  · exact .inr bad

def LoggedBefore (digest : ByteArray → ByteArray) (b : Last) (log : Log) (k : ℕ) : Prop :=
  (413 ≤ k → (tInput terminal b.t, digest (tInput terminal b.t)) ∈ log) ∧
    (506 ≤ k → (eInput b.e, digest (eInput b.e)) ∈ log)

variable [Fintype E] [DecidableEq E]
    (cp : Checkpoints E pub proof ms full z)
    (ev : TerminalEvidence E pub (lastState pub proof ms) full z b)
    (hi : k < 507)

include cp ev hi

theorem digest_t (le : 413 ≤ k) :
    (terminalMessagesIn (localLast pub proof ms k) 6).tDigest = pub.digest (tInput terminal b.t) :=
  (localState cp.layout cp.scripted hi proof ms le).2.trans ev.digestT.symm

theorem digest_e (le : 506 ≤ k) :
    (terminalMessagesIn (localLast pub proof ms k) 6).eDigest = pub.digest (eInput b.e) :=
  (localPartials cp.layout cp.scripted hi proof ms le).2.trans ev.digestE.symm

theorem logged_before (logged : LoggedBefore pub.digest b log k) :
    ListedAt log (localLast pub proof ms k) b k := by
  constructor
  · intro le
    rw [digest_t cp ev hi le]
    exact logged.1 le
  · intro le
    rw [digest_e cp ev hi le]
    exact logged.2 le

theorem localLogged_eq (row : Row E 4 6 5 7)
    (logged : LoggedBefore pub.digest b log k) (clean : ¬ Collision log) :
    localLogged pub proof ms row log k =
      pages ⟨foldState pub proof ms, lastState pub proof ms, row, b, z⟩ k :=
  ((localLogged_eq_or_collision row (logged_before cp ev hi logged)).resolve_right clean).trans
    (localPages_eq cp row b hi)

end
end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localLogged_replace
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localLogged_withDigest
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.hidden_sizes
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.lookup_or_collision
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localLogged_eq_or_collision
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.digest_t
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.digest_e
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.logged_before
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localLogged_eq
