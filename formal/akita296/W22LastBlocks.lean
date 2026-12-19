import W22VisibleDigest
import W22MaskedAddress
import W24ShortHash

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer Native
open Fresh24.W24Terminal (Last)
open Fresh24.Factored.Small.Ideal.Short (atom stripe tag tag_array atom_input)

noncomputable section

def messages (pub : Replay.Public) (proof : ByteArray) : Array Message :=
  match decode pub.ops proof with
  | .ok (ms, _) => ms
  | .error _ => #[]

def fullSetup (pub : Replay.Public) := (pub.setupFor pub.layout.terminal.setupCount).getD #[]

def before (pub : Replay.Public) (proof : ByteArray) := lastState pub proof (messages pub proof)

def response (pub : Replay.Public) (proof : ByteArray) :=
  (Golomb.decode pub.layout.terminal.params (terminalMessagesIn (before pub proof) 6).payload).getD #[]

def hidden (pub : Replay.Public) (proof : ByteArray) : Last :=
  let s := before pub proof
  match lastBlocks terminal pub.layout.terminal.limit pub.layout.terminal.params (fullSetup pub)
      (terminalMessagesIn s 6) (terminalChallengesIn s 6) with
  | some (e, t) => ⟨atom (eBytes terminal e), fun i =>
      if h : i < terminal.innerRank then stripe (tBytes terminal t) ⟨i,h⟩ else 0⟩
  | none => ⟨0, fun _ => 0⟩

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] [Fintype E] [DecidableEq E]
    {pub : Replay.Public} {proof : ByteArray} {ms : Array Message}
    {full : Array Fq} {z : Array ℤ} {b : Last}

theorem stripe_input (t : ℕ → Atom) :
    stripe (tInput terminal t) = fun i : Fin terminal.innerRank => t i := by
  have row := tFound_eq (tLast := t) (record := [(tInput terminal t, ByteArray.empty)])
    (digest := ByteArray.empty) (by exact List.mem_singleton_self _) (by
      intro a ha
      exact (Prod.mk.inj (List.mem_singleton.mp ha)).1)
  funext i
  exact (congrFun row i).trans (ite_eq_left i.isLt)

theorem replay_values (cp : Checkpoints E pub proof ms full z) :
    messages pub proof = ms ∧ fullSetup pub = full ∧ response pub proof = z := by
  have parsed : messages pub proof = ms := by simp [messages, cp.decoded]
  exact ⟨parsed, by simp [fullSetup, cp.terminalSetup], by simp [response, before, parsed, cp.response]⟩

theorem reconstructed (accepted : runProof pub proof = .verdict .accept)
    (cp : Checkpoints E pub proof ms full z)
    (ev : Stage.TerminalEvidence E pub (lastState pub proof ms) full z b) :
    hidden pub proof = ⟨b.e, rowsOf terminal b.t⟩ := by
  obtain ⟨ends, terminalAt, _⟩ := script22 (cp.layout ▸ cp.scripted)
  obtain ⟨msgs, decoded, _, _, _, _, _, _, term⟩ :=
    verifyProof_accept pub proof cp.scripted ends cp.terminalSetup accepted
  rw [cp.decoded] at decoded
  cases decoded
  obtain ⟨out, checked⟩ := term _ _ terminalAt
  have shape : pub.layout.terminal.shape = terminal := by rw [cp.layout]; rfl
  rw [shape] at checked
  obtain ⟨⟨eb, tb⟩, _, _, found⟩ := lastBlocks_of_ok terminal checked
  obtain ⟨he, ht⟩ := lastBlocks_unique (E := E) terminal rfl (by decide) (by decide)
    found cp.response (eLast := b.e) (tLast := b.t) ev.equations.evaluation ev.equations.inner
  obtain ⟨parsed, setup, _⟩ := replay_values cp
  unfold hidden before lastState
  rw [parsed, setup]
  dsimp only
  rw [found]
  dsimp only
  rw [← he, ← ht]
  erw [atom_input b.e, stripe_input b.t]
  rfl

theorem hidden_pages (accepted : runProof pub proof = .verdict .accept)
    (cp : Checkpoints E pub proof ms full z)
    (ev : Stage.TerminalEvidence E pub (lastState pub proof ms) full z b)
    (row : Fresh24.W24Link.Row E 4 6 5 7) (k : ℕ) :
    Stage.pages ⟨foldState pub proof (messages pub proof), before pub proof, row,
      hidden pub proof, response pub proof⟩ k =
    Stage.pages ⟨foldState pub proof ms, lastState pub proof ms, row, b, z⟩ k := by
  obtain ⟨parsed, _, reply⟩ := replay_values cp
  rw [before, parsed, reply, reconstructed accepted cp ev]
  unfold Stage.pages
  dsimp only
  erw [stateOf_rows (S := terminal) (terminalMessagesIn (lastState pub proof ms) 6) b.t]

theorem before_digest (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (digest : ByteArray → ByteArray)
    (proof : ByteArray) :
    before (pub.withDigest digest) proof = before pub proof := by
  have size : pub.ops.size - 1 = Stage.lastCut := by
    have erased := script_erase (layout ▸ scripted)
    rw [size_skeleton erased]
    rfl
  exact Stage.state_withDigest layout scripted digest proof (messages pub proof) size.le

theorem hidden_digest (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (digest : ByteArray → ByteArray)
    (proof : ByteArray) :
    hidden (pub.withDigest digest) proof = hidden pub proof := by
  unfold hidden
  rw [before_digest layout scripted]
  rfl

end
end ProtogaLattice.Akita.W22.Short

#audit_axioms ProtogaLattice.Akita.W22.Short.replay_values
#audit_axioms ProtogaLattice.Akita.W22.Short.reconstructed
#audit_axioms ProtogaLattice.Akita.W22.Short.hidden_pages
#audit_axioms ProtogaLattice.Akita.W22.Short.hidden_digest
