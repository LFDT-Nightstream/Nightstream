import W24TerminalData

/-! W24 terminal bridge adapted from Replay.VerifierRun20,
SuperNeo #296 (`68b0b0d`, Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
namespace ProtogaLattice.Akita.Fresh24.W24Terminal

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Link

noncomputable section

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}

variable {L B C S D : ℕ} (pub : Public) (proof : ByteArray)
  (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)

abbrev Trace (L B C D : ℕ) := List (Sponge.Base L B C ⊕ Sponge.Str D)

def logEntries (trace : Trace L B C D) : Log :=
  (trace.filterMap Sum.getRight?).map fun x => (x.array, Bytes.array (hash x))

def logOf := logEntries hash ((verifierRun pub proof).trace fs hash)

theorem entry {trace : Trace L B C D} {x : ByteArray} {short : x.size ≤ D}
    (seen : Sum.inr (strOf x short) ∈ trace) :
    (x, digestOf hash x) ∈ logEntries hash trace := by
  refine List.mem_map.mpr ⟨strOf x short, List.mem_filterMap.mpr ⟨_, seen, rfl⟩, ?_⟩
  simp only [array_strOf, digestOf, dite_eq_left short]

def HashCollision (trace : Trace L B C D) : Prop :=
  ∃ x y, Sum.inr x ∈ trace ∧ Sum.inr y ∈ trace ∧ x ≠ y ∧ hash x = hash y

theorem hashCollision {trace : Trace L B C D} (bad : Collision (logEntries hash trace)) :
    HashCollision hash trace := by
  obtain ⟨a, c, h, hx, hy, _, ne⟩ := bad
  obtain ⟨x, mx, lhs⟩ := List.mem_map.mp hx
  obtain ⟨y, my, rhs⟩ := List.mem_map.mp hy
  obtain ⟨(_ | v), ha, left⟩ := List.mem_filterMap.mp mx
  · cases left
  obtain ⟨(_ | u), hc, right⟩ := List.mem_filterMap.mp my
  · cases right
  cases left
  cases right
  have hx := Prod.mk.inj lhs
  have hy := Prod.mk.inj rhs
  exact ⟨x, y, ha, hc, fun eq => ne (hx.1.symm.trans ((congrArg Sponge.Str.array eq).trans hy.1)),
    Bytes.array_injective (hx.2.trans hy.2.symm)⟩

private theorem of_trace {trace : Trace L B C D} {s : Replayer} {b : Last}
    (fits : 4128 ≤ D) {e : Array Fq} {t : List (Array Fq)}
    (ee : eInput b.e = eBytes terminal e) (tt : tInput terminal b.t = tBytes terminal t)
    (askedE : ∀ short, Sum.inr (strOf (eBytes terminal e) short) ∈ trace)
    (askedT : ∀ short, Sum.inr (strOf (tBytes terminal t) short) ∈ trace)
    (de : digestOf hash (eInput b.e) = (terminalMessagesIn s 6).eDigest)
    (dt : digestOf hash (tInput terminal b.t) = (terminalMessagesIn s 6).tDigest) :
    Listed (logEntries hash trace) s b := by
  rw [Listed, ← de, ← dt]
  constructor
  · apply entry hash (x := eInput b.e) (short := (size_eInput b.e).trans_le (Nat.le_trans (by decide) fits))
    rw [inr_strOf_congr ee]
    exact askedE _
  · apply entry hash (x := tInput terminal b.t) (short := (size_tInput terminal b.t).trans_le fits)
    rw [inr_strOf_congr tt]
    exact askedT _

theorem listed {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (fits : 4128 ≤ D)
    (cp : Checkpoints E (pub.withOracles fs hash).sealed proof messages full z)
    {b : Last}
    (record : Record E (pub.withOracles fs hash).sealed
      (before (pub.withOracles fs hash).sealed proof messages) full z b) :
    Listed (logOf pub proof fs hash) (before (pub.withOracles fs hash).sealed proof messages) b := by
  obtain ⟨-, scripted, -⟩ := replay_of_accepted pub proof fs hash accepted cp.decoded
  rw [layout] at scripted
  obtain ⟨-, terminalAt, -⟩ := script24 scripted
  obtain ⟨setup, e, t, _, expanded, _, found, askedE, askedT⟩ :=
    verifierRun_blocks pub proof fs hash accepted cp.decoded terminalAt
  have eq : setup = full := Option.some.inj (expanded.symm.trans cp.terminalSetup)
  subst setup
  have shape : pub.layout.terminal.shape = terminal := by rw [layout]; rfl
  rw [shape] at found askedE askedT
  obtain ⟨ec, tc, found', ee, tt⟩ := record.reconstructed
  change lastBlocks terminal pub.layout.terminal.limit pub.layout.terminal.params full
    (terminalMessagesIn (before (pub.withOracles fs hash).sealed proof messages) 6)
    (terminalChallengesIn (before (pub.withOracles fs hash).sealed proof messages) 6)
    = some (ec, tc) at found'
  have same := Option.some.inj (found.symm.trans found')
  rw [← (Prod.mk.inj same).1] at ee
  rw [← (Prod.mk.inj same).2] at tt
  have eqHash : (pub.withOracles fs hash).sealed.digest = digestOf hash := rfl
  have dig := record.digests
  rw [Digests, eqHash] at dig
  exact of_trace hash (s := before (pub.withOracles fs hash).sealed proof messages) (b := b)
    fits ee tt askedE askedT dig.1 dig.2

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.entry
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.hashCollision
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.listed

end
end ProtogaLattice.Akita.Fresh24.W24Terminal
