import Fresh24Accepted
import NightstreamFPrime.Spec.Compression.Akita.Replay.TerminalJoin

/-! Successful replay includes the terminal setup expansion. The absent-setup case of
Akita #296's `Replayer.terminalWith` returns a mismatch. -/

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

theorem terminalSetupOfAccept {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept) :
    ∃ full, pub.sealed.setupFor pub.layout.terminal.setupCount = some full := by
  have ran := ((verifyProof_accept_iff pub proof).mp accepted).2
  have scripted : script pub.layout pub.plan = .ok pub.ops := verifyProof_scripted (pub := pub.sealed) ran
  rw [verifyProof_script pub.sealed proof scripted] at ran
  obtain ⟨messages, _, _, _, noStop⟩ := (verifyBytes_accept pub.sealed pub.ops proof).mp ran
  have replayed : (replay pub.sealed pub.ops proof messages).1 = none := by
    rcases stop : (replay pub.sealed pub.ops proof messages).1 with _ | (⟨i, site⟩ | ⟨i, site⟩ | ⟨i⟩)
    · rfl
    · exact False.elim ((noStop i site).1 stop)
    · exact False.elim ((noStop i site).2.1 stop)
    · exact False.elim ((noStop i "").2.2 stop)
  have last := (script24 (layout ▸ scripted)).2.1
  have success := (replay_step_ok pub.sealed proof messages replayed last).2
  cases h : pub.sealed.setupFor pub.layout.terminal.setupCount with
  | some full => exact ⟨full, rfl⟩
  | none =>
    rw [step_terminal] at success
    change pub.sealed.setupFor pub.sealed.layout.terminal.setupCount = none at h
    simp only [terminalValue, h, Option.map_none] at success
    contradiction

#audit_axioms ProtogaLattice.Akita.Fresh24.terminalSetupOfAccept

end ProtogaLattice.Akita.Fresh24
