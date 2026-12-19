import Fresh24Replay
import NightstreamFPrime.Spec.Compression.Akita.Replay.RunProof

/-! W24 instance of SuperNeo #296 `Replay.RunProof.verifyProof_accept` at `68b0b0d`. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

theorem accepted24 {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.sealed.setupFor pub.layout.terminal.setupCount = some full) :
    pub.shaped = true ∧ ∃ messages, decode pub.ops proof = .ok (messages, 0) ∧
      works pub.sealed pub.ops proof messages = true ∧
      (replay pub.sealed pub.ops proof messages).1 = none ∧
      (∀ level : Fin 6,
        let s := stateBefore pub.sealed proof messages pub.ops (fusedIndex pub.layout level)
        foldRunIn pub.sealed s level (fold24 level) =
          some ((recordedIn s ⟨level, "fused.point", none⟩).toList,
            firstIn s ⟨level, "witness_evaluation", none⟩)) ∧
      (let s := stateBefore pub.sealed proof messages pub.ops (fusedIndex pub.layout 0)
       ∃ o, stage3In s 0 rootPlan = some o ∧ offloadRunIn pub.sealed s 0 (fold24 0) rootPlan =
         some (((recordedIn s ⟨0, "fused.point", none⟩).toList,
           firstIn s ⟨0, "witness_evaluation", none⟩), o)) ∧
      let s := stateBefore pub.sealed proof messages pub.ops (pub.ops.size - 1)
      ∃ out, terminalRun pub.layout.terminal.shape pub.sealed.digest pub.layout.terminal.limit
        pub.layout.terminal.params full (terminalMessagesIn s 6) (terminalChallengesIn s 6) =
          .ok out := by
  obtain ⟨shaped, ran⟩ := (verifyProof_accept_iff pub proof).mp accepted
  have scripted : script pub.layout pub.plan = .ok pub.ops := verifyProof_scripted (pub := pub.sealed) ran
  obtain ⟨ends, last, _, off, levels⟩ := script24 (layout ▸ scripted)
  rw [← layout] at off levels
  obtain ⟨messages, decoded, works, replayed, _, folds, offload, _, term⟩ :=
    verifyProof_accept pub.sealed proof scripted ends terminalSetup ran
  refine ⟨shaped, messages, decoded, works, replayed, ?_, ?_, term _ _ last⟩
  · intro level
    obtain ⟨at_, ⟨r, a, e, shape⟩, _, _⟩ := (levels level).1
    exact folds _ _ _ _ r a e at_ shape
  · obtain ⟨⟨r, a, e, b, t, shape⟩, _⟩ := off
    exact offload _ _ _ _ _ r a e b t (levels 0).1.at_ shape

#audit_axioms ProtogaLattice.Akita.Fresh24.accepted24

end ProtogaLattice.Akita.Fresh24
