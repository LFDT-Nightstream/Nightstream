import W22ReplayKey

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.W22.Registered

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

def matrix := Replay.Setup.expand Replay.Setup.sampleSeed 458752

private theorem seeded (session : ByteArray) (claim : Statement) {whole : Array Fq}
    (expanded : matrix = some whole) (n : ℕ) (size : 0 < n ∧ n ≤ 112) :
    ∃ prefixRows, (publicInput session claim).sealed.setupFor (n * Replay.Setup.pageSize) =
      some prefixRows ∧ prefixRows.size = n * Replay.Setup.pageSize ∧
      prefixRows.toList = whole.toList.take (n * Replay.Setup.pageSize) := by
  rw [Fresh24.sealedSetup _ rfl _ (by unfold Replay.Setup.pageSize; omega)]
  apply Fresh24.firstPages _ n (112 - n)
  rw [Nat.add_sub_of_le size.2]
  exact expanded

theorem foldSetup (session : ByteArray) (claim : Statement) {whole : Array Fq}
    (expanded : matrix = some whole) (level : Fin 6) :
    ∃ rows, (publicInput session claim).sealed.setupFor (fold22 level).setupCount = some rows ∧
      rows.size = (fold22 level).setupCount ∧
      rows.toList = whole.toList.take (fold22 level).setupCount := by
  let n := ![88, 96, 80, 112, 64, 32] level
  have count : (fold22 level).setupCount = n * Replay.Setup.pageSize := by
    unfold n
    revert level
    decide +kernel
  rw [count]
  apply seeded session claim expanded
  unfold n
  revert level
  decide

theorem terminalSetup (session : ByteArray) (claim : Statement) {whole : Array Fq}
    (expanded : matrix = some whole) :
    ∃ rows, (publicInput session claim).sealed.setupFor layout.terminal.setupCount = some rows ∧
      rows.size = 131072 ∧ rows.toList = whole.toList.take 131072 :=
  seeded session claim expanded 32 (by decide)

private theorem setupOfLast (pub : Public) (proof : ByteArray) {operations : Array Op}
    (generated : script pub.layout pub.plan = .ok operations)
    (last : operations[operations.size - 1]? = some (.terminal 6))
    (passed : runProof pub proof = .verdict .accept) :
    ∃ full, pub.setupFor pub.layout.terminal.setupCount = some full := by
  rw [verifyProof_script pub proof generated] at passed
  obtain ⟨messages, _, _, _, stops⟩ := (verifyBytes_accept pub operations proof).mp passed
  have ran : (replay pub operations proof messages).1 = none := by
    rcases stop : (replay pub operations proof messages).1 with _ | (i | i | i)
    · rfl
    · exact absurd stop (stops _ _).1
    · exact absurd stop (stops _ _).2.1
    · exact absurd stop (stops _ "").2.2
  have stepped := (replay_step_ok pub proof messages ran last).2
  rw [step_terminal] at stepped
  unfold terminalValue at stepped
  cases found : pub.setupFor pub.layout.terminal.setupCount with
  | some full => exact ⟨full, rfl⟩
  | none =>
    simp only [found, Option.map_none] at stepped
    cases stepped

theorem acceptedSetup (session : ByteArray) (claim : Statement) (proof : ByteArray)
    (passed : verifyProof (publicInput session claim) proof = .verdict .accept) :
    ∃ full, (publicInput session claim).sealed.setupFor layout.terminal.setupCount = some full :=
  setupOfLast (publicInput session claim).sealed proof scripted (script22 scripted).2.1
    ((verifyProof_accept_iff _ proof).mp passed).2

theorem accepted (session : ByteArray) (claim : Statement) (proof : ByteArray)
    (passed : verifyProof (publicInput session claim) proof = .verdict .accept)
    {full : Array Fq} (setup : (publicInput session claim).sealed.setupFor
      layout.terminal.setupCount = some full) :
    let pub := (publicInput session claim).sealed
    claim.Shaped group ∧ ∃ messages, decode ops proof = .ok (messages, 0) ∧
      works pub ops proof messages = true ∧ (replay pub ops proof messages).1 = none ∧
      (∀ level : Fin 6,
        let s := stateBefore pub proof messages ops (fusedIndex layout level)
        foldRunIn pub s level (fold22 level) =
          some ((recordedIn s ⟨level, "fused.point", none⟩).toList,
            firstIn s ⟨level, "witness_evaluation", none⟩)) ∧
      let s := stateBefore pub proof messages ops (ops.size - 1)
      ∃ out, terminalRun layout.terminal.shape pub.digest layout.terminal.limit
        layout.terminal.params full (terminalMessagesIn s 6) (terminalChallengesIn s 6) =
          .ok out := by
  obtain ⟨valid, ran⟩ := (verifyProof_accept_iff _ proof).mp passed
  obtain ⟨ends, last, _, levels⟩ := script22 scripted
  obtain ⟨messages, decoded, work, replayed, _, folds, _, _, term⟩ :=
    verifyProof_accept (publicInput session claim).sealed proof scripted ends setup ran
  refine ⟨(shaped session claim).mp valid, messages, decoded, work, replayed, ?_, term _ _ last⟩
  intro level
  obtain ⟨at_, ⟨r, a, e, shape⟩, _, _⟩ := (levels level).1
  exact folds _ _ _ _ r a e at_ shape

end ProtogaLattice.Akita.W22.Registered

#audit_axioms ProtogaLattice.Akita.W22.Registered.foldSetup
#audit_axioms ProtogaLattice.Akita.W22.Registered.terminalSetup
#audit_axioms ProtogaLattice.Akita.W22.Registered.accepted
#audit_axioms ProtogaLattice.Akita.W22.Registered.acceptedSetup
