import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundReads

/-! The soundness bound of the byte verifier `verifyProof` for a schedule, under the ideal sponge
and the ideal digest only (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23,
Theorem 10.17, Lemma 10.47 with (213), and Section 10.3; `docs/akita-work/w22/design.md`;
`SECURITY_MODEL.md`, `[KECCAK]`; `Replay/SoundModel.lean`, `Replay/SoundReads.lean`,
`Replay/SoundGame.lean`, `Replay/SoundPositions.lean`, `Replay/Sound20Count.lean`,
`Replay/SoundChain.lean`).

- `Script.assembly`, `Model.bad_closed_le`: a bad event of the experiment has probability at most
  `(C(Q_dig + 2, 2) + 2·(Q + n)·(Q_dig + 2))/|Bytes 32|`.
- `Model.closedProver_spread`: the recording prover on a closed run has at most `Q` different
  keys of each stage, `Q` the count of the run before `closed`.
- `Model.guarded`: the bound `Model.bound` for the recording prover on the experiment.
- `Model.sound`: for each adversary with at most `Q` sponge queries and `Q_dig` digest queries,
  the probability that the verifier accepts and the extractor returns no output is at most
  `(Q + n + 1)·eps + (Q + n + 1)·loss/budget + (C(Q_dig + 2, 2) + 2·(Q + n)·(Q_dig + 2))/|Bytes 32|`.
- `Model.sound_real`: the same for the experiment with a uniform sponge. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Sponge (split answerOf spongeOf)
open Replayer

attribute [local instance low] Classical.propDecidable

/-- For a public input whose layout takes its plan, the public input of `resolveAt` in the
assembly has the script of the schedule and the work bits of the stage table. -/
theorem Script.assembly (M : Script) {pubV : Public} (layout : M.Fits pubV.layout)
    (scripted : script pubV.layout pubV.plan = .ok pubV.ops) :
    (pubV.withSponge Duplex.empty).sealed.ops.toList.map Op.erase = skeleton M.base ∧
      M.Bits (pubV.withSponge Duplex.empty).sealed :=
  ⟨M.erased layout scripted,
    M.bits_of_scripted (pub := (pubV.withSponge Duplex.empty).sealed) layout scripted⟩

namespace Model

section Rare

variable {E : Type} [Fintype E] [Nonempty E] {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (M : Model E Coord) {L B C S D total : ℕ} (blocks : M.Blocks) (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address M.Wire total

/-- The bound `ε_dig` of Akita (213) for the experiment, with the count `Q + n` of the run before
`closed`: for a uniform `table`, a uniform `aux` and a uniform digest function, a bad event `bad`
has probability at most `(C(Q_dig + 2, 2) + 2·(Q + n)·(Q_dig + 2))/|Bytes 32|`, for an adversary
with at most `Q` sponge queries and `Q_dig` digest queries. -/
theorem bad_closed_le (layout : M.Fits pubV.layout)
    (scripted : script pubV.layout pubV.plan = .ok pubV.ops) (long : M.n - 1 ≤ total)
    {queries digests : ℕ} (bounded : adversary.Bound queries digests) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if M.bad blocks pubV adversary table aux hash then (1 : ℝ) else 0) ≤
      (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
        Fintype.card (Bytes 32) := by
  obtain ⟨erased, bits⟩ := M.assembly layout scripted
  have core := Simulate.oracleDeps_closed_bad_le
    (M.resolveAt total (pubV.withSponge Duplex.empty).sealed) (deps20 S) (M.phiAt blocks)
    (back := M.backAt (pubV.withSponge Duplex.empty).sealed) (M.resolveAt_local bits total)
    (deps20_closed S)
    (fun fs record point address resolved =>
      M.resolveAt_back erased long fs record point address resolved)
    (M.card_phiAt blocks) (game20 pubV adversary) (M.game_bound layout bounded)
    (M.positions (pubV.withSponge Duplex.empty).sealed) (width := 2)
    (fun fs point => M.positions_chain erased bits (fresh20 pubV) fs point) (fun _ _ => rfl)
    (M.positions_alike bits (game20 pubV adversary))
  refine le_trans (le_of_eq ?_) core
  exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
    Finset.expect_congr rfl fun hash _ => indicator_congr Iff.rfl

end Rare

section Sound

variable {E : Type} [Fintype E] [Nonempty E] [DecidableEq E] {Coord : Type} [Fintype Coord]
  [DecidableEq Coord] (M : Model E Coord) {L B C S D total : ℕ} (blocks : M.Blocks)
  (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address M.Wire total

local notation "seen" => M.seen blocks pubV adversary

/-- The recording prover with no named key on a closed run has at most `Q` different keys of each
stage, `Q` the count of sponge queries of the run before `closed`: one sponge query settles the
keys of one chain, and their addresses have the same key of each stage (`resolveAt_chain`).
`pub0` is the public input of `resolveAt`, a script of the schedule with the work bits of the
stage table and a sponge with no event. -/
theorem closedProver_spread {pub0 : Public} (pages : Public)
    (erased : pub0.ops.toList.map Op.erase = skeleton M.base) (bits : M.Bits pub0)
    (fresh : pub0.sponge.events = []) (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) {Result : Type}
    {run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32)
      (ByteArray × Result)} {queries digests : ℕ} (bounded : run.Bound queries digests) :
    (Extract.transcript total (M.accepts pages blocks total)).Spread
      (M.closedProver blocks pub0 aux hash run) queries := by
  refine Protocol.Spread.of_card _ _ fun table level => ?_
  unfold Model.closedProver
  rw [OracleComp.queries_map]
  exact Simulate.compDeps_closed_classes (M.resolveAt total pub0) (deps20 S) (M.phiAt blocks)
    table aux hash (M.resolveAt_local bits total) (deps20_closed S) (Address.trim level)
    (fun fs record point _ _ _ _ _ _ first second resolved resolved' trimmed trimmed' =>
      M.resolveAt_chain erased bits fresh total fs record point first second resolved resolved'
        trimmed trimmed')
    bounded

section Bound

variable [Nonempty Coord]

/-- The bound `Model.bound` for the recording prover on the experiment, for each `aux` and each
digest function: the probability over the table and the tape that the verifier accepts the bytes
of the adversary, no bad event occurs and the extractor returns no output from `closedProver` is
at most the bound of the tower for `Q + n` different keys of each stage. `scripted`: the layout
takes the plan. -/
theorem guarded (layout : M.Fits pubV.layout)
    (scripted : script pubV.layout pubV.plan = .ok pubV.ops) (hyp : M.Hyp pubV blocks total)
    (sizes : M.drawBytes ≤ C) (three : M.squeezes ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) :
    𝔼 table : Addr → Reply,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if M.accepted blocks pubV adversary table aux hash ∧
          ¬ M.bad blocks pubV adversary table aux hash ∧
          M.extract pubV.sealed blocks total
            (M.closedProver blocks (pubV.withSponge Duplex.empty).sealed aux hash
              (game20 pubV adversary))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + M.n : ℕ) + 1) * M.eps + ((queries + M.n : ℕ) + 1) * M.loss / budget := by
  obtain ⟨erased, bits⟩ := M.assembly layout scripted
  have core := M.bound hyp layout (fun table => spongeOf (seen table aux hash))
    (fun _ => digestOf hash) (fun table => adversary.eval (seen table aux hash) hash)
    (M.closedProver blocks (pubV.withSponge Duplex.empty).sealed aux hash (game20 pubV adversary))
    (M.closedProver_spread blocks pubV.sealed erased bits (fresh20 pubV) aux hash
      (M.game_bound layout bounded))
    positive (fun table => ¬ M.bad blocks pubV adversary table aux hash)
    (fun table accepted clean =>
      M.reads_of_good blocks pubV adversary layout hyp sizes three fits table aux hash accepted
        (not_or.mp clean).1 (not_or.mp clean).2)
  refine le_trans (le_of_eq ?_) core
  exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun tape _ =>
    indicator_congr Iff.rfl

/-- The soundness bound of the byte verifier for a schedule, under the ideal sponge and the ideal
digest (Akita Theorem 10.17 with Lemma 10.47 and (213)). For a public input with the layout
condition and the hypotheses `Hyp` of the schedule, and each adversary with at most `Q` queries
to the sponge and `Q_dig` queries to the digest oracle: in the recording prover with a uniform
`table`, a uniform `aux` and a uniform digest function, the probability that the verifier accepts
the bytes of the adversary and the extractor of the tower returns no output from `closedProver`
is at most `(Q + n + 1)·eps + (Q + n + 1)·loss/budget +
(C(Q_dig + 2, 2) + 2·(Q + n)·(Q_dig + 2))/|Bytes 32|`. No hypothesis is about the prover, the
transcript, the readings or the work bits. -/
theorem sound (layout : M.Fits pubV.layout) (hyp : M.Hyp pubV blocks total)
    (sizes : M.drawBytes ≤ C) (three : M.squeezes ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if M.accepted blocks pubV adversary table aux hash ∧
          M.extract pubV.sealed blocks total
            (M.closedProver blocks (pubV.withSponge Duplex.empty).sealed aux hash
              (game20 pubV adversary))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + M.n : ℕ) + 1) * M.eps + ((queries + M.n : ℕ) + 1) * M.loss / budget +
        (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) := by
  by_cases scripted : script pubV.layout pubV.plan = .ok pubV.ops
  · have rare : 𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if M.bad blocks pubV adversary table aux hash then (1 : ℝ) else 0) ≤
        (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) := by
      have core := M.bad_closed_le (total := total) blocks pubV adversary layout scripted
        ((Nat.sub_le _ _).trans (M.inside hyp)) bounded
      refine le_trans (le_of_eq ?_) core
      refine Eq.trans ?_ (expect_fintype (T := Addr → Reply) inferInstance _ _)
      exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
        Finset.expect_congr rfl fun hash _ => indicator_congr Iff.rfl
    exact expect_union_le (T := Addr → Reply) (A := Sponge.Base L B C → Sponge.Y S C)
      (H := Sponge.Str D → Bytes 32)
      (P := Tape Addr (Option Coord) (CodeSlot E) budget total)
      (guarded := fun table aux hash tape =>
        M.accepted blocks pubV adversary table aux hash ∧
          ¬ M.bad blocks pubV adversary table aux hash ∧
          M.extract pubV.sealed blocks total
            (M.closedProver blocks (pubV.withSponge Duplex.empty).sealed aux hash
              (game20 pubV adversary))
            budget table tape = none)
      (bad := fun table aux hash => M.bad blocks pubV adversary table aux hash)
      (fun aux hash => M.guarded blocks pubV adversary layout scripted hyp sizes three fits
        bounded positive aux hash)
      rare fun _ _ _ _ event clean => ⟨event.1, clean, event.2⟩
  · have never : ∀ (table : Addr → Reply) (aux : Sponge.Base L B C → Sponge.Y S C)
        (hash : Sponge.Str D → Bytes 32), ¬ M.accepted blocks pubV adversary table aux hash :=
      fun _ _ _ accepted => by
        have taken := scripted_of_accepted accepted
        exact scripted taken
    have small := M.eps_nonneg
    refine le_trans (Simulate.expect_le_const _ 0 fun table => Simulate.expect_le_const _ 0
      fun aux => Simulate.expect_le_const _ 0 fun hash => Simulate.expect_le_const _ 0
        fun tape => le_of_eq (ite_eq_right fun both => never table aux hash both.1)) ?_
    positivity

/-- `Model.sound` for the experiment with a uniform table of the sponge and a uniform digest
function: the probability that `verifyProof` accepts the bytes of the adversary is at most the
probability, in the recording prover, that the verifier accepts and the extractor of the tower
returns an output from `closedProver`, plus the bound of `Model.sound`. -/
theorem sound_real (layout : M.Fits pubV.layout) (hyp : M.Hyp pubV blocks total)
    (sizes : M.drawBytes ≤ C) (three : M.squeezes ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyProof (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if M.accepted blocks pubV adversary table aux hash ∧
          M.extract pubV.sealed blocks total
            (M.closedProver blocks (pubV.withSponge Duplex.empty).sealed aux hash
              (game20 pubV adversary))
            budget table tape ≠ none then (1 : ℝ) else 0)) +
        (((queries + M.n : ℕ) + 1) * M.eps + ((queries + M.n : ℕ) + 1) * M.loss / budget +
          (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) := by
  refine le_trans (le_of_eq (M.closedGame_law (total := total) blocks pubV adversary layout
    ((Nat.sub_le _ _).trans (M.inside hyp))).symm) ?_
  refine le_trans (le_of_eq (expect_fintype _ (inferInstance : Fintype (Addr → Reply)) _)) ?_
  exact expect_cover_le (T := Addr → Reply) (A := Sponge.Base L B C → Sponge.Y S C)
    (H := Sponge.Str D → Bytes 32)
    (P := Tape Addr (Option Coord) (CodeSlot E) budget total)
    (accept := fun table aux hash => M.accepted blocks pubV adversary table aux hash)
    (M.sound blocks pubV adversary layout hyp sizes three fits bounded positive)
    fun table aux hash tape accepted => by
      by_cases lost : M.extract pubV.sealed blocks total
          (M.closedProver blocks (pubV.withSponge Duplex.empty).sealed aux hash
            (game20 pubV adversary))
          budget table tape = none
      · exact Or.inr ⟨accepted, lost⟩
      · exact Or.inl ⟨accepted, lost⟩

end Bound

end Sound

end Model

end NightstreamFPrime.Spec.Compression.Akita.Replay
