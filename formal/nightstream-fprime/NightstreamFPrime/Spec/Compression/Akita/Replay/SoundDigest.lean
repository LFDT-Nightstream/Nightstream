import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundDeps

/-! The stage data of the replay of a schedule do not read the hash `Public.digest` of the two
last-block digests (Akita revision `d50f700`, `akita-verifier/src/terminal/direct.rs`; ePrint
2026/1983, revision of 2026-11-23, Lemma 10.47; `docs/akita-work/w22/design.md`;
`Replay/DigestFree.lean`, `Replay/SoundModel.lean`, `Replay/SoundDeps.lean`).

The only hypothesis is the layout condition `Fits`. A script of the schedule has its only
terminal at the end (`Script.free`), and a layout that does not take the plan has no operation.

- `Script.run_withDigest`: the run before the work of each stage, and before the terminal for
  `n ≤ k`, is the same for each hash. `Script.eventsAt_withDigest`, `Script.tDigestAt_withDigest`,
  `Script.eDigestAt_withDigest`, `Script.stage_withDigest`: the same for the events, the digests
  and the stages.
- `Paged.stagePage_withDigest`, `Paged.addressAt_withDigest`, `Paged.recordAddress_withDigest`,
  `Paged.resolve_withDigest`, `Paged.resolveWith_withDigest`, `Paged.back_withDigest`,
  `Paged.resolveAt_withDigest`, `Paged.backAt_withDigest`: the pages, the address of a key and
  its inverse. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address Prefix)
open Sponge (answerOf)
open Replayer

section Free

/-- No operation before the index `c` is the terminal when no key before `c` has a terminal. -/
theorem take_free (ops : Array Op) (c : ℕ)
    (free : ∀ j < c, ∀ level, ops[j]? ≠ some (.terminal level)) :
    ∀ x ∈ ops.zipIdx.toList.take c, x.1.isTerminal = false := by
  intro x member
  obtain ⟨j, inside, at_⟩ := List.getElem_of_mem member
  have short : j < c ∧ j < ops.zipIdx.toList.length := by
    rw [List.length_take] at inside
    omega
  rw [List.getElem_take, zipIdx_getElem ops short.2] at at_
  subst at_
  cases found : ops[j]'(by simpa using short.2) with
  | terminal level =>
      exact absurd ((Array.getElem?_eq_getElem _).trans (congrArg some found))
        (free j short.1 level)
  | _ => rfl

end Free

section Run

variable (pub : Public) (digest : ByteArray → ByteArray) (proof : ByteArray)
  (messages : Array Message)

theorem Public.withDigest_layout : (pub.withDigest digest).layout = pub.layout := rfl

/-- The decoder of the wire format reads the operations only. -/
theorem decode_withDigest :
    decode (pub.withDigest digest).ops proof = decode pub.ops proof := rfl

end Run

namespace Script

variable (M : Script)

section Free

variable (pub : Public)

/-- The operations of a public input of the schedule are a script of the schedule, or the layout
does not take the plan and there is no operation. -/
theorem ops_scripted (layout : M.Fits pub.layout) :
    pub.ops = #[] ∨ pub.ops.toList.map Op.erase = skeleton M.base := by
  unfold Public.ops
  cases scripted : script pub.layout pub.plan with
  | error _ => exact Or.inl rfl
  | ok ops => exact Or.inr (M.erased layout scripted)

/-- No operation before the last one of a public input of the schedule is the terminal. -/
theorem ops_free (layout : M.Fits pub.layout) {j : ℕ} (before : j < pub.ops.size - 1)
    (level : ℕ) : pub.ops[j]? ≠ some (.terminal level) := by
  revert before
  unfold Public.ops
  cases scripted : script pub.layout pub.plan with
  | error _ => exact fun inside => absurd inside (by simp)
  | ok ops => exact fun inside => M.free layout scripted inside level

/-- For the schedule, no operation before the work of a stage, and before the terminal for
`n ≤ k`, is the terminal. -/
theorem beforeFree (layout : M.Fits pub.layout) (k : ℕ) :
    ∀ x ∈ pub.ops.zipIdx.toList.take (M.stageIndex pub k), x.1.isTerminal = false := by
  refine take_free pub.ops _ fun j below level at_ => ?_
  rcases M.ops_scripted pub layout with empty | erased
  · rw [empty] at at_
    exact absurd at_ (by simp)
  · exact M.ops_free pub layout
      (Nat.lt_of_lt_of_le below (M.stageIndex_le_last erased k)) level at_

end Free

section Run

variable (pub : Public) (digest : ByteArray → ByteArray) (proof : ByteArray)
  (messages : Array Message)

theorem stageIndex_withDigest (k : ℕ) :
    M.stageIndex (pub.withDigest digest) k = M.stageIndex pub k := rfl

theorem bits_withDigest : M.Bits (pub.withDigest digest) ↔ M.Bits pub := Iff.rfl

/-- For the schedule, the run before the work of the stage `k`, and before the terminal for
`n ≤ k`, has the same result and the same state for each hash. -/
theorem run_withDigest (layout : M.Fits pub.layout) (k : ℕ) :
    runFrom (pub.withDigest digest) proof messages
        ((pub.withDigest digest).ops.zipIdx.toList.take (M.stageIndex (pub.withDigest digest) k))
        (channelStart (pub.withDigest digest)) =
      runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
        (channelStart pub) :=
  runFrom_withDigest pub digest proof messages _ _ (M.beforeFree pub layout k)

/-- For the schedule, the run has no stop before the work of a stage for one hash when it has no
stop for each hash. -/
theorem ran_withDigest (layout : M.Fits pub.layout) (k : ℕ) :
    (runFrom (pub.withDigest digest) proof messages
        ((pub.withDigest digest).ops.zipIdx.toList.take (M.stageIndex (pub.withDigest digest) k))
        (channelStart (pub.withDigest digest))).1 = .ok () ↔
      (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
        (channelStart pub)).1 = .ok () := by
  rw [M.run_withDigest pub digest proof messages layout k]

/-- For the schedule, the state before the work of the stage `k`, and before the terminal for
`n ≤ k`, does not read the hash. -/
theorem stateAt_withDigest (layout : M.Fits pub.layout) (k : ℕ) :
    stateBefore (pub.withDigest digest) proof messages (pub.withDigest digest).ops
        (M.stageIndex (pub.withDigest digest) k) =
      stateBefore pub proof messages pub.ops (M.stageIndex pub k) :=
  congrArg Prod.snd (M.run_withDigest pub digest proof messages layout k)

/-- For the schedule, the events before the squeeze of the work of each stage do not read the
hash. -/
theorem eventsAt_withDigest (layout : M.Fits pub.layout) (k : ℕ) :
    M.eventsAt (pub.withDigest digest) proof messages k = M.eventsAt pub proof messages k := by
  unfold Stages.eventsAt
  rw [M.stateAt_withDigest pub digest proof messages layout k]
  rfl

theorem tDigestAt_withDigest (layout : M.Fits pub.layout) (k : ℕ) :
    M.tDigestAt (pub.withDigest digest) proof messages k = M.tDigestAt pub proof messages k := by
  unfold Stages.tDigestAt
  rw [M.stateAt_withDigest pub digest proof messages layout k]

theorem eDigestAt_withDigest (layout : M.Fits pub.layout) (k : ℕ) :
    M.eDigestAt (pub.withDigest digest) proof messages k = M.eDigestAt pub proof messages k := by
  unfold Stages.eDigestAt
  rw [M.stateAt_withDigest pub digest proof messages layout k]

end Run

section Stage

variable (pub : Public) (digest : ByteArray → ByteArray)

/-- For the schedule, the stages of a list of events are the same for each hash. -/
theorem stage_withDigest (layout : M.Fits pub.layout)
    (events : List Duplex.Event) (k : ℕ) (proof : ByteArray) (messages : Array Message) :
    M.Stage (pub.withDigest digest) events k proof messages ↔
      M.Stage pub events k proof messages := by
  unfold Stages.Stage
  rw [M.run_withDigest pub digest proof messages layout k,
    M.eventsAt_withDigest pub digest proof messages layout k]
  exact Iff.rfl

end Stage

end Script

namespace Paged

variable (M : Paged)

section Pages

variable (pub : Public) (digest : ByteArray → ByteArray) (proof : ByteArray)
  (messages : Array Message) (tLast : ℕ → Rq Common.terminal.innerDegree)
  (eLast : Rq Common.terminal.innerDegree)

theorem stagePage_withDigest (layout : M.Fits pub.layout) (j : ℕ) :
    M.page (pub.withDigest digest) proof messages tLast eLast j =
      M.page pub proof messages tLast eLast j :=
  M.page_withDigest tLast eLast (M.stateAt_withDigest pub digest proof messages layout j)

/-- For the schedule, the key of each stage does not read the hash. -/
theorem addressAt_withDigest (layout : M.Fits pub.layout) (total k : ℕ) :
    M.addressAt (pub.withDigest digest) proof messages tLast eLast total k =
      M.addressAt pub proof messages tLast eLast total k := by
  refine Address.ext (M.stagePage_withDigest pub digest proof messages tLast eLast layout 0) ?_
  show (List.range (min k total)).map _ = (List.range (min k total)).map _
  exact List.map_congr_left fun j _ =>
    M.stagePage_withDigest pub digest proof messages tLast eLast layout (j + 1)

end Pages

section Resolve

variable (pub : Public) (digest : ByteArray → ByteArray)

theorem recordAddress_withDigest (layout : M.Fits pub.layout)
    (record : List (ByteArray × ByteArray)) (total k : ℕ) (proof : ByteArray)
    (messages : Array Message) :
    M.recordAddress (pub.withDigest digest) record total k proof messages =
      M.recordAddress pub record total k proof messages := by
  unfold Paged.recordAddress
  rw [M.tDigestAt_withDigest pub digest proof messages layout k,
    M.eDigestAt_withDigest pub digest proof messages layout k]
  exact M.addressAt_withDigest pub digest proof messages _ _ layout total k

/-- For the schedule, `resolve` does not read the hash. -/
theorem resolve_withDigest (layout : M.Fits pub.layout)
    (record : List (ByteArray × ByteArray)) (events : List Duplex.Event) (total : ℕ) :
    M.resolve total (pub.withDigest digest) record events =
      M.resolve total pub record events := by
  have stage : M.Stage (pub.withDigest digest) = M.Stage pub := by
    funext events k proof messages
    exact propext (M.stage_withDigest pub digest layout events k proof messages)
  have address : M.recordAddress (pub.withDigest digest) = M.recordAddress pub := by
    funext record total k proof messages
    exact M.recordAddress_withDigest pub digest layout record total k proof messages
  unfold Paged.resolve
  rw [stage, address]

/-- For the schedule, `resolveWith` does not read the hash. -/
theorem resolveWith_withDigest (layout : M.Fits pub.layout)
    (answer : List Duplex.Event → ℕ → ByteArray) (record : List (ByteArray × ByteArray))
    (events : List Duplex.Event) (total : ℕ) :
    M.resolveWith total (pub.withDigest digest) answer record events =
      M.resolveWith total pub answer record events :=
  M.resolve_withDigest (pub.reideal (some answer)) digest layout record events total

/-- For the schedule, `back` does not read the hash. -/
theorem back_withDigest (layout : M.Fits pub.layout) {total : ℕ}
    (address : Address M.Wire total) :
    M.back (pub.withDigest digest) address = M.back pub address := by
  have presented : M.Presented (total := total) (pub.withDigest digest) =
      M.Presented pub := by
    funext address proof messages tLast eLast
    unfold Paged.Presented
    rw [M.run_withDigest pub digest proof messages layout address.rest.length,
      M.addressAt_withDigest pub digest proof messages tLast eLast layout total
        address.rest.length]
    rfl
  have events : M.eventsAt (pub.withDigest digest) = M.eventsAt pub := by
    funext proof messages k
    exact M.eventsAt_withDigest pub digest proof messages layout k
  unfold Paged.back
  rw [presented, events]

variable {L B C S D : ℕ}

/-- For the schedule, the address function `resolveAt` of the recording prover does not read the
hash. -/
theorem resolveAt_withDigest (layout : M.Fits pub.layout) (total : ℕ)
    (fs : Sponge.Base L B C → Sponge.Y S C) (record : List (Sponge.Str D × Bytes 32))
    (base : Sponge.Base L B C) :
    M.resolveAt total (pub.withDigest digest) fs record base =
      M.resolveAt total pub fs record base :=
  M.resolveWith_withDigest pub digest layout (answerOf fs) (recordOf record) base.events total

/-- For the schedule, the key `backAt` of an address does not read the hash. -/
theorem backAt_withDigest (layout : M.Fits pub.layout) {total : ℕ}
    (fs : Sponge.Base L B C → Sponge.Y S C) (address : Address M.Wire total) :
    M.backAt (pub.withDigest digest) fs address = M.backAt pub fs address := by
  have back : M.back ((pub.withDigest digest).reideal (some (answerOf fs))) address =
      M.back (pub.reideal (some (answerOf fs))) address :=
    M.back_withDigest (pub.reideal (some (answerOf fs))) digest layout address
  unfold Paged.backAt
  rw [back]

end Resolve

end Paged

end NightstreamFPrime.Spec.Compression.Akita.Replay
