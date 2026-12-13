import Fresh24Causal
import NightstreamFPrime.Spec.Compression.Akita.Replay.VerifierRun20

/-! Query bound for the W24 byte verifier. Adapted from SuperNeo #296
`Replay.CausalTrace`, `Replay.Resolve.stage20_not_lt` and `Replay.VerifierRun20`, commit `68b0b0d` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open Sponge (answerOf)
open Replayer

private abbrev operations := (skeleton (layout24 0 0)).zipIdx

private theorem counts :
    Verifier.askCount operations false = 493 ∧ Verifier.digestCount operations = 2 := by decide +kernel

private theorem positive : 0 ∉ tierWork.flatten := by decide +kernel

theorem verifierQueryBound {L B C S D zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice) :
    (verifierRun (L := L) (B := B) (C := C) (S := S) (D := D) pub proof).Bound 493 2 := by
  refine verifierRun_bound pub proof fun ops scripted => ?_
  rw [layout] at scripted
  have erased : ops.toList.map Op.erase = skeleton (layout24 0 0) := by rw [script_erase scripted]; rfl
  refine ⟨?_, ?_, ?_⟩
  · intro op member site level zero
    rw [Array.toList_zipIdx] at member
    have listed := List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.mp member)
    have found : 0 ∈ ops.toList.flatMap Op.bits :=
      List.mem_flatMap.mpr ⟨op.1, listed, by rw [zero]; exact List.mem_singleton_self _⟩
    exact positive (grindingMatchesTierWork scripted ▸ found)
  · rw [← Verifier.askCount_erase, zipIdx_erase erased]
    exact counts.1.le
  · rw [← Verifier.digestCount_erase, zipIdx_erase erased]
    exact counts.2.le

section Work
variable {pub : Public} {proof : ByteArray} {messages : Array Message}

private theorem eventsOfRead {k : ℕ} {op : Op} (at_ : pub.ops[stageCut k]? = some op)
    (reads : op.reads = true)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageCut k))
      (channelStart pub)).1 = .ok ())
    {m : Message}
    (found : messages[(stateBefore pub proof messages pub.ops (stageCut k)).next]? =
      some m) :
    stageEvents pub proof messages k = .absorb (op.input proof m) ::
      (stateBefore pub proof messages pub.ops (stageCut k)).sponge.events := by
  have next : (stateBefore pub proof messages pub.ops (stageCut k)).next =
      readCount (pub.ops.zipIdx.toList.take (stageCut k)) :=
    (runFrom_next pub proof messages _ _ ran).trans (Nat.zero_add _)
  rw [next] at found
  have short : (pub.ops.zipIdx.toList.take (stageCut k)).length = stageCut k := by
    rw [List.length_take, Array.length_toList, Array.size_zipIdx]
    exact Nat.min_eq_left (Nat.le_of_lt (Array.getElem?_eq_some_iff.mp at_).1)
  unfold stageEvents
  rw [take_succ_zipIdx pub.ops at_, List.drop_left' short, inputsFrom, ite_eq_left reads]
  simp only [inputAt, found]
  rfl

private theorem workSqueeze {k : ℕ} {site : Site} {level bits : ℕ}
    (at_ : pub.ops[stageCut k]? = some (.work site level bits)) (positive : bits ≠ 0)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageCut k + 1))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    ∃ m, messages[(stateBefore pub proof messages pub.ops (stageCut k)).next]? = some m ∧
      stageEvents pub proof messages k = .absorb ((Op.work site level bits).input proof m) ::
        (stateBefore pub proof messages pub.ops (stageCut k)).sponge.events ∧
      (((stateBefore pub proof messages pub.ops (stageCut k)).sponge.absorb
        ((Op.work site level bits).input proof m)).squeeze 8).1 =
          answer (stageEvents pub proof messages k) 8 ∧
      (stateBefore pub proof messages pub.ops (stageCut k + 1)).sponge.events =
        .squeeze 8 :: stageEvents pub proof messages k := by
  obtain ⟨stepped, after⟩ := stateBefore_succ pub proof messages pub.ops at_ ran
  obtain ⟨m, found, sponge⟩ := step_work pub proof messages _ site level bits _ positive stepped
  have before := runFrom_take_ok pub proof messages _ (stageCut k) _ ran
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at before
  have reads : (Op.work site level bits).reads = true := by simpa [Op.reads] using positive
  have events := eventsOfRead at_ reads before found
  have live : ((stateBefore pub proof messages pub.ops (stageCut k)).sponge.absorb
      ((Op.work site level bits).input proof m)).ideal = some answer := by
    rw [Duplex.absorb_ideal, stateBefore_ideal]
    exact ideal
  refine ⟨m, found, events, ?_, ?_⟩
  · rw [Duplex.squeeze_of_ideal _ (by decide) live, Duplex.absorb_events, events]
  · rw [after, sponge, Duplex.squeeze_events, Duplex.absorb_events, events]

private theorem workPassed {k : ℕ} {site : Site} {level bits : ℕ}
    (at_ : pub.ops[stageCut k]? = some (.work site level bits)) (positive : bits ≠ 0)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageCut k + 1))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    worked (answer (stageEvents pub proof messages k) 8) bits = true := by
  obtain ⟨stepped, -⟩ := stateBefore_succ pub proof messages pub.ops at_ ran
  obtain ⟨m, found, passed⟩ :=
    step_work_passed pub proof messages _ site level bits _ positive stepped
  obtain ⟨m', found', -, squeezed, -⟩ := workSqueeze at_ positive ran ideal
  rw [found] at found'
  cases found'
  rw [← squeezed]
  exact passed

end Work

variable {pub : Public} {proof proof' : ByteArray} {messages messages' : Array Message}

private theorem eventsSplit {zMax rice k : ℕ}
    (scripted : script (layout24 zMax rice) pub.plan = .ok pub.ops) (inside : k < 493)
    (proof : ByteArray) (messages : Array Message) :
    ∃ nonce : List Duplex.Event, nonce.length = 1 ∧
      stageEvents pub proof messages k =
        nonce ++ (stateBefore pub proof messages pub.ops (stageCut k)).sponge.events := by
  obtain ⟨site, level, bits, at_, target⟩ := stageCut_work scripted inside
  have positive : bits ≠ 0 := fun zero => positive (zero ▸ List.mem_of_getElem? target)
  refine ⟨(inputsFrom proof messages
    ((pub.ops.zipIdx.toList.take (stageCut k + 1)).drop (stageCut k))
    (readCount (pub.ops.zipIdx.toList.take (stageCut k)))).map Duplex.Event.absorb,
    ?_, rfl⟩
  have short : (pub.ops.zipIdx.toList.take (stageCut k)).length = stageCut k := by
    rw [List.length_take, Array.length_toList, Array.size_zipIdx]
    exact Nat.min_eq_left (Nat.le_of_lt (Array.getElem?_eq_some_iff.mp at_).1)
  rw [List.length_map, length_inputsFrom, take_succ_zipIdx pub.ops at_, List.drop_left' short]
  simp [readCount, Op.reads, positive]

/-- Different W24 stages in two successful replay prefixes have distinct event lists. -/
theorem stageEventsDistinct {zMax rice k k' : ℕ}
    (scripted : script (layout24 zMax rice) pub.plan = .ok pub.ops) (lt : k' < k) (inside : k < 493)
    {rest rest' : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageCut k))
      (channelStart pub)).1 = .ok ())
    (ran' : (runFrom pub proof' messages' (pub.ops.zipIdx.toList.take (stageCut k'))
      (channelStart pub)).1 = .ok ()) :
    stageEvents pub proof messages k ≠ stageEvents pub proof' messages' k' := by
  intro events
  have inside' : k' < 493 := by omega
  have above := stageCut_lt lt inside
  obtain ⟨N, one, split⟩ := eventsSplit scripted inside proof messages
  obtain ⟨N', one', split'⟩ := eventsSplit scripted inside' proof' messages'
  obtain ⟨okNext, -, cutNext⟩ := stateBefore_le pub proof messages pub.ops above ran
  obtain ⟨V, grown⟩ := runFrom_suffix pub proof messages
    ((pub.ops.zipIdx.toList.take (stageCut k)).drop (stageCut k' + 1))
    (stateBefore pub proof messages pub.ops (stageCut k' + 1))
  rw [← cutNext] at grown
  obtain ⟨site, level, bits, at_, target⟩ := stageCut_work scripted inside'
  have nonzero : bits ≠ 0 := fun zero => positive (zero ▸ List.mem_of_getElem? target)
  obtain ⟨stepped, after⟩ := stateBefore_succ pub proof messages pub.ops at_ okNext
  obtain ⟨m, -, sponge⟩ := step_work pub proof messages _ site level _ _
    nonzero stepped
  have worked : (stateBefore pub proof messages pub.ops (stageCut k' + 1)).sponge.events =
      .squeeze 8 :: .absorb ((Op.work site level bits).input proof m) ::
        (stateBefore pub proof messages pub.ops (stageCut k')).sponge.events := by
    rw [after, sponge, Duplex.squeeze_events, Duplex.absorb_events]
  have okHere := runFrom_take_ok pub proof messages _ (stageCut k') _ okNext
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at okHere
  have chain : (N ++ (V ++ [Duplex.Event.squeeze 8,
        .absorb ((Op.work site level bits).input proof m)])) ++
        (stateBefore pub proof messages pub.ops (stageCut k')).sponge.events =
      N' ++ (stateBefore pub proof' messages' pub.ops (stageCut k')).sponge.events := by
    rw [← split', ← events, split, grown, worked]
    simp
  have alike : Alike (stateBefore pub proof messages pub.ops (stageCut k'))
      (stateBefore pub proof' messages' pub.ops (stageCut k')) :=
    run_alike pub proof proof' messages messages' _ _ _ (Alike.refl _) rfl okHere ran'
      (Faithful.take _ 0 _ (decode_faithful decoded decoded')) ⟨_, _, chain⟩
  have lengths := congrArg List.length chain
  rw [congrArg Duplex.events alike.1] at lengths
  simp only [List.length_append, List.length_cons, List.length_nil] at lengths
  omega

section Queries

variable {L B C S D : ℕ} (pub : Public) (proof : ByteArray)
  (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) {zMax rice : ℕ}
  {messages : Array Message} {rest : ℕ}

theorem stageWasQueried (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest)) {k : ℕ}
    (inside : k < 493) :
    ∃ base : Sponge.Base L B C,
      base.events = stageEvents (pub.withOracles fs hash).sealed proof messages k ∧
        Sum.inl base ∈ (verifierRun pub proof).trace fs hash := by
  obtain ⟨shaped, scripted, none_⟩ := replay_of_accepted pub proof fs hash accepted decoded
  have ran := (replay_none_iff _ _ _ _).mp none_
  rw [layout] at scripted
  obtain ⟨site, level, bits, at_, target⟩ := stageCut_work scripted inside
  have nonzero : bits ≠ 0 := fun zero => positive (zero ▸ List.mem_of_getElem? target)
  rw [← layout] at scripted
  have upto := runFrom_take_ok _ proof messages _
    (stageCut k + 1) _ ran
  have ideal : (pub.withOracles fs hash).sealed.sponge.ideal = some (answerOf fs) := rfl
  obtain ⟨m, found, events, -, -⟩ := workSqueeze at_ nonzero upto ideal
  have passed := workPassed at_ nonzero upto ideal
  obtain ⟨base, sub, split_⟩ :=
    Sponge.split_of_worked fs (Nat.one_le_iff_ne_zero.mpr nonzero) passed
  have before := runFrom_take_ok _ proof messages _
    (stageCut k) _ upto
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at before
  refine ⟨base, ?_, verifierRun_asked pub proof fs hash shaped scripted decoded at_ before ?_⟩
  · obtain ⟨parts, -⟩ := Sponge.split_eq_some.mp split_
    unfold Sponge.Sub.events at parts
    cases counts : sub.counts with
    | nil =>
        rw [counts] at parts
        exact parts.symm
    | cons c tail =>
        rw [counts, events, List.map_cons, List.cons_append] at parts
        exact absurd (List.cons.inj parts).1 (fun different => by cases different)
  · simp only [asks, nonzero, ↓reduceIte, found, Option.map_some]
    rw [← events]
    simp only [Verifier.baseOf, Option.bind_some, split_, Option.map_some]

theorem acceptedQueryTrace (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest)) :
    ∃ bases : Fin 493 → Sponge.Base L B C,
      (∀ k : Fin 493, (bases k).events =
        stageEvents (pub.withOracles fs hash).sealed proof messages k) ∧
      (((verifierRun pub proof).trace fs hash).filterMap Sum.getLeft?).Perm
        (List.ofFn bases) := by
  have each : ∀ k : Fin 493, ∃ base : Sponge.Base L B C,
      base.events = stageEvents (pub.withOracles fs hash).sealed proof messages k ∧
        Sum.inl base ∈ (verifierRun pub proof).trace fs hash := fun k =>
    stageWasQueried pub proof fs hash layout accepted decoded k.isLt
  choose bases events asked using each
  refine ⟨bases, events, ?_⟩
  obtain ⟨-, scripted, none_⟩ := replay_of_accepted pub proof fs hash accepted decoded
  have ran := (replay_none_iff _ _ _ _).mp none_
  rw [layout] at scripted
  have different : ∀ k k' : Fin 493, (k' : ℕ) < k → bases k ≠ bases k' := by
    intro k k' lt same
    refine stageEventsDistinct (pub := (pub.withOracles fs hash).sealed) scripted lt k.isLt decoded decoded
      (runFrom_take_ok _ proof messages _ _ _ ran) (runFrom_take_ok _ proof messages _ _ _ ran) ?_
    rw [← events k, ← events k', same]
  have injective : Function.Injective bases := by
    intro k k' same
    rcases Nat.lt_trichotomy (k : ℕ) k' with lt | eq | gt
    · exact absurd same.symm (different k' k lt)
    · exact Fin.ext eq
    · exact absurd same (different k k' gt)
  have perm := ((List.nodup_ofFn.mpr injective).subperm fun base member => by
    obtain ⟨k, rfl⟩ := List.mem_ofFn.mp member
    exact (List.mem_filterMap (f := Sum.getLeft?)).mpr
      ⟨Sum.inl (bases k), asked k, rfl⟩).perm_of_length_le (by
      rw [List.length_ofFn]
      exact (verifierQueryBound pub proof layout).length_left fs hash)
  exact perm.symm

end Queries

#audit_axioms ProtogaLattice.Akita.Fresh24.acceptedQueryTrace
#audit_axioms ProtogaLattice.Akita.Fresh24.stageEventsDistinct
#audit_axioms ProtogaLattice.Akita.Fresh24.stageWasQueried
#audit_axioms ProtogaLattice.Akita.Fresh24.verifierQueryBound
end ProtogaLattice.Akita.Fresh24
