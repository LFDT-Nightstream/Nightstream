import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Placed
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Facts

/-! The first stop of the replay of the bytes of given wire messages of a row of `key30.aks`
(Akita revision `d50f700`; `Replayer.step` and `replay` of `Replay/Transcript.lean`; ePrint
2026/1983, revision of 2026-11-23, Theorem 10.9 with (155)).

- `Worked30`, `PoolsBefore30`: the work event and `Pools` in the first-stop form, the step of each
  work and of each pool has no stop after a run with no stop before it. `worked30_of_accept` and
  `poolsBefore30_of_pools` are their guards.
- `StepsPass30 … indices`: the step at each index of `indices` has no stop after a run with no
  stop before it. `stepsPass30_of_accept` is its guard. `stepsPass30_append` joins two lists.
- `checks30`: the 33 checks of a script of `layout30 r` (`fused.end`, `tensor.opening`,
  `tensor.end`, `stage3.end`, the range proofs); the terminal is at 1877. `reject30_mem`: a step
  stops with `reject` only at these 34 operations.
- `replay_none30`: on the bytes `bytesOf30` of the wire messages, with `Fit30`, `Responds30`,
  `Worked30` and `PoolsBefore30`, the replay has no stop when the steps of the checks and of the
  terminal pass after a run with no stop before them. The other stops are impossible: a mismatch
  by the decoding of the encoded bytes (`replay_matches30`), a stop of a work by `Worked30`, of a
  response nonce by `Responds30` (`step_foldNonce30`), and of a pool of challenges by
  `PoolsBefore30`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- The work event in the first-stop form: the step of each work has no stop after a run with no
stop before it. -/
def Worked30 (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop :=
  ∀ c site level bits, pub.ops[c]? = some (.work site level bits) →
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () →
      StepOk pub proof messages c

/-- The guard of `Worked30`: the run of each accepted proof on its decoded messages has it. -/
theorem worked30_of_accept {pub : Public} {proof : ByteArray}
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (ends : endsFit pub.ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) : Worked30 pub proof messages :=
  fun c _ _ _ _ _ => stepOk_of_accept scripted ends terminalSetup accepted decoded c

/-- `Pools` in the first-stop form: the step of each squeeze of challenges and of each draw of
fold challenges has no stop after a run with no stop before it. -/
def PoolsBefore30 (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop :=
  ∀ c op, pub.ops[c]? = some op → isPool op = true →
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () →
      StepOk pub proof messages c

theorem poolsBefore30_of_pools {pub : Public} {proof : ByteArray} {messages : Array Message}
    (pools : Pools pub proof messages) : PoolsBefore30 pub proof messages :=
  fun c op at_ pool _ => pools c op at_ pool

/-- The step at each index of `indices` has no stop after a run with no stop before it. -/
def StepsPass30 (pub : Public) (proof : ByteArray) (messages : Array Message)
    (indices : List ℕ) : Prop :=
  ∀ i ∈ indices, (runFrom pub proof messages (pub.ops.zipIdx.toList.take i)
    (channelStart pub)).1 = .ok () → StepOk pub proof messages i

/-- The guard of `StepsPass30`: the run of each accepted proof on its decoded messages has it for
each list of indices. -/
theorem stepsPass30_of_accept {pub : Public} {proof : ByteArray}
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (ends : endsFit pub.ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) (indices : List ℕ) :
    StepsPass30 pub proof messages indices :=
  fun i _ _ => stepOk_of_accept scripted ends terminalSetup accepted decoded i

theorem stepsPass30_append {pub : Public} {proof : ByteArray} {messages : Array Message}
    {first second : List ℕ} (passes : StepsPass30 pub proof messages first)
    (passes' : StepsPass30 pub proof messages second) :
    StepsPass30 pub proof messages (first ++ second) := fun i inside =>
  (List.mem_append.mp inside).elim (passes i) (passes' i)

/-- The 33 checks of a script of `layout30 r`: `fused.end`, `tensor.opening`, `tensor.end`,
`stage3.end` and the checks of the range proofs. -/
def checks30 : List ℕ :=
  [276, 527, 747, 949, 1204, 1509, 1812] ++ [954, 1209, 1514, 1817] ++
    [1012, 1264, 1566, 1869] ++ [275] ++
    [109, 369, 447, 607, 676, 821, 884, 1082, 1142, 1331, 1388, 1449, 1450, 1634, 1691, 1752,
      1753]

variable {r : Key30.Row}

/-- A step of a script of `layout30 r` stops with `reject` only at a check of `checks30` and at
the terminal 1877. -/
theorem reject30_mem (member : r ∈ Key30.rows) {pub : Public} {proof : ByteArray}
    {messages : Array Message} {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {i : ℕ} {op : Op}
    (at_ : pub.ops[i]? = some op) {s : Replayer} {j : ℕ} {site : String}
    (stopped : (((step pub proof messages i op).run).run s).1 = .error (.reject j site)) :
    i ∈ checks30 ++ [1877] := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  obtain ⟨fusedList, openingList, tensorList, stage3List, terminalList, rangeList⟩ :=
    checks30_lists member
  rcases step_reject pub proof messages i op s stopped with ⟨key, check, rfl, -⟩ |
    ⟨level, rfl, -⟩
  · apply List.mem_append_left
    unfold checks30
    simp only [List.mem_append]
    cases check with
    | fused level F =>
        have inside := mem30_of erased (p := isFusedOp) at_ rfl
        rw [fusedList] at inside
        exact Or.inl (Or.inl (Or.inl (Or.inl inside)))
    | tensorOpening p v q =>
        have inside := mem30_of erased (p := isOpeningOp) at_ rfl
        rw [openingList] at inside
        exact Or.inl (Or.inl (Or.inl (Or.inr inside)))
    | tensor lv count p q =>
        have inside := mem30_of erased (p := isTensorOp) at_ rfl
        rw [tensorList] at inside
        exact Or.inl (Or.inl (Or.inr inside))
    | stage3 lv plan =>
        have inside := mem30_of erased (p := isStage3Op) at_ rfl
        rw [stage3List] at inside
        exact Or.inl (Or.inr inside)
    | range lv base arities p =>
        have inside := mem30_of erased (p := isRangeOp) at_ rfl
        rw [rangeList] at inside
        exact Or.inr inside
    | rangeNorm lv leaf limit arities p =>
        have inside := mem30_of erased (p := isRangeOp) at_ rfl
        rw [rangeList] at inside
        exact Or.inr inside
    | stage nodes arity weights output children =>
        have inside := mem30_of erased (p := isRangeOp) at_ rfl
        rw [rangeList] at inside
        exact Or.inr inside
    | energy energy limit =>
        have inside := mem30_of erased (p := isRangeOp) at_ rfl
        rw [rangeList] at inside
        exact Or.inr inside
  · apply List.mem_append_right
    have inside := mem30_of erased (p := isTerminalOp) at_ rfl
    rwa [terminalList] at inside

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

/-- On the bytes `bytesOf30` of the wire messages `wires`, with `Fit30`, `Responds30`, the work
event `Worked30` and `PoolsBefore30`, the replay has no stop when the step of each check and of
the terminal passes after a run with no stop before it (`StepsPass30` at `checks30 ++ [1877]`). A
first stop is a reject: a mismatch is impossible by `replay_matches30` on the decoding of the
encoded bytes, a stop of a work by `Worked30`, of a response nonce by `step_foldNonce30`, and of a
pool of challenges by `PoolsBefore30`. -/
theorem replay_none30 (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)
    (responds : Responds30 pub respond)
    (worked : Worked30 pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
    (pools : PoolsBefore30 pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
    (passes : StepsPass30 pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (checks30 ++ [1877])) :
    (replay pub pub.ops (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray).1 = none := by
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  rcases stop : (replay pub pub.ops _ _).1 with _ | st
  · rfl
  · exfalso
    obtain ⟨op, at_, before, stepped⟩ := replay_stop_at _ _ _ pub.ops stop
    rcases st with ⟨i, site⟩ | ⟨i, site⟩ | k
    · simp only [Stop.op] at at_ before stepped
      have grinds := step_noWork _ _ _ i op _ stepped
      cases op with
      | work site' level bits =>
          rw [worked i site' level bits at_ before _ at_] at stepped
          cases stepped
      | challenge key count =>
          rw [pools i _ at_ rfl before _ at_] at stepped
          cases stepped
      | squeeze level group G =>
          rw [pools i _ at_ rfl before _ at_] at stepped
          cases stepped
      | foldNonce level width =>
          rw [step_foldNonce30 fit responds at_ before] at stepped
          cases stepped
      | _ => cases grinds
    · simp only [Stop.op] at at_ before stepped
      rw [passes i (reject30_mem member layout scripted at_ stepped) before _ at_] at stepped
      cases stepped
    · exact replay_matches30 member layout scripted decoded terminalSetup k stop

end NightstreamFPrime.Spec.Compression.Akita.Replay
