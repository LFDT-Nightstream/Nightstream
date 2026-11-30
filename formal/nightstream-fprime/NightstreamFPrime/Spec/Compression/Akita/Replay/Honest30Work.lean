import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Tower
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Limit
import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestFacts
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinAccept

/-! The work nonces of the honest run as a function of the wire messages, and the table `T_code`
of form B, for a row of `key30.aks` (Akita revision `d50f700`, `VerifierTranscript::check_grind`;
ePrint 2026/1983, revision of 2026-11-23, (146), (153), Lemma 10.7 and Section 10.3).

- `WorkPasses sponge bits n`: the nonce `n` passes the work of `bits` bits on `sponge`.
  `workSearch sponge bits`: the first nonce below `2^(bits + 7)` that passes, and 0 when no nonce
  passes (`workSearch_lt`, `workSearch_spec`). `searchAt`: the search at an operation.
- `workAt ops j`: the index of the work of the stage `j`. `workAt_stageAt`: a work at `c` is the
  work of its stage.
- `worksB30 … wires j`, `workB30 … wires`: the work nonces of the honest run of the wire messages
  `wires` with their response nonces: the search at the work of each stage on the state before
  it, stage after stage (`workB30_eq`). `workB30_lt`: below the cap of the work. `PayloadFit30`
  (`payloadFit30_of_fit`), `fit30_of`: `Fit30` with these nonces from the digest and payload
  conditions.
  `bytesState_worksB30`: the search state is the state of the run with all the work nonces.
  `workB30_agree`: the work nonce of a stage reads only the wire messages up to the stage.
- `codeTableB30`: `codeTable30` with the work nonces `workB30` of the wire messages of the address
  and the response nonce of each wire message. `codeTableB30_none`, `codeTableB30_wireAddress`
  (causality), `pointB30`, `pointB30_wire`, and `pointB30_code`: the answer property `answered`
  of the readings of `Honest30Readings.lean` for the transcript of a proof on this table.
- `PowFound30`: Akita (153) on a run: at each work a nonce below the cap passes.
  `step_work_found`, `powFound30_of_stepOk`, `powFound30_of_accept`: each run with no stop at its
  works has it, so the run of each accepted proof. `step_work_ok`, `workB30_passes`,
  `step_work30`: on the bytes of the honest run with `PowFound30`, the work nonce of each stage
  passes and the step of each work has no stop. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address Prefix Page wireAddress workZeros)

open Replayer

attribute [local instance low] Classical.propDecidable

section Search

/-- The nonce `n` passes the work of `bits` bits on the sponge `sponge`: the first word of the 8
bytes that the sponge squeezes after the absorb of `n` has `bits` zero bits. -/
def WorkPasses (sponge : Duplex) (bits n : ℕ) : Prop :=
  worked ((sponge.absorb (le64 n)).squeeze 8).1 bits = true

/-- The work search of Akita (146): the first nonce below `2^(bits + 7)` that passes the work on
`sponge`, and 0 when no nonce below `2^(bits + 7)` passes. -/
noncomputable def workSearch (sponge : Duplex) (bits : ℕ) : ℕ :=
  if found : ∃ n, n < 2 ^ (bits + 7) ∧ WorkPasses sponge bits n then Nat.find found else 0

theorem workSearch_lt (sponge : Duplex) (bits : ℕ) : workSearch sponge bits < 2 ^ (bits + 7) := by
  unfold workSearch
  split
  · rename_i found
    exact (Nat.find_spec found).1
  · exact Nat.two_pow_pos _

theorem workSearch_spec {sponge : Duplex} {bits : ℕ}
    (found : ∃ n < 2 ^ (bits + 7), WorkPasses sponge bits n) :
    WorkPasses sponge bits (workSearch sponge bits) := by
  unfold workSearch
  rw [dite_eq_left found]
  exact (Nat.find_spec found).2

/-- The work nonce that the code finds at the operation `op` on the state `s`: the search for the
bits of a work, and 0 for another operation. -/
noncomputable def searchAt (s : Replayer) : Option Op → ℕ
  | some (.work _ _ bits) => workSearch s.sponge bits
  | _ => 0

end Search

section Stage

/-- The index of the work of the stage `j`: the first operation after which the stage is past `j`,
or the end of the operations. -/
noncomputable def workAt (ops : List Op) (j : ℕ) : ℕ :=
  @Nat.find (fun c => ops.length ≤ c ∨ j < stageAt ops (c + 1)) (Classical.decPred _)
    ⟨ops.length, Or.inl le_rfl⟩

/-- The stage of the operation `workAt ops j` is at most `j`. -/
theorem stageAt_workAt_le (ops : List Op) (j : ℕ) : stageAt ops (workAt ops j) ≤ j := by
  rcases found : workAt ops j with _ | c
  · simp [stageAt]
  · have below : c < workAt ops j := by
      rw [found]
      exact Nat.lt_succ_self c
    have outside := @Nat.find_min _ (Classical.decPred _) ⟨ops.length, Or.inl le_rfl⟩ c below
    by_contra late
    exact outside (Or.inr (by omega))

/-- A work at the operation `c` is the work of its stage. -/
theorem workAt_stageAt {ops : List Op} {c : ℕ} {op : Op} (at_ : ops[c]? = some op)
    (work : isWork op = true) : workAt ops (stageAt ops c) = c := by
  have inside : c < ops.length := (List.getElem?_eq_some_iff.mp at_).1
  have next : stageAt ops (c + 1) = stageAt ops c + 1 := by
    simp [stageAt_succ ops at_, work]
  refine le_antisymm (@Nat.find_min' _ (Classical.decPred _) ⟨ops.length, Or.inl le_rfl⟩ c
    (Or.inr (by omega))) ?_
  by_contra early
  have found : ops.length ≤ workAt ops (stageAt ops c) ∨
      stageAt ops c < stageAt ops (workAt ops (stageAt ops c) + 1) :=
    @Nat.find_spec (fun c' => ops.length ≤ c' ∨ stageAt ops c < stageAt ops (c' + 1))
      (Classical.decPred _) ⟨ops.length, Or.inl le_rfl⟩
  have mono := stageAt_mono ops (i := workAt ops (stageAt ops c) + 1) (c := c) (by omega)
  omega

end Stage

section Works

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)

/-- The work nonces of the stages below `j` of the honest run of the wire messages `wires` with
their response nonces: the work search at the work of each stage `i < j` on the state before it,
and 0 from the stage `j`. -/
noncomputable def worksB30 (wires : ℕ → Key30.Wire r E) : ℕ → ℕ → ℕ
  | 0 => fun _ => 0
  | j + 1 => Function.update (worksB30 wires j) j
      (searchAt (bytesState30 E r pub wires (worksB30 wires j) (fun i => ((wires i).nonce : ℕ))
        (workAt pub.ops.toList j)) pub.ops[workAt pub.ops.toList j]?)

/-- The work nonce of the stage `j` of the honest run of the wire messages `wires` (Akita (146)):
the search at the work of the stage on the state before it, after the work nonces of the
earlier stages. -/
noncomputable def workB30 (wires : ℕ → Key30.Wire r E) (j : ℕ) : ℕ :=
  worksB30 E r pub wires (j + 1) j

/-- The payload condition of `Fit30` for the wire messages `wires`: the payload of `z` of the stage
of the operation `.bounded key most` has at most `most` bytes and fewer than `2^32`. -/
def PayloadFit30 (wires : ℕ → Key30.Wire r E) : Prop :=
  ∀ c key most, pub.ops[c]? = some (.bounded key most) →
    (Golomb.encode pub.layout.terminal.params
      (zOf30 r (wires (stageAt pub.ops.toList c)).data)).size ≤ most ∧
    (Golomb.encode pub.layout.terminal.params
      (zOf30 r (wires (stageAt pub.ops.toList c)).data)).size < 2 ^ 32

variable {wires wires' : ℕ → Key30.Wire r E}

theorem worksB30_of_le (wires : ℕ → Key30.Wire r E) :
    ∀ {j i : ℕ}, j ≤ i → worksB30 E r pub wires j i = 0
  | 0, _, _ => rfl
  | j + 1, i, le => by
      rw [worksB30, Function.update_of_ne (show i ≠ j by omega)]
      exact worksB30_of_le wires (by omega)

theorem worksB30_of_lt (wires : ℕ → Key30.Wire r E) :
    ∀ {j i : ℕ}, i < j → worksB30 E r pub wires j i = workB30 E r pub wires i
  | 0, _, lt => absurd lt (Nat.not_lt_zero _)
  | j + 1, i, lt => by
      by_cases same : i = j
      · subst same
        rfl
      · rw [worksB30, Function.update_of_ne same]
        exact worksB30_of_lt wires (by omega)

/-- The work nonce of the stage `j` is the search at the work of the stage on the state before it,
after the work nonces of the earlier stages. -/
theorem workB30_eq (wires : ℕ → Key30.Wire r E) (j : ℕ) :
    workB30 E r pub wires j = searchAt (bytesState30 E r pub wires (worksB30 E r pub wires j)
      (fun i => ((wires i).nonce : ℕ)) (workAt pub.ops.toList j))
        pub.ops[workAt pub.ops.toList j]? := by
  unfold workB30
  rw [worksB30, Function.update_self]

/-- The work nonce of the stage of each work is below the cap `2^(bits + 7)` of the work. -/
theorem worksB30_lt (wires : ℕ → Key30.Wire r E) (j : ℕ) {c : ℕ} {site : Site} {level bits : ℕ}
    (at_ : pub.ops[c]? = some (.work site level bits)) :
    worksB30 E r pub wires j (stageAt pub.ops.toList c) < 2 ^ (bits + 7) := by
  by_cases early : stageAt pub.ops.toList c < j
  · rw [worksB30_of_lt E r pub wires early, workB30_eq, workAt_stageAt (ops := pub.ops.toList)
      (show pub.ops.toList[c]? = some (Op.work site level bits) by rwa [Array.getElem?_toList]) rfl,
      at_]
    exact workSearch_lt _ _
  · rw [worksB30_of_le E r pub wires (show j ≤ stageAt pub.ops.toList c by omega)]
    exact Nat.two_pow_pos _

/-- `worksB30_lt` for `workB30`. -/
theorem workB30_lt (wires : ℕ → Key30.Wire r E) {c : ℕ} {site : Site} {level bits : ℕ}
    (at_ : pub.ops[c]? = some (.work site level bits)) :
    workB30 E r pub wires (stageAt pub.ops.toList c) < 2 ^ (bits + 7) := by
  rw [← worksB30_of_lt E r pub wires (Nat.lt_succ_self _)]
  exact worksB30_lt E r pub wires _ at_

omit [Degree2 E] in
/-- `Fit30` for the wire messages `wires` with their response nonces and work nonces below the cap
of each work, from the digest and payload conditions. -/
theorem fit30_of {work : ℕ → ℕ}
    (capped : ∀ c site level bits, pub.ops[c]? = some (.work site level bits) →
      work (stageAt pub.ops.toList c) < 2 ^ (bits + 7))
    (digests : ∀ bytes, (pub.digest bytes).size = 32) (payload : PayloadFit30 E r pub wires) :
    Fit30 r pub wires work fun j => ((wires j).nonce : ℕ) :=
  ⟨fun c site level bits at_ _ => capped c site level bits at_, fun _ _ _ _ => (wires _).nonce.isLt,
    digests, payload⟩

omit [Degree2 E] in
/-- `PayloadFit30` is the payload condition of `Fit30`. -/
theorem payloadFit30_of_fit {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond) :
    PayloadFit30 E r pub wires :=
  fit.payload

/-- The state before the work of the stage `j` with the work nonces of the earlier stages is the
state with all the work nonces `workB30`. -/
theorem bytesState_worksB30 (digests : ∀ bytes, (pub.digest bytes).size = 32)
    (payload : PayloadFit30 E r pub wires) (j : ℕ) :
    bytesState30 E r pub wires (worksB30 E r pub wires j) (fun i => ((wires i).nonce : ℕ))
        (workAt pub.ops.toList j) =
      bytesState30 E r pub wires (workB30 E r pub wires) (fun i => ((wires i).nonce : ℕ))
        (workAt pub.ops.toList j) := by
  refine stateBefore_placed pub (dataFit_bytesOf30 (fit30_of E r pub
    (fun _ _ _ _ at_ => worksB30_lt E r pub wires j at_) digests payload))
    (honestData_agree fun i lt op at_ _ => ?_)
  cases op with
  | work site level bits =>
      have succ : stageAt pub.ops.toList (i + 1) = stageAt pub.ops.toList i + 1 := by
        simp [stageAt_succ pub.ops.toList (show pub.ops.toList[i]? = some (Op.work site level bits)
          by rwa [Array.getElem?_toList]), isWork]
      have mono := stageAt_mono pub.ops.toList (show i + 1 ≤ workAt pub.ops.toList j by omega)
      have bound := stageAt_workAt_le pub.ops.toList j
      show Data.nonce _ true = Data.nonce _ true
      rw [worksB30_of_lt E r pub wires (show stageAt pub.ops.toList i < j by omega)]
  | _ => rfl

/-- The work nonce of a stage reads only the wire messages up to the stage: two families of wire
messages that agree up to `k` have the same work nonces up to `k`, when the first family has the
digest and payload conditions. -/
theorem workB30_agree (digests : ∀ bytes, (pub.digest bytes).size = 32)
    (payload : PayloadFit30 E r pub wires) {k : ℕ} (agree : ∀ j ≤ k, wires j = wires' j) :
    ∀ j ≤ k, workB30 E r pub wires j = workB30 E r pub wires' j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j earlier =>
    intro le
    rw [workB30_eq, workB30_eq]
    refine congrArg (fun s => searchAt s pub.ops[workAt pub.ops.toList j]?) ?_
    unfold bytesState30
    refine stateBefore_bytesOf30_eq (fit30_of E r pub
      (fun _ _ _ _ at_ => worksB30_lt E r pub wires j at_) digests payload) (k := j)
      (fun i le' => ⟨agree i (by omega), ?_,
        congrArg (fun w : Key30.Wire r E => (w.nonce : ℕ)) (agree i (by omega))⟩)
      fun i lt _ _ _ => (stageAt_mono _ lt.le).trans (stageAt_workAt_le _ _)
    rcases Nat.lt_or_ge i j with below | above
    · rw [worksB30_of_lt E r pub wires below, worksB30_of_lt E r pub wires' below]
      exact earlier i below (by omega)
    · rw [worksB30_of_le E r pub wires above, worksB30_of_le E r pub wires' above]

end Works

section Table

variable (E : Type) [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] (r : Key30.Row)
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  (pub : Public)

/-- The table `T_code` of form B: `codeTable30` at an address `a` with the work nonces `workB30` of
the wire messages of `a` and the response nonce of each wire message. -/
noncomputable def codeTableB30 {total : ℕ} (a : Address (Key30.Wire r E) total) :
    Option Coord → CodeSlot E :=
  codeTable30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub
    (workB30 E r pub (addressWire a)) (fun _ wire => (wire.nonce : ℕ)) a

/-- The work slot of each answer of `codeTableB30` has 57 zero work bits. -/
theorem codeTableB30_none {total : ℕ} (a : Address (Key30.Wire r E) total) :
    codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub a none ∈
      workZeros (CodeSlot E) 57 :=
  codeTable30_none E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub _ _ a

/-- Causality of `codeTableB30`: at the address of the messages `0 … k` of a proof, for
`k ≤ total`, the answer is `reply30 k` on the state before `limitAt k` of the replay of the bytes
of the proof with its work nonces `workB30` and its response nonces, when the proof has the
digest and payload conditions. -/
theorem codeTableB30_wireAddress {proof : ℕ → Key30.Wire r E}
    (digests : ∀ bytes, (pub.digest bytes).size = 32) (payload : PayloadFit30 E r pub proof)
    {total k : ℕ} (inside : k ≤ total) :
    codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub
        (wireAddress proof total k) =
      reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
        (bytesState30 E r pub proof (workB30 E r pub proof) (fun j => ((proof j).nonce : ℕ))
          (limitAt pub.ops.toList k)) := by
  unfold codeTableB30
  rw [codeTable30_wireAddress E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub _
    (fun _ wire => (wire.nonce : ℕ))
    (fit30_of E r pub (fun _ _ _ _ at_ => workB30_lt E r pub _ at_) digests payload) inside]
  refine congrArg (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k) ?_
  unfold bytesState30
  refine stateBefore_bytesOf30_eq (fit30_of E r pub
    (fun _ _ _ _ at_ => workB30_lt E r pub _ at_) digests payload) (k := k)
    (fun j le => ⟨rfl, ?_, rfl⟩)
    fun i lt op at_ reading => limitAt_early pub.ops.toList k lt (by rwa [Array.getElem?_toList])
      reading
  exact (workB30_agree E r pub digests payload
    (fun j le => (addressWire_wireAddress proof inside le).symm) j le).symm

variable [DecidableEq E] (member : r ∈ Key30.rows) (total : ℕ)

local notation "towerOf" =>
  tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

/-- The transcript of the prover `.done proof` of `tower30` on the table `codeTableB30`. -/
noncomputable def pointB30 (proof : ℕ → Key30.Wire r E) :
    Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total :=
  ((towerOf).body (tower30_shared member pub) Page.read 0
    ((towerOf).accepts (tower30_shared member pub) Page.read)).protocol.final (.done proof)
      (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub)

/-- The wire message `k ≤ total` of `pointB30` is the message `k` of the proof. -/
theorem pointB30_wire (proof : ℕ → Key30.Wire r E) {k : ℕ} (le : k ≤ total) :
    (pointB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member total
      proof).wire k = proof k :=
  Extract.final_wire (.done proof) _ le

/-- The answer property `answered` of the readings for `pointB30`: with the digest and payload
conditions of the proof, the answer `k < total` is `reply30 k` on the state before `limitAt k` of
the replay of the bytes of the proof with its work nonces `workB30` and its response nonces. -/
theorem pointB30_code {proof : ℕ → Key30.Wire r E}
    (digests : ∀ bytes, (pub.digest bytes).size = 32) (payload : PayloadFit30 E r pub proof)
    {k : ℕ} (lt : k < total) :
    (pointB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member total
      proof).reply k = some (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
        (bytesState30 E r pub proof (workB30 E r pub proof) (fun j => ((proof j).nonce : ℕ))
          (limitAt pub.ops.toList k))) := by
  have replied : (pointB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member
      total proof).reply k = some (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆
        blockL pub (wireAddress proof total k)) :=
    Extract.final_reply (.done proof) _ lt
  rw [replied, codeTableB30_wireAddress E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    pub digests payload (Nat.le_of_lt lt)]

end Table

section Found

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- A step without a stop of a work with `bits > 0` on the state `s`: a nonce below `2^(bits + 7)`
passes the work on the sponge of `s`. -/
theorem step_work_found (i : ℕ) (site : Site) (level bits : ℕ) (s : Replayer)
    (positive : bits ≠ 0)
    (ran : (((step pub proof messages i (.work site level bits)).run).run s).1 = .ok ()) :
    ∃ n < 2 ^ (bits + 7), WorkPasses s.sponge bits n := by
  cases found : messages[s.next]? with
  | none =>
      simp only [step, positive, ↓reduceIte, run_bind, run_message, found] at ran
      cases ran
  | some m =>
      cases data : m.data with
      | nonce nonce canonical =>
          simp only [step, positive, ↓reduceIte, run_bind, run_message, found, data] at ran
          split at ran
          · rename_i fits
            simp only [run_bind, run_absorb, run_squeeze, run_modify] at ran
            split at ran
            · rename_i passed
              exact ⟨nonce, fits.2, passed⟩
            · cases ran
          · cases ran
      | _ =>
          simp only [step, positive, ↓reduceIte, run_bind, run_message, found, data] at ran
          cases ran

/-- The step of a work has no stop on a message at the counter with a canonical nonce below
`2^(bits + 7)` that passes the work on the sponge. -/
theorem step_work_ok (i : ℕ) (site : Site) (level bits : ℕ) (s : Replayer) {m : Message}
    (found : messages[s.next]? = some m) {v : ℕ} (data : m.data = .nonce v true)
    (small : v < 2 ^ (bits + 7)) (passes : WorkPasses s.sponge bits v) :
    (((step pub proof messages i (.work site level bits)).run).run s).1 = .ok () := by
  by_cases zero : bits = 0
  · subst zero
    rfl
  · simp only [step, zero, ↓reduceIte, run_bind, run_message, found, data]
    split <;> rename_i fits
    · simp only [run_bind, run_absorb, run_squeeze, run_modify]
      split <;> rename_i ok
      · rfl
      · exact absurd passes ok
    · exact absurd (by simp [small]) fits

/-- Akita (153) on a run of the replay: at each work of the script with `bits > 0`, a nonce below
`2^(bits + 7)` passes the work on the sponge of the state before it. -/
def PowFound30 : Prop :=
  ∀ c site level bits, pub.ops[c]? = some (.work site level bits) → bits ≠ 0 →
    ∃ n < 2 ^ (bits + 7), WorkPasses (stateBefore pub proof messages pub.ops c).sponge bits n

/-- A run whose steps have no stop has `PowFound30`. -/
theorem powFound30_of_stepOk (ok : ∀ c, StepOk pub proof messages c) :
    PowFound30 pub proof messages :=
  fun c site level bits at_ positive =>
    step_work_found pub proof messages c site level bits _ positive (ok c _ at_)

end Found

/-- The vacuity guard of `PowFound30`: the run of each accepted proof on its decoded messages has
`PowFound30`. -/
theorem powFound30_of_accept {pub : Public} {proof : ByteArray}
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (ends : endsFit pub.ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) : PowFound30 pub proof messages :=
  powFound30_of_stepOk pub proof messages
    (stepOk_of_accept scripted ends terminalSetup accepted decoded)

section Honest

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)
  {wires : ℕ → Key30.Wire r E}

/-- On the bytes of the honest run of the wire messages `wires` with `PowFound30`, the work nonce
of the stage of each work with `bits > 0` passes the work on the state before it. -/
theorem workB30_passes (digests : ∀ bytes, (pub.digest bytes).size = 32)
    (payload : PayloadFit30 E r pub wires)
    (found : PowFound30 pub (encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
      (bytesOf30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ)))))
      (List.toArray (Encode.place pub.ops.toList 0
        (bytesOf30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ)))))
    {c : ℕ} {site : Site} {level bits : ℕ} (at_ : pub.ops[c]? = some (.work site level bits))
    (positive : bits ≠ 0) :
    WorkPasses (bytesState30 E r pub wires (workB30 E r pub wires)
      (fun j => ((wires j).nonce : ℕ)) c).sponge bits
      (workB30 E r pub wires (stageAt pub.ops.toList c)) := by
  have back : workAt pub.ops.toList (stageAt pub.ops.toList c) = c :=
    workAt_stageAt (by rwa [Array.getElem?_toList]) rfl
  have searched := workB30_eq E r pub wires (stageAt pub.ops.toList c)
  rw [bytesState_worksB30 E r pub digests payload, back, at_] at searched
  rw [searched]
  exact workSearch_spec (found c site level bits at_ positive)

/-- On the bytes of the honest run of the wire messages `wires` with `PowFound30`, the step of each
work has no stop after a run with no stop before it. -/
theorem step_work30 (digests : ∀ bytes, (pub.digest bytes).size = 32)
    (payload : PayloadFit30 E r pub wires)
    (found : PowFound30 pub (encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
      (bytesOf30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ)))))
      (List.toArray (Encode.place pub.ops.toList 0
        (bytesOf30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ)))))
    {c : ℕ} {site : Site} {level bits : ℕ} (at_ : pub.ops[c]? = some (.work site level bits))
    (before : (runFrom pub (encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
      (bytesOf30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ)))))
      (List.toArray (Encode.place pub.ops.toList 0
        (bytesOf30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ))))
      (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ()) :
    (((step pub (encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
      (bytesOf30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ)))))
      (List.toArray (Encode.place pub.ops.toList 0
        (bytesOf30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ)))) c
      (.work site level bits)).run).run (stateBefore pub (encodeProof pub.ops
        (List.toArray (Encode.place pub.ops.toList 0
          (bytesOf30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ)))))
        (List.toArray (Encode.place pub.ops.toList 0
          (bytesOf30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ))))
        pub.ops c)).1 = .ok () := by
  by_cases zero : bits = 0
  · subst zero
    rfl
  · obtain ⟨m, at_m, data, -, -⟩ := stateBefore_bytesOf30
      (fit30_of E r pub (fun _ _ _ _ at_ => workB30_lt E r pub wires at_) digests payload) at_
      (by simpa [Op.reads] using zero) before
    exact step_work_ok _ _ _ c site level bits _ at_m (v := workB30 E r pub wires
      (stageAt pub.ops.toList c)) data (workB30_lt E r pub wires at_)
      (workB30_passes E r pub digests payload found at_ zero)

end Honest

end NightstreamFPrime.Spec.Compression.Akita.Replay
