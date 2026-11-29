import NightstreamFPrime.Spec.Compression.Akita.Replay.Page30

/-! The values that the note of a stage reads are the values of `note30`, as checks on the
skeleton of the two rows of `key30.aks` (Akita revision `d50f700`; ePrint 2026/1983, revision of
2026-11-23, Figure 4 and Section 9 with (136); `docs/akita-work/w22/key30-plan.md`, phase P5;
`Replay/Join30Note.lean`, `Replay/Join30Present.lean`; `Replay/JoinStage.lean` has the facts
`held20_claim` to `held20_partials` and `works20` for `key20.aks`).

- `Reading` is one reading of `Key30.Tower.accepts` in the note of a wire message (`Reads30`): the
  stage of the wire message, the state of `note30` for the value (the `fused.end` of a level, or
  the terminal), the order of the two states, and the keys of the value. `readings30` are the
  readings of the 23 fields of `Reads30`.
- `Reading.held r x` is the check on the skeleton of `layout30 r`: no operation between the work
  of the stage and the state of `note30` writes a key of the reading. `reads30_w26` and
  `reads30_w27` are the kernel computations.
- `reads30_held`: on a run with no stop of a script of `layout30 r`, each key of a reading has
  the same recorded values, field message and integer before the work of its stage and on the
  state of `note30`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- One reading of the note of a wire message: the keys `keys` in the note of the stage `stage`,
whose values `note30` reads on the state before the `fused.end` of the level `level`, or before
the terminal for `level = 7`. `early`: this state is before the work of the stage. -/
structure Reading where
  stage : ℕ
  level : ℕ
  early : Bool
  keys : List Key

/-- The index of the state of `note30` for a level of `layout30 r`: its `fused.end`, or the
terminal for the level 7. -/
def stateIndex30 (r : Key30.Row) (level : ℕ) : ℕ :=
  if level < 7 then fusedIndex (layout30 r 0 0) level else (skeleton (layout30 r 0 0)).length - 1

/-- The keys of the values and the points of the two claims of level 1 (Akita (136)). -/
def offKeys30 : List Key :=
  [⟨0, "stage3.prefix_evaluation", none⟩, ⟨0, "witness_evaluation", none⟩,
    ⟨0, "stage3.point", none⟩, ⟨0, "fused.point", none⟩]

/-- The readings of the fields of `Reads30`, in the order of the stages: `claim`; `commit₁`;
`commits`, `values` and `places`; `claim₁`; `commit₂`; `claim₂`; `commit₃`; `claim₃`; `commit₄`;
`claim₄`; `commit₅`; `claim₅`; `commit₆`; `claim₆`; `state`; `statement` and `partials`. -/
def readings30 : List Reading :=
  [⟨1, 0, false, [⟨0, "row_coefficients", none⟩, ⟨0, "opening_payload", none⟩]⟩,
    ⟨2, 1, false, [⟨0, "next_witness", none⟩]⟩,
    ⟨86, 1, false, [⟨0, "next_witness", none⟩]⟩,
    ⟨86, 0, true, offKeys30⟩,
    ⟨87, 0, true, offKeys30⟩,
    ⟨87, 1, false, [⟨1, "row_coefficients", none⟩, ⟨0, "next_witness", none⟩,
      ⟨1, "opening_payload", none⟩]⟩,
    ⟨88, 2, false, [⟨1, "next_witness", none⟩]⟩,
    ⟨166, 1, true, [⟨1, "fused.point", none⟩, ⟨1, "witness_evaluation", none⟩]⟩,
    ⟨166, 2, false, [⟨1, "next_witness", none⟩, ⟨2, "opening_payload", none⟩]⟩,
    ⟨167, 3, false, [⟨2, "next_witness", none⟩]⟩,
    ⟨236, 2, true, [⟨2, "fused.point", none⟩, ⟨2, "witness_evaluation", none⟩]⟩,
    ⟨236, 3, false, [⟨2, "next_witness", none⟩, ⟨3, "opening_payload", none⟩]⟩,
    ⟨237, 4, false, [⟨3, "next_witness", none⟩]⟩,
    ⟨319, 4, false, traceKeys 3⟩,
    ⟨320, 5, false, [⟨4, "next_witness", none⟩]⟩,
    ⟨398, 5, false, traceKeys 4⟩,
    ⟨399, 6, false, [⟨5, "next_witness", none⟩]⟩,
    ⟨492, 6, false, traceKeys 5⟩,
    ⟨493, 7, false, [⟨6, "terminal_t", none⟩]⟩,
    ⟨586, 7, false, [⟨6, "fused.point", none⟩, ⟨7, "tensor.sumcheck.point", none⟩,
      ⟨7, "tensor.eta", none⟩, ⟨7, "tensor.final_claims", none⟩, ⟨6, "terminal_t", none⟩,
      ⟨7, "terminal.e", none⟩]⟩]

/-- The check of a reading on the skeleton of `layout30 r`: no operation between the work of its
stage and the state of `note30` writes one of its keys. -/
def Reading.held (r : Key30.Row) (x : Reading) : Bool :=
  if x.early then
    heldOn (layout30 r 0 0) (stateIndex30 r x.level) ((stageTable30 r).work x.stage) x.keys
  else heldOn (layout30 r 0 0) ((stageTable30 r).work x.stage) (stateIndex30 r x.level) x.keys

/-- The check of each reading of `readings30`. -/
def readsChecked30 (r : Key30.Row) : Bool := readings30.all (Reading.held r)

theorem reads30_w26 : readsChecked30 Key30.w26 = true := by decide +kernel

theorem reads30_w27 : readsChecked30 Key30.w27 = true := by decide +kernel

variable {r : Key30.Row}

theorem readsChecked30_of (member : r ∈ Key30.rows) : readsChecked30 r = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact reads30_w26
  · exact reads30_w27

/-- On a run with no stop of a script of `layout30 r`, each key of a reading of `readings30` has
the same recorded values, field message and integer on the state before the work of the stage of
the reading and on the state of `note30`. -/
theorem reads30_held (member : r ∈ Key30.rows) {pub : Public} {proof : ByteArray}
    {messages : Array Message}
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (ran : ∀ c, (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) {x : Reading} (listed : x ∈ readings30) :
    ∀ key ∈ x.keys,
      recordedIn (stateBefore pub proof messages pub.ops ((stageTable30 r).work x.stage)) key =
          recordedIn (stateBefore pub proof messages pub.ops (stateIndex30 r x.level)) key ∧
        (stateBefore pub proof messages pub.ops ((stageTable30 r).work x.stage)).fields.get? key =
          (stateBefore pub proof messages pub.ops (stateIndex30 r x.level)).fields.get? key ∧
        (stateBefore pub proof messages pub.ops ((stageTable30 r).work x.stage)).integers.get?
            key =
          (stateBefore pub proof messages pub.ops (stateIndex30 r x.level)).integers.get? key := by
  have checked : readings30.all (Reading.held r) = true := readsChecked30_of member
  have held := List.all_eq_true.mp checked x listed
  unfold Reading.held at held
  intro key inside
  cases early : x.early with
  | true =>
      rw [early, ite_eq_left rfl] at held
      exact held_on erased held (ran _) key inside
  | false =>
      rw [early, ite_eq_right Bool.false_ne_true] at held
      have same := held_on erased held (ran _) key inside
      exact ⟨same.1.symm, same.2.1.symm, same.2.2.symm⟩

/-- On a script of `layout30 r`, the states of `note30` are the states `stateIndex30`: the state
before the `fused.end` of each level, and the state before the terminal. -/
theorem stateIndex30_eq {pub : Public} {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) :
    (∀ level, level < 7 → fusedIndex pub.layout level = stateIndex30 r level) ∧
      pub.ops.size - 1 = stateIndex30 r 7 := by
  refine ⟨fun level below => ?_, ?_⟩
  · unfold stateIndex30
    rw [ite_eq_left below, layout, fusedIndex30]
  · unfold stateIndex30
    rw [ite_eq_right (Nat.lt_irrefl 7), size_skeleton erased]

end NightstreamFPrime.Spec.Compression.Akita.Replay
