import NightstreamFPrime.Spec.Compression.Akita.Replay.Path30Final

/-! The cells of the wire message `k` of the model from the state of the replay before the work of
the stage `k`, for the two rows of `key30.aks` (Akita revision `d50f700`; ePrint 2026/1983,
revision of 2026-11-23, Section 10.3; `docs/akita-work/w22/key30-plan.md`, phase P5;
`Replay/Path30.lean`, `Replay/Path30Final.lean`; `Replay/CausalCells.lean` has the forms for
`key20.aks`).

- `stageOf30 r k` is the level `ℓ` and the draw `j` of the stage `k = first30 ℓ + j`, for
  `j ≤ (draws30 r ℓ).length`: `stageOf30_some`, `stageOf30_at`. The two weights stages 0 and 86
  are the stages after the last draw of no level and of the root; the fold stages 1 and 87 have
  no level.
- `recvs30 E pub s r k` are the messages of the checks of the wire message `k`:
  `Extract.segments` of `pathAt30` for the level and the draw of `stageOf30 r k`.
  `pathAt30_core`, `recvs30_core`: they read the state only through its core.
- `cellsAt30 E pub proof messages r k` are the cells of `recvs30` on the state before the work of
  the stage `k`. `cellsAt30_causal`: they are a function of the events of the sponge before the
  squeeze of this work.
- `ran_of_accept30`: an accepted proof of `layout30 r` has a script with the skeleton of the row
  and a run with no stop.
- `codeCells30 E r pub proof messages k` are the cells of the path `path30` of the code, and
  `cellsAt30_eq`: for an accepted proof, `cellsAt30 … k` is `codeCells30 … k` for each `k`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Same)

open Replayer

section Stages

/-- The level `ℓ` and the draw `j` of the stage `k` of a row of `key30.aks`: the stage
`first30 ℓ + j` is after the draw `j - 1` of the level `ℓ`, for `j` up to the count of its
draws. A stage of no level has no message of the checks. -/
def stageOf30 (r : Key30.Row) (k : ℕ) : Option (Fin 7 × ℕ) :=
  (List.finRange 7).findSome? fun ℓ =>
    if first30 ℓ ≤ k ∧ k ≤ first30 ℓ + (draws30 r ℓ).length then some (ℓ, k - first30 ℓ) else none

theorem stageOf30_some {r : Key30.Row} {k : ℕ} {ℓ : Fin 7} {j : ℕ}
    (at_ : stageOf30 r k = some (ℓ, j)) : k = first30 ℓ + j ∧ j ≤ (draws30 r ℓ).length := by
  unfold stageOf30 at at_
  obtain ⟨x, -, found⟩ := List.exists_of_findSome?_eq_some at_
  by_cases inside : first30 x ≤ k ∧ k ≤ first30 x + (draws30 r x).length
  · rw [ite_eq_left inside] at found
    cases found
    exact ⟨by omega, by omega⟩
  · rw [ite_eq_right inside] at found
    cases found

/-- A list search whose hits all give `v`, with one hit, gives `v`. -/
theorem findSome?_of_unique {α β : Type} {f : α → Option β} {v : β} :
    ∀ {l : List α}, (∀ x ∈ l, f x = none ∨ f x = some v) → (∃ x ∈ l, f x = some v) →
      l.findSome? f = some v
  | [], _, ⟨_, inside, _⟩ => by cases inside
  | y :: l, each, ⟨x, inside, found⟩ => by
      rcases each y List.mem_cons_self with missing | hit
      · simp only [List.findSome?_cons, missing]
        refine findSome?_of_unique (fun z member => each z (List.mem_cons_of_mem _ member)) ?_
        rcases List.mem_cons.mp inside with rfl | later
        · rw [missing] at found
          cases found
        · exact ⟨x, later, found⟩
      · simp only [List.findSome?_cons, hit]

/-- The stages of the draws `0` of the levels: 2, 88, 167, 237, 320, 399 and 493. -/
theorem first30_values : ∀ ℓ : Fin 7, first30 ℓ = [2, 88, 167, 237, 320, 399, 493].getD ℓ 0 := by
  decide

/-- The stages of two different levels are different. -/
theorem stages30_apart : ∀ x ℓ : Fin 7, x ≠ ℓ →
    [2, 88, 167, 237, 320, 399, 493].getD x 0 + [84, 78, 69, 82, 78, 93, 93].getD x 0 <
        [2, 88, 167, 237, 320, 399, 493].getD ℓ 0 ∨
      [2, 88, 167, 237, 320, 399, 493].getD ℓ 0 + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 <
        [2, 88, 167, 237, 320, 399, 493].getD x 0 := by
  decide

variable {r : Key30.Row}

/-- The count of the draws of the level `ℓ` of each row. -/
theorem draws30_length (member : r ∈ Key30.rows) (ℓ : Fin 7) :
    (draws30 r ℓ).length = [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 := by
  have counts : drawCounts30 r = [84, 78, 69, 82, 78, 93, 93] := by
    simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
    rcases member with rfl | rfl
    · exact drawCounts30_w26
    · exact drawCounts30_w27
  match ℓ with
  | 0 => exact congrArg (fun l => l.getD 0 0) counts
  | 1 => exact congrArg (fun l => l.getD 1 0) counts
  | 2 => exact congrArg (fun l => l.getD 2 0) counts
  | 3 => exact congrArg (fun l => l.getD 3 0) counts
  | 4 => exact congrArg (fun l => l.getD 4 0) counts
  | 5 => exact congrArg (fun l => l.getD 5 0) counts
  | 6 => exact congrArg (fun l => l.getD 6 0) counts

/-- The stage `first30 ℓ + j` is the stage of the draw `j` of the level `ℓ`. -/
theorem stageOf30_at (member : r ∈ Key30.rows) (ℓ : Fin 7) {j : ℕ}
    (bounded : j ≤ (draws30 r ℓ).length) : stageOf30 r (first30 ℓ + j) = some (ℓ, j) := by
  unfold stageOf30
  refine findSome?_of_unique (fun x _ => ?_) ⟨ℓ, List.mem_finRange ℓ, ?_⟩
  · by_cases inside : first30 x ≤ first30 ℓ + j ∧
        first30 ℓ + j ≤ first30 x + (draws30 r x).length
    · right
      have same : x = ℓ := by
        by_contra differ
        have fx := first30_values x
        have fl := first30_values ℓ
        have lx := draws30_length member x
        have ll := draws30_length member ℓ
        rcases stages30_apart x ℓ differ with apart | apart <;> omega
      subst same
      rw [ite_eq_left inside, Nat.add_sub_cancel_left]
    · left
      rw [ite_eq_right inside]
  · rw [ite_eq_left ⟨Nat.le_add_right _ _, Nat.add_le_add_left bounded _⟩,
      Nat.add_sub_cancel_left]

end Stages

section Paths

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (pub : Public)

/-- The messages of the checks of the wire message `k` of the model from the recorded values of
the state `s`: the messages of `pathAt30` after the draw of `stageOf30 r k` and before the next
draw. A wire message without a level has no message. -/
noncomputable def recvs30 (s : Replayer) (r : Key30.Row) (k : ℕ) : List Move :=
  match stageOf30 r k with
  | some (ℓ, j) => Extract.segments (pathAt30 E pub s r ℓ) j
  | none => []

end Paths

section Core

variable {s s' : Replayer} (pub : Public) (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

/-- `pathAt30` reads a state only through its core. -/
theorem pathAt30_core (same : core s = core s') (r : Key30.Row) (ℓ : Fin 7) :
    pathAt30 E pub s r ℓ = pathAt30 E pub s' r ℓ := by
  have recorded := core_recorded same
  have integers := core_integers same
  have rounds : ∀ key n, roundsFrom s key n = roundsFrom s' key n := fun key n => by
    simp only [roundsFrom, recorded]
  have first : ∀ key, firstIn s key = firstIn s' key := fun key => by
    simp only [firstIn, recorded]
  have product : ∀ level n, productFrom s level n = productFrom s' level n := fun level n => by
    funext x
    simp only [productFrom, rounds, first, recorded]
  have closing : ∀ level F bin n after, closingAt E pub s level F bin n after =
      closingAt E pub s' level F bin n after := fun level F bin n after => by
    simp only [closingAt, rounds, first, stage2In_core pub same]
  have last : ∀ level F sq bin n after, lastAt E pub s level F sq bin n after =
      lastAt E pub s' level F sq bin n after := fun level F sq bin n after => by
    funext claim
    simp only [lastAt, closing, rounds, first, integers]
  have after : (after30 r ℓ).path E s ℓ = (after30 r ℓ).path E s' ℓ := by
    cases after30 r ℓ with
    | none => rfl
    | stage3 n => simp only [After.path, stage3At, first, rounds]
    | tensor ν => simp only [After.path, tensorAt, first, recorded, rounds]
  unfold pathAt30
  rw [after]
  simp only [pathAt, product, last, first, recorded]

/-- `recvs30` reads a state only through its core. -/
theorem recvs30_core (same : core s = core s') (r : Key30.Row) (k : ℕ) :
    recvs30 E pub s r k = recvs30 E pub s' r k := by
  unfold recvs30
  cases stageOf30 r k with
  | none => rfl
  | some at_ => simp only [pathAt30_core pub E same]

end Core

section Cells

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
  (pub : Public) (proof proof' : ByteArray) (messages messages' : Array Message)

/-- The cells of the wire message `k` of the model from the state of the replay before the work
of the stage `k`: the cell `i` has the message `i` of `recvs30`. -/
noncomputable def cellsAt30 (r : Key30.Row) (k : ℕ) : Fin 4 → Extract.Cell E 8 3029804899 :=
  Extract.cellsFrom (recvs30 E pub
    (stateBefore pub proof messages pub.ops ((stageTable30 r).stageIndex pub k)) r k) 0

/-- The cells of the page `k` of a proof: `Extract.cellsOf` of the path of the code of the level
of `stageOf30 r k` after its draw, and cells of zeros for a wire message without a level. -/
noncomputable def codeCells30 (r : Key30.Row) (k : ℕ) : Fin 4 → Extract.Cell E 8 3029804899 :=
  match stageOf30 r k with
  | some (ℓ, j) => Extract.cellsOf (path30 r pub proof messages E ℓ) j
  | none => fun _ => (fun _ => 0, 0)

variable {pub proof proof' messages messages'} {r : Key30.Row}

/-- The cells of the wire message `k` of the model are a function of the public input and the
events of the sponge before the squeeze of the work of the stage `k`: two proofs with their
decoded messages, whose runs have no stop before this work and have the same events before its
squeeze, have the same `cellsAt30 … k`. -/
theorem cellsAt30_causal {k : ℕ} {rest rest' : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k)) (channelStart pub)).1 =
        .ok ())
    (ran' : (runFrom pub proof' messages'
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k)) (channelStart pub)).1 =
        .ok ())
    (events : (stageTable30 r).eventsAt pub proof messages k =
      (stageTable30 r).eventsAt pub proof' messages' k) :
    cellsAt30 E pub proof messages r k = cellsAt30 E pub proof' messages' r k := by
  have core := core_causal pub proof proof' messages messages' _ decoded decoded' ran ran'
    (eventsBefore_parts (i := (stageTable30 r).stageIndex pub k) events).2
  unfold cellsAt30
  rw [recvs30_core pub E core]

/-- An accepted proof of `layout30 r` with its decoded messages has a script with the skeleton of
the row, and its run has no stop. -/
theorem ran_of_accept30 (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) :
    pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) ∧
      ∀ c, (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
        .ok () := by
  obtain ⟨scripted, ends, -, -⟩ := verifyProof_script30 member layout accepted
  have none_ := (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2
  refine ⟨?_, fun c => runFrom_take_ok pub proof messages _ c _
    ((replay_none_iff pub pub.ops proof messages).mp none_)⟩
  have scripted' := scripted
  rw [layout] at scripted'
  rw [script_erase scripted', skeleton30]

/-- `cellsAt30 … k` is `codeCells30 … k` on a run of a script of `layout30 r` with no stop, when
`pathAt30` on the state before `last30 r ℓ` is the path `path30 … ℓ` of the code for each
level. -/
theorem cellsAt30_eq_of_final (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (ran : ∀ c, (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    (final : ∀ ℓ : Fin 7,
      pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ =
        path30 r pub proof messages E ℓ) (k : ℕ) :
    cellsAt30 E pub proof messages r k = codeCells30 E pub proof messages r k := by
  unfold cellsAt30 codeCells30 recvs30
  cases at_ : stageOf30 r k with
  | none => rfl
  | some x =>
      obtain ⟨ℓ, j⟩ := x
      obtain ⟨rfl, bounded⟩ := stageOf30_some at_
      have inside : first30 ℓ + j < 587 := by
        have below := (bound30_of member ℓ).1
        omega
      show Extract.cellsFrom (Extract.segments (pathAt30 E pub _ r ℓ) j) 0 =
        Extract.cellsOf (path30 r pub proof messages E ℓ) j
      unfold Extract.cellsOf
      rw [(stageTable30 r).stageIndex_lt pub inside,
        (pathAt30_stage E member erased ran ℓ bounded).segments (Nat.le_refl j), final]

/-- The cells from the state before the work of each stage are the cells of the path of the
code: for an accepted proof of `layout30 r` with its decoded messages, `cellsAt30 … k` is
`codeCells30 … k` for each `k`. -/
theorem cellsAt30_eq (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) (k : ℕ) :
    cellsAt30 E pub proof messages r k = codeCells30 E pub proof messages r k := by
  obtain ⟨erased, ran⟩ := ran_of_accept30 member layout accepted terminalSetup decoded
  exact cellsAt30_eq_of_final E member erased ran
    (fun ℓ => pathAt30_final E member layout accepted terminalSetup decoded ℓ) k

end Cells

end NightstreamFPrime.Spec.Compression.Akita.Replay
