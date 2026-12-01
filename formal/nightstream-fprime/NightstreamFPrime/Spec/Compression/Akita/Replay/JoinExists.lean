import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinRuns
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinSlots

/-! The transcripts of blocks of the join of the replay to the tower data of the model (Akita
revision `d50f700`).

- `Prefix.wire_all`, `lastWire_all`, `ofBlocks_at`, `Chained`, `Chained.getElem`: the wire messages
  and the answers of a transcript of blocks (`Extract.Prefix.ofBlocks`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix lastWire)

open Replayer

section Blocks

variable {Wire Reply : Type} {total : ℕ}

/-- A property of the first message and of each message of the stages holds for each wire
message of a transcript. -/
theorem Prefix.wire_all (point : Prefix Wire Reply total) (P : Wire → Prop) (first : P point.first)
    (each : ∀ x ∈ point.rest, P x.2) : ∀ k, P (point.wire k)
  | 0 => first
  | k + 1 => by
      show P ((point.rest[k]?.map Prod.snd).getD point.first)
      cases found : point.rest[k]? with
      | none => exact first
      | some x => exact each x (List.mem_of_getElem? found)

/-- A property of the first message and of each message of a list of stages holds for its last
wire message. -/
theorem lastWire_all (P : Wire → Prop) (first : Wire) (moves : List (Reply × Wire))
    (start : P first) (each : ∀ x ∈ moves, P x.2) : P (lastWire first moves) := by
  unfold lastWire
  cases found : moves.getLast? with
  | none => exact start
  | some x => exact each x (List.mem_of_getLast? found)

/-- The block `b` of a transcript of blocks after the blocks `before`: the stages from
`|before.flatten|` begin with `b`, and the wire message there is the last one of `before`. -/
theorem ofBlocks_at (first : Wire) (before : List (List (Reply × Wire))) (b : List (Reply × Wire))
    (after : List (List (Reply × Wire)))
    (short : ((before ++ b :: after).map List.length).sum ≤ total) :
    ((Prefix.ofBlocks first (before ++ b :: after) short).rest.drop
        before.flatten.length).take b.length = b ∧
      (Prefix.ofBlocks first (before ++ b :: after) short).wire before.flatten.length =
        lastWire first before.flatten := by
  have shape : (Prefix.ofBlocks first (before ++ b :: after) short).rest =
      before.flatten ++ (b ++ after.flatten) := by
    show (before ++ b :: after).flatten = _
    rw [List.flatten_append, List.flatten_cons]
  refine ⟨?_, Extract.Prefix.wire_length shape⟩
  rw [shape, List.drop_left, List.take_left]

/-- `P (start + i) x` holds for the entry `x` of index `i` of each block, from the start `start`
of the first block. -/
def Chained {α : Type} (P : ℕ → α → Prop) : ℕ → List (List α) → Prop
  | _, [] => True
  | start, b :: rest => (∀ i (inside : i < b.length), P (start + i) b[i]) ∧
      Chained P (start + b.length) rest

/-- For chained blocks, `P (start + k)` holds for the entry `k` of the flattened list. -/
theorem Chained.getElem {α : Type} {P : ℕ → α → Prop} : ∀ {start : ℕ} {blocks : List (List α)},
    Chained P start blocks → ∀ k (inside : k < blocks.flatten.length),
      P (start + k) blocks.flatten[k]
  | _, [], _, k, inside => absurd inside (by simp)
  | start, b :: rest, ⟨here, later⟩, k, inside => by
      simp only [List.flatten_cons] at inside ⊢
      by_cases front : k < b.length
      · rw [List.getElem_append_left front]
        exact here k front
      · rw [List.getElem_append_right (Nat.le_of_not_lt front)]
        have long : k - b.length < rest.flatten.length := by
          rw [List.length_append] at inside
          omega
        have entry := Chained.getElem later (k - b.length) long
        rwa [show start + b.length + (k - b.length) = start + k by omega] at entry

end Blocks

end NightstreamFPrime.Spec.Compression.Akita.Replay
