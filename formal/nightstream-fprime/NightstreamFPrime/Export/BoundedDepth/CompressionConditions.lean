import NightstreamFPrime.Export.DomainSeparation

/-! The conditions of `[SPONGE]` for the compression transcript and its session bytes
(`SECURITY_MODEL.md`, section Hashed encodings, row Compression transcript; `SPEC.md`
section 5.4).

- `cursorAfter` is the count of the reads since the last call after a list of pieces.
  `calls_ne_reads`: the calls of a full transcript are not the calls before a read of an alike
  transcript, when a message comes after the position of the read.
- `Conditions` has the conditions for one statement shape: the calls fix the run, the calls of a
  full run, after which the session is read, are not the calls before a read of a challenge of any
  run, and the calls start with the domain of the transcript, which is separated from each other
  use of the table `DomainSeparation.uses`. `conditions` proves them.

The conditions are facts of the call lists. No theorem applies `Spec.Sponge.Transfer` to the game
of the final verifier or to the session oracle of the joined bounds. -/

set_option autoImplicit false

namespace NightstreamFPrime.Lifecycle.RandomOracle.Sponge

open NightstreamFPrime.Spec
open NightstreamFPrime.Lifecycle

/-- The reads since the last call after a list of pieces. -/
def cursorAfter : ℕ → List Piece → ℕ
  | cursor, [] => cursor
  | cursor, .absorb words :: rest => cursorAfter (if words.isEmpty then cursor else 0) rest
  | cursor, .draw count :: rest => cursorAfter ((cursor + count) % Transcript.coinsPerChunk) rest

theorem calls_ne_nil : ∀ (pieces : List Piece) (cursor : ℕ),
    (∃ words, Piece.absorb words ∈ pieces ∧ words ≠ []) → calls cursor pieces ≠ []
  | [], _, found => by simp at found
  | .absorb words :: rest, cursor, found => by
      intro empty
      simp only [calls, List.append_eq_nil_iff] at empty
      by_cases none : words = []
      · refine calls_ne_nil rest _ ?_ empty.2
        obtain ⟨other, member, some⟩ := found
        rcases List.mem_cons.mp member with same | later
        · cases same
          exact absurd none some
        · exact ⟨other, later, some⟩
      · exact absorbCalls_ne_nil none empty.1
  | .draw count :: rest, cursor, found => by
      intro empty
      simp only [calls, List.append_eq_nil_iff] at empty
      refine calls_ne_nil rest _ ?_ empty.2
      obtain ⟨other, member, some⟩ := found
      rcases List.mem_cons.mp member with same | later
      · cases same
      · exact ⟨other, later, some⟩

/-- The calls of a full transcript are not the calls before a read of an alike transcript, when a
message comes after the position of the read. The read is in the piece `k`, and `j` squeezes of
this piece are before it. -/
theorem calls_ne_reads {left right : List Piece} (alike : List.Forall₂ Piece.Alike left right) :
    ∀ (cursor k count j : ℕ), right[k]? = some (.draw count) →
      j ≤ (cursorAfter cursor (right.take k) + count) / Transcript.coinsPerChunk →
      (∃ words, Piece.absorb words ∈ left.drop (k + 1) ∧ words ≠ []) →
      calls cursor left ≠ calls cursor (right.take k) ++ List.replicate j squeeze := by
  induction alike with
  | nil =>
      intro cursor k count j at_
      simp at at_
  | @cons piece piece' rest rest' head _ tail =>
      intro cursor k count j at_ small later same
      cases k with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at at_
          subst at_
          cases piece with
          | absorb words => exact absurd head id
          | draw other =>
              have counts : other = count := head
              subst counts
              simp only [List.take_zero, calls, List.nil_append, cursorAfter] at same small
              have lengths := congrArg List.length same
              simp only [List.length_append, List.length_replicate] at lengths
              have some := List.length_pos_iff.mpr (calls_ne_nil rest
                ((cursor + other) % Transcript.coinsPerChunk) later)
              omega
      | succ k =>
          simp only [List.getElem?_cons_succ] at at_
          cases piece with
          | absorb words =>
              cases piece' with
              | draw _ => exact absurd head id
              | absorb words' =>
                  simp only [List.take_succ_cons, calls, List.append_assoc] at same
                  obtain ⟨equal, continued⟩ := absorbCalls_append_inj (head _ _ same) same
                  subst equal
                  exact tail _ k count j at_ small later continued
          | draw other =>
              cases piece' with
              | absorb _ => exact absurd head id
              | draw other' =>
                  have counts : other = other' := head
                  subst counts
                  simp only [List.take_succ_cons, calls, List.append_assoc] at same
                  exact tail _ k count j at_ small later (List.append_cancel_left same)

end NightstreamFPrime.Lifecycle.RandomOracle.Sponge

namespace NightstreamFPrime.Export.BoundedDepth.CompressionSponge

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.RandomOracle.Sponge
open NightstreamFPrime.Export.DomainSeparation

/-- The row of the compression transcript in the table of the domains. -/
def compressionUse : Use := ⟨"compression Pi_CCS", ccsDomain⟩

/-- The last piece of the compression transcript is the message of the key value. -/
theorem pieces_last (sizes : Sizes) (shape : Rust.Shape) (run : Run) :
    ∃ front, pieces sizes shape run = front ++ [.absorb run.argument.keyValue] :=
  List.getLast?_eq_some_iff.mp (by
    simp [pieces, argumentPieces, List.getLast?_append, List.getLast?_cons])

variable {sizes : Sizes} {shape : Rust.Shape}

/-- The calls of a full run are not the calls before a read of a challenge of a run of the same
statement shape. -/
theorem calls_apart {left right : Run} (leftShaped : left.Shaped sizes shape)
    (rightShaped : right.Shaped sizes shape) {k count j : ℕ}
    (at_ : (pieces sizes shape right)[k]? = some (.draw count))
    (small : j ≤ (cursorAfter 0 ((pieces sizes shape right).take k) + count) /
      Transcript.coinsPerChunk) :
    calls 0 (pieces sizes shape left) ≠
      calls 0 ((pieces sizes shape right).take k) ++ List.replicate j squeeze := by
  have alike := pieces_alike leftShaped rightShaped
  refine calls_ne_reads alike 0 k count j at_ small ?_
  obtain ⟨front, leftPieces⟩ := pieces_last sizes shape left
  obtain ⟨front', rightPieces⟩ := pieces_last sizes shape right
  have lengths := alike.length_eq
  rw [leftPieces, rightPieces, List.length_append, List.length_append, List.length_singleton,
    List.length_singleton] at lengths
  rw [rightPieces] at at_
  have inside : k < front'.length := by
    by_contra outside
    rw [List.getElem?_append_right (by omega)] at at_
    cases rest : k - front'.length with
    | zero =>
        rw [rest] at at_
        simp at at_
    | succ n =>
        rw [rest] at at_
        simp at at_
  refine ⟨left.argument.keyValue, ?_, fun empty => ?_⟩
  · rw [leftPieces, List.drop_append_of_le_length (by omega)]
    exact List.mem_append_right _ List.mem_cons_self
  · have two := leftShaped.argument.keyValue
    rw [empty] at two
    cases two

/-- The conditions of `[SPONGE]` for the compression transcript with its session, for one
statement shape. -/
structure Conditions (sizes : Sizes) (shape : Rust.Shape) : Prop where
  injective : ∀ {left right : Run}, left.Shaped sizes shape → right.Shaped sizes shape →
    calls 0 (pieces sizes shape left) = calls 0 (pieces sizes shape right) → left = right
  apart : ∀ {left right : Run}, left.Shaped sizes shape → right.Shaped sizes shape →
    ∀ {k count j : ℕ}, (pieces sizes shape right)[k]? = some (.draw count) →
      j ≤ (cursorAfter 0 ((pieces sizes shape right).take k) + count) /
        Transcript.coinsPerChunk →
      calls 0 (pieces sizes shape left) ≠
        calls 0 ((pieces sizes shape right).take k) ++ List.replicate j squeeze
  owned : ∀ run, compressionUse.tag <+:
    ((calls 0 (pieces sizes shape run)).map List.ofFn).flatten
  separated : ∀ other ∈ uses, other ≠ compressionUse → Separated compressionUse other

/-- The compression transcript meets the conditions for each statement shape. -/
theorem conditions (sizes : Sizes) (shape : Rust.Shape) : Conditions sizes shape where
  injective := calls_injective
  apart := calls_apart
  owned := compression_owns sizes shape
  separated _ other distinct := separated_of_mem (by simp [compressionUse, uses]) other distinct

end NightstreamFPrime.Export.BoundedDepth.CompressionSponge
