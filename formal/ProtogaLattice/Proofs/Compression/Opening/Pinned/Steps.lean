import ProtogaLattice.Proofs.Compression.Opening.ByteVerifier

/-!
# The words of a pinned opening row

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 10.

A pinned row is a list of `OpeningVerifier.Step`s that Akita `d50f700` derives from one of the
planner's schedule files. `formal/scripts/opening_rows.py` writes each row with the words of
this file, from the records in `vectors/opening_rows/`.

* `fields`, `digest`, `work`, `squeeze`, `rounds`: one item of field elements, one byte
  string, one proof of work, one challenge as the bytes that the transcript squeezes, and a
  sum-check's rounds.
* `roundItems`: the items of a sum-check's rounds. A row's module lists its items beside its
  steps, because a program that runs the decoder cannot evaluate a step that holds the type
  of a challenge.
* `fieldSite`, `sparseSite`: one site of the grinding plan, with a challenge of the opening
  field and with a challenge of a set of `2^setBits` values.
* `squeeze` holds the number of squeezed bytes and no more: the map from those bytes to the
  challenge is the verifier's, and its bad set is an interface (`OpeningInstance.Row.bad`).
* `runsWithin`, `game_runsLe`, `game_runsLe_message`: **the game of a list of steps has runs
  of at most `D` draws** where the list's challenges with no item between them are at most
  `D`, a fact that `decide` checks on a row.
-/

namespace ProtogaLattice.Exec.IVC.Lane.OpeningPinned

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane.OpeningStream
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier ProtogaLattice.Compression
  ProtogaLattice.Compression.Game

/-- An item of `count` field elements (`proof_stream.rs:727-742`). -/
def fields (count : ℕ) : Step := .recv (.fields count)

/-- An item of `length` bytes (`proof_stream.rs:559-576`). -/
def digest (length : ℕ) : Step := .recv (.bytes length)

/-- A proof of work of `bits` bits: its nonce and the check of its hash. -/
def work (bits : ℕ) : Step := .grind bits (grindSlot bits)

/-- A challenge as the `bytes` bytes that the transcript squeezes for it. -/
def squeeze (bytes : ℕ) : Step := .draw (Fin bytes → Fin 256)

/-- `count` rounds of a sum-check: `elements` field elements, a proof of work of `bits` bits
and a challenge of 32 squeezed bytes. -/
def rounds (count elements bits : ℕ) : List Step :=
  (List.replicate count [fields elements, work bits, squeeze 32]).flatten

/-- The items of `rounds count elements bits`. -/
def roundItems (count elements bits : ℕ) : List Slot :=
  (List.replicate count [.fields elements, grindSlot bits]).flatten

/-- A site whose challenge is an element of the opening field, of `q^2` values. -/
def fieldSite (loss bits : ℕ) : ℕ × ℕ × ℕ := (Params.v1Modulus ^ 2, loss, bits)

/-- A site whose challenge is one of `2^setBits` values. -/
def sparseSite (setBits loss bits : ℕ) : ℕ × ℕ × ℕ := (2 ^ setBits, loss, bits)

/-- Every run of challenges with no item between them has at most `D` challenges, after `k`
challenges since the last item. -/
def runsWithin (D : ℕ) : List Step → ℕ → Bool
  | [], _ => true
  | .recv _ :: rest, _ => runsWithin D rest 0
  | .grind _ _ :: rest, _ => runsWithin D rest 0
  | @Step.draw _ _ _ :: rest, k => decide (k < D) && runsWithin D rest (k + 1)

/-- **The game of a list of steps has runs of at most `D` draws** where `runsWithin` holds. -/
theorem game_runsLe (D : ℕ) : ∀ (steps : List Step) (k : ℕ) (bad : Bad steps)
    (check : Trace steps → Bool), runsWithin D steps k = true →
      RunsLe D (game steps bad check) k
  | [], _, _, _, _ => trivial
  | .recv _ :: rest, _, bad, _, within => fun m => game_runsLe D rest 0 (bad m) _ within
  | .grind _ _ :: rest, _, bad, _, within => fun m => game_runsLe D rest 0 (bad m) _ within
  | @Step.draw _ _ _ :: rest, k, bad, _, within => by
    rw [runsWithin, Bool.and_eq_true, decide_eq_true_eq] at within
    exact ⟨within.1, fun c => game_runsLe D rest (k + 1) (bad.2 c) _ within.2⟩

theorem runsWithin_mono {D D' : ℕ} (le : D ≤ D') : ∀ (steps : List Step) (k : ℕ),
    runsWithin D steps k = true → runsWithin D' steps k = true
  | [], _, _ => rfl
  | .recv _ :: rest, _, within => runsWithin_mono le rest 0 within
  | .grind _ _ :: rest, _, within => runsWithin_mono le rest 0 within
  | @Step.draw _ _ _ :: rest, k, within => by
    rw [runsWithin, Bool.and_eq_true, decide_eq_true_eq] at within ⊢
    exact ⟨within.1.trans_le le, runsWithin_mono le rest (k + 1) within.2⟩

/-- The list starts with an item of the proof stream. -/
def startsWithItem : List Step → Bool
  | .recv _ :: _ => true
  | .grind _ _ :: _ => true
  | _ => false

/-- **A list that starts with an item has runs of at most `D` draws after any number of
draws**, where it has them after none. -/
theorem game_runsLe_message (D : ℕ) (steps : List Step) (starts : startsWithItem steps = true)
    (within : runsWithin D steps 0 = true) (k : ℕ) (bad : Bad steps)
    (check : Trace steps → Bool) : RunsLe D (game steps bad check) k := by
  match steps, starts, within, bad, check with
  | .recv _ :: rest, _, within, bad, check =>
    exact fun m => game_runsLe D rest 0 (bad m) _ within
  | .grind _ _ :: rest, _, within, bad, check =>
    exact fun m => game_runsLe D rest 0 (bad m) _ within

end ProtogaLattice.Exec.IVC.Lane.OpeningPinned
