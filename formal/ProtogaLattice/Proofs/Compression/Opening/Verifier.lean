import ProtogaLattice.Proofs.Compression.Opening.Stream
import ProtogaLattice.Spec.Compression.Game.Game
import ProtogaLattice.Implementation.Compression.Akita.Root.Sponge

/-!
# The opening verifier as a list of steps: its game, its replay from bytes, and grinding

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, sections 3, 5 and 7.

The opening verifier reads one byte string against a schedule row. Each step is an item that
the prover sends, a challenge that the verifier draws from the transcript, or a nonce whose
hash the verifier checks. This file has the steps as a type, the interactive game of a list of
steps, the verifier that replays a byte string on a transcript, and the numbers of grinding.

Read from source (Akita `d50f700`, Jolt `25d87ba`, paths under each crate's `src/`):

* the order of a level, `akita-verifier/fold/mod.rs:110-119`: the fold-response nonce and the
  proof of work (`akita-types/transcript_grinding/replay.rs:589-603`), one fold-challenge
  draw for each group (`akita-verifier/fold/challenges.rs:13-41`), the next witness;
* a ground challenge is a proof of work and then a draw (`replay.rs:183-240`);
* the check of a proof of work, Jolt `jolt-transcript/verifier.rs:100-121`;
* the session, `crates/protogalattice/src/compress/transcript.rs:54-57` and `266-274`;
* the statement, `crates/protogalattice/src/compress/akita/verifier.rs:93-116`.

Interface only: the steps inside a stage and the terminal check are parameters (`stages`,
`claims`, `check`). The transcript is the interface `Channel`; the Keccak sponge that
instantiates it is `OpeningKeccak.channel` (`Opening/Keccak.lean`). The bad sets of the game are a parameter: the source defines none.

* `Step`, `slots`, `Trace`, `Trace.values`: the steps, their items and a transcript.
* `Bad`, `game`: **the interactive game of a list of steps.** A nonce is a message.
* `Channel`, `replay`, `verify`, `verify_iff`, `replay_values`: **the verifier on bytes.**
* `grindAccepts`, `grind_passes`: the check of a proof of work, and that `2^(64-bits)` of the
  `2^64` squeezed words pass it.
* `nonceWidth`, `nonceBound`, `nonceBound_fits`, `grindSlot`, `responseSlot`: the two kinds of nonce.
* `GrindCovers`, `grind_error`, `groundCost`, `groundCost_le`: **the accounting of grinding.**
* `ground`, `levelSteps`, `terminalSteps`, `slots_append`, `terminal_payloadCap`: the order of a level and of the
  terminal, and that the terminal's payload is the stream's only cap beyond its parts'.
* `sessionLabel`, `sessionBytes`, `sessionBytes_injective`, `openingPreamble`: the session.
* `Group`, `Claim`, `Statement`: the public input.
-/

namespace ProtogaLattice.Exec.IVC.Lane.OpeningVerifier

open ProtogaLattice.Exec ProtogaLattice.Exec.LaneAccCodec CompressedArgument CompressedPrefix
  OpeningStream ProtogaLattice.Compression

/-- An element of the opening field as its two coordinates
(`akita-transcript/src/proof_stream.rs:389-427`). -/
abbrev Ext : Type := Field × Field

/-- The `bytes` bytes that the transcript squeezes for one challenge message
(`akita-transcript/src/proof_stream.rs`, `PROTOCOL_VERSION`: every squeeze covers whole
8-byte words). -/
abbrev Tape (bytes : ℕ) : Type := Fin bytes → Fin 256

/-- **One step of the opening verifier.** `recv` is an item of the proof stream, `grind` a
nonce whose hash must have `bits` low zero bits, `draw` a challenge message of `bytes`
squeezed bytes. The map from the bytes to the verifier's challenge is part of the final
check. -/
inductive Step : Type where
  | recv (s : Slot)
  | grind (bits : ℕ) (s : Slot)
  | draw (bytes : ℕ)
  deriving DecidableEq

/-- The items of the proof stream of a list of steps. -/
def slots : List Step → List Slot
  | [] => []
  | .recv s :: rest => s :: slots rest
  | .grind _ s :: rest => s :: slots rest
  | .draw _ :: rest => slots rest

/-- **A transcript**: the value of each item and of each challenge, in order. -/
def Trace : List Step → Type
  | [] => Unit
  | .recv s :: rest => s.Val × Trace rest
  | .grind _ s :: rest => s.Val × Trace rest
  | .draw bytes :: rest => Tape bytes × Trace rest

/-- The items of a transcript. -/
def Trace.values : (steps : List Step) → Trace steps → Values (slots steps)
  | [], _ => ()
  | .recv _ :: rest, t => (t.1, Trace.values rest t.2)
  | .grind _ _ :: rest, t => (t.1, Trace.values rest t.2)
  | .draw _ :: rest, t => Trace.values rest t.2

/-- The bad set of each draw, as a function of the transcript before it. -/
def Bad : List Step → Type
  | [] => Unit
  | .recv s :: rest => s.Val → Bad rest
  | .grind _ s :: rest => s.Val → Bad rest
  | .draw bytes :: rest => Finset (Tape bytes) × (Tape bytes → Bad rest)

/-- **The interactive game of a list of steps**, with a final check of the transcript. A
nonce is a message of the prover: the interactive verifier does not read it. -/
def game : (steps : List Step) → Bad steps → (Trace steps → Bool) → Game Bool
  | [], _, check => .pure (check ())
  | .recv s :: rest, bad, check => .recv s.Val fun m => game rest (bad m) fun t => check (m, t)
  | .grind _ s :: rest, bad, check =>
      .recv s.Val fun m => game rest (bad m) fun t => check (m, t)
  | .draw bytes :: rest, bad, check =>
      .draw (Tape bytes) bad.1 fun c => game rest (bad.2 c) fun t => check (c, t)

/-- **A transcript's hash state as an interface**: it absorbs an item, it squeezes the bytes
of a challenge message, and it squeezes the 8 bytes of a proof of work as a number. -/
structure Channel (σ : Type) where
  absorb : σ → (s : Slot) → s.Val → σ
  squeeze : σ → (bytes : ℕ) → Tape bytes × σ
  work : σ → ℕ × σ

/-- **The check of a proof of work**: the squeezed 8 bytes, as a little-endian number, have
`bits` low zero bits (Jolt `25d87ba`, `jolt-transcript/src/verifier.rs:100-121`). -/
def grindAccepts (bits squeezed : ℕ) : Bool := squeezed % 2 ^ bits == 0

/-- **The replay of a proof stream's values on a transcript**: each item is absorbed, each
challenge is squeezed, and after a nonce of a proof of work the squeezed word is checked. -/
def replay {σ : Type} (ch : Channel σ) :
    (steps : List Step) → σ → Values (slots steps) → Option (Trace steps)
  | [], _, _ => some ()
  | .recv s :: rest, st, v => (replay ch rest (ch.absorb st s v.1) v.2).map fun t => (v.1, t)
  | .grind bits s :: rest, st, v =>
      if grindAccepts bits (ch.work (ch.absorb st s v.1)).1 then
        (replay ch rest (ch.work (ch.absorb st s v.1)).2 v.2).map fun t => (v.1, t)
      else none
  | .draw bytes :: rest, st, v =>
      (replay ch rest (ch.squeeze st bytes).2 v).map fun t => ((ch.squeeze st bytes).1, t)

/-- **The opening verifier on bytes**: it decodes the whole string as the stream of the
steps' items, replays it on the transcript from a first state, and applies the final check. -/
def verify {σ : Type} (ch : Channel σ) (steps : List Step) (check : Trace steps → Bool)
    (first : σ) (proof : Bytes) : Bool :=
  match (stream (slots steps)).exact proof with
  | none => false
  | some v =>
    match replay ch steps first v with
    | none => false
    | some t => check t

/-- **The verifier accepts exactly the encodings of values whose replay passes the final
check.** -/
theorem verify_iff {σ : Type} (ch : Channel σ) (steps : List Step) (check : Trace steps → Bool)
    (first : σ) (proof : Bytes) :
    verify ch steps check first proof = true ↔
      ∃ v t, proof = (stream (slots steps)).encode v ∧ replay ch steps first v = some t ∧
        check t = true := by
  unfold verify
  constructor
  · intro h
    split at h
    · contradiction
    · rename_i v hv
      split at h
      · contradiction
      · rename_i t ht
        exact ⟨v, t, (stream_exact _ _ _).mp hv, ht, h⟩
  · rintro ⟨v, t, rfl, ht, ok⟩
    rw [(stream_exact _ _ _).mpr rfl]
    simp only [ht, ok]

/-- **The items of a replayed transcript are the stream's values.** -/
theorem replay_values {σ : Type} (ch : Channel σ) :
    ∀ (steps : List Step) (st : σ) (v : Values (slots steps)) (t : Trace steps),
      replay ch steps st v = some t → Trace.values steps t = v
  | [], _, _, _, _ => rfl
  | .recv s :: rest, st, v, t, h => by
    obtain ⟨u, hu, rfl⟩ := Option.map_eq_some_iff.mp h
    exact Prod.ext rfl (replay_values ch rest _ v.2 u hu)
  | .grind bits s :: rest, st, v, t, h => by
    unfold replay at h
    split at h
    · obtain ⟨u, hu, rfl⟩ := Option.map_eq_some_iff.mp h
      exact Prod.ext rfl (replay_values ch rest _ v.2 u hu)
    · contradiction
  | .draw _ :: rest, st, v, t, h => by
    obtain ⟨u, hu, rfl⟩ := Option.map_eq_some_iff.mp h
    exact replay_values ch rest _ v u hu

/-- **`2^(64-bits)` of the `2^64` squeezed words pass a proof of work of `bits` bits.** -/
theorem grind_passes (bits : ℕ) (few : bits ≤ 64) :
    ((Finset.range (2 ^ 64)).filter fun w => grindAccepts bits w = true).card =
      2 ^ (64 - bits) := by
  have split : 2 ^ 64 = 2 ^ (64 - bits) * 2 ^ bits := by rw [← pow_add]; congr 1; omega
  have pos : 0 < 2 ^ bits := by positivity
  have image : ((Finset.range (2 ^ 64)).filter fun w => grindAccepts bits w = true) =
      (Finset.range (2 ^ (64 - bits))).image (· * 2 ^ bits) := by
    ext w
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_image, grindAccepts, beq_iff_eq]
    constructor
    · rintro ⟨small, zero⟩
      refine ⟨w / 2 ^ bits, ?_, Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero zero)⟩
      rw [split] at small
      exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at small)
    · rintro ⟨k, small, rfl⟩
      rw [split]
      exact ⟨Nat.mul_lt_mul_of_pos_right small pos, Nat.mul_mod_left _ _⟩
  rw [image, Finset.card_image_of_injective _ (fun _ _ same => Nat.eq_of_mul_eq_mul_right pos same), Finset.card_range]

/-- The bytes of the largest nonce of a proof of work of `bits` bits (Jolt
`jolt-transcript/src/pow.rs`, `max_nonce_len`). -/
def nonceWidth (bits : ℕ) : ℕ := (bits + 13) / 7

/-- The exclusive bound of that nonce: the search has 7 bits of slack (Akita
`akita-transcript/src/grinding.rs`, `GRINDING_NONCE_SLACK_BITS`; Jolt `verifier.rs:100-121`). -/
def nonceBound (bits : ℕ) : ℕ := 2 ^ (bits + 7)

theorem nonceBound_fits (bits : ℕ) : nonceBound bits ≤ 128 ^ nonceWidth bits := by
  have : (128 : ℕ) = 2 ^ 7 := by norm_num
  rw [nonceBound, nonceWidth, this, ← pow_mul]
  exact Nat.pow_le_pow_right (by norm_num) (by omega)

/-- **The nonce of a proof of work.** It shows the prover's hash work before a challenge: a
transcript state yields the challenge only with a nonce whose hash passes `grindAccepts`. -/
def grindSlot (bits : ℕ) : Slot :=
  .nonce (nonceWidth bits) (nonceBound bits) (by unfold nonceWidth; omega)
    (by unfold nonceBound; positivity) (nonceBound_fits bits)

/-- **The nonce of a fold response.** It is the counter of the honest prover's rejection
search for a response within the norm bound, of at most `2^12` attempts (Akita
`akita-params/src/transcript_grinding.rs`, `FOLD_RESPONSE_NONCE_BITS`, `FOLD_RESPONSE_ATTEMPTS`
and lines 59-69). The verifier checks that it fits 12 bits and absorbs it
(`akita-types/src/transcript_grinding/replay.rs:589-595`). No hash is checked against it. -/
def responseSlot : Slot := .nonce 2 4096 (by decide) (by decide) (by decide)

/-- **A proof of work of `bits` bits covers a challenge** drawn from `card` values with a bad
set of at most `loss` values, at 128 bits: `loss · 2^128 ≤ card · 2^bits` (Jolt
`jolt-transcript/src/grind_bits.rs:168-194`, `grind_bits_for_loss`, which takes the least such
number of bits; Akita `akita-params/src/transcript_grinding.rs`, `TRANSCRIPT_SECURITY_BITS`). -/
def GrindCovers (card loss bits : ℕ) : Prop := loss * 2 ^ 128 ≤ card * 2 ^ bits

/-- **A covered challenge: the bad density times the share of passing words is at most
`2^-128`.** This is the chance that one hash call both passes the proof of work and gives a
bad challenge, with both read as uniform (`grind_bits.rs:1-20`). -/
theorem grind_error (card loss bits : ℕ) (inhabited : 0 < card) (covers : GrindCovers card loss bits) :
    (loss : ℝ) / card * (1 / 2 ^ bits) ≤ 1 / 2 ^ 128 := by
  have cardPos : (0 : ℝ) < card := by exact_mod_cast inhabited
  have real : (loss : ℝ) * 2 ^ 128 ≤ card * 2 ^ bits := by exact_mod_cast covers
  rw [div_mul_div_comm, mul_one, div_le_div_iff₀ (by positivity) (by positivity), one_mul]
  exact real

/-- **The error of a list of ground challenges against `calls` hash calls**: each call is one
attempt at one site, and a site with `card` values, `loss` bad values and `bits` bits fails
with the product of its two shares. Entries are `(card, loss, bits)`. -/
noncomputable def groundCost (calls : ℕ) (sites : List (ℕ × ℕ × ℕ)) : ℝ :=
  calls * (sites.map fun s => (s.2.1 : ℝ) / s.1 * (1 / 2 ^ s.2.2)).sum

/-- **With every site covered the error is at most `calls · sites / 2^128`.** The term is
linear in the number of hash calls: it is a bound on the adversary's work and no constant. -/
theorem groundCost_le (calls : ℕ) (sites : List (ℕ × ℕ × ℕ))
    (covered : ∀ s ∈ sites, 0 < s.1 ∧ GrindCovers s.1 s.2.1 s.2.2) :
    groundCost calls sites ≤ calls * sites.length / 2 ^ 128 := by
  have sum : (sites.map fun s => (s.2.1 : ℝ) / s.1 * (1 / 2 ^ s.2.2)).sum ≤
      sites.length * (1 / 2 ^ 128) := by
    induction sites with
    | nil => simp
    | cons s rest ih =>
      have head := grind_error s.1 s.2.1 s.2.2 (covered s (by simp)).1 (covered s (by simp)).2
      have tail := ih fun x hx => covered x (List.mem_cons_of_mem _ hx)
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
      linarith
  have nonneg : (0 : ℝ) ≤ calls := Nat.cast_nonneg _
  calc groundCost calls sites ≤ calls * (sites.length * (1 / 2 ^ 128)) :=
        mul_le_mul_of_nonneg_left sum nonneg
    _ = calls * sites.length / 2 ^ 128 := by ring

/-- A ground challenge: the nonce of a proof of work, then the draw
(`akita-types/src/transcript_grinding/replay.rs:183-240`). -/
def ground (bits bytes : ℕ) : List Step :=
  [.grind bits (grindSlot bits), .draw bytes]

/-- **The order of one level** (`akita-verifier/src/fold/mod.rs:110-119`): the fold-response
nonce, the proof of work of the fold challenges, the fold challenges `folds`, the next
witness's items, and the stages. `folds` and `stages` are parameters. -/
def levelSteps (bits : ℕ) (folds : List Step) (witness : List Slot) (stages : List Step) :
    List Step :=
  .recv responseSlot :: .grind bits (grindSlot bits) :: (folds ++ (witness.map .recv ++ stages))

/-- **The order of the terminal** (`akita-verifier/src/fold/terminal.rs`,
`verify_terminal_suffix`): the terminal claim's steps, `e` field elements and their 32-byte
digest, the fold-response nonce and the proof of work, the fold challenges, and the response
as one payload of at most `cap` bytes. `claims` and `folds` are parameters. -/
def terminalSteps (claims : List Step) (e bits : ℕ) (folds : List Step) (cap : ℕ)
    (fits : cap < 2 ^ 32) : List Step :=
  claims ++ (.recv (.fields e) :: .recv (.bytes 32) :: .recv responseSlot ::
    .grind bits (grindSlot bits) :: (folds ++ [.recv (.bounded cap fits)]))

theorem slots_append : ∀ a b : List Step, slots (a ++ b) = slots a ++ slots b
  | [], _ => rfl
  | .recv s :: rest, b => congrArg (s :: ·) (slots_append rest b)
  | .grind _ s :: rest, b => congrArg (s :: ·) (slots_append rest b)
  | .draw _ :: rest, b => slots_append rest b

/-- **The payload cap of the terminal's stream is the response's cap and its parts' caps.** -/
theorem terminal_payloadCap (claims : List Step) (e bits : ℕ) (folds : List Step) (cap : ℕ)
    (fits : cap < 2 ^ 32) :
    payloadCap (slots (terminalSteps claims e bits folds cap fits)) =
      payloadCap (slots claims) + payloadCap (slots folds) + cap := by
  simp only [terminalSteps, slots_append, slots, payloadCap, List.map_append, List.sum_append,
    List.map_cons, List.sum_cons, List.map_nil, List.sum_nil, Slot.payloadCap, responseSlot,
    grindSlot]
  omega

/-- The label of the session, the 32 bytes of `ProtogaLattice/v1/compress/akita`
(`crates/protogalattice/src/compress/transcript.rs:56`). -/
def sessionLabel : Bytes :=
  [80, 114, 111, 116, 111, 103, 97, 76, 97, 116, 116, 105, 99, 101, 47, 118,
    49, 47, 99, 111, 109, 112, 114, 101, 115, 115, 47, 97, 107, 105, 116, 97]

/-- **The session of the opening argument**: the label, then the 4 words that the outer
transcript squeezes, 8 little-endian bytes each (`compress/transcript.rs:266-274`). -/
def sessionBytes (words : Fin 4 → Field) : Bytes := sessionLabel ++ (word.vector 4).encode words

/-- **Two sessions with one string have the same 4 words.** -/
theorem sessionBytes_injective : Function.Injective sessionBytes := by
  intro x y same
  have tail := List.append_cancel_left same
  have hx : (word.vector 4).decode ((word.vector 4).encode x) = some x :=
    ((word.vector 4).canonical _ _).mpr rfl
  have hy : (word.vector 4).decode ((word.vector 4).encode y) = some y :=
    ((word.vector 4).canonical _ _).mpr rfl
  rw [tail] at hx
  exact Option.some.inj (hx.symm.trans hy)

/-- **The first bytes that the opening's transcript absorbs** hold the session and the
instance descriptor (`AkitaRootSponge.preamble`; Akita `akita-transcript/src/proof_stream.rs`,
`new_verifier_channel` and `bind_instance`). -/
def openingPreamble (words : Fin 4 → Field) (descriptor : Bytes) : Bytes :=
  AkitaRootSponge.preamble (sessionBytes words) descriptor

/-- One group of polynomials of the statement. -/
structure Group where
  vars : ℕ
  polynomials : ℕ

/-- **One group's claims**: its commitment's 32 coefficients, its point and the claimed value
of each polynomial (`crates/protogalattice/src/compress/akita/verifier.rs:105-112`). -/
structure Claim (g : Group) where
  commitment : Fin 32 → Field
  point : Fin g.vars → Ext
  values : Fin g.polynomials → Ext

/-- **The public input of the opening verifier**: one claim for each group, in order. -/
def Statement (groups : List Group) : Type := ∀ i : Fin groups.length, Claim groups[i]

end ProtogaLattice.Exec.IVC.Lane.OpeningVerifier
