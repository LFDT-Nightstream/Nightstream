import ProtogaLattice.Proofs.Compression.Commit.FinalVerifier
import ProtogaLattice.Proofs.Compression.Opening.FinalProof
import ProtogaLattice.Proofs.Compression.Opening.Verifier

/-!
# The Fiat-Shamir step of a verifier with two transcripts

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 6.

`fiat_shamir_fixed` is about the verifier that reads a list of field elements and draws every
challenge, those of the opening argument included, on one duplex sponge. The Rust verifier
of kinds 15 to 17 does not do that. It draws the challenges outside the opening argument on
a Poseidon2 transcript, squeezes 4 words from it, and hands them to the opening verifier as
its session; the opening verifier draws its own challenges on a Keccak transcript that
starts from the session (`crates/protogalattice/src/compress/transcript.rs:34-36` and
`266-274`; `compress/verifier.rs:116-138` and `142-188`; Akita `d50f700`,
`akita-transcript/src/lib.rs:52-53`).

* `ByteForged`, `fiat_shamir_bytes`: **the Fiat-Shamir step for a verifier that reads
  bytes**, with the relation of acceptance a parameter.
* `fiat_shamir_bytes_one`, `fiat_shamir_bytes_false`: it holds at the error 1 where the class
  holds a family, and it is false at a factor below 1 and at a negative error.
* `byteForged_le`: **it turns a bound on the committed game into a bound on the machine**, as
  `fiat_shamir_fixed` does in `final_composition`.
* `elementAccepts`, `byteForged_elements`, `fiat_shamir_fixed_iff_bytes`: `fiat_shamir_fixed` is that step at the
  verifier of field elements on one sponge.
* `twoTranscriptAccepts`, `fiat_shamir_two_transcripts`: **the step that the verifier with
  two transcripts needs.** A hypothesis. Nothing proves it.
* `twoTranscriptAccepts_length`: **every string that it accepts is within the format bound.**
* `withinLimit`, `withinLimit_iff`, `withinLimit_of_within`: the verifier that also refuses
  a string longer than a limit, and that an honest proof with `Within` passes that check.
* `byte_composition`: the conclusion of the composition at a verifier that reads bytes. It is
  stated and not proved.

Read from source: that there are two transcripts, and the session that joins them. Assumed:
the outer verifier of the direct close (`outer`), which has no Rust source; the first state
of the opening's transcript after the public input (`start`); the transcript (`ch`).
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Protocols.IVC
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageAdvance
  ProtogaLattice.Exec.IVC.Lane

variable {Key : Type} {V A : List UInt8 → Type} {α T F : Type}

/-- **A machine's output is a byte string that a verifier accepts with a view in `Bad`.**
The output is the bits of the string. `accepts seed bytes v` says that the verifier of the
seed accepts `bytes` and reads the view `v` from it. -/
def ByteForged (accepts : ∀ seed, List UInt8 → V seed → Prop) (Bad : ∀ seed, V seed → Prop)
    (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ bytes : List UInt8, output = seedBits bytes ∧ ∃ v, accepts seed bytes v ∧ Bad seed v

/-- **The Fiat-Shamir step of a committed game for a verifier that reads bytes, for bounded
machines over a sampled seed.** It is `fiat_shamir_fixed` with the verifier a parameter: the
relation `accepts` in place of the compiled verifier of the whole committed game on one
sponge, and an oracle `ans` of any type in place of the one permutation.

For every machine `Adv` that `attack` admits, some family of state-restoration provers of
the committed games that one machine within `attackC` prints at `codes`, each with at most
`n` restorations, has the following. The probability that the machine prints a byte string
that the verifier accepts with a view in `Bad` is at most `slack` times the mean probability
that the committed game accepts the family with a view in `Bad`, plus `fserr`.

It is an assumption about the named verifier, and it is as strong as the relation is weak: at
a relation that accepts everything it says that the committed game is as easy to win as
printing a string. -/
def fiat_shamir_bytes (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (accepts : ∀ seed, List UInt8 → V seed → Prop) (ans : T → F)
    (Bad : ∀ seed, V seed → Prop)
    (codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α)
    (attack attackC : MachineProfile) (n : ℕ) (slack fserr : ℝ) : Prop :=
  1 ≤ slack ∧ 0 ≤ fserr ∧ ∀ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv →
    ∃ (tape : ℕ) (prover : CommittedProvers T F S key α tape),
      Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes prover ∧
      (∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n) ∧
      ((evidenceChance 32 Adv (ByteForged accepts Bad) : ℚ) : ℝ) ≤
        slack * acceptedShare S key (fun _ : Unit => ans) prover Bad + fserr

/-- **The step for bytes holds at the error 1** where one machine within `attackC` prints a
family with at most `n` restorations, at every factor that is at least 1. So it is not
contradictory, and at that error it says nothing. -/
theorem fiat_shamir_bytes_one {S : ∀ seed, Committed Key (V seed) (A seed)}
    {key : List UInt8 → Key} {accepts : ∀ seed, List UInt8 → V seed → Prop} {ans : T → F}
    {Bad : ∀ seed, V seed → Prop}
    {codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α}
    {attack attackC : MachineProfile} {n tape : ℕ} (prover : CommittedProvers T F S key α tape)
    (prints : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes
      prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n)
    {slack : ℝ} (hslack : 1 ≤ slack) :
    fiat_shamir_bytes S key accepts ans Bad codes attack attackC n slack 1 :=
  ⟨hslack, zero_le_one, fun _ Adv _ => ⟨tape, prover, prints, atMost,
    (show ((evidenceChance 32 Adv (ByteForged accepts Bad) : ℚ) : ℝ) ≤ 1 by
      exact_mod_cast evidenceChance_le_one 32 Adv _).trans
      (le_add_of_nonneg_left (mul_nonneg (zero_le_one.trans hslack)
        ((seedMean_const tape 0).ge.trans (seedMean_mono fun _ _ => share_nonneg _ _ _))))⟩⟩

/-- **The step for bytes is false at a factor below 1 and at a negative error.** -/
theorem fiat_shamir_bytes_false {S : ∀ seed, Committed Key (V seed) (A seed)}
    {key : List UInt8 → Key} {accepts : ∀ seed, List UInt8 → V seed → Prop} {ans : T → F}
    {Bad : ∀ seed, V seed → Prop}
    {codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α}
    {attack attackC : MachineProfile} {n : ℕ} {slack fserr : ℝ} (off : slack < 1 ∨ fserr < 0) :
    ¬ fiat_shamir_bytes S key accepts ans Bad codes attack attackC n slack fserr :=
  fun holds => off.elim (fun below => absurd holds.1 (not_le.mpr below))
    fun negative => absurd holds.2.1 (not_le.mpr negative)

/-- **The step for bytes gives the bound on the machine from a bound on the committed
game.** This is the one place where `final_composition` uses `fiat_shamir_fixed`: with the
step for bytes in its place, the same bound on `acceptedShare` bounds the verifier that
reads bytes. -/
theorem byteForged_le {S : ∀ seed, Committed Key (V seed) (A seed)}
    {key : List UInt8 → Key} {accepts : ∀ seed, List UInt8 → V seed → Prop} {ans : T → F}
    {Bad : ∀ seed, V seed → Prop}
    {codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α}
    {attack attackC : MachineProfile} {n : ℕ} {slack fserr inner : ℝ}
    (fs : fiat_shamir_bytes S key accepts ans Bad codes attack attackC n slack fserr)
    (game : ∀ (tape : ℕ) (prover : CommittedProvers T F S key α tape),
      Restorer.Prints (g := fun seed => (S seed).real (key seed)) attackC tape codes prover →
      (∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost n) →
      acceptedShare S key (fun _ : Unit => ans) prover Bad ≤ inner)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (ByteForged accepts Bad) : ℚ) : ℝ) ≤ slack * inner + fserr := by
  obtain ⟨tape, prover, prints, atMost, forged⟩ := fs.2.2 bits Adv admitted
  exact forged.trans (add_le_add (mul_le_mul_of_nonneg_left (game tape prover prints atMost)
    (zero_le_one.trans fs.1)) le_rfl)

section Elements

variable {q r c : ℕ}

/-- **The verifier of field elements on one sponge, as a relation on bytes**: the string is
the 8-byte words of a list of field elements that the compiled verifier of the committed
game reads as a transcript whose opening argument accepts. -/
def elementAccepts (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (tag : List UInt8 → Fin c → ZMod q)
    (cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed)))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c)
    (seed : List UInt8) (bytes : List UInt8) (v : V seed) : Prop :=
  ∃ proof : List (Fin q), bytes = Exec.Duplex.bytesOfElems proof ∧
    (S seed).finalResult (key seed) (tag seed) (cod seed) O
      (proof.map fun x => ((x : ℕ) : ZMod q)) = some (v, true)

theorem byteForged_elements (S : ∀ seed, Committed Key (V seed) (A seed))
    (key : List UInt8 → Key) (tag : List UInt8 → Fin c → ZMod q)
    (cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed)))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c) (Bad : ∀ seed, V seed → Prop) :
    ByteForged (elementAccepts S key tag cod O) Bad = FinalForged S key tag cod O Bad := by
  funext seed output
  apply propext
  constructor
  · rintro ⟨bytes, printed, v, ⟨proof, rfl, result⟩, bad⟩
    exact ⟨proof, printed, v, result, bad⟩
  · rintro ⟨proof, printed, v, result, bad⟩
    exact ⟨_, printed, v, ⟨proof, rfl, result⟩, bad⟩

/-- **`fiat_shamir_fixed` is the step for bytes at the verifier of field elements on one
sponge.** -/
theorem fiat_shamir_fixed_iff_bytes (S : ∀ seed, Committed Key (V seed) (A seed))
    (key : List UInt8 → Key) (tag : List UInt8 → Fin c → ZMod q)
    (cod : ∀ seed, Codec (ZMod q) ((S seed).real (key seed)))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c) (Bad : ∀ seed, V seed → Prop)
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
      ((S seed).real (key seed)) α)
    (attack attackC : MachineProfile) (n : ℕ) (slack fserr : ℝ) :
    fiat_shamir_fixed S key tag cod O Bad codes attack attackC n slack fserr ↔
      fiat_shamir_bytes S key (elementAccepts S key tag cod O) O Bad codes attack attackC n
        slack fserr := by
  unfold fiat_shamir_fixed fiat_shamir_bytes
  rw [byteForged_elements]

end Elements

section Two

open OpeningFinalProof OpeningVerifier OpeningStream

/-- **The verifier with two transcripts accepts a byte string with a view.**

* The string decodes as a final proof of the format (`OpeningFinalProof.decode`).
* The outer verifier reads the view and 4 session words from the decoded proof. It is the
  parameter `outer`: the verifier of the messages outside the opening argument, with its
  challenges drawn on the outer transcript (at v1, Poseidon2) and the 4 words squeezed from
  it (`compress/transcript.rs:266-274`).
* The opening verifier accepts the opening proof's bytes, on its own transcript, from the
  state `start` after the session's bytes, the instance descriptor and the view's public
  input (`OpeningVerifier.verify`, `OpeningVerifier.openingPreamble`).

The two transcripts share nothing but the session's 4 words and what the opening verifier
absorbs of the view. -/
def twoTranscriptAccepts (f : Format) {W σ : Type}
    (outer : FinalProof f → Option (W × (Fin 4 → CompressedPrefix.Field)))
    (ch : Channel σ) (steps : List Step) (check : W → Trace steps → Bool)
    (descriptor : CompressedArgument.Bytes) (start : CompressedArgument.Bytes → W → σ)
    (bytes : List UInt8) (v : W) : Prop :=
  ∃ p words, decode f bytes = some p ∧ outer p = some (v, words) ∧
    verify ch steps (check v) (start (openingPreamble words descriptor) v)
      (openingBytes f p) = true

/-- **The Fiat-Shamir step that the verifier with two transcripts needs.** It is
`fiat_shamir_bytes` at `twoTranscriptAccepts` of each seed. A hypothesis: nothing in the tree
proves it, and the compile theorem `Committed.final_uniform_le_sim` does not give it over
uniform functions either, because that theorem compiles the whole committed game on one
sponge.

What it asserts beyond `fiat_shamir_fixed`:

* the challenges of the opening argument are those of a second fixed function (at the
  pinned verifier, Keccak-f[1600] in a duplex of rate 136), which reads the outer transcript
  only through 4 words of `ℤ_q`, so two outer transcripts with the same 4 words give the
  opening verifier the same first state unless the view's public input differs;
* the opening's ground challenges are sound against a bounded number of calls of the second
  function and not against restorations: `fserr` has to hold
  `OpeningVerifier.groundCost` at the adversary's calls, and the profile `attack` has to
  bound those calls;
* the proof string is bytes with nonces and one payload of variable length, and no list of
  field elements of a fixed length for each message. -/
def fiat_shamir_two_transcripts (S : ∀ seed, Committed Key (V seed) (A seed))
    (key : List UInt8 → Key) (f : List UInt8 → Format) {σ : List UInt8 → Type}
    (outer : ∀ seed, FinalProof (f seed) → Option (V seed × (Fin 4 → CompressedPrefix.Field)))
    (ch : ∀ seed, Channel (σ seed)) (steps : List UInt8 → List Step)
    (check : ∀ seed, V seed → Trace (steps seed) → Bool)
    (descriptor : List UInt8 → CompressedArgument.Bytes)
    (start : ∀ seed, CompressedArgument.Bytes → V seed → σ seed)
    (ans : T → F) (Bad : ∀ seed, V seed → Prop)
    (codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α)
    (attack attackC : MachineProfile) (n : ℕ) (slack fserr : ℝ) : Prop :=
  fiat_shamir_bytes S key
    (fun seed => twoTranscriptAccepts (f seed) (outer seed) (ch seed) (steps seed) (check seed)
      (descriptor seed) (start seed))
    ans Bad codes attack attackC n slack fserr

/-- **Every string that the verifier with two transcripts accepts is the encoding of a final
proof**, so it is within the format bound. -/
theorem twoTranscriptAccepts_length (f : Format) {W σ : Type}
    (outer : FinalProof f → Option (W × (Fin 4 → CompressedPrefix.Field)))
    (ch : Channel σ) (steps : List Step) (check : W → Trace steps → Bool)
    (descriptor : CompressedArgument.Bytes) (start : CompressedArgument.Bytes → W → σ)
    (bytes : List UInt8) (v : W)
    (accepted : twoTranscriptAccepts f outer ch steps check descriptor start bytes v) :
    (∃ p, bytes = encode f p) ∧
      bytes.length ≤ Exec.IVC.LaneTwoSlotIVC.alignedWireBytes f.shape f.tables + 959 + maxBytes f.slots := by
  obtain ⟨p, words, decoded, -, -⟩ := accepted
  have same := (decode_iff f bytes p).mp decoded
  exact ⟨⟨p, same⟩, same ▸ length_encode_le f p⟩

/-- **A verifier that also refuses a string longer than a limit.** No Rust source has this
check: the pinned verifier bounds each payload and each nonce and no total. -/
def withinLimit {W : Type} (limit : ℕ) (accepts : List UInt8 → W → Prop) (bytes : List UInt8)
    (v : W) : Prop :=
  bytes.length ≤ limit ∧ accepts bytes v

/-- **With the check, every accepted string is within the limit, and the verifier accepts
exactly the strings within the limit that it accepted before.** So a limit below the format
bound costs no soundness; it costs the acceptance of the honest proofs beyond it, and none
if the honest proofs have `OpeningFinalProof.Within`. -/
theorem withinLimit_iff {W : Type} (limit : ℕ) (accepts : List UInt8 → W → Prop)
    (bytes : List UInt8) (v : W) :
    withinLimit limit accepts bytes v ↔ bytes.length ≤ limit ∧ accepts bytes v :=
  Iff.rfl

/-- **An honest proof with `Within` passes the check of the limit.** -/
theorem withinLimit_of_within (f : Format) {W : Type} (limit : ℕ)
    (accepts : List UInt8 → W → Prop) (p : FinalProof f) (v : W)
    (covers : Exec.IVC.LaneTwoSlotIVC.alignedWireBytes f.shape f.tables + 959 + fixedBytes f.slots ≤ limit)
    (within : Within f limit p) (accepted : accepts (encode f p) v) :
    withinLimit limit accepts (encode f p) v :=
  ⟨within_limit f limit p covers within, accepted⟩

end Two

/-- **The conclusion of the composition at a verifier that reads bytes**: every admitted
machine prints an accepted byte string with a view in `Bad` with probability at most `bound`.
Stated and not proved. `final_composition` has this conclusion at `FinalForged`, the event of
the verifier of field elements on one sponge. -/
def byte_composition (accepts : ∀ seed, List UInt8 → V seed → Prop)
    (Bad : ∀ seed, V seed → Prop) (attack : MachineProfile) (bound : ℝ) : Prop :=
  ∀ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv →
    ((evidenceChance 32 Adv (ByteForged accepts Bad) : ℚ) : ℝ) ≤ bound

end ProtogaLattice.Compression
