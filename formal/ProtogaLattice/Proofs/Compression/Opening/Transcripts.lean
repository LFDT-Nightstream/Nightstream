import ProtogaLattice.Proofs.Compression.Commit.Composition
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
* `Game.erase`, `Game.Codec.erase`, `Game.Codec.unerase`, `Game.callsFrom_unerase`,
  `Game.calls_cast`: a codec names no result of its game, so one codec serves two games that
  differ in their results only, with the same permutation calls.
* `sessionGame`: **the close of the outer transcript**: the draw of the 4 session words and a
  verdict that reads them.
* `twoTranscriptAccepts`, `fiat_shamir_two_transcripts`: **the verifier with two transcripts
  and the step that it needs.** The step is a hypothesis at a fixed function. Nothing
  proves it. Its outer half over a uniform permutation is `two_transcripts_uniform_le_sim`.
* `twoTranscriptAccepts_length`: **every string that it accepts is within the format bound.**
* `withinLimit`, `withinLimit_iff`, `withinLimit_of_within`: the verifier that also refuses
  a string longer than a limit, and that an honest proof with `Within` passes that check.
* `ByteSound`, `byte_composition`: **the composition at a verifier that reads bytes**: the
  bound of `final_composition` on the machines that print an accepted byte string, from the
  step for bytes and the three other statements.

Read from source: that there are two transcripts, and the session that joins them. Assumed:
the protocol of the messages outside the opening argument, which has no Rust source, and its
codec; the opening verifier's first state and its transcript, which the verdict of the outer
protocol holds.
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

namespace Game

variable {β F' : Type}

/-- **A game with its results forgotten.** -/
def erase (g : Game β) : Game Unit := g.bind fun _ => .pure ()

/-- **A codec of a game is a codec of the game with its results forgotten.** A codec names
no result: at a leaf it is `Unit`. -/
def Codec.erase : (g : Game β) → Codec F' g → Codec F' g.erase
  | pure _, _ => ()
  | recv _M next, ⟨len, enc, cods⟩ => ⟨len, enc, fun m => Codec.erase (next m) (cods m)⟩
  | draw _C _bad next, ⟨len, dec, cods⟩ => ⟨len, dec, fun c => Codec.erase (next c) (cods c)⟩

/-- **A codec of the game with its results forgotten is a codec of the game.** -/
def Codec.unerase : (g : Game β) → Codec F' g.erase → Codec F' g
  | pure _, _ => ()
  | recv _M next, ⟨len, enc, cods⟩ => ⟨len, enc, fun m => Codec.unerase (next m) (cods m)⟩
  | draw _C _bad next, ⟨len, dec, cods⟩ => ⟨len, dec, fun c => Codec.unerase (next c) (cods c)⟩

/-- **The compiled verifier makes the same permutation calls under both codecs.** -/
theorem callsFrom_unerase (r : ℕ) :
    ∀ (g : Game β) (cod : Codec F' g.erase) (p : Fin (r + 1) × Fin (r + 1)),
      (Codec.unerase g cod).callsFrom r g p = cod.callsFrom r g.erase p
  | pure _, _, _ => rfl
  | recv _M next, ⟨len, _, cods⟩, p =>
      congrArg ((Duplex.absorbCalls p.1 len).2 + ·)
        (iSup_congr fun m => callsFrom_unerase r (next m) (cods m) _)
  | draw _C _bad next, ⟨len, _, cods⟩, p =>
      congrArg ((Duplex.squeezeCalls p len).2 + ·)
        (iSup_congr fun c => callsFrom_unerase r (next c) (cods c) _)

/-- **A codec moved along an equation of games has the same permutation calls.** -/
theorem calls_cast {g g' : Game β} (same : g = g') (cod : Codec F' g) (r : ℕ) :
    calls g' (same ▸ cod) r = calls g cod r := by
  subst same
  rfl

end Game

section Two

open OpeningFinalProof OpeningVerifier OpeningStream

instance : Nonempty (Fin 4 → CompressedPrefix.Field) := ⟨fun _ => ⟨0, by decide⟩⟩

/-- **The close of the outer transcript**: the verifier draws the 4 session words and
returns a verdict that reads them. Compiled on a sponge, the draw is the squeeze of
`crates/protogalattice/src/compress/transcript.rs:266-274`. No word is bad: the game asks
nothing of the session. -/
def sessionGame (verdict : (Fin 4 → CompressedPrefix.Field) → Bool) : Game Bool :=
  .draw (Fin 4 → CompressedPrefix.Field) ∅ fun words => .pure (verdict words)

variable {q r c : ℕ}

/-- **The verifier with two transcripts accepts a byte string with a view.**

* The string decodes as a final proof of the format (`OpeningFinalProof.decode`).
* `S o` is the outer protocol at the opening proof's bytes `o`: the committed protocol of the
  messages outside the opening argument, whose close squeezes the session and returns the
  opening verifier's verdict on `o` (`sessionGame`).
* The compiled verifier of that protocol's committed game, on the function `O` in place of
  the outer permutation, reads the elements `elements p` of the decoded proof and returns the
  view with an accepting verdict.

The two transcripts share nothing but the session's words and what the opening verifier's
first state reads of the outer messages; both are in the verdict of `S o`. -/
def twoTranscriptAccepts (f : Format) {W A' : Type} (S : CompressedArgument.Bytes →
      Committed Key W A') (key : Key) (tag : Fin c → ZMod q)
    (cod : ∀ o, Codec (ZMod q) ((S o).real key))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c)
    (elements : FinalProof f → List (ZMod q)) (bytes : List UInt8) (v : W) : Prop :=
  ∃ p, decode f bytes = some p ∧
    (S (openingBytes f p)).finalResult key tag (cod (openingBytes f p)) O (elements p) =
      some (v, true)

/-- **Every string that the verifier with two transcripts accepts is the encoding of a final
proof**, so it is within the format bound. -/
theorem twoTranscriptAccepts_length (f : Format) {W A' : Type}
    (S : CompressedArgument.Bytes → Committed Key W A') (key : Key) (tag : Fin c → ZMod q)
    (cod : ∀ o, Codec (ZMod q) ((S o).real key))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c)
    (elements : FinalProof f → List (ZMod q)) (bytes : List UInt8) (v : W)
    (accepted : twoTranscriptAccepts f S key tag cod O elements bytes v) :
    (∃ p, bytes = encode f p) ∧
      bytes.length ≤
        Exec.IVC.LaneTwoSlotIVC.alignedWireBytes f.shape f.tables + 959 + maxBytes f.slots := by
  obtain ⟨p, decoded, -⟩ := accepted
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

/-- **The Fiat-Shamir step that the verifier with two transcripts needs.** It is
`fiat_shamir_bytes` at the verifier of each seed that refuses a string longer than `limit`
and otherwise accepts by `twoTranscriptAccepts`. `S` is the committed protocol of the
interactive game, with the opening argument's draws as moves; `T seed o` is the outer
protocol at the opening bytes `o`. A hypothesis at a fixed function `O`: nothing in the tree
proves it. At a row it is `OpeningInstance.Row.FiatShamir`, the hypothesis `fs` of
`OpeningInstance.Row.byte_final_composition`. Since 2026-12-30 it is no hypothesis of
`two_slot_ivc_sound`. Over a uniform outer permutation its outer half is a theorem,
`two_transcripts_uniform_le_sim`, and what is left is the proposition
`OpeningInstance.IdealRow.InnerStep`, which is not proved.

What it asserts beyond `fiat_shamir_fixed`:

* the challenges of the opening argument are those of a second fixed function (at the
  pinned verifier, Keccak-f[1600] in a duplex of rate 136), which reads the outer transcript
  only through 4 words of `ℤ_q`, so two outer transcripts with the same 4 words give the
  opening verifier the same first state unless what it reads of the outer messages differs;
* the opening's ground challenges are sound against a bounded number of calls of the second
  function and not against restorations: `fserr` has to hold
  `OpeningVerifier.groundCost` at the adversary's calls, and the profile `attack` has to
  bound those calls;
* the proof string is bytes with nonces and one payload of variable length, and no list of
  field elements of a fixed length for each message. -/
def fiat_shamir_two_transcripts (S : ∀ seed, Committed Key (V seed) (A seed))
    (key : List UInt8 → Key) (f : Format)
    (T : ∀ seed, CompressedArgument.Bytes → Committed Key (V seed) (A seed))
    (tag : List UInt8 → Fin c → ZMod q)
    (cod : ∀ seed o, Codec (ZMod q) ((T seed o).real (key seed)))
    (O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c)
    (elements : List UInt8 → FinalProof f → List (ZMod q)) (limit : ℕ)
    (Bad : ∀ seed, V seed → Prop)
    (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
      ((S seed).real (key seed)) α)
    (attack attackC : MachineProfile) (n : ℕ) (slack fserr : ℝ) : Prop :=
  fiat_shamir_bytes S key
    (fun seed => withinLimit limit
      (twoTranscriptAccepts f (T seed) (key seed) (tag seed) (cod seed) O (elements seed)))
    O Bad codes attack attackC n slack fserr

end Two

/-- **A bound on the machines that print an accepted byte string with a view in `Bad`**:
every admitted machine does so with probability at most `bound`. `final_composition` has
this conclusion at `FinalForged`, the event of the verifier of field elements on one
sponge. By itself it is a proposition and no theorem: at a relation that accepts everything
and an event that always holds it is false at every bound below 1. -/
def ByteSound (accepts : ∀ seed, List UInt8 → V seed → Prop)
    (Bad : ∀ seed, V seed → Prop) (attack : MachineProfile) (bound : ℝ) : Prop :=
  ∀ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv →
    ((evidenceChance 32 Adv (ByteForged accepts Bad) : ℚ) : ℝ) ≤ bound

section Composition

variable {q r c : ℕ} {α' Sol : Type} {S : ∀ seed, Committed Key (V seed) (A seed)}
  {key : List UInt8 → Key} {accepts : ∀ seed, List UInt8 → V seed → Prop}
  {O : PermQuery (Block (ZMod q) r c) → Block (ZMod q) r c}
  {BadV : ∀ seed, V seed → Prop} {BadA : ∀ seed, A seed → Prop}
  {codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
    ((S seed).real (key seed)) α}
  {G : ∀ seed, Game (Option (A seed))}
  {codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
    (G seed) α'}
  {rel : ∀ seed, (S seed).protocol.Relaxation} {Solves : Key → Sol → Prop}
  {E : PathExtractor S key α Sol} {δ : MachineProfile → ℕ → ℝ}
  {attack attackC attackT : MachineProfile}

/-- **The composition for a verifier that reads bytes: from the table game to the byte
verifier.** It is `final_composition` with the Fiat-Shamir step for bytes
(`fiat_shamir_bytes`) in place of `fiat_shamir_fixed`, and `ByteForged` in place of
`FinalForged`. The verifier is the relation `accepts`; nothing else is asked of it.

* `fs`, the Fiat-Shamir step of the named verifier: a hypothesis.
* `opening`, `lift`, `sound`: the opening assumption, the lift and the bound on the table
  games, as in `final_composition`. They are statements about the committed game and its
  provers and do not name the verifier.
* `hes`, `shape`, `cost`, `agree`: proved facts of the protocol.

The conclusion: every machine that `attack` admits prints a byte string that the verifier
accepts with a view in `BadV` with probability at most `finalBound`. -/
theorem byte_composition {n m tree : ℕ} {slack fserr εopen δsetup table lifterr : ℝ}
    {es : List ℝ}
    (fs : fiat_shamir_bytes S key accepts O BadV codes attack attackC n slack fserr)
    (opening : two_checkpoint_opening_assumption S key (fun _ : Unit => O) rel Solves tree
      εopen δsetup codes δ E)
    (hes : ∀ e ∈ es, 0 ≤ e) (shape : ∀ seed, (S seed).InShapeAt 1)
    (cost : ∀ seed x m, ((S seed).idealAt x m).StageCostLe es)
    (lift : explained_path_lift S key (fun _ : Unit => O) rel E G BadA codes codesT attackC
      attackT n m lifterr)
    (sound : ∀ (tape : ℕ) (prover : ∀ seed, (Fin tape → Bool) →
        Restorer (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c) (G seed) α'),
      Restorer.Prints (g := G) attackT tape codesT prover →
      (∀ (z : Fin 32 → UInt8) (t : Fin tape → Bool), (prover (List.ofFn z) t).AtMost m) →
      seedMean tape (fun z t => prob O ((prover (List.ofFn z) t).erase [])
        fun _ y => ∃ a, y.2 = some (some a) ∧ BadA (List.ofFn z) a) ≤ table)
    (agree : ∀ seed (z : (S seed).Run (key seed) α × (S seed).PathOut Sol × ℕ) y,
      Committed.PathExplained (rel seed) (key seed) z y → BadV seed y.1 → BadA seed y.2) :
    ByteSound accepts BadV attack
      (finalBound slack fserr εopen δsetup (δ attackC n) table lifterr es n) := by
  intro bits Adv admitted
  refine byteForged_le fs (fun tape prover prints atMost => ?_) Adv admitted
  have accepted := (opening es hes shape cost).accepted BadV attackC prover prints atMost
  obtain ⟨tape', lifted, printsT, atMostT, lifts⟩ := lift.2.2 tape prover prints atMost
  have explained : pathShare S key (fun _ : Unit => O) prover E (fun seed z =>
      ∃ y, Committed.PathExplained (rel seed) (key seed) z y ∧ BadV seed y.1) ≤
      explainedShare S key (fun _ : Unit => O) rel E BadA prover :=
    seedMean_mono fun z t => share_mono _ _ fun _ _ y ⟨w, path, bad⟩ =>
      ⟨w, path, agree _ _ _ path bad⟩
  have tables : tableShare G (fun _ : Unit => O) BadA lifted ≤ table :=
    (seedMean_mono fun z t => (share_const _ _ fun _ => rfl).le).trans
      (sound tape' lifted printsT atMostT)
  have := accepted.trans (add_le_add le_rfl (explained.trans lifts))
  unfold acceptedShare
  push_cast at this ⊢
  linarith

end Composition

end ProtogaLattice.Compression
