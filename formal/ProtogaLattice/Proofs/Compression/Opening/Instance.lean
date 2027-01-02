import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArgued
import ProtogaLattice.Proofs.Compression.Opening.Transcripts

/-!
# The parameters of the final verifier from the opening verifier's objects

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 8.

`Argued.directCloseFinalVerify` takes `commit₁`, `commit₂`, `argue`, `key`, `tag` and `cod`.
Here each is a definition of the exact type, built from the objects of this directory, or
the reason why it is none.

| Parameter | Here | What is still a parameter |
|---|---|---|
| `Com₁`, `Com₂` | `Com`, the 32 coefficients of a commitment under a profile | nothing |
| `key` | `fixedKey`, one key for every seed | the key's type |
| `commit₁`, `commit₂` | `commitFirst`, `commitMain` | the commit map and the map from a message to its table |
| `argue` | `argueGame`, the game of a list of steps | the steps, the bad sets and the final check |
| `tag` | none | the outer transcript's tag: no Rust source for the direct close |
| `cod` | none: `encode_not_words` | see below |

`cod` cannot be the byte format. The final verifier reads `bytesOfElems` of a list of field
elements, a string of whole 8-byte words. The encoding of a final proof is such a string
only when its opening proof's length is 4 modulo 8 (`encode_not_words`), and the opening
proof's length varies with its nonces and its payload. Besides, a codec of the committed
game draws every challenge of `argue` on the outer sponge, and the pinned opening verifier
draws them on its own transcript (`Transcripts.lean`).

* `Com`, `fixedKey`, `commitFirst`, `commitMain`, `argueGame`: the definitions.
* `openingProtocol`, `openingFinalVerify`: the committed protocol and the final verifier at
  them, the tag and the codec being parameters.
* `length_bytesOfElems`, `encode_not_words`: **the byte format is no string of field
  elements.**
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Exec.IVC.Lane

namespace OpeningInstance

/-- **A commitment**: the 32 coefficients that follow the profile's 215 bytes
(`OpeningFinalProof.GroupProfile.encode`). -/
abbrev Com : Type := Fin 32 → CompressedPrefix.Field

instance : Nonempty Com := ⟨fun _ => ⟨0, by decide⟩⟩

/-- **One key for every seed.** Akita's setup seed is a constant
(`akita-types/src/proof/setup.rs:220-226`, `sample_akita_setup_seed`), so the public matrices
do not depend on the seed of the instance. -/
def fixedKey {Key : Type} (k : Key) : List UInt8 → Key := fun _ => k

theorem length_bytesOfElems {q : ℕ} (xs : List (Fin q)) :
    (Exec.Duplex.bytesOfElems xs).length = 8 * xs.length := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    rw [Exec.Duplex.bytesOfElems, List.flatMap_cons, List.length_append, length_wordBytes,
      List.length_cons]
    rw [Exec.Duplex.bytesOfElems] at ih
    omega

/-- **The encoding of a final proof is a string of 8-byte words only when its opening
proof's length is 4 modulo 8.** So the final verifier of `Argued.directCloseFinalVerify`,
which reads `bytesOfElems` of a list of field elements, reads no final proof whose opening
proof has another length. -/
theorem encode_not_words {q : ℕ} (f : OpeningFinalProof.Format) (p : OpeningFinalProof.FinalProof f)
    (xs : List (Fin q)) (same : OpeningFinalProof.encode f p = Exec.Duplex.bytesOfElems xs) :
    (OpeningFinalProof.openingBytes f p).length % 8 = 4 := by
  have len := congrArg List.length same
  rw [OpeningFinalProof.length_encode, length_bytesOfElems, alignedWireBytes] at len
  omega

end OpeningInstance

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}

namespace OpeningInstance

variable {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}
  (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop) {Key Tab₁ Tab₂ : Type}

/-- **`commit₁`**: the commit map of the key on the first message's table. The commit map is
a parameter: it is in the prover's crates, which were not read. The first argument names
the family of arguments and fixes the family of setups. -/
def commitFirst (_ : ∀ seed, (S seed).Argued) (table : ∀ seed, Option (S seed).First → Tab₁) (commit : Key → Tab₁ → Com) :
    ∀ seed, Key → Option (S seed).First → Com :=
  fun seed k m => commit k (table seed m)

/-- **`commit₂`**: the commit map of the key on the main message's table. -/
def commitMain (_ : ∀ seed, (S seed).Argued) (table : ∀ seed, Option (S seed).Main → Tab₂) (commit : Key → Tab₂ → Com) :
    ∀ seed, Key → Option (S seed).Main → Com :=
  fun seed k m => commit k (table seed m)

/-- **`argue`**: the interactive game of the opening verifier's steps
(`OpeningVerifier.game`), with the bad sets and the final check as functions of the key, the
two commitments and the view. -/
def argueGame (steps : List OpeningVerifier.Step)
    (bad : ∀ seed, Key → Com → Com → (A seed).FineView → OpeningVerifier.Bad steps)
    (check : ∀ seed, Key → Com → Com → (A seed).FineView → OpeningVerifier.Trace steps → Bool) :
    ∀ seed, Key → Com → Com → (A seed).FineView → Game Bool :=
  fun seed k c₁ c₂ v => OpeningVerifier.game steps (bad seed k c₁ c₂ v) (check seed k c₁ c₂ v)

variable (table₁ : ∀ seed, Option (S seed).First → Tab₁) (commit₁ : Key → Tab₁ → Com)
  (table₂ : ∀ seed, Option (S seed).Main → Tab₂) (commit₂ : Key → Tab₂ → Com)
  (steps : List OpeningVerifier.Step)
  (bad : ∀ seed, Key → Com → Com → (A seed).FineView → OpeningVerifier.Bad steps)
  (check : ∀ seed, Key → Com → Com → (A seed).FineView → OpeningVerifier.Trace steps → Bool)

/-- **The committed protocol of each seed at these parameters.** -/
noncomputable abbrev openingProtocol (seed : List UInt8) :
    Committed Key (A seed).FineView ((R seed).CoinTranscript (Ds seed) E) :=
  Argued.finalProtocol A sized (commitFirst A table₁ commit₁) (commitMain A table₂ commit₂)
    (argueGame A steps bad check) seed

/-- **The final verifier at these parameters**, with the tag and the codec still parameters:
it is `Argued.directCloseFinalVerify`, which reads a list of field elements. -/
noncomputable abbrev openingFinalVerify (k : Key) (tag : List UInt8 → Fin cp → ZMod q)
    (cod : ∀ seed, Codec (ZMod q)
      ((openingProtocol A sized table₁ commit₁ table₂ commit₂ steps bad check seed).real
        (fixedKey k seed)))
    (seed : List UInt8) (stmt : Claim (R seed).types Unit) (proof : List (ZMod q)) : Bool :=
  Argued.directCloseFinalVerify A sized (commitFirst A table₁ commit₁) (commitMain A table₂ commit₂)
    (argueGame A steps bad check) (fixedKey k) tag cod seed stmt proof

end OpeningInstance

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
