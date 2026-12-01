import NightstreamFPrime.Export.BoundedDepth.FinalKey30Join
import NightstreamFPrime.Spec.Compression.Akita.Replay.Commit30

/-! The seed link of the joined bounds of the final verifier over
`crates/ns-compress/artifacts/key30.aks` (`SPEC.md` Algorithm 10; Akita revision `d50f700`,
`akita-types/src/proof/setup.rs`; ePrint 2026/1983, revision of 2026-11-23, Section 4.3 with (36),
Lemma 9.1 and Theorem 10.46 with (210); `SECURITY_MODEL.md`, `[KECCAK]`; `Replay/Seed30.lean` has
`verifyProof_seed30`).

- `setupRows30_congr`: the Lean commitment rows read a public input only through
  `Public.setupFor`. `pubOf30_withSetup`: the public input of a transcript keeps the setup of the
  base public input.
- `final_verify_seed`: the byte verifier of the joined experiments at the page streams of the seed
  is `verifyProof`, which reads the seed.
- `final_verify_check`: the same from the one check `keyCheck30` of the verification key
  (`Replay/Commit30.lean`).
- `final_event_seed`: the event of the joined bounds of `FinalKey30Paged.lean` at the page streams
  of the seed is the event that the checks before the batching root pass, with the expansion of the
  seed as the setup array, and `verifyProof` accepts.

These statements have no probability. The streams of one seed are fixed words: a bound for one seed
needs the assumption that its streams are uniform (`[KECCAK]`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public Blocks30 Registered30
  layout30 pubOf30 Fq)

open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open NightstreamFPrime.Export.BoundedDepth.FinalAkita
open FinalCommon (laidSetup)

attribute [local instance low] Classical.propDecidable

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

variable {r : Key30.Row}

/-- The Lean commitment rows read the public input only through `Public.setupFor`. -/
theorem setupRows30_congr {pub pub' : Public}
    (same : ∀ count, pub.setupFor count = pub'.setupFor count) :
    Replay.setupRows30 r pub = Replay.setupRows30 r pub' := by
  have one : Replay.setup30 r pub 1 = Replay.setup30 r pub' 1 := by
    unfold Replay.setup30
    rw [same]
  have flat : Replay.flat30 pub = Replay.flat30 pub' := by
    unfold Replay.flat30
    rw [same]
  unfold Replay.setupRows30
  rw [one, flat]

/-- The public input of a transcript for the setup of a flat vector is the setup of this vector for
the public input of the transcript. -/
theorem pubOf30_withSetup {N : ℕ} {Reply : Type} {total : ℕ} (base : Public) (flat : Fin N → Zq)
    (session : Prefix (Key30.Wire r K) Reply total → ByteArray) (s : ℕ)
    (point : Prefix (Key30.Wire r K) Reply total) :
    pubOf30 r (base.withSetup r flat) session s point =
      (pubOf30 r base session s point).withSetup r flat := by
  have rows : Replay.setupRows30 r (base.withVector flat) =
      Replay.setupRows30 r ((pubOf30 r base session s point).withVector flat) :=
    setupRows30_congr fun _ => rfl
  unfold Replay.Public.withSetup Replay.Public.registered
  rw [← rows]
  generalize Replay.setupRows30 r (base.withVector flat) = words
  rfl

section Verify

variable {L B C S D : ℕ} (member : r ∈ Key30.rows) (base : Public) {zMax rice : ℕ}
  (layout : base.layout = layout30 r zMax rice) {wide : Array Fq}
  (found : Replay.Setup.expand base.seed (2 ^ Key30.setupVars) = some wide)
  (registered : Registered30 r base.sealed) (size : base.setupRows.size = 32)
  (canonical : ∀ a ∈ base.setupRows, a.word.toNat < fieldModulus) {Reply : Type} {total : ℕ}
  (session : Prefix (Key30.Wire r K) Reply total → ByteArray) (s : ℕ)
  (point : Prefix (Key30.Wire r K) Reply total)
  (fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
  (hash : Replay.Sponge.Str D → Replay.Bytes 32) (proof : ByteArray)

include member layout found registered size canonical in
/-- The byte verifier of the joined experiments at the page streams of the seed is the byte verifier
`verifyProof`, which reads the seed (`Replay.verifyProof_seed30`). -/
theorem final_verify_seed :
    Replay.verifyOpen ((pubOf30 r (base.withSetup r (Replay.seedFlat30 base.seed)) session s
        point).withOracles fs hash) proof =
      Replay.verifyProof ((pubOf30 r base session s point).withOracles fs hash) proof := by
  rw [pubOf30_withSetup]
  refine Replay.verifyProof_seed30 member (pubOf30 r base session s point) layout found ?_ size
    canonical fs hash proof
  unfold Registered30 at registered ⊢
  exact registered

omit found registered size canonical in
include member layout in
/-- `final_verify_seed` for a verification key that passes the check `keyCheck30`. -/
theorem final_verify_check (check : Replay.keyCheck30 base.seed base.setupRows = true) :
    Replay.verifyOpen ((pubOf30 r (base.withSetup r (Replay.seedFlat30 base.seed)) session s
        point).withOracles fs hash) proof =
      Replay.verifyProof ((pubOf30 r base session s point).withOracles fs hash) proof := by
  obtain ⟨⟨wide, found⟩, registered, size, canonical⟩ :=
    (Replay.keyCheck30_iff member base).mp check
  exact final_verify_seed member base layout found registered size canonical session s point fs
    hash proof

end Verify

section Event

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode} (setup : FinalVerifier.Setup mode logicalWidth publicFits)
  (packageWidths : Fin 2 → ℕ) (step : AppState → AppWitness → AppState)
  (control : AppState → AppWitness → Fin 2) (shape : Claims logicalWidth publicFits)
  (member : r ∈ Key30.rows) {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (blocks : Blocks30 r Coord) {total L B C S D : ℕ}
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total → (g : Fin 2) →
    ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)

local notation "S₀" => laidSetup setup shape

local notation "O" pub:max =>
  joinOpening shape member pub blocks commitments (finalRoot (laidSetup setup shape) shape + 586)

local notation "Ran" pub:max point:max =>
  Compose.Ran (compose (laidSetup setup shape) packageWidths step control shape Extract.Page.read
      head (Opening.bound setup (O pub))) (FinalVerifier.Setup.verifier S₀ shape)
    (Key30.Tower.commit (Opening.tower (O pub))) (Key30.Tower.value (Opening.tower (O pub)))
    (Key30.Tower.place (Opening.tower (O pub))) point

/-- The event of the joined bounds `key30_final_bytes_paged_real` and
`key30_final_interleaved_paged` at the SHAKE256 page streams of the seed, for the fixed base public
input `base`: the checks before the batching root pass and `verifyOpen` accepts exactly when the
checks pass with the expansion `wide` of the seed as the setup array and `verifyProof`, which reads
the seed, accepts. The hypotheses are those of `Replay.verifyProof_seed30`. -/
theorem final_event_seed (base : Public) {zMax rice : ℕ}
    (layout : base.layout = layout30 r zMax rice) {wide : Array Fq}
    (found : Replay.Setup.expand base.seed (2 ^ Key30.setupVars) = some wide)
    (registered : Registered30 r base.sealed) (size : base.setupRows.size = 32)
    (canonical : ∀ a ∈ base.setupRows, a.word.toNat < fieldModulus)
    (session : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total → ByteArray)
    (point₀ point : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) total)
    (fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
    (hash : Replay.Sponge.Str D → Replay.Bytes 32) (proof : ByteArray) :
    (Ran (Replay.Public.withSetup base r (Replay.seedFlat30 base.seed)) point₀ ∧
        Replay.verifyOpen ((pubOf30 r (base.withSetup r (Replay.seedFlat30 base.seed)) session
          (finalRoot S₀ shape) point).withOracles fs hash) proof = .verdict .accept) ↔
      (Ran (Replay.Public.withArray base wide) point₀ ∧
        Replay.verifyProof ((pubOf30 r base session (finalRoot S₀ shape) point).withOracles fs hash)
          proof = .verdict .accept) := by
  rw [final_verify_seed member base layout found registered size canonical,
    Replay.withSetup_seed30 member base found registered size canonical]

end Event

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
