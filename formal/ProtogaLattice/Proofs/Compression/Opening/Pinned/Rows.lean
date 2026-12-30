import ProtogaLattice.Proofs.Compression.Opening.Pinned.OneBlock
import ProtogaLattice.Proofs.Compression.Opening.Pinned.TwoTables
import ProtogaLattice.Proofs.Compression.Opening.Pinned.OneAccumulator
import ProtogaLattice.Proofs.Compression.Opening.Pinned.Runs
import ProtogaLattice.Proofs.Compression.Opening.Keccak
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseAlignedOutput

/-!
# The three pinned opening rows as values of `OpeningInstance.Row`

Decision records: `paper/decisions/DR-052-two-slot-ivc-sound.md`, section 8, and
`paper/decisions/DR-053-opening-argument-objects.md`, section 10.

The generated modules `OneBlock`, `TwoTables` and `OneAccumulator` hold the steps, the
grinding sites, the two commitment profiles and Akita's three size numbers of the rows that
the planner wrote for the three aligned maps. Here they are checked and put into the row of
the final verifier.

Values: `steps`, `sites`, `bits`, `covered`, `first`, `main`, `slotsFit`, `nonResidue` (2:
the opening field is `F_q[u]/(u^2 - 2)`, Akita `TwoNr`), and from the map `kinds`, `shape`
and `tables`. The header is `PGL`, a kind and a version, and those two bytes are parameters:
no source fixes them for the direct close. Interfaces still (`Interfaces`): `Key`, `key`,
the tables and the commit maps, `bad`, `check`, `State`, `channel`, `descriptor`, `start`,
`tag`, `codec`, `elements`.

* `Checked`, `oneBlock_checked`, `twoTables_checked`, `oneAccumulator_checked`: **the three
  size sums of each row are Akita's**, the listed items are those of the steps (the list is
  what `formal/scripts/opening_stream_check.lean` decodes with), the plan's bits are those of
  the steps, every site is
  covered at 128 bits, the steps start with an item and no three challenges are in a row.
* `PinnedRow`, `pinned`, `PinnedRow.maxBytes_eq`, `pinned_sizes`: the row of a map, and its
  format bound: 77,704, 77,704 and 77,479 bytes.
* `pinned_grinds`, `pinned_draws`: 559, 559 and 543 proofs of work; 561, 561 and 545
  challenges.
* `pinned_headers`: **each profile's header is the 215 bytes of the measured commitment.**
* `pinnedFormat`, `pinned_length_le`: **no final proof of a pinned row is longer than
  82,724, 82,740 and 82,211 bytes.** The three exceed 80,000: the format admits longer
  proofs than the limit, and the limit is a check of the verifier (`withinLimit`).
* `KeccakInterfaces`, `KeccakInterfaces.interfaces`, `KeccakInterfaces.row_channel`: the
  interfaces at the Keccak transcript of `OpeningKeccak`, with the public strings between
  the items as the interface `between` in place of the state, the channel and the first
  state.
* `Interfaces`, `Interfaces.row`, `Interfaces.row_grinds`, `Interfaces.row_runs`: the row of
  the final verifier at a choice of the interfaces, and the hypotheses `grinds` and `runs`
  of `two_slot_ivc_sound_within` at it.
-/

namespace ProtogaLattice.Exec.IVC.Lane.OpeningPinned

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane.OpeningStream
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

instance (card loss bits : ℕ) : Decidable (GrindCovers card loss bits) := Nat.decLe _ _

/-- **The facts of a row that a computation checks.** -/
structure Checked (steps : List Step) (items : List Slot) (sites : List (ℕ × ℕ × ℕ))
    (fixed payload nonce : ℕ) : Prop where
  items : slots steps = items
  bits : sites.map (fun site => site.2.2) = grindBits steps
  covered : ∀ site ∈ sites, 0 < site.1 ∧ GrindCovers site.1 site.2.1 site.2.2
  fixed : fixedBytes (slots steps) = fixed
  payload : payloadCap (slots steps) = payload
  nonce : nonceCap (slots steps) = nonce
  starts : startsWithItem steps = true
  runs : runsWithin 2 steps 0 = true

theorem oneBlock_checked :
    Checked OneBlock.steps OneBlock.items OneBlock.sites OneBlock.fixed OneBlock.payload
      OneBlock.nonce :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel⟩

theorem twoTables_checked :
    Checked TwoTables.steps TwoTables.items TwoTables.sites TwoTables.fixed TwoTables.payload
      TwoTables.nonce :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel⟩

theorem oneAccumulator_checked :
    Checked OneAccumulator.steps OneAccumulator.items OneAccumulator.sites OneAccumulator.fixed
      OneAccumulator.payload OneAccumulator.nonce :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel⟩

/-- **A pinned row**: its steps, its sites, its two profiles, its three sizes and their check. -/
structure PinnedRow where
  steps : List Step
  items : List Slot
  sites : List (ℕ × ℕ × ℕ)
  first : OpeningFinalProof.GroupProfile
  main : OpeningFinalProof.GroupProfile
  fixed : ℕ
  payload : ℕ
  nonce : ℕ
  checked : Checked steps items sites fixed payload nonce
  short : fixed + payload + nonce ≤ 77704

/-- **The pinned row of each aligned map.** -/
def pinned : AlignedMap → PinnedRow
  | .oneBlock => ⟨OneBlock.steps, OneBlock.items, OneBlock.sites, OneBlock.first, OneBlock.main, OneBlock.fixed,
      OneBlock.payload, OneBlock.nonce, oneBlock_checked, by decide⟩
  | .twoTables => ⟨TwoTables.steps, TwoTables.items, TwoTables.sites, TwoTables.first, TwoTables.main,
      TwoTables.fixed, TwoTables.payload, TwoTables.nonce, twoTables_checked, by decide⟩
  | .oneAccumulator => ⟨OneAccumulator.steps, OneAccumulator.items, OneAccumulator.sites, OneAccumulator.first,
      OneAccumulator.main, OneAccumulator.fixed, OneAccumulator.payload, OneAccumulator.nonce,
      oneAccumulator_checked, by decide⟩

namespace PinnedRow

variable (T : PinnedRow)

/-- **The format bound of a pinned row is its three sizes.** -/
theorem maxBytes_eq : maxBytes (slots T.steps) = T.fixed + T.payload + T.nonce := by
  rw [maxBytes_split, T.checked.fixed, T.checked.payload, T.checked.nonce]

theorem slotsFit : maxBytes (slots T.steps) < Params.v1Modulus := by
  have := T.short
  have : (77704 : ℕ) < Params.v1Modulus := by decide
  rw [T.maxBytes_eq]
  omega

end PinnedRow

/-- **The sizes of the three rows**: the fixed bytes, the payload's cap and the nonces'
largest sizes, and their sums 77,704, 77,704 and 77,479. -/
theorem pinned_sizes :
    ((pinned .oneBlock).fixed = 51988 ∧ (pinned .oneBlock).payload = 24576 ∧
        (pinned .oneBlock).nonce = 1140 ∧ maxBytes (slots (pinned .oneBlock).steps) = 77704) ∧
      ((pinned .twoTables).fixed = 51988 ∧ (pinned .twoTables).payload = 24576 ∧
        (pinned .twoTables).nonce = 1140 ∧ maxBytes (slots (pinned .twoTables).steps) = 77704) ∧
      ((pinned .oneAccumulator).fixed = 51796 ∧ (pinned .oneAccumulator).payload = 24576 ∧
        (pinned .oneAccumulator).nonce = 1107 ∧
        maxBytes (slots (pinned .oneAccumulator).steps) = 77479) :=
  ⟨⟨rfl, rfl, rfl, (pinned .oneBlock).maxBytes_eq⟩, ⟨rfl, rfl, rfl, (pinned .twoTables).maxBytes_eq⟩,
    ⟨rfl, rfl, rfl, (pinned .oneAccumulator).maxBytes_eq⟩⟩

/-- **The proofs of work of the three rows**: 559, 559 and 543. -/
theorem pinned_grinds :
    (grindBits (pinned .oneBlock).steps).length = 559 ∧
      (grindBits (pinned .twoTables).steps).length = 559 ∧
      (grindBits (pinned .oneAccumulator).steps).length = 543 :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- **The challenges of the three rows**: 561, 561 and 545. -/
theorem pinned_draws :
    drawCount (pinned .oneBlock).steps = 561 ∧ drawCount (pinned .twoTables).steps = 561 ∧
      drawCount (pinned .oneAccumulator).steps = 545 :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- **The header of each profile (`OpeningFinalProof.GroupProfile.header`) is the 215 bytes
before the coefficients of the measured proof's commitment**, on the three maps. The first
commitment of the map with two tables holds 2 polynomials. -/
theorem pinned_headers :
    (OneBlock.first.header = OneBlock.firstHeader ∧ OneBlock.main.header = OneBlock.mainHeader) ∧
      (TwoTables.first.header = TwoTables.firstHeader ∧
        TwoTables.main.header = TwoTables.mainHeader) ∧
      (OneAccumulator.first.header = OneAccumulator.firstHeader ∧
        OneAccumulator.main.header = OneAccumulator.mainHeader) :=
  ⟨⟨by decide +kernel, by decide +kernel⟩, ⟨by decide +kernel, by decide +kernel⟩,
    ⟨by decide +kernel, by decide +kernel⟩⟩

open OpeningFinalProof in
/-- **The format of the final proof at the pinned row of a map**, with a header of `PGL`, a
kind and a version. The non-residue of the opening field is 2. -/
def pinnedFormat (μ : AlignedMap) (kind version : UInt8) : Format :=
  ⟨[80, 71, 76, kind, version], rfl, μ.most, by cases μ <;> decide, solvedPointsShape μ.most,
    μ.committed, (pinned μ).first, (pinned μ).main, slots (pinned μ).steps, (pinned μ).slotsFit, 2⟩

open OpeningFinalProof in
/-- **No final proof of a pinned row is longer than 82,724, 82,740 and 82,211 bytes** on the
three maps: the bytes outside the opening argument, 959, and the row's format bound. -/
theorem pinned_length_le (μ : AlignedMap) (kind version : UInt8)
    (p : FinalProof (pinnedFormat μ kind version)) :
    (μ = .oneBlock → (encode _ p).length ≤ 82724) ∧
      (μ = .twoTables → (encode _ p).length ≤ 82740) ∧
      (μ = .oneAccumulator → (encode _ p).length ≤ 82211) := by
  obtain ⟨-, oneBlock, twoTables, oneAccumulator⟩ := AlignedMap.bytes_eq μ 0
  obtain ⟨⟨-, -, -, first⟩, ⟨-, -, -, second⟩, ⟨-, -, -, third⟩⟩ := pinned_sizes
  have bound := length_encode_le _ p
  change _ ≤ μ.bytes μ.most + 959 + maxBytes (slots (pinned μ).steps) at bound
  refine ⟨?_, ?_, ?_⟩
  · rintro rfl
    rw [oneBlock, first] at bound
    exact bound.trans (by decide)
  · rintro rfl
    rw [twoTables, second] at bound
    exact bound.trans (by decide)
  · rintro rfl
    rw [oneAccumulator, third] at bound
    exact bound.trans (by decide)

end ProtogaLattice.Exec.IVC.Lane.OpeningPinned

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Exec.IVC.Lane

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}

namespace OpeningInstance

open OpeningVerifier OpeningFinalProof OpeningStream OpeningPinned

/-- **What a pinned row leaves open**: the fields of `Row` that neither the planner's
schedule nor Akita's verifier on it fixes. Each is described at `Row`. -/
structure Interfaces (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop) (μ : AlignedMap)
    (kind version : UInt8) where
  Key : Type
  key : Key
  Table₁ : Type
  Table₂ : Type
  table₁ : ∀ seed, Option (S seed).First → Table₁
  table₂ : ∀ seed, Option (S seed).Main → Table₂
  commit₁ : Key → Table₁ → Com
  commit₂ : Key → Table₂ → Com
  bad : ∀ seed, Key → Com → Com → (A seed).FineView → Bad (pinned μ).steps
  check : ∀ seed, Key → Com → Com → (A seed).FineView → Trace (pinned μ).steps → Bool
  State : Type
  channel : Channel State
  descriptor : List UInt8 → CompressedArgument.Bytes
  start : ∀ seed, CompressedArgument.Bytes → Key → Com → Com → (A seed).FineView → State
  tag : List UInt8 → Fin cp → ZMod q
  codec : ∀ seed, Codec (ZMod q)
    (sessionShape A sized (commitFirst A table₁ commit₁) (commitMain A table₂ commit₂) key seed)
  elements : List UInt8 → FinalProof (pinnedFormat μ kind version) → List (ZMod q)

/-- **What a pinned row leaves open once its transcript is Keccak**
(`OpeningKeccak.boundChannel`): the interfaces of `Interfaces` with the state, the channel
and the first state replaced by `between`, the public strings that the opening verifier
absorbs after each prefix of the transcript, as a function of the statement. -/
structure KeccakInterfaces (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop) (μ : AlignedMap)
    (kind version : UInt8) where
  Key : Type
  key : Key
  Table₁ : Type
  Table₂ : Type
  table₁ : ∀ seed, Option (S seed).First → Table₁
  table₂ : ∀ seed, Option (S seed).Main → Table₂
  commit₁ : Key → Table₁ → Com
  commit₂ : Key → Table₂ → Com
  bad : ∀ seed, Key → Com → Com → (A seed).FineView → Bad (pinned μ).steps
  check : ∀ seed, Key → Com → Com → (A seed).FineView → Trace (pinned μ).steps → Bool
  descriptor : List UInt8 → CompressedArgument.Bytes
  between : ∀ seed, Key → Com → Com → (A seed).FineView →
    List OpeningKeccak.Event → List CompressedArgument.Bytes
  tag : List UInt8 → Fin cp → ZMod q
  codec : ∀ seed, Codec (ZMod q)
    (sessionShape A sized (commitFirst A table₁ commit₁) (commitMain A table₂ commit₂) key seed)
  elements : List UInt8 → FinalProof (pinnedFormat μ kind version) → List (ZMod q)

/-- **The interfaces of a pinned row at the Keccak transcript.** -/
def KeccakInterfaces.interfaces {A : ∀ seed, (S seed).Argued} {sized : Shown → Prop}
    {μ : AlignedMap} {kind version : UInt8} (I : KeccakInterfaces A sized μ kind version) :
    Interfaces A sized μ kind version where
  Key := I.Key
  key := I.key
  Table₁ := I.Table₁
  Table₂ := I.Table₂
  table₁ := I.table₁
  table₂ := I.table₂
  commit₁ := I.commit₁
  commit₂ := I.commit₂
  bad := I.bad
  check := I.check
  State := OpeningKeccak.Bound
  channel := OpeningKeccak.boundChannel
  descriptor := I.descriptor
  start := fun seed preamble k c₁ c₂ v => OpeningKeccak.boundStart (I.between seed k c₁ c₂ v) preamble
  tag := I.tag
  codec := I.codec
  elements := I.elements

namespace Interfaces

variable {A : ∀ seed, (S seed).Argued} {sized : Shown → Prop} {μ : AlignedMap}
  {kind version : UInt8} (I : Interfaces A sized μ kind version)

/-- **The row of the final verifier at the pinned row of a map** and a choice of the
interfaces. -/
def row : Row A sized where
  Key := I.Key
  key := I.key
  Table₁ := I.Table₁
  Table₂ := I.Table₂
  table₁ := I.table₁
  table₂ := I.table₂
  commit₁ := I.commit₁
  commit₂ := I.commit₂
  steps := (pinned μ).steps
  bad := I.bad
  check := I.check
  State := I.State
  channel := I.channel
  descriptor := I.descriptor
  start := I.start
  sites := (pinned μ).sites
  bits := (pinned μ).checked.bits
  covered := (pinned μ).checked.covered
  header := [80, 71, 76, kind, version]
  headerSize := rfl
  kinds := μ.most
  kindsFit := by cases μ <;> decide
  shape := solvedPointsShape μ.most
  tables := μ.committed
  first := (pinned μ).first
  main := (pinned μ).main
  slotsFit := (pinned μ).slotsFit
  nonResidue := 2
  tag := I.tag
  codec := I.codec
  elements := I.elements

theorem row_format : I.row.format = pinnedFormat μ kind version := rfl

/-- **The hypothesis `grinds` of `two_slot_ivc_sound_within` at a pinned row.** -/
theorem row_grinds : (grindBits I.row.steps).length ≤ 2 ^ 26 := by
  have counts := pinned_grinds
  show (grindBits (pinned μ).steps).length ≤ 2 ^ 26
  cases μ <;> omega

/-- **The hypothesis `runs` of `two_slot_ivc_sound_within` at a pinned row**, with
`draws + 3` for 72: the committed game of a seed has runs of at most `draws + 3` draws where
the outer game fits `draws` and some pair of tables exists. -/
theorem row_runs {ε : ℝ} {draws : ℕ} (seed : List UInt8) (fits : (A seed).Fits ε draws)
    (tables : (S seed).First × (S seed).Main) :
    RunsLe (draws + 3) ((I.row.protocol seed).real (fixedKey I.row.key seed)) 0 := by
  have within : ∀ k, runsWithin 2 (pinned μ).steps k = true →
      runsWithin (draws + 3) (pinned μ).steps k = true := fun k =>
    runsWithin_mono (by omega) _ k
  exact I.row.runsLe_items seed fits tables (pinned μ).checked.starts
    (within 0 (pinned μ).checked.runs)

end Interfaces

/-- **The row of the final verifier at a pinned row runs the Keccak transcript.** -/
theorem KeccakInterfaces.row_channel {A : ∀ seed, (S seed).Argued} {sized : Shown → Prop}
    {μ : AlignedMap} {kind version : UInt8} (I : KeccakInterfaces A sized μ kind version) :
    I.interfaces.row.channel = OpeningKeccak.boundChannel ∧
      I.interfaces.row.steps = (pinned μ).steps :=
  ⟨rfl, rfl⟩

end OpeningInstance

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
