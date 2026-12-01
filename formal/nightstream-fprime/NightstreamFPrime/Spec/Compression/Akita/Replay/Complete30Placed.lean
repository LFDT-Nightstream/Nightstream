import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30
import NightstreamFPrime.Spec.Compression.Akita.Replay.CompletePlaced

/-! Each proof that the byte verifier accepts for a row of `key30.aks` has the hypotheses of the
byte-level completeness theorem `verifyOpen_accept_of_tower30` (Akita revision `d50f700`; ePrint
2026/1983, revision of 2026-11-23, Section 9 with (136); `verifyProof_accepts30` with
`placed_of_replay`).

- `verifyOpen_placed30`: a proof that `verifyOpen` accepts is `encodeProof` of the placed messages
  of data with `Encode.DataFit`, and the bytes have `Pools`, `Payload30`, `Digests30` and a
  transcript of `tower30` with `Presents30` that `Key30.Tower.accepts` accepts.
- `verifyOpen_accept_iff_placed30`: so `verifyOpen` accepts a proof exactly when the public input
  has its checked shape and its script, and the proof is `encodeProof` of placed data with the
  hypotheses of `verifyOpen_accept_of_tower30`.
- `placedAccepts30_iff`: for data with `Encode.DataFit`, these hypotheses hold exactly when
  `verifyOpen` accepts the bytes of the placed messages of the data. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {member : r ∈ Key30.rows}
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- The hypotheses of `verifyOpen_accept_of_tower30` for the data `data`, after the shape of the
public input: `Encode.DataFit`, `Pools`, `Payload30`, and last blocks of the terminal with
`Digests30` and a transcript with `Presents30` that `Key30.Tower.accepts` accepts, each for the
bytes `encodeProof` of the placed messages of `data`. -/
def PlacedAccepts30 (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {Coord : Type} [Fintype Coord] [DecidableEq Coord] (total : ℕ) {r : Key30.Row}
    (member : r ∈ Key30.rows) (pub : Public) (block : (Key30.root r).Block → Coord)
    (block₁ : (Key30.level₁ r).Block → Coord)
    (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
    (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
    (block₄ : Fin Key30.level₄.shape.blocks → Coord)
    (block₅ : Fin Key30.level₅.shape.blocks → Coord)
    (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
    (data : List Data) : Prop :=
  Encode.DataFit pub.ops data ∧
    Pools pub (encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray)
      (Encode.place pub.ops.toList 0 data).toArray ∧
    Payload30 pub (encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray)
      (Encode.place pub.ops.toList 0 data).toArray ∧
    ∃ (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
      (point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total),
      Digests30 pub (encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray)
        (Encode.place pub.ops.toList 0 data).toArray tLast eLast ∧
      Presents30 member pub (encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray)
        (Encode.place pub.ops.toList 0 data).toArray tLast eLast block block₁ block₂ block₃
        block₄ block₅ block₆ blockL point ∧
      (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
        586).accepts (tower30_shared member pub) Extract.Page.read point

/-- Each proof that `verifyOpen` accepts for a row of `key30.aks` is `encodeProof` of the placed
messages of data that have the hypotheses of `verifyOpen_accept_of_tower30`
(`PlacedAccepts30`): the data are the data of the decoded messages. `registered` is the premise
of Akita Lemma 9.1 that `presents30_accepts` needs. The other hypotheses are those of
`verifyProof_accepts30`. -/
theorem verifyOpen_placed30 {zMax rice : ℕ} {pub : Public} {proof : ByteArray}
    (layout : pub.layout = layout30 r zMax rice) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3) (registered : Registered30 r pub)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (slots : 28 ≤ Fintype.card Coord) (inside : 587 ≤ total)
    (accepted : verifyOpen pub proof = .verdict .accept) :
    pub.shaped = true ∧ script pub.layout pub.plan = .ok pub.ops ∧
      ∃ data : List Data,
        proof = encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray ∧
        PlacedAccepts30 E total member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL
          data := by
  obtain ⟨shaped, accepted'⟩ := (verifyOpen_accept_iff pub proof).mp accepted
  obtain ⟨scripted, ends, -⟩ := verifyProof_script30 member layout accepted'
  obtain ⟨messages, decoded, tLast, eLast, point, last, presents, accepts⟩ :=
    verifyProof_accepts30 (E := E) (member := member) pub proof layout accepted' terminalSetup
      expanded points values registered injective injective₁ injective₂ injective₃ injective₄
      injective₅ injective₆ injectiveL slots inside
  obtain ⟨fit, back, -⟩ := placed_of_replay decoded
    (replay_of_decoded pub proof scripted ends terminalSetup accepted' decoded).2
  refine ⟨shaped, scripted, messages.toList.map Message.data, ?_, fit, ?_⟩
  · rw [back, encode_of_decode_zero decoded]
  · rw [back, encode_of_decode_zero decoded]
    exact ⟨pools_of_accept scripted ends terminalSetup accepted' decoded,
      payload30_guard member layout accepted' terminalSetup decoded, tLast, eLast, point,
      last.digests, presents, accepts⟩

/-- The byte verifier for a row of `key30.aks` accepts a proof exactly when the public input has
its checked shape and its script and the proof is `encodeProof` of the placed messages of data
with the hypotheses of `verifyOpen_accept_of_tower30` (`PlacedAccepts30`). The direction "←" is
`verifyOpen_accept_of_tower30`; the direction "→" is `verifyOpen_placed30`, which needs
`registered` and the hypotheses of `verifyProof_accepts30`. -/
theorem verifyOpen_accept_iff_placed30 {zMax rice : ℕ} {pub : Public} {proof : ByteArray}
    (layout : pub.layout = layout30 r zMax rice) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3) (registered : Registered30 r pub)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (slots : 28 ≤ Fintype.card Coord) (inside : 587 ≤ total) :
    verifyOpen pub proof = .verdict .accept ↔
      pub.shaped = true ∧ script pub.layout pub.plan = .ok pub.ops ∧
        ∃ data : List Data,
          proof = encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray ∧
          PlacedAccepts30 E total member pub block block₁ block₂ block₃ block₄ block₅ block₆
            blockL data := by
  constructor
  · exact verifyOpen_placed30 layout terminalSetup expanded points values registered injective
      injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL slots inside
  · rintro ⟨shaped, scripted, data, rfl, fit, pools, payload, tLast, eLast, point, digests,
      presents, accepts⟩
    exact verifyOpen_accept_of_tower30 tLast eLast layout shaped scripted terminalSetup expanded
      points values fit pools payload digests presents accepts

/-- For data with `Encode.DataFit`, the hypotheses `PlacedAccepts30` of
`verifyOpen_accept_of_tower30` hold exactly when `verifyOpen` accepts the bytes `encodeProof` of
the placed messages of the data. So a hypothesis that gives `Presents30` and
`Key30.Tower.accepts` on the bytes of given data is the acceptance of these bytes. -/
theorem placedAccepts30_iff {zMax rice : ℕ} {pub : Public}
    (layout : pub.layout = layout30 r zMax rice) (shaped : pub.shaped = true)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3) (registered : Registered30 r pub)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (slots : 28 ≤ Fintype.card Coord) (inside : 587 ≤ total) {data : List Data}
    (fit : Encode.DataFit pub.ops data) :
    PlacedAccepts30 E total member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL
        data ↔
      verifyOpen pub (encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray) =
        .verdict .accept := by
  constructor
  · rintro ⟨fit, pools, payload, tLast, eLast, point, digests, presents, accepts⟩
    exact verifyOpen_accept_of_tower30 tLast eLast layout shaped scripted terminalSetup expanded
      points values fit pools payload digests presents accepts
  · intro accepted
    obtain ⟨-, -, data', same, placed⟩ := verifyOpen_placed30 (E := E) (member := member) layout
      terminalSetup expanded points values registered injective injective₁ injective₂ injective₃
      injective₄ injective₅ injective₆ injectiveL slots inside accepted
    have decoded := decode_encode_place fit
    rw [same, decode_encode_place placed.1] at decoded
    have arrays := congrArg Prod.fst (Except.ok.inj decoded)
    have lists : Encode.place pub.ops.toList 0 data' = Encode.place pub.ops.toList 0 data := by
      simpa using congrArg Array.toList arrays
    have equal := congrArg (List.map Message.data) lists
    rw [Encode.place_data _ _ _ placed.1, Encode.place_data _ _ _ fit] at equal
    rw [← equal]
    exact placed

end NightstreamFPrime.Spec.Compression.Akita.Replay
