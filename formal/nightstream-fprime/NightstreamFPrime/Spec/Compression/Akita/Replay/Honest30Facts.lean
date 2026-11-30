import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Limit
import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestFacts
import NightstreamFPrime.Spec.Compression.Akita.Replay.ScriptBounds

/-! Two facts of the replay of the bytes of given wire messages of a row of `key30.aks` (Akita
revision `d50f700`, `FOLD_RESPONSE_NONCE_BITS`; ePrint 2026/1983, revision of 2026-11-23,
Lemma 10.7 and Section 9).

- `Responds30`: the response nonce of the stage of each `.foldNonce level width` operation is in
  the range of the operation (`32 ≤ width` or below `2^width`). Each script emits the width
  `responseNonceBits = 12` (`Build.foldChallenges`), so it is the condition `< 2^12` of the code.
  `Fit30.responds` (`< 2^32`) is weaker. `step_foldNonce30`: with `Fit30` and `Responds30`, the
  step of each response nonce on these bytes has no stop. `responds30_zero`: the zero nonces.
- `bounded30`, `width30` (`script_bounded`): on a script of `layout30 r zMax rice`, the bound of
  the `.bounded` operation is `zMax`, and the width of each response nonce is 12.
  `responds30_iff`: there, `Responds30` is the bound `2^12` at each response nonce.
- `payloadSize`, `payloadNeed30`, `payloadsFit30`: the count of the words of the payload of each
  `.fields` operation of the opening payload and of the commitment of the next level, from the
  shapes of `Key30.Note`. `payloads30_w26`, `payloads30_w27` (kernel computations), `payloads30`:
  the count of each `.fields` operation of a script of `layout30` is at least this count.
  `payloadOf_rows`: `payloadOf` reads a payload back from `ringWords` of `payloadRows` with this
  count of words or more. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Nonces

/-- The response nonce condition of the replay: the response nonce of the stage of each
`.foldNonce level width` operation is in the range of the operation. -/
def Responds30 (pub : Public) (respond : ℕ → ℕ) : Prop :=
  ∀ c level width, pub.ops[c]? = some (.foldNonce level width) →
    32 ≤ width ∨ respond (stageAt pub.ops.toList c) < 2 ^ width

/-- The zero response nonces have the response nonce condition. -/
theorem responds30_zero (pub : Public) : Responds30 pub fun _ => 0 :=
  fun _ _ _ _ => Or.inr (Nat.two_pow_pos _)

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ}

/-- With `Fit30` and `Responds30`, the step of each response nonce on the bytes of `bytesOf30` has
no stop, after a run with no stop before it. -/
theorem step_foldNonce30 (fit : Fit30 r pub wires work respond) (responds : Responds30 pub respond)
    {c level width : ℕ} (at_ : pub.ops[c]? = some (.foldNonce level width))
    (before : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ()) :
    (((step pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray c
      (.foldNonce level width)).run).run (stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops
        c)).1 = .ok () := by
  obtain ⟨m, found, data, -, -⟩ := stateBefore_bytesOf30 fit at_ rfl before
  exact step_foldNonce_ok _ _ _ c level width _ found data (responds c level width at_)

variable {zMax rice : ℕ}

/-- The bound of the `.bounded` operation of a script of `layout30 r zMax rice` is `zMax`. -/
theorem bounded30 (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {c : ℕ} {key : Key} {most : ℕ}
    (at_ : pub.ops[c]? = some (.bounded key most)) : most = zMax := by
  rw [layout] at scripted
  have member : Op.bounded key most ∈ pub.ops.toList := by
    rw [← Array.getElem?_toList] at at_
    exact List.mem_of_getElem? at_
  exact script_bounded scripted _ member

/-- The width of each response nonce of a script of `layout30 r zMax rice` is
`responseNonceBits = 12`. -/
theorem width30 (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {c level width : ℕ}
    (at_ : pub.ops[c]? = some (.foldNonce level width)) : width = responseNonceBits := by
  rw [layout] at scripted
  have member : Op.foldNonce level width ∈ pub.ops.toList := by
    rw [← Array.getElem?_toList] at at_
    exact List.mem_of_getElem? at_
  exact script_bounded scripted _ member

omit [Field E] [Algebra Zq E] [Degree2 E] in
/-- On a script of `layout30`, the response nonce condition is the bound `2^12` of the code at each
response nonce. -/
theorem responds30_iff (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) :
    Responds30 pub respond ↔ ∀ c level width, pub.ops[c]? = some (.foldNonce level width) →
      respond (stageAt pub.ops.toList c) < 2 ^ responseNonceBits := by
  constructor
  · intro responds c level width at_
    have narrow := width30 layout scripted at_
    rcases responds c level width at_ with wide | below
    · rw [narrow] at wide
      exact absurd wide (by decide)
    · rwa [narrow] at below
  · intro below c level width at_
    exact Or.inr (by rw [width30 layout scripted at_]; exact below c level width at_)

end Nonces

section Payloads

/-- The count of the words that `payloadOf` reads for a payload of `n` elements of `R_{q,d}` with
the compression maps `chain`: `d·n`, or the image of the second map. -/
def payloadSize (d n : ℕ) : Option ChainShape → ℕ
  | none => d * n
  | some c => c.secondDegree * c.secondRank

/-- `payloadOf` reads a payload back from the canonical words of `payloadRows` with `payloadSize`
words or more. -/
theorem payloadOf_rows {d n count : ℕ} [NeZero d] (chain : Option ChainShape)
    (p : Payload d n chain) (fits : payloadSize d n chain ≤ count) :
    payloadOf chain d n
      (ringWords (payloadRows chain d n p).1 (payloadRows chain d n p).2 count) = p := by
  cases chain with
  | none => exact payloadOf_none p fits
  | some c =>
      have := c.secondPositive
      exact payloadOf_some c p fits

/-- The count of the words of the payload of the reading operation `.fields key _` of a row of
`key30.aks`: the opening payload of the claim of the level `ℓ` for `opening_payload`, the
commitment of the level `ℓ + 1` for `next_witness`, with the shapes of `Key30.Note`, and 0 for
another key. -/
def payloadNeed30 (r : Key30.Row) (key : Key) : ℕ :=
  match key.level, key.site with
  | 0, "opening_payload" =>
      payloadSize (Key30.root r).openDegree (1 * (Key30.root r).openRank) (Key30.root r).chain
  | 1, "opening_payload" =>
      payloadSize (Key30.level₁ r).openDegree (1 * (Key30.level₁ r).openRank)
        (Key30.level₁ r).chain
  | 2, "opening_payload" =>
      payloadSize (Key30.level₂ r).opening.openDegree (1 * (Key30.level₂ r).opening.openRank)
        (Key30.level₂ r).opening.chain
  | 3, "opening_payload" =>
      payloadSize (Key30.level₃ r).opening.openDegree (1 * (Key30.level₃ r).opening.openRank)
        (Key30.level₃ r).opening.chain
  | 4, "opening_payload" =>
      payloadSize Key30.level₄.opening.openDegree (1 * Key30.level₄.opening.openRank)
        Key30.level₄.opening.chain
  | 5, "opening_payload" =>
      payloadSize Key30.level₅.opening.openDegree (1 * Key30.level₅.opening.openRank)
        Key30.level₅.opening.chain
  | 6, "opening_payload" =>
      payloadSize Key30.level₆.opening.openDegree (1 * Key30.level₆.opening.openRank)
        Key30.level₆.opening.chain
  | 0, "next_witness" =>
      payloadSize ((Key30.level₁ r).shape 1).outerDegree
        (((Key30.level₁ r).shape 1).slices * ((Key30.level₁ r).shape 1).outerRank)
        ((Key30.level₁ r).shape 1).chain
  | 1, "next_witness" =>
      payloadSize (Key30.level₂ r).shape.outerDegree
        ((Key30.level₂ r).shape.slices * (Key30.level₂ r).shape.outerRank)
        (Key30.level₂ r).shape.chain
  | 2, "next_witness" =>
      payloadSize (Key30.level₃ r).shape.outerDegree
        ((Key30.level₃ r).shape.slices * (Key30.level₃ r).shape.outerRank)
        (Key30.level₃ r).shape.chain
  | 3, "next_witness" =>
      payloadSize Key30.level₄.shape.outerDegree
        (Key30.level₄.shape.slices * Key30.level₄.shape.outerRank) Key30.level₄.shape.chain
  | 4, "next_witness" =>
      payloadSize Key30.level₅.shape.outerDegree
        (Key30.level₅.shape.slices * Key30.level₅.shape.outerRank) Key30.level₅.shape.chain
  | 5, "next_witness" =>
      payloadSize Key30.level₆.shape.outerDegree
        (Key30.level₆.shape.slices * Key30.level₆.shape.outerRank) Key30.level₆.shape.chain
  | _, _ => 0

/-- The check of the payload sizes on the skeleton of `layout30 r`: each `.fields key count`
operation has `payloadNeed30 r key` words or more. -/
def payloadsFit30 (r : Key30.Row) : Bool :=
  (sk30 r).all fun x =>
    match x.1 with
    | .fields key count => decide (payloadNeed30 r key ≤ count)
    | _ => true

theorem payloads30_w26 : payloadsFit30 Key30.w26 = true := by decide +kernel

theorem payloads30_w27 : payloadsFit30 Key30.w27 = true := by decide +kernel

variable {r : Key30.Row}

/-- Each `.fields key count` operation of a script of `layout30` has `payloadNeed30 r key` words or
more. -/
theorem payloads30 (member : r ∈ Key30.rows) {pub : Public}
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) {c : ℕ} {key : Key}
    {count : ℕ} (at_ : pub.ops[c]? = some (.fields key count)) : payloadNeed30 r key ≤ count := by
  have checked : payloadsFit30 r = true := by
    simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
    rcases member with rfl | rfl
    · exact payloads30_w26
    · exact payloads30_w27
  have listed : (Op.fields key count, c) ∈ sk30 r := by
    have found : (sk30 r)[c]? = some (Op.fields key count, c) := by
      rw [List.getElem?_zipIdx, ← erased, List.getElem?_map, Array.getElem?_toList, at_]
      simp [Op.erase]
    exact List.mem_of_getElem? found
  have fits := List.all_eq_true.mp checked _ listed
  exact of_decide_eq_true fits

end Payloads

end NightstreamFPrime.Spec.Compression.Akita.Replay
