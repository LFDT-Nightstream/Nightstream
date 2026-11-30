import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Reads

/-! The payloads of the claims of the trace levels of a row of `key30.aks` on a transcript whose
wire messages give the bytes of the replay (Akita revision `d50f700`; ePrint 2026/1983, revision
of 2026-11-23, Figure 4, steps 3 and 5, and Section 10.3).

- `Tier.TraceLinked.payload`: the link `Tier.TraceLinked` from a level to a next level with
  evaluation trace gives the payload of the claim of the next level at its fold stage `a`: the
  commitment of the message `b` after the fold challenge of the level, for each `a` and `b` equal
  to these stages. The stages are equations, so no rewrite of the stages of the level is
  necessary.
- `reads30_tracePayloads`: on a transcript that `Key30.Tower.accepts` accepts, whose wire messages
  up to 492 are those of the bytes, the payload and the opening payload of the claim of the levels
  4 to 6 are those of `note30`, when the run has no stop before `limitAt 492` (the link
  `Tier.TraceLinked` with the stages of `starts30_of`, and the read-backs of the stages 237, 320,
  399, 319, 398 and 492). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

section Trace

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {S : Shape} {O : OpeningShape S} {fold : Descriptor} {S' : Shape} {O' : OpeningShape S'}
  {fold' : Descriptor} {Ring Stmt Brk Brk' Wire Coord Slot Result' Source' : Type} [Zero Ring]
  {total : ℕ} [Fintype Slot] [Fintype Coord] [DecidableEq Coord] {m : ℕ}

/-- The link `Tier.TraceLinked` gives the payload of the claim of the next level `N` at its fold
stage `a`: the commitment `commit` of the message `b` after the fold challenge of the level
`T`. -/
theorem Tier.TraceLinked.payload
    {T : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E × E)) Table}
    {N : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source'}
    {quarter : 4 * m = S'.innerDegree} {commit : Wire → S'.Payload}
    {point : Prefix Wire (Option Coord → Slot) total}
    (linked : T.TraceLinked N quarter commit point) {a b : ℕ} (started : N.start = a)
    (next : T.start + 1 = b) : (N.claim (point.wire a)).payload = commit (point.wire b) := by
  obtain ⟨-, -, block, position, pack, θ, v, openPayload, -, -, -, -, claimed⟩ := linked
  subst started next
  rw [claimed]
  rfl

end Trace

end NightstreamFPrime.Spec.Compression.Akita.Extract

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix)

open Replayer

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {r : Key30.Row} (member : r ∈ Key30.rows)
  {pub : Public} {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops) {wires : ℕ → Key30.Wire r E}
  {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs tLast eLast

include member layout scripted fit

/-- On a transcript that `Key30.Tower.accepts` accepts, whose wire messages up to 492 are those
of the bytes, the payload and the opening payload of the claim of the levels 4 to 6 are those of
`note30`, when the run has no stop before `limitAt 492`: the payload is the commitment of the
message after the fold challenge of the level before (the link `Tier.TraceLinked`, and the
read-backs of the stages 237, 320 and 399), and the opening payload is the one of the fold stage
of the level. -/
theorem reads30_tracePayloads
    (accepts : (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pub) Extract.Page.read point)
    (wired : ∀ j ≤ 492, point.wire j = wires j) (ran : ranTo 492) :
    (wires 319).data.claim₄.payload = (noteOf).claim₄.payload ∧
      (wires 319).data.claim₄.openPayload = (noteOf).claim₄.openPayload ∧
      (wires 398).data.claim₅.payload = (noteOf).claim₅.payload ∧
      (wires 398).data.claim₅.openPayload = (noteOf).claim₅.openPayload ∧
      (wires 492).data.claim₆.payload = (noteOf).claim₆.payload ∧
      (wires 492).data.claim₆.openPayload = (noteOf).claim₆.openPayload := by
  obtain ⟨-, -, -, -, -, traced₄, traced₅, traced₆, -⟩ := accepts
  obtain ⟨-, -, -, start₃, start₄, start₅, start₆, -⟩ := starts30_of
    (tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586)
    (tower30_shared member pub)
  have payload₄ : (point.wire 319).data.claim₄.payload = (point.wire 237).data.commit₄ :=
    traced₄.payload start₄ (congrArg (· + 1) start₃)
  have payload₅ : (point.wire 398).data.claim₅.payload = (point.wire 320).data.commit₅ :=
    traced₅.payload start₅ (congrArg (· + 1) start₄)
  have payload₆ : (point.wire 492).data.claim₆.payload = (point.wire 399).data.commit₆ :=
    traced₆.payload start₆ (congrArg (· + 1) start₅)
  rw [wired 319 (by omega), wired 237 (by omega)] at payload₄
  rw [wired 398 (by omega), wired 320 (by omega)] at payload₅
  rw [wired 492 (by omega), wired 399 (by omega)] at payload₆
  exact ⟨payload₄.trans (commit30₄_back member layout scripted fit tLast eLast
      (ranTo_mono pub _ _ (by omega) ran)).symm,
    (openPayload30₄_back member layout scripted fit tLast eLast
      (ranTo_mono pub _ _ (by omega) ran)).symm,
    payload₅.trans (commit30₅_back member layout scripted fit tLast eLast
      (ranTo_mono pub _ _ (by omega) ran)).symm,
    (openPayload30₅_back member layout scripted fit tLast eLast
      (ranTo_mono pub _ _ (by omega) ran)).symm,
    payload₆.trans (commit30₆_back member layout scripted fit tLast eLast
      (ranTo_mono pub _ _ (by omega) ran)).symm,
    (openPayload30₆_back member layout scripted fit tLast eLast ran).symm⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
