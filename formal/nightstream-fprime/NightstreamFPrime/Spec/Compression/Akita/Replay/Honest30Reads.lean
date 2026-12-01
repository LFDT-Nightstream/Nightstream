import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Back
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Readings
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Sent

/-! The readings of `Reads30` up to a stage, on a transcript whose wire messages give the bytes of
the replay (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 5.4 with
(72), Figure 4 and Section 10.3).

- `Reads30Upto k note`: the fields of `Reads30` whose wire message is at a stage up to `k`.
  `Reads30Upto.reads`: at the stage 587 it is `Reads30`. `Reads30.upto`: `Reads30` gives it for
  each `k`.
- `limitAt_le_length`, `limitAt_mono`, `ranTo_mono`: a run with no stop before `limitAt k` has
  no stop before `limitAt j` for `j ≤ k`.
- `segments_of_split`, `rootClaimIn30_point`: the segments `(r_pack, r_tail, r_pos, r_blk)` of a
  list split by their lengths, and the point of the root claim of the replay from them.
- `reads30_claim`: on a transcript that `Key30.Tower.accepts` accepts, with the statement of the
  public input at the wire message 0 and `Sent30`, the root claim of the wire message 1 is the root
  claim of `note30` (the link `RootLinked`, the weights of the stage 0 and the read-back of the
  opening payload at the stage 0).
- `reads30Upto_early`: before the stage 86 (`k < 86`) such a transcript has `Reads30Upto k`.
- `reads30_commits`: the commitments of the two claims of level 1 at the stage 86 (the link
  `Tier.Offloaded` with `Registered30` and the read-back of the stage 2). `reads30_payloads`: the
  payloads and the opening payloads of the claims of the levels 2 and 3 (the link `Tier.Linked`
  and the read-backs). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix)

open Replayer

section Upto

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} (pub : Public)
  (proof : ByteArray) (messages : Array Message) (tLast : ℕ → Rq Key30.terminal.innerDegree)
  (eLast : Rq Key30.terminal.innerDegree)

/-- The readings of `Reads30` at the stages up to `k`: each field of `Reads30` whose wire message
is at a stage up to `k` is the field of `note30` of the replay. -/
structure Reads30Upto (k : ℕ) (note : ℕ → Key30.Note r E) : Prop where
  commit : (note 0).commit = (note30 (E := E) r pub proof messages tLast eLast).commit
  value : (note 0).value = (note30 (E := E) r pub proof messages tLast eLast).value
  place : (note 0).point = (note30 (E := E) r pub proof messages tLast eLast).point
  claim : 1 ≤ k → (note 1).claim = (note30 (E := E) r pub proof messages tLast eLast).claim
  commit₁ : 2 ≤ k → (note 2).commit₁ = (note30 (E := E) r pub proof messages tLast eLast).commit₁
  commits : 86 ≤ k →
    (note 86).commits = (note30 (E := E) r pub proof messages tLast eLast).commits
  values : 86 ≤ k → (note 86).values = (note30 (E := E) r pub proof messages tLast eLast).values
  places : 86 ≤ k → (note 86).points = (note30 (E := E) r pub proof messages tLast eLast).points
  claim₁ : 87 ≤ k → (note 87).claim₁ = (note30 (E := E) r pub proof messages tLast eLast).claim₁
  commit₂ : 88 ≤ k →
    (note 88).commit₂ = (note30 (E := E) r pub proof messages tLast eLast).commit₂
  claim₂ : 166 ≤ k →
    (note 166).claim₂ = (note30 (E := E) r pub proof messages tLast eLast).claim₂
  commit₃ : 167 ≤ k →
    (note 167).commit₃ = (note30 (E := E) r pub proof messages tLast eLast).commit₃
  claim₃ : 236 ≤ k →
    (note 236).claim₃ = (note30 (E := E) r pub proof messages tLast eLast).claim₃
  commit₄ : 237 ≤ k →
    (note 237).commit₄ = (note30 (E := E) r pub proof messages tLast eLast).commit₄
  claim₄ : 319 ≤ k →
    (note 319).claim₄ = (note30 (E := E) r pub proof messages tLast eLast).claim₄
  commit₅ : 320 ≤ k →
    (note 320).commit₅ = (note30 (E := E) r pub proof messages tLast eLast).commit₅
  claim₅ : 398 ≤ k →
    (note 398).claim₅ = (note30 (E := E) r pub proof messages tLast eLast).claim₅
  commit₆ : 399 ≤ k →
    (note 399).commit₆ = (note30 (E := E) r pub proof messages tLast eLast).commit₆
  claim₆ : 492 ≤ k →
    (note 492).claim₆ = (note30 (E := E) r pub proof messages tLast eLast).claim₆
  state : 493 ≤ k → (note 493).state = (note30 (E := E) r pub proof messages tLast eLast).state
  statement : 586 ≤ k →
    (note 586).statement = (note30 (E := E) r pub proof messages tLast eLast).statement
  partials : 586 ≤ k →
    (note 586).partials = (note30 (E := E) r pub proof messages tLast eLast).partials
  response : 587 ≤ k →
    (note 587).response = (note30 (E := E) r pub proof messages tLast eLast).response

variable {pub proof messages tLast eLast}

/-- At the stage 587, `Reads30Upto` is `Reads30`. -/
theorem Reads30Upto.reads {note : ℕ → Key30.Note r E}
    (upto : Reads30Upto pub proof messages tLast eLast 587 note) :
    Reads30 pub proof messages tLast eLast note :=
  ⟨upto.commit, upto.value, upto.place, upto.claim (by decide), upto.commit₁ (by decide),
    upto.commits (by decide), upto.values (by decide), upto.places (by decide),
    upto.claim₁ (by decide), upto.commit₂ (by decide), upto.claim₂ (by decide),
    upto.commit₃ (by decide), upto.claim₃ (by decide), upto.commit₄ (by decide),
    upto.claim₄ (by decide), upto.commit₅ (by decide), upto.claim₅ (by decide),
    upto.commit₆ (by decide), upto.claim₆ (by decide), upto.state (by decide),
    upto.statement (by decide), upto.partials (by decide), upto.response (by decide)⟩

/-- `Reads30` gives `Reads30Upto k` for each `k`. -/
theorem Reads30.upto {note : ℕ → Key30.Note r E} (reads : Reads30 pub proof messages tLast eLast note)
    (k : ℕ) : Reads30Upto pub proof messages tLast eLast k note :=
  ⟨reads.commit, reads.value, reads.place, fun _ => reads.claim, fun _ => reads.commit₁,
    fun _ => reads.commits, fun _ => reads.values, fun _ => reads.places, fun _ => reads.claim₁,
    fun _ => reads.commit₂, fun _ => reads.claim₂, fun _ => reads.commit₃, fun _ => reads.claim₃,
    fun _ => reads.commit₄, fun _ => reads.claim₄, fun _ => reads.commit₅, fun _ => reads.claim₅,
    fun _ => reads.commit₆, fun _ => reads.claim₆, fun _ => reads.state, fun _ => reads.statement,
    fun _ => reads.partials, fun _ => reads.response⟩

end Upto

section Limit

theorem limitAt_le_length (ops : List Op) (k : ℕ) : limitAt ops k ≤ ops.length := by
  unfold limitAt
  exact @Nat.find_min' _ (Classical.decPred _) _ _ (Or.inl le_rfl)

/-- `limitAt` grows with the stage. -/
theorem limitAt_mono (ops : List Op) {j k : ℕ} (le : j ≤ k) : limitAt ops j ≤ limitAt ops k := by
  rcases limitAt_spec ops k with long | ⟨op, at_, reading, late⟩
  · exact (limitAt_le_length ops j).trans long
  · exact limitAt_le ops j at_ reading (by omega)

/-- A run with no stop before `limitAt k` has no stop before `limitAt j` for `j ≤ k`. -/
theorem ranTo_mono (pub : Public) (proof : ByteArray) (messages : Array Message) {j k : ℕ}
    (le : j ≤ k)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k))
      (channelStart pub)).1 = .ok ()) :
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList j))
      (channelStart pub)).1 = .ok () := by
  have cut := runFrom_take_ok pub proof messages _ (limitAt pub.ops.toList j) _ ran
  rwa [List.take_take, Nat.min_eq_left (limitAt_mono pub.ops.toList le)] at cut

end Limit

section Segments

/-- The segments of a list split as `pack ++ (tail ++ (position ++ block))`, by their lengths. -/
theorem segments_of_split {α β : Type} (f : α → β) {ρ : List α}
    {pack tail position block : List β} (split : ρ.map f = pack ++ (tail ++ (position ++ block))) :
    (ρ.take pack.length).map f = pack ∧
      ((ρ.drop pack.length).take tail.length).map f = tail ∧
      ((ρ.drop (pack.length + tail.length)).take position.length).map f = position ∧
      (ρ.drop (pack.length + tail.length + position.length)).map f = block := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [List.map_take, split, List.take_left' rfl]
  · rw [List.map_take, List.map_drop, split, List.drop_left' rfl, List.take_left' rfl]
  · rw [List.map_take, List.map_drop, split, ← List.drop_drop, List.drop_left' rfl,
      List.drop_left' rfl, List.take_left' rfl]
  · rw [List.map_drop, split, ← List.drop_drop, ← List.drop_drop, List.drop_left' rfl,
      List.drop_left' rfl, List.drop_left' rfl]

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)

/-- The point of the group `g` of the root claim of the replay is `Point.ofSegments` of the
segments of a split of the point of the public group `g` with the lengths of the shape. -/
theorem rootClaimIn30_point (s : Replayer) (g : Fin 3) {block position pack tail : List E}
    (split : (rootPoint pub g).map Ext.into = pack ++ (tail ++ (position ++ block)))
    (length : ((Key30.root r).shape g).blockLength = 2 ^ position.length)
    (stride : ((Key30.root r).opening g).stride = 2 ^ pack.length)
    (degree : (Key30.root r).carrierDegree g = 2 ^ tail.length) :
    (rootClaimIn30 (E := E) r pub s).point g =
      Point.ofSegments ((Key30.root r).opening g) block position pack tail := by
  obtain ⟨first, second, third, fourth⟩ := segments_of_split Ext.into split
  have a : Nat.log 2 ((Key30.root r).opening g).stride = pack.length := by
    rw [stride, Nat.log_pow (by norm_num)]
  have b : Nat.log 2 ((Key30.root r).opening g).carrierDegree = tail.length := by
    rw [show ((Key30.root r).opening g).carrierDegree = (Key30.root r).carrierDegree g from rfl,
      degree, Nat.log_pow (by norm_num)]
  have m : Nat.log 2 ((Key30.root r).shape g).blockLength = position.length := by
    rw [length, Nat.log_pow (by norm_num)]
  show Point.ofSegments ((Key30.root r).opening g)
      (((rootPoint pub g).drop (Nat.log 2 ((Key30.root r).opening g).stride +
        Nat.log 2 ((Key30.root r).opening g).carrierDegree +
        Nat.log 2 ((Key30.root r).shape g).blockLength)).map Ext.into)
      ((((rootPoint pub g).drop (Nat.log 2 ((Key30.root r).opening g).stride +
        Nat.log 2 ((Key30.root r).opening g).carrierDegree)).take
        (Nat.log 2 ((Key30.root r).shape g).blockLength)).map Ext.into)
      (((rootPoint pub g).take (Nat.log 2 ((Key30.root r).opening g).stride)).map Ext.into)
      ((((rootPoint pub g).drop (Nat.log 2 ((Key30.root r).opening g).stride)).take
        (Nat.log 2 ((Key30.root r).opening g).carrierDegree)).map Ext.into) = _
  rw [a, b, m, first, second, third, fourth]

end Segments

section Root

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

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs tLast eLast

include member layout scripted fit

/-- On a transcript that `Key30.Tower.accepts` accepts, whose wire messages 0 and 1 are those of
the bytes, with the statement of the public input at the wire message 0 and `Sent30`, the root
claim of the wire message 1 is the root claim of `note30`, when the answer of the stage 0 is
`reply30 0` on the replay and the run has no stop before `limitAt 0`: the payload is the
commitment of the statement, the opening payload is the one of the stage 0, the weights are the
weights of the replay, the target is `Σ_g ϑ_g·v_g` and the point has the segments of the public
point (the link `RootLinked`). -/
theorem reads30_claim (slots : 3 ≤ Fintype.card Coord)
    (accepts : (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pub) Extract.Page.read point)
    (wired₀ : point.wire 0 = wires 0) (wired₁ : point.wire 1 = wires 1) (sent : Sent30 wires)
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (answered : point.reply 0 = some (replyAt 0)) (ran : ranTo 0) :
    (wires 1).data.claim = (noteOf).claim := by
  obtain ⟨⟨-, payload, weight, value, segments, -⟩, -⟩ := accepts
  have weighed := reads30_weights member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots answered ran
    (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 0
      Extract.Page.read (Key30.Note.value ∘ Extract.Page.data)
      (Key30.Note.place ∘ Extract.Page.data)) rfl
  have samePayload : (wires 1).data.claim.payload = (noteOf).claim.payload := by
    have linked : ((point.wire 1).data.claim).payload = (point.wire 0).data.commit := payload
    rw [wired₀, wired₁, committed] at linked
    exact linked
  have sameOpen : (wires 1).data.claim.openPayload = (noteOf).claim.openPayload :=
    sent.root.trans (openPayload30₀_back member layout scripted fit tLast eLast ran).symm
  have sameWeight : (wires 1).data.claim.weight = (noteOf).claim.weight := by
    have linked : ((point.wire 1).data.claim).weight =
        (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 0
          Extract.Page.read (Key30.Note.value ∘ Extract.Page.data)
          (Key30.Note.place ∘ Extract.Page.data)).weights point := weight
    rw [weighed, wired₁] at linked
    exact linked
  have sameValue : (wires 1).data.claim.value = (noteOf).claim.value := by
    have linked : ((point.wire 1).data.claim).value =
        ∑ g, (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 0
          Extract.Page.read (Key30.Note.value ∘ Extract.Page.data)
          (Key30.Note.place ∘ Extract.Page.data)).weights point g * (point.wire 0).data.value g :=
      value
    rw [weighed, wired₀, wired₁, valued] at linked
    exact linked
  have samePoint : (wires 1).data.claim.point = (noteOf).claim.point := by
    funext g
    obtain ⟨blk, pos, pck, tl, -, length, stride, degree, linked, split⟩ := segments g
    have split' : (rootPoint pub g).map Ext.into = pck ++ (tl ++ (pos ++ blk)) := by
      have listed : List.ofFn ((point.wire 0).data.point g) = pck ++ (tl ++ (pos ++ blk)) := split
      rw [wired₀, placed] at listed
      rw [← listed]
      exact (ofFn_getD_map (by rw [Array.length_toList]; exact points g)).symm
    have linked' : ((point.wire 1).data.claim).point g =
        Point.ofSegments ((Key30.root r).opening g) blk pos pck tl := linked
    rw [wired₁] at linked'
    rw [linked']
    exact (rootClaimIn30_point r pub _ g split' length stride degree).symm
  have eta : ∀ c : (Key30.root r).Claim E,
      c = ⟨c.payload, c.openPayload, c.point, c.weight, c.value⟩ := fun _ => rfl
  rw [eta (wires 1).data.claim, eta (noteOf).claim, samePayload, sameOpen, samePoint, sameWeight,
    sameValue]

/-- Before the stage 86, a transcript that `Key30.Tower.accepts` accepts, whose wire messages up to
`k` are those of the bytes, with the statement of the public input at the wire message 0 and
`Sent30`, has the readings `Reads30Upto k` of the replay of these bytes, when the answer of the
stage 0 is `reply30 0` on the replay and the run has no stop before `limitAt k`. -/
theorem reads30Upto_early (slots : 3 ≤ Fintype.card Coord)
    (accepts : (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pub) Extract.Page.read point)
    {k : ℕ} (early : k < 86) (wired : ∀ j ≤ k, point.wire j = wires j) (sent : Sent30 wires)
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (answered : point.reply 0 = some (replyAt 0)) (ran : ranTo k) :
    Reads30Upto pub placedProof placedMsgs tLast eLast k fun j => (point.wire j).data := by
  have wire₀ := wired 0 (Nat.zero_le k)
  refine ⟨by rw [wire₀]; exact committed, by rw [wire₀]; exact valued,
    by rw [wire₀]; exact placed, fun one => ?_, fun two => ?_, fun late => absurd late (by omega),
    fun late => absurd late (by omega), fun late => absurd late (by omega),
    fun late => absurd late (by omega), fun late => absurd late (by omega),
    fun late => absurd late (by omega), fun late => absurd late (by omega),
    fun late => absurd late (by omega), fun late => absurd late (by omega),
    fun late => absurd late (by omega), fun late => absurd late (by omega),
    fun late => absurd late (by omega), fun late => absurd late (by omega),
    fun late => absurd late (by omega), fun late => absurd late (by omega),
    fun late => absurd late (by omega), fun late => absurd late (by omega),
    fun late => absurd late (by omega)⟩
  · show (point.wire 1).data.claim = _
    rw [wired 1 one]
    exact reads30_claim member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL tLast eLast slots accepts wire₀ (wired 1 one) sent committed valued placed points
      answered (ranTo_mono pub _ _ (Nat.zero_le k) ran)
  · show (point.wire 2).data.commit₁ = _
    rw [wired 2 two]
    exact (commit30₁_back member layout scripted fit tLast eLast
      (ranTo_mono pub _ _ two ran)).symm

/-- On a transcript that `Key30.Tower.accepts` accepts, whose wire messages 2 and 86 are those of
the bytes, the commitments of the two claims of level 1 at the wire message 86 are those of
`note30`: the commitment of the setup prefix of `Registered30`, and the commitment of the witness
of the stage 2, when the run has no stop before `limitAt 2` (the link `Tier.Offloaded`). -/
theorem reads30_commits
    (accepts : (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pub) Extract.Page.read point)
    (wired₂ : point.wire 2 = wires 2) (wired₈₆ : point.wire 86 = wires 86)
    (registered : Registered30 r pub) (ran : ranTo 2) :
    (wires 86).data.commits = (noteOf).commits := by
  obtain ⟨-, ⟨-, -, -, -, -, -, -, -, -, setup, witness⟩, -⟩ := accepts
  obtain ⟨start, -, finish, -⟩ := zeroth30_numbers
    (tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586)
    (tower30_shared member pub)
  rw [finish] at setup witness
  rw [start] at witness
  funext g
  match g with
  | ⟨0, _⟩ =>
      show (wires 86).data.commits 0 = (noteOf).commits 0
      have linked : (point.wire 86).data.commits 0 =
          (commit (Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape 0))
            (flat30 pub)).1 := setup
      rw [wired₈₆] at linked
      rw [linked]
      exact (commits30₀_of tLast eLast registered).symm
  | ⟨1, _⟩ =>
      show (wires 86).data.commits 1 = (noteOf).commits 1
      have linked : (point.wire 86).data.commits 1 = (point.wire 2).data.commit₁ := witness
      rw [wired₈₆, wired₂] at linked
      rw [linked]
      exact (commits30₁_back member layout scripted fit tLast eLast ran).symm
  | ⟨n + 2, inside⟩ => exact absurd inside (by omega)

/-- On a transcript that `Key30.Tower.accepts` accepts, whose wire messages up to 236 are those of
the bytes, the payload and the opening payload of the claim of the levels 2 and 3 are those of
`note30`, when the run has no stop before `limitAt 236`: the payload is the commitment of the
message after the fold challenge of the level before (the link `Tier.Linked`, and the read-backs
of the stages 88 and 167), and the opening payload is the one of the fold stage of the level. -/
theorem reads30_payloads
    (accepts : (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pub) Extract.Page.read point)
    (wired : ∀ j ≤ 236, point.wire j = wires j) (ran : ranTo 236) :
    (wires 166).data.claim₂.payload = (noteOf).claim₂.payload ∧
      (wires 166).data.claim₂.openPayload = (noteOf).claim₂.openPayload ∧
      (wires 236).data.claim₃.payload = (noteOf).claim₃.payload ∧
      (wires 236).data.claim₃.openPayload = (noteOf).claim₃.openPayload := by
  obtain ⟨-, -, -, ⟨-, -, -, -, -, -, -, -, -, -, -, -, linked₂, -, -⟩,
    ⟨-, -, -, -, -, -, -, -, -, -, -, -, linked₃, -, -⟩, -⟩ := accepts
  obtain ⟨-, start₁, start₂, start₃, -⟩ := starts30_of
    (tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586)
    (tower30_shared member pub)
  have payload₂ : (point.wire 166).data.claim₂.payload = (point.wire 88).data.commit₂ := by
    rw [start₂, start₁] at linked₂
    exact linked₂
  have payload₃ : (point.wire 236).data.claim₃.payload = (point.wire 167).data.commit₃ := by
    rw [start₃, start₂] at linked₃
    exact linked₃
  rw [wired 166 (by omega), wired 88 (by omega)] at payload₂
  rw [wired 236 (by omega), wired 167 (by omega)] at payload₃
  exact ⟨payload₂.trans (commit30₂_back member layout scripted fit tLast eLast
      (ranTo_mono pub _ _ (by omega) ran)).symm,
    (openPayload30₂_back member layout scripted fit tLast eLast
      (ranTo_mono pub _ _ (by omega) ran)).symm,
    payload₃.trans (commit30₃_back member layout scripted fit tLast eLast
      (ranTo_mono pub _ _ (by omega) ran)).symm,
    (openPayload30₃_back member layout scripted fit tLast eLast ran).symm⟩

end Root

end NightstreamFPrime.Spec.Compression.Akita.Replay
