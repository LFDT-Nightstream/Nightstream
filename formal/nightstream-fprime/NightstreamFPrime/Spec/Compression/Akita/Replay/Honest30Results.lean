import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Levels

/-! The results of the games of the root fold and of the levels 1 and 2 of a row of `key30.aks` on
a transcript that shows the paths of the code, and the readings of the claims after them (Akita
revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, Section 5.4 with (72),
Section 9 with (136) and Section 10.3).

- `RootLinked.segments_at`: the segments of the link `RootLinked` with the stages as equations.
- `ofSegments_split`, `packClaimIn_point`, `offClaimIn_point`: the point of a claim of the replay
  from a split of its recorded point by the lengths of the segments.
- `reads30_offloaded`: on a transcript that `Key30.Tower.accepts` accepts and that shows the path
  `pathAt30` of the root fold, after a run with no stop up to and with the `fused.end` of the root,
  the values and the points of the two claims of level 1 at the wire message 86 are those of
  `note30` (the link `Tier.Offloaded` with the result of the game of the code).
- `offPayloadLink30`, `offWeightLink30`, `offValueLink30`, `offSegmentsLink30`: the second link
  `RootLinked` of `Key30.Tower.accepts` at the stages 86 and 87. `offWeight30`, `offValue30`,
  `offPoint30`, `reads30_offClaim`: the claim of level 1 at the wire message 87 is the claim of
  `note30` when the readings of the wire message 86, the weights of the stage 86 and the opening
  payload are those of the replay.
- `reads30_linked₁`, `reads30_linked₂`: in the same way, the payload, the point and the value of
  the claim of the levels 2 and 3 (the link `Tier.Linked` of the levels 1 and 2). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

section Root

variable {count : ℕ} {B : Batch (Fin count)} {E : Type} [Field E]
  {Wire Coord Slot : Type} {total : ℕ} [Fintype Slot] {key : (g : Fin count) → Key (B.shape g)}
  {openKey : B.OpenKey} {mass : Fin count → ℕ} {Result Source : Type}

/-- The segments of the link `RootLinked` of a level `T` at its fold stage `a`, for the stage
`b` of the batching root, with the stages as equations. -/
theorem RootLinked.segments_at
    {T : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
      (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
      B.Witness B.Weak Wire Coord Slot Result Source}
    {start : ℕ} {commit : Wire → (g : Fin count) → (B.shape g).Payload}
    {value : Wire → Fin count → E} {place : Wire → Fin count → List E} {weights : Fin count → E}
    {point : Prefix Wire (Option Coord → Slot) total}
    (linked : RootLinked T start commit value place weights point) {a b : ℕ}
    (started : T.start = a) (finished : start = b) :
    ∀ g, ∃ block position pack tail,
      (B.shape g).blockLength = 2 ^ position.length ∧ (B.opening g).stride = 2 ^ pack.length ∧
      B.carrierDegree g = 2 ^ tail.length ∧
      (T.claim (point.wire a)).point g =
        Point.ofSegments (B.opening g) block position pack tail ∧
      place (point.wire b) g = pack ++ (tail ++ (position ++ block)) := by
  subst started finished
  obtain ⟨-, -, -, segments, -⟩ := linked
  intro g
  obtain ⟨block, position, pack, tail, -, length, stride, degree, pointed, split⟩ := segments g
  exact ⟨block, position, pack, tail, length, stride, degree, pointed, split⟩

end Root

end NightstreamFPrime.Spec.Compression.Akita.Extract

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

section Segments

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

/-- `Point.ofSegments` of the split of a list `ρ` by the logarithms of the stride, of the carrier
degree and of the block length is `Point.ofSegments` of the segments of a split of `ρ` with these
lengths. -/
theorem ofSegments_split {S : Shape} (O : OpeningShape S) (ρ : List Ext)
    {block position pack tail : List E}
    (split : ρ.map Ext.into = pack ++ (tail ++ (position ++ block)))
    (length : S.blockLength = 2 ^ position.length) (stride : O.stride = 2 ^ pack.length)
    (degree : O.carrierDegree = 2 ^ tail.length) :
    Point.ofSegments O
        ((ρ.drop (Nat.log 2 O.stride + Nat.log 2 O.carrierDegree + Nat.log 2 S.blockLength)).map
          (Ext.into (E := E)))
        (((ρ.drop (Nat.log 2 O.stride + Nat.log 2 O.carrierDegree)).take
          (Nat.log 2 S.blockLength)).map Ext.into)
        ((ρ.take (Nat.log 2 O.stride)).map Ext.into)
        (((ρ.drop (Nat.log 2 O.stride)).take (Nat.log 2 O.carrierDegree)).map Ext.into) =
      Point.ofSegments O block position pack tail := by
  obtain ⟨first, second, third, fourth⟩ := segments_of_split Ext.into split
  have a : Nat.log 2 O.stride = pack.length := by rw [stride, Nat.log_pow (by norm_num)]
  have b : Nat.log 2 O.carrierDegree = tail.length := by rw [degree, Nat.log_pow (by norm_num)]
  have m : Nat.log 2 S.blockLength = position.length := by rw [length, Nat.log_pow (by norm_num)]
  rw [a, b, m, first, second, third, fourth]

/-- The point of the claim `packClaimIn` from a split of the recorded `fused.point` of the level
before by the lengths of the segments. -/
theorem packClaimIn_point (level : ℕ) (L' : Common.Level) (s s' : Replayer)
    {block position pack tail : List E}
    (split : (recordedIn s ⟨level, "fused.point", none⟩).toList.map Ext.into =
      pack ++ (tail ++ (position ++ block)))
    (length : L'.shape.blockLength = 2 ^ position.length)
    (stride : L'.opening.stride = 2 ^ pack.length)
    (degree : L'.opening.carrierDegree = 2 ^ tail.length) :
    (packClaimIn (E := E) level L' s s').point =
      Point.ofSegments L'.opening block position pack tail :=
  ofSegments_split L'.opening _ split length stride degree

/-- The point of the group `g` of the claim `offClaimIn` of level 1 from a split of the point
`offPointIn` of the group by the lengths of the segments. -/
theorem offClaimIn_point (r : Key30.Row) (pub : Public) (s s' : Replayer) (g : Fin 2)
    {block position pack tail : List E}
    (split : (offPointIn s g).map Ext.into = pack ++ (tail ++ (position ++ block)))
    (length : ((Key30.level₁ r).shape g).blockLength = 2 ^ position.length)
    (stride : ((Key30.level₁ r).opening g).stride = 2 ^ pack.length)
    (degree : (Key30.level₁ r).carrierDegree g = 2 ^ tail.length) :
    (offClaimIn (E := E) r pub s s').point g =
      Point.ofSegments ((Key30.level₁ r).opening g) block position pack tail :=
  ofSegments_split ((Key30.level₁ r).opening g) _ split length stride degree

end Segments

section Root

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message} {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

local notation "tower" =>
  tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

local notation "zeroth" =>
  Extract.offBatch (Key30.Tower.β tower) (Key30.Tower.key tower) (Key30.Tower.openKey tower)
    (Key30.Tower.claim tower) Key30.rootVars (And.left (Key30.root_sized r member)) 8
    Key30.quotientDigits₀ (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) (Key30.Tower.block tower)
    (Key30.rootDecode E r) Extract.Page.read Key30.mass (0 + 1) Key30.setupVars
    (Key30.Tower.flat tower) (Key30.Tower.scan (tower30_shared member pub))

local notation "first" =>
  Tier.pinned (Extract.liftBatch (Key30.Tower.β₁ tower) (Key30.Tower.key₁ tower)
    (Key30.Tower.openKey₁ tower) (Key30.Tower.claim₁ tower) Key30.vars₁
    (And.left (Key30.level₁_sized r member)) 16 Key30.quotientDigits
    (And.left (And.right (Key30.level₁_sized r member))) Key30.batch₁
    (And.left (And.right (And.right (Key30.level₁_sized r member)))) (Key30.Tower.block₁ tower)
    (Key30.decode₁ E r) Extract.Page.read Key30.mass₁ (Tier.finish (zeroth) + 1))
    (Batch.Pinned 0 (Key30.Tower.registry tower) (Key30.Tower.flat tower))
    (fun ω _ => Batch.pinBreak (Key30.Tower.key₁ tower) (Key30.Tower.openKey₁ tower) _ 0
      (Key30.Tower.reference tower) ω)

local notation "pathEnd" =>
  pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r 0)) r 0

local notation "pathEnd₁" =>
  pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r 1)) r 1

local notation "fusedTo" ℓ =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ + 1))
    (channelStart pub)) = Except.ok ()

include member layout scripted

/-- On a transcript that `Key30.Tower.accepts` accepts and that shows the fold challenges
`challenge30₀` and the path `pathAt30` of the root fold on its last state, the values and the
points of the two claims of level 1 at the wire message 86 are those of `note30`, when the claim
of the wire message 1 is the root claim of the replay and the run has no stop up to and with the
`fused.end` of the root: the checks of the root run on this path to the recorded
`(fused.point, witness_evaluation)` and `(stage3.point, stage3.prefix_evaluation)` of the code,
and the link `Tier.Offloaded` puts them in the wire message 86. The points of `note30` are the
recorded points as lists. `points`, `values`: the shape of the public statement. `expanded`: the
setup prefix of the root fold exists. -/
theorem reads30_offloaded (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (claimed : (point.wire 1).data.claim = rootClaimIn30 r pub (fused30 pub proof messages 0))
    (fused : fusedTo 0)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (shows : Tier.Shows (zeroth) (challenge30₀ r pub proof messages) pathEnd 0 point) :
    (point.wire 86).data.values = (note30 (E := E) r pub proof messages tLast eLast).values ∧
      (point.wire 86).data.points = (note30 (E := E) r pub proof messages tLast eLast).points ∧
      ∀ g : Fin 2, List.ofFn ((note30 (E := E) r pub proof messages tLast eLast).points g) =
        (offPointIn (fused30 pub proof messages 0) g).map Ext.into := by
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 0) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨at0, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at0
  have frame : RootFrame pub.ops (fusedIndex pub.layout 0) := by
    rw [at0]
    exact frames.root
  have off : OffloadAt pub.ops 0 (fold30 r 0) (SetupPlan.ofBatch (Key30.root r) (groupOrder 3)
      (fold30 r 0).low 3) Key30.setupVars (fusedIndex pub.layout 0) := by
    rw [layout]
    exact (script30 member (layout ▸ scripted)).2.2.2.1
  have levels := levels30_of member layout scripted
  have game₀ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0) = true := (levels 0).game
  have drawn₀ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0).groups = true := (levels 0).drawn
  have found : pub.setupFor (fold30 r 0).setupCount = some (setup30 r pub 0) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have rooted := (key30_rootLink_before (E := E) pub proof member before
    (layout30_fold r zMax rice 0) frame.weights (fun g => 3 + g.val) frame.pointAt
    frame.pointFresh frame.pointAfter frame.pointKept frame.openingsAt frame.openingsFresh
    frame.openingsAfter frame.openingsKept points values (setup30 r pub 0)).2
  have runs := key30_root_before (E := E) r member pub proof aligned (layout30_fold r zMax rice 0)
    game₀ off.setup drawn₀ before rfl found (fun _ => basis E) (fun _ t => basis_apply t)
    (fun g i => challenge30₀ r pub proof messages ⟨g, i⟩) (fun k i => by
      simp only [challenge30₀, Equiv.symm_apply_apply]) 0
    (Shape.pad (Batch.shape (Key30.level₁ r) 0) (flat30 pub))
  have at₀ : pub.ops[fusedIndex pub.layout 0]? =
      some (.check ⟨0, "fused.end", none⟩ (.fused 0 (fold30 r 0))) := (levels 0).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0) ++
      [(.check ⟨0, "fused.end", none⟩ (.fused 0 (fold30 r 0)), fusedIndex pub.layout 0)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at₀]
    exact fused
  obtain ⟨i, a, e, b, t, shape⟩ := off.shape
  have run := offloadRunIn_of_run pub proof messages (channelStart pub)
    (channelStart_fresh pub) (channelStart_empty pub) _ _ _ 0 (fold30 r 0) _ shape stepped
  obtain ⟨o, staged⟩ := Option.isSome_iff_exists.mp run.2
  have stage3 := stage3In_before pub proof aligned before off.setup staged
  have offloaded : offloadRunIn pub (fused30 pub proof messages 0) 0 (fold30 r 0)
      (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3) = some
        (((recordedIn (fused30 pub proof messages 0) ⟨0, "fused.point", none⟩).toList,
          firstIn (fused30 pub proof messages 0) ⟨0, "witness_evaluation", none⟩), o) := by
    have out := run.1
    rw [staged] at out
    exact out
  rw [offloaded, stage3] at runs
  have same := root30_over r pub (rootClaimIn30 (E := E) r pub (fused30 pub proof messages 0))
    rooted
  rw [← claimed] at same
  have scanned := scan30_game (tower) (tower30_shared member pub) (point.wire 1)
    (fun g i => challenge30₀ r pub proof messages ⟨g, i⟩)
    ((Key30.root r).gaps Key30.quotientDigits₀).support (Key30.root r).compressed 0 same
  have casted := root30_cast member (key30Root_fields member (layout30_fold r zMax rice 0)).1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.2.1 runs
  rw [pathAt30_root E member layout scripted expanded fused] at shows
  obtain ⟨start, -, finish, -, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  have game := Tier.game_of_shows _ shows start (runs_of_eq scanned casted)
  obtain ⟨-, ⟨-, -, r2, v, ρ, σ, linked, placed, valued, -, -⟩, -⟩ := accepts
  have result := game.symm.trans linked
  simp only [Game.pure.injEq, Option.map_some, Option.some.injEq, Prod.mk.injEq] at result
  obtain ⟨⟨rfl, rfl⟩, rfl, rfl⟩ := result
  rw [finish] at placed valued
  have setupLength := stage3Point_before pub proof aligned before off.setup
  have varsLength := (fusedPoint_before pub proof aligned before (levels 0).game).trans
    (key30Root_fields member (layout30_fold r zMax rice 0)).1
  refine ⟨valued.trans (offValues30 (E := E) (fused30 pub proof messages 0)).symm, ?_,
    fun g => offPlaces30 setupLength varsLength g⟩
  funext g
  have placed' : List.ofFn ((point.wire 86).data.points g) = _ := congrFun placed g
  exact List.ofFn_injective (placed'.trans
    ((offPlaces30 setupLength varsLength g).trans (offPoints30 (E := E) _ g)).symm)

omit layout scripted in
/-- The payload of the second link `RootLinked` of `Key30.Tower.accepts`. -/
theorem offPayloadLink30
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    (point.wire 87).data.claim₁.payload = (point.wire 86).data.commits := by
  obtain ⟨-, -, ⟨-, payload, -, -, -, -⟩, -⟩ := accepts
  obtain ⟨-, start₁, -⟩ := starts30_of (tower) (tower30_shared member pub)
  obtain ⟨-, -, finish, -, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  rw [start₁, finish] at payload
  exact payload

omit layout scripted in
/-- The weights of the second link `RootLinked` of `Key30.Tower.accepts`. -/
theorem offWeightLink30
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    (point.wire 87).data.claim₁.weight = (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 86
      Extract.Page.read (Key30.Note.values ∘ Extract.Page.data)
      (Key30.Note.places ∘ Extract.Page.data)).weights point := by
  obtain ⟨-, -, ⟨-, -, weight, -, -, -⟩, -⟩ := accepts
  obtain ⟨-, start₁, -⟩ := starts30_of (tower) (tower30_shared member pub)
  obtain ⟨-, -, finish, -, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  rw [start₁, finish] at weight
  exact weight

omit layout scripted in
/-- The target of the second link `RootLinked` of `Key30.Tower.accepts`. -/
theorem offValueLink30
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    (point.wire 87).data.claim₁.value =
      ∑ g, (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 86
      Extract.Page.read (Key30.Note.values ∘ Extract.Page.data)
      (Key30.Note.places ∘ Extract.Page.data)).weights point g * (point.wire 86).data.values g := by
  obtain ⟨-, -, ⟨-, -, -, value, -, -⟩, -⟩ := accepts
  obtain ⟨-, start₁, -⟩ := starts30_of (tower) (tower30_shared member pub)
  obtain ⟨-, -, finish, -, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  rw [start₁, finish] at value
  exact value

omit layout scripted in
/-- The segments of the second link `RootLinked` of `Key30.Tower.accepts`. -/
theorem offSegmentsLink30
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    ∀ g, ∃ block position pack tail,
      ((Key30.level₁ r).shape g).blockLength = 2 ^ position.length ∧
      ((Key30.level₁ r).opening g).stride = 2 ^ pack.length ∧
      (Key30.level₁ r).carrierDegree g = 2 ^ tail.length ∧
      (point.wire 87).data.claim₁.point g =
        Point.ofSegments ((Key30.level₁ r).opening g) block position pack tail ∧
      List.ofFn ((point.wire 86).data.points g) = pack ++ (tail ++ (position ++ block)) := by
  obtain ⟨-, -, ⟨-, linked⟩, -⟩ := accepts
  obtain ⟨-, start₁, -⟩ := starts30_of (tower) (tower30_shared member pub)
  obtain ⟨-, -, finish, -, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  intro g
  obtain ⟨block, position, pack, tail, length, stride, degree, pointed, split⟩ :=
    Extract.RootLinked.segments_at linked start₁ finish g
  exact ⟨block, position, pack, tail, length, stride, degree, pointed, split⟩

omit layout scripted in
/-- The weights of the claim of level 1 at the wire message 87 are those of `note30`, when the
weights of the stage 86 are those of the replay. -/
theorem offWeight30
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (weighed : (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 86
      Extract.Page.read (Key30.Note.values ∘ Extract.Page.data)
      (Key30.Note.places ∘ Extract.Page.data)).weights point = weights30₁ pub proof messages E) :
    (point.wire 87).data.claim₁.weight = (note30 (E := E) r pub proof messages tLast eLast).claim₁.weight := by
  have linked := offWeightLink30 member block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    accepts
  rw [weighed] at linked
  exact linked

omit layout scripted in
/-- The target of the claim of level 1 at the wire message 87 is the one of `note30`, when the
weights of the stage 86 and the values of the wire message 86 are those of the replay. -/
theorem offValue30
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (weighed : (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 86
      Extract.Page.read (Key30.Note.values ∘ Extract.Page.data)
      (Key30.Note.places ∘ Extract.Page.data)).weights point = weights30₁ pub proof messages E)
    (valued : (point.wire 86).data.values = (note30 (E := E) r pub proof messages tLast eLast).values) :
    (point.wire 87).data.claim₁.value = (note30 (E := E) r pub proof messages tLast eLast).claim₁.value := by
  have linked := offValueLink30 member block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    accepts
  rw [weighed, valued] at linked
  exact linked

omit layout scripted in
/-- The point of the claim of level 1 at the wire message 87 is the one of `note30`, when the
points of the wire message 86 are those of `note30` and are the recorded points as lists. -/
theorem offPoint30
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (placed : (point.wire 86).data.points = (note30 (E := E) r pub proof messages tLast eLast).points)
    (listed : ∀ g : Fin 2, List.ofFn ((note30 (E := E) r pub proof messages tLast eLast).points g) =
      (offPointIn (fused30 pub proof messages 0) g).map Ext.into) :
    (point.wire 87).data.claim₁.point = (note30 (E := E) r pub proof messages tLast eLast).claim₁.point := by
  funext g
  obtain ⟨blk, pos, pck, tl, length, stride, degree, linked, split⟩ :=
    offSegmentsLink30 member block block₁ block₂ block₃ block₄ block₅ block₆ blockL accepts g
  rw [placed, listed g] at split
  rw [linked]
  exact (offClaimIn_point r pub _ _ g split length stride degree).symm

omit layout scripted in
/-- On a transcript that `Key30.Tower.accepts` accepts, the claim of level 1 at the wire message 87
is the claim of level 1 of `note30`, when the commitments, values and points of the wire message
86 are those of `note30`, the weights of the stage 86 are those of the replay, and the opening
payload of the claim is the one of `note30` (the second link `RootLinked`). -/
theorem reads30_offClaim
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (weighed : (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 86
      Extract.Page.read (Key30.Note.values ∘ Extract.Page.data)
      (Key30.Note.places ∘ Extract.Page.data)).weights point = weights30₁ pub proof messages E)
    (commits : (point.wire 86).data.commits = (note30 (E := E) r pub proof messages tLast eLast).commits)
    (valued : (point.wire 86).data.values = (note30 (E := E) r pub proof messages tLast eLast).values)
    (placed : (point.wire 86).data.points = (note30 (E := E) r pub proof messages tLast eLast).points)
    (listed : ∀ g : Fin 2, List.ofFn ((note30 (E := E) r pub proof messages tLast eLast).points g) =
      (offPointIn (fused30 pub proof messages 0) g).map Ext.into)
    (opened : (point.wire 87).data.claim₁.openPayload = (note30 (E := E) r pub proof messages tLast eLast).claim₁.openPayload) :
    (point.wire 87).data.claim₁ = (note30 (E := E) r pub proof messages tLast eLast).claim₁ := by
  have samePayload : (point.wire 87).data.claim₁.payload = (note30 (E := E) r pub proof messages tLast eLast).claim₁.payload :=
    (offPayloadLink30 member block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      accepts).trans commits
  have eta : ∀ c : (Key30.level₁ r).Claim E,
      c = ⟨c.payload, c.openPayload, c.point, c.weight, c.value⟩ := fun _ => rfl
  rw [eta (point.wire 87).data.claim₁, eta (note30 (E := E) r pub proof messages tLast eLast).claim₁, samePayload, opened,
    offPoint30 member block block₁ block₂ block₃ block₄ block₅ block₆ blockL tLast eLast accepts placed listed,
    offWeight30 member block block₁ block₂ block₃ block₄ block₅ block₆ blockL tLast eLast accepts weighed,
    offValue30 member block block₁ block₂ block₃ block₄ block₅ block₆ blockL tLast eLast accepts weighed valued]

/-- On a transcript that `Key30.Tower.accepts` accepts and that shows the fold challenges
`challenge30₁` and the path `pathAt30` of level 1 on its last state, the point and the value of
the claim of level 2 at the wire message 166 are those of `note30`, when the claim of level 1 of
the wire message 87 is the claim of level 1 of the replay and the run has no stop up to and with
the `fused.end` of level 1: the checks of level 1 run on this path to the recorded
`(fused.point, witness_evaluation)` of the code, and the link `Tier.Linked` puts them in the claim
of level 2, with the commitment of the wire message 88 as its payload. `expanded`: the setup prefix
of level 1 exists. -/
theorem reads30_linked₁ (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 1).setupCount).isSome)
    (claimed : (point.wire 87).data.claim₁ =
      offClaimIn r pub (fused30 pub proof messages 0) (fused30 pub proof messages 1))
    (fused : fusedTo 1)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (shows : Tier.Shows (first) (challenge30₁ r pub proof messages) pathEnd₁ 0 point) :
    (point.wire 166).data.claim₂.payload = (point.wire 88).data.commit₂ ∧
      (point.wire 166).data.claim₂.point =
        (note30 (E := E) r pub proof messages tLast eLast).claim₂.point ∧
      (point.wire 166).data.claim₂.value =
        (note30 (E := E) r pub proof messages tLast eLast).claim₂.value := by
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 1) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨at0, at1, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at0 at1
  have frame : OffFrame pub.ops (fusedIndex pub.layout 0) 277 278 279
      (fusedIndex pub.layout 1) := by
    rw [at0, at1]
    exact frames.off
  have off : OffloadAt pub.ops 0 (fold30 r 0) (SetupPlan.ofBatch (Key30.root r) (groupOrder 3)
      (fold30 r 0).low 3) Key30.setupVars (fusedIndex pub.layout 0) := by
    rw [layout]
    exact (script30 member (layout ▸ scripted)).2.2.2.1
  have levels := levels30_of member layout scripted
  have game₀ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0) = true := (levels 0).game
  have game₁ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1) = true := (levels 1).game
  have drawn₁ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1).groups = true := (levels 1).drawn
  have found : pub.setupFor (fold30 r 1).setupCount = some (setup30 r pub 1) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have rooted := (key30_offLink_before (E := E) pub proof member aligned before
    (layout30_fold r zMax rice 0) game₀ off.setup frame.prefixOne frame.valueOne
    (layout30_fold r zMax rice 1) frame.weights frame.setupAt frame.pointAt frame.openingsAt
    frame.setupBefore frame.pointBefore frame.openingsBefore frame.setupAfter frame.pointAfter
    frame.openingsAfter frame.setupHeld frame.pointHeld frame.openingsHeld frame.setupFresh
    frame.pointFresh frame.openingsFresh frame.setupKept frame.pointKept frame.openingsKept
    (setup30 r pub 1)).2
  obtain ⟨fits, room, rowsFit, runs⟩ := key30_level1_before (E := E) member pub proof aligned
    (layout30_fold r zMax rice 1) game₁ drawn₁ before rfl found (fun _ => basis E)
    (fun _ t => basis_apply t) (fun g i => challenge30₁ r pub proof messages ⟨g, i⟩)
    (fun k i => by simp only [challenge30₁, Equiv.symm_apply_apply]) 0
  obtain ⟨-, -, -, -, -, vars, batched, -⟩ :=
    layout30_level1 member (layout30_fold r zMax rice 1)
  have rooted' : batchStatementFor (E := E) (Key30.level₁ r) (setup30 r pub 1)
      (claimPointIn (fused30 pub proof messages 1) 1) (dataIn pub (fused30 pub proof messages 1) 1)
      key30Source₁ (rowsIn (fused30 pub proof messages 1) 1 (fold30 r 1))
      (claimsIn (fused30 pub proof messages 1) 1 (fold30 r 1)) =
      ((point.wire 87).data.claim₁).statement
        (fun g => Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape g))
        ⟨Setup.shared (flatOf (setup30 r pub 1)) (Key30.level₁ r).openDegree
            (Key30.level₁ r).openRank _ (Key30.level₁ r).openSetupCode,
          PathKey.ofSetup (flatOf (setup30 r pub 1)) (Key30.level₁ r).chain⟩ := by
    rw [claimed]
    exact rooted
  rw [rooted', batch_cast (β := fun _ => basis E) vars batched (Key30.level₁_sized r member).1
    (Key30.level₁_sized r member).2.1 (Key30.level₁_sized r member).2.2.1] at runs
  have at₁ : pub.ops[fusedIndex pub.layout 1]? =
      some (.check ⟨1, "fused.end", none⟩ (.fused 1 (fold30 r 1))) := (levels 1).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1) ++
      [(.check ⟨1, "fused.end", none⟩ (.fused 1 (fold30 r 1)), fusedIndex pub.layout 1)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at₁]
    exact fused
  obtain ⟨i, a, e, shape⟩ := (levels 1).shape
  have folded : foldRunIn pub (fused30 pub proof messages 1) 1 (fold30 r 1) =
      some ((recordedIn (fused30 pub proof messages 1) ⟨1, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages 1) ⟨1, "witness_evaluation", none⟩) :=
    foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ 1 (fold30 r 1) shape stepped
  rw [folded] at runs
  rw [pathAt30_low E member layout scripted (ℓ := 1) (by decide) (by decide) fused,
    List.append_nil] at shows
  obtain ⟨⟨start, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have game := Tier.game_of_shows _ shows start runs
  obtain ⟨-, -, -, ⟨-, -, block', position', pack', tail', v, linked, -, length, stride, degree,
    payload, pointed, valued⟩, -⟩ := accepts
  obtain ⟨-, start₁, start₂, -⟩ := starts30_of (tower) (tower30_shared member pub)
  rw [start₂, start₁] at payload
  rw [start₂] at pointed valued
  have result := game.symm.trans linked
  simp only [Game.pure.injEq, Option.map_some, Option.some.injEq, Prod.mk.injEq] at result
  obtain ⟨split, rfl⟩ := result
  exact ⟨payload,
    pointed.trans (packClaimIn_point 1 (Key30.level₂ r) _ _ split length stride degree).symm,
    valued⟩

end Root

section Level2

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message} {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "zeroth" =>
  Extract.offBatch o.β o.key o.openKey o.claim Key30.rootVars
    (And.left (Key30.root_sized r member)) 8 Key30.quotientDigits₀
    (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) o.block (Key30.rootDecode E r)
    Extract.Page.read Key30.mass (0 + 1) Key30.setupVars o.flat (Key30.Tower.scan shared)

local notation "first" =>
  Tier.pinned (Extract.liftBatch o.β₁ o.key₁ o.openKey₁ o.claim₁ Key30.vars₁
    (And.left (Key30.level₁_sized r member)) 16 Key30.quotientDigits
    (And.left (And.right (Key30.level₁_sized r member))) Key30.batch₁
    (And.left (And.right (And.right (Key30.level₁_sized r member)))) o.block₁ (Key30.decode₁ E r)
    Extract.Page.read Key30.mass₁ (Tier.finish zeroth + 1)) (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

local notation "second" =>
  Extract.liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) o.block₂ code₂
    Extract.Page.read 51 (Tier.finish first)

local notation "pathEnd" ℓ =>
  pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ

local notation "ranThrough" c =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (c + 1))
    (channelStart pub)) = Except.ok ()

include member layout scripted

/-- On a transcript that `Key30.Tower.accepts` accepts and that shows the fold challenges
`challengePack30` and the path `pathAt30` of level 2 on its last state, the point and the value of
the claim of level 3 at the wire message 236 are those of `note30`, when the claim of level 2 of
the wire message 166 is the claim of level 2 of the replay and the run has no stop up to and with
the `fused.end` of level 2: the checks of level 2 run on this path to the recorded
`(fused.point, witness_evaluation)` of the code, and the link `Tier.Linked` puts them in the claim
of level 3, with the commitment of the wire message 167 as its payload. `expanded`: the setup
prefix of level 2 exists. -/
theorem reads30_linked₂
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 2).setupCount).isSome)
    (claimed : (point.wire 166).data.claim₂ =
      packClaimIn 1 (Key30.level₂ r) (fused30 pub proof messages 1) (fused30 pub proof messages 2))
    (fused : ranThrough (fusedIndex pub.layout 2))
    (accepts : o.accepts shared Extract.Page.read point)
    (shows : Tier.Shows (second) (challengePack30 pub proof messages 2 (Key30.level₂ r))
      (pathEnd 2) 0 point) :
    (point.wire 236).data.claim₃.payload = (point.wire 167).data.commit₃ ∧
      (point.wire 236).data.claim₃.point =
        (note30 (E := E) r pub proof messages tLast eLast).claim₃.point ∧
      (point.wire 236).data.claim₃.value =
        (note30 (E := E) r pub proof messages tLast eLast).claim₃.value := by
  subst tower
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 2) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, at1, at2, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at1 at2
  have link : LinkFrame pub.ops 1 (fusedIndex pub.layout 1) 528 529 (fusedIndex pub.layout 2) := by
    rw [at1, at2]
    exact frames.pack₂
  have levels := levels30_of member layout scripted
  have game₁ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1) = true := (levels 1).game
  have game₂ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2) = true := (levels 2).game
  have drawn₂ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2).groups = true := (levels 2).drawn
  have found : pub.setupFor (fold30 r 2).setupCount = some (setup30 r pub 2) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have packed := (key30_packLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_self) before (layout30_fold r zMax rice 1) game₁
    link.pointAt link.openingsAt link.pointBefore link.openingsBefore link.pointAfter
    link.openingsAfter link.pointHeld link.openingsHeld link.pointFresh link.openingsFresh
    link.pointKept link.openingsKept (layout30_fold r zMax rice 2) (setup30 r pub 2)).2.2.2.2.2
  obtain ⟨fits, room, rowsFit, runs⟩ := key30_pack_before (E := E) member pub proof aligned
    (L := Key30.level₂ r) List.mem_cons_self (layout30_fold r zMax rice 2) game₂ drawn₂ before rfl
    found (basis E) basis_apply (challengePack30 pub proof messages 2 (Key30.level₂ r))
    (fun _ => rfl) 0
  obtain ⟨-, -, -, -, -, vars, batched, -⟩ := layout30_pack member (L := Key30.level₂ r)
    List.mem_cons_self (layout30_fold r zMax rice 2)
  have packed' : packStatementFor (E := E) (Key30.level₂ r).opening (setup30 r pub 2)
      (claimPointIn (fused30 pub proof messages 2) 2 0)
      (dataIn pub (fused30 pub proof messages 2) 2) .witness
      (rowsIn (fused30 pub proof messages 2) 2 (fold30 r 2))
      (claimsIn (fused30 pub proof messages 2) 2 (fold30 r 2)) =
      ((point.wire 166).data.claim₂).statement
        (Key.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).opening) := by
    rw [claimed]
    exact packed
  rw [packed', lifted_cast (β := basis E) vars batched (Key30.level₂_sized r member).1
    (Key30.level₂_sized r member).2.1 (Key30.level₂_sized r member).2.2.1] at runs
  have at₂ : pub.ops[fusedIndex pub.layout 2]? =
      some (.check ⟨2, "fused.end", none⟩ (.fused 2 (fold30 r 2))) := (levels 2).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2) ++
      [(.check ⟨2, "fused.end", none⟩ (.fused 2 (fold30 r 2)), fusedIndex pub.layout 2)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at₂]
    exact fused
  obtain ⟨i, a, e, shape⟩ := (levels 2).shape
  have folded : foldRunIn pub (fused30 pub proof messages 2) 2 (fold30 r 2) =
      some ((recordedIn (fused30 pub proof messages 2) ⟨2, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages 2) ⟨2, "witness_evaluation", none⟩) :=
    foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ 2 (fold30 r 2) shape stepped
  rw [folded] at runs
  rw [pathAt30_low E member layout scripted (ℓ := 2) (by decide) (by decide) fused,
    List.append_nil] at shows
  obtain ⟨-, ⟨start, -⟩, -⟩ := numbers30 _ shared
  have game := Tier.game_of_shows _ shows start runs
  obtain ⟨-, -, -, -, ⟨-, -, block', position', pack', tail', v, linked, -, length, stride, degree,
    payload, pointed, valued⟩, -⟩ := accepts
  obtain ⟨-, -, start₂, start₃, -⟩ := starts30_of _ shared
  rw [start₃, start₂] at payload
  rw [start₃] at pointed valued
  have result := game.symm.trans linked
  simp only [Game.pure.injEq, Option.map_some, Option.some.injEq, Prod.mk.injEq] at result
  obtain ⟨split, rfl⟩ := result
  exact ⟨payload,
    pointed.trans (packClaimIn_point 2 (Key30.level₃ r) _ _ split length stride degree).symm,
    valued⟩

end Level2

end NightstreamFPrime.Spec.Compression.Akita.Replay
