import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Upto

/-! The draws of the path of the code of each level of a row of `key30.aks` on a transcript whose
answers are `reply30` on the states of the replay before `limitAt` (Akita revision `d50f700`;
ePrint 2026/1983, revision of 2026-11-23, Section 10.3).

- `starts30_first`, `first30_ends`: the first check stage of each level is the stage after its
  fold stage, and the stage after its last draw is `ends30` of the level.
- `samples30`: each draw `j` of the path `pathAt30` of the level `ℓ` on the last state of the level,
  for `first30 ℓ + j` before the stage `k`, is `sample` of the view of the answer of the stage
  `first30 ℓ + j`, when the answers of the stages before `k` are `reply30` on the replay and the
  run has no stop before `limitAt k`. This is the hypothesis `drawn` of
  `Tier.showsUpto_of_follows` for the levels of `tower30`.
- `showsUpto30₀`: the root fold of `tower30` shows the fold challenges of the replay and is
  `Same (k - 2)` as `pathAt30` of the root on its last state, on such a transcript, when its
  checks follow this path (`Extract.Follows`) and each message of this path is the message of
  `Extract.Page.read` at its index in the wire message of its stage. These two conditions are
  what is left for the level. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix view)

open Replayer

/-- The first check stage of each level is the stage after its fold stage. -/
theorem starts30_first : ∀ ℓ : Fin 7, starts30.getD ℓ 0 + 1 = first30 ℓ := by
  decide

/-- The stage after the last draw of each level is `ends30` of the level. -/
theorem first30_ends : ∀ ℓ : Fin 7,
    first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 = ends30.getD ℓ 0 := by
  decide

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}
  (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message} {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k))
    (channelStart pub)) = Except.ok ()

include member layout scripted

/-- Each draw `j` of the path `pathAt30` of the level `ℓ` on the last state of the level, with
`first30 ℓ + j < k`, is `sample` of the view of the answer of the stage `first30 ℓ + j`, when
the answers of the stages before `k` are `reply30` on the replay and the run has no stop before
`limitAt k`. Each fair decoder is from 28 slots or more. -/
theorem samples30 (slots : 28 ≤ Fintype.card Coord) {k : ℕ} (inside : k ≤ 587) (ℓ : Fin 7)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k) :
    ∀ j < k - first30 ℓ, ∀ (C : Type) (c : C),
      (Extract.draws
        (pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ))[j]? =
          some (Move.draw c) →
      ∀ reply, point.reply (first30 ℓ + j) = some reply →
        ∀ (finite : Fintype C) (nonempty : Nonempty C),
          @Extract.sample (Coord → CodeSlot E) _ C finite nonempty (view reply) = c := by
  intro j below C c at_ reply found finite nonempty
  rw [draws_pathAt30, List.getElem?_map] at at_
  obtain ⟨d, drawn, same⟩ := Option.map_eq_some_iff.mp at_
  injection same with types values
  subst types
  obtain rfl := eq_of_heq values
  have counted : j < (draws30 r ℓ).length := (List.getElem?_eq_some_iff.mp drawn).1
  have early : first30 ℓ + j < 587 := by omega
  have stage : stage30 (first30 ℓ + j) = .draw ℓ j := by
    have kind := stage30_draw (first30 ℓ + j) early ℓ (by have := starts30_first ℓ; omega)
      (by have := first30_ends ℓ; have := draws30_length member ℓ; omega)
    rwa [Nat.add_sub_cancel_left] at kind
  obtain ⟨reply', found', sampled⟩ := reads30_draw member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL slots early stage drawn (answered _ (by omega))
    (ranTo_mono pub proof messages (by omega) ran)
    (limitAt30_draws member layout scripted ℓ counted)
  obtain rfl : reply' = reply := Option.some.inj (found'.symm.trans found)
  rw [Subsingleton.elim finite (spaceFintype E d)]
  exact sampled

section Root

variable [DecidableEq E]

local notation "tower" =>
  tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

local notation "zeroth" =>
  Extract.offBatch (Key30.Tower.β tower) (Key30.Tower.key tower) (Key30.Tower.openKey tower)
    (Key30.Tower.claim tower) Key30.rootVars (And.left (Key30.root_sized r member)) 8
    Key30.quotientDigits₀ (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) (Key30.Tower.block tower)
    (Key30.rootDecode E r) Extract.Page.read Key30.mass (0 + 1) Key30.setupVars
    (Key30.Tower.flat tower) (Key30.Tower.scan (tower30_shared member pub))

local notation "pathEnd" =>
  pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r 0)) r 0

/-- The root fold of `tower30` on a transcript whose answers of the stages before `k ≥ 2` are
`reply30` on the replay, with no stop before `limitAt k`: it shows the fold challenges
`challenge30₀` of the replay and is `Same (k - 2)` as `pathAt30` of the root on its last state,
when its checks follow this path before its draw `k - 1` and each message of this path after its
draw `j ≤ k - 2` is the message of `Extract.Page.read` at its index in the wire message
`2 + j`. -/
theorem showsUpto30₀ (slots : 28 ≤ Fintype.card Coord) (injective : Function.Injective block)
    (long : 587 ≤ point.rest.length) {k : ℕ} (early : 2 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (follows : Extract.Follows ((zeroth).check (point.wire 1) (challenge30₀ r pub proof messages)
      0) pathEnd (k - 2))
    (sent : ∀ j ≤ k - 2, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments pathEnd j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (2 + j)) i = m) :
    Tier.ShowsUpto (zeroth) (challenge30₀ r pub proof messages) pathEnd 0 point (k - 2) := by
  obtain ⟨start, costs, finish, -⟩ := zeroth30_numbers
    (tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586)
    (tower30_shared member pub)
  obtain ⟨reply, found, decoded⟩ := reads30_fold₀ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective (answered 1 (by omega))
    (ranTo_mono pub proof messages (by omega) ran)
  refine Tier.showsUpto_of_follows (point := point) (path := pathEnd) (n := k - 2)
    (by rw [finish]; omega)
    (by rw [costs, countDraws_pathAt30 E pub member]; decide) (by rw [start]; exact found)
    decoded (by rw [start]; exact follows) (fun j below C c at_ answer found' => ?_)
    (fun j le i M m at_ nonempty => ?_)
  · rw [start] at found'
    exact samples30 member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      slots inside 0 answered ran j below C c at_ answer found'
  · rw [start]
    exact sent j le i M m at_ nonempty

end Root

end NightstreamFPrime.Spec.Compression.Akita.Replay
