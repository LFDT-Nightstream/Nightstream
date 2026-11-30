import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Levels

/-! The prefix form of `Presents30` at a stage `k` from its named parts, for a row of `key30.aks`
(Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 9 with (136) and
Section 10.3).

- `presentsAt30Upto_of`: on a transcript whose answers of the stages up to `k` are `reply30` on
  the replay, with no stop before `limitAt k`, `PresentsAt30Upto k` holds when its readings
  `Reads30Upto k`, its response nonces and its work slots hold, and for each level whose first
  check stage is at most `k` the messages of the path of the code are the messages of the wire
  messages (`sent`). A level whose last check is before the next fold stage up to `k` is shown by
  its late form; the level in progress at `k` takes its `follows` as a named hypothesis. The
  weights of the stages 0 and 86 and the fold answer of the terminal are the readings of the
  replay. For `o := tower30 …` and `rfl` it is `Presents30Upto k`.

The first-stop argument uses it at the stage of the first stop: each level before the level of the
stop is complete, and the reject lemma of the check of the stop gives the `follows` of its level. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Bundle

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
  {tLast : ℕ → Rq Key30.terminal.innerDegree} {eLast : Rq Key30.terminal.innerDegree}

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Common.open128 Common.open128_fits :
    CodeSlot E → Option (Rq Key30.level₄.shape.innerDegree))

local notation "code₅" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₅.shape.innerDegree))

local notation "code₆" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₆.shape.innerDegree))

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

local notation "third" =>
  Tier.tensored (Extract.liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃
    (Common.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Common.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) o.block₃ code₃
    Extract.Page.read 51 (Tier.finish second)) (Common.Level.tail (Key30.level₃ r))

local notation "fourth" =>
  Tier.tensored (Extract.committedTrace (fold := Key30.level₄.fold) o.key₄ o.openKey₄ o.claim₄
    Key30.level₄.vars (And.left Key30.level₄_sized) Key30.level₄.batch
    (And.left (And.right Key30.level₄_sized)) o.block₄ code₄ Extract.Page.read 31
    (Tier.finish third)) Key30.level₄.tail

local notation "fifth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₅.fold) o.key₅ o.openKey₅ o.claim₅
    Key30.level₅.vars (And.left (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))
    Key30.level₅.batch
    (And.left (And.right (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))) o.block₅ code₅
    Extract.Page.read 53 (Common.Squared.operator (Key30.norm₅ r))
    (Common.Squared.limit (Key30.norm₅ r)) (Tier.finish fourth)) Key30.level₅.tail

local notation "sixth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₆.fold) o.key₆ o.openKey₆ o.claim₆
    Key30.level₆.vars
    (And.left (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))))
    Key30.level₆.batch
    (And.left (And.right (Key30.tails_sized Key30.level₆
      (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    o.block₆ code₆ Extract.Page.read 53 Key30.norm₆.operator Key30.norm₆.limit
    (Tier.finish fifth)) Key30.level₆.tail

local notation "pathEnd" ℓ =>
  pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k))
    (channelStart pub)) = Except.ok ()

include member layout scripted

/-- `PresentsAt30Upto k` for the tower `o = tower30 …` on a transcript whose answers of the
stages up to `k ≥ 1` are `reply30` on the replay, with no stop before `limitAt k`. Named parts:
the readings `reads`, the response nonces `nonce` and the work slots `work` up to `k`; for each
level `ℓ` with `first30 ℓ ≤ k`, `sentℓ`: each message of the path `pathAt30` of the code after its
draw `j ≤ k - first30 ℓ` is the message of `Extract.Page.read` at its index in the wire message
`first30 ℓ + j`; and for the level in progress (`k` before the next fold stage), `followsℓ`: its
checks follow this path before its draw `k - first30 ℓ + 1`. The levels whose last check is before
the next fold stage are shown by their late forms. `points`, `values`, `expanded`: the shape of
the public statement and the setup prefixes. Each fair decoder is from 28 slots or more. -/
theorem presentsAt30Upto_of
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (long : 587 ≤ point.rest.length) {k : ℕ} (early : 1 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j ≤ k, j < 587 → point.reply j = some (replyAt j)) (ran : ranTo k)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (reads : Reads30Upto pub proof messages tLast eLast k fun j => (point.wire j).data)
    (nonce : ∀ j < 8, starts30.getD j 0 ≤ k →
      (((point.wire (starts30.getD j 0)).nonce : ℕ) < Extract.responseTries ↔
        StepOk pub proof messages ((nonceIndices30 r).getD j 0)))
    (work : ∀ j ≤ k, j < 587 → ∀ reply, point.reply j = some reply →
      (reply none ∈ Extract.workZeros (CodeSlot E) (bits30.flatten.getD j 0) ↔
        StepOk pub proof messages ((workIndices30 r).getD j 0)))
    (sent₀ : 2 ≤ k → ∀ j ≤ k - 2, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 0) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (2 + j)) i = m)
    (sent₁ : 88 ≤ k → ∀ j ≤ k - 88, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 1) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (88 + j)) i = m)
    (sent₂ : 167 ≤ k → ∀ j ≤ k - 167, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 2) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (167 + j)) i = m)
    (sent₃ : 237 ≤ k → ∀ j ≤ k - 237, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 3) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (237 + j)) i = m)
    (sent₄ : 320 ≤ k → ∀ j ≤ k - 320, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 4) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (320 + j)) i = m)
    (sent₅ : 399 ≤ k → ∀ j ≤ k - 399, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 5) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (399 + j)) i = m)
    (sent₆ : 493 ≤ k → ∀ j ≤ k - 493, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 6) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (493 + j)) i = m)
    (follows₀ : 2 ≤ k → k < 86 → Extract.Follows ((zeroth).check (point.wire 1)
      (challenge30₀ r pub proof messages) 0) (pathEnd 0) (k - 2))
    (follows₁ : 88 ≤ k → k < 166 → Extract.Follows ((first).check (point.wire 87)
      (challenge30₁ r pub proof messages) 0) (pathEnd 1) (k - 88))
    (follows₂ : 167 ≤ k → k < 236 → Extract.Follows ((second).check (point.wire 166)
      (challengePack30 pub proof messages 2 (Key30.level₂ r)) 0) (pathEnd 2) (k - 167))
    (follows₃ : 237 ≤ k → k < 319 → Extract.Follows ((third).check (point.wire 236)
      (challengePack30 pub proof messages 3 (Key30.level₃ r)) 0) (pathEnd 3) (k - 237))
    (follows₄ : 320 ≤ k → k < 398 → Extract.Follows ((fourth).check (point.wire 319)
      (challengeTrace pub proof messages 4 Key30.level₄) 0) (pathEnd 4) (k - 320))
    (follows₅ : 399 ≤ k → k < 492 → Extract.Follows ((fifth).check (point.wire 398)
      (challengeTrace pub proof messages 5 Key30.level₅) 0) (pathEnd 5) (k - 399))
    (follows₆ : 493 ≤ k → k < 586 → Extract.Follows ((sixth).check (point.wire 492)
      (challengeTrace pub proof messages 6 Key30.level₆) 0) (pathEnd 6) (k - 493))
    :
    PresentsAt30Upto o shared pub proof messages tLast eLast k point := by
  obtain ⟨-, -, finished, -⟩ := zeroth30_numbers o shared
  have before : ∀ j < k, point.reply j = some (replyAt j) := fun j below =>
    answered j below.le (by omega)
  refine ⟨long, reads, nonce, work, ?_, fun late => ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    fun late => ?_⟩
  · subst tower
    exact reads30_weights member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL (by omega) (answered 0 (by omega) (by decide))
      (ranTo_mono pub proof messages (by omega) ran) _ rfl
  · subst tower
    exact reads30_weights₁ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL (by omega) (answered 86 late (by decide))
      (ranTo_mono pub proof messages (by omega) ran) _ finished
  · intro started
    subst tower
    by_cases late : 86 ≤ k
    · exact showsUpto30₀_late member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL slots injective long late inside before ran aligned points values
        (expanded 0) (reads.claim (by omega)) (sent₀ started)
    · exact showsUpto30₀ member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL slots injective long (by omega) inside before ran
        (follows₀ started (by omega)) (sent₀ started)
  · intro started
    subst tower
    by_cases late : 166 ≤ k
    · exact showsUpto30₁_late member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL slots injective₁ long late inside before ran aligned
        (expanded 1) (reads.claim₁ (by omega)) (sent₁ started)
    · exact showsUpto30₁ member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL slots injective₁ long started inside before ran
        (follows₁ started (by omega)) (sent₁ started)
  · intro started
    by_cases late : 236 ≤ k
    · exact showsUpto30₂_late member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₂ long late inside before ran aligned
        (expanded 2) (reads.claim₂ (by omega)) (sent₂ started)
    · exact showsUpto30₂ member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₂ long started inside before ran
        (follows₂ started (by omega)) (sent₂ started)
  · intro started
    by_cases late : 319 ≤ k
    · exact showsUpto30₃_late member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₃ long late inside before ran aligned
        (expanded 3) (reads.claim₃ (by omega)) (sent₃ started)
    · exact showsUpto30₃ member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₃ long started inside before ran
        (follows₃ started (by omega)) (sent₃ started)
  · intro started
    by_cases late : 398 ≤ k
    · exact showsUpto30₄_late member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₄ long late inside before ran aligned
        (expanded 4) (reads.claim₄ (by omega)) (sent₄ started)
    · exact showsUpto30₄ member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₄ long started inside before ran
        (follows₄ started (by omega)) (sent₄ started)
  · intro started
    by_cases late : 492 ≤ k
    · exact showsUpto30₅_late member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₅ long late inside before ran aligned
        (expanded 5) (reads.claim₅ (by omega)) (sent₅ started)
    · exact showsUpto30₅ member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₅ long started inside before ran
        (follows₅ started (by omega)) (sent₅ started)
  · intro started
    by_cases late : 586 ≤ k
    · exact showsUpto30₆_late member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₆ long late inside before ran aligned
        (expanded 6) (reads.claim₆ (by omega)) (sent₆ started)
    · exact showsUpto30₆ member layout scripted block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₆ long started inside before ran
        (follows₆ started (by omega)) (sent₆ started)
  · subst tower
    exact reads30_foldL member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL injectiveL (answered 586 late (by decide))
      (ranTo_mono pub proof messages (by omega) ran)

end Bundle

end NightstreamFPrime.Spec.Compression.Akita.Replay
