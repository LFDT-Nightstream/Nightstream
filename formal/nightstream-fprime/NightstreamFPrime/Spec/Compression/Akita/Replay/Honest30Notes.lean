import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Exists
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Sent

/-! Theorem A of the join for a row of `key30.aks` with the data of the wire messages of its
transcript (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 9 with
(136) and Section 10.3; `Replay/Join30Exists.lean`).

- `exists_presentsAt30_notes`: `exists_presentsAt30`, restated from its proof, with the data of
  each wire message of the transcript: `note30` of the replay, and the nonce 0.
- `exists_presents30_sent`: for an accepted proof, a transcript of `tower30` presents its bytes
  and its wire messages have `Sent30`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix lastWire)

open Replayer

section Blocks

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {r : Key30.Row} {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)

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

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- `exists_presentsAt30` with the data of the wire messages of its transcript: for an accepted
proof of `layout30 r`, a transcript with `total ≥ 587` stages presents the bytes
(`PresentsAt30`), and each of its wire messages has the data `note30` of the replay and the
nonce 0. -/
theorem exists_presentsAt30_notes
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (slots : 28 ≤ Fintype.card Coord) (inside : 587 ≤ total) :
    ∃ point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total,
      PresentsAt30 o shared pub proof messages tLast eLast point ∧
        ∀ k, (point.wire k).data = note30 r pub proof messages tLast eLast ∧
          (point.wire k).nonce = 0 := by
  obtain ⟨scripted, ends, -, -⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  obtain ⟨-, -, finished, -, -⟩ := zeroth30_numbers o shared
  have work : ∀ k, ∃ slot : CodeSlot E,
      slot ∈ Extract.workZeros (CodeSlot E) (bits30.flatten.getD k 0) := fun k =>
    (Extract.exists_mem_workZeros_iff (CodeSlot E) _).mpr
      ((Nat.pow_le_pow_right (by decide) (bits30_le k)).trans Common.card_codeSlot)
  choose W worked using work
  obtain ⟨restR, weighed⟩ := Extract.exists_weights (Coord := Coord) (Slot := CodeSlot E)
    (Extract.exists_fair_field_family (E := E) (Index := Fin 3)
      (by rw [Fintype.card_fin]; omega)) (weights30 pub proof messages E) (W 0)
  obtain ⟨restB, weighedB⟩ := Extract.exists_weights (Coord := Coord) (Slot := CodeSlot E)
    (Extract.exists_fair_field_family (E := E) (Index := Fin 2)
      (by rw [Fintype.card_fin]; omega)) (weights30₁ pub proof messages E) (W 86)
  obtain ⟨sL, decodesL⟩ := slots30L (E := E) member layout accepted terminalSetup decoded
  obtain ⟨page, paged⟩ : ∃ page : Key30.Wire r E,
      page = ⟨note30 r pub proof messages tLast eLast, fun _ => (fun _ => 0, 0), 0⟩ := ⟨_, rfl⟩
  have pageData : page.data = note30 r pub proof messages tLast eLast := by rw [paged]
  have pageNonce : page.nonce = 0 := by rw [paged]
  obtain ⟨h0, first0, second0⟩ : ∃ h : (Option Coord → CodeSlot E) × Key30.Wire r E,
      h.1 = Extract.withWork (W 0) restR ∧ h.2 = page := ⟨(_, _), rfl, rfl⟩
  obtain ⟨h86, first86, second86⟩ : ∃ h : (Option Coord → CodeSlot E) × Key30.Wire r E,
      h.1 = Extract.withWork (W 86) restB ∧ h.2 = page := ⟨(_, _), rfl, rfl⟩
  obtain ⟨hL, firstL, secondL⟩ : ∃ h : (Option Coord → CodeSlot E) × Key30.Wire r E,
      h.1 = Extract.foldAnswer blockL sL (W 586) (fun _ => W 0) ∧ h.2 = page := ⟨(_, _), rfl, rfl⟩
  have field0 : h0.2.data = note30 r pub proof messages tLast eLast ∧ h0.2.nonce = 0 := by
    rw [second0]
    exact ⟨pageData, pageNonce⟩
  have field86 : h86.2.data = note30 r pub proof messages tLast eLast ∧ h86.2.nonce = 0 := by
    rw [second86]
    exact ⟨pageData, pageNonce⟩
  have fieldL : hL.2.data = note30 r pub proof messages tLast eLast ∧ hL.2.nonce = 0 := by
    rw [secondL]
    exact ⟨pageData, pageNonce⟩
  have flat : ∀ blocks : List (List ((Option Coord → CodeSlot E) × Key30.Wire r E)),
      (∀ l ∈ blocks, ∀ x ∈ l, x.2.data = note30 r pub proof messages tLast eLast ∧ x.2.nonce = 0) →
      ∀ x ∈ blocks.flatten, x.2.data = note30 r pub proof messages tLast eLast ∧ x.2.nonce = 0 :=
    fun blocks each x member => by
      obtain ⟨l, listed, inl⟩ := List.mem_flatten.mp member
      exact each l listed x inl
  have lastData : ∀ blocks : List (List ((Option Coord → CodeSlot E) × Key30.Wire r E)),
      (∀ l ∈ blocks, ∀ x ∈ l, x.2.data = note30 r pub proof messages tLast eLast ∧ x.2.nonce = 0) →
      (lastWire page blocks.flatten).data = note30 r pub proof messages tLast eLast :=
    fun blocks each => lastWire_all (fun wire => wire.data = note30 r pub proof messages tLast eLast)
      page _ pageData fun x member => (flat blocks each x member).1
  obtain ⟨b0, length0, fields0, worked0, shows0⟩ := block30_zeroth o shared pub proof messages
    tLast eLast layout accepted terminalSetup decoded points values (expanded 0) tower injective slots W
    (lastWire page [[h0]].flatten) (lastData _ (by
      simp only [List.mem_singleton, forall_eq]
      exact field0))
  obtain ⟨b1, length1, fields1, worked1, shows1⟩ := block30_first o shared pub proof messages
    tLast eLast layout accepted terminalSetup decoded (expanded 1) tower injective₁ slots W
    (lastWire page [[h0], b0, [h86]].flatten) (lastData _ (by
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
      exact ⟨field0, fields0, field86⟩))
  obtain ⟨b2, length2, fields2, worked2, shows2⟩ := block30_second o shared pub proof messages
    tLast eLast layout accepted terminalSetup decoded (expanded 2) tower injective₂ slots W
    (lastWire page [[h0], b0, [h86], b1].flatten) (lastData _ (by
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
      exact ⟨field0, fields0, field86, fields1⟩))
  obtain ⟨b3, length3, fields3, worked3, shows3⟩ := block30_third o shared pub proof messages
    tLast eLast layout accepted terminalSetup decoded (expanded 3) tower injective₃ slots W
    (lastWire page [[h0], b0, [h86], b1, b2].flatten) (lastData _ (by
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
      exact ⟨field0, fields0, field86, fields1, fields2⟩))
  obtain ⟨b4, length4, fields4, worked4, shows4⟩ := block30_fourth o shared pub proof messages
    tLast eLast layout accepted terminalSetup decoded (expanded 4) tower injective₄ slots W
    (lastWire page [[h0], b0, [h86], b1, b2, b3].flatten) (lastData _ (by
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
      exact ⟨field0, fields0, field86, fields1, fields2, fields3⟩))
  obtain ⟨b5, length5, fields5, worked5, shows5⟩ := block30_fifth o shared pub proof messages
    tLast eLast layout accepted terminalSetup decoded (expanded 5) tower injective₅ slots W
    (lastWire page [[h0], b0, [h86], b1, b2, b3, b4].flatten) (lastData _ (by
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
      exact ⟨field0, fields0, field86, fields1, fields2, fields3, fields4⟩))
  obtain ⟨b6, length6, fields6, worked6, shows6⟩ := block30_sixth o shared pub proof messages
    tLast eLast layout accepted terminalSetup decoded (expanded 6) tower injective₆ slots W
    (lastWire page [[h0], b0, [h86], b1, b2, b3, b4, b5].flatten) (lastData _ (by
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
      exact ⟨field0, fields0, field86, fields1, fields2, fields3, fields4, fields5⟩))
  have short : ([[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]].map List.length).sum ≤ total := by
    simp only [List.map_cons, List.map_nil, List.length_singleton, length0, length1, length2, length3, length4, length5, length6,
      List.sum_cons, List.sum_nil]
    omega
  have fields := flat [[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]] (by
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
      exact ⟨field0, fields0, field86, fields1, fields2, fields3, fields4, fields5, fields6, fieldL⟩)
  have lengthAll : ([[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]].flatten).length = 587 := by
    simp only [List.flatten_cons, List.flatten_nil, List.length_append, List.length_singleton,
      length0, length1, length2, length3, length4, length5, length6, List.length_nil]
  have chained : Chained (fun i (x : (Option Coord → CodeSlot E) × Key30.Wire r E) => x.1 none = W i) 0
      [[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]] := by
    refine ⟨fun i inside => ?_, fun i inside => ?_, fun i inside => ?_, fun i inside => ?_, fun i inside => ?_, fun i inside => ?_, fun i inside => ?_, fun i inside => ?_, fun i inside => ?_, fun i inside => ?_, trivial⟩
    · obtain rfl : i = 0 := by simpa using inside
      show h0.1 none = W _
      rw [first0]
      rfl
    · dsimp only
      rw [worked0 i inside]
      exact congrArg W (by simp only [List.length_singleton])
    · obtain rfl : i = 0 := by simpa using inside
      show h86.1 none = W _
      rw [first86]
      exact congrArg W (by simp only [List.length_singleton, length0])
    · dsimp only
      rw [worked1 i inside]
      exact congrArg W (by simp only [List.length_singleton, length0])
    · dsimp only
      rw [worked2 i inside]
      exact congrArg W (by simp only [List.length_singleton, length0, length1])
    · dsimp only
      rw [worked3 i inside]
      exact congrArg W (by simp only [List.length_singleton, length0, length1, length2])
    · dsimp only
      rw [worked4 i inside]
      exact congrArg W (by simp only [List.length_singleton, length0, length1, length2, length3])
    · dsimp only
      rw [worked5 i inside]
      exact congrArg W (by simp only [List.length_singleton, length0, length1, length2, length3, length4])
    · dsimp only
      rw [worked6 i inside]
      exact congrArg W (by simp only [List.length_singleton, length0, length1, length2, length3, length4, length5])
    · obtain rfl : i = 0 := by simpa using inside
      show hL.1 none = W _
      rw [firstL]
      exact congrArg W (by simp only [List.length_singleton, length0, length1, length2, length3, length4, length5, length6])
  have atR := ofBlocks_at page [] [h0] [b0, [h86], b1, b2, b3, b4, b5, b6, [hL]] short
  have at0 := ofBlocks_at page [[h0]] b0 [[h86], b1, b2, b3, b4, b5, b6, [hL]] short
  have at86 := ofBlocks_at page [[h0], b0] [h86] [b1, b2, b3, b4, b5, b6, [hL]] short
  have at1 := ofBlocks_at page [[h0], b0, [h86]] b1 [b2, b3, b4, b5, b6, [hL]] short
  have at2 := ofBlocks_at page [[h0], b0, [h86], b1] b2 [b3, b4, b5, b6, [hL]] short
  have at3 := ofBlocks_at page [[h0], b0, [h86], b1, b2] b3 [b4, b5, b6, [hL]] short
  have at4 := ofBlocks_at page [[h0], b0, [h86], b1, b2, b3] b4 [b5, b6, [hL]] short
  have at5 := ofBlocks_at page [[h0], b0, [h86], b1, b2, b3, b4] b5 [b6, [hL]] short
  have at6 := ofBlocks_at page [[h0], b0, [h86], b1, b2, b3, b4, b5] b6 [[hL]] short
  have atL := ofBlocks_at page [[h0], b0, [h86], b1, b2, b3, b4, b5, b6] [hL] [] short
  rw [show ([[h0]]).flatten.length = 1 by simp, length0] at at0
  rw [show ([[h0], b0]).flatten.length = 86 by simp [length0]] at at86
  rw [show ([[h0], b0, [h86]]).flatten.length = 87 by simp [length0], length1] at at1
  rw [show ([[h0], b0, [h86], b1]).flatten.length = 166 by simp [length0, length1], length2] at at2
  rw [show ([[h0], b0, [h86], b1, b2]).flatten.length = 236 by simp [length0, length1, length2], length3] at at3
  rw [show ([[h0], b0, [h86], b1, b2, b3]).flatten.length = 319 by simp [length0, length1, length2, length3], length4] at at4
  rw [show ([[h0], b0, [h86], b1, b2, b3, b4]).flatten.length = 398 by simp [length0, length1, length2, length3, length4], length5] at at5
  rw [show ([[h0], b0, [h86], b1, b2, b3, b4, b5]).flatten.length = 492 by simp [length0, length1, length2, length3, length4, length5], length6] at at6
  rw [show ([[h0], b0, [h86], b1, b2, b3, b4, b5, b6]).flatten.length = 586 by simp [length0, length1, length2, length3, length4, length5, length6]] at atL
  have wires := Prefix.wire_all (Prefix.ofBlocks page [[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]] short)
    (fun wire => wire.data = note30 r pub proof messages tLast eLast ∧ wire.nonce = 0) ⟨pageData, pageNonce⟩ fields
  have replyR : (Prefix.ofBlocks page [[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]] short).reply 0 = some h0.1 :=
    ((Extract.Prefix.reads_of_take atR.1 (List.cons_ne_nil _ _)).2 0 (Nat.succ_pos 0)).1
  have reply86 : (Prefix.ofBlocks page [[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]] short).reply 86 = some h86.1 :=
    ((Extract.Prefix.reads_of_take at86.1 (List.cons_ne_nil _ _)).2 0 (Nat.succ_pos 0)).1
  have replyL : (Prefix.ofBlocks page [[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]] short).reply 586 = some hL.1 :=
    ((Extract.Prefix.reads_of_take atL.1 (List.cons_ne_nil _ _)).2 0 (Nat.succ_pos 0)).1
  refine ⟨(Prefix.ofBlocks page [[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]] short), ⟨?_,
    Reads30.of_all pub proof messages tLast eLast fun k => (wires k).1, fun j _ => ?_,
    fun k below reply answered => ?_, ?_, ?_, shows0 _ at0.2 at0.1, shows1 _ at1.2 at1.1, shows2 _ at2.2 at2.1, shows3 _ at3.2 at3.1, shows4 _ at4.2 at4.1, shows5 _ at5.2 at5.1, shows6 _ at6.2 at6.1,
    ⟨hL.1, ?_, fun i => ?_⟩⟩, wires⟩
  · show 587 ≤ (List.flatten _).length
    rw [lengthAll]
  · refine iff_of_true ?_ (ok _)
    rw [(wires _).2]
    decide
  · refine iff_of_true ?_ (ok _)
    have inside' : k < ([[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]].flatten).length := by
      rw [lengthAll]
      exact below
    have entry := chained.getElem k inside'
    have found : reply = ([[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]].flatten)[k].1 := by
      have same : (Prefix.ofBlocks page _ short).reply k = _ := answered
      simp only [Prefix.reply, Prefix.ofBlocks, List.getElem?_eq_getElem inside', Option.map_some,
        Option.some.injEq] at same
      exact same.symm
    rw [found, entry, Nat.zero_add]
    exact worked k
  · exact weighed _ _ (replyR.trans (congrArg some first0))
  · refine weighedB _ _ ?_
    show (Prefix.ofBlocks page [[h0], b0, [h86], b1, b2, b3, b4, b5, b6, [hL]] short).reply (Tier.finish zeroth) = _
    rw [finished]
    exact reply86.trans (congrArg some first86)
  · subst tower
    exact replyL
  · subst tower
    show CodeSlot.kept64 (hL.1 (some (blockL i))) = _
    rw [firstL, Extract.foldAnswer_some injectiveL]
    exact decodesL i

end Blocks

section Accepts

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {r : Key30.Row} {member : r ∈ Key30.rows}
  (pub : Public) (proof : ByteArray)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- The guard of `Sent30`: for an accepted proof of `layout30 r` and each last blocks `tLast`,
`eLast` of the terminal, a transcript of `tower30` with `total ≥ 587` stages presents the bytes
(`Presents30`), and its wire messages have `Sent30`. The hypotheses are those of
`exists_presents30`. -/
theorem exists_presents30_sent (messages : Array Message)
    (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (slots : 28 ≤ Fintype.card Coord) {total : ℕ} (inside : 587 ≤ total) :
    ∃ point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total,
      Presents30 member pub proof messages tLast eLast block block₁ block₂ block₃ block₄ block₅
        block₆ blockL point ∧ Sent30 fun k => point.wire k := by
  obtain ⟨point, presents, notes⟩ := exists_presentsAt30_notes (E := E) (Coord := Coord) _
    (tower30_shared member pub) pub proof messages tLast eLast layout accepted terminalSetup decoded expanded points values rfl
    injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL slots
    inside
  exact ⟨point, presents, sent30_of_data fun k => (notes k).1⟩

end Accepts

end NightstreamFPrime.Spec.Compression.Akita.Replay
