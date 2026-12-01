import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Tensor

/-! A first stop at `tensor.opening` or at `tensor.end` of the claim of the levels 3 to 6 of the
replay of the bytes of given wire messages of a row of `key30.aks` is impossible (Akita revision
`d50f700`, the tensor reduction of `stages/tensor.rs`; ePrint 2026/1983, revision of 2026-11-23,
Figure 4, step 0, Sections 3.7, 5.2 and 10.3).

- `tensor30₃_passes` to `tensor30₆_passes`: on a transcript of `tower30` that
  `Key30.Tower.accepts` accepts, whose wire messages are `wires` and whose answers are `reply30`
  on the replay of the bytes `bytesOf30`, the steps of `tensor.opening` (954, 1209, 1514, 1817)
  and of `tensor.end` (1012, 1264, 1566, 1869) pass after a run with no stop before them
  (`tensorChecks30_passes` with the fold checks `foldRuns30ℓ` for the claim of
  `reads30Upto_bytes`, the prefix forms `showsUpto30ℓ` and the link of the level in
  `accepts`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Checks

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)
  {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "tower" =>
  tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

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
  Extract.offBatch (Key30.Tower.β tower) (Key30.Tower.key tower) (Key30.Tower.openKey tower)
    (Key30.Tower.claim tower) Key30.rootVars
    (And.left (Key30.root_sized r member)) 8 Key30.quotientDigits₀
    (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) (Key30.Tower.block tower)
      (Key30.rootDecode E r)
    Extract.Page.read Key30.mass (0 + 1) Key30.setupVars (Key30.Tower.flat tower) (Key30.Tower.scan
      (tower30_shared member pub))

local notation "first" =>
  Tier.pinned (Extract.liftBatch (Key30.Tower.β₁ tower) (Key30.Tower.key₁ tower)
    (Key30.Tower.openKey₁ tower) (Key30.Tower.claim₁ tower) Key30.vars₁
    (And.left (Key30.level₁_sized r member)) 16 Key30.quotientDigits
    (And.left (And.right (Key30.level₁_sized r member))) Key30.batch₁
    (And.left (And.right (And.right (Key30.level₁_sized r member)))) (Key30.Tower.block₁ tower)
      (Key30.decode₁ E r)
    Extract.Page.read Key30.mass₁ (Tier.finish (zeroth) + 1))
    (Batch.Pinned 0 (Key30.Tower.registry tower) (Key30.Tower.flat tower))
    (fun ω _ => Batch.pinBreak (Key30.Tower.key₁ tower) (Key30.Tower.openKey₁ tower) _ 0
      (Key30.Tower.reference tower) ω)

local notation "second" =>
  Extract.liftFold (Key30.Tower.β₂ tower) (Key30.Tower.key₂ tower) (Key30.Tower.openKey₂ tower)
    (Key30.Tower.claim₂ tower) (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) (Key30.Tower.block₂ tower)
      code₂
    Extract.Page.read 51 (Tier.finish (first))

local notation "inner₃" =>
  Extract.liftFold (Key30.Tower.β₃ tower) (Key30.Tower.key₃ tower) (Key30.Tower.openKey₃ tower)
    (Key30.Tower.claim₃ tower)
    (Common.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Common.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) (Key30.Tower.block₃ tower)
      code₃
    Extract.Page.read 51 (Tier.finish (second))

local notation "third" => Tier.tensored (inner₃) (Common.Level.tail (Key30.level₃ r))

local notation "inner₄" =>
  Extract.committedTrace (fold := Key30.level₄.fold) (Key30.Tower.key₄ tower) (Key30.Tower.openKey₄
    tower) (Key30.Tower.claim₄ tower)
    Key30.level₄.vars (And.left Key30.level₄_sized) Key30.level₄.batch
    (And.left (And.right Key30.level₄_sized)) (Key30.Tower.block₄ tower) code₄ Extract.Page.read 31
    (Tier.finish (third))

local notation "fourth" => Tier.tensored (inner₄) Key30.level₄.tail

local notation "inner₅" =>
  Extract.committedTraceSq (fold := Key30.level₅.fold) (Key30.Tower.key₅ tower)
    (Key30.Tower.openKey₅ tower) (Key30.Tower.claim₅ tower)
    Key30.level₅.vars (And.left (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))
    Key30.level₅.batch
    (And.left (And.right (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..))))
      (Key30.Tower.block₅ tower) code₅
    Extract.Page.read 53 (Common.Squared.operator (Key30.norm₅ r))
    (Common.Squared.limit (Key30.norm₅ r)) (Tier.finish (fourth))

local notation "fifth" => Tier.tensored (inner₅) Key30.level₅.tail

local notation "inner₆" =>
  Extract.committedTraceSq (fold := Key30.level₆.fold) (Key30.Tower.key₆ tower)
    (Key30.Tower.openKey₆ tower) (Key30.Tower.claim₆ tower)
    Key30.level₆.vars
    (And.left (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))))
    Key30.level₆.batch
    (And.left (And.right (Key30.tails_sized Key30.level₆
      (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    (Key30.Tower.block₆ tower) code₆ Extract.Page.read 53 Key30.norm₆.operator Key30.norm₆.limit
    (Tier.finish (fifth))

local notation "sixth" => Tier.tensored (inner₆) Key30.level₆.tail

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

include member layout scripted fit

/-- A first stop at `tensor.opening` (954) or at `tensor.end` (1012) of the claim of level 3 is
impossible: `tensorChecks30_passes` for the checks of level 3, with the fold checks of
`foldRuns30₃` for the claim of the replay at the stage 299 and `showsUpto30₃`. -/
theorem tensor30₃_passes (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (registered : Registered30 r pub) (sent : Sent30 wires)
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub)) :
    StepsPass30 pub placedProof placedMsgs [954, 1012] := by
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, at3, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at3
  obtain ⟨-, -, -, l3, -⟩ := last30_values member
  have frame : TensorFrame pub.ops 3 (tail30 r 3) (fusedIndex pub.layout 3) 1012 (last30 r 3) := by
    rw [at3, l3]
    exact frames.tensor₄
  obtain ⟨-, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have firstAt : (237 : ℕ) = first30 3 := rfl
  refine tensorChecks30_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots long wired answered aligned (ℓ := 3) (by decide) (tensorFits30_of member).1
    (T := third) (c := challengePack30 pub placedProof placedMsgs 3 (Key30.level₃ r)) start rfl
      finish (by decide) (by decide) rfl
    (G := (inner₃).check (point.wire 236) (challengePack30 pub placedProof placedMsgs 3
      (Key30.level₃ r)) 0) rfl
    (fun beforeF => ?_) (fun k early inside ran follows => ?_) (fun game => ?_) frame
  · have ran := ranTo_of_fused30 member layout scripted (ℓ := 3) (by decide) (K := 299) (by decide)
      beforeF
    have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
      block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
      slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
      (k := 299) (by decide) (fun j le => wired j (by omega))
      (fun j _ below => answered j below) ran points values expanded committed valued placed
      registered sent (summed 299 ran) accepts rfl rfl fits matrixed
    exact foldRuns30₃ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL (tower) (tower30_shared member pub) rfl aligned (expanded 3)
      (reads.claim₃ (by decide)) beforeF
  · rw [← firstAt] at early follows ⊢
    exact showsUpto30₃ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      (tower) (tower30_shared member pub) rfl slots injective₃ long (k := k) early (by omega)
      (fun j lt => answered j (by omega)) ran follows
      (sent30 member layout scripted fit ran (wire := point.wire)
        (fun j le => wired j (by omega)) 3 (summed k ran 3 (by rw [← firstAt]; exact early))
        (by rw [← firstAt]; exact early))
  · obtain ⟨-, -, -, -, -, ⟨-, -, blk, pos, pck, θ, v, openPayload, linked, -⟩, -⟩ := accepts
    cases game.symm.trans linked

/-- A first stop at `tensor.opening` (1209) or at `tensor.end` (1264) of the claim of level 4 is
impossible: `tensorChecks30_passes` for the checks of level 4, with the fold checks of
`foldRuns30₄` for the claim of the replay at the stage 379 and `showsUpto30₄`. -/
theorem tensor30₄_passes (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (registered : Registered30 r pub) (sent : Sent30 wires)
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub)) :
    StepsPass30 pub placedProof placedMsgs [1209, 1264] := by
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, at4, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at4
  obtain ⟨-, -, -, -, l4, -⟩ := last30_values member
  have frame : TensorFrame pub.ops 4 (tail30 r 4) (fusedIndex pub.layout 4) 1264 (last30 r 4) := by
    rw [at4, l4]
    exact frames.tensor₅
  obtain ⟨-, -, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have firstAt : (320 : ℕ) = first30 4 := rfl
  refine tensorChecks30_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots long wired answered aligned (ℓ := 4) (by decide) (tensorFits30_of
      member).2.1
    (T := fourth) (c := challengeTrace pub placedProof placedMsgs 4 Key30.level₄) start rfl finish
      (by decide) (by decide) rfl
    (G := (inner₄).check (point.wire 319) (challengeTrace pub placedProof placedMsgs 4
      Key30.level₄) 0) rfl
    (fun beforeF => ?_) (fun k early inside ran follows => ?_) (fun game => ?_) frame
  · have ran := ranTo_of_fused30 member layout scripted (ℓ := 4) (by decide) (K := 379) (by decide)
      beforeF
    have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
      block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
      slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
      (k := 379) (by decide) (fun j le => wired j (by omega))
      (fun j _ below => answered j below) ran points values expanded committed valued placed
      registered sent (summed 379 ran) accepts rfl rfl fits matrixed
    exact foldRuns30₄ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL (tower) (tower30_shared member pub) rfl aligned (expanded 4)
      (reads.claim₄ (by decide)) beforeF
  · rw [← firstAt] at early follows ⊢
    exact showsUpto30₄ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      (tower) (tower30_shared member pub) rfl slots injective₄ long (k := k) early (by omega)
      (fun j lt => answered j (by omega)) ran follows
      (sent30 member layout scripted fit ran (wire := point.wire)
        (fun j le => wired j (by omega)) 4 (summed k ran 4 (by rw [← firstAt]; exact early))
        (by rw [← firstAt]; exact early))
  · obtain ⟨-, -, -, -, -, -, ⟨-, -, blk, pos, pck, θ, v, openPayload, linked, -⟩, -⟩ := accepts
    cases game.symm.trans linked

/-- A first stop at `tensor.opening` (1514) or at `tensor.end` (1566) of the claim of level 5 is
impossible: `tensorChecks30_passes` for the checks of level 5, with the fold checks of
`foldRuns30₅` for the claim of the replay at the stage 474 and `showsUpto30₅`. -/
theorem tensor30₅_passes (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (registered : Registered30 r pub) (sent : Sent30 wires)
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub)) :
    StepsPass30 pub placedProof placedMsgs [1514, 1566] := by
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, -, at5, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at5
  obtain ⟨-, -, -, -, -, l5, -⟩ := last30_values member
  have frame : TensorFrame pub.ops 5 (tail30 r 5) (fusedIndex pub.layout 5) 1566 (last30 r 5) := by
    rw [at5, l5]
    exact frames.tensor₆
  obtain ⟨-, -, -, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have firstAt : (399 : ℕ) = first30 5 := rfl
  refine tensorChecks30_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots long wired answered aligned (ℓ := 5) (by decide) (tensorFits30_of
      member).2.2.1
    (T := fifth) (c := challengeTrace pub placedProof placedMsgs 5 Key30.level₅) start rfl finish
      (by decide) (by decide) rfl
    (G := (inner₅).check (point.wire 398) (challengeTrace pub placedProof placedMsgs 5
      Key30.level₅) 0) rfl
    (fun beforeF => ?_) (fun k early inside ran follows => ?_) (fun game => ?_) frame
  · have ran := ranTo_of_fused30 member layout scripted (ℓ := 5) (by decide) (K := 474) (by decide)
      beforeF
    have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
      block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
      slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
      (k := 474) (by decide) (fun j le => wired j (by omega))
      (fun j _ below => answered j below) ran points values expanded committed valued placed
      registered sent (summed 474 ran) accepts rfl rfl fits matrixed
    exact foldRuns30₅ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL (tower) (tower30_shared member pub) rfl aligned (expanded 5)
      (reads.claim₅ (by decide)) beforeF
  · rw [← firstAt] at early follows ⊢
    exact showsUpto30₅ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      (tower) (tower30_shared member pub) rfl slots injective₅ long (k := k) early (by omega)
      (fun j lt => answered j (by omega)) ran follows
      (sent30 member layout scripted fit ran (wire := point.wire)
        (fun j le => wired j (by omega)) 5 (summed k ran 5 (by rw [← firstAt]; exact early))
        (by rw [← firstAt]; exact early))
  · obtain ⟨-, -, -, -, -, -, -, ⟨-, -, blk, pos, pck, θ, v, openPayload, linked, -⟩, -⟩ := accepts
    cases game.symm.trans linked

/-- A first stop at `tensor.opening` (1817) or at `tensor.end` (1869) of the claim of level 6 is
impossible: `tensorChecks30_passes` for the checks of level 6, with the fold checks of
`foldRuns30₆` for the claim of the replay at the stage 568 and `showsUpto30₆`. -/
theorem tensor30₆_passes (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (registered : Registered30 r pub) (sent : Sent30 wires)
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub)) :
    StepsPass30 pub placedProof placedMsgs [1817, 1869] := by
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, -, -, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at6
  obtain ⟨-, -, -, -, -, -, l6⟩ := last30_values member
  have frame : TensorFrame pub.ops 6 (tail30 r 6) (fusedIndex pub.layout 6) 1869 (last30 r 6) := by
    rw [at6, l6]
    exact frames.tensorL
  obtain ⟨-, -, -, -, -, ⟨start, -, finish, -⟩⟩ := numbers30 (tower) (tower30_shared member pub)
  have firstAt : (493 : ℕ) = first30 6 := rfl
  refine tensorChecks30_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots long wired answered aligned (ℓ := 6) (by decide) (tensorFits30_of
      member).2.2.2
    (T := sixth) (c := challengeTrace pub placedProof placedMsgs 6 Key30.level₆) start rfl finish
      (by decide) (by decide) rfl
    (G := (inner₆).check (point.wire 492) (challengeTrace pub placedProof placedMsgs 6
      Key30.level₆) 0) rfl
    (fun beforeF => ?_) (fun k early inside ran follows => ?_) (fun game => ?_) frame
  · have ran := ranTo_of_fused30 member layout scripted (ℓ := 6) (by decide) (K := 568) (by decide)
      beforeF
    have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
      block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
      slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
      (k := 568) (by decide) (fun j le => wired j (by omega))
      (fun j _ below => answered j below) ran points values expanded committed valued placed
      registered sent (summed 568 ran) accepts rfl rfl fits matrixed
    exact foldRuns30₆ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL (tower) (tower30_shared member pub) rfl aligned (expanded 6)
      (reads.claim₆ (by decide)) beforeF
  · rw [← firstAt] at early follows ⊢
    exact showsUpto30₆ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      (tower) (tower30_shared member pub) rfl slots injective₆ long (k := k) early (by omega)
      (fun j lt => answered j (by omega)) ran follows
      (sent30 member layout scripted fit ran (wire := point.wire)
        (fun j le => wired j (by omega)) 6 (summed k ran 6 (by rw [← firstAt]; exact early))
        (by rw [← firstAt]; exact early))
  · obtain ⟨-, -, -, -, -, -, -, -, ⟨-, -, blk, pos, pck, θ, v, linked, -⟩, -⟩ := accepts
    cases game.symm.trans linked

end Checks

end NightstreamFPrime.Spec.Compression.Akita.Replay
