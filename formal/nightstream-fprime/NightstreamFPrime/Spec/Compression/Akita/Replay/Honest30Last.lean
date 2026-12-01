import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Fused

/-! A first stop at the last check of the levels 1 and 2 of the replay of the bytes of given wire
messages of a row of `key30.aks` is impossible (Akita revision `d50f700`, `verify_fold` of
`fold/mod.rs`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, step 4 with (132), and
Section 10.3).

- `fused30₁_passes`, `fused30₂_passes`: on a transcript of `tower30` that `Key30.Tower.accepts`
  accepts, whose wire messages are `wires` and whose answers are `reply30` on the replay of the
  bytes `bytesOf30`, the step of the `fused.end` of level 1 (527) and of level 2 (747) passes after
  a run with no stop before it. At a reject, `foldRunIn` is `none` on the state before the
  `fused.end` (`foldRunIn_of_reject`), so the checks of the level for the claim of the replay
  (`reads30Upto_bytes`) end in `none` on the path of the fold of the code
  (`key30_level1_before`, `key30_pack_before`). `fold30_game` with `showsUpto30₁`,
  `showsUpto30₂` at the stage of the last draw of the fold then gives the game of the level
  `pure none`, and the link of the level in `accepts` needs `some`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Last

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

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "second" =>
  Extract.liftFold (Key30.Tower.β₂ tower) (Key30.Tower.key₂ tower) (Key30.Tower.openKey₂ tower)
    (Key30.Tower.claim₂ tower) (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) (Key30.Tower.block₂ tower)
    code₂ Extract.Page.read 51 (Tier.finish (first))

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

include member layout scripted fit

/-- A first stop at the `fused.end` of level 1 (527) is impossible: on the bytes `bytesOf30` of
the wire messages `wires` and a transcript of `tower30` that `Key30.Tower.accepts` accepts, whose
wire messages up to 587 are `wires` and whose answers before 587 are `reply30` on the replay, the
step at 527 passes after a run with no stop before it. Named hypotheses: those of
`reads30Upto_bytes` at the stage 165, with the plain rounds in the first-stop form
`SummedBefore30`. -/
theorem fused30₁_passes (slots : 28 ≤ Fintype.card Coord)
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
    StepsPass30 pub placedProof placedMsgs [527] := by
  intro i inside before
  obtain rfl : i = 527 := List.mem_singleton.mp inside
  have levels := levels30_of member layout scripted
  have fusedAt : fusedIndex pub.layout 1 = 527 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.1
  rw [← fusedAt] at before ⊢
  intro op at_
  have at₁ : pub.ops[fusedIndex pub.layout 1]? =
      some (.check ⟨1, "fused.end", none⟩ (.fused 1 (fold30 r 1))) := (levels 1).at_
  rw [at₁] at at_
  cases at_
  by_contra stopped
  obtain ⟨i, a, e, shape⟩ : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take
      (fusedIndex pub.layout 1)) 1 (fold30 r 1) i a e = true := (levels 1).shape
  have none_ : foldRunIn pub (fused30 pub placedProof placedMsgs 1) 1 (fold30 r 1) = none :=
    foldRunIn_of_reject pub placedProof placedMsgs _ (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ _ _ shape before stopped
  have ran := ranTo_of_fused30 member layout scripted (ℓ := 1) (by decide) (K := 165) (by decide)
    before
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
    (k := 165) (by decide) (fun j le => wired j (by omega))
    (fun j _ below => answered j below) ran points values expanded committed valued placed
    registered sent (summed 165 ran) accepts rfl rfl fits matrixed
  have claimed := reads.claim₁ (by decide)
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
  have game₀ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0) = true := (levels 0).game
  have game₁ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1) = true := (levels 1).game
  have drawn₁ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1).groups = true := (levels 1).drawn
  have found : pub.setupFor (fold30 r 1).setupCount = some (setup30 r pub 1) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp (expanded 1)
    simp [setup30, found]
  have rooted := (key30_offLink_before (E := E) pub placedProof member aligned before
    (layout30_fold r zMax rice 0) game₀ off.setup frame.prefixOne frame.valueOne
    (layout30_fold r zMax rice 1) frame.weights frame.setupAt frame.pointAt frame.openingsAt
    frame.setupBefore frame.pointBefore frame.openingsBefore frame.setupAfter frame.pointAfter
    frame.openingsAfter frame.setupHeld frame.pointHeld frame.openingsHeld frame.setupFresh
    frame.pointFresh frame.openingsFresh frame.setupKept frame.pointKept frame.openingsKept
    (setup30 r pub 1)).2
  obtain ⟨fits₁, room, rowsFit, runs⟩ := key30_level1_before (E := E) member pub placedProof
    aligned (layout30_fold r zMax rice 1) game₁ drawn₁ before rfl found (fun _ => basis E)
    (fun _ t => basis_apply t) (fun g i => challenge30₁ r pub placedProof placedMsgs ⟨g, i⟩)
    (fun k i => by simp only [challenge30₁, Equiv.symm_apply_apply]) 0
  obtain ⟨-, -, -, -, -, vars, batched, -⟩ :=
    layout30_level1 member (layout30_fold r zMax rice 1)
  have rooted' : batchStatementFor (E := E) (Key30.level₁ r) (setup30 r pub 1)
      (claimPointIn (fused30 pub placedProof placedMsgs 1) 1)
      (dataIn pub (fused30 pub placedProof placedMsgs 1) 1)
      key30Source₁ (rowsIn (fused30 pub placedProof placedMsgs 1) 1 (fold30 r 1))
      (claimsIn (fused30 pub placedProof placedMsgs 1) 1 (fold30 r 1)) =
      ((point.wire 87).data.claim₁).statement
        (fun g => Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape g))
        ⟨Setup.shared (flatOf (setup30 r pub 1)) (Key30.level₁ r).openDegree
            (Key30.level₁ r).openRank _ (Key30.level₁ r).openSetupCode,
          PathKey.ofSetup (flatOf (setup30 r pub 1)) (Key30.level₁ r).chain⟩ := by
    rw [claimed]
    exact rooted
  rw [rooted', batch_cast (β := fun _ => basis E) vars batched (Key30.level₁_sized r member).1
    (Key30.level₁_sized r member).2.1 (Key30.level₁_sized r member).2.2.1, none_] at runs
  have runs' : ((first).check (point.wire 87) (challenge30₁ r pub placedProof placedMsgs) 0).Runs
      (foldPathIn E pub (fused30 pub placedProof placedMsgs 1) 1 (fold30 r 1) (setup30 r pub 1)
        (fold30 r 1).vars (fold30 r 1).batch) none := runs
  obtain ⟨⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have game := fold30_game member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots (ℓ := 1) (by decide) (n := 77) (K := 165) (by decide) (by decide) before
    (fun j le => wired j (by omega)) (answered 165 (by decide)) start (by decide) finish
    (by decide) (by omega) rfl runs' (fun follows =>
      showsUpto30₁ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
        slots injective₁ long (k := 165) (by decide) (by decide) (fun j lt => answered j (by omega))
        ran follows
        (sent30 member layout scripted fit ran (wire := point.wire)
          (fun j le => wired j (by omega)) 1 (summed 165 ran 1 (by decide)) (by decide)))
  obtain ⟨-, -, -, ⟨-, -, block', position', pack', tail', v, linked, -⟩, -⟩ := accepts
  have contradiction := game.symm.trans linked
  cases contradiction

/-- A first stop at the `fused.end` of level 2 (747) is impossible, as `fused30₁_passes`: the
checks of level 2 for the claim of the replay end in `none` on the path of the fold of the code
(`key30_pack_before` with the link `key30_packLink_before`), and `showsUpto30₂` at the stage 235
gives the game of level 2 `pure none`. -/
theorem fused30₂_passes (slots : 28 ≤ Fintype.card Coord)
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
    StepsPass30 pub placedProof placedMsgs [747] := by
  intro i inside before
  obtain rfl : i = 747 := List.mem_singleton.mp inside
  have levels := levels30_of member layout scripted
  have fusedAt : fusedIndex pub.layout 2 = 747 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.2.1
  rw [← fusedAt] at before ⊢
  intro op at_
  have at₂ : pub.ops[fusedIndex pub.layout 2]? =
      some (.check ⟨2, "fused.end", none⟩ (.fused 2 (fold30 r 2))) := (levels 2).at_
  rw [at₂] at at_
  cases at_
  by_contra stopped
  obtain ⟨i, a, e, shape⟩ : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take
      (fusedIndex pub.layout 2)) 2 (fold30 r 2) i a e = true := (levels 2).shape
  have none_ : foldRunIn pub (fused30 pub placedProof placedMsgs 2) 2 (fold30 r 2) = none :=
    foldRunIn_of_reject pub placedProof placedMsgs _ (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ _ _ shape before stopped
  have ran := ranTo_of_fused30 member layout scripted (ℓ := 2) (by decide) (K := 235) (by decide)
    before
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
    (k := 235) (by decide) (fun j le => wired j (by omega))
    (fun j _ below => answered j below) ran points values expanded committed valued placed
    registered sent (summed 235 ran) accepts rfl rfl fits matrixed
  have claimed := reads.claim₂ (by decide)
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, at1, at2, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at1 at2
  have link : LinkFrame pub.ops 1 (fusedIndex pub.layout 1) 528 529 (fusedIndex pub.layout 2) := by
    rw [at1, at2]
    exact frames.pack₂
  have game₁ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1) = true := (levels 1).game
  have game₂ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2) = true := (levels 2).game
  have drawn₂ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2).groups = true := (levels 2).drawn
  have found : pub.setupFor (fold30 r 2).setupCount = some (setup30 r pub 2) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp (expanded 2)
    simp [setup30, found]
  have packed := (key30_packLink_before (E := E) pub placedProof member aligned
    (pair := List.mem_cons_self) before (layout30_fold r zMax rice 1) game₁
    link.pointAt link.openingsAt link.pointBefore link.openingsBefore link.pointAfter
    link.openingsAfter link.pointHeld link.openingsHeld link.pointFresh link.openingsFresh
    link.pointKept link.openingsKept (layout30_fold r zMax rice 2) (setup30 r pub 2)).2.2.2.2.2
  obtain ⟨fits₂, room, rowsFit, runs⟩ := key30_pack_before (E := E) member pub placedProof aligned
    (L := Key30.level₂ r) List.mem_cons_self (layout30_fold r zMax rice 2) game₂ drawn₂ before rfl
    found (basis E) basis_apply (challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r))
    (fun _ => rfl) 0
  obtain ⟨-, -, -, -, -, vars, batched, -⟩ := layout30_pack member (L := Key30.level₂ r)
    List.mem_cons_self (layout30_fold r zMax rice 2)
  have packed' : packStatementFor (E := E) (Key30.level₂ r).opening (setup30 r pub 2)
      (claimPointIn (fused30 pub placedProof placedMsgs 2) 2 0)
      (dataIn pub (fused30 pub placedProof placedMsgs 2) 2) .witness
      (rowsIn (fused30 pub placedProof placedMsgs 2) 2 (fold30 r 2))
      (claimsIn (fused30 pub placedProof placedMsgs 2) 2 (fold30 r 2)) =
      ((point.wire 166).data.claim₂).statement
        (Key.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).opening) := by
    rw [claimed]
    exact packed
  rw [packed', lifted_cast (β := basis E) vars batched (Key30.level₂_sized r member).1
    (Key30.level₂_sized r member).2.1 (Key30.level₂_sized r member).2.2.1, none_] at runs
  have runs' : ((second).check (point.wire 166)
      (challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r)) 0).Runs
      (foldPathIn E pub (fused30 pub placedProof placedMsgs 2) 2 (fold30 r 2) (setup30 r pub 2)
        (fold30 r 2).vars (fold30 r 2).batch) none := runs
  obtain ⟨-, ⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have game := fold30_game member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots (ℓ := 2) (by decide) (n := 68) (K := 235) (by decide) (by decide) before
    (fun j le => wired j (by omega)) (answered 235 (by decide)) start (by decide) finish
    (by decide) (by omega) rfl runs' (fun follows =>
      showsUpto30₂ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
        (tower) (tower30_shared member pub) rfl slots injective₂ long (k := 235) (by decide)
        (by decide) (fun j lt => answered j (by omega)) ran follows
        (sent30 member layout scripted fit ran (wire := point.wire)
          (fun j le => wired j (by omega)) 2 (summed 235 ran 2 (by decide)) (by decide)))
  obtain ⟨-, -, -, -, ⟨-, -, block', position', pack', tail', v, linked, -⟩, -⟩ := accepts
  have contradiction := game.symm.trans linked
  cases contradiction

end Last

end NightstreamFPrime.Spec.Compression.Akita.Replay
