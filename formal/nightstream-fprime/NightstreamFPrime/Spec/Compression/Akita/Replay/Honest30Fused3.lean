import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Last

/-! A first stop at the `fused.end` of the levels 3 to 6 of the replay of the bytes of given wire
messages of a row of `key30.aks` is impossible (Akita revision `d50f700`, `verify_fold` of
`fold/mod.rs`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, step 4 with (132), step 0 and
Section 10.3).

- `foldRuns30₃` to `foldRuns30₆`: after a run with no stop before the `fused.end` of the level,
  the checks of the fold of the level in `tower30` (the level without the tensor reduction of its
  claim) for the claim of the replay run on the path of the fold of the code to the result of
  `foldRunIn` (`key30_pack_before`, `key30_trace_before`, `key30_traceSq_before` with their
  links). Also when the `fused.end` stops.
- `fused30₃_passes` to `fused30₆_passes`: the step of the `fused.end` at 949, 1204, 1509 and
  1812 passes after a run with no stop before it. At a reject the fold ends in `none`, so the
  checks of the level with the tensor reduction end in `none` on the same path
  (`Game.runs_bind_end`), and `fold30_game` gives the game of the level `pure none` against the
  link of the level in `accepts`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Runs

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message}
  {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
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
    Extract.Page.read Key30.mass₁ (Tier.finish (zeroth) + 1))
    (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

local notation "second" =>
  Extract.liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) o.block₂ code₂
    Extract.Page.read 51 (Tier.finish (first))

local notation "inner₃" =>
  Extract.liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃
    (Common.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Common.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) o.block₃ code₃
    Extract.Page.read 51 (Tier.finish (second))

local notation "third" => Tier.tensored (inner₃) (Common.Level.tail (Key30.level₃ r))

local notation "inner₄" =>
  Extract.committedTrace (fold := Key30.level₄.fold) o.key₄ o.openKey₄ o.claim₄
    Key30.level₄.vars (And.left Key30.level₄_sized) Key30.level₄.batch
    (And.left (And.right Key30.level₄_sized)) o.block₄ code₄ Extract.Page.read 31
    (Tier.finish (third))

local notation "fourth" => Tier.tensored (inner₄) Key30.level₄.tail

local notation "inner₅" =>
  Extract.committedTraceSq (fold := Key30.level₅.fold) o.key₅ o.openKey₅ o.claim₅
    Key30.level₅.vars (And.left (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))
    Key30.level₅.batch
    (And.left (And.right (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))) o.block₅ code₅
    Extract.Page.read 53 (Common.Squared.operator (Key30.norm₅ r))
    (Common.Squared.limit (Key30.norm₅ r)) (Tier.finish (fourth))

local notation "fifth" => Tier.tensored (inner₅) Key30.level₅.tail

local notation "inner₆" =>
  Extract.committedTraceSq (fold := Key30.level₆.fold) o.key₆ o.openKey₆ o.claim₆
    Key30.level₆.vars
    (And.left (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))))
    Key30.level₆.batch
    (And.left (And.right (Key30.tails_sized Key30.level₆
      (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    o.block₆ code₆ Extract.Page.read 53 Key30.norm₆.operator Key30.norm₆.limit
    (Tier.finish (fifth))

local notation "sixth" => Tier.tensored (inner₆) Key30.level₆.tail

local notation "beforeFused" ℓ =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ))
    (channelStart pub)) = Except.ok ()

local notation "foldResult" ℓ =>
  Option.map (fun x => (List.map Ext.into (Prod.fst x), (Ext.into (Prod.snd x) : E)))
    (foldRunIn pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ))

local notation "codePath" ℓ =>
  foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
    (Fold.vars (fold30 r ℓ)) (Fold.batch (fold30 r ℓ))

include member layout scripted

omit [Fintype Coord] [DecidableEq Coord] in
/-- After a run with no stop before the `fused.end` of level 3, the checks of the fold of level 3
of `tower30` for the claim of level 3 of the wire message 236, when it is the claim of the replay,
run on the path of the fold of the code to the result of `foldRunIn` (the game of
`key30_pack_before` with the link `key30_packLink_before` and the cast `lifted_cast`). -/
theorem foldRuns30₃
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 3).setupCount).isSome)
    (claimed : (point.wire 236).data.claim₃ =
      packClaimIn 2 (Key30.level₃ r) (fused30 pub proof messages 2) (fused30 pub proof messages 3))
    (before : beforeFused 3) :
    ((inner₃).check (point.wire 236) (challengePack30 pub proof messages 3 (Key30.level₃ r)) 0).Runs
      (codePath 3) (foldResult 3) := by
  subst tower
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, at2, at3, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at2 at3
  have link : LinkFrame pub.ops 2 (fusedIndex pub.layout 2) 748 749 (fusedIndex pub.layout 3) := by
    rw [at2, at3]
    exact frames.pack₃
  have levels := levels30_of member layout scripted
  have game₂ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2) = true := (levels 2).game
  have game₃ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) 3
      (fold30 r 3) = true := (levels 3).game
  have drawn₃ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) 3
      (fold30 r 3).groups = true := (levels 3).drawn
  have found : pub.setupFor (fold30 r 3).setupCount = some (setup30 r pub 3) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have packed := (key30_packLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_of_mem _ List.mem_cons_self) before (layout30_fold r zMax rice 2) game₂
    link.pointAt link.openingsAt link.pointBefore link.openingsBefore link.pointAfter
    link.openingsAfter link.pointHeld link.openingsHeld link.pointFresh link.openingsFresh
    link.pointKept link.openingsKept (layout30_fold r zMax rice 3) (setup30 r pub 3)).2.2.2.2.2
  obtain ⟨fits, room, rowsFit, runs⟩ := key30_pack_before (E := E) member pub proof aligned
    (L := Key30.level₃ r) (List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 3)
    game₃ drawn₃ before rfl found (basis E) basis_apply
    (challengePack30 pub proof messages 3 (Key30.level₃ r)) (fun _ => rfl) 0
  obtain ⟨-, -, -, -, -, vars, batched, -⟩ := layout30_pack member (L := Key30.level₃ r)
    (List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 3)
  have packed' : packStatementFor (E := E) (Key30.level₃ r).opening (setup30 r pub 3)
      (claimPointIn (fused30 pub proof messages 3) 3 0)
      (dataIn pub (fused30 pub proof messages 3) 3) .witness
      (rowsIn (fused30 pub proof messages 3) 3 (fold30 r 3))
      (claimsIn (fused30 pub proof messages 3) 3 (fold30 r 3)) =
      ((point.wire 236).data.claim₃).statement
        (Key.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).opening) := by
    rw [claimed]
    exact packed
  rw [packed', lifted_cast (β := basis E) vars batched (Key30.level₃_sized r member).1
    (Key30.level₃_sized r member).2.1 (Key30.level₃_sized r member).2.2.1] at runs
  exact runs

omit [Fintype Coord] [DecidableEq Coord] in
/-- `foldRuns30₃` for level 4 (the game of `key30_trace_before` with the link
`key30_traceLink_before` and the cast `trace_cast`); the link needs the step of the `tensor.end`
of the claim of level 3 (1012) before the `fused.end` of level 4. -/
theorem foldRuns30₄
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 4).setupCount).isSome)
    (claimed : (point.wire 319).data.claim₄ =
      traceClaimIn (fused30 pub proof messages 4) 3 Key30.level₄ Key30.quarters.1)
    (before : beforeFused 4) :
    ((inner₄).check (point.wire 319) (challengeTrace pub proof messages 4 Key30.level₄) 0).Runs
      (codePath 4) (foldResult 4) := by
  subst tower
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, at3, at4, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at3 at4
  have tensorBefore : TensorFrame pub.ops 3 (Key30.level₃ r).tail (fusedIndex pub.layout 3) 1012
      (fusedIndex pub.layout 4) := by
    rw [at3, at4]
    exact frames.tensor₄
  have levels := levels30_of member layout scripted
  have game₄ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4)) 4
      (fold30 r 4) = true := (levels 4).game
  have found : pub.setupFor (fold30 r 4).setupCount = some (setup30 r pub 4) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  obtain ⟨ranT, steppedT⟩ := before_step pub proof messages tensorBefore.at_
    (by rw [at4]; decide) before
  have link := (key30_traceLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_self)
    tensorBefore.rounds ranT steppedT tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 4) (by decide) (setup30 r pub 4)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_trace_before (E := E) member pub proof aligned
    (layout30_fold r zMax rice 4) game₄ before rfl found
    (challengeTrace pub proof messages 4 Key30.level₄) (fun _ => rfl) 0
  obtain ⟨-, -, -, -, vars, batched, -⟩ := layout30_trace (L := Key30.level₄) member
    List.mem_cons_self (layout30_fold r zMax rice 4)
  have before' : traceStatementFor (E := E) Key30.level₄.opening quarter (setup30 r pub 4)
      (traceValuesIn (fused30 pub proof messages 4) 4 (fold30 r 4))
      (dataIn pub (fused30 pub proof messages 4) 4) .witness
      (rowsIn (fused30 pub proof messages 4) 4 (fold30 r 4))
      (claimsIn (fused30 pub proof messages 4) 4 (fold30 r 4)) =
      ((point.wire 319).data.claim₄).statement
        (Key.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.opening) := by
    rw [claimed]
    exact link
  rw [before', trace_cast vars batched Key30.level₄_sized.1 Key30.level₄_sized.2.1] at runs
  exact runs

omit [Fintype Coord] [DecidableEq Coord] in
/-- `foldRuns30₃` for level 5 (the game of `key30_traceSq_before` with the link
`key30_traceLink_before` and the cast `trace_cast`). -/
theorem foldRuns30₅
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 5).setupCount).isSome)
    (claimed : (point.wire 398).data.claim₅ =
      traceClaimIn (fused30 pub proof messages 5) 4 Key30.level₅ Key30.quarters.2.1)
    (before : beforeFused 5) :
    ((inner₅).check (point.wire 398) (challengeTrace pub proof messages 5 Key30.level₅) 0).Runs
      (codePath 5) (foldResult 5) := by
  subst tower
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, at4, at5, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at4 at5
  have tensorBefore : TensorFrame pub.ops 4 Key30.level₄.tail (fusedIndex pub.layout 4) 1264
      (fusedIndex pub.layout 5) := by
    rw [at4, at5]
    exact frames.tensor₅
  have levels := levels30_of member layout scripted
  have game₅ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5)) 5
      (fold30 r 5) = true := (levels 5).game
  have found : pub.setupFor (fold30 r 5).setupCount = some (setup30 r pub 5) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  obtain ⟨ranT, steppedT⟩ := before_step pub proof messages tensorBefore.at_
    (by rw [at5]; decide) before
  have link := (key30_traceLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_of_mem _ List.mem_cons_self)
    tensorBefore.rounds ranT steppedT tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 5) (by decide) (setup30 r pub 5)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_traceSq_before (E := E) member pub proof aligned
    (listed := List.mem_cons_self) (layout30_fold r zMax rice 5) game₅ before rfl found
    (challengeTrace pub proof messages 5 Key30.level₅) (fun _ => rfl) 0
  obtain ⟨-, -, -, -, vars, batched, -⟩ := layout30_trace (L := Key30.level₅) member
    (List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 5)
  have before' : traceStatementFor (E := E) Key30.level₅.opening quarter (setup30 r pub 5)
      (traceValuesIn (fused30 pub proof messages 5) 5 (fold30 r 5))
      (dataIn pub (fused30 pub proof messages 5) 5) .witness
      (rowsIn (fused30 pub proof messages 5) 5 (fold30 r 5))
      (claimsIn (fused30 pub proof messages 5) 5 (fold30 r 5)) =
      ((point.wire 398).data.claim₅).statement
        (Key.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.opening) := by
    rw [claimed]
    exact link
  rw [before', trace_cast vars batched (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).1
    (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).2.1, (fold30_limits member).1] at runs
  exact runs

omit [Fintype Coord] [DecidableEq Coord] in
/-- `foldRuns30₃` for level 6 (the game of `key30_traceSq_before` with the link
`key30_traceLink_before` and the cast `trace_cast`). -/
theorem foldRuns30₆
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 6).setupCount).isSome)
    (claimed : (point.wire 492).data.claim₆ =
      traceClaimIn (fused30 pub proof messages 6) 5 Key30.level₆ Key30.quarters.2.2.1)
    (before : beforeFused 6) :
    ((inner₆).check (point.wire 492) (challengeTrace pub proof messages 6 Key30.level₆) 0).Runs
      (codePath 6) (foldResult 6) := by
  subst tower
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, -, at5, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at5 at6
  have tensorBefore : TensorFrame pub.ops 5 Key30.level₅.tail (fusedIndex pub.layout 5) 1566
      (fusedIndex pub.layout 6) := by
    rw [at5, at6]
    exact frames.tensor₆
  have levels := levels30_of member layout scripted
  have game₆ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6)) 6
      (fold30 r 6) = true := (levels 6).game
  have found : pub.setupFor (fold30 r 6).setupCount = some (setup30 r pub 6) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  obtain ⟨ranT, steppedT⟩ := before_step pub proof messages tensorBefore.at_
    (by rw [at6]; decide) before
  have link := (key30_traceLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
    tensorBefore.rounds ranT steppedT tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 6) (by decide) (setup30 r pub 6)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_traceSq_before (E := E) member pub proof aligned
    (listed := List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 6) game₆
    before rfl found (challengeTrace pub proof messages 6 Key30.level₆) (fun _ => rfl) 0
  obtain ⟨-, -, -, -, vars, batched, -⟩ := layout30_trace (L := Key30.level₆) member
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
    (layout30_fold r zMax rice 6)
  have before' : traceStatementFor (E := E) Key30.level₆.opening quarter (setup30 r pub 6)
      (traceValuesIn (fused30 pub proof messages 6) 6 (fold30 r 6))
      (dataIn pub (fused30 pub proof messages 6) 6) .witness
      (rowsIn (fused30 pub proof messages 6) 6 (fold30 r 6))
      (claimsIn (fused30 pub proof messages 6) 6 (fold30 r 6)) =
      ((point.wire 492).data.claim₆).statement
        (Key.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.opening) := by
    rw [claimed]
    exact link
  rw [before', trace_cast vars batched
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).1
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).2.1,
    (fold30_limits member).2] at runs
  exact runs

end Runs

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

/-- A first stop at the `fused.end` of level 3 (949) is impossible: the checks of level 3 for the
claim of the replay end in `none` on the path of the fold of the code (`foldRuns30₃` with the
reject `foldRunIn_of_reject`, then `Game.runs_bind_end`), and `showsUpto30₃` at the stage 299
gives the game of level 3 `pure none`. -/
theorem fused30₃_passes (slots : 28 ≤ Fintype.card Coord)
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
    StepsPass30 pub placedProof placedMsgs [949] := by
  intro i inside before
  obtain rfl : i = 949 := List.mem_singleton.mp inside
  have levels := levels30_of member layout scripted
  have fusedAt : fusedIndex pub.layout 3 = 949 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.2.2.1
  rw [← fusedAt] at before ⊢
  intro op at_
  have atL : pub.ops[fusedIndex pub.layout 3]? =
      some (.check ⟨3, "fused.end", none⟩ (.fused 3 (fold30 r 3))) := (levels 3).at_
  rw [atL] at at_
  cases at_
  by_contra stopped
  obtain ⟨i, a, e, shape⟩ : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take
      (fusedIndex pub.layout 3)) 3 (fold30 r 3) i a e = true := (levels 3).shape
  have none_ : foldRunIn pub (fused30 pub placedProof placedMsgs 3) 3 (fold30 r 3) = none :=
    foldRunIn_of_reject pub placedProof placedMsgs _ (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ _ _ shape before stopped
  have ran := ranTo_of_fused30 member layout scripted (ℓ := 3) (by decide) (K := 299) (by decide)
    before
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
    (k := 299) (by decide) (fun j le => wired j (by omega))
    (fun j _ below => answered j below) ran points values expanded committed valued placed
    registered sent (summed 299 ran) accepts rfl rfl fits matrixed
  have runs := foldRuns30₃ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
    blockL (tower) (tower30_shared member pub) rfl aligned (expanded 3) (reads.claim₃ (by decide))
    before
  rw [none_] at runs
  have runs' : ((third).check (point.wire 236) (challengePack30 pub placedProof placedMsgs 3
    (Key30.level₃ r)) 0).Runs
      (foldPathIn E pub (fused30 pub placedProof placedMsgs 3) 3 (fold30 r 3) (setup30 r pub 3)
        (fold30 r 3).vars (fold30 r 3).batch) none := Game.runs_bind_end runs rfl
  obtain ⟨-, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have game := fold30_game member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots (ℓ := 3) (by decide) (n := 62) (K := 299) (by decide) (by decide) before
    (fun j le => wired j (by omega)) (answered 299 (by decide)) start (by decide) finish
    (by decide) (by omega) rfl runs' (fun follows =>
      showsUpto30₃ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
        (tower) (tower30_shared member pub) rfl slots injective₃ long (k := 299) (by decide)
        (by decide) (fun j lt => answered j (by omega)) ran follows
        (sent30 member layout scripted fit ran (wire := point.wire)
          (fun j le => wired j (by omega)) 3 (summed 299 ran 3 (by decide)) (by decide)))
  obtain ⟨-, -, -, -, -, ⟨-, -, blk, pos, pck, θ, v, openPayload, linked, -⟩, -⟩ := accepts
  have contradiction := game.symm.trans linked
  cases contradiction

/-- A first stop at the `fused.end` of level 4 (1204) is impossible: the checks of level 4 for the
claim of the replay end in `none` on the path of the fold of the code (`foldRuns30₄` with the
reject `foldRunIn_of_reject`, then `Game.runs_bind_end`), and `showsUpto30₄` at the stage 379
gives the game of level 4 `pure none`. -/
theorem fused30₄_passes (slots : 28 ≤ Fintype.card Coord)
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
    StepsPass30 pub placedProof placedMsgs [1204] := by
  intro i inside before
  obtain rfl : i = 1204 := List.mem_singleton.mp inside
  have levels := levels30_of member layout scripted
  have fusedAt : fusedIndex pub.layout 4 = 1204 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.2.2.2.1
  rw [← fusedAt] at before ⊢
  intro op at_
  have atL : pub.ops[fusedIndex pub.layout 4]? =
      some (.check ⟨4, "fused.end", none⟩ (.fused 4 (fold30 r 4))) := (levels 4).at_
  rw [atL] at at_
  cases at_
  by_contra stopped
  obtain ⟨i, a, e, shape⟩ : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take
      (fusedIndex pub.layout 4)) 4 (fold30 r 4) i a e = true := (levels 4).shape
  have none_ : foldRunIn pub (fused30 pub placedProof placedMsgs 4) 4 (fold30 r 4) = none :=
    foldRunIn_of_reject pub placedProof placedMsgs _ (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ _ _ shape before stopped
  have ran := ranTo_of_fused30 member layout scripted (ℓ := 4) (by decide) (K := 379) (by decide)
    before
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
    (k := 379) (by decide) (fun j le => wired j (by omega))
    (fun j _ below => answered j below) ran points values expanded committed valued placed
    registered sent (summed 379 ran) accepts rfl rfl fits matrixed
  have runs := foldRuns30₄ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
    blockL (tower) (tower30_shared member pub) rfl aligned (expanded 4) (reads.claim₄ (by decide))
    before
  rw [none_] at runs
  have runs' : ((fourth).check (point.wire 319) (challengeTrace pub placedProof placedMsgs 4
    Key30.level₄) 0).Runs
      (foldPathIn E pub (fused30 pub placedProof placedMsgs 4) 4 (fold30 r 4) (setup30 r pub 4)
        (fold30 r 4).vars (fold30 r 4).batch) none := Game.runs_bind_end runs rfl
  obtain ⟨-, -, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have game := fold30_game member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots (ℓ := 4) (by decide) (n := 59) (K := 379) (by decide) (by decide) before
    (fun j le => wired j (by omega)) (answered 379 (by decide)) start (by decide) finish
    (by decide) (by omega) rfl runs' (fun follows =>
      showsUpto30₄ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
        (tower) (tower30_shared member pub) rfl slots injective₄ long (k := 379) (by decide)
        (by decide) (fun j lt => answered j (by omega)) ran follows
        (sent30 member layout scripted fit ran (wire := point.wire)
          (fun j le => wired j (by omega)) 4 (summed 379 ran 4 (by decide)) (by decide)))
  obtain ⟨-, -, -, -, -, -, ⟨-, -, blk, pos, pck, θ, v, openPayload, linked, -⟩, -⟩ := accepts
  have contradiction := game.symm.trans linked
  cases contradiction

/-- A first stop at the `fused.end` of level 5 (1509) is impossible: the checks of level 5 for the
claim of the replay end in `none` on the path of the fold of the code (`foldRuns30₅` with the
reject `foldRunIn_of_reject`, then `Game.runs_bind_end`), and `showsUpto30₅` at the stage 474
gives the game of level 5 `pure none`. -/
theorem fused30₅_passes (slots : 28 ≤ Fintype.card Coord)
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
    StepsPass30 pub placedProof placedMsgs [1509] := by
  intro i inside before
  obtain rfl : i = 1509 := List.mem_singleton.mp inside
  have levels := levels30_of member layout scripted
  have fusedAt : fusedIndex pub.layout 5 = 1509 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.2.2.2.2.1
  rw [← fusedAt] at before ⊢
  intro op at_
  have atL : pub.ops[fusedIndex pub.layout 5]? =
      some (.check ⟨5, "fused.end", none⟩ (.fused 5 (fold30 r 5))) := (levels 5).at_
  rw [atL] at at_
  cases at_
  by_contra stopped
  obtain ⟨i, a, e, shape⟩ : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take
      (fusedIndex pub.layout 5)) 5 (fold30 r 5) i a e = true := (levels 5).shape
  have none_ : foldRunIn pub (fused30 pub placedProof placedMsgs 5) 5 (fold30 r 5) = none :=
    foldRunIn_of_reject pub placedProof placedMsgs _ (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ _ _ shape before stopped
  have ran := ranTo_of_fused30 member layout scripted (ℓ := 5) (by decide) (K := 474) (by decide)
    before
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
    (k := 474) (by decide) (fun j le => wired j (by omega))
    (fun j _ below => answered j below) ran points values expanded committed valued placed
    registered sent (summed 474 ran) accepts rfl rfl fits matrixed
  have runs := foldRuns30₅ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
    blockL (tower) (tower30_shared member pub) rfl aligned (expanded 5) (reads.claim₅ (by decide))
    before
  rw [none_] at runs
  have runs' : ((fifth).check (point.wire 398) (challengeTrace pub placedProof placedMsgs 5
    Key30.level₅) 0).Runs
      (foldPathIn E pub (fused30 pub placedProof placedMsgs 5) 5 (fold30 r 5) (setup30 r pub 5)
        (fold30 r 5).vars (fold30 r 5).batch) none := Game.runs_bind_end runs rfl
  obtain ⟨-, -, -, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have game := fold30_game member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots (ℓ := 5) (by decide) (n := 75) (K := 474) (by decide) (by decide) before
    (fun j le => wired j (by omega)) (answered 474 (by decide)) start (by decide) finish
    (by decide) (by omega) rfl runs' (fun follows =>
      showsUpto30₅ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
        (tower) (tower30_shared member pub) rfl slots injective₅ long (k := 474) (by decide)
        (by decide) (fun j lt => answered j (by omega)) ran follows
        (sent30 member layout scripted fit ran (wire := point.wire)
          (fun j le => wired j (by omega)) 5 (summed 474 ran 5 (by decide)) (by decide)))
  obtain ⟨-, -, -, -, -, -, -, ⟨-, -, blk, pos, pck, θ, v, openPayload, linked, -⟩, -⟩ := accepts
  have contradiction := game.symm.trans linked
  cases contradiction

/-- A first stop at the `fused.end` of level 6 (1812) is impossible: the checks of level 6 for the
claim of the replay end in `none` on the path of the fold of the code (`foldRuns30₆` with the
reject `foldRunIn_of_reject`, then `Game.runs_bind_end`), and `showsUpto30₆` at the stage 568
gives the game of level 6 `pure none`. -/
theorem fused30₆_passes (slots : 28 ≤ Fintype.card Coord)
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
    StepsPass30 pub placedProof placedMsgs [1812] := by
  intro i inside before
  obtain rfl : i = 1812 := List.mem_singleton.mp inside
  have levels := levels30_of member layout scripted
  have fusedAt : fusedIndex pub.layout 6 = 1812 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.2.2.2.2.2
  rw [← fusedAt] at before ⊢
  intro op at_
  have atL : pub.ops[fusedIndex pub.layout 6]? =
      some (.check ⟨6, "fused.end", none⟩ (.fused 6 (fold30 r 6))) := (levels 6).at_
  rw [atL] at at_
  cases at_
  by_contra stopped
  obtain ⟨i, a, e, shape⟩ : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take
      (fusedIndex pub.layout 6)) 6 (fold30 r 6) i a e = true := (levels 6).shape
  have none_ : foldRunIn pub (fused30 pub placedProof placedMsgs 6) 6 (fold30 r 6) = none :=
    foldRunIn_of_reject pub placedProof placedMsgs _ (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ _ _ shape before stopped
  have ran := ranTo_of_fused30 member layout scripted (ℓ := 6) (by decide) (K := 568) (by decide)
    before
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
    (k := 568) (by decide) (fun j le => wired j (by omega))
    (fun j _ below => answered j below) ran points values expanded committed valued placed
    registered sent (summed 568 ran) accepts rfl rfl fits matrixed
  have runs := foldRuns30₆ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
    blockL (tower) (tower30_shared member pub) rfl aligned (expanded 6) (reads.claim₆ (by decide))
    before
  rw [none_] at runs
  have runs' : ((sixth).check (point.wire 492) (challengeTrace pub placedProof placedMsgs 6
    Key30.level₆) 0).Runs
      (foldPathIn E pub (fused30 pub placedProof placedMsgs 6) 6 (fold30 r 6) (setup30 r pub 6)
        (fold30 r 6).vars (fold30 r 6).batch) none := Game.runs_bind_end runs rfl
  obtain ⟨-, -, -, -, -, ⟨start, -, finish, -⟩⟩ := numbers30 (tower) (tower30_shared member pub)
  have game := fold30_game member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots (ℓ := 6) (by decide) (n := 75) (K := 568) (by decide) (by decide) before
    (fun j le => wired j (by omega)) (answered 568 (by decide)) start (by decide) finish
    (by decide) (by omega) rfl runs' (fun follows =>
      showsUpto30₆ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
        (tower) (tower30_shared member pub) rfl slots injective₆ long (k := 568) (by decide)
        (by decide) (fun j lt => answered j (by omega)) ran follows
        (sent30 member layout scripted fit ran (wire := point.wire)
          (fun j le => wired j (by omega)) 6 (summed 568 ran 6 (by decide)) (by decide)))
  obtain ⟨-, -, -, -, -, -, -, -, ⟨-, -, blk, pos, pck, θ, v, linked, -⟩, -⟩ := accepts
  have contradiction := game.symm.trans linked
  cases contradiction

end Checks

end NightstreamFPrime.Spec.Compression.Akita.Replay
