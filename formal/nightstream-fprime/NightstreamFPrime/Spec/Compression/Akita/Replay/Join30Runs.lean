import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Levels
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinRuns

/-! The draws, the paths and the checks of the levels of a row of `key30.aks`, for theorem A of
the join (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, Figure 6,
Section 8.2 and Section 9 with (132) to (134); `Replay/JoinRuns.lean` is the form of `key20.aks`).

- `setupCheck_draws`, `offloadCheck_draws`: Stage 3 draws at most once for each round, and the
  offloaded fold at most once for each bound of `Extract.offBatch`.
- `fits_stage3Path`, `fits_offloadPath`, `fits_offloadPathIn`: the path of the offloaded fold of
  the code fits 3 cells of a wire message.
- `energy30`: on the Euclidean route the energy of an accepted proof is at most `S_max` of the
  level. `leaves30`: the degrees of the range tree of each fold. `fits_path30`: the path
  `path30 ℓ` of the code fits the cells of `Key30.Wire` from the message 0.
- `Tier.exists_block30`: `Extract.Tier.exists_block` on `Key30.Wire` for the data `note`, the
  nonce 0 and the work slots `work`.
- `checks30_zeroth` to `checks30_sixth`: the checks of each level are drawable from the answers
  `Coord → CodeSlot E` for `28 ≤ |Coord|` and draw at most once for each bound of `Tier.costs`.
- `runs30_zeroth` to `runs30_sixth`: for each wire message with the claim of `note30`, the checks
  of the level of `tower30` for the fold challenges of the code run on `path30 ℓ` (the games of
  `Replay/ShapeKey30.lean`, as in `presents30_level1` to `presents30_level6`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix Packs)

open Replayer

section Draws

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]

/-- `setupCheck` draws at most once for each of its `ν` rounds. -/
theorem setupCheck_draws (ν : ℕ) (flat : Table) (weight : ℕ → E) (σ : E) :
    DrawsLe (setupCheck ν flat weight σ) ν := by
  unfold setupCheck
  refine (sumcheck_draws _ _ ν [] _).bind (m := 0) fun result => ?_
  rcases result with _ | ⟨ρ, final⟩
  · exact trivial
  · exact fun _ => DrawsLe.ite trivial trivial

/-- `offloadCheck` draws `foldDraws + ν` times at most: the draws of `foldCheck` and the rounds of
Stage 3. -/
theorem offloadCheck_draws (R : Reduction E) (b : ℕ) (support : ℕ → Prop) [DecidablePred support]
    (bin : Bool) (w : Table) (ν : ℕ) (flat : Table) (scan : SetupScan R ν flat) :
    DrawsLe (offloadCheck R b support bin w ν flat scan) (foldDraws R.vars b bin + ν) := by
  unfold offloadCheck
  refine ⟨by unfold foldDraws; omega, fun α => ⟨by unfold foldDraws; omega, fun τ0 =>
    ⟨by unfold foldDraws; omega, fun τ1 => ?_⟩⟩⟩
  refine ((rangeCheck_draws b R.vars support w _).bind (m := binDraws bin + (R.vars + 1 + ν))
    fun result => ?_).mono ?_
  · rcases result with _ | ⟨r, sClaim⟩
    · exact trivial
    · refine drawBin_draws bin _ fun ζ => ⟨by omega, fun γ => ?_⟩
      refine DrawsLe.mono ((sumcheck_draws _ _ R.vars [] _).bind (m := ν) fun ended => ?_)
        (by omega)
      rcases ended with _ | ⟨r2, final⟩
      · exact trivial
      · exact fun v σ => DrawsLe.ite ((setupCheck_draws ν flat _ σ).bind (m := 0) fun claim => by
          rcases claim with _ | claim <;> exact trivial) trivial
  · unfold foldDraws
    omega

end Draws

section Paths

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] {width cap slots : ℕ}

/-- The path of Stage 3 of the code fits from each message index. -/
theorem fits_stage3Path (two : 2 ≤ width) (wide : 3 ≤ width) (claim : Ext)
    (rounds : List (List Ext × Ext)) (value : Ext) {index : ℕ} (inside : index < slots) :
    Fits E width cap slots (stage3Path E claim rounds value) index (index + 1) :=
  (fits_plainPath two Ext.into 1 wide claim rounds inside).append
    (fits_recv inside ((Extract.Page.sends two).scalar _) (fits_nil le_rfl))

/-- The path of `offloadCheck` of the code fits from each message index: the two values after
the fused sum-check and the first message of Stage 3 are in the cells 0, 1 and 2. -/
theorem fits_offloadPath (two : 2 ≤ width) (wide : 4 ≤ width) (inside : 2 < slots)
    (vars batch low b : ℕ) (bin : Bool) (W : FoldWords) (wideLeaf : rangeLeaf b ≤ width)
    (narrowed : narrow width (W.stages.map Product.arity) 1 = true)
    (leaf : List (List Ext × Ext)) (claim : Ext) (finish : List Ext → FusedEnd) (σ : Ext)
    (setupRounds : List (List Ext × Ext)) (prefixValue : Ext) {index : ℕ} :
    Fits E width cap slots
      (offloadPath E vars batch low b bin W leaf claim finish σ setupRounds prefixValue) index
      3 := by
  unfold offloadPath
  refine fits_draw _ (fits_draw _ (fits_draw _ ((fits_treePath two Ext.into (by omega) _
    (fun _ _ _ _ => fits_leafPath two _ _ wideLeaf (by omega) _ _) _ _ _ _ _ narrowed).append ?_)))
  split
  · exact fits_nil (by omega)
  · refine (fits_binPath bin _).append (fits_draw _ ((fits_plainPath two Ext.into 2 wide claim
      W.rounds (by omega)).append (fits_recv (by omega) ((Extract.Page.sends two).scalar _)
        (fits_recv (by omega) ((Extract.Page.sends two).scalar _) ?_))))
    split
    · exact fits_nil (by omega)
    · exact fits_stage3Path two (by omega) σ setupRounds prefixValue inside

/-- The path of the offloaded fold of a level of the code fits from the message 0. -/
theorem fits_offloadPathIn (two : 2 ≤ width) (wide : 4 ≤ width) (inside : 2 < slots)
    (pub : Public) (s : Replayer) (level : ℕ) (F : Fold) (setup : Array Fq) (vars batch : ℕ)
    (narrowed : narrow width ((productStages F.logBasis).map (·.1)) 1 = true)
    (wideLeaf : rangeLeaf (2 ^ F.logBasis) ≤ width) :
    Fits E width cap slots (offloadPathIn E pub s level F setup vars batch) 0 3 := by
  have arities := productsIn_arity s level ((productStages F.logBasis).map (·.1))
  unfold offloadPathIn
  exact fits_offloadPath two wide inside _ _ _ _ _ _ wideLeaf
    (by rw [show (wordsIn s level F).stages = productsIn s level
      ((productStages F.logBasis).map (·.1)) from rfl, arities]; exact narrowed) _ _ _ _ _ _

end Paths

section Code

variable {pub : Public} {proof : ByteArray} {messages : Array Message} {r : Key30.Row}

/-- On the Euclidean route the energy `E_resp` of an accepted proof of `layout30 r` is at most
the cap `S_max` of the level. -/
theorem energy30 (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) (ℓ : Fin 7)
    (euclidean : (fold30 r ℓ).euclidean = true) :
    (normsIn (fused30 pub proof messages ℓ) ℓ).energy ≤ (fold30 r ℓ).limit := by
  obtain ⟨scripted, ends, -, levels⟩ := verifyProof_script30 member layout accepted
  obtain ⟨i, a, e, shape⟩ := (levels ℓ).shape
  have ran := foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ _ ℓ (fold30 r ℓ) shape (replay_ran pub proof messages
      (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 (levels ℓ).at_)
  cases fits : energyFits (normsIn (fused30 pub proof messages ℓ) ℓ).energy (fold30 r ℓ).limit
  · have none : foldRunIn pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) = none := by
      unfold foldRunIn
      cases pub.setupFor (fold30 r ℓ).setupCount with
      | none => rfl
      | some setup =>
          simp only [Option.bind_some, euclidean, ↓reduceIte]
          rw [foldRunSq_if, treeRun_normRun_none fits]
          rfl
    exact absurd (none.symm.trans ran) (by simp)
  · simp only [energyFits, Bool.and_eq_true, decide_eq_true_eq] at fits
    exact fits.1

/-- The degrees of the range tree and of its leaves of each fold of `layout30 r` are at most 8,
and the cap of each Euclidean fold is at most `3029804899`. -/
theorem leaves30 : ∀ r ∈ Key30.rows, ∀ ℓ : Fin 7,
    narrow 8 ((productStages (fold30 r ℓ).logBasis).map (·.1)) 1 = true ∧
      rangeLeaf (2 ^ (fold30 r ℓ).logBasis) ≤ 8 ∧ leafDegree (fold30 r ℓ).logBasis + 1 + 1 ≤ 8 ∧
      ((fold30 r ℓ).euclidean = true → (fold30 r ℓ).limit ≤ 3029804899) := by
  decide +kernel

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]

/-- The path of the code of each level of an accepted proof of `layout30 r` fits the cells of
`Key30.Wire` from the message 0. -/
theorem fits_path30 (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) (ℓ : Fin 7) :
    Fits E 8 3029804899 4 (path30 r pub proof messages E ℓ) 0 3 := by
  by_cases root : ℓ.val = 0
  · obtain rfl : ℓ = 0 := Fin.ext root
    obtain ⟨narrowed, wideLeaf, -, -⟩ := leaves30 r member 0
    rw [path30_zero]
    exact fits_offloadPathIn (by decide) (by decide) (by decide) pub _ _ _ _ _ _ narrowed wideLeaf
  · obtain ⟨narrowed, wideLeaf, wideNorm, small⟩ := leaves30 r member ℓ
    unfold path30
    dsimp only
    rw [ite_eq_right root]
    refine (fits_foldPathIn (by decide) (by decide) (by decide) pub _ ℓ (fold30 r ℓ) _ _ _
      narrowed wideLeaf wideNorm fun euclidean =>
        (energy30 member layout accepted terminalSetup decoded ℓ euclidean).trans
          (small euclidean)).append ?_
    exact fits_ite (fits_nil (by decide)) ((fits_tensoredPath (by decide) (by decide) _ _ _ _ _ _
      _ (by decide)).mono le_rfl (by decide))

end Code

section Block

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {r : Key30.Row}
  {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)] {Stmt Brk Wit Weak Result : Type}

omit [DecidableEq E] [Degree2 E] in
/-- The block of the stages of one level on `Key30.Wire` (`Extract.Tier.exists_block`): for a
path that fits the cells, checks that run on it from each wire message with the data `note`, are
drawable and draw at most once for each bound, and a fold answer `fold` that decodes to the
challenges `c`, a block of the stages of the level exists whose messages have the data `note` and
the nonce 0, whose answer `i` has the work slot `work (T.start + i)`, and such that each
transcript with `wire₀` before the stage `T.start` and the block from there shows `c` and the
path. -/
theorem Tier.exists_block30
    (T : Tier Block Ring Stmt Brk Wit Weak (Key30.Wire r E) Coord (CodeSlot E) Result Table)
    (reads : T.read = Extract.Page.read) (note : Key30.Note r E) (work : ℕ → CodeSlot E)
    {c : (b : Block) → Ring b} {path : List Move}
    (runs : ∀ wire : Key30.Wire r E, wire.data = note →
      ∃ result, (T.check wire c 0).Runs path result)
    (drawable : ∀ wire : Key30.Wire r E, Extract.Drawable (Coord → CodeSlot E) (T.check wire c 0))
    (draws : ∀ wire : Key30.Wire r E, DrawsLe (T.check wire c 0) T.costs.length)
    (packs : Packs E 8 3029804899 4 path 0) (fold : Option Coord → CodeSlot E)
    (worked : fold none = work T.start) (decoded : ∀ b, T.decode b (fold (T.block b)) = some (c b))
    (wire₀ : Key30.Wire r E) (data₀ : wire₀.data = note) :
    ∃ block : List ((Option Coord → CodeSlot E) × Key30.Wire r E),
      block.length = T.costs.length + 1 ∧ (∀ x ∈ block, x.2.data = note ∧ x.2.nonce = 0) ∧
      (∀ i (inside : i < block.length), block[i].1 none = work (T.start + i)) ∧
      ∀ {total : ℕ} (point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total),
        point.wire T.start = wire₀ → (point.rest.drop T.start).take (T.costs.length + 1) = block →
        Tier.Shows T c path 0 point := by
  obtain ⟨result, ran⟩ := runs wire₀ data₀
  obtain ⟨block, length, fields, head, later, presents⟩ := Extract.Tier.exists_block T reads wire₀
    fold decoded 0 ran (drawable wire₀) packs ((draws wire₀).runs ran)
    (fun i => work (T.start + 1 + i)) (fun _ => note) (fun _ => 0)
  have first : ∀ inside : 0 < block.length, block[0].1 = fold := by
    intro inside
    simpa [List.head?_eq_getElem?, List.getElem?_eq_getElem inside] using head
  refine ⟨block, length, fun x member => ?_, fun i inside => ?_, fun point wired taken => ?_⟩
  · obtain ⟨i, inside, rfl⟩ := List.getElem_of_mem member
    exact fields i inside
  · cases i with
    | zero => rw [first inside, worked, Nat.add_zero]
    | succ i =>
        rw [later i inside]
        exact congrArg work (by omega)
  · obtain ⟨-, -, -, presented, -⟩ := presents point wired taken
    have nonempty : block ≠ [] := List.ne_nil_of_length_pos (by omega)
    have reads := (Extract.Prefix.reads_of_take (point := point)
      (block := block) (by rw [length]; exact taken) nonempty).2 0 (by omega)
    rw [Nat.add_zero, first (by omega)] at reads
    exact ⟨⟨fold, reads.1, decoded⟩, presented⟩

end Block

/-- The numbers `μ` and `s_rel` of the levels 2 and 3 of each row are at most 28. -/
theorem vars30_le : ∀ r ∈ Key30.rows, (Key30.level₂ r).vars ≤ 28 ∧ (Key30.level₂ r).batch ≤ 28 ∧
    (Key30.level₃ r).vars ≤ 28 ∧ (Key30.level₃ r).batch ≤ 28 := by
  decide +kernel

section Checks

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {r : Key30.Row} {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)

local notation "code₂" =>
  (CodeSlot.open Key20.open64 Key20.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Key20.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Key20.open64 Key20.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Key20.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Key20.open128 Key20.open128_fits :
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
  Extract.liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Key20.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Key20.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) o.block₂ code₂
    Extract.Page.read 51 (Tier.finish first)

local notation "third" =>
  Tier.tensored (Extract.liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃
    (Key20.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Key20.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) o.block₃ code₃
    Extract.Page.read 51 (Tier.finish second)) (Key20.Level.tail (Key30.level₃ r))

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
    Extract.Page.read 53 (Key20.Squared.operator (Key30.norm₅ r))
    (Key20.Squared.limit (Key30.norm₅ r)) (Tier.finish fourth)) Key30.level₅.tail

local notation "sixth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₆.fold) o.key₆ o.openKey₆ o.claim₆
    Key30.level₆.vars
    (And.left (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))))
    Key30.level₆.batch
    (And.left (And.right (Key30.tails_sized Key30.level₆
      (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    o.block₆ code₆ Extract.Page.read 53 Key30.norm₆.operator Key30.norm₆.limit
    (Tier.finish fifth)) Key30.level₆.tail

omit [Degree2 E] in
/-- The checks of the offloaded root fold are drawable for `28 ≤ |Coord|` and draw at most once
for each bound. -/
theorem checks30_zeroth (slots : 28 ≤ Fintype.card Coord) (wire : Key30.Wire r E)
    (c : (b : (Key30.root r).Block) → Rq ((Key30.root r).carrierDegree b.1)) :
    Extract.Drawable (Coord → CodeSlot E) ((zeroth).check wire c 0) ∧
      DrawsLe ((zeroth).check wire c 0) (zeroth).costs.length := by
  have : Nonempty Coord := Fintype.card_pos_iff.mp (by omega)
  refine ⟨Extract.Presentable.drawable (Chunk := List E) (Extract.presentable_offloadCheck _ _ _ _
    _ _ _ _ (le_trans (by decide : Key30.rootVars ≤ 28) slots)
      (le_trans (by decide : Key30.rootBatch ≤ 28) slots)), ?_⟩
  simp only [Extract.offBatch, List.length_append, Extract.foldCosts_length, Extract.setupCosts,
    List.length_replicate]
  exact offloadCheck_draws _ _ _ _ _ _ _ _

omit [Degree2 E] in
/-- The checks of level 1 are drawable for `28 ≤ |Coord|` and draw at most once for each
bound. -/
theorem checks30_first (slots : 28 ≤ Fintype.card Coord) (wire : Key30.Wire r E)
    (c : (b : (Key30.level₁ r).Block) → Rq ((Key30.level₁ r).carrierDegree b.1)) :
    Extract.Drawable (Coord → CodeSlot E) ((first).check wire c 0) ∧
      DrawsLe ((first).check wire c 0) (first).costs.length := by
  have : Nonempty Coord := Fintype.card_pos_iff.mp (by omega)
  refine ⟨Extract.Presentable.drawable (Chunk := List E) (Extract.presentable_foldCheck _ _ _ _ _
    (le_trans (by decide : Key30.vars₁ ≤ 28) slots)
      (le_trans (by decide : Key30.batch₁ ≤ 28) slots)), ?_⟩
  simp only [Tier.pinned, Extract.liftBatch, Extract.foldCosts_length]
  exact foldCheck_draws _ _ _ _ _

omit [Degree2 E] in
/-- The checks of level 2 are drawable for `28 ≤ |Coord|` and draw at most once for each
bound. -/
theorem checks30_second (slots : 28 ≤ Fintype.card Coord) (wire : Key30.Wire r E)
    (c : Fin (Key30.level₂ r).shape.blocks → Rq (Key30.level₂ r).opening.carrierDegree) :
    Extract.Drawable (Coord → CodeSlot E) ((second).check wire c 0) ∧
      DrawsLe ((second).check wire c 0) (second).costs.length := by
  have : Nonempty Coord := Fintype.card_pos_iff.mp (by omega)
  refine ⟨Extract.Presentable.drawable (Chunk := List E) (Extract.presentable_foldCheck _ _ _ _ _
    (le_trans (vars30_le r member).1 slots) (le_trans (vars30_le r member).2.1 slots)), ?_⟩
  simp only [Extract.liftFold, Extract.foldCosts_length]
  exact foldCheck_draws _ _ _ _ _

/-- The checks of level 3 are drawable for `28 ≤ |Coord|` and draw at most once for each
bound. -/
theorem checks30_third (slots : 28 ≤ Fintype.card Coord) (wire : Key30.Wire r E)
    (c : Fin (Key30.level₃ r).shape.blocks → Rq (Key30.level₃ r).opening.carrierDegree) :
    Extract.Drawable (Coord → CodeSlot E) ((third).check wire c 0) ∧
      DrawsLe ((third).check wire c 0) (third).costs.length := by
  have : Nonempty Coord := Fintype.card_pos_iff.mp (by omega)
  refine ⟨Extract.Presentable.drawable (Chunk := List E) (Tier.tensored_presentable _ _
    (Extract.presentable_foldCheck _ _ _ _ _ (le_trans (vars30_le r member).2.2.1 slots)
      (le_trans (vars30_le r member).2.2.2 slots))), Tier.tensored_draws _ _ ?_⟩
  simp only [Extract.liftFold, Extract.foldCosts_length]
  exact foldCheck_draws _ _ _ _ _

/-- The checks of level 4 are drawable for `28 ≤ |Coord|` and draw at most once for each
bound. -/
theorem checks30_fourth (slots : 28 ≤ Fintype.card Coord) (wire : Key30.Wire r E)
    (c : Fin Key30.level₄.shape.blocks → Rq Key30.level₄.shape.innerDegree) :
    Extract.Drawable (Coord → CodeSlot E) ((fourth).check wire c 0) ∧
      DrawsLe ((fourth).check wire c 0) (fourth).costs.length := by
  have : Nonempty Coord := Fintype.card_pos_iff.mp (by omega)
  refine ⟨Extract.Presentable.drawable (Chunk := List E) (Tier.tensored_presentable _ _
    (Extract.presentable_foldCheck _ _ _ _ _ (le_trans (by decide : Key30.level₄.vars ≤ 28) slots)
      (le_trans (by decide : Key30.level₄.batch ≤ 28) slots))), Tier.tensored_draws _ _ ?_⟩
  simp only [Extract.committedTrace, Extract.foldCosts_length]
  exact foldCheck_draws _ _ _ _ _

/-- The checks of level 5 are drawable for `28 ≤ |Coord|` and draw at most once for each
bound. -/
theorem checks30_fifth (slots : 28 ≤ Fintype.card Coord) (wire : Key30.Wire r E)
    (c : Fin Key30.level₅.shape.blocks → Rq Key30.level₅.shape.innerDegree) :
    Extract.Drawable (Coord → CodeSlot E) ((fifth).check wire c 0) ∧
      DrawsLe ((fifth).check wire c 0) (fifth).costs.length := by
  have : Nonempty Coord := Fintype.card_pos_iff.mp (by omega)
  refine ⟨Extract.Presentable.drawable (Chunk := List E) (Tier.tensored_presentable _ _
    (Extract.presentable_foldCheckSq _ _ _ _ _ _ _
      (le_trans (by decide : Key30.level₅.vars ≤ 28) slots)
      (le_trans (by decide : Key30.level₅.batch ≤ 28) slots))), Tier.tensored_draws _ _ ?_⟩
  simp only [Extract.committedTraceSq, Extract.foldCostsSq_length]
  exact foldCheckSq_draws _ _ _ _ _ _ _

/-- The checks of level 6 are drawable for `28 ≤ |Coord|` and draw at most once for each
bound. -/
theorem checks30_sixth (slots : 28 ≤ Fintype.card Coord) (wire : Key30.Wire r E)
    (c : Fin Key30.level₆.shape.blocks → Rq Key30.level₆.shape.innerDegree) :
    Extract.Drawable (Coord → CodeSlot E) ((sixth).check wire c 0) ∧
      DrawsLe ((sixth).check wire c 0) (sixth).costs.length := by
  have : Nonempty Coord := Fintype.card_pos_iff.mp (by omega)
  refine ⟨Extract.Presentable.drawable (Chunk := List E) (Tier.tensored_presentable _ _
    (Extract.presentable_foldCheckSq _ _ _ _ _ _ _
      (le_trans (by decide : Key30.level₆.vars ≤ 28) slots)
      (le_trans (by decide : Key30.level₆.batch ≤ 28) slots))), Tier.tensored_draws _ _ ?_⟩
  simp only [Extract.committedTraceSq, Extract.foldCostsSq_length]
  exact foldCheckSq_draws _ _ _ _ _ _ _

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of the offloaded root fold of `tower30`, from each wire message with the claim of
`note30`, run on the path of the code (the game of `verifyProof_key30_root_of` with the split
`Key30.Tower.scan`). `expanded`: the setup prefix of the root fold exists. -/
theorem runs30_zeroth
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (wire : Key30.Wire r E)
    (claimed : wire.data.claim = (note30 (E := E) r pub proof messages tLast eLast).claim) :
    ∃ result, ((zeroth).check wire (challenge30₀ r pub proof messages) 0).Runs
      (path30 r pub proof messages E 0) result := by
  subst tower
  obtain ⟨scripted, ends, -, levels⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  have at0 : fusedIndex pub.layout 0 = 276 := by
    rw [layout]
    exact (fusedIndex30_values member zMax rice).1
  have frame : RootFrame pub.ops (fusedIndex pub.layout 0) := by
    rw [at0]
    exact frames.root
  have found : pub.setupFor (fold30 r 0).setupCount = some (setup30 r pub 0) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have rooted := (verifyProof_key30_rootLink (E := E) pub proof member scripted ends
    terminalSetup accepted decoded (levels 0).at_ (layout30_fold r zMax rice 0) frame.weights
    (fun g => 3 + g.val) frame.pointAt frame.pointFresh frame.pointAfter frame.pointKept
    frame.openingsAt frame.openingsFresh frame.openingsAfter frame.openingsKept points values
    (setup30 r pub 0)).2
  obtain ⟨staged, -, runs⟩ := verifyProof_key30_root_of (E := E) r member pub proof layout
    accepted terminalSetup decoded rfl found (fun _ => basis20 E) (fun _ t => basis20_apply t)
    (fun g i => challenge30₀ r pub proof messages ⟨g, i⟩) (fun k i => by
      simp only [challenge30₀, Equiv.symm_apply_apply]) 0
    (Shape.pad (Batch.shape (Key30.level₁ r) 0) (flat30 pub))
  have claimed' : wire.data.claim = rootClaimIn30 r pub (fused30 pub proof messages 0) := claimed
  have same := root30_over r pub (rootClaimIn30 (E := E) r pub (fused30 pub proof messages 0))
    rooted
  rw [← claimed'] at same
  have game := scan30_game
    (tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586)
    shared wire (fun g i => challenge30₀ r pub proof messages ⟨g, i⟩)
    ((Key30.root r).gaps Key30.quotientDigits₀).support (Key30.root r).compressed 0 same
  have casted := root30_cast member (key30Root_fields member (layout30_fold r zMax rice 0)).1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.2.1 runs
  rw [path30_zero]
  exact ⟨_, runs_of_eq game casted⟩

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 1 of `tower30`, from each wire message with the claim of level 1 of
`note30`, run on the path of the code. `expanded`: the setup prefix of level 1 exists. -/
theorem runs30_first
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 1).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (wire : Key30.Wire r E)
    (claimed : wire.data.claim₁ = (note30 (E := E) r pub proof messages tLast eLast).claim₁) :
    ∃ result, ((first).check wire (challenge30₁ r pub proof messages) 0).Runs
      (path30 r pub proof messages E 1) result := by
  subst tower
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  obtain ⟨at0, at1, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at0 at1
  have frame : OffFrame pub.ops (fusedIndex pub.layout 0) 277 278 279
      (fusedIndex pub.layout 1) := by
    rw [at0, at1]
    exact frames.off
  have at₁ : pub.ops[fusedIndex pub.layout 1]? =
      some (.check ⟨1, "fused.end", none⟩ (.fused 1 (fold30 r 1))) := (levels 1).at_
  have game₁ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1) = true := (levels 1).game
  have drawn₁ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1).groups = true := (levels 1).drawn
  obtain ⟨i, a, e, shape⟩ := (levels 1).shape
  have found : pub.setupFor (fold30 r 1).setupCount = some (setup30 r pub 1) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have rooted := (verifyProof_key30_offLink (E := E) pub proof member scripted ends terminalSetup
    accepted decoded (layout30_fold r zMax rice 0) (levels 0).game off.setup frame.prefixOne
    frame.valueOne (layout30_fold r zMax rice 1) frame.weights frame.setupAt frame.pointAt
    frame.openingsAt frame.setupBefore frame.pointBefore frame.openingsBefore frame.setupAfter
    frame.pointAfter frame.openingsAfter frame.setupHeld frame.pointHeld frame.openingsHeld
    frame.setupFresh frame.pointFresh frame.openingsFresh frame.setupKept frame.pointKept
    frame.openingsKept (setup30 r pub 1)).2
  obtain ⟨fits, room, rowsFit, runs⟩ := verifyProof_key30_level1 (E := E) member pub proof
    scripted ends terminalSetup accepted decoded at₁ (layout30_fold r zMax rice 1) shape game₁
    drawn₁ rfl found (fun _ => basis20 E) (fun _ t => basis20_apply t)
    (fun g i => challenge30₁ r pub proof messages ⟨g, i⟩) (fun k i => by
      simp only [challenge30₁, Equiv.symm_apply_apply]) 0
  obtain ⟨-, -, -, -, -, vars, batched, -⟩ :=
    layout30_level1 member (layout30_fold r zMax rice 1)
  have rooted' : batchStatementFor (E := E) (Key30.level₁ r) (setup30 r pub 1)
      (claimPointIn (fused30 pub proof messages 1) 1) (dataIn pub (fused30 pub proof messages 1) 1)
      key30Source₁ (rowsIn (fused30 pub proof messages 1) 1 (fold30 r 1))
      (claimsIn (fused30 pub proof messages 1) 1 (fold30 r 1)) =
      (wire.data.claim₁).statement
        (fun g => Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape g))
        ⟨Setup.shared (flatOf (setup30 r pub 1)) (Key30.level₁ r).openDegree
            (Key30.level₁ r).openRank _ (Key30.level₁ r).openSetupCode,
          PathKey.ofSetup (flatOf (setup30 r pub 1)) (Key30.level₁ r).chain⟩ := by
    rw [claimed]
    exact rooted
  rw [rooted', batch_cast (β := fun _ => basis20 E) vars batched (Key30.level₁_sized r member).1
    (Key30.level₁_sized r member).2.1 (Key30.level₁_sized r member).2.2.1] at runs
  rw [path30_fold r pub proof messages 1 (by decide) (by decide)]
  exact ⟨_, runs⟩

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 2 of `tower30`, from each wire message with the claim of level 2 of
`note30`, run on the path of the code. `expanded`: the setup prefix of level 2 exists. -/
theorem runs30_second
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 2).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (wire : Key30.Wire r E)
    (claimed : wire.data.claim₂ = (note30 (E := E) r pub proof messages tLast eLast).claim₂) :
    ∃ result, ((second).check wire (challengePack30 pub proof messages 2 (Key30.level₂ r))
      0).Runs (path30 r pub proof messages E 2) result := by
  subst tower
  obtain ⟨scripted, ends, -, levels⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  obtain ⟨-, at1, at2, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at1 at2
  have before : LinkFrame pub.ops 1 (fusedIndex pub.layout 1) 528 529
      (fusedIndex pub.layout 2) := by
    rw [at1, at2]
    exact frames.pack₂
  have game₁ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1) = true := (levels 1).game
  have at₂ : pub.ops[fusedIndex pub.layout 2]? =
      some (.check ⟨2, "fused.end", none⟩ (.fused 2 (fold30 r 2))) := (levels 2).at_
  have game₂ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2) = true := (levels 2).game
  have drawn₂ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2).groups = true := (levels 2).drawn
  obtain ⟨i, a, e, shape⟩ := (levels 2).shape
  have found : pub.setupFor (fold30 r 2).setupCount = some (setup30 r pub 2) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have packed := (verifyProof_key30_packLink (E := E) pub proof member scripted ends
    terminalSetup accepted decoded (pair := List.mem_cons_self) (layout30_fold r zMax rice 1)
    game₁ before.pointAt before.openingsAt before.pointBefore before.openingsBefore
    before.pointAfter before.openingsAfter before.pointHeld before.openingsHeld
    before.pointFresh before.openingsFresh before.pointKept before.openingsKept
    (layout30_fold r zMax rice 2) (setup30 r pub 2)).2.2.2.2.2
  obtain ⟨fits, room, rowsFit, runs⟩ := verifyProof_key30_pack (E := E) member pub proof scripted
    ends terminalSetup accepted decoded (L := Key30.level₂ r) List.mem_cons_self at₂
    (layout30_fold r zMax rice 2) shape game₂ drawn₂ rfl found (basis20 E) basis20_apply
    (challengePack30 pub proof messages 2 (Key30.level₂ r)) (fun _ => rfl) 0
  obtain ⟨-, -, -, -, -, vars, batched, -⟩ := layout30_pack member (L := Key30.level₂ r)
    List.mem_cons_self (layout30_fold r zMax rice 2)
  have packed' : packStatementFor (E := E) (Key30.level₂ r).opening (setup30 r pub 2)
      (claimPointIn (fused30 pub proof messages 2) 2 0)
      (dataIn pub (fused30 pub proof messages 2) 2) .witness
      (rowsIn (fused30 pub proof messages 2) 2 (fold30 r 2))
      (claimsIn (fused30 pub proof messages 2) 2 (fold30 r 2)) =
      (wire.data.claim₂).statement
        (Key.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).opening) := by
    rw [claimed]
    exact packed
  rw [packed', lifted_cast (β := basis20 E) vars batched (Key30.level₂_sized r member).1
    (Key30.level₂_sized r member).2.1 (Key30.level₂_sized r member).2.2.1] at runs
  rw [path30_fold r pub proof messages 2 (by decide) (by decide)]
  exact ⟨_, runs⟩

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 3 of `tower30` with the tensor reduction of its claim, from each wire
message with the claim of level 3 of `note30`, run on the path of the code. `expanded`: the setup
prefix of level 3 exists. -/
theorem runs30_third
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 3).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (wire : Key30.Wire r E)
    (claimed : wire.data.claim₃ = (note30 (E := E) r pub proof messages tLast eLast).claim₃) :
    ∃ result, ((third).check wire (challengePack30 pub proof messages 3 (Key30.level₃ r))
      0).Runs (path30 r pub proof messages E 3) result := by
  subst tower
  obtain ⟨scripted, ends, -, levels⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  obtain ⟨-, -, at2, at3, at4, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at2 at3 at4
  have before : LinkFrame pub.ops 2 (fusedIndex pub.layout 2) 748 749
      (fusedIndex pub.layout 3) := by
    rw [at2, at3]
    exact frames.pack₃
  have tensor : TensorFrame pub.ops 3 (Key30.level₃ r).tail (fusedIndex pub.layout 3) 1012
      (fusedIndex pub.layout 4) := by
    rw [at3, at4]
    exact frames.tensor₄
  have game₂ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2) = true := (levels 2).game
  have at₃ : pub.ops[fusedIndex pub.layout 3]? =
      some (.check ⟨3, "fused.end", none⟩ (.fused 3 (fold30 r 3))) := (levels 3).at_
  have game₃ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) 3
      (fold30 r 3) = true := (levels 3).game
  have drawn₃ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) 3
      (fold30 r 3).groups = true := (levels 3).drawn
  obtain ⟨i, a, e, shape⟩ := (levels 3).shape
  have found : pub.setupFor (fold30 r 3).setupCount = some (setup30 r pub 3) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have packed := (verifyProof_key30_packLink (E := E) pub proof member scripted ends
    terminalSetup accepted decoded (pair := List.mem_cons_of_mem _ List.mem_cons_self)
    (layout30_fold r zMax rice 2) game₂
    before.pointAt before.openingsAt before.pointBefore before.openingsBefore
    before.pointAfter before.openingsAfter before.pointHeld before.openingsHeld
    before.pointFresh before.openingsFresh before.pointKept before.openingsKept
    (layout30_fold r zMax rice 3) (setup30 r pub 3)).2.2.2.2.2
  obtain ⟨fits, room, rowsFit, tensored⟩ := verifyProof_key30_pack_tensored (E := E) pub proof
    member scripted ends terminalSetup accepted decoded at₃ (layout30_fold r zMax rice 3) shape
    game₃ drawn₃ found (basis20 E) basis20_apply
    (challengePack30 pub proof messages 3 (Key30.level₃ r)) (fun _ => rfl)
    tensor.at_ tensor.rounds tensor.before tensor.after tensor.held tensor.kept 0
  dsimp only at tensored
  obtain ⟨-, -, runs⟩ := tensored
  obtain ⟨-, -, -, -, -, vars, batched, -⟩ := layout30_pack member (L := Key30.level₃ r)
    (List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 3)
  have packed' : packStatementFor (E := E) (Key30.level₃ r).opening (setup30 r pub 3)
      (claimPointIn (fused30 pub proof messages 3) 3 0)
      (dataIn pub (fused30 pub proof messages 3) 3) .witness
      (rowsIn (fused30 pub proof messages 3) 3 (fold30 r 3))
      (claimsIn (fused30 pub proof messages 3) 3 (fold30 r 3)) =
      (wire.data.claim₃).statement
        (Key.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).opening) := by
    rw [claimed]
    exact packed
  rw [packed', lifted_cast (β := basis20 E) vars batched (Key30.level₃_sized r member).1
    (Key30.level₃_sized r member).2.1 (Key30.level₃_sized r member).2.2.1] at runs
  rw [path30_trace r pub proof messages 3 (by decide), receiver30_lt pub (by decide)]
  exact ⟨_, runs⟩

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 4 of `tower30` with the tensor reduction of its claim, from each wire
message with the claim of level 4 of `note30`, run on the path of the code. `expanded`: the setup
prefix of level 4 exists. -/
theorem runs30_fourth
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 4).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (wire : Key30.Wire r E)
    (claimed : wire.data.claim₄ = (note30 (E := E) r pub proof messages tLast eLast).claim₄) :
    ∃ result, ((fourth).check wire (challengeTrace20 pub proof messages 4 Key30.level₄) 0).Runs
      (path30 r pub proof messages E 4) result := by
  subst tower
  obtain ⟨scripted, ends, -, levels⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  obtain ⟨-, -, -, at3, at4, at5, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at3 at4 at5
  have tensorBefore : TensorFrame pub.ops 3 (Key30.level₃ r).tail (fusedIndex pub.layout 3) 1012
      (fusedIndex pub.layout 4) := by
    rw [at3, at4]
    exact frames.tensor₄
  have tensor : TensorFrame pub.ops 4 Key30.level₄.tail (fusedIndex pub.layout 4) 1264
      (fusedIndex pub.layout 5) := by
    rw [at4, at5]
    exact frames.tensor₅
  have at₄ : pub.ops[fusedIndex pub.layout 4]? =
      some (.check ⟨4, "fused.end", none⟩ (.fused 4 (fold30 r 4))) := (levels 4).at_
  have game₄ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4)) 4
      (fold30 r 4) = true := (levels 4).game
  obtain ⟨i, a, e, shape⟩ := (levels 4).shape
  have found : pub.setupFor (fold30 r 4).setupCount = some (setup30 r pub 4) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have before := (verifyProof_key30_traceLink (E := E) pub proof member scripted ends
    terminalSetup accepted decoded (pair := List.mem_cons_self)
    tensorBefore.at_ tensorBefore.rounds tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 4) (by decide) (setup30 r pub 4)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, tensored⟩ := verifyProof_key30_trace_tensored (E := E) pub
    proof member scripted ends terminalSetup accepted decoded at₄
    (layout30_fold r zMax rice 4) shape game₄ found
    (challengeTrace20 pub proof messages 4 Key30.level₄) (fun _ => rfl)
    tensor.at_ tensor.rounds tensor.before tensor.after tensor.held tensor.kept 0
  dsimp only at tensored before
  obtain ⟨-, -, runs⟩ := tensored
  obtain ⟨-, -, -, -, vars, batched, -⟩ := layout30_trace (L := Key30.level₄) member
    (List.mem_cons_self) (layout30_fold r zMax rice 4)
  have before' : traceStatementFor (E := E) Key30.level₄.opening quarter (setup30 r pub 4)
      (traceValuesIn (fused30 pub proof messages 4) 4 (fold30 r 4))
      (dataIn pub (fused30 pub proof messages 4) 4) .witness
      (rowsIn (fused30 pub proof messages 4) 4 (fold30 r 4))
      (claimsIn (fused30 pub proof messages 4) 4 (fold30 r 4)) =
      (wire.data.claim₄).statement
        (Key.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.opening) := by
    rw [claimed]
    exact before
  rw [before', trace_cast vars batched Key30.level₄_sized.1
    Key30.level₄_sized.2.1] at runs
  rw [path30_trace r pub proof messages 4 (by decide), receiver30_lt pub (by decide)]
  exact ⟨_, runs⟩

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 5 of `tower30` with the tensor reduction of its claim, from each wire
message with the claim of level 5 of `note30`, run on the path of the code. `expanded`: the setup
prefix of level 5 exists. -/
theorem runs30_fifth
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 5).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (wire : Key30.Wire r E)
    (claimed : wire.data.claim₅ = (note30 (E := E) r pub proof messages tLast eLast).claim₅) :
    ∃ result, ((fifth).check wire (challengeTrace20 pub proof messages 5 Key30.level₅) 0).Runs
      (path30 r pub proof messages E 5) result := by
  subst tower
  obtain ⟨scripted, ends, -, levels⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  obtain ⟨-, -, -, -, at4, at5, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at4 at5 at6
  have tensorBefore : TensorFrame pub.ops 4 Key30.level₄.tail (fusedIndex pub.layout 4) 1264
      (fusedIndex pub.layout 5) := by
    rw [at4, at5]
    exact frames.tensor₅
  have tensor : TensorFrame pub.ops 5 Key30.level₅.tail (fusedIndex pub.layout 5) 1566
      (fusedIndex pub.layout 6) := by
    rw [at5, at6]
    exact frames.tensor₆
  have at₅ : pub.ops[fusedIndex pub.layout 5]? =
      some (.check ⟨5, "fused.end", none⟩ (.fused 5 (fold30 r 5))) := (levels 5).at_
  have game₅ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5)) 5
      (fold30 r 5) = true := (levels 5).game
  obtain ⟨i, a, e, shape⟩ := (levels 5).shape
  have found : pub.setupFor (fold30 r 5).setupCount = some (setup30 r pub 5) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have before := (verifyProof_key30_traceLink (E := E) pub proof member scripted ends
    terminalSetup accepted decoded (pair := List.mem_cons_of_mem _ List.mem_cons_self)
    tensorBefore.at_ tensorBefore.rounds tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 5) (by decide) (setup30 r pub 5)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, tensored⟩ := verifyProof_key30_traceSq_tensored (E := E) pub
    proof member scripted ends terminalSetup accepted decoded (sender := List.mem_cons_self) at₅
    (layout30_fold r zMax rice 5) shape game₅ found
    (challengeTrace20 pub proof messages 5 Key30.level₅) (fun _ => rfl)
    tensor.at_ tensor.rounds tensor.before tensor.after tensor.held tensor.kept 0
  dsimp only at tensored before
  obtain ⟨-, -, runs⟩ := tensored
  obtain ⟨-, -, -, -, vars, batched, -⟩ := layout30_trace (L := Key30.level₅) member
    (List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 5)
  have before' : traceStatementFor (E := E) Key30.level₅.opening quarter (setup30 r pub 5)
      (traceValuesIn (fused30 pub proof messages 5) 5 (fold30 r 5))
      (dataIn pub (fused30 pub proof messages 5) 5) .witness
      (rowsIn (fused30 pub proof messages 5) 5 (fold30 r 5))
      (claimsIn (fused30 pub proof messages 5) 5 (fold30 r 5)) =
      (wire.data.claim₅).statement
        (Key.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.opening) := by
    rw [claimed]
    exact before
  rw [before', trace_cast vars batched (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).1
    (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).2.1, (fold30_limits member).1] at runs
  rw [path30_trace r pub proof messages 5 (by decide), receiver30_lt pub (by decide)]
  exact ⟨_, runs⟩

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 6 of `tower30` with the tensor reduction of its claim, from each wire
message with the claim of level 6 of `note30`, run on the path of the code. `expanded`: the setup
prefix of level 6 exists. -/
theorem runs30_sixth
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 6).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (wire : Key30.Wire r E)
    (claimed : wire.data.claim₆ = (note30 (E := E) r pub proof messages tLast eLast).claim₆) :
    ∃ result, ((sixth).check wire (challengeTrace20 pub proof messages 6 Key30.level₆) 0).Runs
      (path30 r pub proof messages E 6) result := by
  subst tower
  obtain ⟨scripted, ends, -, levels⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  obtain ⟨-, -, -, -, -, at5, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at5 at6
  have last : pub.ops.size - 1 = 1877 := by rw [frames.size]
  have tensorBefore : TensorFrame pub.ops 5 Key30.level₅.tail (fusedIndex pub.layout 5) 1566
      (fusedIndex pub.layout 6) := by
    rw [at5, at6]
    exact frames.tensor₆
  have tensor : TensorFrame pub.ops 6 Key30.level₆.tail (fusedIndex pub.layout 6) 1869
      (pub.ops.size - 1) := by
    rw [at6, last]
    exact frames.tensorL
  have at₆ : pub.ops[fusedIndex pub.layout 6]? =
      some (.check ⟨6, "fused.end", none⟩ (.fused 6 (fold30 r 6))) := (levels 6).at_
  have game₆ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6)) 6
      (fold30 r 6) = true := (levels 6).game
  obtain ⟨i, a, e, shape⟩ := (levels 6).shape
  have found : pub.setupFor (fold30 r 6).setupCount = some (setup30 r pub 6) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have before := (verifyProof_key30_traceLink (E := E) pub proof member scripted ends
    terminalSetup accepted decoded (pair := List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
    tensorBefore.at_ tensorBefore.rounds tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 6) (by decide) (setup30 r pub 6)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, tensored⟩ := verifyProof_key30_traceSq_tensored (E := E) pub
    proof member scripted ends terminalSetup accepted decoded (sender := List.mem_cons_of_mem _ List.mem_cons_self) at₆
    (layout30_fold r zMax rice 6) shape game₆ found
    (challengeTrace20 pub proof messages 6 Key30.level₆) (fun _ => rfl)
    tensor.at_ tensor.rounds tensor.before tensor.after tensor.held tensor.kept 0
  dsimp only at tensored before
  obtain ⟨-, -, runs⟩ := tensored
  obtain ⟨-, -, -, -, vars, batched, -⟩ := layout30_trace (L := Key30.level₆) member
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self)) (layout30_fold r zMax rice 6)
  have before' : traceStatementFor (E := E) Key30.level₆.opening quarter (setup30 r pub 6)
      (traceValuesIn (fused30 pub proof messages 6) 6 (fold30 r 6))
      (dataIn pub (fused30 pub proof messages 6) 6) .witness
      (rowsIn (fused30 pub proof messages 6) 6 (fold30 r 6))
      (claimsIn (fused30 pub proof messages 6) 6 (fold30 r 6)) =
      (wire.data.claim₆).statement
        (Key.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.opening) := by
    rw [claimed]
    exact before
  rw [before', trace_cast vars batched (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).1
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).2.1, (fold30_limits member).2] at runs
  rw [path30_trace r pub proof messages 6 (by decide),
    show receiver30 pub ((6 : Fin 7) : ℕ) = pub.ops.size - 1 from rfl]
  exact ⟨_, runs⟩

end Checks

end NightstreamFPrime.Spec.Compression.Akita.Replay
