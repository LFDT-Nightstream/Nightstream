import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Accept

/-! Theorem B of the join, direction "→", at the levels 1 to 5 of a row of `key30.aks` (Akita
revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, steps 0, 3 and 5;
`Tier.Linked` of `Extract/Recursion.lean`, `Tier.TraceLinked` of `Extract/TraceLink.lean`).

- `Tier.decodes_of_bits`, `Tier.game_of_shows`: `Tier.Decodes` from the work bits of the stages
  of a level, and the result of the game of a level that shows a path of the code.
- `batch_cast`, `lifted_cast`, `trace_cast`: the reductions of a fold for two equal pairs of the
  numbers `μ` and `batch`. `fold30_limits`: the caps of the norm stages of the folds 5 and 6.
- `path30_fold`, `path30_trace`, `receiver30_lt`: the path of a level without and with the tensor
  reduction of the next level, and the index where that reduction has ended.
- `numbers30`: the numbers of the levels 1 to 6 of the model.
- `presents30_level1`, `presents30_level2`: the links `Tier.Linked` from level 1 to level 2 and
  from level 2 to level 3.
- `presents30_level3` to `presents30_level5`: the links `Tier.TraceLinked` from the level `ℓ` to
  the level `ℓ + 1`, for `ℓ` = 3 to 5. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

/-- The verifier accepts the work slots, the fold challenges and the response nonce of a level
`T` with the fold stage `a` and `n` check stages: the answer of the fold stage decodes at each
fold coordinate, the work bits of the level are the bits `bitsOf` of its stages, the work slot of
each stage `k ≤ a + n` has `bitsOf k` zero bits, and the nonce of the message before the stage
`a` is below `responseTries`. -/
theorem Tier.decodes_of_bits {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
    {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [Fintype Coord] [DecidableEq Coord]
    [Fintype Slot] [Nonempty Slot] {total : ℕ}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source)
    {point : Prefix Wire (Option Coord → Slot) total} {c : (b : Block) → Ring b}
    {bitsOf : ℕ → ℕ} {a n : ℕ}
    (shown : ∃ reply, point.reply T.start = some reply ∧
      ∀ b, T.decode b (reply (T.block b)) = some (c b))
    (started : T.start = a) (length : T.costs.length = n) (foldBits : T.foldBits = bitsOf a)
    (bits : ∀ index < n, T.bits.getD index 0 = bitsOf (a + 1 + index))
    (work : ∀ k, k ≤ a + n → ∀ reply, point.reply k = some reply →
      reply none ∈ Extract.workZeros Slot (bitsOf k))
    (nonce : T.read.nonce (point.wire a) < Extract.responseTries) : T.Decodes point := by
  obtain ⟨reply, answered, decodedAt⟩ := shown
  subst started
  refine ⟨⟨reply, answered, ?_, fun b => ?_⟩, fun index inside other found => ?_, nonce⟩
  · rw [foldBits]
    exact work _ (by omega) reply answered
  · rw [decodedAt b]
    rfl
  · rw [length] at inside
    rw [bits index inside]
    exact work _ (by omega) other found

/-- A level `T` with the fold stage `a` that shows the challenges `c` and the path `path` of the
code on a transcript has the result `result` of its game, when its check for `c` runs on `path`
to `result`. -/
theorem Tier.game_of_shows {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
    {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [Fintype Coord] [DecidableEq Coord]
    [Fintype Slot] [Nonempty Slot] {total : ℕ}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source)
    {point : Prefix Wire (Option Coord → Slot) total} {c : (b : Block) → Ring b}
    {path : List Move} {source : Source} {a : ℕ} (shows : Tier.Shows T c path source point)
    (started : T.start = a) {result : Result}
    (runs : (T.check (point.wire a) c source).Runs path result) :
    T.game source point = .pure result := by
  obtain ⟨⟨reply, answered, decodedAt⟩, presented⟩ := shows
  have challenged : T.challenge point = c :=
    Extract.challengeAt_of_reply _ _ _ answered decodedAt
  subst started challenged
  exact (Extract.Tier.game_eq_pure_iff_of_runs T source point presented runs _).mpr rfl

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

omit [DecidableEq E] [Degree2 E] in
/-- `Batch.liftedReduction` for two equal pairs of the numbers `μ` and `batch`. -/
theorem batch_cast {n : ℕ} {B : Batch (Fin n)} {μ μ' batch batch' : ℕ} (vars : μ = μ')
    (batched : batch = batch') {β} {st} {challenge} {base digits : ℕ} {fits : B.cells ≤ 2 ^ μ}
    {room : B.quotientRoom digits ≤ 2 ^ μ} {rowsFit : B.rowCount + 1 ≤ 2 ^ batch}
    (fits' : B.cells ≤ 2 ^ μ') (room' : B.quotientRoom digits ≤ 2 ^ μ')
    (rowsFit' : B.rowCount + 1 ≤ 2 ^ batch') :
    Batch.liftedReduction (E := E) β st challenge μ fits base digits room batch rowsFit =
      Batch.liftedReduction β st challenge μ' fits' base digits room' batch' rowsFit' := by
  subst vars batched
  rfl

omit [DecidableEq E] [Degree2 E] in
/-- `liftedReduction` for two equal pairs of the numbers `μ` and `batch`. -/
theorem lifted_cast {S : Shape} {O : OpeningShape S} {fold : Descriptor} {μ μ' batch batch' : ℕ}
    (vars : μ = μ') (batched : batch = batch') {β} {st} {challenge} {digits : ℕ}
    {fits : O.cells fold ≤ 2 ^ μ} {room : O.quotientRoom fold digits ≤ 2 ^ μ}
    {rowsFit : O.rowCount + 1 ≤ 2 ^ batch} (fits' : O.cells fold ≤ 2 ^ μ')
    (room' : O.quotientRoom fold digits ≤ 2 ^ μ') (rowsFit' : O.rowCount + 1 ≤ 2 ^ batch') :
    liftedReduction (E := E) β st challenge μ fits digits room batch rowsFit =
      liftedReduction β st challenge μ' fits' digits room' batch' rowsFit' := by
  subst vars batched
  rfl

omit [DecidableEq E] [Degree2 E] in
/-- `traceReduction` for two equal pairs of the numbers `μ` and `batch`. -/
theorem trace_cast {S : Shape} {O : OpeningShape S} {fold : Descriptor} {μ μ' batch batch' : ℕ}
    (vars : μ = μ') (batched : batch = batch') {st} {challenge} {fits : O.cells fold ≤ 2 ^ μ}
    {rowsFit : O.traceRowCount + 1 ≤ 2 ^ batch} (fits' : O.cells fold ≤ 2 ^ μ')
    (rowsFit' : O.traceRowCount + 1 ≤ 2 ^ batch') :
    traceReduction (E := E) st challenge μ fits batch rowsFit =
      traceReduction st challenge μ' fits' batch' rowsFit' := by
  subst vars batched
  rfl

/-- The caps of the norm stages of the folds 5 and 6 of `layout30 r` are the limits of
`Key30.norm₅ r` and `Key30.norm₆`. -/
theorem fold30_limits {r : Key30.Row} (member : r ∈ Key30.rows) :
    (fold30 r 5).limit = Key20.Squared.limit (Key30.norm₅ r) ∧
      (fold30 r 6).limit = Key30.norm₆.limit := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl <;> decide

omit [Fintype E] [DecidableEq E] in
/-- The path of the levels 1 and 2: the path of the fold. -/
theorem path30_fold (r : Key30.Row) (pub : Public) (proof : ByteArray)
    (messages : Array Message) (ℓ : Fin 7) (positive : ℓ.val ≠ 0) (below : ℓ.val < 3) :
    path30 r pub proof messages E ℓ =
      foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
        (fold30 r ℓ).vars (fold30 r ℓ).batch := by
  unfold path30
  dsimp only
  rw [ite_eq_right positive, ite_eq_left below, List.append_nil]

omit [Fintype E] [DecidableEq E] in
/-- The path of the level `ℓ ≥ 3`: its fold and the tensor reduction of its claim. -/
theorem path30_trace (r : Key30.Row) (pub : Public) (proof : ByteArray)
    (messages : Array Message) (ℓ : Fin 7) (deep : 3 ≤ ℓ.val) :
    path30 r pub proof messages E ℓ =
      foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
          (fold30 r ℓ).vars (fold30 r ℓ).batch ++
        tensoredPath E (tail30 r ℓ)
          (some ((recordedIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
              ⟨ℓ, "fused.point", none⟩).toList,
            firstIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
              ⟨ℓ, "witness_evaluation", none⟩))
          ((recordedIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
            ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
          ((recordedIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
            ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero)
          (firstIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
            ⟨ℓ + 1, "tensor.eta", none⟩)
          (roundsIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
            ⟨ℓ + 1, "tensor.sumcheck", none⟩)
          (firstIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
            ⟨ℓ + 1, "tensor.final_claims", none⟩) := by
  have positive : ℓ.val ≠ 0 := by omega
  have above : ¬ℓ.val < 3 := by omega
  unfold path30
  dsimp only
  rw [ite_eq_right positive, ite_eq_right above]

theorem receiver30_lt (pub : Public) {ℓ : ℕ} (below : ℓ < 6) :
    receiver30 pub ℓ = fusedIndex pub.layout (ℓ + 1) := by
  simp [receiver30, below]

variable {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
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

omit [Fintype Coord] [DecidableEq Coord] in
/-- The numbers of the levels 1 to 6 of the model: the fold stage, the count of the check stages
(with the tensor reduction of the next level from the level 3), the end, and the work bits, which
are those of `bits30` at the stages of the level. -/
theorem numbers30 :
    ((first).start = 87 ∧ (first).costs.length = 78 ∧
      (first).finish = 166 ∧ (first).foldBits = bits30.flatten.getD 87 0 ∧
      ∀ index < 78, (first).bits.getD index 0 =
        bits30.flatten.getD (87 + 1 + index) 0) ∧
    ((second).start = 166 ∧ (second).costs.length = 69 ∧
      (second).finish = 236 ∧ (second).foldBits = bits30.flatten.getD 166 0 ∧
      ∀ index < 69, (second).bits.getD index 0 =
        bits30.flatten.getD (166 + 1 + index) 0) ∧
    ((third).start = 236 ∧ (third).costs.length = 82 ∧
      (third).finish = 319 ∧ (third).foldBits = bits30.flatten.getD 236 0 ∧
      ∀ index < 82, (third).bits.getD index 0 =
        bits30.flatten.getD (236 + 1 + index) 0) ∧
    ((fourth).start = 319 ∧ (fourth).costs.length = 78 ∧
      (fourth).finish = 398 ∧ (fourth).foldBits = bits30.flatten.getD 319 0 ∧
      ∀ index < 78, (fourth).bits.getD index 0 =
        bits30.flatten.getD (319 + 1 + index) 0) ∧
    ((fifth).start = 398 ∧ (fifth).costs.length = 93 ∧
      (fifth).finish = 492 ∧ (fifth).foldBits = bits30.flatten.getD 398 0 ∧
      ∀ index < 93, (fifth).bits.getD index 0 =
        bits30.flatten.getD (398 + 1 + index) 0) ∧
    ((sixth).start = 492 ∧ (sixth).costs.length = 93 ∧
      (sixth).finish = 586 ∧ (sixth).foldBits = bits30.flatten.getD 492 0 ∧
      ∀ index < 93, (sixth).bits.getD index 0 =
        bits30.flatten.getD (492 + 1 + index) 0) := by
  have row : r = Key30.w26 ∨ r = Key30.w27 := by simpa [Key30.rows] using member
  simp only [Tier.finish, Tier.tensored, Tier.pinned, Extract.offBatch, Extract.committedTraceSq,
    Extract.committedTrace, Extract.liftFold, Extract.liftBatch, List.length_append,
    Extract.foldCosts_length, Extract.foldCostsSq_length, Extract.setupCosts, Extract.tensorCosts,
    List.length_cons, List.length_replicate]
  rcases row with rfl | rfl <;> decide +kernel

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- Theorem B "→" at level 1 (Akita Figure 4, steps 3 and 5): on a transcript that presents the
bytes of an accepted proof of `layout30 r`, the link `Tier.Linked` from level 1 with its two
groups to level 2 holds: the stages, the fold challenges and the work bits, the game of the
checks on the path of the code to the recorded `(fused.point, witness_evaluation)`, and the claim
of level 2 from it. `expanded`: the setup prefix of level 1 exists. -/
theorem presents30_level1 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 1).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    Tier.Linked (first) (second) o.commit₂ point := by
  obtain ⟨⟨started, length, finished, foldBits, bits⟩, -⟩ :=
    numbers30 o shared
  obtain ⟨-, -, ended, -, -⟩ := zeroth30_numbers o shared
  have shown := presents.level₁
  rw [path30_fold r pub proof messages 1 (by decide) (by decide)] at shown
  rw [finished]
  rw [ended] at started length finished foldBits bits shown ⊢
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  have decodes := Tier.decodes_of_bits _ (bitsOf := fun k => bits30.flatten.getD k 0)
    shown.1 started length foldBits bits
    (fun k below reply answered => (presents.work k (by omega) reply answered).mpr (ok _))
    ((presents.nonce 1 (by decide)).mpr (ok _))
  subst tower
  have frames := verifyProof_frames30 member layout accepted
  obtain ⟨at0, at1, at2, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at0 at1 at2
  have frame : OffFrame pub.ops (fusedIndex pub.layout 0) 277 278 279
      (fusedIndex pub.layout 1) := by
    rw [at0, at1]
    exact frames.off
  have pack : LinkFrame pub.ops 1 (fusedIndex pub.layout 1) 528 529
      (fusedIndex pub.layout 2) := by
    rw [at1, at2]
    exact frames.pack₂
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
  have linked := verifyProof_key30_packLink (E := E) pub proof member scripted ends terminalSetup
    accepted decoded (pair := List.mem_cons_self) (layout30_fold r zMax rice 1) game₁
    pack.pointAt pack.openingsAt pack.pointBefore pack.openingsBefore
    pack.pointAfter pack.openingsAfter pack.pointHeld pack.openingsHeld
    pack.pointFresh pack.openingsFresh pack.pointKept pack.openingsKept
    (layout30_fold r zMax rice 2) (setup30 r pub 2)
  dsimp only at linked
  obtain ⟨segments, blocks, positioned, strided, degreed, -⟩ := linked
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
    rw [presents.reads.claim₁]
    exact rooted
  rw [rooted', batch_cast (β := fun _ => basis20 E) vars batched (Key30.level₁_sized r member).1
    (Key30.level₁_sized r member).2.1 (Key30.level₁_sized r member).2.2.1] at runs
  have game := Tier.game_of_shows _ shown started runs
  refine ⟨by rw [finished]; have := presents.long; omega, decodes, _, _, _, _, ?v, ?game, blocks,
    positioned, strided, degreed, ?_, ?_, ?_⟩
  case game =>
    rw [segments]
    exact game
  · show ((point.wire 166).data.claim₂).payload = (point.wire 88).data.commit₂
    rw [presents.reads.claim₂, presents.reads.commit₂]
    rfl
  · show ((point.wire 166).data.claim₂).point = _
    rw [presents.reads.claim₂]
    rfl
  · show ((point.wire 166).data.claim₂).value = _
    rw [presents.reads.claim₂]
    rfl

/-- Theorem B "→" at level 2: on a transcript that presents the bytes of an accepted proof of
`layout30 r`, the link `Tier.Linked` from level 2 to level 3 holds. No tensor reduction is
between the two folds. `expanded`: the setup prefix of level 2 exists. -/
theorem presents30_level2 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 2).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    Tier.Linked (second) (third) o.commit₃ point := by
  obtain ⟨⟨-, -, ended, -⟩, ⟨started, length, finished, foldBits, bits⟩, -⟩ :=
    numbers30 o shared
  have shown := presents.level₂
  rw [path30_fold r pub proof messages 2 (by decide) (by decide)] at shown
  rw [finished]
  rw [ended] at started length finished foldBits bits shown ⊢
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  have decodes := Tier.decodes_of_bits _ (bitsOf := fun k => bits30.flatten.getD k 0)
    shown.1 started length foldBits bits
    (fun k below reply answered => (presents.work k (by omega) reply answered).mpr (ok _))
    ((presents.nonce 2 (by decide)).mpr (ok _))
  subst tower
  have frames := verifyProof_frames30 member layout accepted
  obtain ⟨-, at1, at2, at3, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at1 at2 at3
  have before : LinkFrame pub.ops 1 (fusedIndex pub.layout 1) 528 529
      (fusedIndex pub.layout 2) := by
    rw [at1, at2]
    exact frames.pack₂
  have pack : LinkFrame pub.ops 2 (fusedIndex pub.layout 2) 748 749
      (fusedIndex pub.layout 3) := by
    rw [at2, at3]
    exact frames.pack₃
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
  have linked := verifyProof_key30_packLink (E := E) pub proof member scripted ends terminalSetup
    accepted decoded (pair := List.mem_cons_of_mem _ List.mem_cons_self)
    (layout30_fold r zMax rice 2) game₂
    pack.pointAt pack.openingsAt pack.pointBefore pack.openingsBefore
    pack.pointAfter pack.openingsAfter pack.pointHeld pack.openingsHeld
    pack.pointFresh pack.openingsFresh pack.pointKept pack.openingsKept
    (layout30_fold r zMax rice 3) (setup30 r pub 3)
  dsimp only at linked
  obtain ⟨segments, blocks, positioned, strided, degreed, -⟩ := linked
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
    rw [presents.reads.claim₂]
    exact packed
  rw [packed', lifted_cast (β := basis20 E) vars batched (Key30.level₂_sized r member).1
    (Key30.level₂_sized r member).2.1 (Key30.level₂_sized r member).2.2.1] at runs
  have game := Tier.game_of_shows _ shown started runs
  refine ⟨by rw [finished]; have := presents.long; omega, decodes, _, _, _, _, ?v, ?game, blocks,
    positioned, strided, degreed, ?_, ?_, ?_⟩
  case game =>
    rw [segments]
    exact game
  · show ((point.wire 236).data.claim₃).payload = (point.wire 167).data.commit₃
    rw [presents.reads.claim₃, presents.reads.commit₃]
    rfl
  · show ((point.wire 236).data.claim₃).point = _
    rw [presents.reads.claim₃]
    rfl
  · show ((point.wire 236).data.claim₃).value = _
    rw [presents.reads.claim₃]
    rfl

/-- Theorem B "→" at level 3 (Akita Figure 4, steps 0, 3 and 5): on a transcript that presents
the bytes of an accepted proof of `layout30 r`, the link `Tier.TraceLinked` from level 3 with
the tensor reduction of its claim to level 4 holds. `expanded`: the setup prefix of level 3
exists. -/
theorem presents30_level3 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 3).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    Tier.TraceLinked (third) (fourth) (And.left Key30.quarters) o.commit₄ point := by
  obtain ⟨-, ⟨-, -, ended, -⟩, ⟨started, length, finished, foldBits, bits⟩, -⟩ :=
    numbers30 o shared
  have shown := presents.level₃
  rw [path30_trace r pub proof messages 3 (by decide), receiver30_lt pub (by decide)] at shown
  rw [finished]
  rw [ended] at started length finished foldBits bits shown ⊢
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  have decodes := Tier.decodes_of_bits _ (bitsOf := fun k => bits30.flatten.getD k 0)
    shown.1 started length foldBits bits
    (fun k below reply answered => (presents.work k (by omega) reply answered).mpr (ok _))
    ((presents.nonce 3 (by decide)).mpr (ok _))
  subst tower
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
  have linked := verifyProof_key30_traceLink (E := E) pub proof member scripted ends terminalSetup
    accepted decoded (pair := List.mem_cons_self) tensor.at_ tensor.rounds tensor.after tensor.kept
    (layout30_fold r zMax rice 4) (by decide) (setup30 r pub 4)
  dsimp only at tensored linked
  obtain ⟨-, -, runs⟩ := tensored
  obtain ⟨segments, blocks, positioned, packedLength, -⟩ := linked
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
    rw [presents.reads.claim₃]
    exact packed
  rw [packed', lifted_cast (β := basis20 E) vars batched (Key30.level₃_sized r member).1
    (Key30.level₃_sized r member).2.1 (Key30.level₃_sized r member).2.2.1] at runs
  have game := Tier.game_of_shows _ shown started runs
  refine ⟨by rw [finished]; have := presents.long; omega, decodes, _, _, _, ?θ, ?v,
    payloadOf Key30.level₄.opening.chain _ _
      (((stateBefore pub proof messages pub.ops (fusedIndex pub.layout 4)).fields.get?
        ⟨4, "opening_payload", none⟩).getD #[]),
    ?game, blocks, positioned, packedLength, ?claim⟩
  case game =>
    rw [segments]
    exact game
  case claim =>
    show (point.wire 319).data.claim₄ =
      Extract.TraceClaim.ofPoint _ ((point.wire 237).data.commit₄) _ _ _ _ _ _
    rw [presents.reads.claim₄, presents.reads.commit₄]
    rfl

/-- Theorem B "→" at level 4: on a transcript that presents the bytes of an accepted proof of
`layout30 r`, the link `Tier.TraceLinked` from level 4 with the tensor reduction of its claim
to level 5 holds. `expanded`: the setup prefix of level 4 exists. -/
theorem presents30_level4 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 4).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    Tier.TraceLinked (fourth) (fifth) (And.left (And.right Key30.quarters)) o.commit₅
      point := by
  obtain ⟨-, -, ⟨-, -, ended, -⟩, ⟨started, length, finished, foldBits, bits⟩, -⟩ :=
    numbers30 o shared
  have shown := presents.level₄
  rw [path30_trace r pub proof messages 4 (by decide), receiver30_lt pub (by decide)] at shown
  rw [finished]
  rw [ended] at started length finished foldBits bits shown ⊢
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  have decodes := Tier.decodes_of_bits _ (bitsOf := fun k => bits30.flatten.getD k 0)
    shown.1 started length foldBits bits
    (fun k below reply answered => (presents.work k (by omega) reply answered).mpr (ok _))
    ((presents.nonce 4 (by decide)).mpr (ok _))
  subst tower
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
  have linked := verifyProof_key30_traceLink (E := E) pub proof member scripted ends terminalSetup
    accepted decoded (pair := List.mem_cons_of_mem _ List.mem_cons_self)
    tensor.at_ tensor.rounds tensor.after tensor.kept (layout30_fold r zMax rice 5) (by decide)
    (setup30 r pub 5)
  dsimp only at tensored linked before
  obtain ⟨-, -, runs⟩ := tensored
  obtain ⟨segments, blocks, positioned, packedLength, -⟩ := linked
  obtain ⟨-, -, -, -, vars, batched, -⟩ := layout30_trace (L := Key30.level₄) member
    (List.mem_cons_self) (layout30_fold r zMax rice 4)
  have before' : traceStatementFor (E := E) Key30.level₄.opening quarter (setup30 r pub 4)
      (traceValuesIn (fused30 pub proof messages 4) 4 (fold30 r 4))
      (dataIn pub (fused30 pub proof messages 4) 4) .witness
      (rowsIn (fused30 pub proof messages 4) 4 (fold30 r 4))
      (claimsIn (fused30 pub proof messages 4) 4 (fold30 r 4)) =
      ((point.wire 319).data.claim₄).statement
        (Key.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.opening) := by
    rw [presents.reads.claim₄]
    exact before
  rw [before', trace_cast vars batched Key30.level₄_sized.1 Key30.level₄_sized.2.1] at runs
  have game := Tier.game_of_shows _ shown started runs
  refine ⟨by rw [finished]; have := presents.long; omega, decodes, _, _, _, ?θ, ?v,
    payloadOf Key30.level₅.opening.chain _ _
      (((stateBefore pub proof messages pub.ops (fusedIndex pub.layout 5)).fields.get?
        ⟨5, "opening_payload", none⟩).getD #[]),
    ?game, blocks, positioned, packedLength, ?claim⟩
  case game =>
    rw [segments]
    exact game
  case claim =>
    show (point.wire 398).data.claim₅ =
      Extract.TraceClaim.ofPoint _ ((point.wire 320).data.commit₅) _ _ _ _ _ _
    rw [presents.reads.claim₅, presents.reads.commit₅]
    rfl

/-- Theorem B "→" at level 5: on a transcript that presents the bytes of an accepted proof of
`layout30 r`, the link `Tier.TraceLinked` from level 5 with the tensor reduction of its claim
to level 6 holds. `expanded`: the setup prefix of level 5 exists. -/
theorem presents30_level5 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 5).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    Tier.TraceLinked (fifth) (sixth) (And.left (And.right (And.right Key30.quarters))) o.commit₆
      point := by
  obtain ⟨-, -, -, ⟨-, -, ended, -⟩, ⟨started, length, finished, foldBits, bits⟩, -⟩ :=
    numbers30 o shared
  have shown := presents.level₅
  rw [path30_trace r pub proof messages 5 (by decide), receiver30_lt pub (by decide)] at shown
  rw [finished]
  rw [ended] at started length finished foldBits bits shown ⊢
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  have decodes := Tier.decodes_of_bits _ (bitsOf := fun k => bits30.flatten.getD k 0)
    shown.1 started length foldBits bits
    (fun k below reply answered => (presents.work k (by omega) reply answered).mpr (ok _))
    ((presents.nonce 5 (by decide)).mpr (ok _))
  subst tower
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
    proof member scripted ends terminalSetup accepted decoded (sender := List.mem_cons_self)
    at₅ (layout30_fold r zMax rice 5) shape game₅ found
    (challengeTrace20 pub proof messages 5 Key30.level₅) (fun _ => rfl)
    tensor.at_ tensor.rounds tensor.before tensor.after tensor.held tensor.kept 0
  have linked := verifyProof_key30_traceLink (E := E) pub proof member scripted ends terminalSetup
    accepted decoded (pair := List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
    tensor.at_ tensor.rounds tensor.after tensor.kept (layout30_fold r zMax rice 6) (by decide)
    (setup30 r pub 6)
  dsimp only at tensored linked before
  obtain ⟨-, -, runs⟩ := tensored
  obtain ⟨segments, blocks, positioned, packedLength, -⟩ := linked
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
    rw [presents.reads.claim₅]
    exact before
  rw [before', trace_cast vars batched (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).1
    (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).2.1, (fold30_limits member).1] at runs
  have game := Tier.game_of_shows _ shown started runs
  refine ⟨by rw [finished]; have := presents.long; omega, decodes, _, _, _, ?θ, ?v,
    payloadOf Key30.level₆.opening.chain _ _
      (((stateBefore pub proof messages pub.ops (fusedIndex pub.layout 6)).fields.get?
        ⟨6, "opening_payload", none⟩).getD #[]),
    ?game, blocks, positioned, packedLength, ?claim⟩
  case game =>
    rw [segments]
    exact game
  case claim =>
    show (point.wire 492).data.claim₆ =
      Extract.TraceClaim.ofPoint _ ((point.wire 399).data.commit₆) _ _ _ _ _ _
    rw [presents.reads.claim₆, presents.reads.commit₆]
    rfl

end NightstreamFPrime.Spec.Compression.Akita.Replay
