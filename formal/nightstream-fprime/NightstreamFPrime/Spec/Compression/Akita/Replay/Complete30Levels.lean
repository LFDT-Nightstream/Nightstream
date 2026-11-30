import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Terminal

/-! Theorem B of the join, direction "←", at the packing levels of a row of `key30.aks` (Akita
revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 5.4 and Figure 4, steps 3
and 5; `Tier.Linked` of the model).

- `Tier.runs_of_shows`: the converse of `Tier.game_of_shows`. When a level shows a path of the
  code and its game is `pure result`, its checks run on this path to `result`.
- `levels30_of`: the shapes `FusedAt` at the `fused.end` of each level of a script of
  `layout30 r`.
- `openingShape30`, `openings30_of`, `opening30_of`: the check `tensor.opening` of the levels 4
  to 7 at 954, 1209, 1514 and 1817, after the `fused.end` of the level before it with no write
  of its claim between them.
- `model30_level1` to `model30_level6`: on a transcript that presents the bytes of a proof and
  that `Key30.Tower.accepts` accepts, when the run before the `fused.end` of the level has no
  stop, the game of its fold runs on the path of the code to the result of `foldRunIn`, and to
  `some` (the levels 1 and 2), or with the tensor reduction of its claim to `some` (the levels 3
  to 6). The statement of the game is the statement of the code by `key30_offLink_before`,
  `key30_packLink_before` and `key30_traceLink_before`.
- `level30_ok₁` to `level30_ok₆`: these steps of `fused.end`, `tensor.opening` and `tensor.end`
  of each level have no stop when the run before them has none (`fused_ok_of_run`,
  `level_ok_of_model`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

/-- The converse of `Tier.game_of_shows`: when a level shows the fold challenges `c` and a path,
and its game is `pure result`, the checks of the level run on this path to `result`. -/
theorem Tier.runs_of_shows {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
    {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [Fintype Coord] [DecidableEq Coord]
    [Fintype Slot] [Nonempty Slot] {total : ℕ}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source)
    {point : Prefix Wire (Option Coord → Slot) total} {c : (b : Block) → Ring b}
    {path : List Move} {source : Source} {a : ℕ} (shows : Tier.Shows T c path source point)
    (started : T.start = a) {result : Result} (game : T.game source point = .pure result) :
    (T.check (point.wire a) c source).Runs path result := by
  obtain ⟨⟨reply, answered, decodedAt⟩, presented⟩ := shows
  have challenged : T.challenge point = c :=
    Extract.challengeAt_of_reply _ _ _ answered decodedAt
  subst started challenged
  exact (Extract.Tier.game_eq_pure_iff T source point presented result).mp game

/-- The shapes at the `fused.end` of each level of a script of `layout30 r` on `pub.ops`. -/
theorem levels30_of {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ} {pub : Public}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (ℓ : Fin 7) :
    FusedAt pub.ops ℓ (fold30 r ℓ) (fusedIndex pub.layout ℓ) := by
  have facts := script30 member (layout ▸ scripted)
  rw [layout]
  exact (facts.2.2.2.2 ℓ).1

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)


/-- On the skeleton of `layout30 r`: the check `tensor.opening` of the level `level + 1` is at
`o`, and no operation from the `fused.end` of the level `level` at `c` to `o` writes the claim of
the level `level`. -/
def openingShape30 (r : Key30.Row) (level c o : ℕ) : Bool :=
  ((skeleton (layout30 r 0 0))[o]?).any (isOpeningOf level) &&
    frees (((sk30 r).take o).drop c)
      [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] []

theorem openings30_w26 : openingShape30 Key30.w26 3 949 954 = true ∧
    openingShape30 Key30.w26 4 1204 1209 = true ∧ openingShape30 Key30.w26 5 1509 1514 = true ∧
    openingShape30 Key30.w26 6 1812 1817 = true := by
  decide +kernel

theorem openings30_w27 : openingShape30 Key30.w27 3 949 954 = true ∧
    openingShape30 Key30.w27 4 1204 1209 = true ∧ openingShape30 Key30.w27 5 1509 1514 = true ∧
    openingShape30 Key30.w27 6 1812 1817 = true := by
  decide +kernel

/-- The checks `tensor.opening` of the levels 4 to 7 of each row of `key30.aks`. -/
theorem openings30_of (member : r ∈ Key30.rows) : openingShape30 r 3 949 954 = true ∧
    openingShape30 r 4 1204 1209 = true ∧ openingShape30 r 5 1509 1514 = true ∧
    openingShape30 r 6 1812 1817 = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact openings30_w26
  · exact openings30_w27

theorem opening30_of {ops : Array Op} (erased : ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    {level c o : ℕ} (shaped : openingShape30 r level c o = true) :
    ops[o]? = some (.check ⟨level + 1, "tensor.opening", none⟩
        (.tensorOpening ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩
          ⟨level + 1, "tensor.partials", none⟩)) ∧
      frees ((ops.zipIdx.toList.take o).drop c)
        [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] [] = true := by
  unfold openingShape30 at shaped
  simp only [Bool.and_eq_true] at shaped
  exact ⟨erased_check erased (erased_matched (fun _ h => isOpeningOf_sound h) shaped.1),
    joined_frees erased _ _ _ _ shaped.2⟩

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- Theorem B "←" at level 1: on a transcript that presents the bytes of a proof of `layout30 r`
and that `Key30.Tower.accepts` accepts, when the run before the `fused.end` of level 1 has no
stop, the game of its fold with the two groups runs on the path of the code to the result of
`foldRunIn` and to `some`. -/
theorem model30_level1 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 1).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1))
      (channelStart pub)).1 = .ok ()) :
    ∃ (g : Game (Option (List E × E))) (x : List E × E),
      g.Runs (foldPathIn E pub (fused30 pub proof messages 1) 1 (fold30 r 1) (setup30 r pub 1)
          (fold30 r 1).vars (fold30 r 1).batch)
        ((foldRunIn pub (fused30 pub proof messages 1) 1 (fold30 r 1)).map fun o =>
          (o.1.map Ext.into, o.2.into)) ∧
      g.Runs (foldPathIn E pub (fused30 pub proof messages 1) 1 (fold30 r 1) (setup30 r pub 1)
          (fold30 r 1).vars (fold30 r 1).batch) (some x) := by
  obtain ⟨⟨started, -⟩, -⟩ := numbers30 o shared
  have shown := presents.level₁
  rw [path30_fold r pub proof messages 1 (by decide) (by decide)] at shown
  subst tower
  obtain ⟨-, -, -, l1, -⟩ := accepts
  obtain ⟨-, -, _, _, _, _, _, gameEq, -⟩ := l1
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨at0, at1, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at0 at1
  have frame : OffFrame pub.ops (fusedIndex pub.layout 0) 277 278 279 (fusedIndex pub.layout 1) := by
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
    rw [presents.reads.claim₁]
    exact rooted
  rw [rooted', batch_cast (β := fun _ => basis E) vars batched (Key30.level₁_sized r member).1
    (Key30.level₁_sized r member).2.1 (Key30.level₁_sized r member).2.2.1] at runs
  exact ⟨_, _, runs, Tier.runs_of_shows _ shown started gameEq⟩

/-- Theorem B "←" at level 2: on a transcript that presents the bytes of a proof of `layout30 r`
and that `Key30.Tower.accepts` accepts, when the run before the `fused.end` of level 2 has no
stop, the game of its fold runs on the path of the code to the result of `foldRunIn` and to
`some`. -/
theorem model30_level2 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 2).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2))
      (channelStart pub)).1 = .ok ()) :
    ∃ (g : Game (Option (List E × E))) (x : List E × E),
      g.Runs (foldPathIn E pub (fused30 pub proof messages 2) 2 (fold30 r 2) (setup30 r pub 2)
          (fold30 r 2).vars (fold30 r 2).batch)
        ((foldRunIn pub (fused30 pub proof messages 2) 2 (fold30 r 2)).map fun o =>
          (o.1.map Ext.into, o.2.into)) ∧
      g.Runs (foldPathIn E pub (fused30 pub proof messages 2) 2 (fold30 r 2) (setup30 r pub 2)
          (fold30 r 2).vars (fold30 r 2).batch) (some x) := by
  obtain ⟨-, ⟨started, -⟩, -⟩ := numbers30 o shared
  have shown := presents.level₂
  rw [path30_fold r pub proof messages 2 (by decide) (by decide)] at shown
  subst tower
  obtain ⟨-, -, -, -, l2, -⟩ := accepts
  obtain ⟨-, -, _, _, _, _, _, gameEq, -⟩ := l2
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
    rw [presents.reads.claim₂]
    exact packed
  rw [packed', lifted_cast (β := basis E) vars batched (Key30.level₂_sized r member).1
    (Key30.level₂_sized r member).2.1 (Key30.level₂_sized r member).2.2.1] at runs
  exact ⟨_, _, runs, Tier.runs_of_shows _ shown started gameEq⟩

/-- Theorem B "←" at level 3: on a transcript that presents the bytes of a proof of `layout30 r`
and that `Key30.Tower.accepts` accepts, when the run before the `fused.end` of level 3 has no
stop, the game of its fold runs on the path of the code to the result of `foldRunIn`, and with
the tensor reduction of its claim it runs to `some`. -/
theorem model30_level3 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 3).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3))
      (channelStart pub)).1 = .ok ()) :
    ∃ (g : Game (Option (List E × E))) (x : List E × E × E),
      g.Runs (foldPathIn E pub (fused30 pub proof messages 3) 3 (fold30 r 3) (setup30 r pub 3)
          (fold30 r 3).vars (fold30 r 3).batch)
        ((foldRunIn pub (fused30 pub proof messages 3) 3 (fold30 r 3)).map fun o =>
          (o.1.map Ext.into, o.2.into)) ∧
      (g.bind fun
        | none => .pure none
        | some (r2, v) => tensorCheck (Key30.level₃ r).tail 0 r2 v).Runs
        (foldPathIn E pub (fused30 pub proof messages 3) 3 (fold30 r 3) (setup30 r pub 3)
            (fold30 r 3).vars (fold30 r 3).batch ++
          tensoredPathIn E (Key30.level₃ r).tail 3
            (stateBefore pub proof messages pub.ops (fusedIndex pub.layout 4)))
        (some x) := by
  obtain ⟨-, -, ⟨started, -⟩, -⟩ := numbers30 o shared
  have shown := presents.level₃
  rw [path30_trace r pub proof messages 3 (by decide), receiver30_lt pub (by decide)] at shown
  subst tower
  obtain ⟨-, -, -, -, -, l3, -⟩ := accepts
  obtain ⟨-, -, _, _, _, _, _, _, gameEq, -⟩ := l3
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
    rw [presents.reads.claim₃]
    exact packed
  rw [packed', lifted_cast (β := basis E) vars batched (Key30.level₃_sized r member).1
    (Key30.level₃_sized r member).2.1 (Key30.level₃_sized r member).2.2.1] at runs
  exact ⟨_, _, runs, by rw [tensoredPathIn_eq]; exact Tier.runs_of_shows _ shown started gameEq⟩

/-- Theorem B "←" at level 4: on a transcript that presents the bytes of a proof of `layout30 r`
and that `Key30.Tower.accepts` accepts, when the run before the `fused.end` of level 4 has no
stop, the game of its fold runs on the path of the code to the result of `foldRunIn`, and with
the tensor reduction of its claim it runs to `some`. -/
theorem model30_level4 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 4).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4))
      (channelStart pub)).1 = .ok ()) :
    ∃ (g : Game (Option (List E × E))) (x : List E × E × E),
      g.Runs (foldPathIn E pub (fused30 pub proof messages 4) 4 (fold30 r 4) (setup30 r pub 4)
          (fold30 r 4).vars (fold30 r 4).batch)
        ((foldRunIn pub (fused30 pub proof messages 4) 4 (fold30 r 4)).map fun o =>
          (o.1.map Ext.into, o.2.into)) ∧
      (g.bind fun
        | none => .pure none
        | some (r2, v) => tensorCheck Key30.level₄.tail 0 r2 v).Runs
        (foldPathIn E pub (fused30 pub proof messages 4) 4 (fold30 r 4) (setup30 r pub 4)
            (fold30 r 4).vars (fold30 r 4).batch ++
          tensoredPathIn E Key30.level₄.tail 4
            (stateBefore pub proof messages pub.ops (fusedIndex pub.layout 5)))
        (some x) := by
  obtain ⟨-, -, -, ⟨started, -⟩, -⟩ := numbers30 o shared
  have shown := presents.level₄
  rw [path30_trace r pub proof messages 4 (by decide), receiver30_lt pub (by decide)] at shown
  subst tower
  obtain ⟨-, -, -, -, -, -, l4, -⟩ := accepts
  obtain ⟨-, -, _, _, _, _, _, _, gameEq, -⟩ := l4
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
  have link := (key30_traceLink_before (E := E) pub proof member aligned (pair := List.mem_cons_self)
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
    rw [presents.reads.claim₄]
    exact link
  rw [before', trace_cast vars batched Key30.level₄_sized.1 Key30.level₄_sized.2.1] at runs
  exact ⟨_, _, runs, by rw [tensoredPathIn_eq]; exact Tier.runs_of_shows _ shown started gameEq⟩

/-- Theorem B "←" at level 5: on a transcript that presents the bytes of a proof of `layout30 r`
and that `Key30.Tower.accepts` accepts, when the run before the `fused.end` of level 5 has no
stop, the game of its fold with the norm stage runs on the path of the code to the result of
`foldRunIn`, and with the tensor reduction of its claim it runs to `some`. -/
theorem model30_level5 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 5).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5))
      (channelStart pub)).1 = .ok ()) :
    ∃ (g : Game (Option (List E × E))) (x : List E × E × E),
      g.Runs (foldPathIn E pub (fused30 pub proof messages 5) 5 (fold30 r 5) (setup30 r pub 5)
          (fold30 r 5).vars (fold30 r 5).batch)
        ((foldRunIn pub (fused30 pub proof messages 5) 5 (fold30 r 5)).map fun o =>
          (o.1.map Ext.into, o.2.into)) ∧
      (g.bind fun
        | none => .pure none
        | some (r2, v) => tensorCheck Key30.level₅.tail 0 r2 v).Runs
        (foldPathIn E pub (fused30 pub proof messages 5) 5 (fold30 r 5) (setup30 r pub 5)
            (fold30 r 5).vars (fold30 r 5).batch ++
          tensoredPathIn E Key30.level₅.tail 5
            (stateBefore pub proof messages pub.ops (fusedIndex pub.layout 6)))
        (some x) := by
  obtain ⟨-, -, -, -, ⟨started, -⟩, -⟩ := numbers30 o shared
  have shown := presents.level₅
  rw [path30_trace r pub proof messages 5 (by decide), receiver30_lt pub (by decide)] at shown
  subst tower
  obtain ⟨-, -, -, -, -, -, -, l5, -⟩ := accepts
  obtain ⟨-, -, _, _, _, _, _, _, gameEq, -⟩ := l5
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
    rw [presents.reads.claim₅]
    exact link
  rw [before', trace_cast vars batched (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).1
    (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).2.1, (fold30_limits member).1] at runs
  exact ⟨_, _, runs, by rw [tensoredPathIn_eq]; exact Tier.runs_of_shows _ shown started gameEq⟩

/-- Theorem B "←" at level 6: on a transcript that presents the bytes of a proof of `layout30 r`
and that `Key30.Tower.accepts` accepts, when the run before the `fused.end` of level 6 has no
stop, the game of its fold with the norm stage runs on the path of the code to the result of
`foldRunIn`, and with the tensor reduction of its claim at the terminal it runs to `some`. -/
theorem model30_level6 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 6).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6))
      (channelStart pub)).1 = .ok ()) :
    ∃ (g : Game (Option (List E × E))) (x : List E × E × E),
      g.Runs (foldPathIn E pub (fused30 pub proof messages 6) 6 (fold30 r 6) (setup30 r pub 6)
          (fold30 r 6).vars (fold30 r 6).batch)
        ((foldRunIn pub (fused30 pub proof messages 6) 6 (fold30 r 6)).map fun o =>
          (o.1.map Ext.into, o.2.into)) ∧
      (g.bind fun
        | none => .pure none
        | some (r2, v) => tensorCheck Key30.level₆.tail 0 r2 v).Runs
        (foldPathIn E pub (fused30 pub proof messages 6) 6 (fold30 r 6) (setup30 r pub 6)
            (fold30 r 6).vars (fold30 r 6).batch ++
          tensoredPathIn E Key30.level₆.tail 6
            (stateBefore pub proof messages pub.ops (pub.ops.size - 1)))
        (some x) := by
  obtain ⟨-, -, -, -, -, started, -⟩ := numbers30 o shared
  have shown := presents.level₆
  have received : receiver30 pub ((6 : Fin 7) : ℕ) = pub.ops.size - 1 := by simp [receiver30]
  rw [path30_trace r pub proof messages 6 (by decide), received] at shown
  subst tower
  obtain ⟨-, -, -, -, -, -, -, -, l6, -⟩ := accepts
  obtain ⟨-, -, _, _, _, _, _, gameEq, -⟩ := l6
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
    rw [presents.reads.claim₆]
    exact link
  rw [before', trace_cast vars batched
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).1
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).2.1,
    (fold30_limits member).2] at runs
  exact ⟨_, _, runs, by rw [tensoredPathIn_eq]; exact Tier.runs_of_shows _ shown started gameEq⟩

/-- Theorem B "←" at the `fused.end` of the levels 1 and 2: after a run without a stop before
it, its step has no stop. -/
theorem level30_ok₁₂ {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point) :
    ((runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1))
        (channelStart pub)).1 = .ok () → StepOk pub proof messages (fusedIndex pub.layout 1)) ∧
      ((runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2))
        (channelStart pub)).1 = .ok () → StepOk pub proof messages (fusedIndex pub.layout 2)) := by
  have levels := levels30_of member layout scripted
  have at₁ : pub.ops[fusedIndex pub.layout 1]? =
      some (.check ⟨1, "fused.end", none⟩ (.fused 1 (fold30 r 1))) := (levels 1).at_
  have at₂ : pub.ops[fusedIndex pub.layout 2]? =
      some (.check ⟨2, "fused.end", none⟩ (.fused 2 (fold30 r 2))) := (levels 2).at_
  obtain ⟨i₁, a₁, e₁, shape₁⟩ := (levels 1).shape
  obtain ⟨i₂, a₂, e₂, shape₂⟩ := (levels 2).shape
  have shaped₁ : foldShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1 (fold30 r 1)
      i₁ a₁ e₁ = true := shape₁
  have shaped₂ : foldShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2 (fold30 r 2)
      i₂ a₂ e₂ = true := shape₂
  refine ⟨fun before op found => ?_, fun before op found => ?_⟩
  · rw [at₁] at found
    cases found
    obtain ⟨g, x, fold, model⟩ := model30_level1 o shared pub proof messages tLast eLast layout
      scripted aligned (expanded 1) tower presents accepts before
    exact fused_ok_of_run pub proof messages shaped₁ before fold model
  · rw [at₂] at found
    cases found
    obtain ⟨g, x, fold, model⟩ := model30_level2 o shared pub proof messages tLast eLast layout
      scripted aligned (expanded 2) tower presents accepts before
    exact fused_ok_of_run pub proof messages shaped₂ before fold model

/-- The steps of `fused.end`, `tensor.opening` and `tensor.end` of a level from the model:
`level_ok_of_model` with each step as `StepOk`. -/
theorem stepOk_of_model (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    {level c o t c' ν : ℕ} {F : Fold}
    (fusedAt : pub.ops[c]? = some (.check ⟨level, "fused.end", none⟩ (.fused level F)))
    (shaped : ∃ r a e, foldShape (pub.ops.zipIdx.toList.take c) level F r a e = true)
    (frame : TensorFrame pub.ops level ν c t c')
    (openingAt : pub.ops[o]? = some (.check ⟨level + 1, "tensor.opening", none⟩
      (.tensorOpening ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩
        ⟨level + 1, "tensor.partials", none⟩)))
    (held : frees ((pub.ops.zipIdx.toList.take o).drop c)
      [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] [] = true)
    (co : c < o) (ot : o < t) (tc : t < c') {path : List Move}
    (model : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
        .ok () →
      ∃ (g : Game (Option (List E × E))) (x : List E × E × E),
        g.Runs path ((foldRunIn pub (stateBefore pub proof messages pub.ops c) level F).map
          fun o => (o.1.map Ext.into, o.2.into)) ∧
        (g.bind fun
          | none => .pure none
          | some (r2, v) => tensorCheck ν 0 r2 v).Runs
          (path ++ tensoredPathIn E ν level (stateBefore pub proof messages pub.ops c'))
          (some x)) :
    ((runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () →
        StepOk pub proof messages c) ∧
      ((runFrom pub proof messages (pub.ops.zipIdx.toList.take o) (channelStart pub)).1 =
        .ok () → StepOk pub proof messages o) ∧
      ((runFrom pub proof messages (pub.ops.zipIdx.toList.take t) (channelStart pub)).1 =
        .ok () → StepOk pub proof messages t) := by
  obtain ⟨i, a, e, shape⟩ := shaped
  obtain ⟨fusedOk, openingOk, tensorOk⟩ := level_ok_of_model pub proof messages aligned fusedAt
    shape frame openingAt held co ot tc model
  refine ⟨fun before op found => ?_, fun before op found => ?_, fun before op found => ?_⟩
  · rw [fusedAt] at found
    cases found
    exact fusedOk before
  · rw [openingAt] at found
    cases found
    exact openingOk before
  · rw [frame.at_] at found
    cases found
    exact tensorOk before

/-- Theorem B "←" at the levels 3 to 6: on a transcript that presents the bytes of a proof of
`layout30 r` and that `Key30.Tower.accepts` accepts, the steps of the `fused.end` of each level,
of the `tensor.opening` (954, 1209, 1514, 1817) and of the `tensor.end` (1012, 1264, 1566, 1869)
of its claim have no stop when the run before them has none. -/
theorem level30_ok₃₆ {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point) :
    ∀ c ∈ [fusedIndex pub.layout 3, 954, 1012, fusedIndex pub.layout 4, 1209, 1264,
        fusedIndex pub.layout 5, 1514, 1566, fusedIndex pub.layout 6, 1817, 1869],
      (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () →
        StepOk pub proof messages c := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    rw [script_erase scripted, layout, skeleton30]
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, at3, at4, at5, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at3 at4 at5 at6
  have last : pub.ops.size - 1 = 1877 := by rw [frames.size]
  have levels := levels30_of member layout scripted
  obtain ⟨o3, o4, o5, o6⟩ := openings30_of member
  obtain ⟨open3, held3⟩ := opening30_of erased o3
  obtain ⟨open4, held4⟩ := opening30_of erased o4
  obtain ⟨open5, held5⟩ := opening30_of erased o5
  obtain ⟨open6, held6⟩ := opening30_of erased o6
  rw [← at3] at held3
  rw [← at4] at held4
  rw [← at5] at held5
  rw [← at6] at held6
  have frame3 : TensorFrame pub.ops 3 (Key30.level₃ r).tail (fusedIndex pub.layout 3) 1012
      (fusedIndex pub.layout 4) := by
    rw [at3, at4]
    exact frames.tensor₄
  have frame4 : TensorFrame pub.ops 4 Key30.level₄.tail (fusedIndex pub.layout 4) 1264
      (fusedIndex pub.layout 5) := by
    rw [at4, at5]
    exact frames.tensor₅
  have frame5 : TensorFrame pub.ops 5 Key30.level₅.tail (fusedIndex pub.layout 5) 1566
      (fusedIndex pub.layout 6) := by
    rw [at5, at6]
    exact frames.tensor₆
  have frame6 : TensorFrame pub.ops 6 Key30.level₆.tail (fusedIndex pub.layout 6) 1869
      (pub.ops.size - 1) := by
    rw [at6, last]
    exact frames.tensorL
  have at3' : pub.ops[fusedIndex pub.layout 3]? =
      some (.check ⟨3, "fused.end", none⟩ (.fused 3 (fold30 r 3))) := (levels 3).at_
  have shape3 : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) 3
      (fold30 r 3) i a e = true := (levels 3).shape
  have ok3 := stepOk_of_model pub proof messages aligned at3' shape3 frame3
    open3 held3 (by rw [at3]; decide) (by decide) (by rw [at4]; decide)
    (model30_level3 o shared pub proof messages tLast eLast layout scripted aligned (expanded 3)
      tower presents accepts)
  have at4' : pub.ops[fusedIndex pub.layout 4]? =
      some (.check ⟨4, "fused.end", none⟩ (.fused 4 (fold30 r 4))) := (levels 4).at_
  have shape4 : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4)) 4
      (fold30 r 4) i a e = true := (levels 4).shape
  have ok4 := stepOk_of_model pub proof messages aligned at4' shape4 frame4
    open4 held4 (by rw [at4]; decide) (by decide) (by rw [at5]; decide)
    (model30_level4 o shared pub proof messages tLast eLast layout scripted aligned (expanded 4)
      tower presents accepts)
  have at5' : pub.ops[fusedIndex pub.layout 5]? =
      some (.check ⟨5, "fused.end", none⟩ (.fused 5 (fold30 r 5))) := (levels 5).at_
  have shape5 : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5)) 5
      (fold30 r 5) i a e = true := (levels 5).shape
  have ok5 := stepOk_of_model pub proof messages aligned at5' shape5 frame5
    open5 held5 (by rw [at5]; decide) (by decide) (by rw [at6]; decide)
    (model30_level5 o shared pub proof messages tLast eLast layout scripted aligned (expanded 5)
      tower presents accepts)
  have at6' : pub.ops[fusedIndex pub.layout 6]? =
      some (.check ⟨6, "fused.end", none⟩ (.fused 6 (fold30 r 6))) := (levels 6).at_
  have shape6 : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6)) 6
      (fold30 r 6) i a e = true := (levels 6).shape
  have ok6 := stepOk_of_model pub proof messages aligned at6' shape6 frame6
    open6 held6 (by rw [at6]; decide) (by decide) (by rw [last]; decide)
    (model30_level6 o shared pub proof messages tLast eLast layout scripted aligned (expanded 6)
      tower presents accepts)
  intro c member
  simp only [List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact ok3.1
  · exact ok3.2.1
  · exact ok3.2.2
  · exact ok4.1
  · exact ok4.2.1
  · exact ok4.2.2
  · exact ok5.1
  · exact ok5.2.1
  · exact ok5.2.2
  · exact ok6.1
  · exact ok6.2.1
  · exact ok6.2.2
