import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Levels

/-! Theorem B of the join, direction "←", at the 17 checks of the range proofs and at the
`stage3.end` of a row of `key30.aks`, against the draws of the game of level 6 (Akita revision
`d50f700`, `verify_fold` of `fold/mod.rs`; ePrint 2026/1983, revision of 2026-11-23, (189): the
draws of one fold).

- `levelCap30_w26`, `rangeFrees30_w26`, `checks30_w26` and the forms for `Key30.w27`: each
  sum-check of level 6 of the skeleton of `layout30 r` has 17 rounds or less, no operation before
  the index 1753 ends the fused sum-check of level 6 or the tensor reduction of its claim, and the
  indices of the checks of each kind. `range30_facts` and `checks30_lists` are them for a row.
- `range30_ok`: when the path of level 6 on the states before its `fused.end` and before the
  terminal has the `foldDrawsSq` draws of its game, the step of each check at an index up to 1753
  has no stop when the run before it has none. After a stop, these states are the state of the
  stop, which has no round of the fused sum-check of level 6.
- `model30_draws6`: on a transcript that presents the bytes of a proof and that
  `Key30.Tower.accepts` accepts, the path of level 6 has these draws.
- `early30_ok`: the steps of the range checks (109 to 1753) and of `stage3.end` (275) have no stop
  when the run before them has none. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix countDraws
  countDraws_append)

open Replayer

section Skeleton

theorem levelCap30_w26 : levelCap 6 17 (sk30 Key30.w26) = true := by decide +kernel

theorem levelCap30_w27 : levelCap 6 17 (sk30 Key30.w27) = true := by decide +kernel

theorem rangeFrees30_w26 : frees ((sk30 Key30.w26).take 1753) []
    [⟨6, "fused", none⟩, ⟨7, "tensor.sumcheck", none⟩] = true := by
  decide +kernel

theorem rangeFrees30_w27 : frees ((sk30 Key30.w27).take 1753) []
    [⟨6, "fused", none⟩, ⟨7, "tensor.sumcheck", none⟩] = true := by
  decide +kernel

theorem checks30_w26 :
    ((sk30 Key30.w26).filter fun x => isFusedOp x.1).map (·.2) =
        [276, 527, 747, 949, 1204, 1509, 1812] ∧
      ((sk30 Key30.w26).filter fun x => isOpeningOp x.1).map (·.2) = [954, 1209, 1514, 1817] ∧
      ((sk30 Key30.w26).filter fun x => isTensorOp x.1).map (·.2) = [1012, 1264, 1566, 1869] ∧
      ((sk30 Key30.w26).filter fun x => isStage3Op x.1).map (·.2) = [275] ∧
      ((sk30 Key30.w26).filter fun x => isTerminalOp x.1).map (·.2) = [1877] ∧
      ((sk30 Key30.w26).filter fun x => isRangeOp x.1).map (·.2) =
        [109, 369, 447, 607, 676, 821, 884, 1082, 1142, 1331, 1388, 1449, 1450, 1634, 1691,
          1752, 1753] := by
  decide +kernel

theorem checks30_w27 :
    ((sk30 Key30.w27).filter fun x => isFusedOp x.1).map (·.2) =
        [276, 527, 747, 949, 1204, 1509, 1812] ∧
      ((sk30 Key30.w27).filter fun x => isOpeningOp x.1).map (·.2) = [954, 1209, 1514, 1817] ∧
      ((sk30 Key30.w27).filter fun x => isTensorOp x.1).map (·.2) = [1012, 1264, 1566, 1869] ∧
      ((sk30 Key30.w27).filter fun x => isStage3Op x.1).map (·.2) = [275] ∧
      ((sk30 Key30.w27).filter fun x => isTerminalOp x.1).map (·.2) = [1877] ∧
      ((sk30 Key30.w27).filter fun x => isRangeOp x.1).map (·.2) =
        [109, 369, 447, 607, 676, 821, 884, 1082, 1142, 1331, 1388, 1449, 1450, 1634, 1691,
          1752, 1753] := by
  decide +kernel

variable {r : Key30.Row}

/-- Each sum-check of level 6 of the skeleton of `layout30 r` has 17 rounds or less, and no
operation before the index 1753 ends the fused sum-check of level 6 or the tensor reduction of
its claim. -/
theorem range30_facts (member : r ∈ Key30.rows) : levelCap 6 17 (sk30 r) = true ∧
    frees ((sk30 r).take 1753) [] [⟨6, "fused", none⟩, ⟨7, "tensor.sumcheck", none⟩] = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact ⟨levelCap30_w26, rangeFrees30_w26⟩
  · exact ⟨levelCap30_w27, rangeFrees30_w27⟩

/-- The indices of the checks `fused.end`, `tensor.opening`, `tensor.end`, `stage3.end`, of the
terminal and of the checks of the range proofs in the skeleton of `layout30 r`. -/
theorem checks30_lists (member : r ∈ Key30.rows) :
    ((sk30 r).filter fun x => isFusedOp x.1).map (·.2) =
        [276, 527, 747, 949, 1204, 1509, 1812] ∧
      ((sk30 r).filter fun x => isOpeningOp x.1).map (·.2) = [954, 1209, 1514, 1817] ∧
      ((sk30 r).filter fun x => isTensorOp x.1).map (·.2) = [1012, 1264, 1566, 1869] ∧
      ((sk30 r).filter fun x => isStage3Op x.1).map (·.2) = [275] ∧
      ((sk30 r).filter fun x => isTerminalOp x.1).map (·.2) = [1877] ∧
      ((sk30 r).filter fun x => isRangeOp x.1).map (·.2) =
        [109, 369, 447, 607, 676, 821, 884, 1082, 1142, 1331, 1388, 1449, 1450, 1634, 1691,
          1752, 1753] := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact checks30_w26
  · exact checks30_w27

end Skeleton

section Stop

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- A first stop at a check up to the index 1753 against the draws of the game of level 6: when
the path of level 6 on the state before its `fused.end` and the state before the terminal has
`foldDrawsSq` draws or more, the step of a check at an index up to 1753 has no stop when the run
before it has none. -/
theorem range30_ok {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {c : ℕ} {key : Key} {check : Check}
    (at_ : pub.ops[c]? = some (.check key check)) (le : c ≤ 1753)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    (need : Extract.foldDrawsSq Key30.level₆.vars Key30.level₆.shape.certifiedBase
        (Key30.level₆.opening.compressed Key30.level₆.fold) ≤
      countDraws (foldPathIn E pub (fused30 pub proof messages 6) 6 (fold30 r 6)
          (setup30 r pub 6) (fold30 r 6).vars (fold30 r 6).batch ++
        tensoredPathIn E Key30.level₆.tail 6
          (stateBefore pub proof messages pub.ops (pub.ops.size - 1)))) :
    (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).1 = .ok () := by
  by_contra stopped
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    rw [script_erase scripted, layout, skeleton30]
  obtain ⟨cap, rangeFrees⟩ := range30_facts member
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, -, -, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at6
  have size : pub.ops.size - 1 = 1877 := by rw [frames.size]
  obtain ⟨-, -, -, -, -, -, compressed, arities, -, euclidean', -⟩ :=
    layout30_trace (L := Key30.level₆) member
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
      (layout30_fold r zMax rice 6)
  have kept : ∀ k, roundsIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 k =
        roundsIn (stateBefore pub proof messages pub.ops c) k := fun k =>
    check_keeps pub proof messages (fun s => roundsIn s k) (fun _ _ _ => rfl) (fun _ _ => rfl) c
      key check _
  have start : ∀ k, roundsIn (channelStart pub) k = [] := fun k => by
    unfold roundsIn
    rw [channelStart_empty]
    rfl
  have capped : ∀ k : Key, k.level = 6 → (roundsIn (((step pub proof messages c
      (.check key check)).run).run (stateBefore pub proof messages pub.ops c)).2 k).length ≤
        17 := fun k level => by
    rw [kept]
    unfold stateBefore
    refine rounds_capped pub proof messages k 17 _ _ (fun y inside m b same => ?_)
      (by rw [start]; exact Nat.zero_le _) before
    exact ended_le erased cap (List.mem_of_mem_take inside) same level
  have cut : pub.ops.zipIdx.toList.take c = (pub.ops.zipIdx.toList.take 1753).take c := by
    rw [List.take_take, Nat.min_eq_left le]
  have freed := joined_frees_take erased 1753 [] _ rangeFrees
  have free : ∀ k ∈ [(⟨6, "fused", none⟩ : Key), ⟨7, "tensor.sumcheck", none⟩],
      roundsIn (((step pub proof messages c (.check key check)).run).run
        (stateBefore pub proof messages pub.ops c)).2 k = [] := fun k member => by
    rw [kept]
    unfold stateBefore
    rw [roundsIn_free pub proof messages _ _ k fun y inside => frees_ends freed member y (by
      rw [cut] at inside
      exact List.mem_of_mem_take inside)]
    exact start k
  have fusedFree := free ⟨6, "fused", none⟩ List.mem_cons_self
  have tensorFree := free ⟨7, "tensor.sumcheck", none⟩ (List.mem_cons_of_mem _ List.mem_cons_self)
  have euclidean : (fold30 r 6).euclidean = true := by
    rw [euclidean']
    rfl
  have stagesLength : (wordsIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 6 (fold30 r 6)).stages.length = 2 := by
    show (productsIn _ 6 _).length = 2
    unfold productsIn
    rw [List.length_map, List.length_zipIdx, arities]
    decide +kernel
  have binZero : binDraws (fold30 r 6).compressed = 0 := by
    rw [compressed]
    decide +kernel
  have foldLe := countDraws_foldPathSq_le (E := E) (fold30 r 6).vars (fold30 r 6).batch
    (fold30 r 6).low (leafDegree (fold30 r 6).logBasis) (fold30 r 6).limit (fold30 r 6).compressed
    (wordsIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 6 (fold30 r 6))
    (normsIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 6)
    (stage2In pub (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 6 (fold30 r 6)).fused
    (finishIn (setup30 r pub 6) (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 6 (fold30 r 6)) (μ := 17)
    (fun Q member => by
      have member' : Q ∈ productsIn (((step pub proof messages c (.check key check)).run).run
        (stateBefore pub proof messages pub.ops c)).2 6
          ((productStages (fold30 r 6).logBasis).map (·.1)) := member
      unfold productsIn at member'
      obtain ⟨⟨arity, k⟩, -, rfl⟩ := List.mem_map.mp member'
      exact capped ⟨6, _, none⟩ rfl)
    (capped ⟨6, "norm.sumcheck", none⟩ rfl)
  have roundsLength : (wordsIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 6 (fold30 r 6)).rounds.length = 0 := by
    show (roundsIn _ ⟨6, "fused", none⟩).length = 0
    rw [fusedFree]
    rfl
  rw [stagesLength, roundsLength, binZero] at foldLe
  have tensorLe := countDraws_tensorPath_le (E := E) Key30.level₆.tail
    (recordedIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 ⟨6, "fused.point", none⟩).toList
    (firstIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 ⟨6, "witness_evaluation", none⟩)
    ((recordedIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 ⟨6 + 1, "tensor.partials", none⟩).getD 0
        Ext.zero)
    ((recordedIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 ⟨6 + 1, "tensor.partials", none⟩).getD 1
        Ext.zero)
    (firstIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 ⟨6 + 1, "tensor.eta", none⟩)
    (roundsIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 ⟨7, "tensor.sumcheck", none⟩)
    (firstIn (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).2 ⟨6 + 1, "tensor.final_claims", none⟩)
  have value : Extract.foldDrawsSq Key30.level₆.vars Key30.level₆.shape.certifiedBase
      (Key30.level₆.opening.compressed Key30.level₆.fold) = 76 := by decide +kernel
  rw [value, countDraws_append, fused30,
    stateBefore_stopped pub proof messages at_ (show c < fusedIndex pub.layout 6 by
      rw [at6]; omega) before stopped,
    stateBefore_stopped pub proof messages at_ (show c < pub.ops.size - 1 by
      rw [size]; omega) before stopped] at need
  have foldLe' : countDraws (foldPathIn E pub (((step pub proof messages c
      (.check key check)).run).run (stateBefore pub proof messages pub.ops c)).2 6 (fold30 r 6)
        (setup30 r pub 6) (fold30 r 6).vars (fold30 r 6).batch) ≤ 59 := by
    unfold foldPathIn
    rw [ite_eq_left euclidean]
    exact foldLe
  have tensorLe' : countDraws (tensoredPathIn E Key30.level₆.tail 6 (((step pub proof messages c
      (.check key check)).run).run (stateBefore pub proof messages pub.ops c)).2) ≤
        1 + (roundsIn (((step pub proof messages c (.check key check)).run).run
          (stateBefore pub proof messages pub.ops c)).2 ⟨7, "tensor.sumcheck", none⟩).length :=
    tensorLe
  rw [tensorFree] at tensorLe'
  exact absurd (need.trans (Nat.add_le_add foldLe' tensorLe')) (by decide)

end Stop

section Draws

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)
  (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- The draws of the path of the code of level 6: on a transcript that presents the bytes of a
proof of a row of `key30.aks` and that `Key30.Tower.accepts` accepts, the path of the fold of
level 6 and of the tensor reduction of its claim has the `foldDrawsSq` draws of `foldCheckSq` or
more, because the game of level 6 runs on it to `some`. -/
theorem model30_draws6
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point) :
    Extract.foldDrawsSq Key30.level₆.vars Key30.level₆.shape.certifiedBase
        (Key30.level₆.opening.compressed Key30.level₆.fold) ≤
      countDraws (foldPathIn E pub (fused30 pub proof messages 6) 6 (fold30 r 6)
          (setup30 r pub 6) (fold30 r 6).vars (fold30 r 6).batch ++
        tensoredPathIn E Key30.level₆.tail 6
          (stateBefore pub proof messages pub.ops (pub.ops.size - 1))) := by
  obtain ⟨-, -, -, -, -, started, -⟩ := numbers30 o shared
  have shown := presents.level₆
  have received : receiver30 pub ((6 : Fin 7) : ℕ) = pub.ops.size - 1 := by simp [receiver30]
  rw [path30_trace r pub proof messages 6 (by decide), received] at shown
  subst tower
  obtain ⟨-, -, -, -, -, -, -, -, l6, -⟩ := accepts
  obtain ⟨-, -, _, _, _, _, _, gameEq, -⟩ := l6
  rw [tensoredPathIn_eq]
  exact Extract.foldCheckSq_drawn (Tier.runs_of_shows _ shown started gameEq) rfl

/-- Theorem B "←" at the checks of the range proofs and at `stage3.end`: on a transcript that
presents the bytes of a proof of `layout30 r` and that `Key30.Tower.accepts` accepts, the step of
each check at an index up to 1753 has no stop when the run before it has none. The 17 range
checks are at 109 to 1753 and `stage3.end` is at 275 (`checks30_lists`). -/
theorem early30_ok {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point) {c : ℕ} (le : c ≤ 1753)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) :
    ∀ key check, pub.ops[c]? = some (.check key check) →
      (((step pub proof messages c (.check key check)).run).run
        (stateBefore pub proof messages pub.ops c)).1 = .ok () := fun _ _ at_ =>
  range30_ok pub proof messages member layout scripted at_ le before
    (model30_draws6 o shared pub proof messages tLast eLast tower presents accepts)

end Draws

end NightstreamFPrime.Spec.Compression.Akita.Replay
