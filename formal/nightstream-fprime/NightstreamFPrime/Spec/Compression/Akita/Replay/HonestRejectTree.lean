import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestReject
import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalCells

/-! The paths of the range proof of a fold of the code up to a failed check (Akita, ePrint
2026/1983, revision of 2026-11-23, Figure 6, Section 6.3 and Section 7; `treePath` and `normPath`
of `Replay/Range.lean`, `treeFull` and `normFull` of `Replay/CausalSegments.lean`).

- `treePath_cons`: the path of a product stage is its rounds and the claims of its children, and
  the batch challenge and the later stages only when the stage holds (`stageOut`).
- `treePath_prefix`: the path of the range tree of the code is a prefix of `treeFull`, the path
  with no condition, when the path of the last stage is a prefix of the path after it.
- `afterDraws_eqCodePath_add`: the draws of an equality sum-check are its rounds.
- `dummyRounds`: rounds of zeros with a given count and length. The checks of a stage that fails
  do not read the stages after it, so these rounds take their place.
- `foldCheckSq_norm_none`: when the range tree with the norm stage of the code has no result, the
  checks `foldCheckSq` of a fold on the Euclidean route end in `none` on the path of the draws
  `α`, `τ_0`, `τ_1` and of the range tree (the form of `foldCheck_range_none`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (afterDraws)

open Replayer

section Paths

variable {K : Type} [Field K] (φ : Ext → K)

/-- The path of the product stage `S`: its rounds, the claims of its children, and the batch
challenge and the later stages only when the stage holds. -/
theorem treePath_cons (last : ℕ → (ℕ → Ext) → List Ext → Ext → List Move) (S : Product)
    (rest : List Product) (nodes : ℕ) (weights : ℕ → Ext) (point : List Ext) (claim : Ext) :
    treePath φ last (S :: rest) nodes weights point claim =
      eqCodePath φ S.arity S.rounds ++
        Move.recv (listFn (nodes * S.arity) (S.children.map φ)) ::
          match stageOut S nodes weights point claim with
          | none => []
          | some ended => Move.draw (φ S.gamma) ::
              treePath φ last rest (nodes * S.arity) (powExt S.gamma) ended.point
                (batched (nodes * S.arity) S.children S.gamma) := by
  show (eqCodePath φ S.arity S.rounds ++
      Move.recv (listFn (nodes * S.arity) (S.children.map φ)) ::
        match eqRun claim Ext.one point S.rounds with
        | none => []
        | some ended =>
            if ended.claim.same (stageEnd nodes S.arity weights S.children) then
              Move.draw (φ S.gamma) :: treePath φ last rest (nodes * S.arity) (powExt S.gamma)
                ended.point (batched (nodes * S.arity) S.children S.gamma)
            else []) = _
  unfold stageOut
  cases eqRun claim Ext.one point S.rounds with
  | none => rfl
  | some ended =>
      by_cases holds : ended.claim.same (stageEnd nodes S.arity weights S.children) = true
      · simp only [holds, ↓reduceIte]
      · simp only [holds, Bool.false_eq_true, ↓reduceIte]

/-- The path of the range tree of the code is a prefix of `treeFull`, when the path of the last
stage is a prefix of the path `last'` after the batched claim. -/
theorem treePath_prefix {last : ℕ → (ℕ → Ext) → List Ext → Ext → List Move}
    {last' : Ext → List Move}
    (ends : ∀ nodes weights point claim, ∃ tail, last nodes weights point claim ++ tail = last' claim) :
    ∀ (stages : List Product) (nodes : ℕ) (weights : ℕ → Ext) (point : List Ext) (claim : Ext),
      ∃ tail, treePath φ last stages nodes weights point claim ++ tail =
        treeFull φ last' stages nodes claim
  | [], nodes, weights, point, claim => ends nodes weights point claim
  | S :: rest, nodes, weights, point, claim => by
      rw [treePath_cons]
      show ∃ tail, _ = eqCodePath φ S.arity S.rounds ++
        Move.recv (listFn (nodes * S.arity) (S.children.map φ)) ::
          Move.draw (φ S.gamma) ::
            treeFull φ last' rest (nodes * S.arity) (batched (nodes * S.arity) S.children S.gamma)
      cases stageOut S nodes weights point claim with
      | none =>
          refine ⟨Move.draw (φ S.gamma) ::
            treeFull φ last' rest (nodes * S.arity) (batched (nodes * S.arity) S.children S.gamma),
            ?_⟩
          rw [List.append_assoc, List.cons_append, List.nil_append]
      | some ended =>
          obtain ⟨tail, equal⟩ := treePath_prefix ends rest (nodes * S.arity) (powExt S.gamma)
            ended.point (batched (nodes * S.arity) S.children S.gamma)
          refine ⟨tail, ?_⟩
          rw [List.append_assoc, List.cons_append, List.cons_append, equal]

/-- The draws of an equality sum-check are its rounds: after them, the path after it. -/
theorem afterDraws_eqCodePath_add (D j : ℕ) :
    ∀ (rounds : List (List Ext × Ext)) (second : List Move),
      afterDraws (eqCodePath φ D rounds ++ second) (rounds.length + j) = afterDraws second j
  | [], second => by
      rw [List.length_nil, Nat.zero_add]
      rfl
  | (message, r) :: rounds, second => by
      show afterDraws (Move.recv (listFn D (message.map φ)) :: Move.draw (φ r) ::
        (eqCodePath φ D rounds ++ second)) (rounds.length + 1 + j) = _
      rw [show rounds.length + 1 + j = rounds.length + j + 1 by omega]
      exact afterDraws_eqCodePath_add D j rounds second

/-- The draws of a plain sum-check are its rounds: after them, the path after it. -/
theorem afterDraws_plainPath_add (d j : ℕ) :
    ∀ (claim : Ext) (rounds : List (List Ext × Ext)) (second : List Move),
      afterDraws (plainPath φ d claim rounds ++ second) (rounds.length + j) = afterDraws second j
  | _, [], second => by
      rw [List.length_nil, Nat.zero_add]
      rfl
  | claim, (message, r) :: rounds, second => by
      show afterDraws (Move.recv (coefficients (d + 1) (plainPoly (φ claim) (message.map φ))) ::
        Move.draw (φ r) :: (plainPath φ d (plainStep claim message r) rounds ++ second))
        (rounds.length + 1 + j) = _
      rw [show rounds.length + 1 + j = rounds.length + j + 1 by omega]
      exact afterDraws_plainPath_add d j _ rounds second

/-- After the draws `α`, `τ_0`, `τ_1` and the rounds of a product stage, the messages are the
claims of its children. -/
theorem segments_stageCut {A B C M : Type} (a : A) (b : B) (c : C) (D : ℕ)
    (rounds : List (List Ext × Ext)) (children : M) :
    Extract.segments (Move.draw a :: Move.draw b :: Move.draw c ::
      (eqCodePath φ D rounds ++ [Move.recv children])) (rounds.length + 3) =
        [Move.recv children] := by
  unfold Extract.segments
  show Extract.leading (afterDraws (eqCodePath φ D rounds ++ [Move.recv children])
    (rounds.length + 0)) = _
  rw [afterDraws_eqCodePath_add]
  rfl

/-- After the draws `α`, `τ_0`, `τ_1`, a product stage that holds and the next rounds of an
equality sum-check, the messages are the messages after these rounds. -/
theorem segments_secondCut {A B C G M : Type} (a : A) (b : B) (c : C) (D D' : ℕ)
    (rounds rounds' : List (List Ext × Ext)) (children : M) (γ : G) (rest : List Move) :
    Extract.segments (Move.draw a :: Move.draw b :: Move.draw c ::
      (eqCodePath φ D rounds ++ Move.recv children :: Move.draw γ ::
        (eqCodePath φ D' rounds' ++ rest))) (rounds.length + rounds'.length + 4) =
        Extract.leading rest := by
  unfold Extract.segments
  rw [show rounds.length + rounds'.length + 4 = rounds.length + (rounds'.length + 1) + 3 by omega]
  show Extract.leading (afterDraws (eqCodePath φ D rounds ++ Move.recv children :: Move.draw γ ::
    (eqCodePath φ D' rounds' ++ rest)) (rounds.length + (rounds'.length + 1))) = _
  rw [afterDraws_eqCodePath_add]
  show Extract.leading (afterDraws (eqCodePath φ D' rounds' ++ rest) (rounds'.length + 0)) = _
  rw [afterDraws_eqCodePath_add, Extract.afterDraws_zero]

end Paths

/-- `count` rounds of zeros with `length` elements each. -/
def dummyRounds (count length : ℕ) : List (List Ext × Ext) :=
  List.replicate count (List.replicate length Ext.zero, Ext.zero)

theorem dummyRounds_length (count length : ℕ) : (dummyRounds count length).length = count :=
  List.length_replicate

theorem dummyRounds_lengths (count length : ℕ) :
    ∀ x ∈ dummyRounds count length, x.1.length = length := by
  intro x member
  obtain rfl := List.eq_of_mem_replicate member
  exact List.length_replicate

/-- A range tree whose first stage fails has no result for each last stage: `stageOut` of the
first stage is `none`. -/
theorem stageOut_none_of_tree {S : Product} {nodes : ℕ} {weights : ℕ → Ext} {point : List Ext}
    {claim : Ext} (none_ : treeRun (fun _ _ _ _ => some ()) [S] nodes weights point claim = none) :
    stageOut S nodes weights point claim = none := by
  rw [treeRun_cons] at none_
  cases out : stageOut S nodes weights point claim with
  | none => rfl
  | some ended =>
      rw [out] at none_
      cases none_

/-- A range tree with two stages that has no result for a last stage that always has one: the
first stage fails, or it holds and the second stage fails. -/
theorem stageOut_none_of_tree₂ {S S' : Product} {nodes : ℕ} {weights : ℕ → Ext}
    {point : List Ext} {claim : Ext}
    (none_ : treeRun (fun _ _ _ _ => some ()) [S, S'] nodes weights point claim = none) :
    stageOut S nodes weights point claim = none ∨ ∃ ended,
      stageOut S nodes weights point claim = some ended ∧
        stageOut S' (nodes * S.arity) (powExt S.gamma) ended.point
          (batched (nodes * S.arity) S.children S.gamma) = none := by
  rw [treeRun_cons] at none_
  cases out : stageOut S nodes weights point claim with
  | none => exact Or.inl rfl
  | some ended =>
      rw [out] at none_
      exact Or.inr ⟨ended, rfl, stageOut_none_of_tree none_⟩

section Shapes

variable (pub : Public) (proof : ByteArray) (messages : Array Message) {L : Layout} {ops : Array Op}

/-- The rounds of a sum-check with the shape `roundsAt` on the skeleton before `c`: on the state
before `c`, after a run with no stop before `c`, they have the count and the lengths of the
shape. -/
theorem rounds_at_state (erased : ops.toList.map Op.erase = skeleton L)
    (aligned : ReadsAligned messages ops.zipIdx.toList 0) {c : ℕ} {key : Key} {n d : ℕ}
    (shape : roundsAt ((skeleton L).zipIdx.take c) key n d = true)
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ()) :
    (roundsIn (stateBefore pub proof messages ops c) key).length = n ∧
      ∀ x ∈ roundsIn (stateBefore pub proof messages ops c) key, x.1.length = d := by
  rw [← take_erase erased, roundsAt_erase] at shape
  obtain ⟨e, shaped⟩ := roundsAt_sound shape
  obtain ⟨count, lengths, -⟩ := rounds_facts pub proof messages (channelStart pub)
    (channelStart_fresh pub) (channelStart_empty pub) _ key n d e shaped
    (aligned_take messages _ c _ aligned) ok
  exact ⟨count, lengths⟩

/-- The challenges drawn into `key` before `c`, with the count `drawnCount` on the skeleton: on
the state before `c`, after a run with no stop before `c`, there are `n` of them. -/
theorem size_at_state (erased : ops.toList.map Op.erase = skeleton L) {c : ℕ} {key : Key} {n : ℕ}
    (shape : drawnCount key ((skeleton L).zipIdx.take c) = some n)
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ()) :
    (recordedIn (stateBefore pub proof messages ops c) key).size = n := by
  unfold stateBefore
  rw [size_drawnCount pub proof messages _ _ _ (by rw [erased_drawnCount erased]; exact shape) ok,
    channelStart_fresh]
  simp

/-- A stop at `range.0.end` with the shape `stage0At` on the skeleton: `treeRun` fails at its first
product stage on the state before the check, for each later stage and each leaf. -/
theorem stage0_none_of_shape (erased : ops.toList.map Op.erase = skeleton L) {ℓ : ℕ} {F : Fold}
    {arity R a e c : ℕ} (shape : stage0At (skeleton L).zipIdx ℓ F R arity a e c = true)
    (okC : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ())
    (fails : (((holds pub (.stage 1 arity .ones ⟨ℓ, s!"range.{0}.output", none⟩
      ⟨ℓ, s!"range.{0}.children", none⟩)).run).run
        (stateBefore pub proof messages ops c)).1 = .ok false)
    {β : Type} (last : ℕ → (ℕ → Ext) → List Ext → Ext → Option β) (rest : List Product)
    (γ : Ext) :
    treeRun last (⟨arity, roundsIn (stateBefore pub proof messages ops c)
        ⟨ℓ, s!"range.{0}", none⟩, (recordedIn (stateBefore pub proof messages ops c)
          ⟨ℓ, s!"range.{0}.children", none⟩).toList, γ⟩ :: rest) 1 (fun _ => Ext.one)
        (pointIn (stateBefore pub proof messages ops c) (.turned ⟨ℓ, "tau0", none⟩ F.low))
        Ext.zero = none := by
  unfold stage0At at shape
  simp only [Bool.and_eq_true, decide_eq_true_eq] at shape
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨claimAt, endAt⟩, -⟩, ae⟩, ec⟩, cR⟩, claimFree⟩, outFree⟩, tauFree⟩, -⟩ := shape
  obtain ⟨opA, opA', isA, atA, sameA⟩ := erased_at erased claimAt
  rw [isClaim0_sound isA] at sameA
  rw [Op.erase_absorb sameA] at atA
  obtain ⟨opE, opE', isE, atE, sameE⟩ := erased_at erased endAt
  rw [isEnd0_sound isE] at sameE
  rw [Op.erase_ended sameE] at atE
  have claimFree' := erased_frees_take erased claimFree
  have outFree' := erased_frees_take erased outFree
  have tauFree' := erased_frees_drop erased tauFree
  exact stage0_backward pub proof messages ops ae ec atA atE okC
    (frees_writes claimFree' (List.mem_singleton_self _))
    (frees_writes outFree' (List.mem_singleton_self _))
    (frees_ends outFree' (List.mem_singleton_self _))
    (fun y member => frees_writes tauFree' (List.mem_singleton_self _) y
      (mem_drop_take_of_le cR.le member)) fails last rest γ

/-- A stop at `range.1.end` with the shapes `stage0At` and `stage1At` on the skeleton: `treeRun`
fails at its second product stage on the state before the check, for each later stage and each
leaf. -/
theorem stage1_none_of_shape (erased : ops.toList.map Op.erase = skeleton L)
    (aligned : ReadsAligned messages ops.zipIdx.toList 0) {ℓ : ℕ} {F : Fold}
    {arity arity1 nodes R a0 e0 c0 a1 e1 c1 : ℕ}
    (shape0 : stage0At (skeleton L).zipIdx ℓ F R arity a0 e0 c0 = true)
    (shape1 : stage1At (skeleton L).zipIdx ℓ F R arity nodes arity1 e0 c0 a1 e1 c1 = true)
    (okC : (runFrom pub proof messages (ops.zipIdx.toList.take c1) (channelStart pub)).1 = .ok ())
    (fails : (((holds pub (.stage nodes arity1 (.powers ⟨ℓ, s!"range.{0}.batch", none⟩)
      ⟨ℓ, s!"range.{1}.output", none⟩ ⟨ℓ, s!"range.{1}.children", none⟩)).run).run
        (stateBefore pub proof messages ops c1)).1 = .ok false)
    {β : Type} (last : ℕ → (ℕ → Ext) → List Ext → Ext → Option β) (rest : List Product)
    (γ1 : Ext) :
    treeRun last
        (⟨arity, roundsIn (stateBefore pub proof messages ops c1) ⟨ℓ, s!"range.{0}", none⟩,
          (recordedIn (stateBefore pub proof messages ops c1)
            ⟨ℓ, s!"range.{0}.children", none⟩).toList,
          firstIn (stateBefore pub proof messages ops c1) ⟨ℓ, s!"range.{0}.batch", none⟩⟩ ::
        ⟨arity1, roundsIn (stateBefore pub proof messages ops c1) ⟨ℓ, s!"range.{1}", none⟩,
          (recordedIn (stateBefore pub proof messages ops c1)
            ⟨ℓ, s!"range.{1}.children", none⟩).toList, γ1⟩ :: rest) 1 (fun _ => Ext.one)
        (pointIn (stateBefore pub proof messages ops c1) (.turned ⟨ℓ, "tau0", none⟩ F.low))
        Ext.zero = none := by
  unfold stage0At at shape0
  simp only [Bool.and_eq_true, decide_eq_true_eq] at shape0
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨claimAt, endAt⟩, checkAt⟩, ae0⟩, ec0⟩, c0R⟩, claimFree⟩, outFree⟩, tauFree⟩,
    afterFree⟩ := shape0
  unfold stage1At at shape1
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at shape1
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨claim1At, end1At⟩, -⟩, ca1⟩, ae1⟩, ec1⟩, c1R⟩, nodesEq⟩,
    batchFree⟩, pointFree⟩, pointCnt⟩, childCnt1⟩, -⟩, claimFree1⟩, outFree1⟩, -⟩ := shape1
  obtain ⟨opA, opA', isA, atA0, sameA⟩ := erased_at erased claimAt
  rw [isClaim0_sound isA] at sameA
  rw [Op.erase_absorb sameA] at atA0
  obtain ⟨opE, opE', isE, atE0, sameE⟩ := erased_at erased endAt
  rw [isEnd0_sound isE] at sameE
  rw [Op.erase_ended sameE] at atE0
  obtain ⟨opC, opC', isC, atC0, sameC⟩ := erased_at erased checkAt
  obtain ⟨keyC, hC⟩ := isCheck0_sound isC
  rw [hC] at sameC
  rw [Op.erase_check sameC] at atC0
  obtain ⟨opA1, opA1', isA1, atA1, sameA1⟩ := erased_at erased claim1At
  rw [isClaim1_sound isA1] at sameA1
  rw [Op.erase_absorb sameA1] at atA1
  obtain ⟨opE1, opE1', isE1, atE1, sameE1⟩ := erased_at erased end1At
  rw [isEnd1_sound isE1] at sameE1
  rw [Op.erase_ended sameE1] at atE1
  have claimFree' := erased_frees_take erased claimFree
  have outFree' := erased_frees_take erased outFree
  have tauFree' := erased_frees_drop erased tauFree
  have afterFree' := erased_frees_drop erased afterFree
  have batchFree' := erased_frees_drop erased batchFree
  have pointFree' := erased_frees_drop erased pointFree
  have claimFree1' := erased_frees_take erased claimFree1
  have outFree1' := erased_frees_take erased outFree1
  have e0c1 : e0 ≤ c1 := (ec0.trans (ca1.trans (ae1.trans ec1))).le
  have okE0 := (stateBefore_le pub proof messages ops e0c1 okC).1
  have pointCount : (recordedIn (stateBefore pub proof messages ops e0)
      ⟨ℓ, s!"range.{0}" ++ ".point", none⟩).size = F.vars := by
    unfold stateBefore
    rw [size_drawnCount pub proof messages _ _ _ (by rw [erased_drawnCount erased]; exact pointCnt)
      okE0, channelStart_fresh]
    simp
  have childCount : (recordedIn (stateBefore pub proof messages ops c1)
      ⟨ℓ, s!"range.{0}.children", none⟩).size = 1 * arity := by
    unfold stateBefore
    rw [size_extsCount pub proof messages _ _ _ (by rw [erased_extsCount erased]; exact childCnt1)
      (by rw [channelStart_next]; exact aligned_take messages _ _ 0 aligned) okC,
      channelStart_fresh]
    simp
  have inner : ∀ {k : Key} {d : ℕ}, (∀ y ∈ (ops.zipIdx.toList.take R).drop d, k ∉ y.1.writes) →
      ∀ y ∈ (ops.zipIdx.toList.take c1).drop d, k ∉ y.1.writes :=
    fun free y member => free y (mem_drop_take_of_le c1R.le member)
  exact stage1_backward pub proof messages ops ae0 ec0 ca1 ae1 ec1 atA0 atE0 atC0 atA1 atE1 okC
    (frees_writes claimFree' (List.mem_singleton_self _))
    (frees_writes outFree' (List.mem_singleton_self _))
    (frees_ends outFree' (List.mem_singleton_self _))
    (inner (frees_writes tauFree' (List.mem_singleton_self _)))
    (inner (frees_writes afterFree' (by simp))) (inner (frees_writes afterFree' (by simp)))
    (inner (frees_writes batchFree' (List.mem_singleton_self _)))
    (inner (frees_writes pointFree' (List.mem_singleton_self _)))
    pointCount childCount
    (frees_writes claimFree1' (List.mem_singleton_self _))
    (frees_writes outFree1' (List.mem_singleton_self _))
    (frees_ends outFree1' (List.mem_singleton_self _)) nodesEq fails last rest γ1

end Shapes

section Norm

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

/-- When the range tree with the norm stage of the code has no result, the checks `foldCheckSq`
of a fold end in `none` on the path of the draws `α`, `τ_0`, `τ_1` and of the range tree. -/
theorem foldCheckSq_norm_none (R : Reduction E) (b : ℕ) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (limit : ℕ) (kernel : ℕ → ℕ → Zq) (w : Table)
    {vars batch low : ℕ} (varsEq : R.vars = vars) (batchEq : R.batch = batch) (lowEq : R.low = low)
    (alpha : Ext) (tau0 tau1 : List Ext) (stages : List Product) (energy : ℕ) (merge : Ext)
    (rounds : List (List Ext × Ext)) (virtual image : Ext) (length : tau0.length = vars)
    (arities : stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ stages, S.rounds.length = vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (positive : 1 ≤ rangeLeaf b) (count : rounds.length = vars)
    (lengths : ∀ x ∈ rounds, x.1.length = rangeLeaf b + 1) (small : limit < fieldModulus)
    (ran : treeRun (normRun (rangeLeaf b) limit energy merge rounds virtual image) stages 1
      (fun _ => Ext.one) (tau0.rotate (tau0.length - low)) Ext.zero = none) :
    (foldCheckSq R b support bin limit kernel w).Runs
      (Move.draw (alpha.into : E) :: Move.draw (listFn vars (tau0.map Ext.into) : Fin vars → E) ::
        Move.draw (listFn batch (tau1.map Ext.into) : Fin batch → E) ::
          treePath (Ext.into (E := E)) (fun _ _ _ claim => normPath (Ext.into (E := E))
            (rangeLeaf b) limit energy merge rounds virtual image claim) stages 1
            (fun _ => Ext.one) (tau0.rotate (tau0.length - low)) Ext.zero) none := by
  subst varsEq batchEq lowEq
  have long : (tau0.rotate (tau0.length - R.low)).length = R.vars := by
    rw [List.length_rotate, length]
  have hom := degree2_extHom (E := E)
  have tree := treeRun_runs hom (fun a b => same_degree2 (E := E) a b) (rangeLeaf b) R.vars w
    (fun o : List Ext × Ext × Ext => (o.1.map Ext.into, (o.2.1.into : E), (o.2.2.into : E)))
    (fun nodes weights point claim =>
      normLeafStage (rangeLeaf b) R.vars limit kernel support w nodes weights point claim)
    (normRun (rangeLeaf b) limit energy merge rounds virtual image)
    (fun _ _ _ claim => normPath (Ext.into (E := E)) (rangeLeaf b) limit energy merge rounds
      virtual image claim)
    (fun nodes weights point claim long' => normRun_runs hom (fun a b => same_degree2 (E := E) a b)
      (ofNat_into (E := E)) (rangeLeaf b) R.vars limit kernel support w energy merge rounds
      virtual image nodes weights point claim positive count long' lengths small)
    stages 1 (fun _ => Ext.one) _ Ext.zero long shaped
  rw [ran, Option.map_none, arities] at tree
  unfold foldCheckSq
  refine runs_draw (runs_draw (runs_draw ?_))
  rw [rangePoint_listFn R.low Ext.into length]
  rw [← List.append_nil (treePath (Ext.into (E := E)) (fun _ _ _ claim => normPath
    (Ext.into (E := E)) (rangeLeaf b) limit energy merge rounds virtual image claim) stages 1
    (fun _ => Ext.one) (tau0.rotate (tau0.length - R.low)) Ext.zero)]
  refine runs_bind (a := none) ?_ rfl
  simpa only [hom.one, hom.zero] using tree

end Norm

end NightstreamFPrime.Spec.Compression.Akita.Replay
