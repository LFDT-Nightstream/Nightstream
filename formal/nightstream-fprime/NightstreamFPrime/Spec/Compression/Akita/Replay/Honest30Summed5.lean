import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestTwinNorm
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Summed3
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Norm5
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Fused3

/-! The plain sum-check rounds of level 5 of a row of `key30.aks` on the bytes of given wire
messages, in the first-stop form (Akita revision `d50f700`, `verify_fold` of `fold/mod.rs`,
`verify_physical_l2_norm` and the tensor reduction of `stages/tensor.rs`; ePrint 2026/1983,
revision of 2026-11-23, Figure 6, Section 6.3 with (90), Theorem 3.3 and Section 10.3).

- `normWorks30`: the closed facts of the works of the first plain round of each band of the
  levels 5 and 6 against the check before the band, and the numbers of the folds 5 and 6.
- `pathAt30_sq`: `pathAt30` of a level on the Euclidean route in the form of
  `foldCheckSq_guards`.
- `guards30_foldSq`: `foldCheckSq_guards` on `pathAt30` of a level on the Euclidean route, after a
  run with no stop before its `fused.end`, for checks that run on the path of the fold of the
  code; a level 5 or 6.
- `early30₅_false`, `stageZero30₅_early`, `stageOne30₅_early`, `energy30₅_early`: the forms of
  `none30₅`, `stageZero30₅_none`, `stageOne30₅_none` and `energy30₅_none` of
  `Honest30Norm5.lean` with no hypothesis `SummedBefore30`: their cuts end before the first plain
  round of level 5 (stage 439), so `Summed30At` at the stage of the cut is empty.
- `normFacts30₅`, `normReach30₅`: after a run with no stop before the check `norm.integer`
  (1449), the counts of the rounds of the range proof on the last state of level 5, and its
  product stages hold and `E_resp` is at most the cap on these values (finding F3: the game checks
  `E_resp` before the norm rounds, the code checks it at 1449).
- `guards30₅N`, `guards30₅F`: `Guards` of the checks of level 5 on `pathAt30` up to the stage `K`:
  for `K` up to 456 after a run with no stop before 1449, and for each `K` after a run with no
  stop before the `fused.end` of level 5 (1509).
- `normRounds30₅`: `Summed30At … K 5` for `K` from 439 to 455, at the rounds of the norm
  sum-check.
- `summed30₅`, `summed30₅_wires`: `Summed30At … k 5` from a run with no stop before `limitAt k`;
  `summed30₅_wires` has the form of the hypothesis `summed₅` of `summedBefore30_wires`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

/-- The works of the stages of the first plain round of each band of the levels 5 and 6 are after
the check before the band (the stage checks 1388 and 1691, the norm checks 1450 and 1753 and the
openings 1514 and 1817), the numbers of variables, the rounds of the tensor reductions and the
routes of the folds 5 and 6, and the leaf degree of their range trees. -/
def normWorks30 (r : Key30.Row) : Prop :=
  1388 < (stageTable30 r).work 439 ∧ 1450 < (stageTable30 r).work 458 ∧
    1514 < (stageTable30 r).work 476 ∧ 1691 < (stageTable30 r).work 533 ∧
    1753 < (stageTable30 r).work 552 ∧ 1817 < (stageTable30 r).work 570 ∧
    (fold30 r 5).vars = 17 ∧ (fold30 r 6).vars = 17 ∧ tail30 r ((5 : Fin 7) : ℕ) = 16 ∧
    tail30 r ((6 : Fin 7) : ℕ) = 16 ∧ (fold30 r 5).compressed = false ∧
    (fold30 r 6).compressed = false ∧ rangeLeaf Key30.level₅.shape.certifiedBase = 4 ∧
    rangeLeaf Key30.level₆.shape.certifiedBase = 4

instance (r : Key30.Row) : Decidable (normWorks30 r) := by
  unfold normWorks30
  infer_instance

theorem normWorks30_w26 : normWorks30 Key30.w26 := by decide +kernel

theorem normWorks30_w27 : normWorks30 Key30.w27 := by decide +kernel

theorem normWorks30_of {r : Key30.Row} (member : r ∈ Key30.rows) : normWorks30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact normWorks30_w26
  · exact normWorks30_w27

section Path

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

/-- `pathAt30` of a level on the Euclidean route from the recorded values of a state: the draws
`α`, `τ_0`, `τ_1`, the product stages and the norm stage with no condition, `η_norm`, and the
path `closingFull` of the fused sum-check with the part after the fold. -/
theorem pathAt30_sq (pub : Public) (s : Replayer) (r : Key30.Row) (ℓ : Fin 7)
    (euclidean : (fold30 r ℓ).euclidean = true) {b : ℕ}
    (leaf : leafDegree (fold30 r ℓ).logBasis = rangeLeaf b) {bin : Bool}
    (compressed : (fold30 r ℓ).compressed = bin) :
    pathAt30 E pub s r ℓ =
      Move.draw ((firstIn s ⟨ℓ, "alpha", none⟩).into : E) ::
        Move.draw (listFn (fold30 r ℓ).vars ((recordedIn s ⟨ℓ, "tau0", none⟩).toList.map
          Ext.into) : Fin (fold30 r ℓ).vars → E) ::
        Move.draw (listFn (fold30 r ℓ).batch ((recordedIn s ⟨ℓ, "tau1", none⟩).toList.map
          Ext.into) : Fin (fold30 r ℓ).batch → E) ::
          treeFull (Ext.into (E := E)) (fun claim => normFull (Ext.into (E := E)) (rangeLeaf b)
            ((s.integers.get? ⟨ℓ, "norm.response_l2_sq", none⟩).getD 0)
            (firstIn s ⟨ℓ, "norm.merge", none⟩)
            (roundsFrom s ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars)
            (firstIn s ⟨ℓ, "norm.virtual_evaluations", none⟩) (firstIn s ⟨ℓ, "range.image", none⟩)
            (Move.draw ((firstIn s ⟨ℓ, "norm.virtual_batch", none⟩).into : E) ::
              closingFull E bin (firstIn s ⟨ℓ, "binary_batch", none⟩)
                (firstIn s ⟨ℓ, "stage2_batch", none⟩) (stage2In pub s ℓ (fold30 r ℓ)).fused
                (roundsFrom s ⟨ℓ, "fused", none⟩ (fold30 r ℓ).vars)
                (firstIn s ⟨ℓ, "witness_evaluation", none⟩) ((after30 r ℓ).path E s ℓ)) claim)
            (cutStages30 s r ℓ) 1 Ext.zero := by
  subst compressed
  unfold pathAt30 pathAt
  rw [euclidean]
  unfold lastAt
  rw [leaf]
  rfl

end Path

section FoldSq

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message}

local notation "lastOf" ℓ =>
  stateBefore pub proof messages pub.ops (last30 r ℓ)

local notation "fusedOf" ℓ => fused30 pub proof messages ℓ

include member layout scripted

/-- `foldCheckSq_guards` on `pathAt30` of a level `ℓ` on the Euclidean route with two product
stages, after a run with no stop before its `fused.end`: the checks of the fold for a reduction
`R` with the numbers of the fold, bound with a continuation `f` that ends after `none`, that run
on the path of the fold of the code, have `Guards` on `pathAt30` of the level. The path is the
path of the fold of the code (`pathAt30_ranged`) with the range proof and the norm stage with no
condition (`foldPathSq_full`: the range proof passes, `fold_facts`), and the run gives the claim
of the fused sum-check (`foldCheckSq_runs_claim`). -/
theorem guards30_foldSq {ℓ : Fin 7} {K : ℕ} {β : Type}
    (before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ())
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (euclidean : (fold30 r ℓ).euclidean = true) {b low : ℕ} {bin : Bool}
    (leaf : leafDegree (fold30 r ℓ).logBasis = rangeLeaf b) (lowEq : (fold30 r ℓ).low = low)
    (compressed : (fold30 r ℓ).compressed = bin)
    (stages2 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [2, 4])
    (arities : (productStages (fold30 r ℓ).logBasis).map (·.1) = rangeArities b)
    (positive : 1 ≤ rangeLeaf b) (small : (fold30 r ℓ).limit < fieldModulus)
    (varsPos : 0 < (fold30 r ℓ).vars)
    (R : Reduction E) (support : ℕ → Prop) [DecidablePred support] (kernel : ℕ → ℕ → Zq)
    (w : Table) (varsEq : R.vars = (fold30 r ℓ).vars) (batchEq : R.batch = (fold30 r ℓ).batch)
    (lowR : R.low = low) {result : Option (List E × E)}
    (runs : (foldCheckSq R b support bin (fold30 r ℓ).limit kernel w).Runs
      (foldPathIn E pub (fusedOf ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
        (fold30 r ℓ).batch) result)
    (f : Option (List E × E) → Game (Option β)) (killed : f none = .pure none)
    {kL kV kF : ℕ} (stagedL : first30 ℓ + 3 + 2 * ((fold30 r ℓ).vars + 1) = kL)
    (stagedV : kL + 1 + (fold30 r ℓ).vars = kV) (stagedF : kV + 2 + binDraws bin = kF)
    (free : ∀ k' i n, plain30 r ℓ k' i n → first30 ℓ ≤ k' → k' ≤ kL → False)
    (degreed : ∀ k' i n, plain30 r ℓ k' i n → kL + 1 ≤ k' → k' < kV → n = rangeLeaf b + 1)
    (virtFree : ∀ n, ¬ plain30 r ℓ kV 0 n)
    (fusedDegreed : ∀ k' i n, plain30 r ℓ k' i n → kF ≤ k' → k' < kF + (fold30 r ℓ).vars →
      n = 3)
    (vFree : ∀ n, ¬ plain30 r ℓ (kF + (fold30 r ℓ).vars) 0 n)
    (later : ∀ x, Guards E (plain30 r ℓ) K (f x) ((after30 r ℓ).path E (lastOf ℓ) ℓ)
      (kF + (fold30 r ℓ).vars) 1) :
    Guards E (plain30 r ℓ) K ((foldCheckSq R b support bin (fold30 r ℓ).limit kernel w).bind f)
      (pathAt30 E pub (lastOf ℓ) r ℓ) (first30 ℓ) 0 := by
  have levels := levels30_of member layout scripted
  have st : LevelState (fusedOf ℓ) ℓ (fold30 r ℓ) :=
    level_state pub proof messages _ (channelStart_fresh pub) (channelStart_empty pub) _ ℓ
      (fold30 r ℓ) (levels ℓ).game (aligned_take messages _ (fusedIndex pub.layout ℓ) _ aligned)
      before
  obtain ⟨i, a, e, shape⟩ := (levels ℓ).shape
  have ranged := (fold_facts pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ ℓ (fold30 r ℓ) shape before).1
  rw [rangeCheckOf_euclidean ℓ (fold30 r ℓ) euclidean] at ranged
  have passes : (treeRun (normRun (leafDegree (fold30 r ℓ).logBasis) (fold30 r ℓ).limit
      (normsIn (fusedOf ℓ) ℓ).energy (normsIn (fusedOf ℓ) ℓ).merge (normsIn (fusedOf ℓ) ℓ).rounds
      (normsIn (fusedOf ℓ) ℓ).virtual (wordsIn (fusedOf ℓ) ℓ (fold30 r ℓ)).image)
      (wordsIn (fusedOf ℓ) ℓ (fold30 r ℓ)).stages 1 (fun _ => Ext.one)
      ((wordsIn (fusedOf ℓ) ℓ (fold30 r ℓ)).point (fold30 r ℓ).low) Ext.zero).isSome = true := by
    rw [show (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ))
      (channelStart pub)).2 = fused30 pub proof messages ℓ from rfl] at ranged
    generalize fused30 pub proof messages ℓ = s at ranged ⊢
    generalize fold30 r ℓ = F at ranged ⊢
    exact ranged
  have passes' := passes
  rw [leaf] at passes'
  have codeEq : foldPathIn E pub (fusedOf ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
      (fold30 r ℓ).batch = foldPathSq E (fold30 r ℓ).vars (fold30 r ℓ).batch (fold30 r ℓ).low
        (leafDegree (fold30 r ℓ).logBasis) (fold30 r ℓ).limit (fold30 r ℓ).compressed
        (wordsIn (fusedOf ℓ) ℓ (fold30 r ℓ)) (normsIn (fusedOf ℓ) ℓ)
        (stage2In pub (fusedOf ℓ) ℓ (fold30 r ℓ)).fused
        (finishIn (setup30 r pub ℓ) (fusedOf ℓ) ℓ (fold30 r ℓ)) := by
    simp only [foldPathIn, euclidean, ↓reduceIte]
  rw [codeEq, leaf, compressed] at runs
  have count : (normsIn (fusedOf ℓ) ℓ).rounds.length = (fold30 r ℓ).vars :=
    (st.norm euclidean).2.2.1
  have nonempty : (normsIn (fusedOf ℓ) ℓ).rounds ≠ [] := by
    intro empty
    rw [empty, List.length_nil] at count
    omega
  have lengthsN : ∀ x ∈ (normsIn (fusedOf ℓ) ℓ).rounds, x.1.length = rangeLeaf b + 1 :=
    fun x inside => by
      rw [← leaf]
      exact (st.norm euclidean).2.2.2 x inside
  have tau0 : (wordsIn (fusedOf ℓ) ℓ (fold30 r ℓ)).tau0.length = (fold30 r ℓ).vars := by
    show (recordedIn (fusedOf ℓ) ⟨ℓ, "tau0", none⟩).toList.length = _
    rw [Array.length_toList]
    exact st.vars
  have fusedCount : (wordsIn (fusedOf ℓ) ℓ (fold30 r ℓ)).rounds.length = (fold30 r ℓ).vars :=
    st.fusedCount
  have nonemptyF : (wordsIn (fusedOf ℓ) ℓ (fold30 r ℓ)).rounds ≠ [] := by
    intro empty
    rw [empty, List.length_nil] at fusedCount
    omega
  have claim := foldCheckSq_runs_claim R b support bin (fold30 r ℓ).limit kernel w varsEq batchEq
    (lowR.trans lowEq.symm) (wordsIn (fusedOf ℓ) ℓ (fold30 r ℓ)) (normsIn (fusedOf ℓ) ℓ) _ _ tau0
    ((productsIn_arities _ _ _).trans arities) st.stages positive count lengthsN small passes'
    fusedCount nonemptyF st.fusedLengths runs
  have len2 : (productsIn (fusedOf ℓ) ℓ ((productStages (fold30 r ℓ).logBasis).map
      (·.1))).length = 2 := by
    have mapped := congrArg List.length
      (productsIn_arities (fusedOf ℓ) ℓ ((productStages (fold30 r ℓ).logBasis).map (·.1)))
    rw [List.length_map] at mapped
    rw [mapped, stages2]
    rfl
  rw [pathAt30_ranged E member layout scripted ℓ before, codeEq,
    foldPathSq_full E _ _ _ _ _ _ _ _ _ _ _ passes, leaf, compressed]
  exact foldCheckSq_guards R b support bin (fold30 r ℓ).limit kernel w varsEq batchEq _ _ _ _ _ _ _
    _ _ _ _ _ _ _ _ _ tau0 ((productsIn_arities _ _ _).trans arities) st.stages positive count
    nonempty lengthsN f killed (by rw [len2]; exact stagedL) stagedV stagedF free degreed virtFree
    fun _ => ⟨fusedCount, st.fusedLengths, claim, fusedDegreed, vFree, later⟩

end FoldSq

section Level5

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
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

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

local notation "inner₅" =>
  Extract.committedTraceSq (fold := Key30.level₅.fold) o.key₅ o.openKey₅ o.claim₅
    Key30.level₅.vars (And.left (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))
    Key30.level₅.batch
    (And.left (And.right (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))) o.block₅ code₅
    Extract.Page.read 53 (Common.Squared.operator (Key30.norm₅ r))
    (Common.Squared.limit (Key30.norm₅ r)) (Tier.finish fourth)

local notation "fifth" => Tier.tensored inner₅ Key30.level₅.tail

local notation "lastState" =>
  stateBefore pub placedProof placedMsgs pub.ops (last30 r 5)

local notation "fusedState" => fused30 pub placedProof placedMsgs 5

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

include member layout scripted fit

/-- `none30₅` for a cut whose last draw is before the first plain round of level 5 (439): the
plain rounds of level 5 before the cut are none, so no hypothesis `SummedBefore30` is
necessary. -/
theorem early30₅_false
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    {run tail : List Move} {n : ℕ} {M : Type} [Nonempty M] {m : M}
    (runs : ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).Runs run none)
    (cutEq : run ++ tail = pathAt30 E pub lastState r 5)
    (counted : Extract.countDraws run = n + 1) (early : first30 5 + n < 439)
    (ran : ranTo (first30 5 + n))
    (lastMsg : Extract.segments run (n + 1) = [Move.recv m])
    (sentAt : Extract.Page.read.message M (point.wire (first30 5 + n + 1)) 0 = m) : False := by
  have firstEq : first30 5 = 399 := rfl
  have summedK : Summed30At pub placedProof placedMsgs wires (first30 5 + n) 5 :=
    summed30At_of_late fun k' i n' marked => by
      have := plain30_inB (bands30_of member).2.2.1 marked
      omega
  have same : Extract.Same n run (pathAt30 E pub lastState r 5) := by
    rw [← cutEq]
    exact (Extract.upto_append_of_lt run tail (by omega)).symm
  have sub : first30 5 + n - 399 = n := by omega
  have upto := showsUpto30₅ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL o shared tower slots injective₅ long (k := first30 5 + n) (by omega) (by omega)
    (fun j _ => answered j (by omega)) ran
    (by rw [sub]; exact Extract.Follows.of_same (Extract.follows_of_runs runs n) same)
    (fun j le i M' m' at_ nonempty => sent30 member layout scripted fit ran (wire := point.wire)
      (fun j' _ => wired j' (by omega)) 5 summedK (by omega) j le i M' m' at_ nonempty)
  rw [sub] at upto
  obtain ⟨-, -, -, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 o shared
  have gameNone := Tier.game_of_extends (T := fifth)
    (c := challengeTrace pub placedProof placedMsgs 5 Key30.level₅)
    (path := pathAt30 E pub lastState r 5) (source := 0) (point := point) (n := n)
    (run := run) (result := none)
    upto (by rw [finish]; omega) (by rw [start]; exact runs) same (Nat.le_of_eq counted)
    (fun C c' at_ => ⟨by rw [start, finish]; omega, fun answer found finite nonempty => by
      rw [start] at found
      have atEnd : (Extract.draws (pathAt30 E pub lastState r 5))[n]? = some (Move.draw c') := by
        rw [← cutEq, Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, counted]; omega)]
        exact at_
      exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots (ℓ := 5) (j := n) (by omega) (answered _ (by omega)) ran atEnd found finite
        nonempty⟩)
    (fun i M' m' at_ nonempty => by
      rw [lastMsg] at at_
      cases i with
      | zero =>
          rw [List.getElem?_cons_zero] at at_
          cases at_
          rw [start]
          exact sentAt
      | succ i =>
          rw [List.getElem?_cons_succ, List.getElem?_nil] at at_
          cases at_)
  obtain ⟨-, -, -, -, -, -, -, ⟨-, -, b', p', pk', θ', v', op', gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

/-- `stageZero30₅_none` with no hypothesis `SummedBefore30`. -/
theorem stageZero30₅_early
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars,
      x.1.length = 2)
    (fails : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero = none)
    (ran : ranTo (first30 5 + ((fold30 r 5).vars + 2)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1330 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨⟨stages2, -⟩, -, -, ⟨listed, writer, -⟩, -⟩ := normFits30_of₅ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  obtain ⟨-, -, -, -, -, -, vars17, -⟩ := normWorks30_of member
  have firstEq : first30 5 = 399 := rfl
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).1
  have runs : ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).Runs
      (normCut30 E lastState r 5) none := by
    rw [← List.append_nil (normCut30 E lastState r 5)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact normCut30_stage0_runs E stages2 (stages2.symm.trans arities) positive
      (limitEq ▸ small) sized lengths fails _ _ _ _ _ (by exact vars.symm) (by exact batch.symm)
      (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 5 euclidean
    (leafEq.trans (by rw [based]))
  have facts := cutA_facts E (s := lastState) (r := r) (ℓ := 5)
    (listFn (1 * 2) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E) (D := 2)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars)
  rw [← normCut30_stage0 E stages2 fails] at facts
  have checked := sendsChecked30_of member 5
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer]; exact through)
  exact early30₅_false member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL o shared tower slots injective₅ long wired answered accepts runs cutEq facts.1
    (by omega) ran facts.2 (back _ 0 rfl rfl (by omega))

/-- `stageOne30₅_none` with no hypothesis `SummedBefore30`. -/
theorem stageOne30₅_early
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars,
      x.1.length = 2)
    (lengths' : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars,
      x.1.length = 4)
    {ended : Ended} (passes : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0))
      1 (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero = some ended)
    (fails : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (4, 1))
      (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
      (powExt (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).children
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) = none)
    (ran : ranTo (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 3)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1387 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨⟨stages2, -⟩, -, -, ⟨-, -, -, -, listed, writer, -⟩, -⟩ := normFits30_of₅ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  obtain ⟨-, -, -, -, -, -, vars17, -⟩ := normWorks30_of member
  have firstEq : first30 5 = 399 := rfl
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).1
  have runs : ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).Runs
      (normCut30 E lastState r 5) none := by
    rw [← List.append_nil (normCut30 E lastState r 5)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact normCut30_stage1_runs E stages2 (stages2.symm.trans arities) positive
      (limitEq ▸ small) sized lengths lengths' passes fails _ _ _ _ _ (by exact vars.symm)
      (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 5 euclidean
    (leafEq.trans (by rw [based]))
  have facts := cutB_facts E (s := lastState) (r := r) (ℓ := 5)
    (listFn (1 * 2) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn lastState ⟨(5 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    (listFn (1 * 2 * 4) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{1}.children",
      none⟩).toList.map (Ext.into (E := E))) : Fin (1 * 2 * 4) → E) (D := 2) (D' := 4)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars)
  rw [← normCut30_stage1 E stages2 passes fails] at facts
  have checked := sendsChecked30_of member 5
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer]; exact through)
  exact early30₅_false member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL o shared tower slots injective₅ long wired answered accepts runs cutEq facts.1
    (by omega) ran facts.2 (back _ 0 rfl rfl (by omega))

/-- `energy30₅_none` with no hypothesis `SummedBefore30`. -/
theorem energy30₅_early
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars,
      x.1.length = 2)
    (lengths' : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars,
      x.1.length = 4)
    (lengthsN : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), "norm.sumcheck", none⟩ (fold30 r 5).vars,
      x.1.length = rangeLeaf Key30.level₅.shape.certifiedBase + 1)
    {ended ended' : Ended}
    (passes : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0))
      1 (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero = some ended)
    (passes' : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (4, 1))
      (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
      (powExt (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).children
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) = some ended')
    (unfit : ¬ ((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0 ≤
      (fold30 r 5).limit)
    (ran : ranTo (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 4)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1391 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨⟨stages2, -⟩, -, -, -, ⟨listed, writer, -⟩, -⟩ := normFits30_of₅ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  obtain ⟨-, -, -, -, -, -, vars17, -⟩ := normWorks30_of member
  have firstEq : first30 5 = 399 := rfl
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).1
  have unfits : energyFits (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq",
      none⟩).getD 0) (Common.Squared.limit (Key30.norm₅ r)) = false := by
    rw [← limitEq]
    cases fits : energyFits (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq",
      none⟩).getD 0) (fold30 r 5).limit with
    | false => rfl
    | true => exact absurd ((energyFits_iff small).mp fits) unfit
  have runs : ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).Runs
      (normCut30 E lastState r 5) none := by
    rw [← List.append_nil (normCut30 E lastState r 5)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact normCut30_runs E stages2 based (stages2.symm.trans arities) positive limitEq
      (limitEq ▸ small) sized lengths lengths' lengthsN (treeRun_normRun_none unfits _ _ _ _ _ _ _ _
        _) _ _ _ _ _ (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 5 euclidean
    (leafEq.trans (by rw [based]))
  have shape := normCut30_norm E stages2 passes passes'
  rw [normPath_unfit (Ext.into (E := E)) unfit] at shape
  have facts := cutE_facts E (s := lastState) (r := r) (ℓ := 5)
    (listFn (1 * 2) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn lastState ⟨(5 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    (listFn (1 * 2 * 4) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{1}.children",
      none⟩).toList.map (Ext.into (E := E))) : Fin (1 * 2 * 4) → E)
    ((firstIn lastState ⟨(5 : Fin 7), s!"range.{1}.batch", none⟩).into : E)
    (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0) (D := 2)
    (D' := 4)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars)
  rw [← shape] at facts
  have checked := sendsChecked30_of member 5
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer]; exact through)
  exact early30₅_false member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL o shared tower slots injective₅ long wired answered accepts runs cutEq facts.1
    (by omega) ran facts.2 (back _ 0 rfl rfl (by omega))

omit [Fintype E] [DecidableEq E] [Fintype Coord] [DecidableEq Coord] in
/-- After a run with no stop before the check `norm.integer` of level 5 (1449), the counts of the
range proof of level 5 on its last state: `τ_0`, and the rounds of the two product stages and of
the norm sum-check (`range_state` at 1449, with the values kept up to the last state). -/
theorem normFacts30₅
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 1449)
      (channelStart pub)).1 = .ok ()) :
    (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars ∧
      (∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars,
        x.1.length = 2) ∧
      (∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars,
        x.1.length = 4) ∧
      ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), "norm.sumcheck", none⟩ (fold30 r 5).vars,
        x.1.length = rangeLeaf Key30.level₅.shape.certifiedBase + 1 := by
  have erased := erased30 layout scripted
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨⟨stages2, -⟩, ⟨-, shapeEn, heldEn, rounds0En, rounds1En, roundsNEn⟩, -⟩ :=
    normFits30_of₅ member
  obtain ⟨-, -, -, -, -, -, -, -, leafEq, eucl, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have shape : rangeShape (pub.ops.zipIdx.toList.take 1449) (5 : Fin 7) (fold30 r 5) = true := by
    rw [← rangeShape_erase, take_erase erased]
    exact shapeEn
  have st : RangeState (stateBefore pub placedProof placedMsgs pub.ops 1449) (5 : Fin 7)
      (fold30 r 5) :=
    range_state pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ (fold30 r 5) shape
    (aligned_take placedMsgs _ 1449 _ (decode_aligned decoded)) before
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldEn
  have tau0Eq := (kept _ List.mem_cons_self).1
  have child0Eq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have batch0Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1
  have child1Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ List.mem_cons_self)))).1
  have batch1Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))))).1
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0En before
  have rounds1 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds1En before
  have roundsN := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    roundsNEn before
  have products := productsIn_two (a := 2) (a' := 4) rounds0 child0Eq.symm batch0Eq.symm rounds1
    child1Eq.symm batch1Eq.symm
  have stagesSt := st.stages
  rw [stages2, products] at stagesSt
  refine ⟨by rw [tau0Eq]; exact st.vars, (stagesSt _ List.mem_cons_self).2,
    (stagesSt _ (List.mem_cons_of_mem _ List.mem_cons_self)).2, fun x inside => ?_⟩
  rw [← leafEq]
  exact (st.norm euclidean).2 x (by rw [roundsN]; exact inside)

/-- After a run with no stop before the check `norm.integer` of level 5 (1449), the product
stages of level 5 hold on the values of its last state and `E_resp` is at most the cap: else the
checks of the level run to `none` on a cut of `pathAt30` before the first plain round of the level,
against the link of the level in `accepts` (`stageZero30₅_early`, `stageOne30₅_early`,
`energy30₅_early`). -/
theorem normReach30₅
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 1449)
      (channelStart pub)).1 = .ok ()) :
    ∃ ended ended', stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)) 1
        (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero = some ended ∧
      stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (4, 1))
        (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
        (powExt (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) ended.point
        (batched (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
          (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).children
          (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) = some ended' ∧
      ((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0 ≤
        (fold30 r 5).limit := by
  obtain ⟨-, -, -, ⟨-, -, exts0, stageCh0, -, -, exts1, stageCh1⟩,
    ⟨-, -, -, -, extsV, stageV, -, -⟩, -⟩ := normFits30_of₅ member
  obtain ⟨sized, lengths, lengths', lengthsN⟩ := normFacts30₅ member layout scripted fit before
  cases out0 : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero with
  | none =>
      exact (stageZero30₅_early member layout scripted fit block block₁ block₂ block₃ block₄
        block₅ block₆ blockL o shared tower slots injective₅ long wired answered accepts sized
        lengths out0 (ranTo_of_exts layout scripted exts0 stageCh0 (by omega) before)
        (ran_of_le (by omega) before)).elim
  | some ended =>
  cases out1 : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (4, 1))
      (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
      (powExt (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).children
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) with
  | none =>
      exact (stageOne30₅_early member layout scripted fit block block₁ block₂ block₃ block₄
        block₅ block₆ blockL o shared tower slots injective₅ long wired answered accepts sized
        lengths lengths' out0 out1 (ranTo_of_exts layout scripted exts1 stageCh1 (by omega) before)
        (ran_of_le (by omega) before)).elim
  | some ended' =>
  by_cases fits : ((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0 ≤
      (fold30 r 5).limit
  · exact ⟨ended, ended', rfl, out1, fits⟩
  · exact (energy30₅_early member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL o shared tower slots injective₅ long wired answered accepts sized lengths
      lengths' lengthsN out0 out1 fits
      (ranTo_mono pub placedProof placedMsgs (by omega)
        (ranTo_of_exts layout scripted extsV stageV (by omega) before))
      (ran_of_le (by omega) before)).elim

omit [Fintype Coord] [DecidableEq Coord] in
/-- `Guards` of the checks of level 5 on `pathAt30` of level 5 up to a stage `K` at most 456 (the
stage of `(z̃(r_virt), s_claim)`), after a run with no stop before the check `norm.integer` of
level 5 (1449): `foldCheckSq_guards` on `pathAt30_sq`, with the fused sum-check after `K`. -/
theorem guards30₅N
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 1449)
      (channelStart pub)).1 = .ok ()) {K : ℕ} (late : K ≤ 456) :
    Guards E (plain30 r 5) K ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0)
      (pathAt30 E pub lastState r 5) (first30 5) 0 := by
  obtain ⟨⟨stages2, -⟩, -⟩ := normFits30_of₅ member
  obtain ⟨-, -, -, -, vars, batch, compressed, arities, leafEq, eucl, -, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  obtain ⟨-, -, -, -, -, -, vars17, -, -, -, compressed5, -, leaf4, -⟩ := normWorks30_of member
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have bands := (bands30_of member).2.2.1
  obtain ⟨sized, lengths, lengths', lengthsN⟩ := normFacts30₅ member layout scripted fit before
  rw [pathAt30_sq E pub lastState r 5 euclidean leafEq compressed]
  show Guards E (plain30 r 5) K (((inner₅).check (point.wire 398)
    (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).bind (tensorThen30 E r 5)) _ _ _
  refine foldCheckSq_guards _ _ _ _ _ _ _ (by exact vars.symm) (by exact batch.symm) _ _ _
    (cutStages30 lastState r 5) _ _ _ _ _ _ _ _ _ _ _ _ ?_ ?_ ?_ positive
    (length_roundsFrom _ _ _) ?_ lengthsN (tensorThen30 E r 5) rfl (k := 399) (kL := 438)
    (kV := 456) (kF := 458) ?_ ?_ ?_ ?_ ?_ ?_ fun lt => absurd lt (by omega)
  · rw [Array.length_toList]
    exact sized
  · rw [cutStages30_two stages2]
    exact stages2.symm.trans arities
  · rw [cutStages30_two stages2]
    intro S inside
    rcases List.mem_cons.mp inside with rfl | inside
    · exact ⟨length_roundsFrom _ _ _, lengths⟩
    · rw [List.mem_singleton] at inside
      subst inside
      exact ⟨length_roundsFrom _ _ _, lengths'⟩
  · intro empty
    have counted := length_roundsFrom lastState ⟨(5 : Fin 7), "norm.sumcheck", none⟩
      (fold30 r 5).vars
    rw [empty, vars17] at counted
    cases counted
  · rw [cutStages30_two stages2, vars17]
    rfl
  · rw [vars17]
  · rw [← compressed, compressed5]
    rfl
  · intro k' i n marked low high
    have := plain30_inB bands marked
    omega
  · intro k' i n marked low high
    have := plain30_inB bands marked
    rw [leaf4]
    omega
  · intro n marked
    have := plain30_inB bands marked
    omega

omit fit [Fintype Coord] [DecidableEq Coord] in
/-- `Guards` of the checks of level 5 on `pathAt30` of level 5 up to each stage `K`, after a run
with no stop before the `fused.end` of level 5 (1509): `guards30_foldSq` on the run of the checks
of the fold of level 5 for the statement of the replay (`key30_traceSq_before`) with the tensor
reduction (`tensorLater30`), and then the link `key30_traceLink_before` and the cast
`trace_cast` give the checks of `tower30`. -/
theorem guards30₅F
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned placedMsgs pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 5).setupCount).isSome)
    (claimed : (point.wire 398).data.claim₅ =
      traceClaimIn fusedState 4 Key30.level₅ Key30.quarters.2.1)
    (before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5)) (channelStart pub)).1 = .ok ())
    (K : ℕ)
    (lengths : first30 5 + foldDraws30.getD ((5 : Fin 7) : ℕ) 0 < K →
      ∀ x ∈ roundsFrom lastState ⟨((5 : Fin 7) : ℕ) + 1, "tensor.sumcheck", none⟩ (tail30 r 5),
        x.1.length = 2) :
    Guards E (plain30 r 5) K ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0)
      (pathAt30 E pub lastState r 5) (first30 5) 0 := by
  subst tower
  obtain ⟨⟨stages2, -⟩, -⟩ := normFits30_of₅ member
  obtain ⟨-, -, -, low, vars, batch, compressed, arities, leafEq, eucl, small, -, -, -, positive,
    -⟩ := layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  obtain ⟨-, -, -, -, -, -, vars17, -, tail16, -, compressed5, -, leaf4, -⟩ :=
    normWorks30_of member
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have bands := (bands30_of member).2.2.1
  have first399 : first30 (5 : Fin 7) = 399 := rfl
  have draws76 : foldDraws30.getD ((5 : Fin 7) : ℕ) 0 = 76 := rfl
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
  obtain ⟨ranT, steppedT⟩ := before_step pub placedProof placedMsgs tensorBefore.at_
    (by rw [at5]; decide) before
  have link := (key30_traceLink_before (E := E) pub placedProof member aligned
    (pair := List.mem_cons_of_mem _ List.mem_cons_self)
    tensorBefore.rounds ranT steppedT tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 5) (by decide) (setup30 r pub 5)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_traceSq_before (E := E) member pub placedProof
    aligned (listed := List.mem_cons_self) (layout30_fold r zMax rice 5) game₅ before rfl found
    (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) (fun _ => rfl) 0
  have later : ∀ x, Guards E (plain30 r 5) K (tensorThen30 E r 5 x)
      ((after30 r 5).path E lastState 5) (458 + (fold30 r 5).vars) 1 := fun x =>
    guards_stage (by rw [first399, draws76, vars17])
      (tensorLater30 E member (ℓ := 5) (by decide) lastState (K := K) (by omega)
        (fun n marked => by
          have := plain30_inB bands marked
          omega)
        (fun k' i n marked low high => by
          have := plain30_inB bands marked
          omega)
        (fun n marked => by
          have := plain30_inB bands marked
          omega)
        lengths x)
  have guards := guards30_foldSq E member layout scripted (ℓ := 5) (K := K) before aligned
    euclidean leafEq low compressed stages2 arities positive small (by rw [vars17]; decide) _ _ _
    _ (by rfl) (by rfl) (by rfl) runs (tensorThen30 E r 5) rfl (kL := 438) (kV := 456) (kF := 458)
    (by rw [first399, vars17]) (by rw [vars17]) (by rw [← compressed, compressed5]; rfl)
    (fun k' i n marked low high => by
      have := plain30_inB bands marked
      omega)
    (fun k' i n marked low high => by
      have := plain30_inB bands marked
      rw [leaf4]
      omega)
    (fun n marked => by
      have := plain30_inB bands marked
      omega)
    (fun k' i n marked low high => by
      have := plain30_inB bands marked
      rw [vars17] at high
      omega)
    (fun n marked => by
      rw [vars17] at marked
      have := plain30_inB bands marked
      omega) later
  have before' : traceStatementFor (E := E) Key30.level₅.opening quarter (setup30 r pub 5)
      (traceValuesIn fusedState 5 (fold30 r 5)) (dataIn pub fusedState 5) .witness
      (rowsIn fusedState 5 (fold30 r 5)) (claimsIn fusedState 5 (fold30 r 5)) =
      ((point.wire 398).data.claim₅).statement
        (Key.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.opening) := by
    rw [claimed]
    exact link
  rw [before', trace_cast vars batch (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).1
    (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).2.1, (fold30_limits member).1]
    at guards
  exact guards

/-- The plain rounds of level 5 up to a stage `K` from 439 to 455 (the rounds of the norm
sum-check): after a run with no stop before `limitAt K`, the run has no stop before the check
`norm.integer` (1449), and the product stages hold and `E_resp` is at most the cap on the last
state (`normReach30₅`). So the checks of the level follow `pathAt30` through the norm rounds
(`foldCheckSq_follows` on the cut `normCut30`), and they have `Guards` on it (`guards30₅N`). -/
theorem normRounds30₅ {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point) {K : ℕ} (ran : ranTo K)
    (low : 439 ≤ K) (high : K ≤ 455) : Summed30At pub placedProof placedMsgs wires K 5 := by
  have erased := erased30 layout scripted
  obtain ⟨works, -, -, -, -, -, vars17, -⟩ := normWorks30_of member
  have first399 : first30 (5 : Fin 7) = 399 := rfl
  have before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 1449)
      (channelStart pub)).1 = .ok () := by
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have lower := limitAt30_lower member erased (k := 439) (by decide)
    have mono := limitAt_mono pub.ops.toList low
    have key : ∀ i ∈ checks30 ++ [1877], 1388 < i → 1449 ≤ i := by decide +kernel
    exact key i mem (by omega)
  obtain ⟨⟨stages2, -⟩, -⟩ := normFits30_of₅ member
  obtain ⟨-, -, based, lowEq, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive,
    -⟩ := layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).1
  obtain ⟨ended, ended', out0, out1, fits⟩ := normReach30₅ member layout scripted fit block block₁
    block₂ block₃ block₄ block₅ block₆ blockL o shared tower slots injective₅ long wired answered
    accepts before
  obtain ⟨sized, lengths, lengths', lengthsN⟩ := normFacts30₅ member layout scripted fit before
  have shape := normCut30_norm E stages2 out0 out1
  rw [normPath_fit (Ext.into (E := E)) fits] at shape
  have facts := cutN_facts E (s := lastState) (r := r) (ℓ := 5)
    (listFn (1 * 2) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn lastState ⟨(5 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    (listFn (1 * 2 * 4) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{1}.children",
      none⟩).toList.map (Ext.into (E := E))) : Fin (1 * 2 * 4) → E)
    ((firstIn lastState ⟨(5 : Fin 7), s!"range.{1}.batch", none⟩).into : E)
    (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0)
    ((firstIn lastState ⟨(5 : Fin 7), "norm.merge", none⟩).into : E)
    (((firstIn lastState ⟨(5 : Fin 7), "norm.virtual_evaluations", none⟩).into : E),
      ((firstIn lastState ⟨(5 : Fin 7), "range.image", none⟩).into : E))
    (D := 2) (D' := 4) (d := rangeLeaf (2 ^ (fold30 r 5).logBasis))
    (batched (1 * 2 * 4) (recordedIn lastState ⟨(5 : Fin 7), s!"range.{1}.children",
      none⟩).toList (firstIn lastState ⟨(5 : Fin 7), s!"range.{1}.batch", none⟩) +
      firstIn lastState ⟨(5 : Fin 7), "norm.merge", none⟩ *
        Ext.ofBase (Fq.ofNat (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq",
          none⟩).getD 0)))
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars)
    (length_roundsFrom lastState ⟨(5 : Fin 7), "norm.sumcheck", none⟩ (fold30 r 5).vars)
  rw [← shape] at facts
  have follows : Extract.Follows ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0)
      (pathAt30 E pub lastState r 5) (K - first30 5) := by
    obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 5 euclidean
      (leafEq.trans (by rw [based]))
    have count57 : Extract.countDraws (normCut30 E lastState r 5) = 57 := by
      rw [facts.1, vars17]
    have lt : K - first30 5 < Extract.countDraws (normCut30 E lastState r 5) := by
      rw [count57, first399]
      omega
    rw [← cutEq]
    unfold normCut30 cutDraws30 at lt ⊢
    rw [based, limitEq, cutPoint30_eq] at lt ⊢
    show Extract.Follows (((inner₅).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).bind (tensorThen30 E r 5)) _ _
    refine foldCheckSq_follows _ _ _ _ _ _ _ (by exact vars.symm) (by exact batch.symm)
      (by exact lowEq.symm) _ _ _ (cutStages30 lastState r 5) _ _ _ _ _ ?_ ?_ ?_ positive
      (length_roundsFrom _ _ _) lengthsN (limitEq ▸ small) _ _ lt
    · rw [Array.length_toList]
      exact sized
    · rw [cutStages30_two stages2]
      exact stages2.symm.trans arities
    · rw [cutStages30_two stages2]
      intro S inside
      rcases List.mem_cons.mp inside with rfl | inside
      · exact ⟨length_roundsFrom _ _ _, lengths⟩
      · rw [List.mem_singleton] at inside
        subst inside
        exact ⟨length_roundsFrom _ _ _, lengths'⟩
  have guards := guards30₅N member layout scripted fit o shared (point := point) before (K := K)
    (by omega)
  obtain ⟨reply, foundR, decoded⟩ := reads30_fold₅ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₅ (answered 398 (by decide))
    (ranTo_mono pub placedProof placedMsgs (show 398 ≤ K by omega) ran)
  obtain ⟨-, -, -, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 o shared
  have blockEq : o.block₅ = block₅ := by
    subst tower
    rfl
  rw [← blockEq] at decoded
  have challenged : (fifth).challenge point =
      challengeTrace pub placedProof placedMsgs 5 Key30.level₅ :=
    Extract.challengeAt_of_reply _ _ _ (by rw [start]; exact foundR) decoded
  obtain ⟨-, -, -, -, -, -, -, ⟨-, -, b', p', pk', θ', v', op', gameEq, -⟩, -⟩ := accepts
  exact summed30_tier member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots (ℓ := 5) (K := K) ran (by omega) (fun j _ => wired j (by omega))
    (fun j _ => answered j (by omega)) (T := fifth) (source := 0) start rfl finish
    (by rw [first399]; omega) (by omega) (by omega) rfl follows challenged gameEq guards

/-- The plain rounds of level 5: on the bytes `bytesOf30` of the wire messages `wires` with
`Fit30`, `Responds30`, the work event `Worked30` and the pools `PoolsBefore30`, and a transcript of
the tower `o = tower30 …` that `Key30.Tower.accepts` accepts, whose wire messages are `wires` and
whose answers are `reply30` on the replay, a run with no stop before `limitAt k` gives
`Summed30At … k 5` when the claim of level 5 of the wire message 398 is the claim of the replay
from the stage 398. Before the stage 439 there is no plain round; from 439 to 457
`normRounds30₅`; from 458 the run has no stop before the `fused.end` of level 5 (1509), and from
476 no stop before its `tensor.end` (1566), so `summed30_tensored` with `guards30₅F`. -/
theorem summed30₅ {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (expanded : (pub.setupFor (fold30 r 5).setupCount).isSome)
    (accepts : o.accepts shared Extract.Page.read point) (k : ℕ) (ran : ranTo k)
    (claimed : 398 ≤ k → (point.wire 398).data.claim₅ = (noteOf).claim₅) :
    Summed30At pub placedProof placedMsgs wires k 5 := by
  have bands := (bands30_of member).2.2.1
  have first399 : first30 (5 : Fin 7) = 399 := rfl
  by_cases early : k < 439
  · exact summed30At_of_late fun k' i n marked => by
      have := plain30_inB bands marked
      omega
  by_cases normPart : k ≤ 457
  · have summedK := normRounds30₅ member layout scripted fit block block₁ block₂ block₃ block₄
      block₅ block₆ blockL o shared terminalSetup responds worked pools tower slots injective₅
      long wired answered accepts (K := min k 455)
      (ranTo_mono pub placedProof placedMsgs (by omega) ran) (by omega) (by omega)
    exact summed30At_within summedK (by omega) fun k' i n marked le => by
      have := plain30_inB bands marked
      omega
  have erased := erased30 layout scripted
  obtain ⟨-, works, worksT, -, -, -, -, -⟩ := normWorks30_of member
  have lower := limitAt30_lower member erased (k := 458) (by decide)
  have mono := limitAt_mono pub.ops.toList (show 458 ≤ k by omega)
  have fusedAt : fusedIndex pub.layout 5 = 1509 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.2.2.2.2.1
  have before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5)) (channelStart pub)).1 = .ok () := by
    rw [fusedAt]
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have key : ∀ i ∈ checks30 ++ [1877], 1450 < i → 1509 ≤ i := by decide +kernel
    exact key i mem (by omega)
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, -, l5, -⟩ := last30_values member
  have frame : TensorFrame pub.ops 5 (tail30 r 5) (fusedIndex pub.layout 5) 1566 (last30 r 5) := by
    rw [fusedAt, l5]
    exact frames.tensor₆
  obtain ⟨reply, foundR, decoded⟩ := reads30_fold₅ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₅ (answered 398 (by decide))
    (ranTo_mono pub placedProof placedMsgs (show 398 ≤ k by omega) ran)
  obtain ⟨-, -, -, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 o shared
  have blockEq : o.block₅ = block₅ := by
    subst tower
    rfl
  rw [← blockEq] at decoded
  have challenged : (fifth).challenge point =
      challengeTrace pub placedProof placedMsgs 5 Key30.level₅ :=
    Extract.challengeAt_of_reply _ _ _ (by rw [start]; exact foundR) decoded
  have claimed' : (point.wire 398).data.claim₅ =
      traceClaimIn fusedState 4 Key30.level₅ Key30.quarters.2.1 := claimed (by omega)
  obtain ⟨-, -, -, -, -, -, -, ⟨-, -, b', p', pk', θ', v', op', gameEq, -⟩, -⟩ := accepts
  have draws76 : foldDraws30.getD ((5 : Fin 7) : ℕ) 0 = 76 := rfl
  have total93 : [84, 78, 69, 82, 78, 93, 93].getD ((5 : Fin 7) : ℕ) 0 = 93 := rfl
  obtain ⟨K, hK⟩ : ∃ K, K = if k ≤ 475 then min k 474 else min k 491 := ⟨_, rfl⟩
  have beforeT : 475 < K → (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take 1566) (channelStart pub)).1 = .ok () := fun late => by
    have lowerT := limitAt30_lower member erased (k := 476) (by decide)
    have monoT := limitAt_mono pub.ops.toList (show 476 ≤ k by split at hK <;> omega)
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have key : ∀ i ∈ checks30 ++ [1877], 1514 < i → 1566 ≤ i := by decide +kernel
    exact key i mem (by omega)
  have summedK := summed30_tensored member layout scripted fit block block₁ block₂ block₃
    block₄ block₅ block₆ blockL slots (ℓ := 5) (by decide) (tensorFits30_of member).2.2.1 frame
    long wired answered (T := fifth) (c := challengeTrace pub placedProof placedMsgs 5
      Key30.level₅)
    (G := (inner₅).check (point.wire 398) (challengeTrace pub placedProof placedMsgs 5
      Key30.level₅) 0) start rfl finish (by decide) (by decide) rfl rfl
    (fun beforeF => foldRuns30₅ member layout scripted block block₁ block₂ block₃ block₄ block₅
      block₆ blockL o shared tower aligned expanded claimed' beforeF)
    challenged gameEq
    (fun K' lengths => guards30₅F member layout scripted block block₁ block₂ block₃ block₄
      block₅ block₆ blockL o shared tower aligned expanded claimed' before K' lengths)
    (K := K) (ranTo_mono pub placedProof placedMsgs (by split at hK <;> omega) ran)
    (by rw [first399]; split at hK <;> omega) (by rw [first399, total93]; split at hK <;> omega)
    (by rw [first399, draws76]; split at hK <;> omega) before
    (fun lt => beforeT (by rw [first399, draws76] at lt; exact lt))
  exact summed30At_within summedK (by rw [first399]; omega) fun k' i n marked le => by
    have := plain30_inB bands marked
    split at hK <;> omega

end Level5

section Wires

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

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

include member layout scripted fit

/-- The level lemma of level 5 in the form of the hypothesis `summed₅` of
`summedBefore30_wires`, with the hypotheses of `verifyOpen_accept_of_wires30_closed` that it
needs: `summed30₅` for the tower `tower30`. -/
theorem summed30₅_wires {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs) (slots : 28 ≤ Fintype.card Coord)
    (injective₅ : Function.Injective block₅) (long : 587 ≤ point.rest.length)
    (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (expanded : (pub.setupFor (fold30 r 5).setupCount).isSome)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    ∀ k, (ranTo k) → (398 ≤ k → (point.wire 398).data.claim₅ = (noteOf).claim₅) →
      Summed30At pub placedProof placedMsgs wires k 5 :=
  summed30₅ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    (tower) (tower30_shared member pub) terminalSetup responds worked pools rfl slots injective₅
    long wired answered expanded accepts

end Wires

end NightstreamFPrime.Spec.Compression.Akita.Replay
