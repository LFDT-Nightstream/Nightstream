import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Follows

/-! The checks of the levels 2 to 6 of a row of `key30.aks` follow the path `pathAt30` of the code
after a run with no stop up to the last check of the level (Akita revision `d50f700`,
`verify_fold` of `fold/mod.rs` and the tensor reduction of `stages/tensor.rs`; ePrint 2026/1983,
revision of 2026-11-23, Figure 4, Section 5.4 and Section 10.3).

- `lateChecked30`: closed facts of the skeleton of each row. The `fused.end` of level 2 is before
  the work of the stage 236, and the `tensor.end` of the claim of the level `ℓ` from 3 is before the
  work of the next fold stage (319, 398, 492, 586). From its `tensor.end` to the last state of the
  level, no operation writes the rounds of the tensor sum-check.
- `through_of_work`: a run with no stop before `limitAt k` has no stop up to and with each
  operation before the work of a stage up to `k`.
- `pathAt30_tensor`: for a level from 3, `pathAt30` on its last state is the path of the fold of
  the code on the state before the `fused.end`, and then the tensor reduction of its claim.
- `tensor30_runs`: after a run with no stop up to and with the `tensor.end` of the claim of a
  level, the tensor check of the model for the recorded claim runs to `some` on this tensor
  reduction.
- `follows30₂` to `follows30₆`: then the checks of the level in `tower30` for the claim of the
  wire message of its fold stage and the fold challenges of the replay run on `pathAt30`, so they
  follow it before each draw.
- `showsUpto30₂` to `showsUpto30₆`: the prefix form `Tier.ShowsUpto` of the level from `follows`
  and `sent`. `showsUpto30₂_late` to `showsUpto30₆_late`: from the next fold stage, a run with no
  stop before `limitAt k` gives `follows`.

Each statement is for a variable tower `o` with `o = tower30 …`, as in `PresentsAt30Upto`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

/-- The closed facts of the late forms of the levels 2 to 6 of a row of `key30.aks`. -/
def lateChecked30 (r : Key30.Row) : Prop :=
  fusedIndex (layout30 r 0 0) 2 < (stageTable30 r).work 236 ∧
    1012 < (stageTable30 r).work 319 ∧ 1264 < (stageTable30 r).work 398 ∧
    1566 < (stageTable30 r).work 492 ∧ 1869 < (stageTable30 r).work 586 ∧
    roundsOn (layout30 r 0 0) ⟨3 + 1, "tensor.sumcheck", none⟩ (Key30.level₃ r).tail 1012
      (last30 r 3) = true ∧
    roundsOn (layout30 r 0 0) ⟨4 + 1, "tensor.sumcheck", none⟩ Key30.level₄.tail 1264
      (last30 r 4) = true ∧
    roundsOn (layout30 r 0 0) ⟨5 + 1, "tensor.sumcheck", none⟩ Key30.level₅.tail 1566
      (last30 r 5) = true ∧
    roundsOn (layout30 r 0 0) ⟨6 + 1, "tensor.sumcheck", none⟩ Key30.level₆.tail 1869
      (last30 r 6) = true

instance (r : Key30.Row) : Decidable (lateChecked30 r) := by
  unfold lateChecked30
  infer_instance

theorem lateChecked30_w26 : lateChecked30 Key30.w26 := by decide +kernel

theorem lateChecked30_w27 : lateChecked30 Key30.w27 := by decide +kernel

theorem lateChecked30_of {r : Key30.Row} (member : r ∈ Key30.rows) : lateChecked30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact lateChecked30_w26
  · exact lateChecked30_w27

section Tensor

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- After a run with no stop up to and with the `tensor.end` at `t` of the claim of the level
`level`, the tensor check of the model for the claim recorded before `c` runs to `some` on the
tensor reduction of the claim on the state before `c'`, also after a later stop. `rounds`: no
operation from the end of the tensor sum-check to `c'` writes its rounds. -/
theorem tensor30_runs {L : Layout} (erased : pub.ops.toList.map Op.erase = skeleton L)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0) {level ν c t c' : ℕ}
    (frame : TensorFrame pub.ops level ν c t c')
    (rounds : roundsOn L ⟨level + 1, "tensor.sumcheck", none⟩ ν t c' = true)
    (through : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (t + 1))
      (channelStart pub)).1 = .ok ()) (w : Table) :
    ∃ x, (tensorCheck ν w
        ((recordedIn (stateBefore pub proof messages pub.ops c)
          ⟨level, "fused.point", none⟩).toList.map (Ext.into (E := E)))
        (firstIn (stateBefore pub proof messages pub.ops c)
          ⟨level, "witness_evaluation", none⟩).into).Runs
      (tensorAt E (stateBefore pub proof messages pub.ops c') level ν) (some x) := by
  obtain ⟨ranT, steppedT⟩ := before_step pub proof messages frame.at_ (Nat.lt_succ_self t)
    through
  have game := tensor_game_before pub proof messages (E := E) aligned ⟨level, "fused.point", none⟩
    ⟨level, "witness_evaluation", none⟩ frame.rounds ranT w
  obtain ⟨o, found⟩ := tensor_some_of_step pub proof messages t _ (level + 1) ν
    ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩ _ steppedT
  have passes := Option.isSome_iff_exists.mpr ⟨o, found⟩
  rw [tensorPath_full E _ _ _ _ _ _ _ _ passes, found] at game
  obtain ⟨kept, -⟩ := stateBefore_frees pub proof messages frame.after frame.kept
  obtain ⟨held, -⟩ := stateBefore_frees pub proof messages frame.before frame.held
  have sums := rounds_after (pub := pub) (proof := proof) (messages := messages) erased rounds ranT
  have point := (held ⟨level, "fused.point", none⟩ (by simp)).1
  have value := firstIn_congr (held ⟨level, "witness_evaluation", none⟩ (by simp)).1
  have partials := (kept ⟨level + 1, "tensor.partials", none⟩ (by simp [tensorKeys])).1
  have eta := firstIn_congr (kept ⟨level + 1, "tensor.eta", none⟩ (by simp [tensorKeys])).1
  have final :=
    firstIn_congr (kept ⟨level + 1, "tensor.final_claims", none⟩ (by simp [tensorKeys])).1
  rw [point, value] at game
  unfold tensorAt
  rw [partials, eta, final, ← sums]
  exact ⟨_, game⟩

end Tensor

section Path

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {proof : ByteArray} {messages : Array Message}

/-- After a run with no stop up to and with the `fused.end` of the level `ℓ` from 3, `pathAt30`
of the level on the state before `last30 r ℓ` is the path of the fold of the code on the state
before the `fused.end` and then the tensor reduction of its claim on the last state, also after a
later stop. -/
theorem pathAt30_tensor (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {ℓ : Fin 7} (late : 3 ≤ ℓ.val)
    (fused : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ + 1)) (channelStart pub)).1 = .ok ()) :
    pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ =
      foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
        (fold30 r ℓ).vars (fold30 r ℓ).batch ++
      tensorAt E (stateBefore pub proof messages pub.ops (last30 r ℓ)) ℓ (tail30 r ℓ) := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have levels := levels30_of member layout scripted
  have at_ : pub.ops[fusedIndex pub.layout ℓ]? =
      some (.check ⟨(ℓ : ℕ), "fused.end", none⟩ (.fused (ℓ : ℕ) (fold30 r ℓ))) := (levels ℓ).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ) ++
      [(.check ⟨(ℓ : ℕ), "fused.end", none⟩ (.fused (ℓ : ℕ) (fold30 r ℓ)),
        fusedIndex pub.layout ℓ)]) (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at_]
    exact fused
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex (layout30 r 0 0) ℓ)) (channelStart pub)).1 =
        .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout ℓ) _ fused
    rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
    rwa [← fusedAt]
  have checked : (heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ)
        (foldKeys ℓ (fold30 r ℓ)) &&
      (foldRounds ℓ (fold30 r ℓ)).all (fun k =>
        roundsOn (layout30 r 0 0) k (fold30 r ℓ).vars (fusedIndex (layout30 r 0 0) ℓ)
          (last30 r ℓ)) &&
      afterChecked30 r ℓ (after30 r ℓ)) = true := finalChecked30_of member ℓ
  obtain ⟨checked, tail⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨held, rounds⟩ := Bool.and_eq_true_iff.mp checked
  have keys := held_after (pub := pub) (proof := proof) (messages := messages) erased held
  have sums : ∀ k ∈ foldRounds ℓ (fold30 r ℓ),
      roundsIn (stateBefore pub proof messages pub.ops (fusedIndex (layout30 r 0 0) ℓ)) k =
        roundsFrom (stateBefore pub proof messages pub.ops (last30 r ℓ)) k (fold30 r ℓ).vars :=
    fun k inside => rounds_after erased (List.all_eq_true.mp rounds k inside) before
  rw [← fusedAt] at keys sums
  obtain ⟨i, a, e, shape⟩ := (levels ℓ).shape
  have folded := foldRunIn_of_run pub proof messages (channelStart pub)
    (channelStart_fresh pub) (channelStart_empty pub) _ _ _ ℓ (fold30 r ℓ) shape stepped
  have passes : (foldRunIn pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).isSome = true :=
    Option.isSome_iff_exists.mpr ⟨_, folded⟩
  unfold pathAt30
  cases at' : after30 r ℓ with
  | none =>
      rw [at'] at tail
      have tail : (decide (ℓ.val ≠ 0) && decide (ℓ.val < 3)) = true := tail
      obtain ⟨-, small⟩ := Bool.and_eq_true_iff.mp tail
      exact absurd (of_decide_eq_true small) (by omega)
  | tensor ν =>
      rw [at'] at tail
      have tail : (decide (3 ≤ ℓ.val) && decide (ν = tail30 r ℓ) &&
          roundsOn (layout30 r 0 0) ⟨ℓ.val + 1, "tensor.sumcheck", none⟩ ν (last30 r ℓ)
            (last30 r ℓ)) = true := tail
      obtain ⟨tail, -⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨-, same⟩ := Bool.and_eq_true_iff.mp tail
      obtain rfl : ν = tail30 r ℓ := of_decide_eq_true same
      exact (foldPathIn_final E pub ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
        (fold30 r ℓ).batch (tensorAt E (stateBefore pub proof messages pub.ops (last30 r ℓ)) ℓ
          (tail30 r ℓ)) passes keys sums).symm
  | stage3 n =>
      rw [at'] at tail
      have tail : (decide (ℓ.val = 0) && !(fold30 r ℓ).euclidean &&
          heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ) (claimKeys ℓ) &&
          roundsOn (layout30 r 0 0) ⟨ℓ, "stage3", none⟩ n (fusedIndex (layout30 r 0 0) ℓ)
            (last30 r ℓ)) = true := tail
      obtain ⟨tail, -⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨tail, -⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨zero, -⟩ := Bool.and_eq_true_iff.mp tail
      exact absurd (of_decide_eq_true zero) (by omega)

end Path

section Levels

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message} {Coord : Type} [Fintype Coord] [DecidableEq Coord]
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

local notation "pathEnd" ℓ =>
  pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k))
    (channelStart pub)) = Except.ok ()

local notation "ranThrough" c =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (c + 1))
    (channelStart pub)) = Except.ok ()

include member layout scripted

/-- A run with no stop before `limitAt k` has no stop up to and with the operation `c` before the
work of the stage `k₀ ≤ k`. -/
theorem through_of_work {c k₀ k : ℕ} (inside : k₀ < 587) (late : k₀ ≤ k)
    (before : c < (stageTable30 r).work k₀) (ran : ranTo k) : ranThrough c := by
  have erased := erased30 layout scripted
  have lower := limitAt30_lower member erased (k := k₀) inside
  have mono := limitAt_mono pub.ops.toList late
  have le : c + 1 ≤ limitAt pub.ops.toList k := by omega
  have cut := runFrom_take_ok pub proof messages _ (c + 1) _ ran
  rwa [List.take_take, Nat.min_eq_left le] at cut

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 2 of `tower30` for the claim of level 2 of the wire message 166 and the
fold challenges `challengePack30` of the replay follow the path `pathAt30` of level 2 on its last
state before each draw, when this claim is the claim of level 2 of the replay and the run has no
stop up to and with the `fused.end` of level 2: they run on this path (the game of
`key30_pack_before` with the link `key30_packLink_before` and the cast `lifted_cast`).
`expanded`: the setup prefix of level 2 exists. -/
theorem follows30₂
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 2).setupCount).isSome)
    (claimed : (point.wire 166).data.claim₂ =
      packClaimIn 1 (Key30.level₂ r) (fused30 pub proof messages 1) (fused30 pub proof messages 2))
    (fused : ranThrough (fusedIndex pub.layout 2)) (n : ℕ) :
    Extract.Follows ((second).check (point.wire 166)
      (challengePack30 pub proof messages 2 (Key30.level₂ r)) 0) (pathEnd 2) n := by
  subst tower
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 2) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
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
    rw [claimed]
    exact packed
  rw [packed', lifted_cast (β := basis E) vars batched (Key30.level₂_sized r member).1
    (Key30.level₂_sized r member).2.1 (Key30.level₂_sized r member).2.2.1] at runs
  rw [pathAt30_low E member layout scripted (ℓ := 2) (by decide) (by decide) fused,
    List.append_nil]
  exact Extract.follows_of_runs runs n

/-- Level 2 of `tower30` on a transcript whose answers of the stages before `k ≥ 167` are
`reply30` on the replay, with no stop before `limitAt k`: it shows the fold challenges
`challengePack30` of the replay and is `Same (k - 167)` as `pathAt30` of level 2 on its last
state, when its checks follow this path before its draw `k - 166` and each message of this path
after its draw `j ≤ k - 167` is the message of `Extract.Page.read` at its index in the wire
message `167 + j`. -/
theorem showsUpto30₂
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective₂ : Function.Injective block₂) (long : 587 ≤ point.rest.length) {k : ℕ}
    (early : 167 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (follows : Extract.Follows ((second).check (point.wire 166)
      (challengePack30 pub proof messages 2 (Key30.level₂ r)) 0) (pathEnd 2) (k - 167))
    (sent : ∀ j ≤ k - 167, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 2) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (167 + j)) i = m) :
    Tier.ShowsUpto (second) (challengePack30 pub proof messages 2 (Key30.level₂ r)) (pathEnd 2) 0
      point (k - 167) := by
  obtain ⟨-, ⟨start, costs, finish, -⟩, -⟩ := numbers30 o shared
  obtain ⟨reply, found, decoded⟩ := reads30_fold₂ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₂ (answered 166 (by omega))
    (ranTo_mono pub proof messages (by omega) ran)
  have blocked : o.block₂ = block₂ := by
    subst tower
    rfl
  refine Tier.showsUpto_of_follows (point := point) (path := pathEnd 2) (n := k - 167)
    (by rw [finish]; omega)
    (by rw [costs, countDraws_pathAt30 E pub member]; decide) (by rw [start]; exact found)
    (fun i => ?_) (by rw [start]; exact follows) (fun j below C c at_ answer found' => ?_)
    (fun j le i M m at_ nonempty => ?_)
  · show code₂ (reply (some (o.block₂ i))) =
      some (challengePack30 pub proof messages 2 (Key30.level₂ r) i)
    rw [blocked]
    exact decoded i
  · rw [start] at found'
    exact samples30 member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      slots inside 2 answered ran j below C c at_ answer found'
  · rw [start]
    exact sent j le i M m at_ nonempty

/-- `showsUpto30₂` with `follows30₂` in place of the free `follows`, from the stage 236: the run
with no stop before `limitAt k` has no stop up to and with the `fused.end` of level 2, and the
claim of level 2 of the wire message 166 is the claim of level 2 of the replay. -/
theorem showsUpto30₂_late
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective₂ : Function.Injective block₂) (long : 587 ≤ point.rest.length) {k : ℕ}
    (late : 236 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 2).setupCount).isSome)
    (claimed : (point.wire 166).data.claim₂ =
      packClaimIn 1 (Key30.level₂ r) (fused30 pub proof messages 1) (fused30 pub proof messages 2))
    (sent : ∀ j ≤ k - 167, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 2) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (167 + j)) i = m) :
    Tier.ShowsUpto (second) (challengePack30 pub proof messages 2 (Key30.level₂ r)) (pathEnd 2) 0
      point (k - 167) := by
  have fusedAt : fusedIndex pub.layout 2 = fusedIndex (layout30 r 0 0) 2 := by
    rw [layout, fusedIndex30]
  have fused : ranThrough (fusedIndex pub.layout 2) := by
    rw [fusedAt]
    exact through_of_work member layout scripted (by decide) late (lateChecked30_of member).1 ran
  exact showsUpto30₂ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    o shared tower slots injective₂ long (by omega) inside answered ran
    (follows30₂ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
      shared tower aligned expanded claimed fused (k - 167)) sent


omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 3 of `tower30` for the claim of level 3 of the wire message 236 and the
fold challenges `challengePack30` of the replay follow the path `pathAt30` of level 3 on its last
state before each draw, when this claim is the claim of level 3 of the replay and the run has no
stop up to and with the `tensor.end` of its claim (1012): the fold runs on this path (the game of
`key30_pack_before` with the link `key30_packLink_before` and the cast `lifted_cast`), and then
the tensor reduction of its claim (`tensor30_runs`). `expanded`: the setup prefix of level 3
exists. -/
theorem follows30₃
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 3).setupCount).isSome)
    (claimed : (point.wire 236).data.claim₃ =
      packClaimIn 2 (Key30.level₃ r) (fused30 pub proof messages 2) (fused30 pub proof messages 3))
    (tensored : ranThrough 1012) (n : ℕ) :
    Extract.Follows ((third).check (point.wire 236)
      (challengePack30 pub proof messages 3 (Key30.level₃ r)) 0) (pathEnd 3) n := by
  subst tower
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, at2, at3, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at2 at3
  obtain ⟨-, -, -, l3, -⟩ := last30_values member
  have fused : ranThrough (fusedIndex pub.layout 3) := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 3 + 1) _ tensored
    rwa [List.take_take, Nat.min_eq_left (by rw [at3]; omega)] at cut
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 3) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have link : LinkFrame pub.ops 2 (fusedIndex pub.layout 2) 748 749 (fusedIndex pub.layout 3) := by
    rw [at2, at3]
    exact frames.pack₃
  have frame : TensorFrame pub.ops 3 (Key30.level₃ r).tail (fusedIndex pub.layout 3) 1012
      (last30 r 3) := by
    rw [at3, l3]
    exact frames.tensor₄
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
  have at_ : pub.ops[fusedIndex pub.layout 3]? =
      some (.check ⟨3, "fused.end", none⟩ (.fused 3 (fold30 r 3))) := (levels 3).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3) ++
      [(.check ⟨3, "fused.end", none⟩ (.fused 3 (fold30 r 3)), fusedIndex pub.layout 3)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at_]
    exact fused
  obtain ⟨i, a, e, shape⟩ := (levels 3).shape
  have folded : foldRunIn pub (fused30 pub proof messages 3) 3 (fold30 r 3) =
      some ((recordedIn (fused30 pub proof messages 3) ⟨3, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages 3) ⟨3, "witness_evaluation", none⟩) :=
    foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ 3 (fold30 r 3) shape stepped
  rw [folded] at runs
  obtain ⟨x, tensorRuns⟩ := tensor30_runs E erased aligned frame
    (lateChecked30_of member).2.2.2.2.2.1 tensored 0
  rw [pathAt30_tensor E member layout scripted (ℓ := 3) (by decide) fused]
  exact Extract.follows_of_runs (Game.runs_bind runs tensorRuns) n

/-- Level 3 of `tower30` on a transcript whose answers of the stages before `k ≥ 237` are
`reply30` on the replay, with no stop before `limitAt k`: it shows the fold challenges
`challengePack30` of the replay and is `Same (k - 237)` as `pathAt30` of level 3 on its last
state, when its checks follow this path before its draw `k - 236` and each message of this path
after its draw `j ≤ k - 237` is the message of `Extract.Page.read` at its index in the wire
message `237 + j`. -/
theorem showsUpto30₃
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective₃ : Function.Injective block₃) (long : 587 ≤ point.rest.length) {k : ℕ}
    (early : 237 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (follows : Extract.Follows ((third).check (point.wire 236)
      (challengePack30 pub proof messages 3 (Key30.level₃ r)) 0) (pathEnd 3) (k - 237))
    (sent : ∀ j ≤ k - 237, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 3) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (237 + j)) i = m) :
    Tier.ShowsUpto (third) (challengePack30 pub proof messages 3 (Key30.level₃ r)) (pathEnd 3) 0
      point (k - 237) := by
  obtain ⟨-, -, ⟨start, costs, finish, -⟩, -⟩ := numbers30 o shared
  obtain ⟨reply, found, decoded⟩ := reads30_fold₃ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₃ (answered 236 (by omega))
    (ranTo_mono pub proof messages (by omega) ran)
  have blocked : o.block₃ = block₃ := by
    subst tower
    rfl
  refine Tier.showsUpto_of_follows (point := point) (path := pathEnd 3) (n := k - 237)
    (by rw [finish]; omega)
    (by rw [costs, countDraws_pathAt30 E pub member]; decide) (by rw [start]; exact found)
    (fun i => ?_) (by rw [start]; exact follows) (fun j below C c at_ answer found' => ?_)
    (fun j le i M m at_ nonempty => ?_)
  · show code₃ (reply (some (o.block₃ i))) =
      some (challengePack30 pub proof messages 3 (Key30.level₃ r) i)
    rw [blocked]
    exact decoded i
  · rw [start] at found'
    exact samples30 member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      slots inside 3 answered ran j below C c at_ answer found'
  · rw [start]
    exact sent j le i M m at_ nonempty

/-- `showsUpto30₃` with `follows30₃` in place of the free `follows`, from the stage 319: the run
with no stop before `limitAt k` has no stop up to and with the `tensor.end` of the claim of
level 3, and the claim of level 3 of the wire message 236 is the claim of level 3 of the
replay. -/
theorem showsUpto30₃_late
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective₃ : Function.Injective block₃) (long : 587 ≤ point.rest.length) {k : ℕ}
    (late : 319 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 3).setupCount).isSome)
    (claimed : (point.wire 236).data.claim₃ =
      packClaimIn 2 (Key30.level₃ r) (fused30 pub proof messages 2) (fused30 pub proof messages 3))
    (sent : ∀ j ≤ k - 237, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 3) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (237 + j)) i = m) :
    Tier.ShowsUpto (third) (challengePack30 pub proof messages 3 (Key30.level₃ r)) (pathEnd 3) 0
      point (k - 237) :=
  showsUpto30₃ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    o shared tower slots injective₃ long (by omega) inside answered ran
    (follows30₃ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
      shared tower aligned expanded claimed
      (through_of_work member layout scripted (by decide) late (lateChecked30_of member).2.1 ran)
      (k - 237)) sent


omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 4 of `tower30` for the claim of level 4 of the wire message 319 and the
fold challenges `challengeTrace` of the replay follow the path `pathAt30` of level 4 on its last
state before each draw, when this claim is the claim of level 4 of the replay and the run has no
stop up to and with the `tensor.end` of its claim (1264): the fold runs on this path (the
game of `key30_trace_before` with the link `key30_traceLink_before` and the cast `trace_cast`),
and then the tensor reduction of its claim (`tensor30_runs`). `expanded`: the setup prefix of
level 4 exists. -/
theorem follows30₄
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 4).setupCount).isSome)
    (claimed : (point.wire 319).data.claim₄ =
      traceClaimIn (fused30 pub proof messages 4) 3 Key30.level₄ Key30.quarters.1)
    (tensored : ranThrough 1264) (n : ℕ) :
    Extract.Follows ((fourth).check (point.wire 319)
      (challengeTrace pub proof messages 4 Key30.level₄) 0) (pathEnd 4) n := by
  subst tower
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, at3, at4, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at3 at4
  obtain ⟨-, -, -, -, l4, -⟩ := last30_values member
  have fused : ranThrough (fusedIndex pub.layout 4) := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 4 + 1) _ tensored
    rwa [List.take_take, Nat.min_eq_left (by rw [at4]; omega)] at cut
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 4) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have tensorBefore : TensorFrame pub.ops 3 (Key30.level₃ r).tail (fusedIndex pub.layout 3) 1012
      (fusedIndex pub.layout 4) := by
    rw [at3, at4]
    exact frames.tensor₄
  have frame : TensorFrame pub.ops 4 Key30.level₄.tail (fusedIndex pub.layout 4) 1264
      (last30 r 4) := by
    rw [at4, l4]
    exact frames.tensor₅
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
  have at_ : pub.ops[fusedIndex pub.layout 4]? =
      some (.check ⟨4, "fused.end", none⟩ (.fused 4 (fold30 r 4))) := (levels 4).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4) ++
      [(.check ⟨4, "fused.end", none⟩ (.fused 4 (fold30 r 4)), fusedIndex pub.layout 4)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at_]
    exact fused
  obtain ⟨i, a, e, shape⟩ := (levels 4).shape
  have folded : foldRunIn pub (fused30 pub proof messages 4) 4 (fold30 r 4) =
      some ((recordedIn (fused30 pub proof messages 4) ⟨4, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages 4) ⟨4, "witness_evaluation", none⟩) :=
    foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ 4 (fold30 r 4) shape stepped
  rw [folded] at runs
  obtain ⟨x, tensorRuns⟩ := tensor30_runs E erased aligned frame
    (lateChecked30_of member).2.2.2.2.2.2.1 tensored 0
  rw [pathAt30_tensor E member layout scripted (ℓ := 4) (by decide) fused]
  exact Extract.follows_of_runs (Game.runs_bind runs tensorRuns) n

/-- Level 4 of `tower30` on a transcript whose answers of the stages before `k ≥ 320` are
`reply30` on the replay, with no stop before `limitAt k`: it shows the fold challenges
`challengeTrace` of the replay and is `Same (k - 320)` as `pathAt30` of level 4 on its last
state, when its checks follow this path before its draw `k - 319` and each message of this path
after its draw `j ≤ k - 320` is the message of `Extract.Page.read` at its index in the wire
message `320 + j`. -/
theorem showsUpto30₄
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective₄ : Function.Injective block₄) (long : 587 ≤ point.rest.length) {k : ℕ}
    (early : 320 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (follows : Extract.Follows ((fourth).check (point.wire 319)
      (challengeTrace pub proof messages 4 Key30.level₄) 0) (pathEnd 4) (k - 320))
    (sent : ∀ j ≤ k - 320, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 4) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (320 + j)) i = m) :
    Tier.ShowsUpto (fourth) (challengeTrace pub proof messages 4 Key30.level₄) (pathEnd 4) 0
      point (k - 320) := by
  obtain ⟨-, -, -, ⟨start, costs, finish, -⟩, -⟩ := numbers30 o shared
  obtain ⟨reply, found, decoded⟩ := reads30_fold₄ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₄ (answered 319 (by omega))
    (ranTo_mono pub proof messages (by omega) ran)
  have blocked : o.block₄ = block₄ := by
    subst tower
    rfl
  refine Tier.showsUpto_of_follows (point := point) (path := pathEnd 4) (n := k - 320)
    (by rw [finish]; omega)
    (by rw [costs, countDraws_pathAt30 E pub member]; decide) (by rw [start]; exact found)
    (fun i => ?_) (by rw [start]; exact follows) (fun j below C c at_ answer found' => ?_)
    (fun j le i M m at_ nonempty => ?_)
  · show code₄ (reply (some (o.block₄ i))) =
      some (challengeTrace pub proof messages 4 Key30.level₄ i)
    rw [blocked]
    exact decoded i
  · rw [start] at found'
    exact samples30 member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      slots inside 4 answered ran j below C c at_ answer found'
  · rw [start]
    exact sent j le i M m at_ nonempty

/-- `showsUpto30₄` with `follows30₄` in place of the free `follows`, from the stage 398: the run
with no stop before `limitAt k` has no stop up to and with the `tensor.end` of the claim of
level 4, and the claim of level 4 of the wire message 319 is the claim of level 4 of the
replay. -/
theorem showsUpto30₄_late
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective₄ : Function.Injective block₄) (long : 587 ≤ point.rest.length) {k : ℕ}
    (late : 398 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 4).setupCount).isSome)
    (claimed : (point.wire 319).data.claim₄ =
      traceClaimIn (fused30 pub proof messages 4) 3 Key30.level₄ Key30.quarters.1)
    (sent : ∀ j ≤ k - 320, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 4) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (320 + j)) i = m) :
    Tier.ShowsUpto (fourth) (challengeTrace pub proof messages 4 Key30.level₄) (pathEnd 4) 0
      point (k - 320) :=
  showsUpto30₄ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    o shared tower slots injective₄ long (by omega) inside answered ran
    (follows30₄ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
      shared tower aligned expanded claimed
      (through_of_work member layout scripted (by decide) late (lateChecked30_of member).2.2.1 ran)
      (k - 320)) sent

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 5 of `tower30` for the claim of level 5 of the wire message 398 and the
fold challenges `challengeTrace` of the replay follow the path `pathAt30` of level 5 on its last
state before each draw, when this claim is the claim of level 5 of the replay and the run has no
stop up to and with the `tensor.end` of its claim (1566): the fold runs on this path (the
game of `key30_traceSq_before` with the link `key30_traceLink_before` and the cast `trace_cast`),
and then the tensor reduction of its claim (`tensor30_runs`). `expanded`: the setup prefix of
level 5 exists. -/
theorem follows30₅
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 5).setupCount).isSome)
    (claimed : (point.wire 398).data.claim₅ =
      traceClaimIn (fused30 pub proof messages 5) 4 Key30.level₅ Key30.quarters.2.1)
    (tensored : ranThrough 1566) (n : ℕ) :
    Extract.Follows ((fifth).check (point.wire 398)
      (challengeTrace pub proof messages 5 Key30.level₅) 0) (pathEnd 5) n := by
  subst tower
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, at4, at5, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at4 at5
  obtain ⟨-, -, -, -, -, l5, -⟩ := last30_values member
  have fused : ranThrough (fusedIndex pub.layout 5) := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 5 + 1) _ tensored
    rwa [List.take_take, Nat.min_eq_left (by rw [at5]; omega)] at cut
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 5) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have tensorBefore : TensorFrame pub.ops 4 Key30.level₄.tail (fusedIndex pub.layout 4) 1264
      (fusedIndex pub.layout 5) := by
    rw [at4, at5]
    exact frames.tensor₅
  have frame : TensorFrame pub.ops 5 Key30.level₅.tail (fusedIndex pub.layout 5) 1566
      (last30 r 5) := by
    rw [at5, l5]
    exact frames.tensor₆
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
  have at_ : pub.ops[fusedIndex pub.layout 5]? =
      some (.check ⟨5, "fused.end", none⟩ (.fused 5 (fold30 r 5))) := (levels 5).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5) ++
      [(.check ⟨5, "fused.end", none⟩ (.fused 5 (fold30 r 5)), fusedIndex pub.layout 5)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at_]
    exact fused
  obtain ⟨i, a, e, shape⟩ := (levels 5).shape
  have folded : foldRunIn pub (fused30 pub proof messages 5) 5 (fold30 r 5) =
      some ((recordedIn (fused30 pub proof messages 5) ⟨5, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages 5) ⟨5, "witness_evaluation", none⟩) :=
    foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ 5 (fold30 r 5) shape stepped
  rw [folded] at runs
  obtain ⟨x, tensorRuns⟩ := tensor30_runs E erased aligned frame
    (lateChecked30_of member).2.2.2.2.2.2.2.1 tensored 0
  rw [pathAt30_tensor E member layout scripted (ℓ := 5) (by decide) fused]
  exact Extract.follows_of_runs (Game.runs_bind runs tensorRuns) n

/-- Level 5 of `tower30` on a transcript whose answers of the stages before `k ≥ 399` are
`reply30` on the replay, with no stop before `limitAt k`: it shows the fold challenges
`challengeTrace` of the replay and is `Same (k - 399)` as `pathAt30` of level 5 on its last
state, when its checks follow this path before its draw `k - 398` and each message of this path
after its draw `j ≤ k - 399` is the message of `Extract.Page.read` at its index in the wire
message `399 + j`. -/
theorem showsUpto30₅
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective₅ : Function.Injective block₅) (long : 587 ≤ point.rest.length) {k : ℕ}
    (early : 399 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (follows : Extract.Follows ((fifth).check (point.wire 398)
      (challengeTrace pub proof messages 5 Key30.level₅) 0) (pathEnd 5) (k - 399))
    (sent : ∀ j ≤ k - 399, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 5) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (399 + j)) i = m) :
    Tier.ShowsUpto (fifth) (challengeTrace pub proof messages 5 Key30.level₅) (pathEnd 5) 0
      point (k - 399) := by
  obtain ⟨-, -, -, -, ⟨start, costs, finish, -⟩, -⟩ := numbers30 o shared
  obtain ⟨reply, found, decoded⟩ := reads30_fold₅ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₅ (answered 398 (by omega))
    (ranTo_mono pub proof messages (by omega) ran)
  have blocked : o.block₅ = block₅ := by
    subst tower
    rfl
  refine Tier.showsUpto_of_follows (point := point) (path := pathEnd 5) (n := k - 399)
    (by rw [finish]; omega)
    (by rw [costs, countDraws_pathAt30 E pub member]; decide) (by rw [start]; exact found)
    (fun i => ?_) (by rw [start]; exact follows) (fun j below C c at_ answer found' => ?_)
    (fun j le i M m at_ nonempty => ?_)
  · show CodeSlot.kept64 (reply (some (o.block₅ i))) =
      some (challengeTrace pub proof messages 5 Key30.level₅ i)
    rw [blocked]
    exact decoded i
  · rw [start] at found'
    exact samples30 member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      slots inside 5 answered ran j below C c at_ answer found'
  · rw [start]
    exact sent j le i M m at_ nonempty

/-- `showsUpto30₅` with `follows30₅` in place of the free `follows`, from the stage 492: the run
with no stop before `limitAt k` has no stop up to and with the `tensor.end` of the claim of
level 5, and the claim of level 5 of the wire message 398 is the claim of level 5 of the
replay. -/
theorem showsUpto30₅_late
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective₅ : Function.Injective block₅) (long : 587 ≤ point.rest.length) {k : ℕ}
    (late : 492 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 5).setupCount).isSome)
    (claimed : (point.wire 398).data.claim₅ =
      traceClaimIn (fused30 pub proof messages 5) 4 Key30.level₅ Key30.quarters.2.1)
    (sent : ∀ j ≤ k - 399, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 5) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (399 + j)) i = m) :
    Tier.ShowsUpto (fifth) (challengeTrace pub proof messages 5 Key30.level₅) (pathEnd 5) 0
      point (k - 399) :=
  showsUpto30₅ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    o shared tower slots injective₅ long (by omega) inside answered ran
    (follows30₅ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
      shared tower aligned expanded claimed
      (through_of_work member layout scripted (by decide) late
        (lateChecked30_of member).2.2.2.1 ran)
      (k - 399)) sent

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 6 of `tower30` for the claim of level 6 of the wire message 492 and the
fold challenges `challengeTrace` of the replay follow the path `pathAt30` of level 6 on its last
state before each draw, when this claim is the claim of level 6 of the replay and the run has no
stop up to and with the `tensor.end` of its claim (1869): the fold runs on this path (the
game of `key30_traceSq_before` with the link `key30_traceLink_before` and the cast `trace_cast`),
and then the tensor reduction of its claim (`tensor30_runs`). `expanded`: the setup prefix of
level 6 exists. -/
theorem follows30₆
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 6).setupCount).isSome)
    (claimed : (point.wire 492).data.claim₆ =
      traceClaimIn (fused30 pub proof messages 6) 5 Key30.level₆ Key30.quarters.2.2.1)
    (tensored : ranThrough 1869) (n : ℕ) :
    Extract.Follows ((sixth).check (point.wire 492)
      (challengeTrace pub proof messages 6 Key30.level₆) 0) (pathEnd 6) n := by
  subst tower
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, -, at5, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at5 at6
  obtain ⟨-, -, -, -, -, -, l6⟩ := last30_values member
  have fused : ranThrough (fusedIndex pub.layout 6) := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 6 + 1) _ tensored
    rwa [List.take_take, Nat.min_eq_left (by rw [at6]; omega)] at cut
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 6) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have tensorBefore : TensorFrame pub.ops 5 Key30.level₅.tail (fusedIndex pub.layout 5) 1566
      (fusedIndex pub.layout 6) := by
    rw [at5, at6]
    exact frames.tensor₆
  have frame : TensorFrame pub.ops 6 Key30.level₆.tail (fusedIndex pub.layout 6) 1869
      (last30 r 6) := by
    rw [at6, l6]
    exact frames.tensorL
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
  have at_ : pub.ops[fusedIndex pub.layout 6]? =
      some (.check ⟨6, "fused.end", none⟩ (.fused 6 (fold30 r 6))) := (levels 6).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6) ++
      [(.check ⟨6, "fused.end", none⟩ (.fused 6 (fold30 r 6)), fusedIndex pub.layout 6)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at_]
    exact fused
  obtain ⟨i, a, e, shape⟩ := (levels 6).shape
  have folded : foldRunIn pub (fused30 pub proof messages 6) 6 (fold30 r 6) =
      some ((recordedIn (fused30 pub proof messages 6) ⟨6, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages 6) ⟨6, "witness_evaluation", none⟩) :=
    foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ 6 (fold30 r 6) shape stepped
  rw [folded] at runs
  obtain ⟨x, tensorRuns⟩ := tensor30_runs E erased aligned frame
    (lateChecked30_of member).2.2.2.2.2.2.2.2 tensored 0
  rw [pathAt30_tensor E member layout scripted (ℓ := 6) (by decide) fused]
  exact Extract.follows_of_runs (Game.runs_bind runs tensorRuns) n

/-- Level 6 of `tower30` on a transcript whose answers of the stages before `k ≥ 493` are
`reply30` on the replay, with no stop before `limitAt k`: it shows the fold challenges
`challengeTrace` of the replay and is `Same (k - 493)` as `pathAt30` of level 6 on its last
state, when its checks follow this path before its draw `k - 492` and each message of this path
after its draw `j ≤ k - 493` is the message of `Extract.Page.read` at its index in the wire
message `493 + j`. -/
theorem showsUpto30₆
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective₆ : Function.Injective block₆) (long : 587 ≤ point.rest.length) {k : ℕ}
    (early : 493 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (follows : Extract.Follows ((sixth).check (point.wire 492)
      (challengeTrace pub proof messages 6 Key30.level₆) 0) (pathEnd 6) (k - 493))
    (sent : ∀ j ≤ k - 493, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 6) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (493 + j)) i = m) :
    Tier.ShowsUpto (sixth) (challengeTrace pub proof messages 6 Key30.level₆) (pathEnd 6) 0
      point (k - 493) := by
  obtain ⟨-, -, -, -, -, ⟨start, costs, finish, -⟩⟩ := numbers30 o shared
  obtain ⟨reply, found, decoded⟩ := reads30_fold₆ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₆ (answered 492 (by omega))
    (ranTo_mono pub proof messages (by omega) ran)
  have blocked : o.block₆ = block₆ := by
    subst tower
    rfl
  refine Tier.showsUpto_of_follows (point := point) (path := pathEnd 6) (n := k - 493)
    (by rw [finish]; omega)
    (by rw [costs, countDraws_pathAt30 E pub member]; decide) (by rw [start]; exact found)
    (fun i => ?_) (by rw [start]; exact follows) (fun j below C c at_ answer found' => ?_)
    (fun j le i M m at_ nonempty => ?_)
  · show CodeSlot.kept64 (reply (some (o.block₆ i))) =
      some (challengeTrace pub proof messages 6 Key30.level₆ i)
    rw [blocked]
    exact decoded i
  · rw [start] at found'
    exact samples30 member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      slots inside 6 answered ran j below C c at_ answer found'
  · rw [start]
    exact sent j le i M m at_ nonempty

/-- `showsUpto30₆` with `follows30₆` in place of the free `follows`, from the stage 586: the run
with no stop before `limitAt k` has no stop up to and with the `tensor.end` of the claim of
level 6, and the claim of level 6 of the wire message 492 is the claim of level 6 of the
replay. -/
theorem showsUpto30₆_late
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord)
    (injective₆ : Function.Injective block₆) (long : 587 ≤ point.rest.length) {k : ℕ}
    (late : 586 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 6).setupCount).isSome)
    (claimed : (point.wire 492).data.claim₆ =
      traceClaimIn (fused30 pub proof messages 6) 5 Key30.level₆ Key30.quarters.2.2.1)
    (sent : ∀ j ≤ k - 493, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathEnd 6) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (493 + j)) i = m) :
    Tier.ShowsUpto (sixth) (challengeTrace pub proof messages 6 Key30.level₆) (pathEnd 6) 0
      point (k - 493) :=
  showsUpto30₆ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    o shared tower slots injective₆ long (by omega) inside answered ran
    (follows30₆ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
      shared tower aligned expanded claimed
      (through_of_work member layout scripted (by decide) late
        (lateChecked30_of member).2.2.2.2.1 ran)
      (k - 493)) sent

end Levels

end NightstreamFPrime.Spec.Compression.Akita.Replay
