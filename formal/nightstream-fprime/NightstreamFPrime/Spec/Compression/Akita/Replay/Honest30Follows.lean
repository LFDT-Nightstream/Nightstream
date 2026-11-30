import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Path
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Root

/-! The checks of the root fold and of level 1 of a row of `key30.aks` follow the path `pathAt30`
of the code after a run with no stop up to the `fused.end` of the level (Akita revision
`d50f700`, `verify_fold` of `fold/mod.rs` and `verify_stage3` of `stages/stage3.rs`; ePrint
2026/1983, revision of 2026-11-23, Figure 4, Section 9 with (134) to (136) and Section 10.3).

- `held_after`, `rounds_after`: the forms of `held_on` and `rounds_on` that keep the values of the
  keys after a later stop: they need no run condition after the `fused.end` of the level.
- `pathAt30_root`, `pathAt30_low`: when the run has no stop up to and with the `fused.end` of the
  root (276), or of the level 1 or 2, the path `pathAt30` of the level on its last state is the
  path of the fold of the code on the state before the `fused.end`.
- `fusedBefore30`, `fused30_works`: the `fused.end` of the root and of level 1 are before the
  works of the stages 86 and 166. `fusedTo_of_work`: a run with no stop before `limitAt k` for a
  stage `k` after such a work has no stop up to and with the `fused.end`.
- `follows30₀`, `follows30₁`: then the checks of the level in `tower30` for the claim of the wire
  message of its fold stage and the fold challenges of the replay run on this path, so they
  follow it before each draw.
- `showsUpto30₀_fused`, `showsUpto30₁`, `showsUpto30₁_fused`: the prefix form `Tier.ShowsUpto`
  of the root and of level 1 with `follows30₀`, `follows30₁` in place of the free `follows`.
  `showsUpto30₀_late`, `showsUpto30₁_late`: for `86 ≤ k` (root) and `166 ≤ k` (level 1), a run
  with no stop before `limitAt k` gives the condition on the `fused.end`.

The code checks the end of the fused sum-check of the root only at 276, after the reads of
Stage 3 (202 to 274), while the game of the root checks it before the first challenge of Stage 3.
So for `63 ≤ k ≤ 85` a run with no stop before `limitAt k` does not give `follows`: the condition
on the `fused.end` is a separate hypothesis there. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

section Held

variable {L : Layout} {pub : Public} {proof : ByteArray} {messages : Array Message}
  {ops : Array Op}

/-- The keys of `heldOn L c c' K` have the same recorded values, field message and integer before
`c` and before `c'`, also after a stop. -/
theorem held_after (erased : ops.toList.map Op.erase = skeleton L) {c c' : ℕ} {K : List Key}
    (shaped : heldOn L c c' K = true) :
    ∀ k ∈ K, recordedIn (stateBefore pub proof messages ops c') k =
        recordedIn (stateBefore pub proof messages ops c) k ∧
      (stateBefore pub proof messages ops c').fields.get? k =
        (stateBefore pub proof messages ops c).fields.get? k ∧
      (stateBefore pub proof messages ops c').integers.get? k =
        (stateBefore pub proof messages ops c).integers.get? k := by
  unfold heldOn at shaped
  obtain ⟨le, free⟩ := Bool.and_eq_true_iff.mp shaped
  intro k inside
  obtain ⟨recorded, fields, integers, -⟩ := stateBefore_held pub proof messages ops
    (of_decide_eq_true le) (frees_writes (joined_frees erased _ _ _ _ free) inside)
  exact ⟨recorded, fields, integers⟩

/-- A sum-check with the check `roundsOn`: its rounds before `c` are `roundsFrom` on the state
before `last`, on a run with no stop before `c`, also after a later stop. -/
theorem rounds_after (erased : ops.toList.map Op.erase = skeleton L) {key : Key} {n c last : ℕ}
    (checked : roundsOn L key n c last = true)
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ()) :
    roundsIn (stateBefore pub proof messages ops c) key =
      roundsFrom (stateBefore pub proof messages ops last) key n := by
  unfold roundsOn at checked
  obtain ⟨checked, count⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨checked, held⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨checked, noEnd⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨checked, -⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨found, lt⟩ := Bool.and_eq_true_iff.mp checked
  have lt := of_decide_eq_true lt
  have count := beq_iff_eq.mp count
  obtain ⟨op, op', isEnd, at_, same⟩ := erased_at erased found
  obtain ⟨before, rfl⟩ := isEndOf_sound isEnd
  rw [Op.erase_ended same] at at_
  have okE := (stateBefore_le pub proof messages ops (Nat.le_of_lt lt) ok).1
  rw [rounds_of_end pub proof messages ops lt at_ ok
    (frees_ends (joined_frees_take erased _ _ _ noEnd) List.mem_cons_self)]
  have size := size_drawnCount pub proof messages _ _ (channelStart pub)
    (joined_drawnCount erased _ _ count) okE
  have sized : (recordedIn (stateBefore pub proof messages ops (endOn L key n))
      ⟨key.level, key.site ++ ".point", none⟩).size = n := by
    simpa [stateBefore, channelStart_fresh] using size
  have kept := held_after (pub := pub) (proof := proof) (messages := messages) erased held
  unfold endRoundsIn roundsFrom
  rw [(kept _ List.mem_cons_self).1,
    zip_range_getD _ _ Ext.zero (by rw [Array.length_toList]; exact sized)]
  refine List.map_congr_left fun r member => ?_
  rw [(kept _ (List.mem_cons_of_mem _ (List.mem_map_of_mem member))).1]

end Held

section Path

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {proof : ByteArray} {messages : Array Message}

/-- After a run with no stop up to and with the `fused.end` of the root, `pathAt30` of the root on
the state before `last30 r 0` is the path of the offloaded fold of the code on the state before
the `fused.end`, also after a later stop. -/
theorem pathAt30_root (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (fused : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0 + 1)) (channelStart pub)).1 = .ok ()) :
    pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r 0)) r 0 =
      offloadPathIn E pub (fused30 pub proof messages 0) 0 (fold30 r 0) (setup30 r pub 0)
        (fold30 r 0).vars (fold30 r 0).batch := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have levels := levels30_of member layout scripted
  have off : OffloadAt pub.ops 0 (fold30 r 0) (SetupPlan.ofBatch (Key30.root r) (groupOrder 3)
      (fold30 r 0).low 3) Key30.setupVars (fusedIndex pub.layout 0) := by
    rw [layout]
    exact (script30 member (layout ▸ scripted)).2.2.2.1
  have at₀ : pub.ops[fusedIndex pub.layout 0]? =
      some (.check ⟨0, "fused.end", none⟩ (.fused 0 (fold30 r 0))) := (levels 0).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0) ++
      [(.check ⟨0, "fused.end", none⟩ (.fused 0 (fold30 r 0)), fusedIndex pub.layout 0)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at₀]
    exact fused
  have fusedAt : fusedIndex pub.layout 0 = fusedIndex (layout30 r 0 0) 0 := by
    rw [layout, fusedIndex30]
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex (layout30 r 0 0) 0)) (channelStart pub)).1 =
        .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 0) _ fused
    rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
    rwa [← fusedAt]
  have checked : (heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) 0) (last30 r 0)
        (foldKeys 0 (fold30 r 0)) &&
      (foldRounds 0 (fold30 r 0)).all (fun k =>
        roundsOn (layout30 r 0 0) k (fold30 r 0).vars (fusedIndex (layout30 r 0 0) 0)
          (last30 r 0)) &&
      afterChecked30 r 0 (after30 r 0)) = true := finalChecked30_of member 0
  obtain ⟨checked, tail⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨held, rounds⟩ := Bool.and_eq_true_iff.mp checked
  have keys := held_after (pub := pub) (proof := proof) (messages := messages) erased held
  have sums : ∀ k ∈ foldRounds 0 (fold30 r 0),
      roundsIn (stateBefore pub proof messages pub.ops (fusedIndex (layout30 r 0 0) 0)) k =
        roundsFrom (stateBefore pub proof messages pub.ops (last30 r 0)) k (fold30 r 0).vars :=
    fun k inside => rounds_after erased (List.all_eq_true.mp rounds k inside) before
  unfold pathAt30
  cases at_ : after30 r 0 with
  | none =>
      rw [at_] at tail
      have tail : (decide ((0 : Fin 7).val ≠ 0) && decide ((0 : Fin 7).val < 3)) = true := tail
      obtain ⟨positive, -⟩ := Bool.and_eq_true_iff.mp tail
      exact absurd (of_decide_eq_true positive) (by decide)
  | tensor ν =>
      rw [at_] at tail
      have tail : (decide (3 ≤ (0 : Fin 7).val) && decide (ν = tail30 r 0) &&
          roundsOn (layout30 r 0 0) ⟨(0 : Fin 7).val + 1, "tensor.sumcheck", none⟩ ν (last30 r 0)
            (last30 r 0)) = true := tail
      obtain ⟨tail, -⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨late, -⟩ := Bool.and_eq_true_iff.mp tail
      exact absurd (of_decide_eq_true late) (by decide)
  | stage3 n =>
      rw [at_] at tail
      have tail : (decide ((0 : Fin 7).val = 0) && !(fold30 r 0).euclidean &&
          heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) 0) (last30 r 0) (claimKeys 0) &&
          roundsOn (layout30 r 0 0) ⟨0, "stage3", none⟩ n (fusedIndex (layout30 r 0 0) 0)
            (last30 r 0)) = true := tail
      obtain ⟨tail, setupRounds⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨tail, sent⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨-, route⟩ := Bool.and_eq_true_iff.mp tail
      have plain : (fold30 r 0).euclidean = false := by
        cases value : (fold30 r 0).euclidean with
        | false => rfl
        | true =>
            rw [value] at route
            cases route
      have claims := held_after (pub := pub) (proof := proof) (messages := messages) erased sent
      have stage3 := rounds_after (pub := pub) (proof := proof) (messages := messages) erased
        setupRounds before
      rw [← fusedAt] at keys sums claims stage3
      obtain ⟨i, a, e, b, t, shape⟩ := off.shape
      have run := offloadRunIn_of_run pub proof messages (channelStart pub)
        (channelStart_fresh pub) (channelStart_empty pub) _ _ _ 0 (fold30 r 0) _ shape stepped
      have passes : (offloadRunIn pub (fused30 pub proof messages 0) 0 (fold30 r 0)
          (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3)).isSome =
          true := by
        have out := run.1
        obtain ⟨o, result⟩ := Option.isSome_iff_exists.mp run.2
        rw [result] at out
        exact Option.isSome_iff_exists.mpr ⟨_, out⟩
      obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
      have here : setup30 r pub 0 = setup := by
        show (pub.setupFor (fold30 r 0).setupCount).getD #[] = setup
        rw [found]
        rfl
      rw [here]
      exact (offloadPathIn_final E pub 0 (fold30 r 0) _ (fold30 r 0).vars
        (fold30 r 0).batch n plain found passes keys
        (fun k inside => (claims k inside).1) sums stage3).symm

/-- After a run with no stop up to and with the `fused.end` of the level `ℓ` (1 or 2), `pathAt30`
of the level on the state before `last30 r ℓ` is the path of the fold of the code on the state
before the `fused.end`, also after a later stop. -/
theorem pathAt30_low (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {ℓ : Fin 7} (positive : ℓ.val ≠ 0)
    (small : ℓ.val < 3)
    (fused : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ + 1)) (channelStart pub)).1 = .ok ()) :
    pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ =
      foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
        (fold30 r ℓ).vars (fold30 r ℓ).batch ++ [] := by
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
  cases at_ : after30 r ℓ with
  | none =>
      exact (foldPathIn_final E pub ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
        (fold30 r ℓ).batch [] passes keys sums).symm
  | tensor ν =>
      rw [at_] at tail
      have tail : (decide (3 ≤ ℓ.val) && decide (ν = tail30 r ℓ) &&
          roundsOn (layout30 r 0 0) ⟨ℓ.val + 1, "tensor.sumcheck", none⟩ ν (last30 r ℓ)
            (last30 r ℓ)) = true := tail
      obtain ⟨tail, -⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨late, -⟩ := Bool.and_eq_true_iff.mp tail
      exact absurd (of_decide_eq_true late) (by omega)
  | stage3 n =>
      rw [at_] at tail
      have tail : (decide (ℓ.val = 0) && !(fold30 r ℓ).euclidean &&
          heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ) (claimKeys ℓ) &&
          roundsOn (layout30 r 0 0) ⟨ℓ, "stage3", none⟩ n (fusedIndex (layout30 r 0 0) ℓ)
            (last30 r ℓ)) = true := tail
      obtain ⟨tail, -⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨tail, -⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨zero, -⟩ := Bool.and_eq_true_iff.mp tail
      exact absurd (of_decide_eq_true zero) positive

end Path

/-- The `fused.end` of the root and of level 1 of each row of `key30.aks` are before the works of
the stages 86 and 166. -/
def fusedBefore30 (r : Key30.Row) : Prop :=
  fusedIndex (layout30 r 0 0) 0 < (stageTable30 r).work 86 ∧
    fusedIndex (layout30 r 0 0) 1 < (stageTable30 r).work 166

instance (r : Key30.Row) : Decidable (fusedBefore30 r) := by
  unfold fusedBefore30
  infer_instance

theorem fusedBefore30_w26 : fusedBefore30 Key30.w26 := by decide +kernel

theorem fusedBefore30_w27 : fusedBefore30 Key30.w27 := by decide +kernel

theorem fused30_works {r : Key30.Row} (member : r ∈ Key30.rows) : fusedBefore30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact fusedBefore30_w26
  · exact fusedBefore30_w27

section Root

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

local notation "tower" =>
  tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

local notation "zeroth" =>
  Extract.offBatch (Key30.Tower.β tower) (Key30.Tower.key tower) (Key30.Tower.openKey tower)
    (Key30.Tower.claim tower) Key30.rootVars (And.left (Key30.root_sized r member)) 8
    Key30.quotientDigits₀ (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) (Key30.Tower.block tower)
    (Key30.rootDecode E r) Extract.Page.read Key30.mass (0 + 1) Key30.setupVars
    (Key30.Tower.flat tower) (Key30.Tower.scan (tower30_shared member pub))

local notation "pathEnd" =>
  pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r 0)) r 0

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

local notation "pathEnd₁" =>
  pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r 1)) r 1

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k))
    (channelStart pub)) = Except.ok ()

local notation "fusedTo" ℓ =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ + 1))
    (channelStart pub)) = Except.ok ()

include member layout scripted

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of the root fold of `tower30` for the claim of the wire message 1 and the fold
challenges `challenge30₀` of the replay follow the path `pathAt30` of the root on its last state
before each draw, when the claim of the wire message 1 is the root claim of the replay and the run
has no stop up to and with the `fused.end` of the root: they run on this path (the game of
`key30_root_before` with the link `key30_rootLink_before` and the casts `root30_cast` and
`scan30_game`). `points`, `values`: the shape of the public statement. `expanded`: the setup
prefix of the root fold exists. -/
theorem follows30₀ (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (claimed : (point.wire 1).data.claim = rootClaimIn30 r pub (fused30 pub proof messages 0))
    (fused : fusedTo 0) (n : ℕ) :
    Extract.Follows ((zeroth).check (point.wire 1) (challenge30₀ r pub proof messages) 0) pathEnd
      n := by
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 0) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨at0, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at0
  have frame : RootFrame pub.ops (fusedIndex pub.layout 0) := by
    rw [at0]
    exact frames.root
  have off : OffloadAt pub.ops 0 (fold30 r 0) (SetupPlan.ofBatch (Key30.root r) (groupOrder 3)
      (fold30 r 0).low 3) Key30.setupVars (fusedIndex pub.layout 0) := by
    rw [layout]
    exact (script30 member (layout ▸ scripted)).2.2.2.1
  have levels := levels30_of member layout scripted
  have game₀ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0) = true := (levels 0).game
  have drawn₀ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0).groups = true := (levels 0).drawn
  have found : pub.setupFor (fold30 r 0).setupCount = some (setup30 r pub 0) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have rooted := (key30_rootLink_before (E := E) pub proof member before
    (layout30_fold r zMax rice 0) frame.weights (fun g => 3 + g.val) frame.pointAt
    frame.pointFresh frame.pointAfter frame.pointKept frame.openingsAt frame.openingsFresh
    frame.openingsAfter frame.openingsKept points values (setup30 r pub 0)).2
  have runs := key30_root_before (E := E) r member pub proof aligned (layout30_fold r zMax rice 0)
    game₀ off.setup drawn₀ before rfl found (fun _ => basis E) (fun _ t => basis_apply t)
    (fun g i => challenge30₀ r pub proof messages ⟨g, i⟩) (fun k i => by
      simp only [challenge30₀, Equiv.symm_apply_apply]) 0
    (Shape.pad (Batch.shape (Key30.level₁ r) 0) (flat30 pub))
  have same := root30_over r pub (rootClaimIn30 (E := E) r pub (fused30 pub proof messages 0))
    rooted
  rw [← claimed] at same
  have game := scan30_game (tower) (tower30_shared member pub) (point.wire 1)
    (fun g i => challenge30₀ r pub proof messages ⟨g, i⟩)
    ((Key30.root r).gaps Key30.quotientDigits₀).support (Key30.root r).compressed 0 same
  have casted := root30_cast member (key30Root_fields member (layout30_fold r zMax rice 0)).1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.2.1 runs
  rw [pathAt30_root E member layout scripted expanded fused]
  exact Extract.follows_of_runs (runs_of_eq game casted) n

/-- The root fold of `tower30` on a transcript whose answers of the stages before `k ≥ 2` are
`reply30` on the replay, with no stop before `limitAt k` and up to and with the `fused.end` of the
root, and whose wire message 1 has the root claim of the replay: it shows the fold challenges
`challenge30₀` of the replay and is `Same (k - 2)` as `pathAt30` of the root on its last state,
when each message of this path after its draw `j ≤ k - 2` is the message of `Extract.Page.read` at
its index in the wire message `2 + j`. -/
theorem showsUpto30₀_fused (slots : 28 ≤ Fintype.card Coord) (injective : Function.Injective block)
    (long : 587 ≤ point.rest.length) {k : ℕ} (early : 2 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (claimed : (point.wire 1).data.claim = rootClaimIn30 r pub (fused30 pub proof messages 0))
    (fused : fusedTo 0)
    (sent : ∀ j ≤ k - 2, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments pathEnd j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (2 + j)) i = m) :
    Tier.ShowsUpto (zeroth) (challenge30₀ r pub proof messages) pathEnd 0 point (k - 2) :=
  showsUpto30₀ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL slots
    injective long early inside answered ran
    (follows30₀ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      aligned points values expanded claimed fused (k - 2)) sent

/-- From the stage `k₀` after the `fused.end` of the level `ℓ`, a run with no stop before
`limitAt k` has no stop up to and with this `fused.end`. -/
theorem fusedTo_of_work {ℓ k₀ k : ℕ} (inside : k₀ < 587) (late : k₀ ≤ k)
    (before : fusedIndex (layout30 r 0 0) ℓ < (stageTable30 r).work k₀) (ran : ranTo k) :
    fusedTo ℓ := by
  have erased := erased30 layout scripted
  have lower := limitAt30_lower member erased (k := k₀) inside
  have mono := limitAt_mono pub.ops.toList late
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have le : fusedIndex pub.layout ℓ + 1 ≤ limitAt pub.ops.toList k := by omega
  have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout ℓ + 1) _ ran
  rwa [List.take_take, Nat.min_eq_left le] at cut

/-- `showsUpto30₀_fused` from the stage 86: the run with no stop before `limitAt k` gives the
condition on the `fused.end` of the root. -/
theorem showsUpto30₀_late (slots : 28 ≤ Fintype.card Coord) (injective : Function.Injective block)
    (long : 587 ≤ point.rest.length) {k : ℕ} (late : 86 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (claimed : (point.wire 1).data.claim = rootClaimIn30 r pub (fused30 pub proof messages 0))
    (sent : ∀ j ≤ k - 2, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments pathEnd j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (2 + j)) i = m) :
    Tier.ShowsUpto (zeroth) (challenge30₀ r pub proof messages) pathEnd 0 point (k - 2) :=
  showsUpto30₀_fused member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
    blockL slots injective long (by omega) inside answered ran aligned points values expanded
    claimed (fusedTo_of_work member layout scripted (by decide) late (fused30_works member).1 ran)
    sent

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of level 1 of `tower30` for the claim of level 1 of the wire message 87 and the
fold challenges `challenge30₁` of the replay follow the path `pathAt30` of level 1 on its last
state before each draw, when this claim is the claim of level 1 of the replay and the run has no
stop up to and with the `fused.end` of level 1: they run on this path (the game of
`key30_level1_before` with the link `key30_offLink_before` and the cast `batch_cast`).
`expanded`: the setup prefix of level 1 exists. -/
theorem follows30₁ (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 1).setupCount).isSome)
    (claimed : (point.wire 87).data.claim₁ =
      offClaimIn r pub (fused30 pub proof messages 0) (fused30 pub proof messages 1))
    (fused : fusedTo 1) (n : ℕ) :
    Extract.Follows ((first).check (point.wire 87) (challenge30₁ r pub proof messages) 0) pathEnd₁
      n := by
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 1) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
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
    rw [claimed]
    exact rooted
  rw [rooted', batch_cast (β := fun _ => basis E) vars batched (Key30.level₁_sized r member).1
    (Key30.level₁_sized r member).2.1 (Key30.level₁_sized r member).2.2.1] at runs
  rw [pathAt30_low E member layout scripted (ℓ := 1) (by decide) (by decide) fused,
    List.append_nil]
  exact Extract.follows_of_runs runs n

/-- Level 1 of `tower30` on a transcript whose answers of the stages before `k ≥ 88` are `reply30`
on the replay, with no stop before `limitAt k`: it shows the fold challenges `challenge30₁` of
the replay and is `Same (k - 88)` as `pathAt30` of level 1 on its last state, when its checks
follow this path before its draw `k - 87` and each message of this path after its draw
`j ≤ k - 88` is the message of `Extract.Page.read` at its index in the wire message `88 + j`. -/
theorem showsUpto30₁ (slots : 28 ≤ Fintype.card Coord)
    (injective₁ : Function.Injective block₁) (long : 587 ≤ point.rest.length) {k : ℕ}
    (early : 88 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (follows : Extract.Follows ((first).check (point.wire 87) (challenge30₁ r pub proof messages)
      0) pathEnd₁ (k - 88))
    (sent : ∀ j ≤ k - 88, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments pathEnd₁ j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (88 + j)) i = m) :
    Tier.ShowsUpto (first) (challenge30₁ r pub proof messages) pathEnd₁ 0 point (k - 88) := by
  obtain ⟨⟨start, costs, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  obtain ⟨reply, found, decoded⟩ := reads30_fold₁ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₁ (answered 87 (by omega))
    (ranTo_mono pub proof messages (by omega) ran)
  refine Tier.showsUpto_of_follows (point := point) (path := pathEnd₁) (n := k - 88)
    (by rw [finish]; omega)
    (by rw [costs, countDraws_pathAt30 E pub member]; decide) (by rw [start]; exact found)
    decoded (by rw [start]; exact follows) (fun j below C c at_ answer found' => ?_)
    (fun j le i M m at_ nonempty => ?_)
  · rw [start] at found'
    exact samples30 member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      slots inside 1 answered ran j below C c at_ answer found'
  · rw [start]
    exact sent j le i M m at_ nonempty

/-- `showsUpto30₁` with `follows30₁` in place of the free `follows`: the run has no stop up to and
with the `fused.end` of level 1, and the claim of level 1 of the wire message 87 is the claim of
level 1 of the replay. -/
theorem showsUpto30₁_fused (slots : 28 ≤ Fintype.card Coord)
    (injective₁ : Function.Injective block₁) (long : 587 ≤ point.rest.length) {k : ℕ}
    (early : 88 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 1).setupCount).isSome)
    (claimed : (point.wire 87).data.claim₁ =
      offClaimIn r pub (fused30 pub proof messages 0) (fused30 pub proof messages 1))
    (fused : fusedTo 1)
    (sent : ∀ j ≤ k - 88, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments pathEnd₁ j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (88 + j)) i = m) :
    Tier.ShowsUpto (first) (challenge30₁ r pub proof messages) pathEnd₁ 0 point (k - 88) :=
  showsUpto30₁ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL slots
    injective₁ long early inside answered ran
    (follows30₁ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      aligned expanded claimed fused (k - 88)) sent

/-- `showsUpto30₁_fused` from the stage 166: the run with no stop before `limitAt k` gives the
condition on the `fused.end` of level 1. -/
theorem showsUpto30₁_late (slots : 28 ≤ Fintype.card Coord)
    (injective₁ : Function.Injective block₁) (long : 587 ≤ point.rest.length) {k : ℕ}
    (late : 166 ≤ k) (inside : k ≤ 587)
    (answered : ∀ j < k, point.reply j = some (replyAt j)) (ran : ranTo k)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 1).setupCount).isSome)
    (claimed : (point.wire 87).data.claim₁ =
      offClaimIn r pub (fused30 pub proof messages 0) (fused30 pub proof messages 1))
    (sent : ∀ j ≤ k - 88, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments pathEnd₁ j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (point.wire (88 + j)) i = m) :
    Tier.ShowsUpto (first) (challenge30₁ r pub proof messages) pathEnd₁ 0 point (k - 88) :=
  showsUpto30₁_fused member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
    blockL slots injective₁ long (by omega) inside answered ran aligned expanded claimed
    (fusedTo_of_work member layout scripted (by decide) late (fused30_works member).2 ran) sent

end Root

end NightstreamFPrime.Spec.Compression.Akita.Replay
