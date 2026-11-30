import NightstreamFPrime.Spec.Compression.Akita.Replay.LevelPack
import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestFirstStop

/-! The checks of a fold at a reject of the last check of its range proof (Akita, ePrint
2026/1983, revision of 2026-11-23, Figure 6 and Section 7; `foldCheck` of `FoldCheck.lean`,
`offloadCheck` of `Extract/Offload.lean`; `rangeRun_runs` of `Replay/Range.lean`).

- `offloadCheck_range_none`, `foldCheck_range_none`: when the range proof of the values of the
  code has no result (`rangeRun = none`), the checks of an offloaded fold and of a fold end in
  `none` on the path of the three draws `α`, `τ_0`, `τ_1` and the path of the range proof. Only
  the counts of the range proof are needed: the values after the range proof are not read.
- `afterDraws_eqCodePath`, `segments_leafPath`: the messages after the last draw of the leaf
  stage of a range proof after three draws are its value `s_claim`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (afterDraws leading segments)

section Paths

variable {K : Type} [Field K] (φ : Ext → K)

/-- The path of an equality sum-check followed by `second`, after its draws, is `second`. -/
theorem afterDraws_eqCodePath (D : ℕ) :
    ∀ (rounds : List (List Ext × Ext)) (second : List Move),
      afterDraws (eqCodePath φ D rounds ++ second) rounds.length = second
  | [], second => by
      show afterDraws second 0 = second
      cases second <;> rfl
  | (message, r) :: rounds, second => by
      show afterDraws (Move.recv (listFn D (message.map φ)) :: Move.draw (φ r) ::
        (eqCodePath φ D rounds ++ second)) (rounds.length + 1) = second
      exact afterDraws_eqCodePath D rounds second

/-- After three draws and the rounds of the leaf stage, the messages of the path are the value
`s_claim` of the leaf stage. -/
theorem segments_leafPath {A B C : Type} (a : A) (b : B) (c : C) (leaf : ℕ)
    (rounds : List (List Ext × Ext)) (image : Ext) :
    segments (Move.draw a :: Move.draw b :: Move.draw c :: leafPath φ leaf rounds image)
      (rounds.length + 3) = [Move.recv (φ image)] := by
  unfold segments
  show leading (afterDraws (leafPath φ leaf rounds image) rounds.length) = _
  unfold leafPath
  rw [afterDraws_eqCodePath]
  rfl

end Paths

section Runs

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

/-- When the range proof of the values of the code has no result, the checks `offloadCheck` of an
offloaded fold end in `none` on the path of the draws `α`, `τ_0`, `τ_1` and of the range proof.
The counts of the range proof are the hypotheses of `rangeRun_runs`. -/
theorem offloadCheck_range_none (R : Reduction E) (b : ℕ) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (w : Table) (ν : ℕ) (flat : Table)
    (scan : SetupScan R ν flat) {vars batch low : ℕ} (varsEq : R.vars = vars)
    (batchEq : R.batch = batch) (lowEq : R.low = low) (alpha : Ext) (tau0 tau1 : List Ext)
    (stages : List Product) (leaf : List (List Ext × Ext)) (image : Ext)
    (length : tau0.length = vars) (arities : stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ stages, S.rounds.length = vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (count : leaf.length = vars) (lengths : ∀ x ∈ leaf, x.1.length = rangeLeaf b)
    (ran : rangeRun b stages leaf image (tau0.rotate (tau0.length - low)) = none) :
    (offloadCheck R b support bin w ν flat scan).Runs
      (Move.draw (alpha.into : E) :: Move.draw (listFn vars (tau0.map Ext.into) : Fin vars → E) ::
        Move.draw (listFn batch (tau1.map Ext.into) : Fin batch → E) ::
          treePath (Ext.into (E := E))
            (fun _ _ _ _ => leafPath (Ext.into (E := E)) (rangeLeaf b) leaf image) stages 1
            (fun _ => Ext.one) (tau0.rotate (tau0.length - low)) Ext.zero) none := by
  subst varsEq batchEq lowEq
  have long : (tau0.rotate (tau0.length - R.low)).length = R.vars := by
    rw [List.length_rotate, length]
  have range := rangeRun_runs (degree2_extHom (E := E)) (fun a b => same_degree2 (E := E) a b) b
    R.vars support w stages leaf image _ arities long shaped count lengths
  rw [ran, Option.map_none] at range
  unfold offloadCheck
  refine runs_draw (runs_draw (runs_draw ?_))
  rw [rangePoint_listFn R.low Ext.into length]
  rw [← List.append_nil (treePath (Ext.into (E := E))
    (fun _ _ _ _ => leafPath (Ext.into (E := E)) (rangeLeaf b) leaf image) stages 1
    (fun _ => Ext.one) (tau0.rotate (tau0.length - R.low)) Ext.zero)]
  exact runs_bind range rfl

/-- When the range proof of the values of the code has no result, the checks `foldCheck` of a
fold end in `none` on the path of the draws `α`, `τ_0`, `τ_1` and of the range proof. -/
theorem foldCheck_range_none (R : Reduction E) (b : ℕ) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (w : Table) {vars batch low : ℕ}
    (varsEq : R.vars = vars) (batchEq : R.batch = batch) (lowEq : R.low = low) (alpha : Ext)
    (tau0 tau1 : List Ext) (stages : List Product) (leaf : List (List Ext × Ext)) (image : Ext)
    (length : tau0.length = vars) (arities : stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ stages, S.rounds.length = vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (count : leaf.length = vars) (lengths : ∀ x ∈ leaf, x.1.length = rangeLeaf b)
    (ran : rangeRun b stages leaf image (tau0.rotate (tau0.length - low)) = none) :
    (foldCheck R b support bin w).Runs
      (Move.draw (alpha.into : E) :: Move.draw (listFn vars (tau0.map Ext.into) : Fin vars → E) ::
        Move.draw (listFn batch (tau1.map Ext.into) : Fin batch → E) ::
          treePath (Ext.into (E := E))
            (fun _ _ _ _ => leafPath (Ext.into (E := E)) (rangeLeaf b) leaf image) stages 1
            (fun _ => Ext.one) (tau0.rotate (tau0.length - low)) Ext.zero) none := by
  subst varsEq batchEq lowEq
  have long : (tau0.rotate (tau0.length - R.low)).length = R.vars := by
    rw [List.length_rotate, length]
  have range := rangeRun_runs (degree2_extHom (E := E)) (fun a b => same_degree2 (E := E) a b) b
    R.vars support w stages leaf image _ arities long shaped count lengths
  rw [ran, Option.map_none] at range
  unfold foldCheck
  refine runs_draw (runs_draw (runs_draw ?_))
  rw [rangePoint_listFn R.low Ext.into length]
  rw [← List.append_nil (treePath (Ext.into (E := E))
    (fun _ _ _ _ => leafPath (Ext.into (E := E)) (rangeLeaf b) leaf image) stages 1
    (fun _ => Ext.one) (tau0.rotate (tau0.length - R.low)) Ext.zero)]
  exact runs_bind range rfl

end Runs

end NightstreamFPrime.Spec.Compression.Akita.Replay
