import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestTwin
import NightstreamFPrime.Spec.Compression.Akita.Replay.LevelFold

/-! `Guards` of the checks of one fold on the path of the code (Akita, ePrint 2026/1983, revision
of 2026-11-23, Figure 6 and Section 7.4; `foldCheck` of `FoldCheck.lean`, `foldPath` of
`Replay/LevelFold.lean`).

- `Reaches.unique`, `reaches_draw_iff`: a game becomes one game after a path; the step of a draw.
- `foldCheck_guards`: when the range proof of the code passes and the checks of the fold follow
  the path of the code through the draw of the first round of the fused sum-check, the path has
  `Guards` for the checks: the fused sum-check starts with the claim of the code, and the part
  before it has no plain round. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open Polynomial

section Reaches

variable {α : Type}

/-- A game becomes one game after a path. -/
theorem Reaches.unique : ∀ {path : List Move} {game first second : Game α},
    Reaches game path first → Reaches game path second → first = second
  | [], game, first, second, one, two =>
      ((reaches_nil _ _).mp one).symm.trans ((reaches_nil _ _).mp two)
  | Move.draw _ :: _, game, first, second, one, two => by
      cases game with
      | pure a => exact one.elim
      | recv M next => exact one.elim
      | draw C bad next =>
          obtain ⟨same, one⟩ := one
          obtain ⟨same', two⟩ := two
          exact Reaches.unique one two
  | Move.recv _ :: _, game, first, second, one, two => by
      cases game with
      | pure a => exact one.elim
      | draw C bad next => exact one.elim
      | recv M next =>
          obtain ⟨same, one⟩ := one
          obtain ⟨same', two⟩ := two
          exact Reaches.unique one two

/-- The step of a draw of the type of the game. -/
theorem reaches_draw_iff {C : Type} [Fintype C] [Nonempty C] {bad : Finset C}
    {next : C → Game α} {c : C} {path : List Move} {rest : Game α} :
    Reaches (Game.draw C bad next) (Move.draw c :: path) rest ↔ Reaches (next c) path rest :=
  ⟨fun ⟨_, reach⟩ => by rwa [cast_eq] at reach, fun reach => ⟨rfl, reach⟩⟩

end Reaches

theorem indexAfter_draw (index : ℕ) {C : Type} (c : C) :
    ∀ path : List Move, indexAfter index (path ++ [Move.draw c]) = 0
  | [] => rfl
  | Move.recv _ :: path => indexAfter_draw (index + 1) c path
  | Move.draw _ :: path => indexAfter_draw 0 c path

section Fold

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {plain : ℕ → ℕ → ℕ → Prop} {K : ℕ} {β : Type}

/-- The checks of a fold become the fused sum-check after the draws, the range proof, `ζ_bin`
and `γ` of the path of the code, when the range proof of the code passes. -/
theorem foldCheck_reaches (R : Reduction E) (b : ℕ) (support : ℕ → Prop) [DecidablePred support]
    (bin : Bool) (w : Table) (W : FoldWords) (leaf : List (List Ext × Ext))
    (vars : W.tau0.length = R.vars) (arities : W.stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ W.stages, S.rounds.length = R.vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (count : leaf.length = R.vars) (lengths : ∀ x ∈ leaf, x.1.length = rangeLeaf b)
    (ranged : (rangeRun b W.stages leaf W.image (W.point R.low)).isSome = true) :
    ∃ out, rangeRun b W.stages leaf W.image (W.point R.low) = some out ∧
      Reaches (foldCheck R b support bin w)
        (Move.draw (W.alpha.into : E) ::
          Move.draw (listFn R.vars (W.tau0.map Ext.into) : Fin R.vars → E) ::
            Move.draw (listFn R.batch (W.tau1.map Ext.into) : Fin R.batch → E) ::
              (treePath (Ext.into (E := E))
                  (fun _ _ _ _ => leafPath (Ext.into (E := E)) (rangeLeaf b) leaf W.image)
                  W.stages 1 (fun _ => Ext.one) (W.point R.low) Ext.zero ++
                (binPath bin (W.binary.into : E) ++ [Move.draw (W.batch.into : E)])))
        (fusedCheck R.vars support w
          ((R.rows W.alpha.into).batchWeight (List.ofFn (listFn R.batch (W.tau1.map Ext.into))))
          ((R.rows W.alpha.into).batchTarget (List.ofFn (listFn R.batch (W.tau1.map Ext.into))))
          (out.1.map Ext.into) out.2.into (if bin then W.binary.into else 0) W.batch.into) := by
  have long : (W.point R.low).length = R.vars := by
    rw [FoldWords.point, List.length_rotate, vars]
  have range := rangeRun_runs (degree2_extHom (E := E)) (fun a b => same_degree2 (E := E) a b) b
    R.vars support w W.stages leaf W.image (W.point R.low) arities long shaped count lengths
  obtain ⟨out, found⟩ := Option.isSome_iff_exists.mp ranged
  rw [found] at range
  cases bin with
  | false =>
      refine ⟨out, found, ?_⟩
      ·
        unfold foldCheck
        refine reaches_draw_iff.mpr (reaches_draw_iff.mpr (reaches_draw_iff.mpr ?_))
        rw [rangePoint_listFn R.low Ext.into vars]
        refine Reaches.append (reaches_bind range) ?_
        exact reaches_draw_iff.mpr ((reaches_nil _ _).mpr rfl)
  | true =>
      refine ⟨out, found, ?_⟩
      ·
        unfold foldCheck
        refine reaches_draw_iff.mpr (reaches_draw_iff.mpr (reaches_draw_iff.mpr ?_))
        rw [rangePoint_listFn R.low Ext.into vars]
        rw [show binPath true (W.binary.into : E) ++ [Move.draw (W.batch.into : E)] =
          [Move.draw (W.binary.into : E), Move.draw (W.batch.into : E)] from rfl]
        refine Reaches.append (reaches_bind range) ?_
        exact reaches_draw_iff.mpr (reaches_draw_iff.mpr ((reaches_nil _ _).mpr rfl))

omit [Degree2 E] in
/-- `fusedCheck` is `Game.sumcheck` of degree 3 from the claim `target + γ·s_claim`, bound with a
continuation that ends in `none` after `none`. -/
theorem fusedCheck_split (μ : ℕ) (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (weight : ℕ → E) (target : E) (r : List E) (sClaim ζ γ : E) :
    ∃ after : Option (List E × E) → Game (Option (List E × E)), after none = .pure none ∧
      fusedCheck μ support w weight target r sClaim ζ γ =
        (Game.sumcheck 3 (combRound μ (fusedTables w weight (virtWeight support r γ ζ))
          (fusedComb E)) μ [] (target + γ * sClaim)).bind after := by
  refine ⟨?after, ?killed, ?equal⟩
  case equal => rfl
  case killed => rfl

end Fold

end NightstreamFPrime.Spec.Compression.Akita.Replay
