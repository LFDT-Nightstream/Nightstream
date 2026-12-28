import tests.Whiteout.CoinCoefficients
import tests.Whiteout.CoinVector

/-! # Generating the coupled transport gates for every reachable line -/

namespace Whiteout.CoinRows
open Whiteout.Privacy Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`CoinCoefficients,`CoinLine,`CoinRays,`CoinGate,`CoinScale,`CoinDummy,`CoinBudget,
      `LawTransport,`CoinTransport,`CoinVector] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hide := if m == `CoinLine then [`weight] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hide :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinRays `Whiteout.CoinRays
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `fromQ192 (ns ++ `decode) :: .explicit `seriesSum (ns ++ `total) ::
        .explicit `largeEnough (ns ++ `quarter) :: s.openDecls }

private theorem pos_int {u : ℕ} (h : 1/4 ≤ fromQ192 u) : 0 < u := by
  by_contra! hn
  rw [Nat.eq_zero_of_le_zero hn,fromQ192,Nat.cast_zero,zero_div] at h
  norm_num at h

private theorem scale_pos (a : Series) (h : 1/2 ≤ moveEnvelope * Series.ideal a) :
    0 < product denominator (seriesSum a) := by
  have hm : |fromQ192 denominator| ≤ 50 := by rw [exact_scale]; norm_num [moveEnvelope]
  have c := slope denominator a hm
  rw [exact_scale] at c
  have le := largeEnough h c
  exact pos_int le

variable {X L T : Type}

private def build (s : Stage X L) (x : X)
    (l : Line (s.κ (s.source x).1) (s.τ (s.source x).1) (s.source x).2)
    (mass : 0 < Whiteout.Sampler.total (s.A (s.source x).1) ∧
      0 < Whiteout.Sampler.total (s.B (s.source x).1)) :
    Σ g : Gates (2^192), Row (s.A (s.source x).1) (s.B (s.source x).1) (s.source x).2 g ×
      PLift (Gates.dummy g = dummyCut s.residue) := by
  let r : ℤ := s.residue.val
  have eq : (r:ℝ) = (s.residue.val:ℝ) := Int.cast_natCast _
  have mr : 0 < Whiteout.Sampler.total (weight (s.κ (s.source x).1) (s.τ (s.source x).1) r) := by
    rw [eq]
    exact mass.2
  have mz : 0 < Whiteout.Sampler.total (weight (s.κ (s.source x).1) (s.τ (s.source x).1) ((0:ℤ):ℝ)) := by
    rw [Int.cast_zero]
    exact mass.1
  let A := whole l 0
  let B := whole l r
  let Xtail := half l r (Int.natCast_nonneg _) (by dsimp only [r]; exact_mod_cast s.residue.isLt) mr
  let Ytail := half l 0 le_rfl (by decide) mz
  let side := decide (0 < (Line.n l:ℝ))
  let m := oriented side (product (seriesSum Xtail.val) (seriesSum A.val))
    (product (seriesSum Ytail.val) (seriesSum B.val))
  let g := Gates.mk (product denominator (seriesSum A.val)) m (seriesSum B.val)
    (dummyCut s.residue) (scale_pos A.val A.property.2) (cut_le s.residue)
  refine ⟨g,Row.mk A.val B.val Xtail.val Ytail.val
    (weight (s.κ (s.source x).1) (s.τ (s.source x).1) (Line.peak l) (s.source x).2)⁻¹
    side ?_ ?_ ?_ ?_ A.property.2 rfl rfl rfl,⟨rfl⟩⟩
  · delta Stage.A
    simpa only [Int.cast_zero] using A.property.1
  · delta Stage.B
    simpa only [eq] using B.property.1
  · delta Stage.A Stage.B
    simpa only [side,decide_eq_true_eq,eq] using Xtail.property
  · delta Stage.A
    simpa only [side,decide_eq_true_eq,Int.cast_zero] using Ytail.property

variable {n : T → ℕ} {target : T → X → ℝ} (p : Plan L n target)

private structure Data (p : Plan L n target) where
  place : T → C × Z → Option X
  mass : ∀ t f, Test f → Limited f →
    targetPair (f ∘ place t) = value (Plan.density p t 0) f
  line : ∀ t j, j < n t → ∀ x : X,
    let s := Plan.steps p t j
    LineInputs (s.κ (s.source x).1) (s.τ (s.source x).1) (s.source x).2

private def coins (d : Data p) : Coins p := by
  let row := fun t j (h : j < n t) x => build (Plan.steps p t j) x
    (line (d.line t j h x)) ((Plan.valid p t j h).lineMass _)
  let g := fun t j x => if h : j < n t then (row t j h x).1
    else Gates.mk 1 0 0 0 (by decide) (by decide)
  refine Coins.mk g (fun t => initialPair.map (d.place t)) (fun t => starting _ _ (d.mass t)) ?_ ?_
  · intro t j h x
    dsimp only [g]
    rw [dite_eq_left h]
    exact (row t j h x).2.1
  · intro t j h x
    dsimp only [g]
    rw [dite_eq_left h]
    exact (row t j h x).2.2.down

end
end Whiteout.CoinRows
