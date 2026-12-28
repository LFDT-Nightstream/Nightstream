import tests.Whiteout.CoinRays
import tests.Whiteout.CoinSelected

/-! # From the two rescaled tail formulas to the Q192 movement gates -/

namespace Whiteout.CoinScale
open Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`CoinRays,`CoinWord,`CoinGate,`CoinStage] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinRays `Whiteout.CoinRays
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `fromQ192 (ns ++ `decode) :: s.openDecls }

private def denominator := 1099739136083 * 2^152

private theorem exact_scale : fromQ192 denominator = moveEnvelope := by
  rw [fromQ192,denominator,Nat.cast_mul,Nat.cast_pow,moveEnvelope]
  norm_num

private theorem identity (a b : ℤ → ℝ) (i : ℤ) (α : ℝ) (side : Bool)
    (ha : 0 < Whiteout.Sampler.total a) (hi : 0 < a i) :
    let A := Whiteout.Sampler.total a * α
    let B := Whiteout.Sampler.total b * α
    let X := (if side then Whiteout.Sampler.total b - below b i else below b i) / a i
    let Y := (if side then Whiteout.Sampler.total a - below a i else below a i) / a i
    oriented side (X*A) (Y*B) = moveEnvelope * A * down a b moveEnvelope i ∧
      B = moveEnvelope * A * (down a b moveEnvelope i + stay a b moveEnvelope i) := by
  have hp : 0 < moveEnvelope := by norm_num [moveEnvelope]
  delta oriented stay down ratio
  cases side <;> simp only [ite_true,Bool.false_eq_true,ite_false] <;>
    constructor <;> field_simp <;> ring

variable {X L : Type}

private structure Row (a b : ℤ → ℝ) (i : ℤ) (g : Gates (2^192)) where
  A : Series
  B : Series
  Xtail : Series
  Ytail : Series
  factor : ℝ
  side : Bool
  left : Series.ideal A = Whiteout.Sampler.total a * factor
  right : Series.ideal B = Whiteout.Sampler.total b * factor
  tailB : Series.ideal Xtail =
    (if side then Whiteout.Sampler.total b - below b i else below b i) / a i
  tailA : Series.ideal Ytail =
    (if side then Whiteout.Sampler.total a - below a i else below a i) / a i
  slope : 1 / 2 ≤ moveEnvelope * Series.ideal A
  scale : Gates.scale g = product denominator (total A)
  keep : Gates.keep g = total B
  minus : Gates.minus g = oriented side (product (total Xtail) (total A))
    (product (total Ytail) (total B))

private def Chart (s : Stage X L) (g : X → Gates (2^192)) :=
  ∀ x, Row (s.A (s.source x).1) (s.B (s.source x).1) (s.source x).2 (g x)

private theorem certified {s : Stage X L} {g : X → Gates (2^192)}
    {old new : X → ℝ} (valid : s.Valid old new) (chart : Chart s g)
    (dummy : ∀ x, |fraction (2^192) (Gates.dummy (g x)) - s.dummy| ≤ 1/(2 : ℝ)^161) :
    Accurate s g (1/(2 : ℝ)^161) (1/(2 : ℝ)^161) := by
  have hm : |fromQ192 denominator| ≤ 50 := by rw [exact_scale]; norm_num [moveEnvelope]
  have both (x : X) :
      |(Gates.minus (g x) : ℝ) / Gates.scale (g x) - downAt s x| ≤ 1/(2 : ℝ)^161 ∧
      |(Gates.keep (g x) : ℝ) / Gates.scale (g x) - (downAt s x + stayAt s x)| ≤ 1/(2 : ℝ)^161 := by
    let z := chart x
    let l := (s.source x).1
    let i := (s.source x).2
    have positive : 0 < s.A l i := Real.exp_pos _
    have ids := identity (s.A l) (s.B l) i z.factor z.side (valid.lineMass l).1 positive
    obtain ⟨a,b,c,_⟩ := rates valid x
    have slope : 1/2 ≤ fromQ192 denominator * Series.ideal z.A := exact_scale.symm ▸ z.slope
    have low : downAt s x ≤ 1 := by linarith
    rw [z.minus,z.scale,z.keep]
    refine (comparisons denominator z.Xtail z.A z.Ytail z.B hm slope z.side
      (downAt s x) (downAt s x + stayAt s x) a low (add_nonneg a b) c ?_ ?_).2
    · rw [exact_scale,z.tailB,z.tailA,z.left,z.right,ids.1,max_eq_left]
      · rfl
      have h := z.slope
      rw [z.left] at h
      exact mul_nonneg (le_trans (by norm_num) h) a
    · rw [exact_scale,z.left,z.right]
      exact ids.2
  exact Accurate.mk (fun x => (both x).1) (fun x => (both x).2) dummy

end
end Whiteout.CoinScale
