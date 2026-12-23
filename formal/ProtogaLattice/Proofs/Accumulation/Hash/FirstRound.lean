import ProtogaLattice.Proofs.Accumulation.Hash.PartialSum
import ProtogaLattice.Proofs.Accumulation.Hash.Step

/-!
# The true rounds of the first sum-check and their degree

Paper: ePrint 2025/753, Construction 6.3, whose prover messages have degree
`1 + max {log n + 1, log M + d}`, and the partial sums `Sum_j` of the proof of Lemma 6.6.

The degree is counted along one coordinate `c` of the point `I`, the others fixed. Every folded
value `F̂(I)`, `ŵ(I)`, `Â(I)`, `B̂(I)` is then of degree at most `1` in `c`, coordinate by
coordinate.

* `PolyFn.affine`, `coord_polyFn`, `eqVal_polyFn`, `eqVal_polyFn_le`, `eqVal_update_polyFn`:
  `eq(a, ·)` along a curve has the sum of the degrees of the curve's coordinates, and degree at
  most `1` along one coordinate.
* `mlFold_apply`, `mlFold_update_polyFn`: a coordinate of a fold is of degree at most `1`.
* `mleVal_polyFn`: `û(α)` with the word and the point of degree at most `1` has degree at most
  `ν + 1`. `bundle_polyFn`: `P̂(β, w)` has degree at most `m + d`, with `d` the system's degree:
  the equations are read along a curve in `(x, w)` jointly, so `d` is the total degree.
  `gVal_polyFn` joins the two.
* `levelSummand_coordPolyFn`, `firstSummand_coordPolyFn`: the first summand is a polynomial
  function of degree at most `firstDegree ν m d` of each coordinate.
* `firstDegree_mono`, `firstRound_natDegree_le`: the bound at any bound `d` on the system's degree.
* `firstRound_truth`, `firstRound_truth_of_le`: `firstRound` gives the true round polynomials of
  the partial sums `firstPartial`, of degree at most `firstDegree ν m d`.
* `firstPartial_nil`, `firstPartial_halves`, `firstPartial_full`: the first partial sum is the sum
  of the summand over the cube; a true round's values at `0` and `1` add to the partial sum before
  it; and after `λ` challenges the partial sum is the summand at the challenge point, which
  `firstSummand_fold` reads as `eq(τ, γ) (ν₀ + ω η)`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK

section Degree

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k ν lam n D : ℕ}

theorem PolyFn.affine (a b : K) {g : K → K} (hg : PolyFn D g) : PolyFn D fun x => a + b * g x := by
  simpa only [max_self] using (PolyFn.const D a).add (hg.const_mul b)

/-- A coordinate of a point, as a function of coordinate `i` of the point. -/
theorem coord_polyFn (I : Fin n → K) (i j : Fin n) :
    PolyFn (if j = i then 1 else 0) fun c => Function.update I i c j := by
  split
  · rename_i h
    subst h
    simpa only [Function.update_self] using PolyFn.id
  · rename_i h
    simpa only [Function.update_of_ne h] using PolyFn.const 0 (I j)

theorem coord_polyFn_one (I : Fin n → K) (i j : Fin n) :
    PolyFn 1 fun c => Function.update I i c j :=
  (coord_polyFn I i j).mono (by split <;> omega)

/-- `eq(a, ·)` along a curve has at most the sum of the degrees of the curve's coordinates. -/
theorem eqVal_polyFn (a : Fin n → K) {A : K → Fin n → K} {d : Fin n → ℕ}
    (hA : ∀ j, PolyFn (d j) fun c => A c j) : PolyFn (∑ j, d j) fun c => eqVal a (A c) := by
  refine PolyFn.prod univ d _ fun j _ => ?_
  have h := (hA j).affine (1 - a j) (2 * a j - 1)
  have he : (fun c => a j * A c j + (1 - a j) * (1 - A c j)) =
      fun c => 1 - a j + (2 * a j - 1) * A c j := funext fun c => by ring
  rw [he]
  exact h

theorem eqVal_polyFn_le (a : Fin n → K) {A : K → Fin n → K}
    (hA : ∀ j, PolyFn 1 fun c => A c j) : PolyFn n fun c => eqVal a (A c) := by
  simpa only [sum_const, card_univ, Fintype.card_fin, smul_eq_mul, mul_one] using
    eqVal_polyFn a hA

/-- `eq(a, I)` is of degree at most `1` in each coordinate of `I`. -/
theorem eqVal_update_polyFn (a I : Fin n → K) (i : Fin n) :
    PolyFn 1 fun c => eqVal a (Function.update I i c) := by
  simpa only [sum_ite_eq', mem_univ, ite_true] using eqVal_polyFn a (coord_polyFn I i)

/-- A coordinate of a fold of words, messages or points. -/
theorem mlFold_apply {ι : Type*} (γ : Fin lam → K) (v : (Fin lam → Bool) → ι → K) (j : ι) :
    mlFold γ v j = ∑ i, eqVal (cube i) γ * v i j := by
  simp only [mlFold, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]

/-- A coordinate of a fold is of degree at most `1` in each coordinate of the fold's point. -/
theorem mlFold_update_polyFn {ι : Type*} (I : Fin lam → K) (i : Fin lam)
    (v : (Fin lam → Bool) → ι → K) (j : ι) :
    PolyFn 1 fun c => mlFold (Function.update I i c) v j := by
  simp only [mlFold_apply]
  exact PolyFn.sum univ _ fun b _ => (eqVal_update_polyFn (cube b) I i).mul_const (v b j)

/-- `û(α)` with the word and the point of degree at most `1` has degree at most `ν + 1`. -/
theorem mleVal_polyFn {f : K → (Fin ν → Bool) → K} {A : K → Fin ν → K}
    (hf : ∀ b, PolyFn 1 fun c => f c b) (hA : ∀ j, PolyFn 1 fun c => A c j) :
    PolyFn (ν + 1) fun c => mleVal (f c) (A c) :=
  PolyFn.sum univ _ fun b _ => (eqVal_polyFn_le (cube b) hA).mul (hf b)

/-- `P̂(β, w)` with `β = (τ, x)` and `w` of degree at most `1` has degree at most `m + d`, with
`d` the system's degree. -/
theorem bundle_polyFn (S : EquationSystem F m κ k) {Bτ : K → Fin m → K} {Bx : K → Fin κ → K}
    {w : K → Fin k → K} (hτ : ∀ j, PolyFn 1 fun c => Bτ c j) (hx : ∀ j, PolyFn 1 fun c => Bx c j)
    (hw : ∀ j, PolyFn 1 fun c => w c j) :
    PolyFn (m + S.degree) fun c => S.bundle (Bτ c) (Bx c) (w c) := by
  refine PolyFn.sum univ _ fun i _ => (eqVal_polyFn_le (cube i) hτ).mul ?_
  have hrow := PolyFn.aeval (K := K) (S.poly i)
    (le_sup (f := fun i => (S.poly i).totalDegree) (mem_univ i))
    (fun s c => Sum.elim (Bx c) (w c) s) (fun s => by cases s <;> [exact hx _; exact hw _])
  exact hrow

/-- Equation (15)'s `Ĝ` with every argument of degree at most `1` has degree at most
`max (ν + 1) (m + d)`. -/
theorem gVal_polyFn (S : EquationSystem F m κ k) (ω : K) {f : K → (Fin ν → Bool) → K}
    {w : K → Fin k → K} {A : K → Fin ν → K} {Bτ : K → Fin m → K} {Bx : K → Fin κ → K}
    (hf : ∀ b, PolyFn 1 fun c => f c b) (hw : ∀ j, PolyFn 1 fun c => w c j)
    (hA : ∀ j, PolyFn 1 fun c => A c j) (hτ : ∀ j, PolyFn 1 fun c => Bτ c j)
    (hx : ∀ j, PolyFn 1 fun c => Bx c j) :
    PolyFn (max (ν + 1) (m + S.degree)) fun c => gVal S ω (f c) (w c) (A c) (Bτ c) (Bx c) :=
  (mleVal_polyFn hf hA).add ((bundle_polyFn S hτ hx hw).const_mul ω)

/-- The first sum-check's summand is a polynomial function of degree at most
`1 + max (ν + 1) (m + d)` of each coordinate of its point. -/
theorem levelSummand_coordPolyFn (S : EquationSystem F m κ k) (ω : K)
    (f : (Fin lam → Bool) → (Fin ν → Bool) → K) (w : (Fin lam → Bool) → Fin k → K)
    (A : (Fin lam → Bool) → Fin ν → K) (Bτ : (Fin lam → Bool) → Fin m → K)
    (Bx : (Fin lam → Bool) → Fin κ → K) (τ : Fin lam → K) :
    CoordPolyFn (firstDegree ν m S.degree) (levelSummand S ω f w A Bτ Bx τ) := fun I i =>
  (eqVal_update_polyFn τ I i).mul
    (gVal_polyFn S ω (mlFold_update_polyFn I i f) (mlFold_update_polyFn I i w)
      (mlFold_update_polyFn I i A) (mlFold_update_polyFn I i Bτ) (mlFold_update_polyFn I i Bx))

theorem firstDegree_mono (ν m : ℕ) {d d' : ℕ} (h : d ≤ d') :
    firstDegree ν m d ≤ firstDegree ν m d' :=
  Nat.add_le_add_left (max_le_max le_rfl (Nat.add_le_add_left h m)) 1

theorem firstSummand_eq_levelSummand (S : EquationSystem F m κ k) (τ : Fin lam → K) (ω : K)
    (cs : (Fin lam → Bool) → Claim K m κ ν) (Ws : (Fin lam → Bool) → AccWitness K k ν) :
    firstSummand S τ ω cs Ws =
      levelSummand S ω (fun i => (Ws i).word) (fun i => (Ws i).msg) (fun i => (cs i).α)
        (fun i => (cs i).τ) (fun i => (cs i).x) τ :=
  rfl

/-- The first sum-check's summand is a polynomial function of degree at most `firstDegree ν m d`
of each coordinate, for every bound `d` on the system's degree. -/
theorem firstSummand_coordPolyFn (S : EquationSystem F m κ k) {d : ℕ} (hd : S.degree ≤ d)
    (τ : Fin lam → K) (ω : K) (cs : (Fin lam → Bool) → Claim K m κ ν)
    (Ws : (Fin lam → Bool) → AccWitness K k ν) :
    CoordPolyFn (firstDegree ν m d) (firstSummand S τ ω cs Ws) := fun I i =>
  (levelSummand_coordPolyFn S ω _ _ _ _ _ τ I i).mono (firstDegree_mono ν m hd)

end Degree

section Partial

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k ν lam : ℕ}
  (S : EquationSystem F m κ k) (τ : Fin lam → K) (ω : K) (cs : (Fin lam → Bool) → Claim K m κ ν)
  (Ws : (Fin lam → Bool) → AccWitness K k ν)

/-- Before any challenge the first partial sum is the sum of the summand over the cube, the left
side of the first sum-check's claim. -/
theorem firstPartial_nil :
    firstPartial S τ ω cs Ws [] = ∑ i, firstSummand S τ ω cs Ws (cube i) :=
  partialSum_nil _

/-- The true round function's values at `0` and `1` add to the partial sum before the round. -/
theorem firstPartial_halves {pre : List K} (h : pre.length < lam) :
    firstPartial S τ ω cs Ws (pre ++ [0]) + firstPartial S τ ω cs Ws (pre ++ [1]) =
      firstPartial S τ ω cs Ws pre :=
  partialSum_halves _ h

/-- After `λ` challenges the first partial sum is the summand at the challenge point. -/
theorem firstPartial_full {pre : List K} (h : lam ≤ pre.length) :
    firstPartial S τ ω cs Ws pre = firstSummand S τ ω cs Ws (listPoint pre) :=
  partialSum_full _ h

/-- Every true round function of the first sum-check is a polynomial function of degree at most
`firstDegree ν m d`, for every bound `d` on the system's degree. -/
theorem firstPartial_polyFn {d : ℕ} (hd : S.degree ≤ d) (pre : List K) :
    PolyFn (firstDegree ν m d) fun c => firstPartial S τ ω cs Ws (pre ++ [c]) :=
  partialSum_polyFn (firstSummand_coordPolyFn S hd τ ω cs Ws) pre

/-- The first sum-check's true round polynomial has degree at most `firstDegree ν m d`, for every
bound `d` on the system's degree. -/
theorem firstRound_natDegree_le {d : ℕ} (hd : S.degree ≤ d) (pre : List K) :
    (firstRound S τ ω cs Ws pre).natDegree ≤ firstDegree ν m d :=
  (roundPoly_natDegree_le _ _).trans (firstDegree_mono ν m hd)

end Partial

section Truth

open ProtogaLattice.Compression.Lib

variable {F : Type*} {K : Type} [Field F] [Field K] [Algebra F K] {m κ k ν lam : ℕ}

/-- `firstRound` gives the true round polynomials of the first sum-check: of degree at most
`1 + max (ν + 1) (m + d)` with `d` the system's degree, with values at `0` and `1` that add to
the partial sum before the round, and with the next partial sum as the value at the challenge. -/
theorem firstRound_truth (S : EquationSystem F m κ k) (τ : Fin lam → K) (ω : K)
    (cs : (Fin lam → Bool) → Claim K m κ ν) (Ws : (Fin lam → Bool) → AccWitness K k ν) :
    RoundTruth (firstDegree ν m S.degree) lam (firstPartial S τ ω cs Ws)
      (firstRound S τ ω cs Ws) :=
  roundTruth_partialSum (firstSummand_coordPolyFn S le_rfl τ ω cs Ws)

/-- `firstRound_truth` at any bound `d` on the system's degree. -/
theorem firstRound_truth_of_le (S : EquationSystem F m κ k) {d : ℕ} (hd : S.degree ≤ d)
    (τ : Fin lam → K) (ω : K) (cs : (Fin lam → Bool) → Claim K m κ ν)
    (Ws : (Fin lam → Bool) → AccWitness K k ν) :
    RoundTruth (firstDegree ν m d) lam (firstPartial S τ ω cs Ws) (firstRound S τ ω cs Ws) :=
  have h := firstRound_truth S τ ω cs Ws
  ⟨fun p hp => (h.degree p hp).trans (firstDegree_mono ν m hd), h.halves, h.binds⟩

end Truth

end ProtogaLattice.Protocols.HashAccumulation
