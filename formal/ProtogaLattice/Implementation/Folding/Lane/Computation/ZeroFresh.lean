import ProtogaLattice.Implementation.Folding.Lane.Computation.Rounds

/-!
# Lane claims for a zero witness
-/
namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.Protocols

variable {q r N : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  {ℓ₀ ℓ₁ ℓz s : ℕ}

theorem scale_zero_witness (a : Fin q) : RqC.scale a (0 : RqC q N) = 0 :=
  RqC.toRq_injective (by rw [RqC.toRq_scale, RqC.toRq_zero, mul_zero])

theorem colDigC_zero (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (c : Fin (2 ^ ℓz)) :
    L.colDigC (0 : RqC q N) (fun _ => 0) c = 0 := by
  rw [L.colDigC_eq]
  simp [LaneLayoutC.colValC]

theorem rowValC_zero (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (l : Fin s)
    (y : Fin (2 ^ (ℓ₀ + ℓ₁))) : L.rowValC cs l 0 (fun _ => 0) y = 0 := by
  simp [LaneLayoutC.rowValC, scale_zero_witness]

omit [NeZero N] in
/-- Zero matrix rows give a zero table. This does not model the Rust backend branch. -/
theorem laneVTab_zero (Kt : Fin (s * 2) → Fin N → Fq2 q r)
    (i : Fin (s * 2)) (y : Fin (ℓ₀ + ℓ₁) → Bool) :
    laneVTab Kt (fun _ _ => 0) i y = 0 := by
  have coeffZero (t : Fin N) : (0 : RqC q N).coeff t = 0 := by
    apply toZ_injective
    have h := congrFun (RqC.zcoeff_zero (q := q) (N := N)) t
    simpa [RqC.zcoeff, toZ_zero] using h
  have ofBaseZero : Fq2.ofBase (0 : Fin q) = (0 : Fq2 q r) := by rfl
  simp [laneVTab, coeffZero, ofBaseZero]


theorem sumCube_zero_witness (n : ℕ) : sumCube n (fun _ => (0 : RqC q N)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumCube, ih]

/-- Zero slack and witness give zero claims. This assumes a zero witness; it does not prove that
Rust's zero live-length guard establishes that condition. -/
theorem laneValC_zero (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (i : Fin ((s + 1) * 2)) :
    laneValC L cs ρ 0 (fun _ => 0) i = 0 := by
  unfold laneValC
  refine Fin.cases ?_ (fun l => ?_) (finProdFinEquiv.symm i).1
  · simp only [Fin.cases_zero, claimsOfVec, Vector.getElem_ofFn, scale_zero_witness]
    exact sumCube_zero_witness ℓ₁
  · simp only [Fin.cases_succ, withTab, L.colDigC_eq]
    have rows (y : Fin (2 ^ (ℓ₀ + ℓ₁))) :
        mulVecRing (privCCS cs) l (L.colValC 0 (fun _ => 0)) y = 0 := by
      rw [← L.rowValC_eq_mulVecRing]
      exact rowValC_zero L (privCCS cs) l y
    simp [claimsOfTab, rows, scale_zero_witness]

end ProtogaLattice.Exec
