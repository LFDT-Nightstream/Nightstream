import ProtogaLattice.Spec.Accumulation.Hash.Rounds
import ProtogaLattice.Proofs.Accumulation.Hash.PolyFn
import ProtogaLattice.Proofs.Compression.Lib.SumCheck

/-!
# Partial sums over the cube and their round functions

The facts of a sum-check's true rounds that hold of every summand `g : K^n → K`.

* `cubeTail_eq_sum`, `partialSum_eq_sum`: the partial sum after `pre` is the sum of `g` over the
  Boolean values of the free coordinates. `partialSum_nil`: before any challenge it is the sum of
  `g` over the cube.
* `partialSum_halves`: the true round function's values at `0` and `1` add to the partial sum
  before the round. `partialSum_full`: after the last round the partial sum is `g` at the
  challenge point.
* `partialSum_polyFn`: when `g` is a polynomial function of degree at most `D` of each coordinate,
  so is every true round function.
* `headRound_halves`, `headRound_polyFn`, `partialSum_singleton`: the same for the first round as
  `headRound`.
* `roundTruth_partialSum`: `roundPoly` of the true round functions is a
  `Compression.Lib.RoundTruth` of the partial sums, which `Compression.Game.sumcheck_avoids` and
  `sumcheck_densityLe` read.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK

section Sums

variable {K : Type*} [Field K] {n r D : ℕ}

theorem listPoint_ofFn (v : Fin n → K) : listPoint (List.ofFn v) = v := by
  funext i
  simp [listPoint]

theorem listPoint_cons_ofFn (c : K) (v : Fin r → K) :
    (listPoint (c :: List.ofFn v) : Fin (r + 1) → K) = Fin.cons c v := by
  rw [← List.ofFn_cons, listPoint_ofFn]

/-- `cubeTail` is a sum over the Boolean values of `r` further coordinates. -/
theorem cubeTail_eq_sum (h : List K → K) :
    ∀ (r : ℕ) (pre : List K),
      cubeTail r h pre = ∑ b : Fin r → Bool, h (pre ++ List.ofFn (cube b : Fin r → K)) := by
  intro r
  induction r with
  | zero => intro pre; simp [cubeTail]
  | succ r ih =>
    intro pre
    rw [cubeTail, ih, ih, ← (Fin.consEquiv fun _ => Bool).sum_comp, Fintype.sum_prod_type,
      Fintype.sum_bool, add_comm]
    refine congrArg₂ _ (sum_congr rfl fun b _ => ?_) (sum_congr rfl fun b _ => ?_)
    all_goals
      rw [show (Fin.consEquiv fun _ => Bool) (_, b) = Fin.cons _ b from rfl, cube_cons,
        List.ofFn_cons]
      simp

/-- The partial sum after `pre` is the sum of `g` over the Boolean values of the coordinates that
`pre` leaves free. -/
theorem partialSum_eq_sum (g : (Fin n → K) → K) (pre : List K) :
    partialSum g pre = ∑ b : Fin (n - pre.length) → Bool,
      g (listPoint (pre ++ List.ofFn (cube b : Fin (n - pre.length) → K))) :=
  cubeTail_eq_sum _ _ _

/-- Before any challenge the partial sum is the sum of `g` over the cube. -/
theorem partialSum_nil (g : (Fin n → K) → K) :
    partialSum g [] = ∑ b : Fin n → Bool, g (cube b) := by
  rw [partialSum, List.length_nil, Nat.sub_zero, cubeTail_eq_sum]
  simp only [List.nil_append, listPoint_ofFn]

/-- The true round function's values at `0` and `1` add to the partial sum before the round. -/
theorem partialSum_halves (g : (Fin n → K) → K) {pre : List K} (h : pre.length < n) :
    partialSum g (pre ++ [0]) + partialSum g (pre ++ [1]) = partialSum g pre := by
  obtain ⟨r, hr⟩ : ∃ r, n - pre.length = r + 1 := ⟨n - pre.length - 1, by omega⟩
  have hr' : n - (pre.length + 1) = r := by omega
  simp only [partialSum, List.length_append, List.length_singleton, hr, hr', cubeTail]

/-- After the last round the partial sum is `g` at the challenge point. -/
theorem partialSum_full (g : (Fin n → K) → K) {pre : List K} (h : n ≤ pre.length) :
    partialSum g pre = g (listPoint pre) := by
  rw [partialSum, Nat.sub_eq_zero_of_le h, cubeTail]

/-- The first round's true function, as a partial sum. -/
theorem partialSum_singleton (g : (Fin (r + 1) → K) → K) (c : K) :
    partialSum g [c] = headRound g c := by
  rw [partialSum, List.length_singleton, Nat.add_sub_cancel, cubeTail_eq_sum]
  simp only [List.singleton_append, listPoint_cons_ofFn, headRound]

/-- The first round's true function has the values at `0` and `1` that add to the sum over the
cube. -/
theorem headRound_halves (g : (Fin (r + 1) → K) → K) :
    headRound g 0 + headRound g 1 = ∑ i : Fin (r + 1) → Bool, g (cube i) := by
  rw [← partialSum_singleton, ← partialSum_singleton, ← partialSum_nil]
  exact partialSum_halves g (pre := []) (Nat.succ_pos r)

theorem listPoint_append_cons (pre suf : List K) (c : K) (h : pre.length < n) :
    (listPoint (pre ++ c :: suf) : Fin n → K) =
      Function.update (listPoint (pre ++ 0 :: suf)) ⟨pre.length, h⟩ c := by
  funext i
  by_cases hi : i = ⟨pre.length, h⟩
  · subst hi
    simp [listPoint]
  · rw [Function.update_of_ne hi]
    have hne : (i : ℕ) ≠ pre.length := fun he => hi (Fin.ext he)
    simp only [listPoint, List.getD_eq_getElem?_getD]
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · rw [List.getElem?_append_left hlt, List.getElem?_append_left hlt]
    · obtain ⟨j, hj⟩ : ∃ j, (i : ℕ) - pre.length = j + 1 := ⟨(i : ℕ) - pre.length - 1, by omega⟩
      rw [List.getElem?_append_right hgt.le, List.getElem?_append_right hgt.le, hj,
        List.getElem?_cons_succ, List.getElem?_cons_succ]

theorem listPoint_append_cons_of_le (pre suf : List K) (c : K) (h : n ≤ pre.length) :
    (listPoint (pre ++ c :: suf) : Fin n → K) = listPoint (pre ++ 0 :: suf) := by
  funext i
  have hlt : (i : ℕ) < pre.length := i.isLt.trans_le h
  simp only [listPoint, List.getD_eq_getElem?_getD]
  rw [List.getElem?_append_left hlt, List.getElem?_append_left hlt]

theorem CoordPolyFn.along_list {g : (Fin n → K) → K} (hg : CoordPolyFn D g) (pre suf : List K) :
    PolyFn D fun c => g (listPoint (pre ++ c :: suf)) := by
  rcases Nat.lt_or_ge pre.length n with h | h
  · rw [funext fun c => congrArg g (listPoint_append_cons pre suf c h)]
    exact hg _ ⟨pre.length, h⟩
  · rw [funext fun c => congrArg g (listPoint_append_cons_of_le pre suf c h)]
    exact PolyFn.const D _

theorem cubeTail_polyFn {h : List K → K}
    (hh : ∀ pre suf : List K, PolyFn D fun c => h (pre ++ c :: suf)) (pre : List K) :
    ∀ (r : ℕ) (suf : List K), PolyFn D fun c => cubeTail r h (pre ++ c :: suf) := by
  intro r
  induction r with
  | zero => intro suf; exact hh pre suf
  | succ r ih =>
    intro suf
    have h2 := (ih (suf ++ [0])).add (ih (suf ++ [1]))
    show PolyFn D fun c =>
      cubeTail r h ((pre ++ c :: suf) ++ [0]) + cubeTail r h ((pre ++ c :: suf) ++ [1])
    simpa only [max_self, List.append_assoc, List.cons_append] using h2

/-- When `g` is a polynomial function of degree at most `D` of each coordinate, so is the true
round function after every prefix of challenges. -/
theorem partialSum_polyFn {g : (Fin n → K) → K} (hg : CoordPolyFn D g) (pre : List K) :
    PolyFn D fun c => partialSum g (pre ++ [c]) := by
  simpa only [partialSum, List.length_append, List.length_singleton] using
    cubeTail_polyFn (fun p s => hg.along_list p s) pre (n - (pre.length + 1)) []

/-- When `g` is a polynomial function of degree at most `D` of each coordinate, so is the first
round's true function. -/
theorem headRound_polyFn {g : (Fin (r + 1) → K) → K} (hg : CoordPolyFn D g) :
    PolyFn D (headRound g) := by
  have h := partialSum_polyFn hg []
  simpa only [List.nil_append, partialSum_singleton] using h

end Sums

section Truth

open ProtogaLattice.Compression.Lib

variable {K : Type} [Field K] {n D : ℕ}

/-- The true round polynomials of the partial sums of `g`, for the library's sum-check game. -/
theorem roundTruth_partialSum {g : (Fin n → K) → K} (hg : CoordPolyFn D g) :
    RoundTruth D n (partialSum g) fun pre => roundPoly D fun c => partialSum g (pre ++ [c]) where
  degree _ _ := roundPoly_natDegree_le D _
  halves pre h := by
    rw [roundPoly_eval (partialSum_polyFn hg pre), roundPoly_eval (partialSum_polyFn hg pre)]
    exact partialSum_halves g h
  binds pre c _ := roundPoly_eval (partialSum_polyFn hg pre) c

end Truth

end ProtogaLattice.Protocols.HashAccumulation
