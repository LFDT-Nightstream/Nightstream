import ProtogaLattice.Proofs.Compression.Fresh.Direct.Composition
import ProtogaLattice.Proofs.Compression.Verifier.LookupTail

/-!
# Split evaluation of the scaled lookup term in a main sum-check round

Within one lookup slice the check column is a scalar times an equality table.
Before the split, project the high coordinates once with their fixed equality weights.
At the split, rebuild the high table from the original column and the bound low point.
The split is arbitrary. Halving the number of coordinates balances the two table sizes.
-/

namespace ProtogaLattice.Compression.Verifier.Scaled

open ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch

variable {K : Type} [Field K]

/-- Contract the high coordinates of a low-bit-first table. -/
def project (lowVars : ℕ) (high : List K) (table : ℕ → K) (i : ℕ) : K :=
  mle high fun j => table (i + 2 ^ lowVars * j)

/-- Rebuild the other projection at the challenges actually received. -/
def rebuild (low : List K) (table : ℕ → K) (j : ℕ) : K :=
  mle low fun i => table (i + 2 ^ low.length * j)

theorem project_eq (low high : List K) (table : ℕ → K) :
    mle low (project low.length high table) = mle (low ++ high) table := by
  rw [mle_append_split]
  exact mle_swap low high fun i j => table (i + 2 ^ low.length * j)

theorem rebuild_eq (low : List K) (table : ℕ → K) :
    rebuild low table = fold low table :=
  funext fun j => (fold_shift low table j).symm

/-- Evaluate the equality-weighted contribution at the current coordinate. -/
def sample (factor b : K) (rest : List K) (active : ℕ → K) (x : K) : K :=
  factor * ((1 - x) * (1 - b) + x * b) * mle (x :: rest) active

theorem sample_project (factor b : K) (point rest high : List K) (table : ℕ → K) (x : K) :
    sample factor b rest
      (fold point (project (point.length + 1 + rest.length) high table)) x =
    sample factor b (rest ++ high) (fold point table) x := by
  have h := project_eq (point ++ x :: rest) high table
  rw [List.length_append, List.length_cons, show point.length + (rest.length + 1) =
      point.length + 1 + rest.length by omega, List.append_assoc, List.cons_append,
      mle_append, mle_append] at h
  exact congrArg (_ * ·) h

theorem sample_rebuild (factor b : K) (low point rest : List K) (table : ℕ → K) (x : K) :
    sample factor b rest (fold point (rebuild low table)) x =
    sample factor b rest (fold (low ++ point) table) x := by
  rw [rebuild_eq, fold_append]

/-- Remove only the scaled column, preserving the other five inputs to the same round. -/
def withoutScaled (T : Fin 6 → ℕ → K) : Fin 6 → ℕ → K :=
  Function.update T 4 (fun _ => 0)

/-- The difference between main rounds with and without the scaled column is exactly
the sample. The check column need only factor on the slice being evaluated. -/
theorem main_round (T : Fin 6 → ℕ → K) (n : ℕ) (pre point rest : List K) (ξ b x : K)
    (len : pre.length = point.length) (size : n = point.length + 1 + rest.length)
    (check : ∀ i < 2 ^ n, T 2 i = ξ * eqAt (pre ++ b :: rest) i) :
    (combRound n T mainComb point).eval x =
      (combRound n (withoutScaled T) mainComb point).eval x +
        sample (ξ * eqEval pre point) b rest (fold point (T 4)) x := by
  have checks := fold_congr point (rest.length + 1) (t := T 2)
    (u := fun i => ξ * eqAt (pre ++ b :: rest) i) (by
      rw [show point.length + (rest.length + 1) = n by omega]
      exact check)
  rw [fold_mul_left, fold_eqAt_prefix pre (b :: rest) point len] at checks
  rw [combRound, combRound, eval_cubeSum, eval_cubeSum,
    show n - point.length - 1 = rest.length by omega, sample, mle_cons, mle_eq_cubeSum,
    ← cubeSum_mul_left, ← cubeSum_add, cubeSum_eq_sum_range, cubeSum_eq_sum_range]
  refine Finset.sum_congr rfl fun i hi => ?_
  have lt := Finset.mem_range.mp hi
  have even := checks (2 * i) (by rw [pow_succ]; omega)
  have odd := checks (2 * i + 1) (by rw [pow_succ]; omega)
  simp only [eval_aeval, lineAt_eval]
  simp [mainComb, withoutScaled, Function.update, bindLow, fold_const, even, odd,
    eqAt, show (2 * i) % 2 = 0 by omega, show (2 * i + 1) % 2 = 1 by omega,
    show 2 * i / 2 = i by omega, show (2 * i + 1) / 2 = i by omega]
  ring

/-- A reference evaluation at any split. Reuse the projection across low rounds and
the rebuilt table across high rounds when evaluating a sequence of challenges. -/
def splitSample (split : ℕ) (pre point rest : List K) (ξ b x : K) (table : ℕ → K) : K :=
  let factor := ξ * eqEval pre point
  if point.length < split then
    let left := split - (point.length + 1)
    sample factor b (rest.take left) (fold point (project split (rest.drop left) table)) x
  else
    sample factor b rest (fold (point.drop split) (rebuild (point.take split) table)) x

theorem split_main_round (T : Fin 6 → ℕ → K) (n split : ℕ) (pre point rest : List K) (ξ b x : K)
    (len : pre.length = point.length) (size : n = point.length + 1 + rest.length)
    (fits : split ≤ n) (check : ∀ i < 2 ^ n, T 2 i = ξ * eqAt (pre ++ b :: rest) i) :
    (combRound n T mainComb point).eval x =
      (combRound n (withoutScaled T) mainComb point).eval x +
        splitSample split pre point rest ξ b x (T 4) := by
  rw [main_round T n pre point rest ξ b x len size check]
  unfold splitSample
  dsimp only
  split
  · have h := sample_project (ξ * eqEval pre point) b point
      (rest.take (split - (point.length + 1))) (rest.drop (split - (point.length + 1))) (T 4) x
    rw [List.take_append_drop, List.length_take,
      show point.length + 1 + min (split - (point.length + 1)) rest.length = split by omega] at h
    rw [h]
  · rw [sample_rebuild, List.take_append_drop]

/-- Translate a global table to the coordinates of an aligned slice. -/
def sliceTables (T : Fin 6 → ℕ → K) (s : Slice) (j : Fin 6) (i : ℕ) : K :=
  T j (s.offset + i)

/-- Pairs before and after the chosen slice, unchanged by the split. -/
noncomputable def outside (T : Fin 6 → ℕ → K) (n : ℕ) (s : Slice) (point : List K) : Polynomial K :=
  let term := LookupTail.pair (fun j => fold point (T j))
  let width := 2 ^ (s.vars - point.length - 1)
  let start := s.offset / 2 ^ s.vars * width
  (∑ i ∈ Finset.range start, term i) +
    ∑ i ∈ Finset.Ico (start + width) (2 ^ (n - point.length - 1)), term i

theorem slice_round (T : Fin 6 → ℕ → K) (n : ℕ) (s : Slice) (point : List K)
    (fits : s.Fits n) (inside : point.length < s.vars) :
    combRound n T mainComb point =
      outside T n s point + combRound s.vars (sliceTables T s) mainComb point := by
  let block := s.offset / 2 ^ s.vars
  let bits := s.vars - point.length - 1
  let width := 2 ^ bits
  have aligned : block * 2 ^ s.vars = s.offset := Nat.div_mul_cancel fits.1
  have bound : block * width + width ≤ 2 ^ (n - point.length - 1) := by
    have h := fits.2.2
    apply Nat.le_of_mul_le_mul_right _ (show 0 < 2 ^ (point.length + 1) by positivity)
    unfold width bits
    rw [add_mul, mul_assoc, ← pow_add, ← pow_add, show s.vars - point.length - 1 +
      (point.length + 1) = s.vars by omega, show n - point.length - 1 +
        (point.length + 1) = n by omega, aligned]
    exact fits.2.1
  have entry (j : Fin 6) (u : ℕ) (hu : u < 2 ^ (bits+1)) :
      fold point (T j) (block * 2 ^ (bits+1) + u) = fold point (sliceTables T s j) u := by
    refine LookupTail.fold_block point block _ _ _ ?_ _ hu
    intro i _
    rw [show point.length + (bits + 1) = s.vars by unfold bits; omega, aligned]
    rfl
  let term := LookupTail.pair (fun j => fold point (T j))
  let localTerm := LookupTail.pair (fun j => fold point (sliceTables T s j))
  have onSlice : ∀ i ∈ Finset.range width, term (block * width + i) = localTerm i := by
    intro i hi
    have small : i < 2 ^ bits := Finset.mem_range.mp hi
    have even : 2 * (block * width + i) = block * 2 ^ (bits + 1) + 2 * i := by
      unfold width
      rw [pow_succ]
      ring
    have odd : 2 * (block * width + i) + 1 = block * 2 ^ (bits + 1) + (2 * i + 1) := by
      rw [even, add_assoc]
    suffices e : (fun j => lineAt (fold point (T j)) (block * width + i)) =
        (fun j => lineAt (fold point (sliceTables T s j)) i) by
      unfold term localTerm LookupTail.pair
      rw [e]
    funext j
    rw [lineAt, lineAt, odd, even, entry j _ (by rw [pow_succ]; omega),
      entry j _ (by rw [pow_succ]; omega)]
  rw [combRound, combRound, cubeSum_eq_sum_range, cubeSum_eq_sum_range]
  change (∑ i ∈ Finset.range (2 ^ (n - point.length - 1)), term i) =
    (∑ i ∈ Finset.range (block * width), term i) +
      (∑ i ∈ Finset.Ico (block * width + width) (2 ^ (n - point.length - 1)), term i) +
      ∑ i ∈ Finset.range width, localTerm i
  rw [← Finset.sum_range_add_sum_Ico _ bound, Finset.sum_range_add, Finset.sum_congr rfl onSlice,
    add_right_comm]

/-- Split the scaled term of one complete lookup slice inside the global main round.
Other lookup slices, counts and any padding may precede or follow it. -/
theorem split_lookup_round {F : Type} [Field F] [Algebra F K] {P : Params F K}
    (st : Statement P) (W V : ℕ → F) (τ : Fin P.lookups → F) (ch : Challenges P)
    (c : Fin P.claims) (wf : WellFormed P) (lookup : (P.shape c).lookup = true)
    (isolated : LookupTail.Isolated P c) (split : ℕ) (pre point rest : List K) (b x : K)
    (len : pre.length = point.length) (fits : split ≤ (P.shape c).witness.vars)
    (beta : ch.beta.take (P.shape c).witness.vars = pre ++ b :: rest) :
    let T := mainTables P st W V τ ch
    let s := (P.shape c).witness
    let t := sliceTables T s
    (combRound P.witnessVars T mainComb point).eval x =
      (outside T P.witnessVars s point).eval x +
        ((combRound s.vars (withoutScaled t) mainComb point).eval x +
          splitSample split pre point rest (ch.xi c) b x (t 4)) := by
  have size := congrArg List.length beta
  simp only [Challenges.beta, List.length_take, List.length_ofFn, min_eq_left (wf.span_fit c lookup).2,
    List.length_append, List.length_cons] at size
  dsimp only
  rw [slice_round _ _ _ _ (wf.witness_fits c) (by omega), Polynomial.eval_add,
    split_main_round _ _ split pre point rest (ch.xi c) b x len (by omega) fits]
  intro i hi
  change checkTable P ch ((P.shape c).witness.offset + i) = _
  rw [checkTable, LookupTail.lookup_place P c lookup isolated
    (fun d y => ch.xi d * eqAt (ch.beta.take (P.shape d).witness.vars) y) hi, beta]

end ProtogaLattice.Compression.Verifier.Scaled
