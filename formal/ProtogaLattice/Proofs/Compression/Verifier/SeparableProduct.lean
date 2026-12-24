import ProtogaLattice.Proofs.Compression.Verifier.RefinementAdapters
import ProtogaLattice.Proofs.Folding.Steps
import ProtogaLattice.Proofs.Compression.Verifier.LookupTail
import ProtogaLattice.Proofs.Compression.Transcript.ScheduledProver

/-! # Lane-first separable key products and registered kind-15 files -/

namespace ProtogaLattice.Compression.Verifier

open ProtogaLattice.Exec ProtogaLattice.Compression.Lib Polynomial
open Finset hiding fold

variable {K : Type} [Field K] {n : ℕ} (F T : ℕ → K)

private noncomputable def quadratic (bits : ℕ) (F T : ℕ → K) : K[X] :=
  cubeSum bits fun j => lineAt T j * lineAt F j

noncomputable def productRoundSpec : RoundSpec K n where
  round i pre := quadratic (n - i.val - 1) (fold (List.ofFn pre) F) (fold (List.ofFn pre) T)

private abbrev Active (K : Type) := Σ bits, TExpr.Columns K 2 bits

private def pack (bits : ℕ) (F T : ℕ → K) : Active K :=
  ⟨bits, TableRounds.columns bits ![T, F]⟩

private def cell (t : Vector K n) (j : ℕ) : K := t[j]?.getD 0

private def quadraticFromClaim (bits : ℕ) (F T : ℕ → K) (claim : K) : UPoly K :=
  let atTwo := fun (f : ℕ → K) j => f (2*j+1) + (f (2*j+1) - f (2*j))
  let zero := cubeSum bits fun j => T (2*j) * F (2*j)
  let two := cubeSum bits fun j => atTwo T j * atTwo F j
  let sum := claim - 2 * zero
  let c2 := (two - zero - 2 * sum) / 2
  ⟨[zero, sum - c2, c2]⟩

private def message : Active K → K → UPoly K
  | ⟨0, _⟩, _ => 0
  | ⟨m+1, t⟩, claim => quadraticFromClaim m (cell t[1]) (cell t[0]) claim

private def halve (x : K) : Active K → Active K
  | ⟨0, t⟩ => ⟨0, t⟩
  | ⟨m+1, t⟩ => ⟨m, t.map (foldVec x)⟩

private theorem message_pack (h2 : (2 : K) ≠ 0) (m : ℕ) (h : 0 < m) (claim : K)
    (sum : (quadratic (m-1) F T).eval 0 + (quadratic (m-1) F T).eval 1 = claim) :
    (message (pack m F T) claim).toPoly = quadratic (m - 1) F T := by
  cases m with
  | zero => omega
  | succ m =>
    rw [pack, message, ← sum]
    simp only [quadraticFromClaim, quadratic, Nat.add_sub_cancel, cubeSum_eq_sum_range,
      eval_finsetSum, UPoly.toPoly_cons, UPoly.toPoly_nil, mul_zero, add_zero,
      mul_sum, ← sum_add_distrib, ← sum_sub_distrib, Finset.sum_div, map_sum]
    refine sum_congr rfl fun j hj => ?_
    have small := mem_range.mp hj
    have lo : 2*j < 2^(m+1) := by rw [pow_succ]; omega
    have hi : 2*j+1 < 2^(m+1) := by rw [pow_succ]; omega
    have recover (a b c d : K) :
        ((b + (b-a)) * (d + (d-c)) - a*c - 2 * (a*c + b*d - 2 * (a*c))) / 2 =
          (b-a) * (d-c) := by
      apply (div_eq_iff h2).mpr
      ring
    simp [cell, TableRounds.columns, lo, hi, lineAt, recover, map_ofNat]
    ring

private theorem halve_pack (m : ℕ) (h : 0 < m) (x : K) :
    halve x (pack m F T) = pack (m - 1) (bindLow x F) (bindLow x T) := by
  cases m with
  | zero => omega
  | succ m =>
    rw [pack, halve, TableRounds.bind_columns]
    have eq : (fun j => bindLow x (![T, F] j)) = ![bindLow x T, bindLow x F] := by
      funext j
      fin_cases j <;> rfl
    rw [eq]
    rfl

def separableTable (l : ℕ) (form blocks : ℕ → K) (j : ℕ) : K :=
  form (j % 2 ^ l) * blocks (j / 2 ^ l)

variable (l b : ℕ) (form blocks : ℕ → K)

def weightedLanes (l b : ℕ) (F blocks : ℕ → K) (h : ℕ) : K :=
  cubeSum b fun j => F (2 ^ l * j + h) * blocks j

private theorem fold_lanes (p : List K) (r : ℕ) (len : p.length + r = l) (h : ℕ) :
    fold p (weightedLanes l b F blocks) h =
      ∑ j ∈ range (2 ^ b), fold p F (2 ^ r * j + h) * blocks j := by
  rw [fold_shift]
  simp only [weightedLanes, fold_shift, mle_eq_cubeSum, cubeSum_eq_sum_range, mul_sum, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
  rw [← len, pow_add, ← mul_assoc (eqAt p i)]
  congr 3
  ring

private theorem fold_weight (p : List K) (r : ℕ) (len : p.length + r = l)
    (j h : ℕ) (small : h < 2 ^ r) :
    fold p (separableTable l form blocks) (2 ^ r * j + h) = blocks j * fold p form h := by
  rw [Nat.mul_comm _ j, LookupTail.fold_block p j r _ (fun i => blocks j * form i) _ h small,
    fold_mul_left]
  intro i hi
  rw [len] at hi ⊢
  rw [separableTable, Nat.mul_comm j, Nat.add_comm, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt hi, Nat.add_mul_div_left _ _ (pow_pos two_pos _), Nat.div_eq_of_lt hi,
    zero_add, mul_comm]

private theorem lane_round (p : List K) (r : ℕ) (len : p.length + (r + 1) = l) :
    quadratic r (fold p (weightedLanes l b F blocks)) (fold p form) =
      quadratic (r + b) (fold p F) (fold p (separableTable l form blocks)) := by
  rw [quadratic, quadratic, cubeSum_eq_sum_range, cubeSum_eq_sum_range, pow_add,
    Algebra.sum_range_mul, sum_comm (s := range (2 ^ b))]
  refine sum_congr rfl fun h hh => ?_
  have small : 2 * h + 1 < 2 ^ (r + 1) := by
    rw [pow_succ]
    have := mem_range.mp hh
    omega
  have even (j : ℕ) : 2 * (2 ^ r * j + h) = 2 ^ (r + 1) * j + 2 * h := by rw [pow_succ]; ring
  simp only [lineAt, fold_lanes F l b blocks p _ len, map_sum, sum_mul, ← sum_add_distrib, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [even, add_assoc (2 ^ (r + 1) * j),
    fold_weight l form blocks p _ len j _ (by omega), fold_weight l form blocks p _ len j _ small]
  simp only [map_mul]
  ring

private def dot (eq : Vector K n) (t : ℕ → K) : K :=
  ∑ i : Fin n, eq[i.val] * t i.val

private def equality (p : List K) : Vector K (2 ^ p.length) :=
  Vector.ofFn fun i => eqAt p i.val

private theorem dot_eq (p : List K) (t : ℕ → K) : dot (equality p) t = mle p t := by
  rw [mle_eq_cubeSum, cubeSum_eq_sum_range, dot]
  simpa only [equality, Vector.getElem_ofFn] using
    Fin.sum_univ_eq_sum_range (fun i => eqAt p i * t i) (2 ^ p.length)

private def laneValue (t : Active K) : K := t.2[1][0]'(pow_pos two_pos _)

private def blockStage (b : ℕ) (F form blocks : ℕ → K) (p : List K) (lane : K) :
    Active K × K :=
  let eq := equality p
  let weight := dot eq form
  let rows := fun j => dot eq (fun h => F (h + 2 ^ p.length * j))
  (pack b rows (fun j => blocks j * weight), lane * weight)

private theorem blockStage_eq (p : List K) (len : p.length = l) :
    blockStage b F form blocks p (mle p (weightedLanes l b F blocks)) =
      (pack b (fold p F) (fold p (separableTable l form blocks)),
       combTruth (l+b) ![separableTable l form blocks, F] productComb p) := by
  simp only [blockStage, dot_eq, ← fold_shift]
  have weights (j : ℕ) : fold p (separableTable l form blocks) j = blocks j * fold p form 0 := by
    simpa only [pow_zero, one_mul, add_zero] using fold_weight l form blocks p 0 len j 0 (by simp)
  simp only [combTruth, productComb, MvPolynomial.eval_mul, MvPolynomial.eval_X,
    Matrix.cons_val_zero, Matrix.cons_val_one, len, Nat.add_sub_cancel_left,
    funext weights, mle, fold_lanes F l b blocks p 0 len, pow_zero, one_mul, add_zero,
    cubeSum_eq_sum_range, sum_mul, Prod.mk.injEq, true_and]
  refine sum_congr rfl fun _ _ => ?_
  ring

private def expected (i : ℕ) (p : List K) : List K × Active K :=
  if i < l then (p, pack (l - i) (fold p (weightedLanes l b F blocks)) (fold p form))
  else ([], pack (l + b - i) (fold p F) (fold p (separableTable l form blocks)))

private theorem message_eq (h2 : (2 : K) ≠ 0) (p : List K) (i : ℕ) (len : p.length = i) (short : i < l+b)
    (claim : K) (sum : claim = combTruth (l+b) ![separableTable l form blocks, F] productComb p) :
    (message (expected F l b form blocks i p).2 claim).toPoly =
      combRound (l+b) ![separableTable l form blocks, F] productComb p := by
  have halves := (combRound_truth (l+b) 2 ![separableTable l form blocks, F] productComb
    productComb_degree).halves p (by omega) |>.trans sum.symm
  have eq : combRound (l+b) ![separableTable l form blocks, F] productComb p =
      quadratic (l+b-i-1) (fold p F) (fold p (separableTable l form blocks)) := by
    simp [quadratic, combRound, productComb, len]
  rw [eq] at halves ⊢
  rw [expected]
  split
  · have lane := lane_round F l b form blocks p (l-i-1) (by omega)
    rw [show l-i-1+b = l+b-i-1 by omega] at lane
    rw [← lane] at halves ⊢
    exact message_pack _ _ h2 _ (by omega) _ halves
  · exact message_pack _ _ h2 _ (by omega) _ halves

variable (claim₀ : K) (h2 : (2 : K) ≠ 0)

def separableProductRefinement
    (hclaim : claim₀ = combTruth (l+b) ![separableTable l form blocks, F] productComb []) :
    Refinement (productRoundSpec (n := l + b) F (separableTable l form blocks)) where
  State _ := (List K × Active K) × K
  init := (([], if l = 0 then pack b F (separableTable l form blocks)
                 else pack l (weightedLanes l b F blocks) form), claim₀)
  emit _ st := message st.1.2 st.2
  bind i st x :=
    let next := halve x st.1.2
    if i.val + 1 = l then
      let stage := blockStage b F form blocks (st.1.1 ++ [x]) (laneValue next)
      (([], stage.1), stage.2)
    else ((if i.val + 1 < l then st.1.1 ++ [x] else [], next), (message st.1.2 st.2).eval x)
  Inv i st pre := st.1 = expected F l b form blocks i (List.ofFn pre) ∧
    st.2 = combTruth (l+b) ![separableTable l form blocks, F] productComb (List.ofFn pre)
  initial := by
    rw [List.ofFn_zero]
    refine ⟨?_, hclaim⟩
    by_cases h : l = 0
    · simp [expected, h, fold]
    · simp [expected, h, Nat.pos_of_ne_zero h, fold]
  correct i st pre h := by
    rw [h.1, message_eq F l b form blocks h2 _ _ List.length_ofFn i.isLt _ h.2]
    simp [productRoundSpec, quadratic, combRound, productComb]
  preserve i st pre h x := by
    rw [ofFn_snoc, h.1]
    by_cases switch : i.val + 1 = l
    · have lane : i.val < l := by omega
      have value : laneValue (halve x (expected F l b form blocks i.val (List.ofFn pre)).2) =
          mle (List.ofFn pre ++ [x]) (weightedLanes l b F blocks) := by
        rw [expected, ite_eq_left lane]
        simp only [halve_pack _ _ _ (by omega : 0 < l-i.val)]
        simp [laneValue, pack,
          TableRounds.columns, mle, fold_append_single]
      rw [ite_eq_left switch, value]
      simp only [expected, ite_eq_left lane,
        ite_eq_right (by omega : ¬ i.val + 1 < l), show l+b-(i.val+1) = b by omega,
        blockStage_eq F l b form blocks (List.ofFn pre ++ [x]) (by simp [switch]), and_self]
    · rw [ite_eq_right switch]
      constructor
      · rw [expected, expected]
        by_cases lane : i.val < l
        · simp only [ite_eq_left lane, ite_eq_left (show i.val + 1 < l by omega), fold_append_single,
            halve_pack _ _ (l - i.val) (by omega), Nat.sub_sub]
        · simp only [ite_eq_right lane, ite_eq_right (show ¬ i.val + 1 < l by omega),
            fold_append_single, halve_pack _ _ (l + b - i.val) (by omega), Nat.sub_sub]
      · rw [← UPoly.eval_toPoly, message_eq F l b form blocks h2 _ _ List.length_ofFn i.isLt _ h.2]
        exact (combRound_truth _ 2 _ productComb productComb_degree).binds _ x (by simp)

noncomputable def separableProduct_toReplacement
    (hclaim : claim₀ = combTruth (l+b) ![separableTable l form blocks, F] productComb []) :
    SumcheckProverC.Replacement (TExpr.prover
      (TableRounds.columns (l + b) ![separableTable l form blocks, F]) TableRounds.product) :=
  (separableProductRefinement F l b form blocks claim₀ h2 hclaim).toReplacement _ fun i pre => by
    rw [TableRounds.online]
    simp [productRoundSpec, quadratic, combRound, TableRounds.polynomial, TableRounds.product]

noncomputable def keyProductReplacement {R : Type} [Field R] [Algebra R K] {P : Params R K}
    (ch : Challenges P) (ρ : List K)
    (fits : ∀ c, (uses P ch ρ c).blocks ≤ 2 ^ P.keyBlockVars) :
    SumcheckProverC.Replacement (TExpr.prover
      (TableRounds.columns (P.laneVars + P.keyBlockVars) (keyTables ch ρ)) TableRounds.product) :=
  separableProduct_toReplacement (keyTables ch ρ 1) P.laneVars P.keyBlockVars
    (laneForm P ch ρ) (Algebra.blockWeight (uses P ch ρ)) (keyTrue P ch ρ) h2 (by
      rw [product_truth_nil, cubeSum_eq_sum_range, pow_add]
      exact (Algebra.key_sum P.lanes P.keyBlockVars _ _ _ fits (pow_pos two_pos _)).symm)

end ProtogaLattice.Compression.Verifier

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs

open Circuit Compression.Verifier CompressedTranscript Online CompressedVerifiedFile
attribute [local instance] fact_nonSquare_v1

variable {e k : ℕ} (x : Inputs e k)
  (wr wf : Fin k → Fin (2^19) → RqC ProtogaLattice.Params.v1Modulus 64)

noncomputable def separableKey : (x.prover wr wf).Change :=
  { (x.prover wr wf).unchanged with
    key := fun _ w ρ =>
      keyProductReplacement (by decide) (mainPoint (x.setup.argParams x.steps) rfl w) (List.ofFn ρ) (fun _ => le_rfl) }

theorem separableKey_file (ok : x.Honest wr wf) (regular : x.Regular wr wf) :
    let data := x.bytes ((x.prover wr wf).replace (x.separableKey wr wf))
    data = x.bytes (x.prover wr wf) ∧
      CompressedVerifiedFile.read x.st x.key x.pp data = some (x.file wr wf) ∧
      x.Passes (x.file wr wf) :=
  ⟨x.bytes_eq wr wf _, x.read_passing wr wf _ ok regular⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs
