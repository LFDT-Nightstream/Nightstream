import ProtogaLattice.Implementation.Compression.Transcript.Prefix
import ProtogaLattice.Implementation.Folding.Range.Computation.NC
import ProtogaLattice.Foundations.Sumcheck.Computation.SumCheckTab
import ProtogaLattice.Proofs.Compression.Argument.HonestRounds
import ProtogaLattice.Proofs.Compression.Lib.Combination

/-!
# Table sum-check for compression

The lane prover indexes each column by a binary vector. Compression indexes the
same cells by natural numbers and binds the low bit first. A table expression
therefore determines the same polynomial at every prefix in either interface.
-/

attribute [local csimp] ProtogaLattice.Exec.cons_eq_consAt

namespace ProtogaLattice.Exec.TableRounds

open ProtogaLattice.Compression.Lib IVC.Lane.CompressedArgument
open Polynomial

variable {k n : ℕ} {K : Type} [Field K]

noncomputable def polynomial : TExpr K k → MvPolynomial (Fin k) K
  | .const a => MvPolynomial.C a
  | .tab i => MvPolynomial.X i
  | .add a b => polynomial a + polynomial b
  | .mul a b => polynomial a * polynomial b

theorem sumList (xs : List (TExpr K k)) :
    polynomial (TExpr.sumList xs) = (xs.map polynomial).sum := by
  induction xs with
  | nil => simp [TExpr.sumList, polynomial]
  | cons x xs ih => exact (congrArg (polynomial x + ·) ih).trans (List.sum_cons ..).symm

theorem prodList (xs : List (TExpr K k)) :
    polynomial (TExpr.prodList xs) = (xs.map polynomial).prod := by
  induction xs with
  | nil => simp [TExpr.prodList, polynomial]
  | cons x xs ih => exact (congrArg (polynomial x * ·) ih).trans (List.prod_cons ..).symm

def columns (n : ℕ) (T : Fin k → ℕ → K) : Vector (Vector K (2^n)) k :=
  Vector.ofFn fun j => Vector.ofFn fun i => T j i.val

theorem bind_columns (n : ℕ) (T : Fin k → ℕ → K) (x : K) :
    (columns (n+1) T).map (foldVec x) = columns n (fun j => bindLow x (T j)) := by
  ext i hi j hj
  simp [columns, foldVec, bindLow]

theorem line_eq (T : Fin k → ℕ → K) (e : TExpr K k) (i : Fin (2^n)) :
    (TExpr.line (columns (n+1) T) i e).toPoly =
      MvPolynomial.aeval (fun j => lineAt (T j) i.val) (polynomial e) := by
  induction e with
  | const a => simp [TExpr.line, polynomial]
  | tab j =>
    simp [TExpr.line, columns, polynomial, lineAt]
    ring
  | add _ _ ih ig => simp [TExpr.line, polynomial, ih, ig]
  | mul _ _ ih ig => simp [TExpr.line, polynomial, ih, ig]

theorem first_eq (n : ℕ) (T : Fin k → ℕ → K) (e : TExpr K k) :
    (TExpr.firstMsg (columns (n+1) T) e).toPoly = combRound (n+1) T (polynomial e) [] := by
  rw [TExpr.firstMsg, Fin.foldr_eq_finRange_foldr, TExpr.toPoly_foldr_add,
    UPoly.toPoly_zero, add_zero, ← Fin.sum_univ_def, combRound, cubeSum_eq_sum_range]
  simp only [List.length_nil, Nat.sub_zero, Nat.add_sub_cancel, fold, line_eq]
  exact Fin.sum_univ_eq_sum_range (fun i => MvPolynomial.aeval (fun j => lineAt (T j) i)
    (polynomial e)) _

theorem online (T : Fin k → ℕ → K) (e : TExpr K k) (i : Fin n) (past : Fin i → K) :
    (TExpr.prover (columns n T) e).toSpec i past =
      combRound n T (polynomial e) (List.ofFn past) := by
  induction n generalizing T with
  | zero => exact i.elim0
  | succ n ih =>
    cases i using Fin.cases with
    | zero =>
      change Fin 0 → K at past
      change _ = combRound (n+1) T (polynomial e) (List.ofFn (n := 0) past)
      rw [List.ofFn_zero]
      exact first_eq n T e
    | succ i =>
      change Fin (i.val+1) → K at past
      change (TExpr.prover ((columns (n+1) T).map (foldVec (past 0))) e).toSpec i
        (Fin.tail past) = combRound (n+1) T (polynomial e) (List.ofFn (n := i.val+1) past)
      rw [bind_columns, ih, List.ofFn_succ]
      simp only [combRound, List.length_cons, List.length_ofFn, Nat.succ_sub_succ_eq_sub, fold]
      rfl

/-- Materialize every message in one pass over the sequence of folds. -/
def batch (e : TExpr K k) : {n : ℕ} → Vector (Vector K (2^n)) k → (Fin n → K) → Fin n → UPoly K
  | 0, _, _ => Fin.elim0
  | _+1, t, draws =>
    let head := TExpr.firstMsg t e
    let rest := batch e (t.map (foldVec (draws 0))) (Fin.tail draws)
    Fin.cons head rest

theorem batch_eq (e : TExpr K k) (t : Vector (Vector K (2^n)) k) (draws : Fin n → K) :
    batch e t draws = (TExpr.prover t e).msgs draws := by
  induction n with
  | zero => exact funext fun i => i.elim0
  | succ n ih =>
    funext i
    cases i using Fin.cases with
    | zero => rfl
    | succ i =>
      rw [batch, Fin.cons_succ, ih]
      rfl

def messages (n d : ℕ) (T : Fin k → ℕ → K) (e : TExpr K k)
    (draws : Fin n → K) : Fin n → Fin (d+1) → K :=
  let all := batch e (columns n T) draws
  fun i j => (all i).coeff j.val

theorem messages_eq (d : ℕ) (T : Fin k → ℕ → K) (e : TExpr K k) (draws : Fin n → K)
    (degree : (polynomial e).totalDegree ≤ d) (i : Fin n) :
    coeffPoly (messages n d T e draws i) = combRound n T (polynomial e) ((List.ofFn draws).take i) := by
  have eq := online T e i (Fin.take i i.isLt.le draws)
  rw [ofFn_take] at eq
  have short : ((List.ofFn draws).take i.val).length < n := lt_of_le_of_lt (List.length_take_le ..) i.isLt
  have bound := (combRound_truth n d T _ degree).degree _ short
  rw [← eq] at bound ⊢
  simp only [messages, batch_eq, SumcheckProverC.msgs, SumcheckProverC.toSpec] at *
  simp only [← UPoly.coeff_toPoly]
  exact coeffPoly_coeff _ bound

attribute [local instance] Circuit.fact_nonSquare_v1

theorem checked (d : ℕ) (T : Fin k → ℕ → E) (e : TExpr E k) (draws : Fin n → E)
    (degree : (polynomial e).totalDegree ≤ d) :
    checkRounds (messages n d T e draws) draws (combTruth n T (polynomial e) []) =
      some (combTruth n T (polynomial e) (List.ofFn draws)) :=
  checkRounds_honest _ _ (combRound_truth n d T _ degree) [] (by simp)
    (messages_eq d T e draws degree)

def product : TExpr K 2 := .mul (.tab 0) (.tab 1)

theorem product_checked (T : Fin 2 → ℕ → E) (draws : Fin n → E) :
    checkRounds (messages n 2 T product draws) draws (cubeSum n fun i => T 0 i * T 1 i) =
      some (mle (List.ofFn draws) (T 0) * mle (List.ofFn draws) (T 1)) := by
  have h := checked 2 T product draws productComb_degree
  rw [show polynomial (product (K := E)) = productComb from rfl, product_truth_nil] at h
  rw [← product_truth_final, List.length_ofFn]
  exact h

end ProtogaLattice.Exec.TableRounds
