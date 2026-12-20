import W24CreateTranscript

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open Exec Exec.IVC.DirectFresh Exec.IVC.DirectFresh.ThreeRunCreate
open Exec.Memory (fieldModulus)
open ProtogaLattice.Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2

noncomputable def scalarValues (r : Early.ApplicationRows) (d : DirectBytes.Draws)
    (c : Fin 3) (e : Fin 5) : E :=
  mle (List.ofFn d.main) fun x =>
    mle (List.ofFn (d.fresh (small512.group c))) fun row =>
      weights r.frame r.profile small512 c e row x

theorem claim_scalarValues {raw : ByteArray} {widths : DirectBytes.Widths} {tails : Factored.Tails}
    (a : Factored.Argument raw widths tails) (r : Early.ApplicationRows) (d : DirectBytes.Draws) :
    claim (scalarValues r d) d.omega d.mu = a.weight r d := by
  rw [claim_eq, Factored.Argument.weight, mle_eq_cubeSum, cubeSum_linear_comb]
  simp only [combinedClaim, scalarValues, mle_eq_cubeSum, scalarWeights, Factored.Argument.result]

theorem nested_mle_eq_sum {K : Type} [CommRing K] (rows cols : List K) (A : ℕ → ℕ → K) :
    mle cols (fun x => mle rows fun row => A row x) =
      ∑ row ∈ Finset.range (2 ^ rows.length), ∑ x ∈ Finset.range (2 ^ cols.length),
        eqAt rows row * eqAt cols x * A row x := by
  simp only [mle_eq_cubeSum, cubeSum_eq_sum_range, Finset.mul_sum]
  rw [Finset.sum_comm]
  simp only [mul_left_comm, mul_assoc]

structure ScalarCell (K : Type) where
  row : ℕ
  x : ℕ
  value : K

variable {K : Type} [CommRing K]

def ScalarCell.entry (cell : ScalarCell K) (row x : ℕ) : K :=
  if row = cell.row then if x = cell.x then cell.value else 0 else 0

structure RepresentsWeights (rowVars colVars : ℕ) (cells : List (ScalarCell K))
    (A : ℕ → ℕ → K) : Prop where
  bounds : ∀ cell ∈ cells, cell.row < 2 ^ rowVars ∧ cell.x < 2 ^ colVars
  entries : ∀ row, row < 2 ^ rowVars → ∀ x, x < 2 ^ colVars →
    A row x = (cells.map fun cell => cell.entry row x).sum

def sparseScalar (rows cols : List K) (cells : List (ScalarCell K)) : K :=
  (cells.map fun cell => eqAt rows cell.row * eqAt cols cell.x * cell.value).sum

theorem sparseScalar_eq_mle {rows cols : List K} {cells : List (ScalarCell K)} {A : ℕ → ℕ → K}
    (h : RepresentsWeights rows.length cols.length cells A) :
    sparseScalar rows cols cells = mle cols (fun x => mle rows fun row => A row x) := by
  rw [nested_mle_eq_sum]
  trans ∑ row ∈ Finset.range (2 ^ rows.length), ∑ x ∈ Finset.range (2 ^ cols.length),
    eqAt rows row * eqAt cols x * (cells.map fun cell => cell.entry row x).sum
  · have bounds := h.bounds
    clear h
    induction cells with
    | nil => simp [sparseScalar]
    | cons cell cells ih =>
      have inside := bounds cell List.mem_cons_self
      have rest := ih (fun c hc => bounds c (List.mem_cons_of_mem _ hc))
      simp only [sparseScalar, List.map_cons, List.sum_cons, mul_add, Finset.sum_add_distrib]
      rw [← rest]
      simp [sparseScalar, ScalarCell.entry, mul_ite, inside.1, inside.2]
  · refine Finset.sum_congr rfl fun row hr => Finset.sum_congr rfl fun x hx => ?_
    rw [h.entries row (Finset.mem_range.mp hr) x (Finset.mem_range.mp hx)]

abbrev ScalarCells := Fin 3 → Fin 5 → List (ScalarCell E)

def sparseScalarValues (cells : ScalarCells) (d : DirectBytes.Draws) (c : Fin 3) (e : Fin 5) : E :=
  sparseScalar (List.ofFn (d.fresh (small512.group c))) (List.ofFn d.main) (cells c e)

def RepresentsScalarWeights (r : Early.ApplicationRows) (cells : ScalarCells) : Prop :=
  ∀ c e, RepresentsWeights (DirectBytes.roundCounts (small512.group c)) 24
    (cells c e) (weights r.frame r.profile small512 c e)

theorem sparseScalarValues_eq {r : Early.ApplicationRows} (d : DirectBytes.Draws)
    {cells : ScalarCells} (h : RepresentsScalarWeights r cells) :
    sparseScalarValues cells d = scalarValues r d := by
  funext c e
  apply sparseScalar_eq_mle
  simpa only [List.length_ofFn] using h c e

theorem claim_sparseScalarValues {raw : ByteArray} {widths : DirectBytes.Widths} {tails : Factored.Tails}
    (a : Factored.Argument raw widths tails) {r : Early.ApplicationRows} (d : DirectBytes.Draws)
    {cells : ScalarCells} (h : RepresentsScalarWeights r cells) :
    claim (sparseScalarValues cells d) d.omega d.mu = a.weight r d := by
  rw [sparseScalarValues_eq d h, claim_scalarValues a]

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.claim_scalarValues
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.nested_mle_eq_sum
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.sparseScalar_eq_mle
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.sparseScalarValues_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.claim_sparseScalarValues

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native
