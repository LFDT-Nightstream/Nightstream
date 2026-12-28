import WRows
import WBinding

/-! # From the two recursive root openings to Whiteout's commitment and trace checks -/

namespace Whiteout.WBridge
open NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Spec.Compression.Akita (Zq Rq coeff fieldDigit fieldDigit_sum_of_range
  commit Shape coeff_ofCoeffs)
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument (E Chunk Bytes)
open ProtogaLattice.Compression.Lib

run_cmd do
  let ns := Lean.mkPrivateNameCore `WRoot `Whiteout.WRoot
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `WBinding `Whiteout.WBinding
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `WRows `Whiteout.WRows
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundOpening `Whiteout.BoundOpening
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] Circuit.fact_nonSquare_v1 v1Algebra
local notation "B" => ZMod ProtogaLattice.Params.v1Modulus
noncomputable section

private def coefficients (p : Fin 1 → Rq 32) : Native.Payload := fun j => coeff (p 0) j

private def row : (i : Fin 2) → (root.shape i).Payload → Native.Payload
  | 0 => coefficients
  | 1 => coefficients

private theorem row_injective (i : Fin 2) : Function.Injective (row i) := by
  have unique : Function.Injective coefficients := by
    intro a b same
    funext r
    rw [Subsingleton.elim r 0]
    exact Akita.ext_coeff fun j hj => congrFun same ⟨j, hj⟩
  fin_cases i <;> exact unique

private def pcs (key : Keys) (verify : Bytes → Query → Bool) : PCS :=
  PCS.mk verify (fun i t => some (row i (commit (key i) (entry t)).1)) (fun _ _ => none)

private def digits (t : Fin 2 → Akita.Table) : Digits :=
  Digits.mk (fun j => t 1 j) (fun j => fieldDigit 1024 2 (t 0 j) 0)
    (fun j => fieldDigit 1024 2 (t 0 j) 1)

variable {t : Fin 2 → Akita.Table}

private theorem split_z (fits : Fits t) (j : Fin (2^21)) :
    fieldDigit 1024 2 (t 0 j) 0 + 1024 * fieldDigit 1024 2 (t 0 j) 1 = t 0 j := by
  let i : Fin (root.shape 0).blocks := ⟨j.val / 1024 / 64, by change _ < 32; omega⟩
  let x : Fin (root.shape 0).blockLength := ⟨j.val / 1024 % 64, Nat.mod_lt _ (by decide)⟩
  have index : (i.val * 64 + x.val) * 1024 + j.val % 1024 = j.val := by
    dsimp [i, x]
    rw [Nat.div_add_mod', Nat.div_add_mod']
  have below : j.val % 1024 < (root.shape 0).innerDegree := Nat.mod_lt _ (by decide)
  have range := (fits 0).2 i x _ below
  rw [Shape.pack, coeff_ofCoeffs _ below] at range
  change -524800 ≤ (t 0 ((i.val * 64 + x.val) * 1024 + j.val % 1024)).valMinAbs ∧
    (t 0 ((i.val * 64 + x.val) * 1024 + j.val % 1024)).valMinAbs ≤ 523775 at range
  rw [index] at range
  have recomposed := fieldDigit_sum_of_range (b := 1024) (δ := 2) (x := t 0 j)
    (radix 0) range.1 range.2
  simpa only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add, pow_zero, one_mul,
    pow_one, Nat.cast_ofNat] using recomposed

private theorem flat (fits : Fits t) (i : Fin 2) :
    Sources.flat (columnsOf (digits t)) i = (fun j : Fin (2^21) => t i j) := by
  fin_cases i
  · exact funext (split_z fits)
  · rfl

private theorem padded (fits : Fits t) (i : Fin 2) :
    entry (Sources.flat (columnsOf (digits t)) i) = t i := by
  rw [flat fits]
  refine Eq.trans ?_ (fits i).1
  funext j
  have positive : 0 < (root.shape i).blockLength * (root.shape i).innerDegree := by
    revert i
    decide
  have capacity : (root.shape i).blocks *
      ((root.shape i).blockLength * (root.shape i).innerDegree) = 2 ^ 21 := by
    revert i
    decide
  unfold entry Shape.pad
  simp only [Nat.div_lt_iff_lt_mul positive, capacity]
  by_cases h : j < 2^21 <;> simp only [h, ↓reduceDIte, ↓reduceIte] <;> rfl

variable {key : Keys} {q : Query} {g : Chunk 2}

private theorem of_weighted (verify : Bytes → Query → Bool)
    (fits : Fits t) (rows : ∀ i, row i (commit (key i) (t i)).1 = Query.rows q i)
    (eq : (∑ i, g i * mle (List.ofFn (Query.points q i)) (fun j => algebraMap B E (t i j))) =
      batch g (Query.claims q)) :
    RootRelation (pcs key verify) q g (digits t) := by
  have bound (i : Fin 2) : PCS.commit (pcs key verify) i (Sources.flat (columnsOf (digits t)) i) =
      some (Query.rows q i) := by
    change some (row i (commit (key i) (entry (Sources.flat (columnsOf (digits t)) i))).1) = _
    rw [padded fits, rows]
  refine RootRelation.mk (bound 1) (bound 0) ?_
  rw [trace_eq, batch_eq, lagrange_eq, lagrange_eq, padded fits, padded fits]
  rw [Fin.sum_univ_two, batch_eq] at eq
  exact eq

private theorem relation (verify : Bytes → Query → Bool)
    {β : ∀ i, Module.Basis (Fin (root.planes i)) Zq E}
    {st : root.Statement E} {ω : root.Weak} {reference : Fin 2 → Akita.Table}
    (opened : ω.Opens β factor (fun i => (root.fold i).sourceBound (root.shape i)) st t)
    (placed : Placed st (Query.points q)) (weight : st.weight = g)
    (value : st.value = batch g (Query.claims q)) (registered : st.key = key)
    (payload : ∀ i, row i (st.payload i) = Query.rows q i)
    (initial : ∀ i, st.payload i = (commit (key i) (reference i)).1)
    (fits : Fits reference)
    (good : ¬ ReferenceBad key ω (fun i => (commit (key i) (reference i)).2)) :
    RootRelation (pcs key verify) q g (digits reference) := by
  obtain ⟨rfl, committed⟩ := recommit opened registered initial fits good
  refine of_weighted verify fits (fun i => ?_) ?_
  · rw [committed, payload]
  · have eq := weighted opened placed
    rw [weight, value] at eq
    exact eq

end
end Whiteout.WBridge
