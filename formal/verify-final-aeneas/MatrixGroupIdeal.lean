import MatrixRowIdentity

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.MatrixDispatch

def idealSlot (R : Verifier.Factored F) (delta : K) (rho beta : List K) (s : ℕ) : K :=
  Verifier.slotValue 64 (R.columns / 64) beta R.ratio
    (Algebra.conjugate 64 (Algebra.lanes 64 delta (Lib.eqAt (rho.take 6)))) (R.start s) (R.width s)

def matrixRow (R : Verifier.Factored F) (omega delta : K) (rho beta : List K) (row : ℕ) : K :=
  Verifier.weightedRow R row 4 (fun m => omega ^ (18 + 1 + m)) (idealSlot R delta rho beta)

def rowContribution (rel : ℕ → Verifier.Factored F) (omega delta : K) (rho : List K)
    (rows : StatementRows) (beta : List K) (term : Payload) : K :=
  let R := rel rows.index.val
  term.1 * ∑ row ∈ Finset.range R.rows, Lib.eqAt term.2 row * matrixRow R omega delta rho beta row

theorem groupRows (rel : ℕ → Verifier.Factored F) (omega delta : K) (rho : List K)
    (rows : StatementRows) (beta : List K) (terms : List Payload) :
    let R := rel rows.index.val
    (∑ row ∈ Finset.range R.rows, Verifier.rowWeight terms row * matrixRow R omega delta rho beta row) =
      (terms.map (rowContribution rel omega delta rho rows beta)).sum := by
  dsimp only
  simp only [Verifier.rowWeight_eq]
  rw [Verifier.sum_list_mul]
  apply congrArg List.sum
  apply List.map_congr_left
  intro t _
  unfold rowContribution
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => mul_assoc _ _ _

def groupTotal (st : Slice Statement) (u : weights.Uses) (rel : ℕ → Verifier.Factored F)
    (omega delta : K) (rho : List K) (g : Batch) : K :=
  (pairAt st u g.1).elim 0 fun (s,c) =>
    let R := rel s.rows.index.val
    ∑ row ∈ Finset.range R.rows, Verifier.rowWeight g.2 row *
      matrixRow R omega delta rho (c.point.val.map decodeNative) row

theorem groupTotal_sum (st : Slice Statement) (u : weights.Uses) (rel : ℕ → Verifier.Factored F)
    (omega delta : K) (rho : List K) (gs : List Batch) :
    (gs.map (groupTotal st u rel omega delta rho)).sum =
      tally (physicalWeight st u (rowContribution rel omega delta rho)) gs := by
  unfold tally
  apply congrArg List.sum
  apply List.map_congr_left
  intro g _
  cases hx : pairAt st u g.1 with
  | none =>
    have f : physicalWeight st u (rowContribution rel omega delta rho) g.1 = fun _ => 0 := by
      funext t; simp [physicalWeight, hx]
    simp [groupTotal, hx, f]
  | some pair =>
    rcases pair with ⟨s,c⟩
    have f : physicalWeight st u (rowContribution rel omega delta rho) g.1 =
        rowContribution rel omega delta rho s.rows (c.point.val.map decodeNative) := by
      funext t; simp [physicalWeight, hx]
    simpa only [groupTotal, f, hx, Option.elim_some] using
      groupRows rel omega delta rho s.rows (c.point.val.map decodeNative) g.2

theorem idealGroups {n : ℕ} {st : Slice Statement} {shape : layout.Layout} {e : verifier.Evaluations} {p}
    (o : TerminalGuards.Operands e shape st p) (pass : PhysicalPass st o.uses e.challenges o.matrices)
    (size : shape.cells.val.length = n+1) (order : st.val.length = n+1)
    (rows : (i : Fin (n+1)) → ClaimedSumReplay.Row (st.val.get (i.cast order.symm)))
    (xi : e.challenges.xi.val.length = n) (lam : e.challenges.lambda.val.length = n)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (rel : ℕ → Verifier.Factored F) (depths : Fin n → ℕ) (freshXi freshLam : K) :
    let which := fun (i : Fin (n+1)) => (st.val.get (i.cast order.symm)).rows.index.val
    let P := Production.params key (fun i => (rel (which i)).matrices) depths (TerminalLayout.forSlots shape size)
    let cs := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
    let rho := e.rho.val.map decodeNative
    let group := groupTotal st o.uses rel (decodeNative e.challenges.omega) (decodeNative e.challenges.delta) rho
    ∃ gs : alloc.vec.Vec Group, weights.matrix.groups st o.uses = .ok gs ∧
      ((gs.val.map batch).map group).sum = Verifier.matrixTrue P (fun i => (rows i).values) cs rho := by
  dsimp only
  let which := fun i : Fin (n+1) => (st.val.get (i.cast order.symm)).rows.index.val
  let P := Production.params key (fun i => (rel (which i)).matrices) depths (TerminalLayout.forSlots shape size)
  let cs := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
  let rho := e.rho.val.map decodeNative
  let f := rowContribution rel (decodeNative e.challenges.omega) (decodeNative e.challenges.delta) rho
  obtain ⟨count, gs, _, built, _, _, cover⟩ := pass
  refine ⟨gs, built, (groupTotal_sum _ _ _ _ _ _ _).trans ((cover f).trans ?_)⟩
  let atClaim (i : Fin (n+1)) := Verifier.claimPass P rel which cs rho i
    ((Verifier.uses P cs rho i).coefficient, (rows i).values.point)
  have equal : List.zipWith (itemWeight f) st.val o.uses.claims.val = List.ofFn atClaim := by
    apply List.ext_getElem
    · simp [← count, order]
    · intro j _ bound
      have jn : j < n+1 := by simpa only [List.length_ofFn] using bound
      let i : Fin (n+1) := ⟨j,jn⟩
      let s := st.val.get (i.cast order.symm)
      have ju : j < o.uses.claims.val.length := by omega
      let u := o.uses.claims.val[j]
      have useAt := congrArg (fun xs => xs[j]?) (TerminalKey.uses_claims o.madeUses)
      have cell : j < shape.cells.val.length := by omega
      simp only [List.getElem?_map, List.getElem?_eq_getElem ju, Option.map_some, List.getElem?_ofFn,
        dite_eq_left cell, alloc.vec.Vec.deref, Slice.from_val] at useAt
      have uses : TerminalKey.useAt u = TerminalKey.cellUse rho (decodeNative e.challenges.mu ^ j)
          (shape.cells.val.get (i.cast size.symm)) := Option.some.inj useAt
      have coeff := congrArg Algebra.Use.coefficient uses
      have point := congrArg Algebra.Use.point uses
      change decodeNative u.coefficient = (Verifier.uses P cs rho i).coefficient at coeff
      change u.point.val.map decodeNative = (Verifier.uses P cs rho i).point at point
      have claim := (rows i).claim
      have eq : s.claim = (rows i).ce := Result.ok.injEq.mp claim
      simp only [List.getElem_zipWith, List.getElem_ofFn]
      change itemWeight f s u = atClaim i
      change decodeNative u.coefficient * _ = _
      simp only [atClaim, Verifier.claimPass, payload]
      rw [coeff, point, eq]
      rfl
  rw [equal, show (List.ofFn atClaim).sum = ∑ i, atClaim i by rw [Fin.sum_univ_def, List.ofFn_eq_map]]
  exact Finset.sum_congr rfl fun i _ => Verifier.claimPass_eq P rel which cs rho (fun j => (rows j).values) i rfl

def IdealWeights (n : ℕ) (st : Slice Statement) (shape : layout.Layout) (e : verifier.Evaluations)
    (u : weights.Uses) (rel : ℕ → Verifier.Factored F) : Prop :=
  ∃ (size : shape.cells.val.length = n+1) (order : st.val.length = n+1)
    (rows : (i : Fin (n+1)) → ClaimedSumReplay.Row (st.val.get (i.cast order.symm)))
    (xi : e.challenges.xi.val.length = n) (lam : e.challenges.lambda.val.length = n)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val),
    ∀ (key : ℕ → ℕ → ℕ → F) (depths : Fin n → ℕ) (freshXi freshLam : K),
      let which := fun (i : Fin (n+1)) => (st.val.get (i.cast order.symm)).rows.index.val
      let P := Production.params key (fun i => (rel (which i)).matrices) depths (TerminalLayout.forSlots shape size)
      let cs := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
      let rho := e.rho.val.map decodeNative
      let group := groupTotal st u rel (decodeNative e.challenges.omega) (decodeNative e.challenges.delta) rho
      ∃ gs : alloc.vec.Vec Group, weights.matrix.groups st u = .ok gs ∧
        ((gs.val.map batch).map group).sum =
          Verifier.matrixTrue P (fun i => (rows i).values) cs rho

end Nightstream.MatrixDispatch
