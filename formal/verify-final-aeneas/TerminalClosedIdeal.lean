import TerminalClosed
import TerminalCounts
import TerminalKey
import TerminalLayout
import ClaimedSumReplay

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalClosed

def witnessAt (P : Verifier.Params F K) (st : Verifier.Statement P) (ch : Verifier.Challenges P)
    (rho : List K) (i : Fin P.claims) : K :=
  (Verifier.uses P ch rho i).coefficient *
    ((∑ h ∈ Finset.range P.lanes, Verifier.laneForm P ch rho h * Verifier.evalLanes P st ch i h) *
      Algebra.prefixEquality (Verifier.uses P ch rho i).point (P.shape i).blocks
        ((st i).point.drop P.laneVars) +
      Verifier.Challenges.omega (P := P) ch ^ P.equations * ∑ j ∈ Finset.range (P.shape i).publicCells,
        Lib.eqAt (rho.take (P.shape i).witness.vars) j * Verifier.Challenges.gamma (P := P) ch ^ j)

private theorem useAtIndex {shape : layout.Layout} {ch : weights.Challenges} {rho : Slice TerminalKey.Coord}
    {uses : weights.Uses} {u : weights.Use} (made : weights.Uses.new shape ch rho = .ok uses)
    (i : Fin shape.cells.val.length) (read : uses.claims.val[i.val]? = some u) :
    TerminalKey.useAt u = TerminalKey.cellUse (rho.val.map decodeNative) (decodeNative ch.mu ^ i.val)
      (shape.cells.val.get i) := by
  have eq := congrArg (fun l => l[i.val]?) (TerminalKey.uses_claims made)
  simp [List.getElem?_map, read, i.isLt] at eq
  exact eq

theorem rowWitness {n : ℕ} {st : Slice Statement} {shape : layout.Layout} {ch : weights.Challenges}
    {uses : weights.Uses} {rho : Slice TerminalKey.Coord} (made : weights.Uses.new shape ch rho = .ok uses)
    (size : shape.cells.val.length = n + 1) (dims : TerminalLayout.MatrixInputs st shape size)
    (rows : (i : Fin (n+1)) → ClaimedSumReplay.Row (st.val.get (i.cast dims.statements.symm)))
    (xi : ch.xi.val.length = n) (lam : ch.lambda.val.length = n) (beta : ch.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (entries : Fin (n+1) → ℕ → ℕ → ℕ → F) (depths : Fin n → ℕ) (freshXi freshLam : K)
    (i : Fin (n+1)) {u : weights.Use} (read : uses.claims.val[i.val]? = some u) :
    let P := Production.params key (dims.matrices entries) depths (TerminalLayout.forSlots shape size)
    let cs := ClaimedSumModel.challenges ch xi lam beta freshXi freshLam
    witness ch rho uses.form (rows i).ce (shape.cells.val.get (i.cast size.symm)) u =
      witnessAt P (fun j => (rows j).values) cs (rho.val.map decodeNative) i := by
  dsimp only
  let cell := shape.cells.val.get (i.cast size.symm)
  let point := rho.val.map decodeNative
  let w := (rows i).ce.r.val.map decodeNative
  have matched := useAtIndex made (i.cast size.symm) read
  have coeff := congrArg Algebra.Use.coefficient matched
  have pt := congrArg Algebra.Use.point matched
  have bl := congrArg Algebra.Use.blocks matched
  change decodeNative u.coefficient = decodeNative ch.mu ^ i.val * (TerminalLayout.slice cell.witness).selector point at coeff
  change u.point.val.map decodeNative = (point.take cell.witness.vars.val).drop 6 at pt
  change u.blocks.val = cell.blocks.val at bl
  have lanes : (∑ h ∈ Finset.range 64, TerminalPadding.formAt uses.form h *
      (decodeNative ch.omega ^ 18 * Algebra.conjugate 64 (Lib.eqAt (w.take 6)) h)) =
      ∑ h ∈ Finset.range 64, Algebra.lanes 64 (decodeNative ch.delta) (Lib.eqAt (point.take 6)) h *
        (decodeNative ch.omega ^ 18 * Algebra.conjugate 64 (Lib.eqAt (w.take 6)) h) := by
    refine Finset.sum_congr rfl fun h mem => ?_
    exact congrArg (· * _) (TerminalKey.formFromUses made h (Finset.mem_range.mp mem))
  unfold witness TerminalPadding.padding
  rw [lanes, coeff, pt, bl, (rows i).matrices, (rows i).publicCells, List.map_take]
  change _ = _ * (_ * Algebra.prefixEquality _ ((dims.dimensions i).columns.val / 64) _ + _)
  rw [dims.blocks i]
  rfl

inductive CountRows (shape : layout.Layout) (ch : weights.Challenges) (rho : Slice TerminalKey.Coord) :
    ℕ → Usize → List K → Prop
  | stop {k} : CountRows shape ch rho shape.cells.val.length k []
  | step {j k k' v vs} (inside : j < shape.cells.val.length) (current : counts ch rho shape.cells.val[j] k k' v)
      (tail : CountRows shape ch rho (j+1) k' vs) : CountRows shape ch rho j k (v :: vs)

private theorem splitRows {n : ℕ} {st : Slice Statement} {shape : layout.Layout} {ch : weights.Challenges}
    {uses : weights.Uses} {rho : Slice TerminalKey.Coord} (made : weights.Uses.new shape ch rho = .ok uses)
    (size : shape.cells.val.length = n + 1) (dims : TerminalLayout.MatrixInputs st shape size)
    (rows : (i : Fin (n+1)) → ClaimedSumReplay.Row (st.val.get (i.cast dims.statements.symm)))
    (xi : ch.xi.val.length = n) (lam : ch.lambda.val.length = n) (beta : ch.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (entries : Fin (n+1) → ℕ → ℕ → ℕ → F) (depths : Fin n → ℕ) (freshXi freshLam : K)
    {j k vs} (run : Rows st shape ch uses rho j k vs) :
    let P := Production.params key (dims.matrices entries) depths (TerminalLayout.forSlots shape size)
    let cs := ClaimedSumModel.challenges ch xi lam beta freshXi freshLam
    let values := List.ofFn (witnessAt P (fun l => (rows l).values) cs (rho.val.map decodeNative))
    ∃ ts, CountRows shape ch rho j k ts ∧ vs.sum = (values.drop j).sum + ts.sum := by
  let P := Production.params key (dims.matrices entries) depths (TerminalLayout.forSlots shape size)
  let cs := ClaimedSumModel.challenges ch xi lam beta freshXi freshLam
  let val := witnessAt P (fun l => (rows l).values) cs (rho.val.map decodeNative)
  let values := List.ofFn val
  change ∃ ts : List K, CountRows shape ch rho j k ts ∧ vs.sum = (values.drop j).sum + ts.sum
  have length : values.length = n + 1 := List.length_ofFn
  have lenUse := congrArg List.length (TerminalKey.uses_claims made)
  simp only [List.length_map, List.length_ofFn] at lenUse
  induction run with
  | @stop i k stop =>
    have done : i = shape.cells.val.length := by
      rcases stop with a | b | c
      · exact a.trans (dims.statements.trans size.symm)
      · exact b
      · exact c.trans lenUse
    subst i
    exact ⟨[], .stop, by rw [List.drop_eq_nil_of_le (by omega : values.length ≤ shape.cells.val.length)]; simp⟩
  | @step i k k' v vs head tail ih =>
    obtain ⟨ts, counted, equation⟩ := ih
    obtain ⟨s, cell, u, ce, t, stAt, cellAt, useAt, claim, count, row⟩ := head
    obtain ⟨inside, cellEq⟩ := List.getElem?_eq_some_iff.mp cellAt
    let l : Fin (n+1) := ⟨i.val, by omega⟩
    have sEq : (st.val.get (l.cast dims.statements.symm)) = s := (List.getElem?_eq_some_iff.mp stAt).choose_spec
    have ceEq : (rows l).ce = ce := Result.ok.injEq.mp (((rows l).claim).symm.trans (sEq ▸ claim))
    have hv := rowWitness made size dims rows xi lam beta key entries depths freshXi freshLam l useAt
    rw [ceEq, show shape.cells.val.get (l.cast size.symm) = cell from cellEq] at hv
    change witness ch rho uses.form ce cell u = val l at hv
    rw [hv] at row
    have atValue : values[i.val]'(by omega) = val l := List.getElem_ofFn ..
    refine ⟨t :: ts, .step inside (cellEq ▸ count) counted, ?_⟩
    rw [List.drop_eq_getElem_cons (by omega : i.val < values.length), List.sum_cons, List.sum_cons, List.sum_cons,
      equation, row, atValue]
    ring

theorem splitPart {n : ℕ} {st : Slice Statement} {shape : layout.Layout} {ch : weights.Challenges}
    {uses : weights.Uses} {rho : Slice TerminalKey.Coord} {out : TerminalKey.Coord}
    (made : weights.Uses.new shape ch rho = .ok uses) (run : weights.closed_part st shape ch uses rho = .ok (.Ok out))
    (size : shape.cells.val.length = n + 1) (dims : TerminalLayout.MatrixInputs st shape size)
    (rows : (i : Fin (n+1)) → ClaimedSumReplay.Row (st.val.get (i.cast dims.statements.symm)))
    (xi : ch.xi.val.length = n) (lam : ch.lambda.val.length = n) (beta : ch.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (entries : Fin (n+1) → ℕ → ℕ → ℕ → F) (depths : Fin n → ℕ) (freshXi freshLam : K) :
    let P := Production.params key (dims.matrices entries) depths (TerminalLayout.forSlots shape size)
    let cs := ClaimedSumModel.challenges ch xi lam beta freshXi freshLam
    ∃ ts, CountRows shape ch rho 0 0#usize ts ∧ decodeNative out =
      (∑ i, witnessAt P (fun l => (rows l).values) cs (rho.val.map decodeNative) i) + ts.sum := by
  obtain ⟨vs, trace, eq⟩ := of_success run
  obtain ⟨ts, source, sum⟩ := splitRows made size dims rows xi lam beta key entries depths freshXi freshLam trace
  exact ⟨ts, source, eq.trans (by simpa only [List.drop_zero, List.sum_ofFn] using sum)⟩

theorem sourceTableSum {n : ℕ} {shape : layout.Layout} {ch : weights.Challenges} {rho : Slice TerminalKey.Coord}
    (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate n true ++ [false])
    {j k ts} (run : CountRows shape ch rho j k ts) (index : k.val = min j n) :
    ts.sum = ((List.ofFn (tableRow shape ch (rho.val.map decodeNative))).drop j).sum := by
  let terms := List.ofFn (tableRow shape ch (rho.val.map decodeNative))
  have length : terms.length = shape.cells.val.length := List.length_ofFn
  have size : shape.cells.val.length = n + 1 := by simpa using congrArg List.length tags
  change ts.sum = (terms.drop j).sum
  induction run with
  | stop => rw [List.drop_eq_nil_of_le length.le]
  | @step i k k' v vs inside counted tail ih =>
    let l : Fin shape.cells.val.length := ⟨i, inside⟩
    have tag := tagAt tags l
    have here : terms[i]'(length.symm ▸ inside) = tableRow shape ch (rho.val.map decodeNative) l := List.getElem_ofFn ..
    rw [List.drop_eq_getElem_cons (by omega : i < terms.length), List.sum_cons, List.sum_cons, here]
    change counts ch rho (shape.cells.val.get l) k k' v at counted
    cases eq : (shape.cells.val.get l).table with
    | none =>
      simp only [counts, eq] at counted
      obtain ⟨rfl, rfl⟩ := counted
      rw [eq] at tag
      have outside : n ≤ i := by simpa [l] using (decide_eq_false_iff_not.mp tag.symm)
      rw [ih (by omega)]
      simp only [tableRow, eq]
    | some pair =>
      obtain ⟨b,s⟩ := pair
      simp only [counts, eq] at counted
      obtain ⟨lam, v', atLam, value, next, rfl⟩ := counted
      rw [eq] at tag
      have active : i < n := of_decide_eq_true tag.symm
      have equal : k.val = i := index.trans (Nat.min_eq_left active.le)
      have read : TerminalFactors.ext ch.lambda.val i = decodeNative lam := by simp [TerminalFactors.ext, ← equal, atLam]
      rw [ih (by omega), (TerminalCounts.checked value).1]
      simp only [tableRow, eq, show l.val = i from rfl, read]

theorem sourcePoles {shape : layout.Layout} {ch : weights.Challenges} {rho : Slice TerminalKey.Coord}
    {j k ts} (run : CountRows shape ch rho j k ts) :
    ∀ (i : Fin shape.cells.val.length), j ≤ i.val → ∀ {b s}, (shape.cells.val.get i).table = some (b,s) →
      ∀ k : Fin 4, ∀ v < 2*b.val+1, TerminalFactors.tau ch.taus.val k.val ≠ Verifier.tableValue (F := F) b.val v := by
  induction run with
  | stop => intro i bound; omega
  | @step j k k' v vs inside current tail ih =>
    intro i after b s selected
    by_cases eq : j = i.val
    · subst j
      change counts ch rho (shape.cells.val.get i) k k' v at current
      simp only [counts, selected] at current
      obtain ⟨_, _, _, read, _, _⟩ := current
      exact (TerminalCounts.checked read).2
    · exact ih i (by omega) selected

def NoTablePoles (P : Verifier.Params F K) (taus : Fin P.lookups → F) : Prop :=
  ∀ c, (P.shape c).lookup = true → ∀ k, ∀ v < 2*(P.shape c).bound+1,
    taus k ≠ Verifier.tableValue (F := F) (P.shape c).bound v

theorem productionPoles {n : ℕ} {shape : layout.Layout} {ch : weights.Challenges} {rho : Slice TerminalKey.Coord}
    (size : shape.cells.val.length = n+1) {k ts} (run : CountRows shape ch rho 0 k ts)
    (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate n true ++ [false])
    (key : ℕ → ℕ → ℕ → F) (matrices : Fin (n+1) → Verifier.Matrices F) (depths : Fin n → ℕ)
    (bounds : ProductionBounds shape size depths) :
    let P := Production.params key matrices depths (TerminalLayout.forSlots shape size)
    NoTablePoles P (fun k => TerminalFactors.tau ch.taus.val k) := by
  dsimp only
  intro i table
  let l : Fin shape.cells.val.length := i.cast size.symm
  have active : decide (l.val < n) = true := table
  have tag := (tagAt tags l).trans active
  cases found : (shape.cells.val.get l).table with
  | none => rw [found] at tag; cases tag
  | some pair =>
    obtain ⟨b,s⟩ := pair
    have poles := sourcePoles run l (Nat.zero_le _) found
    have eq : b.val = Production.bound depths i := bounds l b s found
    rw [eq] at poles
    exact poles

private theorem reindex {a b : ℕ} (len : a = b) (f : Fin a → K) (g : Fin b → K)
    (eq : ∀ i, f i = g (i.cast len)) : ∑ i, f i = ∑ j, g j := by
  subst b
  exact Finset.sum_congr rfl fun i _ => eq i

theorem closedPart {n : ℕ} {st : Slice Statement} {shape : layout.Layout} {ch : weights.Challenges}
    {uses : weights.Uses} {rho : Slice TerminalKey.Coord} {out : TerminalKey.Coord}
    (made : weights.Uses.new shape ch rho = .ok uses) (run : weights.closed_part st shape ch uses rho = .ok (.Ok out))
    (size : shape.cells.val.length = n + 1) (dims : TerminalLayout.MatrixInputs st shape size)
    (rows : (i : Fin (n+1)) → ClaimedSumReplay.Row (st.val.get (i.cast dims.statements.symm)))
    (xi : ch.xi.val.length = n) (lam : ch.lambda.val.length = n) (beta : ch.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (entries : Fin (n+1) → ℕ → ℕ → ℕ → F) (depths : Fin n → ℕ) (freshXi freshLam : K)
    (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate n true ++ [false])
    (bounds : ProductionBounds shape size depths) :
    let P := Production.params key (dims.matrices entries) depths (TerminalLayout.forSlots shape size)
    let cs := ClaimedSumModel.challenges ch xi lam beta freshXi freshLam
    decodeNative out = Verifier.closedPart P (fun i => (rows i).values) (fun k => TerminalFactors.tau ch.taus.val k)
      cs (rho.val.map decodeNative) := by
  obtain ⟨ts, read, eq⟩ := splitPart made run size dims rows xi lam beta key entries depths freshXi freshLam
  have count := sourceTableSum tags read (by rfl)
  rw [List.drop_zero, List.sum_ofFn] at count
  let P := Production.params key (dims.matrices entries) depths (TerminalLayout.forSlots shape size)
  let cs := ClaimedSumModel.challenges ch xi lam beta freshXi freshLam
  let r := rho.val.map decodeNative
  let target (i : Fin (n+1)) := Verifier.lookupWeight P i * ((P.shape i).counts.selector r *
    ∑ v ∈ Finset.range (2*(P.shape i).bound+1), Lib.eqAt (r.take (P.shape i).counts.vars) v *
      Verifier.countWeights P (fun k => TerminalFactors.tau ch.taus.val k) cs i v)
  have total := reindex size (tableRow shape ch r) target (fun i => productionTable shape ch r size tags xi lam beta key
    (dims.matrices entries) depths freshXi freshLam bounds (i.cast size))
  rw [eq, count, total]
  exact Finset.sum_add_distrib.symm

open NightstreamFPrime.Export.BoundedDepth.CompressionSponge (Claim)

def TypedPart (st : Slice Statement) (slots : List (ClaimRows.CE × U64)) (typed : List Claim)
    (p : Proof) (shape : layout.Layout) (e : verifier.Evaluations) : Prop :=
  ∃ (o : TerminalGuards.Operands e shape st p) (size : shape.cells.val.length = slots.length + 1)
    (dims : TerminalLayout.MatrixInputs st shape size)
    (rows : (i : Fin (slots.length + 1)) → ClaimedSumReplay.Row (st.val.get (i.cast dims.statements.symm)))
    (initial : ClaimRows.Coord) (xi : e.challenges.xi.val.length = slots.length)
    (lam : e.challenges.lambda.val.length = slots.length)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val),
    claimed_sum st e.challenges = .ok initial ∧ (∀ i, ∃ c, typed[i.val]? = some c ∧ (rows i).Encodes c) ∧
    ∀ (key : ℕ → ℕ → ℕ → F) (entries : Fin (slots.length + 1) → ℕ → ℕ → ℕ → F) (freshXi freshLam : K),
      let P := Production.params key (dims.matrices entries) (fun i => (slots.get i).2.val) (TerminalLayout.forSlots shape size)
      let ch := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
      let values := fun i => (rows i).values
      let first := Verifier.claimedSum P values ch
      decodeNative initial = first ∧ SumcheckGame.Runs 6 rfl P.witnessVars p.rounds.val e.rho.val first
        (decodeNative e.value) ∧
        decodeNative o.closed = (∑ i, witnessAt P values ch (e.rho.val.map decodeNative) i) +
          ∑ i, tableRow shape e.challenges (e.rho.val.map decodeNative) i ∧
        (ProductionBounds shape size (fun j => (slots.get j).2.val) →
          decodeNative o.closed = Verifier.closedPart P values (fun k => TerminalFactors.tau e.challenges.taus.val k)
            ch (e.rho.val.map decodeNative) ∧ NoTablePoles P (fun k => TerminalFactors.tau e.challenges.taus.val k))

theorem of_typed {st slots typed p shape e} (source : ClaimedSumReplay.IdealStart st slots typed p shape e)
    (o : TerminalGuards.Operands e shape st p) (size : shape.cells.val.length = slots.length + 1)
    (dims : TerminalLayout.MatrixInputs st shape size)
    (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate slots.length true ++ [false]) : TypedPart st slots typed p shape e := by
  obtain ⟨order, rows, initial, xi, lam, beta, fromSource, encodes, run⟩ := source
  refine ⟨o, size, dims, rows, initial, xi, lam, beta, fromSource, encodes, ?_⟩
  intro key entries f g
  let L := TerminalLayout.forSlots shape size
  obtain ⟨same, checked⟩ := run key (dims.matrices entries) L.witness L.counts f g
  refine ⟨same, checked, ?_⟩
  obtain ⟨ts, computed, sum⟩ := splitPart o.madeUses o.closedAt size dims rows xi lam beta key entries
    (fun i => (slots.get i).2.val) f g
  have count := sourceTableSum tags computed (by rfl)
  rw [List.drop_zero, List.sum_ofFn] at count
  constructor
  · simp only [alloc.vec.Vec.deref, Slice.from_val] at sum count
    rw [sum, count]
    congr 1
  · intro bounds
    have eq := closedPart o.madeUses o.closedAt size dims rows xi lam beta key entries
      (fun i => (slots.get i).2.val) f g tags bounds
    refine ⟨?_, productionPoles size computed tags key (dims.matrices entries) _ bounds⟩
    simp only [alloc.vec.Vec.deref, Slice.from_val] at eq
    rw [eq]
    congr 1

end Nightstream.TerminalClosed
