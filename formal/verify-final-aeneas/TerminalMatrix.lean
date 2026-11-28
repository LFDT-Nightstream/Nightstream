import TerminalStatements
import TerminalClosedIdeal

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalMatrix

def which {n : ℕ} (pc : U64) (i : Fin (n+1)) : ℕ :=
  if i.val < n then i.val else pc.val - 1

private theorem activeCircuit {self : BoundedDepth} {iteration steps slots}
    (h : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots)) :
    steps.pc.val = 1 ∨ steps.pc.val = 2 := by
  unfold BoundedDepth.final_slots at h
  split at h
  · cases Result.ok.injEq.mp h
  obtain ⟨b, checked, h⟩ := returned h
  cases b with
  | false => cases Result.ok.injEq.mp h
  | true =>
    split at checked
    · rename_i eq; exact Or.inl (congrArg UScalar.val eq)
    · rename_i eq; exact Or.inr (congrArg UScalar.val eq)
    · cases Result.ok.injEq.mp checked

private theorem selected {self : BoundedDepth} {pc slots fresh out}
    (rows : TerminalStatements.Rows self pc slots fresh out) (active : pc.val = 1 ∨ pc.val = 2) :
    ∃ size : out.val.length = slots.val.length + 1, ∀ i : Fin (slots.val.length + 1),
      ∃ j : Usize, j.val = which pc i ∧ BoundedDepth.statement_rows self j =
        .ok (out.val.get (i.cast size.symm)).rows := by
  obtain ⟨running, last, built, runningRows, freshRow, _, _⟩ := rows
  have count : running.length = slots.val.length := by simpa using runningRows.length_eq.symm
  have size : out.val.length = slots.val.length + 1 := by simp [built, count]
  refine ⟨size, fun i => ?_⟩
  have nth : out.val.get (i.cast size.symm) = (running ++ [last])[i.val]'(by simpa [count] using i.isLt) := by
    have eq := congrArg (fun xs : List Statement => xs[i.val]?) built
    simpa only [List.get_eq_getElem, Fin.val_cast, List.getElem?_eq_getElem (by rw [size]; exact i.isLt : i.val < out.val.length),
      List.getElem?_eq_getElem (by simpa only [List.length_append, List.length_singleton, count] using i.isLt :
        i.val < (running ++ [last]).length), Option.some.injEq] using eq
  by_cases slot : i.val < slots.val.length
  · have ri : i.val < running.length := by omega
    obtain ⟨j, _, index, read, _⟩ := runningRows.get (i := i.val) (by simpa using slot) ri
    rw [nth, List.getElem_append_left ri]
    exact ⟨j, by simpa [which, slot] using index, read⟩
  · have endIndex : i.val = running.length := by have := i.isLt; omega
    rw [nth, List.getElem_append_right (le_of_eq endIndex.symm)]
    simp only [endIndex, Nat.sub_self, List.getElem_cons_zero]
    refine ⟨_, ?_, freshRow⟩
    simp only [which, slot, ↓reduceIte]
    rcases active with one | two
    · have val : pc = 1#u64 := UScalar.eq_of_val_eq one
      subst pc
      rw [UScalar.cast_val_eq]
      rw [show (U64.wrapping_sub 1#u64 1#u64).val = 0 by decide]
      have room : 0 < UScalar.size .Usize := (0#usize).hSize
      rw [UScalar.size_def] at room
      exact Nat.mod_eq_of_lt room
    · have val : pc = 2#u64 := UScalar.eq_of_val_eq two
      subst pc
      rw [UScalar.cast_val_eq]
      rw [show (U64.wrapping_sub 2#u64 1#u64).val = 1 by decide]
      have room : 1 < UScalar.size .Usize := (1#usize).hSize
      rw [UScalar.size_def] at room
      exact Nat.mod_eq_of_lt room

theorem fromStatements {self : BoundedDepth} {iteration steps slots fresh out}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok out) :
    ∃ size : out.val.length = slots.val.length + 1, ∀ i : Fin (slots.val.length + 1),
      ∃ j : Usize, j.val = which steps.pc i ∧ BoundedDepth.statement_rows self j =
        .ok (out.val.get (i.cast size.symm)).rows := by
  have h := selected (slots := slots.deref) (TerminalStatements.of_source built) (activeCircuit checked)
  have len : slots.deref.val.length = slots.val.length := by simp only [alloc.vec.Vec.deref, Slice.from_val]
  rw [len] at h
  exact h

private theorem widths {n : ℕ} {shape st size} (dims : TerminalLayout.MatrixInputs (n := n) st shape size)
    (key : ℕ → ℕ → ℕ → F) (matrices : Fin (n+1) → Verifier.Matrices F) (depths : Fin n → ℕ)
    (blocks : ∀ i, (matrices i).columns / 64 = (shape.cells.val.get (i.cast size.symm)).blocks.val)
    (values : Fin (n+1) → Verifier.ClaimValues F K) (taus : Fin 4 → F)
    (ch : Verifier.Challenges (Production.params key matrices depths (TerminalLayout.forSlots shape size)))
    (rho : List K) :
    let P := Production.params key (dims.matrices (fun i => (matrices i).entry)) depths (TerminalLayout.forSlots shape size)
    let Q := Production.params key matrices depths (TerminalLayout.forSlots shape size)
    Verifier.closedPart P values taus ch rho = Verifier.closedPart Q values taus ch rho := by
  let P := Production.params key (dims.matrices (fun i => (matrices i).entry)) depths (TerminalLayout.forSlots shape size)
  let Q := Production.params key matrices depths (TerminalLayout.forSlots shape size)
  unfold Verifier.closedPart
  apply Finset.sum_congr rfl
  intro i _
  have w : (P.shape i).blocks = (Q.shape i).blocks := (dims.blocks i).trans (blocks i).symm
  change _ * (_ * Algebra.prefixEquality _ (P.shape i).blocks _ + _) + _ =
    _ * (_ * Algebra.prefixEquality _ (Q.shape i).blocks _ + _) + _
  rw [w]
  rfl

private theorem compare (v w k m c m' check inv scaled sum : K)
    (guard : v = w * (k+m+c-check*inv) + check*scaled + sum*inv) :
    v = w * (k+m'+c-check*inv) + check*scaled + sum*inv ↔ w = 0 ∨ m = m' := by
  rw [guard, ← sub_eq_zero, show _ - _ = w*(m-m') by ring, mul_eq_zero, sub_eq_zero]

set_option maxHeartbeats 2000000 in
theorem production_iff {n : ℕ} {st : Slice Statement} {shape : layout.Layout} {p e}
    (o : TerminalGuards.Operands e shape st p)
    {start finish vk} (read : verifier.read_evaluations start vk st p shape = .ok (.Ok e,finish))
    (size : shape.cells.val.length = n + 1) (dims : TerminalLayout.MatrixInputs st shape size)
    (rows : (i : Fin (n+1)) → ClaimedSumReplay.Row (st.val.get (i.cast dims.statements.symm)))
    (xi : e.challenges.xi.val.length = n) (lam : e.challenges.lambda.val.length = n)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val)
    (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate n true ++ [false])
    (depths : Fin n → ℕ) (bounds : TerminalClosed.ProductionBounds shape size depths)
    (key : ℕ → ℕ → ℕ → F) (relations : ℕ → Verifier.Factored F) (pc : U64) (freshXi freshLam : K)
    (blocks : ∀ i : Fin (n+1), (relations (which pc i)).columns / 64 =
      (shape.cells.val.get (i.cast size.symm)).blocks.val) :
    let L := TerminalLayout.forSlots shape size
    let P := Production.params key (fun i => (relations (which pc i)).matrices) depths L
    let vf := Production.verifierData key relations (which pc) depths L (shape.inverse_vars.val - (shape.table_witness_vars.val+2))
    let cs := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
    let vals : Verifier.Statement P := fun i => (rows i).values
    let taus := fun k : Fin 4 => TerminalFactors.tau e.challenges.taus.val k
    let rho := e.rho.val.map decodeNative
    let inv := Verifier.lowAt P rho * ∑ k : Fin 4, Verifier.Challenges.psi (P:=P) cs k * TerminalFactors.ext p.inverse_values.val k
    let scaled := Verifier.lowAt P rho * ∑ k : Fin 4, Verifier.Challenges.psi (P:=P) cs k *
      algebraMap F K (taus k) * TerminalFactors.ext p.inverse_values.val k
    decodeNative e.value = decodeNative p.witness_value *
        (decodeNative p.key_part + vf.matrixPart vals cs rho + Verifier.closedPart P vals taus cs rho -
          Verifier.checkAt P cs rho * inv) + Verifier.checkAt P cs rho * scaled + Verifier.sumAt P cs rho * inv ↔
      decodeNative p.witness_value = 0 ∨ decodeNative o.matrices = Verifier.matrixTrue P vals cs rho := by
  let L := TerminalLayout.forSlots shape size
  let M := fun i : Fin (n+1) => (relations (which pc i)).matrices
  let values := fun i => (rows i).values
  let rho := e.rho.val.map decodeNative
  let cs := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
  let taus := fun k : Fin 4 => TerminalFactors.tau e.challenges.taus.val k
  let P := Production.params key M depths L
  have main := TerminalFactors.main_equation o size tags xi lam beta key M depths freshXi freshLam
  dsimp only [TerminalFactors.Equation] at main
  have closed := TerminalClosed.closedPart o.madeUses o.closedAt size dims rows xi lam beta key
    (fun i => (M i).entry) depths freshXi freshLam tags bounds
  let P₀ := Production.params key (dims.matrices (fun i => (M i).entry)) depths L
  simp only [alloc.vec.Vec.deref, Slice.from_val] at closed
  change decodeNative o.closed = Verifier.closedPart P₀ values taus cs rho at closed
  have same := widths dims key M depths blocks values taus cs rho
  change Verifier.closedPart P₀ values taus cs rho = Verifier.closedPart P values taus cs rho at same
  have result := closed.trans same
  dsimp only
  have matrix := Production.verifierData_matrixSpec key relations (which pc) depths L
    (shape.inverse_vars.val - (shape.table_witness_vars.val+2)) values cs rho (SumcheckGame.pointLength read)
  erw [matrix]
  rw [result] at main
  exact compare _ _ _ _ _ _ _ _ _ _ main

open Lean Elab Command in
run_cmd do
  for (theoremName, sources) in [
    (``fromStatements, [``BoundedDepth.final_slots, ``BoundedDepth.compression_statements]),
    (``production_iff, [``TerminalClosed.closedPart, ``TerminalFactors.main_equation, ``SumcheckGame.pointLength])] do
    let mut allowed := [``propext, ``Classical.choice, ``Quot.sound]
    for source in sources do
      allowed := allowed ++ (← liftCoreM <| collectAxioms source).toList
    let deps ← liftCoreM <| collectAxioms theoremName
    let extra := deps.toList.filter (!allowed.contains ·)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {theoremName}: {extra}"

end Nightstream.TerminalMatrix
