import TerminalTables
import TerminalLayout
import ClaimedSumModel
import CompressionDraws

open Aeneas Aeneas.Std Result nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalFactors

private theorem slotSum {n : ℕ} (f : Fin (n + 1) → K) :
    (∑ c, (if c.val < n then (1 : K) else 0) * f c) = ∑ i : Fin n, f i.castSucc := by
  rw [Fin.sum_univ_castSucc]
  simp

theorem ideal_tables {n : ℕ} (shape : layout.Layout) (ch : weights.Challenges) (rho : Slice ClaimRows.Coord)
    (size : shape.cells.val.length = n + 1)
    (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate n true ++ [false])
    (xi : ch.xi.val.length = n) (lam : ch.lambda.val.length = n)
    (beta : ch.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (matrices : Fin (n + 1) → Verifier.Matrices F) (depths : Fin n → ℕ)
    (freshXi freshLam : K) {a b : akita.requests.Word}
    (h : verifier.table_weights shape ch rho = .ok (a,b)) :
    let P := Production.params key matrices depths (TerminalLayout.forSlots shape size)
    let draw := ClaimedSumModel.challenges ch xi lam beta freshXi freshLam
    decode a = Verifier.checkAt P draw (rho.val.map decodeNative) ∧
    decode b = Verifier.sumAt P draw (rho.val.map decodeNative) := by
  obtain ⟨check, sum⟩ := table_weights h
  rw [tableSum_slots _ _ _ _ tags] at check sum
  let witness := (TerminalLayout.forSlots shape size).witness
  let point := rho.val.map decodeNative
  dsimp only
  simp only [Verifier.checkAt, Verifier.sumAt, Verifier.lookupWeight, Production.params, Verifier.Challenges.beta,
    Verifier.Challenges.xi, Verifier.Challenges.lam, ClaimedSumModel.challenges,
    decide_eq_true_eq]
  have reduction (f : Fin (n+1) → K) := slotSum f
  constructor
  · calc
      _ = ∑ i : Fin n, checkTerm ch rho (0 + i.val) (shape.cells.val[i.val]'(by omega)).witness := check
      _ = ∑ i : Fin n, (Fin.snoc (α := fun _ => K) (ClaimedSumModel.atDraw ch.xi.val xi) freshXi i.castSucc *
          Lib.eqEval ((List.ofFn (ClaimedSumModel.atDraw ch.beta.val beta)).take (witness i.castSucc).vars)
            (point.take (witness i.castSucc).vars) * (witness i.castSucc).selector point) := by
        apply Finset.sum_congr rfl
        intro i _
        have hi : i.val < ch.xi.val.length := xi.symm ▸ i.isLt
        rw [ClaimedSumModel.orderedDraws ch.beta.val beta]
        simp [checkTerm, ext, ClaimedSumModel.atDraw, cellSlice, witness, point,
          TerminalLayout.forSlots, TerminalLayout.production, TerminalLayout.slice, hi]
      _ = _ := (reduction (fun c => Fin.snoc (α := fun _ => K) (ClaimedSumModel.atDraw ch.xi.val xi) freshXi c *
        Lib.eqEval ((List.ofFn (ClaimedSumModel.atDraw ch.beta.val beta)).take (witness c).vars)
          (point.take (witness c).vars) * (witness c).selector point)).symm
  · calc
      _ = ∑ i : Fin n, sumTerm ch rho (0 + i.val) (shape.cells.val[i.val]'(by omega)).witness := sum
      _ = ∑ i : Fin n, Fin.snoc (α := fun _ => K) (ClaimedSumModel.atDraw ch.lambda.val lam) freshLam i.castSucc *
          (witness i.castSucc).selector point := by
        apply Finset.sum_congr rfl
        intro i _
        have hi : i.val < ch.lambda.val.length := lam.symm ▸ i.isLt
        simp [sumTerm, ext, ClaimedSumModel.atDraw, cellSlice, witness, point,
          TerminalLayout.forSlots, TerminalLayout.production, TerminalLayout.slice, hi]
      _ = _ := (reduction (fun c => Fin.snoc (α := fun _ => K) (ClaimedSumModel.atDraw ch.lambda.val lam) freshLam c *
        (witness c).selector point)).symm

def Equation {n : ℕ} {e : verifier.Evaluations} {shape st p}
    (o : TerminalGuards.Operands e shape st p)
    (size : shape.cells.val.length = n + 1)
    (xi : e.challenges.xi.val.length = n) (lam : e.challenges.lambda.val.length = n)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (matrices : Fin (n + 1) → Verifier.Matrices F) (depths : Fin n → ℕ)
    (freshXi freshLam : K) : Prop :=
    let P := Production.params key matrices depths (TerminalLayout.forSlots shape size)
    let draw := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
    let point := e.rho.val.map decodeNative
    let inv := Verifier.lowAt P point * ∑ k : Fin 4,
      Verifier.Challenges.psi (P := P) draw k * ext p.inverse_values.val k
    let scaled := Verifier.lowAt P point * ∑ k : Fin 4,
      Verifier.Challenges.psi (P := P) draw k * algebraMap F K (tau e.challenges.taus.val k) * ext p.inverse_values.val k
    decodeNative e.value = decodeNative p.witness_value *
      (decodeNative p.key_part + decodeNative o.matrices + decodeNative o.closed - Verifier.checkAt P draw point * inv) +
      Verifier.checkAt P draw point * scaled + Verifier.sumAt P draw point * inv

theorem main_equation {n : ℕ} {e : verifier.Evaluations} {shape st p}
    (o : TerminalGuards.Operands e shape st p)
    (size : shape.cells.val.length = n + 1)
    (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate n true ++ [false])
    (xi : e.challenges.xi.val.length = n) (lam : e.challenges.lambda.val.length = n)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (matrices : Fin (n + 1) → Verifier.Matrices F) (depths : Fin n → ℕ)
    (freshXi freshLam : K) :
    Equation o size xi lam beta key matrices depths freshXi freshLam := by
  have ⟨check, sum⟩ := ideal_tables shape e.challenges e.rho.deref size tags xi lam beta key matrices depths
    freshXi freshLam o.tableAt
  have ⟨inv, scaled⟩ := inverse_weights o.inverseAt
  have q := o.mainEquation
  rw [inv, scaled, low o, check, sum] at q
  have psi (k : Fin 4) : ext e.challenges.psi.val k.val =
      ClaimedSumModel.atDraw e.challenges.psi.val e.challenges.psi.property k := by
    simp [ext, ClaimedSumModel.atDraw]
  simp_rw [psi] at q
  simpa only [Equation, Verifier.lowAt, Verifier.Challenges.psi, ClaimedSumModel.challenges, alloc.vec.Vec.deref,
    Slice.from_val, Production.params, TerminalLayout.forSlots] using q

def Main (n : ℕ) (e : verifier.Evaluations) (shape : layout.Layout) (st : Slice Statement) (p : Proof) : Prop :=
  ∃ (o : TerminalGuards.Operands e shape st p) (size : shape.cells.val.length = n + 1)
    (xi : e.challenges.xi.val.length = n) (lam : e.challenges.lambda.val.length = n)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val),
    ∀ (key : ℕ → ℕ → ℕ → F) (matrices : Fin (n + 1) → Verifier.Matrices F) (depths : Fin n → ℕ)
      (freshXi freshLam : K), Equation o size xi lam beta key matrices depths freshXi freshLam

theorem of_read {st : Slice Statement} {shape slots fresh blocks post finish vk p e start times}
    (hl : ns_compress.layout st blocks = .ok (.Ok shape))
    (source : StartingShape.SourceRows st slots fresh)
    (trace : CompressionTrace.EvaluationTrace post finish vk st p shape e)
    (checked : verifier.Evaluations.check e start shape st p = .ok (.Ok times)) :
    Main slots.length e shape st p := by
  obtain ⟨o⟩ := TerminalGuards.checked checked
  have tags := TerminalLayout.slotTags hl source
  have size : shape.cells.val.length = slots.length + 1 := by simpa using congrArg List.length tags
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_, _,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,
    _, _, _, _, n, count, xi, lam, beta⟩ := trace
  have n' := source.tables n count
  exact ⟨o, size, xi.trans n', lam.trans n', beta, main_equation o size tags (xi.trans n') (lam.trans n') beta⟩

open Lean Elab Command in
run_cmd do
  let proofs := [``TerminalGuards.key, ``TerminalGuards.main, ``selector, ``equality, ``inverse_weights, ``table_weights, ``ideal_tables]
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for proof in proofs do
    let axioms ← liftCoreM <| collectAxioms proof
    let extra := axioms.toList.filter (!allowed.contains ·)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {proof}: {extra}"

end Nightstream.TerminalFactors
