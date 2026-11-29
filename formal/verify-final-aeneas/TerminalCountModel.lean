import TerminalLookup

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalClosed

def fieldReciprocal {E : Type} [Field E] (x : E) : E := 1 / x

def tableAt (ch : weights.Challenges) (rho : List K) (lam : K) (bound : U64) (s : layout.CellSlice) : K :=
  (TerminalLayout.slice s).selector rho * ∑ v ∈ Finset.range (2 * bound.val + 1),
    Lib.eqAt (rho.take s.vars.val) v * (-(lam * ∑ k : Fin 4, TerminalFactors.ext ch.psi.val k *
      algebraMap F K (fieldReciprocal (TerminalFactors.tau ch.taus.val k - Verifier.tableValue bound.val v))))

def tableRow (shape : layout.Layout) (ch : weights.Challenges) (rho : List K) (i : Fin shape.cells.val.length) : K :=
  match (shape.cells.val.get i).table with
  | none => 0
  | some (b, s) => tableAt ch rho (TerminalFactors.ext ch.lambda.val i.val) b s

theorem tagAt {n : ℕ} {cs : List layout.Cells}
    (tags : cs.map (fun c => c.table.isSome) = List.replicate n true ++ [false]) (i : Fin cs.length) :
    (cs.get i).table.isSome = decide (i.val < n) := by
  have member := congrArg (fun l : List Bool => l[i.val]?) tags
  simp only [List.getElem?_map, List.getElem?_eq_getElem i.isLt, Option.map_some] at member
  by_cases lt : i.val < n
  · simp [List.getElem?_append, lt] at member
    simpa [lt] using member
  · have len : cs.length = n+1 := by simpa using congrArg List.length tags
    have eq : i.val = n := by omega
    simp [eq] at member
    simpa [eq] using member

def ProductionBounds {n : ℕ} (shape : layout.Layout) (size : shape.cells.val.length = n + 1)
    (depths : Fin n → ℕ) : Prop :=
  ∀ (i : Fin shape.cells.val.length) (b : U64) (s : layout.CellSlice),
    (shape.cells.val.get i).table = some (b, s) → b.val = Production.bound depths (i.cast size)

theorem productionTable {n : ℕ} (shape : layout.Layout) (ch : weights.Challenges) (rho : List K)
    (size : shape.cells.val.length = n+1)
    (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate n true ++ [false])
    (xi : ch.xi.val.length = n) (lam : ch.lambda.val.length = n) (beta : ch.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (matrices : Fin (n+1) → Verifier.Matrices F) (depths : Fin n → ℕ) (freshXi freshLam : K)
    (bounds : ProductionBounds shape size depths) (i : Fin (n+1)) :
    let P := Production.params key matrices depths (TerminalLayout.forSlots shape size)
    let cs := ClaimedSumModel.challenges ch xi lam beta freshXi freshLam
    tableRow shape ch rho (i.cast size.symm) = Verifier.lookupWeight P i * ((P.shape i).counts.selector rho *
      ∑ v ∈ Finset.range (2*(P.shape i).bound+1), Lib.eqAt (rho.take (P.shape i).counts.vars) v *
        Verifier.countWeights P (fun k => TerminalFactors.tau ch.taus.val k) cs i v) := by
  let l := i.cast size.symm
  have tag := tagAt tags l
  dsimp only
  cases eq : (shape.cells.val.get l).table with
  | none =>
    rw [eq] at tag
    have outside : ¬i.val < n := decide_eq_false_iff_not.mp tag.symm
    change tableRow shape ch rho l = (if decide (i.val < n) then 1 else 0) * _
    simp only [tableRow, eq, outside, decide_false, Bool.false_eq_true, ↓reduceIte, zero_mul]
  | some pair =>
    obtain ⟨b,s⟩ := pair
    rw [eq] at tag
    have active : i.val < n := of_decide_eq_true tag.symm
    let slot : Fin n := ⟨i.val, active⟩
    have bounds' : b.val = Production.bound depths i := bounds l b s eq
    have cnt : ((TerminalLayout.forSlots shape size).counts i) = TerminalLayout.slice s := by
      change (((shape.cells.val.get l).table).map _).getD _ = _
      rw [eq]
      rfl
    have lambda : Fin.snoc (α := fun _ => K) (ClaimedSumModel.atDraw ch.lambda.val lam) freshLam i =
        TerminalFactors.ext ch.lambda.val i.val := by
      rw [show i = slot.castSucc from Fin.ext rfl, Fin.snoc_castSucc]
      have inside : slot.val < ch.lambda.val.length := by rw [lam]; exact slot.isLt
      simp only [Fin.val_castSucc, ClaimedSumModel.atDraw, TerminalFactors.ext, List.getElem?_eq_getElem inside,
        Option.map_some, Option.getD_some]
    change tableRow shape ch rho l = (if decide (i.val<n) then 1 else 0) *
      (((TerminalLayout.forSlots shape size).counts i).selector rho * _)
    simp only [tableRow, eq, active, decide_true, ↓reduceIte, one_mul, tableAt, cnt]
    congr 1
    simp only [Verifier.countWeights, Production.params, Verifier.Challenges.psi, Verifier.Challenges.lam,
      ClaimedSumModel.challenges, cnt, lambda, ← bounds']
    apply Finset.sum_congr rfl
    intro v hv
    rw [ite_eq_left (Finset.mem_range.mp hv)]
    congr 3
    apply Finset.sum_congr rfl
    intro k _
    have hk : k.val < ch.psi.val.length := ch.psi.property.symm ▸ k.isLt
    simp only [ClaimedSumModel.atDraw, TerminalFactors.ext, List.getElem?_eq_getElem hk, Option.map_some, Option.getD_some]
    rfl

end Nightstream.TerminalClosed
