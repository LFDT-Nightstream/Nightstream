import NightstreamFPrime.Spec.Compression.Production
import CompilerSubstitution
import PieceDecoding
import NightstreamFPrime.Export.BoundedDepth.ReferenceBlock

open scoped NightstreamFPrime.Spec.Compression.Production
open compiler_delivery
open Aeneas Aeneas.Std nightstream_fprime bounded_depth
open NightstreamFPrime.Spec NightstreamFPrime.Layout NightstreamFPrime.Export.BoundedDepth

namespace Nightstream.PieceDecoding

private theorem terms {xs : List (Usize × U64)} {ts : List (Nat × F)} (matched : List.Forall₂ TermMatches xs ts) :
    xs.map (fun x => (x.1.val, (x.2.val : F))) = ts ∧ ∀ x ∈ xs, x.2.val < fieldModulus := by
  induction matched with
  | nil => simp
  | @cons t s rest tail head _ ih =>
    obtain ⟨col, coeff⟩ := head
    have bound : t.2.val < fieldModulus := coeff ▸ s.2.isLt
    have same : (t.2.val : F) = s.2 := by rw [coeff]; exact Fin.ext (Nat.mod_eq_of_lt s.2.isLt)
    constructor
    · simp only [List.map_cons, ih.1, same, col, Prod.mk.eta]
    · intro x member
      rcases List.mem_cons.mp member with rfl | later
      exacts [bound, ih.2 x later]

theorem portWords {r : Linear} {lc : R1CS.LinearCombination} (matched : CombinationMatches r lc) :
    let cells := (0#usize, r.constant) :: r.terms.val
    cells.map (fun x => (x.1.val, (x.2.val : F))) = ReferenceBlock.terms lc ∧
      ∀ x ∈ cells, x.2.val < fieldModulus := by
  obtain ⟨const, matched⟩ := matched
  obtain ⟨rest, safe⟩ := terms matched
  constructor
  · simp [ReferenceBlock.terms, rest, const]
    exact Fin.ext (Nat.mod_eq_of_lt lc.constant.isLt)
  · intro x hx
    rcases List.mem_cons.mp hx with rfl | later
    exacts [const ▸ lc.constant.isLt, safe x later]

theorem stored {b out : expand.Builder} {r : Linear} {lc : R1CS.LinearCombination}
    (source : CombinationMatches r lc) (write : CompilerRow.LinearPort b r out)
    (bounds : CompilerRow.InputBounds b) (aligned : b.rows.columns.val.length = b.rows.coefficients.val.length)
    (w : Nat → F) :
    PortRows.suffix w (out.rows.columns.val.drop b.rows.columns.val.length)
        (out.rows.coefficients.val.drop b.rows.coefficients.val.length) =
      PortRows.input w b.port.val + ReferenceSbox.dot (ReferenceBlock.terms lc) (CompilerSubstitution.columnValue b w) := by
  obtain ⟨cells, safe⟩ := portWords source
  rw [CompilerSubstitution.port write bounds aligned safe w, ← cells]
  congr 1
  simp [CompilerRingForms.value, CompilerRingWeights.word, PortRows.input, ReferenceSbox.dot,
    List.map_map, Function.comp_def, mul_comm]

theorem coefficient {b out : expand.Builder} {r : Linear} {lc : R1CS.LinearCombination}
    (source : CombinationMatches r lc) (run : expand.Builder.push_linear b r = .ok (.Ok (),out))
    (bounds : CompilerRow.InputBounds b) (aligned : b.rows.columns.val.length = b.rows.coefficients.val.length)
    (k : Nat) (v : F) :
    (k,v) ∈ CanonicalPort.appended b out ↔ v ≠ 0 ∧
      v = PortRows.input (ReferenceSbox.unit · k) b.port.val +
        ReferenceSbox.dot (ReferenceBlock.terms lc) (CompilerSubstitution.columnValue b (ReferenceSbox.unit · k)) := by
  have safe := (portWords source).2
  obtain ⟨xs,read,norm⟩ := CompilerRow.portNormalized run bounds aligned safe
  let w := (ReferenceSbox.unit · k)
  obtain ⟨ys,cs,vs,read',cols,vals,_,weight⟩ := CompilerRow.portStorage (CompilerRow.linear run) bounds aligned safe
  have eq := Aeneas.Std.Result.ok.injEq.mp (read'.symm.trans read)
  have physical := stored source (CompilerRow.linear run) bounds aligned w
  rw [cols,vals,List.drop_left,List.drop_left,weight,eq] at physical
  rw [norm, ReferenceBlock.normalize_mem]
  have dotEq : ReferenceSbox.dot (CanonicalPort.input (b.port.val ++ xs)) w = PortRows.input w (b.port.val ++ xs) := by
    simp [ReferenceSbox.dot, CanonicalPort.input, PortRows.input, List.map_map, Function.comp_def, mul_comm]
  exact and_congr_right fun _ => Eq.congr_right (dotEq.trans physical)

open Lean Elab Command in
run_cmd do
  let actual ← liftCoreM <| collectAxioms ``coefficient
  let mut allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for ancestor in [``CompilerRow.portNormalized, ``CompilerRow.portStorage, ``CompilerSubstitution.port, ``combinationDecoded] do
    let deps ← liftCoreM <| collectAxioms ancestor
    allowed := deps.toList ++ allowed
  let extra := actual.toList.filter fun d => !allowed.contains d
  unless extra.isEmpty do throwError "unexpected DecodedPort assumptions {extra}"

end Nightstream.PieceDecoding
