import MatrixGroupIdeal
import SelectedStorage
import PhysicalEntries

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open neo_reductions.superneo_eval.factored
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open scoped Production

noncomputable section
namespace Nightstream.MatrixStorage

def lookup (self : BoundedDepth) (j : ℕ) : Option FactoredRows := do
  let r ← self.relations.val[j]?
  match (relation.Relation.factored_rows r).match with
  | .ok rows => some rows
  | _ => none

theorem lookupSelected {self : BoundedDepth} {j : Usize} {s : StatementRows}
    (h : BoundedDepth.statement_rows self j = .ok s) :
    ∃ fr, lookup self j.val = some fr ∧ weights.matrix.factored s = .ok (.Ok fr) ∧
      ∃ step, stored step fr := by
  have hs := selectedStorage h
  obtain ⟨_, step, raw, _, _, cached, _, storage⟩ := hs
  unfold BoundedDepth.statement_rows at h
  obtain ⟨r, arrayRead, h⟩ := returned h
  obtain ⟨p, _, h⟩ := returned h
  obtain ⟨fr, physical, h⟩ := returned h
  cases Result.ok.injEq.mp h
  have equal : fr = raw := Option.some.inj cached
  subst raw
  have entry : self.relations.val[j.val]? = some r := by
    unfold Array.index_usize at arrayRead
    cases hx : self.relations.val[j.val]? <;> simp_all
  exact ⟨fr, by simp [lookup, entry, physical], rfl, step, storage⟩

def PackageRows (self : BoundedDepth) (st : Slice Statement) : Prop :=
  ∀ s ∈ st.val, ∃ fr, lookup self s.rows.index.val = some fr ∧
    weights.matrix.factored s.rows = .ok (.Ok fr) ∧ ∃ step, stored step fr

theorem ofSelected {self : BoundedDepth} {st : Slice Statement} (selected : MatrixDispatch.Selected self st) :
    PackageRows self st := fun s member => lookupSelected (selected s member)

def family (self : BoundedDepth) (outside : Verifier.Factored F) (j : ℕ) : Verifier.Factored F :=
  ((lookup self j).map PhysicalRows.matrix).getD outside

theorem familySelected {self : BoundedDepth} {st : Slice Statement} (sources : PackageRows self st)
    {s : Statement} (member : s ∈ st.val) (outside : Verifier.Factored F) :
    ∃ fr, weights.matrix.factored s.rows = .ok (.Ok fr) ∧
      lookup self s.rows.index.val = some fr ∧ family self outside s.rows.index.val = PhysicalRows.matrix fr ∧
      ∃ step, stored step fr := by
  obtain ⟨fr, read, factoredOk, storage⟩ := sources s member
  exact ⟨fr, factoredOk, read, by simp [family, read], storage⟩

end Nightstream.MatrixStorage
