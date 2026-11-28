import CompilerStorage
import SelectedStorage
import PhysicalEntries

open compiler_delivery
open Aeneas Aeneas.Std Result
open nightstream_fprime.bounded_depth.expand

namespace Nightstream.CompilerStorage

private abbrev VerifierRows := nightstream.nightstream_fprime.bounded_depth.expand.PlanRows
private abbrev SharedPort := compiler_delivery.neo_ccs.sparse.SharedPort
private abbrev VerifierPort := nightstream.neo_ccs.sparse.SharedPort

private def verifierPort (p : SharedPort) : VerifierPort :=
  ⟨p.slot_start, p.coefficient_start, p.len⟩

private def verifierPorts (ps : Slice SharedPort) : Slice VerifierPort :=
  Slice.from (ps.val.map verifierPort) (by simp)

def verifierPlan (p : PlanRows) : VerifierRows where
  ordinary := p.ordinary
  piece_ranges := p.piece_ranges
  rings := p.rings
  offsets := p.offsets
  columns := p.columns
  coefficients := p.coefficients
  shared_ports := p.shared_ports.map fun (ps,n) => (verifierPorts ps,n)

theorem verifierRead (source : PlanRows) (i : Usize) :
    (MatrixStorage.entries (verifierPlan source)).port i = readPort source i := by
  cases h : source.shared_ports with
  | none =>
    simp [verifierPlan, MatrixStorage.entries, readPort,h,offset_port,
      nightstream.neo_ccs.sparse.FactoredEntries.port, nightstream.neo_ccs.sparse.FactoredPorts.bounds,
      lift, Aeneas.Std.bind_assoc]
  | some pair =>
    obtain ⟨ps,n⟩ := pair
    cases cell : ps.val[i.val]? <;>
      simp [verifierPlan, MatrixStorage.entries, readPort,h,shared_port,verifierPorts,verifierPort,
        nightstream.neo_ccs.sparse.FactoredEntries.port, nightstream.neo_ccs.sparse.FactoredPorts.bounds,
        lift, Slice.index_usize, List.getElem?_map, cell]

theorem verifierEntries {source result : PlanRows} {i : Usize} {cols : Slice U32} {values : Slice U64}
    (run : PlanRows.shrink_to_fit source = .ok result) (inside : i.val < portCount source)
    (read : readPort source i = .ok (cols,values)) :
    PhysicalRows.entries (MatrixStorage.entries (verifierPlan result)) i.val =
      (cols.val.zip values.val).map (fun (col,v) => (col.val,ClaimRows.lane v)) := by
  have delivered := verifierRead result i
  rw [(compacted run).port i inside, read] at delivered
  exact (PhysicalRows.port _ _ delivered).1.symm

open Lean Elab Command in
run_cmd do
  let base := [``propext, ``Classical.choice, ``Quot.sound]
  for (thm, external) in [(``verifierRead, []), (``verifierEntries, [``PlanRows.sharing_plan])] do
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter fun dep => !(base ++ external).contains dep
    unless extra.isEmpty do throwError "{thm} has unexpected axiom dependencies {extra}"

end Nightstream.CompilerStorage
