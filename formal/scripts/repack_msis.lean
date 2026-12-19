import K30RomSealRepackBinding
import Lean.Data.Json.Basic

open ProtogaLattice.Akita.K30

private def matrices (schedule : ProtogaLattice.Akita.K30.Schedule) : Lean.Json :=
  .arr (schedule.views.toArray.map fun i => .arr
    #[Lean.toJson i.degree, Lean.toJson i.rows, Lean.toJson i.cols,
      Lean.toJson i.euclidean, Lean.toJson i.bound])

def main : IO Unit :=
  IO.println (Lean.Json.mkObj [("original", matrices V29W29.schedule),
    ("repacked", matrices Change.Rom.Ajtai.Repack.schedule)]).compress
