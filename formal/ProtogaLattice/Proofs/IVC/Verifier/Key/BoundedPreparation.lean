import ProtogaLattice.Proofs.IVC.Verifier.Key.Cells.Enumeration
import ProtogaLattice.Implementation.IVC.Verifier.Key.Rows.At

/-!
# Polynomial-time preparation of the complete key for a Rust v1 application
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.BoundedKeyPreparation

open CompilerModel BytePolynomial

theorem raw_row (l : Fin 4) (i : ℕ) :
    Computes KeyPreparation.input (fun s => bits (linWords (KeyCellEnumeration.rawForm s l i))) := by
  have row : Computes KeyInput.bytes (fun s => bits (linWords (KeyRowParser.rowFormAt l i s))) :=
    ⟨⟨KeyRowParser.atProgram l i⟩, KeyRowParser.at_computes l i⟩
  exact row.on Subtype.val

theorem bounded : ∃ (control : ℕ) (time : Polynomial ℕ), bounded_key_preparation control time :=
  KeyCCSWriter.key fun l => KeyCellEnumeration.from_raw_rows l fun i _ => raw_row l i

end ProtogaLattice.Exec.IVC.LaneCost.BoundedKeyPreparation
