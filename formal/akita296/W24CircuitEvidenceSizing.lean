import W24CircuitEvidenceSizingRows

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template

open Exec.Memory Exec.Memory.MemoryApp Protocols.Memory

def polynomialRows (t : Template) :=
  bitWords t.geometry + 2 + 39 + t.geometry.bOps * t.slotCount + t.geometry.bScan * 6 + 37

theorem polynomialCounts (t : Template) :
    RowCounts (Rows.polyRows t.geometry t.ports) t.polynomialRows 9 := by
  have slots := RowCounts.fin (slotCounts t)
  have scans := RowCounts.fin (scanCounts t)
  have all := ((((bitCounts t).append (armCounts t)).append slots).append scans).append (closeCounts t)
  rw [Rows.polyRows, show Rows.appRows t.geometry t.ports = [] from rfl, List.append_nil]
  simp only [Nat.mul_zero, Nat.add_zero] at all
  exact all

theorem sizing (t : Template) : t.Sizing := by
  have poly : polySize t.geometry t.ports = 9 := (polynomialCounts t).2
  unfold Sizing blockColumns blockRows checkColumns checkRows stepColumns stepRows
  simp only [ops_size, scan_size, poly, (polynomialCounts t).1]
  cases t <;> decide +kernel

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.polynomialCounts
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.sizing
