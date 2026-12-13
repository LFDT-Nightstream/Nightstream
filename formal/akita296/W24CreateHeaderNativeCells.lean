import W24CreateReplay
import W24MaskedAddressComplete
import W24ShortVerifier

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 700000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Factored.Small.Ideal
open W24Link
open W24Link.PrefixLaw (K)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

namespace HeaderCells

open Early.Transcript

def pad (v : Fin 9 → K) :=
  WireRound.padded (⟨8, le_rfl, v, 0⟩ : WireRound K 8)

private theorem pad_eq (v : Fin 9 → K) : pad v = v := by
  funext i
  fin_cases i <;> rfl

abbrev C := Cell K 33 3029804899

private theorem vector {n : ℕ} (v : Fin n → K) (small : n ≤ 33) :
    (cellFor v : C).message (Fin n → K) = v :=
  cellFor_message ((Page.sends («E» := K) (width := 33) (cap := 3029804899)
    (by decide)).vector _ _ small)

variable {raw : ByteArray} (a : Body raw) (rows : Early.ApplicationRows) (d : DirectBytes.Draws)

def firstCell (j : ℕ) : C :=
  (cellsOf (a.transcript rows d).path j : Fin 4 → C) 0

set_option maxHeartbeats 2300000 in
private theorem freshCell (g : Fin 2) (i : Fin (DirectBytes.roundCounts g)) :
    firstCell a rows d (3 + 25 * g.val + i.val) = cellFor (pad ((a.expand d).fresh g i)) := by
  fin_cases g
  · change Fin 22 at i
    fin_cases i <;> rfl
  · change Fin 21 at i
    fin_cases i <;> rfl

theorem fresh (g : Fin 2) (i : Fin (DirectBytes.roundCounts g)) :
    (firstCell a rows d (3 + 25 * g.val + i.val)).message (Fin 9 → K) = (a.batch d g).1 i := by
  rw [freshCell]
  exact (vector (n := 9) (pad ((a.expand d).fresh g i)) (by decide)).trans
    (pad_eq ((a.expand d).fresh g i))

theorem named :
    (firstCell a rows d 49).message (Fin 3 → Fin 5 → K) = a.named := by
  have cell : firstCell a rows d 49 = cellFor a.named := rfl
  rw [cell]
  exact cellFor_message (Factored.named_fits _)

set_option maxHeartbeats 1500000 in
theorem main (i : Fin 24) :
    (firstCell a rows d (51 + i.val)).message (Fin 3 → K) = (a.scalarBatch d).1 i := by
  have cell : firstCell a rows d (51 + i.val) = cellFor ((a.expand d).main i) := by
    fin_cases i <;> rfl
  rw [cell]
  exact vector _ (by decide)

end HeaderCells
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.HeaderCells.fresh
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.HeaderCells.named
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.HeaderCells.main
