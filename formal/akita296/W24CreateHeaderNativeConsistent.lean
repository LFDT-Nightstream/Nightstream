import W24CreateHeaderNativeAddress
import W24MediumHeaderNativeReplay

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

open DirectBytes (Draws roundCounts)
open PrefixLaw (expected scalarAt)
open HeaderReplay (Trace Matches)

private def trace (d : Draws) : Trace roundCounts :=
  ⟨d.alpha, d.gamma, d.beta, d.fresh, d.omega, d.mu, d.main⟩

variable {raw raw' : ByteArray} (a : Body raw) (b : Body raw') (d d' : Draws)
    (rows rows' : Early.ApplicationRows) (i : Fin 75)

attribute [local irreducible] Factored.scan

private theorem expected_eq
    (same : ∀ j ≤ i.val, firstCell a rows d j = firstCell b rows' d' j)
    (matches' : Matches (trace d) (trace d') a.fresh b.fresh a.named b.named a.main b.main) :
    expected d i = expected d' i := by
  let pair (g : Fin 2) := (trace d).coeff a.fresh g = (trace d').coeff b.fresh g
  have coeff (g : Fin 2) (j : Fin (roundCounts g)) (le : 3 + 25 * g.val + j.val ≤ i.val) :
      (trace d).coeff a.fresh g j = (trace d').coeff b.fresh g j := by
    change (a.batch d g).1 j = (b.batch d' g).1 j
    rw [← fresh a rows d g j, ← fresh b rows' d' g j, same _ le]
  have zero (h : Fin 2) (lt : h.val < (0 : Fin 2).val) : pair h := by omega
  have one (hi : 25 ≤ i.val) (h : Fin 2) (lt : h.val < (1 : Fin 2).val) : pair h := by
    obtain rfl : h = 0 := Fin.ext (by omega)
    exact funext fun j => coeff 0 j (by have hj : j.val < 22 := j.isLt; omega)
  have both (hi : 49 ≤ i.val) (h : Fin 2) : pair h := by
    fin_cases h
    · exact one (by omega) 0 (by decide)
    · exact funext fun j => coeff 1 j (by have hj : j.val < 21 := j.isLt; omega)
  have names (hi : 49 ≤ i.val) : a.named = b.named := by
    rw [← named a rows d, ← named b rows' d', same _ hi]
  unfold expected
  split
  · have eq : d.alpha 0 = d'.alpha 0 := matches'.alpha 0 zero
    rw [eq]
  split
  · have eq : d.alpha 1 = d'.alpha 1 := matches'.alpha 1 (one (by omega))
    rw [eq]
  suffices scalarAt d i = scalarAt d' i by rw [this]
  unfold scalarAt
  split_ifs
  · exact matches'.gamma 0 zero
  · exact matches'.beta 0 zero
  · exact matches'.fresh 0 zero _ (fun j hj => coeff 0 j (by dsimp at hj; omega))
  · exact matches'.gamma 1 (one (by omega))
  · exact matches'.beta 1 (one (by omega))
  · exact matches'.fresh 1 (one (by omega)) _ (fun j hj => coeff 1 j (by dsimp at hj; omega))
  · exact matches'.omega (both (by omega)) (names (by omega))
  · exact matches'.mu (both (by omega)) (names (by omega))
  · refine matches'.main (both (by omega)) (names (by omega)) _ ?_
    intro j hj
    have le : 51 + j.val ≤ i.val := by dsimp at hj; omega
    change (a.scalarBatch d).1 j = (b.scalarBatch d').1 j
    rw [← main a rows d j, ← main b rows' d' j, same _ le]

private theorem native_matches (runs : Fin 3 → List Exec.Memory.F)
    (w : a.witness.payload = b.witness.payload) :
    Matches (trace (transcript runs a).1) (trace (transcript runs b).1)
      a.fresh b.fresh a.named b.named a.main b.main :=
  HeaderReplay.consistent roundCounts runs w a.fresh b.fresh a.named b.named a.main b.main a.value b.value

variable {l : Ledger} {r : Registration l} {o o' : Opening l} {i : Fin 75}

theorem consistent (eq : atHeader r o i = atHeader r o' i) :
    expected o.challenges i = expected o'.challenges i := by
  obtain ⟨entry, witness, cells⟩ := recover eq
  refine expected_eq o.body o'.body o.challenges o'.challenges
    ((bindSession r).protocol.registry o.packet.entry).rows
    ((bindSession r).protocol.registry o'.packet.entry).rows i cells ?_
  unfold Opening.challenges
  rw [entry]
  exact native_matches _ _ _ witness

end HeaderCells
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.HeaderCells.consistent
