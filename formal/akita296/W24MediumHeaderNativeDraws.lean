import W24MediumHeaderNativeCells

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header

open Pieces.V2.Linked
open Wire.Native.HeaderReplay
open W24Link.PrefixLaw (coords)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

private def trace (d : Draws) : Trace roundCounts :=
  ⟨d.alpha, d.gamma, d.beta, d.fresh, d.omega, d.mu, d.main⟩

variable {raw other : ByteArray}

private theorem response (a : Body raw) (b : Body other) (d e : Draws) (i : Fin 75)
    (h : Visible a b d e i)
    (matchRows : Wire.Native.HeaderReplay.Matches (trace d) (trace e) a.fresh b.fresh a.named b.named a.main b.main) :
    Law.expected d i = Law.expected e i := by
  have prior (g : Fin 2) (le : g = 1 → 25 ≤ i.val) :
      ∀ k : Fin 2, k.val < g.val → (trace d).coeff a.fresh k = (trace e).coeff b.fresh k := by
    intro k lt
    obtain rfl : k = 0 := by omega
    have bound := le (by omega)
    exact funext fun j => h.first j (by have hj : j.val < 23 := j.isLt; omega)
  have both (le : 49 ≤ i.val) : ∀ k, (trace d).coeff a.fresh k = (trace e).coeff b.fresh k := by
    intro k
    fin_cases k
    · exact funext fun j => h.first j (by have hj : j.val < 23 := j.isLt; omega)
    · exact funext fun j => h.second j (by have hj : j.val < 21 := j.isLt; omega)
  have initial := prior 0 (by omega)
  unfold Law.expected
  split
  · have alpha : d.alpha 0 = e.alpha 0 := matchRows.alpha 0 initial
    rw [alpha]
  split
  · have gamma : d.gamma 0 = e.gamma 0 := matchRows.gamma 0 initial
    have beta : d.beta 0 = e.beta 0 := matchRows.beta 0 initial
    simp only [Law.gammaBeta, gamma, beta]
  split
  · have alpha : d.alpha 1 = e.alpha 1 := matchRows.alpha 1 (prior 1 (by omega))
    rw [alpha]
  funext _
  apply congrArg coords
  unfold Law.scalarAt
  split_ifs
  · exact matchRows.fresh 0 initial _ fun j le => h.first j (by dsimp at le; omega)
  · exact matchRows.gamma 1 (prior 1 (by omega))
  · exact matchRows.beta 1 (prior 1 (by omega))
  · exact matchRows.fresh 1 (prior 1 (by omega)) _ fun j le => h.second j (by dsimp at le; omega)
  · exact matchRows.omega (both (by omega)) (h.named (by omega))
  · exact matchRows.mu (both (by omega)) (h.named (by omega))
  · exact matchRows.main (both (by omega)) (h.named (by omega)) _ fun j le =>
      h.main j (by dsimp at le; omega)

theorem response_eq (runs : Fin 5 → List Exec.Memory.F) (a : Body raw) (b : Body other)
    (witness : a.witness.payload = b.witness.payload) (i : Fin 75)
    (h : Visible a b (transcript runs a).1 (transcript runs b).1 i) :
    Law.expected (transcript runs a).1 i = Law.expected (transcript runs b).1 i := by
  apply response a b _ _ i h
  exact Wire.Native.HeaderReplay.consistent roundCounts runs witness a.fresh b.fresh
    a.named b.named a.main b.main a.value b.value

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header.response_eq
