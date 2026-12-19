import K30RomAjtaiFrame

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.K30.Change.Rom.Origin

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Exec.Circuit Math Protocols
attribute [local instance] Circuit.fact_nonSquare_v1

theorem decode (a : Application) (seed : List UInt8) (v : Unmix.Vector)
    (hz : ∀ (j : Fin (2^19)) (t : Fin 64), 1353 ≤ 64*j.val+t.val →
      64*j.val+t.val < 45961 → Nega.cf Fresh.F 64 (v j) t = 0) :
    ((a.relation seed).read (fun j => RqC.ofRq (v j))).1.running.cm = 0 := by
  let L := spanLayoutC a.logCols (2^19) 64 41 v1LaneFirstColumn a.spans
  let z := L.decodeLaneC (fun j => RqC.ofRq (v j))
  funext k
  change RqC.ofFn (fun t : Fin 64 =>
    (Lin.var (25 + 64*k.val + t.val)).eval (circuitEnv z)) = RqC.ofFn (fun _ => 0)
  apply congrArg RqC.ofFn
  funext t
  rw [Lin.eval_var]
  let n := 25 + 64*k.val + t.val + 9
  change Poseidon2.zAt z n = 0
  unfold Poseidon2.zAt
  split
  case isFalse => rfl
  case isTrue hn =>
    let c := (binEquiv a.logCols).symm ⟨n, hn⟩
    have hc : (binEquiv a.logCols c).val = n := congrArg Fin.val (Equiv.apply_symm_apply _ _)
    have hk : k.val < 17 := k.isLt
    have lo : 34 ≤ n := by unfold n; omega
    have hi : n ≤ 1121 := by unfold n; omega
    have ne : c ≠ fun _ => false := by
      intro h
      have := (binEquiv_eq_zero_iff a.logCols c).mpr h
      omega
    have place : spanPlace 41 v1LaneFirstColumn a.spans (binEquiv a.logCols c) =
        (41 * (n - 1), 41) := by
      rw [hc, spanPlace, ite_eq_right (by omega), ite_eq_left (by unfold v1LaneFirstColumn; omega)]
    change L.decodeAt _ c = 0
    rw [LaneLayoutC.decodeAt, ite_eq_right ne]
    apply toZ_injective
    rw [toZ_sumFin, toZ_zero]
    apply Finset.sum_eq_zero
    intro i _
    have bound : i.val < 41 := by
      have h := lt_of_lt_of_le i.isLt (spanWidth_le (c := c) (w := 41)
        (head := v1LaneFirstColumn) (spans := a.spans) (m := 2^19) (N := 64))
      rw [place] at h
      exact h
    let x : Σ c, Fin (L.span.width c) := ⟨c, i⟩
    have idx : 64 * (L.span.lane x).1.val + (L.span.lane x).2.val =
        41 * (n - 1) + i.val := by
      obtain ⟨hj, ht⟩ := spanLayoutC_lane (ℓz := a.logCols) (m := 2^19) (N := 64)
        (w := 41) (head := v1LaneFirstColumn) (spans := a.spans) x
      rw [hj, ht, Nat.div_add_mod]
      exact congrArg (fun p : ℕ × ℕ => p.1 + i.val) place
    have zero := hz (L.span.lane x).1 (L.span.lane x).2 (by omega) (by omega)
    rw [toZ_mul, RqC.ofRq, RqC.coeff_ofFn, toZ_ofZ, zero, mul_zero]

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.decode

end ProtogaLattice.Akita.K30.Change.Rom.Origin
