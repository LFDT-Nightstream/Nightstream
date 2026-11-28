import TerminalWeight
import TerminalLaneForm

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.TerminalKey

theorem formFromUses {layout : layout.Layout} {ch : weights.Challenges}
    {p : Slice Coord} {u : weights.Uses} (h : weights.Uses.new layout ch p = .ok u) :
    ∀ j < 64, formAt u.form j =
      Algebra.lanes 64 (decodeNative ch.delta) (Lib.eqAt ((p.val.map decodeNative).take 6)) j := by
  unfold weights.Uses.new at h
  obtain ⟨n, hn, h⟩ := returned h
  obtain rfl := laneCount hn
  obtain ⟨low, cut, h⟩ := returned h
  obtain ⟨form, computed, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  cases Result.ok.injEq.mp h
  have result := laneForm computed
  rw [takePoint cut, List.map_take] at result
  exact result

private theorem sumUses {n : ℕ} (p : List K) (u : Fin n → Algebra.Use K) :
    (∑ i, (u i).coefficient * Algebra.prefixEquality (u i).point (u i).blocks p) =
      ((List.ofFn u).map (fun c => c.coefficient * Algebra.prefixEquality c.point c.blocks p)).sum := by
  rw [List.map_ofFn, List.sum_ofFn]
  rfl

private theorem weightCongr {s n D d : ℕ} {f g : ℕ → K} {u : Fin s → Algebra.Use K}
    {v : Fin n → Algebra.Use K} (point : List K) (forms : ∀ j < D, f j = g j)
    (rows : List.ofFn u = List.ofFn v) :
    Algebra.weightAt D d f u point = Algebra.weightAt D d g v point := by
  unfold Algebra.weightAt
  apply congrArg₂ (HMul.hMul : K → K → K)
  · apply Finset.sum_congr rfl
    intro j hj
    rw [forms j (Finset.mem_range.mp hj)]
  · rw [sumUses, sumUses, rows]

theorem sourceWeight {shape : layout.Layout} {ch : weights.Challenges}
    {rho point : Slice Coord} {u : weights.Uses} {w : Coord}
    (made : weights.Uses.new shape ch rho = .ok u) (weighed : key.weight_at u point = .ok w) :
    decodeNative w = Algebra.weightAt 64 6
      (Algebra.lanes 64 (decodeNative ch.delta) (Lib.eqAt ((rho.val.map decodeNative).take 6)))
      (fun i : Fin shape.cells.val.length => cellUse (rho.val.map decodeNative)
        (decodeNative ch.mu ^ i.val) (shape.cells.val.get i)) (point.val.map decodeNative) := by
  rw [weightAt weighed]
  have rows := (List.ofFn_getElem_eq_map u.claims.val useAt).trans (uses_claims made)
  exact weightCongr _ (formFromUses made) rows

theorem checkedKey {e : verifier.Evaluations} {shape st p} (o : TerminalGuards.Operands e shape st p) :
    let rho := e.rho.val.map decodeNative
    decodeNative e.key_claim = decodeNative e.scale * decodeNative p.key_polynomial_value *
      Algebra.weightAt 64 6 (Algebra.lanes 64 (decodeNative e.challenges.delta) (Lib.eqAt (rho.take 6)))
        (fun i : Fin shape.cells.val.length => cellUse rho (decodeNative e.challenges.mu ^ i.val) (shape.cells.val.get i))
        (e.key_point.val.map decodeNative) := by
  rw [o.keyEquation, sourceWeight o.madeUses o.weighedKey]
  simp only [alloc.vec.Vec.deref, Slice.from_val]

end Nightstream.TerminalKey
