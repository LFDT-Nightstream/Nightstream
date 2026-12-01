import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.PrunedHistogram
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.HistogramProof

/-! The pruned packed histogram agrees with the packed sum on each entry that it keeps. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram

def ModelsWithin {n : Nat} (bits U V remaining : Nat) (hist : Array (Array Nat))
    (ws : Fin n → Weights) : Prop :=
  ∀ u ≤ U, ∀ v ≤ V, (U-u)+(V-v) ≤ remaining →
    (hist[u]!).getD v 0 = packed ws (2^bits) u v

theorem next_pruned_models {n : Nat} {ws : Fin n → Weights} {bits U V remaining : Nat}
    {hist : Array (Array Nat)} (models : ModelsWithin bits U V (remaining+1) hist ws) (w : Weights) :
    ModelsWithin bits U V remaining (nextPruned bits U V remaining hist w) (Fin.cons w ws) := by
  intro u hu v hv viable
  rw [packed_cons, nextPruned, clip, next]
  simp only [getElem!_pos, Array.size_ofFn, show u < U+1 by omega, Array.getElem_ofFn,
    Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, show v < V+1 by omega,
    dite_true, ite_eq_left viable, Option.getD_some]
  rw [stepVal]
  simp only [← Array.getD_eq_getD_getElem?, Nat.shiftLeft_eq, pow_mul, Nat.mul_comm]
  rw [models u hu v hv (by omega), models (u-1) (by omega) v hv (by omega),
    models u hu (v-1) (by omega) (by omega)]

theorem pruned_models (bits U V remaining : Nat) (rows : List Weights) :
    ModelsWithin bits U V remaining (pruned bits U V remaining rows) rows.get := by
  induction rows generalizing remaining with
  | nil =>
    have same : ([] : List Weights).get = Fin.elim0 := funext fun i => Fin.elim0 i
    rw [same]
    exact fun u hu v hv _ => initial_models bits U V u hu v hv
  | cons w rows ih =>
    have same : (w :: rows).get = Fin.cons w rows.get := by
      funext i
      exact Fin.cases rfl (fun _ => rfl) i
    rw [same]
    exact next_pruned_models (ih (remaining+1)) w

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram
