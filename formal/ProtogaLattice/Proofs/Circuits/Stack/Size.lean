import ProtogaLattice.Proofs.Circuits.Gadgets.GadgetSize
import ProtogaLattice.Implementation.Circuits.Stack.Weights

/-!
# The sizes of DR-027's check of `λ⃗` and of the output's weights

Decision records: `paper/decisions/DR-027-stacked-claims.md`, units A7 and A8a. `Proofs.Circuits.Lane.Size`
sums them into the verifier's size on the lane cube.

* `lamCheckFC_sized`: `6J` columns and `6J + 2` rows for `J` readings.
* `accWtFC_sized`: `kTildeFC` per weight, `eTildeFC` and `6(s + 1)`.
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ)

/-! ## From any dimensions -/

theorem lamCheckFC_sized [Fact q.Prime] {ℓ J N : ℕ} [NeZero N] (bits : Fin J ↪ (Fin ℓ → Bool))
    (T : List (ELin q)) (e : Lin q) (v : Fin J → ELin q) (Y : Fin 2 → RLin q N) :
    (lamCheckFC r bits T e v Y).Sized (3 * J) (3 * J + 2) := by
  unfold lamCheckFC
  exact (((dotFC_sized r _).congr (by rw [lamPairs, List.length_ofFn])
    (by rw [lamPairs, List.length_ofFn])).andThen fun _ => condEqECircuit_sized _ _ _).congr
    (by omega) rfl

theorem accWtFC_sized [Fact q.Prime] {N ℓ₀ ℓ₁ s M : ℕ} [NeZero N] (hq : 2 * N < q)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tρ Tβ : List (ELin q)) (ω : Fin ((s + 1) * 2) → RLin q N)
    (rc : Fin ℓ₁ → ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) :
    (accWtFC r hq idx Tρ Tβ ω rc ρ).Sized
      ((s + 1) * 2 * ((2 * N - 1) + ((2 * N - 1) + 3 * N)) +
        (2 * (3 * (2 * ℓ₁ - 1)) + (s + 1) * 6))
      ((s + 1) * 2 * ((2 * N - 1) + ((2 * N - 1) + 3 * N)) +
        (2 * (3 * (2 * ℓ₁ - 1)) + (s + 1) * 6)) := by
  unfold accWtFC
  refine ((listFC_sized _ fun c hc => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact kTildeFC_sized r idx hq _ _ _).congr (by rw [List.length_ofFn])
      (by rw [List.length_ofFn])).andThen fun _ => ?_
  refine (eTildeFC_sized r _ _).andThen fun _ => ?_
  exact ((listFC_sized (w := 6) (k := 6) _ fun c hc => by
    obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hc
    exact (dotFC_sized r _).congr (by rw [List.length_ofFn]) (by rw [List.length_ofFn])).mapOut
      _).congr (by rw [List.length_ofFn]) (by rw [List.length_ofFn])

end ProtogaLattice.Exec.Circuit
