import ProtogaLattice.Proofs.Circuits.Stack.VerifierSize
import ProtogaLattice.Implementation.FPrime.Stack.Transition

/-!
# The sizes of `F'`'s scalings, guard and state hash

Decision record: `paper/decisions/DR-027-stacked-claims.md`, the plan's unit B1.5, with DR-018's
Phase 4d, on `Proofs.Circuits.Gadgets.GadgetSize`'s gadgets. `Proofs.FPrime.Size` sums them into `F'`'s size on
the lane cube.

* `iterGuardFC_sized`: the zero test, `e · (i − 1)` and the range check, `k + 3` columns and
  `k + 4` rows.
* `rScaleNFC_sized`, `vecScaleNFC_sized`, `eVecScaleFC_sized`: one row a field element.
* `stateHashSize`: a state hash's columns and rows; `stateForms_length`: its input's length.
-/

namespace ProtogaLattice.Exec.Circuit

local notation "Q" => Params.v1Modulus

open FormalCircuit

/-! ## Sizes as functions of the dimensions -/

/-- A state hash: `150` per call of the hash of the key, `i`, `z_0`, `z` and the digest's 4,
squeezing `w`. -/
def stateHashSize (zw w : ℕ) : ℕ :=
  150 * RoK.Duplex.hashCalls 12 (4 + 1 + zw + zw + 4) w

/-! ## `F'`'s stages -/

section Stages

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

theorem iterGuardFC_sized (k : ℕ) (hk : 2 ^ k + 1 < Q) (i : Lin Q) :
    (iterGuardFC k hk i).Sized (2 + (1 + k)) (2 + (1 + (k + 1))) := by
  unfold iterGuardFC
  refine (isZeroCircuit_sized _).andThen fun _ => ?_
  refine (selectCircuit_sized _ _ _).andThen fun _ => ?_
  exact (rangeCircuit_sized _ _ _).mapOut _

theorem rScaleNFC_sized (e : Lin Q) (y : RLin Q N) : (rScaleNFC e y).Sized (N * 1) (N * 1) :=
  forFC_sized _ _ fun _ => selectCircuit_sized _ _ _

theorem vecScaleNFC_sized {k : ℕ} (e : Lin Q) (v : Fin k → RLin Q N) :
    (vecScaleNFC e v).Sized (k * (N * 1)) (k * (N * 1)) :=
  forFC_sized _ _ fun i => rScaleNFC_sized e (v i)

theorem eVecScaleFC_sized {k : ℕ} (e : Lin Q) (v : Fin k → ELin Q) :
    (eVecScaleFC e v).Sized (k * (1 + 1)) (k * (1 + 1)) :=
  forFC_sized _ _ fun i => eScaleFC_sized e (v i)

theorem stateForms_length {zw : ℕ} (key : Fin 4 → Lin Q) (i : Lin Q) (z0 z : Fin zw → Lin Q)
    (dig : List (Lin Q)) :
    (stateForms key i z0 z dig).length = 4 + 1 + zw + zw + dig.length := by
  simp only [stateForms, List.length_append, List.length_ofFn, List.length_singleton]

end Stages

end ProtogaLattice.Exec.Circuit
