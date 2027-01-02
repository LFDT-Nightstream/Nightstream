import ProtogaLattice.Proofs.FPrime.TwoSlot.AccVerifierComplete
import tests.V1R.AccVerifierCount
import tests.V1R.AccumulationCompiledR
import tests.Meta.AxiomAudit

/-!
# The verifier's circuit at the compiled step of variant R

Roadmap of variant R, unit U10. `Exec.Circuit.accVerifierFC` is sound, complete and sized under
the hypotheses `AccFits Z η₀`, `AccArities Z` and, for its numbers, `RSizes Z`
(`tests.V1R.AccVerifierCount`). This module discharges them at `rCompiled`
(`tests.V1R.AccumulationCompiledR`), the compiled accumulation step of an arbitrary system of
`2^26` equations in `2^21` witness variables over `Fq4 Q 2`, so the circuit's theorems hold of it
with no hypothesis on the step.

* `rCompiled_towerCoords`, `rEta`, `rCompiled_fits`, `rCompiled_arities`: the hypotheses of
  soundness and completeness, for any number of public inputs.
* `rCompiled_rSizes`: `RSizes` at the 8 public inputs of a step circuit. Every field of `RSizes`
  is the instance's own number.
* `rAccVerifier_rows_sound`, `rAccVerifier_rows_verify`: an assignment at which the circuit's
  rows hold names a statement, a new accumulator and a proof that `rCompiled`'s verifier accepts
  on Poseidon2.
* `rAccVerifier_complete`: every statement, new accumulator and proof that `rCompiled`'s
  verifier accepts on Poseidon2 has a satisfying assignment that changes only the circuit's
  columns.
* `rAccVerifier_columns`: `150 ⌊(69κ + 479)/12⌋ + 267κ + 1038808` columns at `κ` public
  inputs. `rAccVerifier_sized`, `rAccVerifier_complete_state`, `rAccVerifier_fits`: at 8 public
  inputs, 1,053,694 columns, 1,059,742 rows and 5,922 permutation calls. The whole refresh
  circuit's fit is `RStepCount.rRefresh_fits`.
-/

namespace ProtogaLattice.Tests.AccVerifierR

open ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.Duplex ProtogaLattice.Exec
  ProtogaLattice.Exec.Circuit ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccVerifierCount

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

local notation "Q" => ProtogaLattice.Params.v1Modulus

variable {κ : ℕ} (S : EquationSystem (ZMod Q) 26 κ (2 ^ 21)) (T : V1Tags)

/-- `rCompiled` absorbs an element of the challenge field as its coordinates on `1, u, v, u v`. -/
theorem rCompiled_towerCoords : TowerCoords (rCompiled S T) := fun _ => rfl

/-- The `η` of the dummy claim of the system, the constant the circuit takes. -/
noncomputable def rEta : RField :=
  (dummyClaim S : Claim RField 26 κ 25).η

/-- **`rCompiled` meets what the circuit asks of the step**: the tower's coordinates, positions
named by `ZMod.val`, positions of 25 bits, and trees of `3^16` leaves, at least `2^25` and fewer
than `q`. -/
theorem rCompiled_fits : AccFits (rCompiled S T) (rEta S) where
  coords := rCompiled_towerCoords S T
  val := rfl
  eta := rfl
  bits := by norm_num
  fresh_lt := by
    change 3 ^ 16 < Q
    rw [Params.v1Modulus_eq]
    norm_num
  acc_lt := by
    change 3 ^ 16 < Q
    rw [Params.v1Modulus_eq]
    norm_num
  fresh_leaves := rCompiled_freshLeaves S T
  acc_leaves := rCompiled_accLeaves S T

/-- Both trees of `rCompiled` have arity 3, positive and at most half of `q`. -/
theorem rCompiled_arities : AccArities (rCompiled S T) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · change 0 < 3
    norm_num
  · change 2 * 3 ≤ Q
    rw [Params.v1Modulus_eq]
    norm_num
  · change 0 < 3
    norm_num
  · change 2 * 3 ≤ Q
    rw [Params.v1Modulus_eq]
    norm_num

/-- **`rCompiled` at 8 public inputs has the sizes of `RSizes`**: both trees of arity 3 with
digests of 4 elements and height 16, 65 fresh words a leaf, 4 coordinates a leaf of an
accumulator, and rounds of degree 34. -/
theorem rCompiled_rSizes (S : EquationSystem (ZMod Q) 26 8 (2 ^ 21)) (T : V1Tags) :
    RSizes (rCompiled S T) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ## Soundness and completeness of the circuit at `rCompiled` -/

/-- **Soundness of the verifier's circuit at variant R.** For an input that depends only on the
columns below the circuit's start, an assignment at which the circuit's rows hold names a
statement, a new accumulator's instance and a proof that the compiled verifier of `rCompiled`
accepts on Poseidon2. -/
theorem rAccVerifier_rows_sound {I : AccVerifierIn (rCompiled S T)} {n : ℕ} {env : Env Q}
    (hI : I.DependsBelow n)
    (hrows : RowsHold env
      (rows ((accVerifierFC (capForms T.transcript) (rCompiled_arities S T) (rEta S) I).main.ops n))) :
    (rCompiled S T).AcceptsOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env)
      (I.proof env) :=
  accVerifier_rows_sound (rCompiled_arities S T) (rCompiled_fits S T) hI
    (fun j => capForms_depends T.transcript n j) (zval_capForms env T.transcript) hrows

/-- **The rows make `rCompiled`'s verifier return `true`** on Poseidon2. -/
theorem rAccVerifier_rows_verify {I : AccVerifierIn (rCompiled S T)} {n : ℕ} {env : Env Q}
    (hI : I.DependsBelow n)
    (hrows : RowsHold env
      (rows ((accVerifierFC (capForms T.transcript) (rCompiled_arities S T) (rEta S) I).main.ops n))) :
    ((rCompiled S T).verify (r := 12) (I.statement env) (I.newInst env) (I.proof env)).run
      (Duplex.poseidonZ Q) = true :=
  accVerifier_rows_verify (rCompiled_arities S T) (rCompiled_fits S T) hI
    (fun j => capForms_depends T.transcript n j) (zval_capForms env T.transcript) hrows

/-- **Completeness of the verifier's circuit at variant R.** For any statement, new accumulator's
instance and proof that the compiled verifier of `rCompiled` accepts on Poseidon2, from any
assignment and any start the prover's assignment of the circuit on the constant input satisfies
the circuit's rows and changes only the circuit's `accVerifierColumns` columns. -/
theorem rAccVerifier_complete {x : (rCompiled S T).Statement}
    {new : AccInstance (rCompiled S T).acc.Digest RField 26 κ 25} {π : (rCompiled S T).Proof}
    (hacc : (rCompiled S T).AcceptsOn (Duplex.poseidonZ Q) x new π) (n : ℕ) (env : Env Q) :
    AgreesOutside env
        (fill ((accVerifierFC (capForms T.transcript) (rCompiled_arities S T) (rEta S)
          (AccVerifierIn.const x new π)).main.ops n) env) n
        (accVerifierColumns (rCompiled S T)) ∧
      RowsHold
        (fill ((accVerifierFC (capForms T.transcript) (rCompiled_arities S T) (rEta S)
          (AccVerifierIn.const x new π)).main.ops n) env)
        (rows ((accVerifierFC (capForms T.transcript) (rCompiled_arities S T) (rEta S)
          (AccVerifierIn.const x new π)).main.ops n)) :=
  accVerifier_complete_const (rCompiled_arities S T) (rCompiled_fits S T) (rCompiled_width S T)
    (by rw [rCompiled_midSize]; norm_num) hacc n env

/-! ## The circuit's size at `rCompiled` -/

/-- **The verifier's columns at `κ` public inputs**: `150 ⌊(69κ + 479)/12⌋ + 267κ + 1038808`.
The permutation calls are `150 · (⌊(69κ + 479)/12⌋ + 5837)`, the positions and the paths'
children `132 · 546`, and the arithmetic in the challenge field `267κ + 91186`. -/
theorem rAccVerifier_columns :
    accVerifierColumns (rCompiled S T) = 150 * ((69 * κ + 479) / 12) + 267 * κ + 1038808 := by
  rw [accVerifierColumns_eq, rCompiled_verifyCalls]
  change 150 * ((69 * κ + 479) / 12 + 5837) + 132 * (66 + 16 * 3 * (1 + 4) + 16 * 3 * (1 + 1 * 4)) +
    (7 * (2 ^ 7 - 1) + (7 * (2 ^ 7 - 1) + (7 * (2 ^ 8 - 1) +
      accChecksCost 65 26 κ 25 7 1 132 34))) = _
  simp only [accChecksCost]
  omega

variable (S₈ : EquationSystem (ZMod Q) 26 8 (2 ^ 21))

/-- **The verifier's circuit at `rCompiled` with 8 public inputs**: 1,053,694 columns and
1,059,742 rows, from any start and for any input forms. -/
theorem rAccVerifier_sized (I : AccVerifierIn (rCompiled S₈ T)) :
    (accVerifierFC (capForms T.transcript) (rCompiled_arities S₈ T) (rEta S₈) I).Sized 1053694 1059742 :=
  AccVerifierCount.rAccVerifier_sized (rCompiled_rSizes S₈ T) (capForms T.transcript) (rEta S₈) I

/-- **Completeness at 8 public inputs, with the count**: the prover's assignment for an accepted
statement, new accumulator and proof changes only the 1,053,694 columns from the start. -/
theorem rAccVerifier_complete_state {x : (rCompiled S₈ T).Statement}
    {new : AccInstance (rCompiled S₈ T).acc.Digest RField 26 8 25} {π : (rCompiled S₈ T).Proof}
    (hacc : (rCompiled S₈ T).AcceptsOn (Duplex.poseidonZ Q) x new π) (n : ℕ) (env : Env Q) :
    AgreesOutside env
        (fill ((accVerifierFC (capForms T.transcript) (rCompiled_arities S₈ T) (rEta S₈)
          (AccVerifierIn.const x new π)).main.ops n) env) n 1053694 ∧
      RowsHold
        (fill ((accVerifierFC (capForms T.transcript) (rCompiled_arities S₈ T) (rEta S₈)
          (AccVerifierIn.const x new π)).main.ops n) env)
        (rows ((accVerifierFC (capForms T.transcript) (rCompiled_arities S₈ T) (rEta S₈)
          (AccVerifierIn.const x new π)).main.ops n)) := by
  have h := rAccVerifier_complete S₈ T hacc n env
  rwa [rAccVerifierColumns (rCompiled_rSizes S₈ T)] at h

/-- **The verifier's circuit at `rCompiled`**: 1,053,694 columns, 1,059,742 rows and 5,922
permutation calls. -/
theorem rAccVerifier_fits :
    accVerifierColumns (rCompiled S₈ T) = 1053694 ∧ accVerifierRows (rCompiled S₈ T) = 1059742 ∧
      (rCompiled S₈ T).verifyCalls 12 = 5922 :=
  ⟨rAccVerifierColumns (rCompiled_rSizes S₈ T), rAccVerifierRows (rCompiled_rSizes S₈ T),
    rVerifyCalls (rCompiled_rSizes S₈ T)⟩

end ProtogaLattice.Tests.AccVerifierR

#audit_axioms ProtogaLattice.Tests.AccVerifierR.rCompiled_towerCoords
#audit_axioms ProtogaLattice.Tests.AccVerifierR.rCompiled_fits
#audit_axioms ProtogaLattice.Tests.AccVerifierR.rCompiled_arities
#audit_axioms ProtogaLattice.Tests.AccVerifierR.rCompiled_rSizes
#audit_axioms ProtogaLattice.Tests.AccVerifierR.rAccVerifier_rows_sound
#audit_axioms ProtogaLattice.Tests.AccVerifierR.rAccVerifier_rows_verify
#audit_axioms ProtogaLattice.Tests.AccVerifierR.rAccVerifier_complete
#audit_axioms ProtogaLattice.Tests.AccVerifierR.rAccVerifier_columns
#audit_axioms ProtogaLattice.Tests.AccVerifierR.rAccVerifier_sized
#audit_axioms ProtogaLattice.Tests.AccVerifierR.rAccVerifier_complete_state
#audit_axioms ProtogaLattice.Tests.AccVerifierR.rAccVerifier_fits
