import W24CreateScalarValue
import W24LinkedGamePath

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open Wire.Native (claim claim_eq ScalarCell sparseScalar RepresentsWeights sparseScalar_eq_mle)
open Pieces.V2 (Registered)
open Pieces.V2.Linked (Argument Draws roundCounts)
open Exec Exec.IVC.DirectFresh
open Exec.IVC.DirectFresh.ThreeRunCreate (linked512 weights)
open Exec.Memory (fieldModulus)
open ProtogaLattice.Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2

noncomputable def scalarValues (r : Registered) (d : Draws)
    (c : Fin 5) (e : Fin 5) : E :=
  mle (List.ofFn d.main) fun x =>
    mle (List.ofFn (d.fresh (linked512.group c))) fun row =>
      weights r.geom r.profile linked512 c e row x

theorem claim_scalarValues {raw : ByteArray} {widths : Fin 5 → ℕ}
    (a : Argument raw widths) (r : Registered) (d : Draws) :
    claim (scalarValues r d) d.omega d.mu = a.weight r d := by
  rw [claim_eq, Pieces.V2.Linked.Argument.weight, mle_eq_cubeSum, cubeSum_linear_comb]
  simp only [combinedClaim, scalarValues, mle_eq_cubeSum, scalarWeights, Pieces.V2.Linked.Argument.result]

abbrev ScalarCells := Fin 5 → Fin 5 → List (ScalarCell E)

def sparseScalarValues (cells : ScalarCells) (d : Draws) (c : Fin 5) (e : Fin 5) : E :=
  sparseScalar (List.ofFn (d.fresh (linked512.group c))) (List.ofFn d.main) (cells c e)

def RepresentsScalarWeights (r : Registered) (cells : ScalarCells) : Prop :=
  ∀ c e, RepresentsWeights (roundCounts (linked512.group c)) 24
    (cells c e) (weights r.geom r.profile linked512 c e)

theorem sparseScalarValues_eq {r : Registered} (d : Draws)
    {cells : ScalarCells} (h : RepresentsScalarWeights r cells) :
    sparseScalarValues cells d = scalarValues r d := by
  funext c e
  apply sparseScalar_eq_mle
  simpa only [List.length_ofFn] using h c e

theorem claim_sparseScalarValues {raw : ByteArray} {widths : Fin 5 → ℕ}
    (a : Argument raw widths) {r : Registered} (d : Draws)
    {cells : ScalarCells} (h : RepresentsScalarWeights r cells) :
    claim (sparseScalarValues cells d) d.omega d.mu = a.weight r d := by
  rw [sparseScalarValues_eq d h, claim_scalarValues a]

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.claim_scalarValues
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.sparseScalarValues_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.claim_sparseScalarValues

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native
