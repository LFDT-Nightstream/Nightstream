import ProtogaLattice.Proofs.Compression.Verifier.LookupTable
import tests.Meta.AxiomAudit

/-!
# Rust's lookup codes and batched table inverses against the logUp table
-/

namespace ProtogaLattice.Tests.ExecLogUpLookup

open Exec Exec.IVC.Lane.CompressedArgument Compression.Verifier Compression.Verifier.LookupTable
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "q" => Params.v1Modulus

/-- For a table below the modulus, a lookup code is the index of the cell's table value, the batch
inverse inverts every nonzero value, the table inverses exist exactly when no challenge is a pole,
and each stored and combined entry is the inverse or weighted inverse sum of the lookup argument. -/
def LogUpBatchInverses : Prop :=
  (∀ bound : ℕ, 2 * bound < q → ∀ (x : Base) (idx : ℕ),
    lookupCode bound x = some idx ↔ idx < 2 * bound + 1 ∧ x = tableValue bound idx) ∧
  (∀ xs : List Base, (∀ x ∈ xs, x ≠ 0) →
    (batchInverse xs).length = xs.length ∧
      ∀ (i : ℕ) (inside : i < xs.length), (batchInverse xs)[i]? = some (xs[i])⁻¹) ∧
  (∀ bound : ℕ, 2 * bound < q → ∀ taus : Fin 4 → Base,
    (tableInverses bound taus).isSome ↔
      ∀ k : Fin 4, ∀ v < 2 * bound + 1, taus k ≠ tableValue bound v) ∧
  ∀ bound : ℕ, 2 * bound < q → ∀ (taus : Fin 4 → Base) (inv : Fin 4 → List Base),
    tableInverses bound taus = some inv →
      (∀ (k : Fin 4) (code : ℕ),
        inverseAt inv k code = LookupTail.fromCode (taus k) bound code) ∧
      ∀ (weights : Fin 4 → E), ∀ v < 2 * bound + 1,
        combineInverses inv weights v =
          ∑ k, weights k * algebraMap Base E ((taus k - tableValue bound v)⁻¹)

theorem logUpBatchInverses : LogUpBatchInverses :=
  ⟨fun _ small _ _ => lookupCode_eq_some_iff small,
    fun xs nonzero => batchInverse_eq xs nonzero,
    fun _ small taus => tableInverses_isSome_iff small taus,
    fun _ small _ _ built =>
      ⟨fun k code => inverseAt_eq_fromCode small built k code,
        fun weights _ below => combineInverses_eq small built weights below⟩⟩

def taus : Fin 4 → Base := ![1000, 2000, 3000, 4000]

def weights (k : Fin 4) : E :=
  ⟨Fin.ofNat _ (3 + 4 * k.val), Fin.ofNat _ (5 + 6 * k.val)⟩

def inverts (bound : ℕ) : Bool :=
  (tableInverses bound taus).any fun inv =>
    (List.range (2 * bound + 1)).all fun v =>
      (List.finRange 4).all (fun k => inverseAt inv k v * (taus k - tableValue bound v) == 1) &&
        combineInverses inv weights v ==
          ∑ k, weights k * algebraMap Base E ((taus k - tableValue bound v)⁻¹)

def refusesEachPole (bound : ℕ) : Bool :=
  (List.finRange 4).all fun k =>
    [-(bound : Base), 0, (bound : Base)].all fun pole =>
      (tableInverses bound (Function.update taus k pole)).isNone

#guard [0, 1, 3, 4].map (fun v : ℕ => lookupCode 3 (v : Base)) == [some 3, some 4, some 6, none]
#guard [4, 3, 1].map (fun v : ℕ => lookupCode 3 (-(v : Base))) == [none, some 0, some 2]
#guard [15, 16, 17].map (fun v : ℕ => lookupCode 16 (v : Base)) == [some 31, some 32, none]
#guard [17, 16].map (fun v : ℕ => lookupCode 16 (-(v : Base))) == [none, some 0]
#guard inverts 3 && inverts 16
#guard refusesEachPole 3 && refusesEachPole 16
#guard (tableInverses 3 taus).any fun inv =>
  (List.finRange 4).all fun k => inverseAt inv k 7 == 0 && inverseAt inv k 65535 == 0

end ProtogaLattice.Tests.ExecLogUpLookup

#audit_axioms ProtogaLattice.Tests.ExecLogUpLookup.logUpBatchInverses
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.montgomery_eq
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.batchInverse_eq_map
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.batchInverse_eq
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.lookupCode_eq_some_iff
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.lookupCode_ne_none_iff
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.differences_ne_zero
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.tableInverses_isSome_iff
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.tableInverses_column
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.inverseAt_eq
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.inverseAt_eq_fromCode
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTable.combineInverses_eq
