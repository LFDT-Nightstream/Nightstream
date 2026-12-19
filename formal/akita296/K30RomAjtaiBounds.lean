import K30RomAjtaiLayout

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 420000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec Exec.IVC Exec.Compress Math Compression Compression.Verifier Compression.Algebra
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

variable (A : Fresh.Key)

theorem wellFormed : WellFormed (layout A) := by
  constructor <;> simp only [layout, shape, witness, counts, Slice.Fits, Verifier.Params.lanes] <;>
    decide

theorem countsNonzero : CountsNonzero (layout A) := by
  intro c _ n pos le
  rw [Ne, ZMod.natCast_eq_zero_iff]
  have small : n < Params.v1Modulus := lt_of_le_of_lt (show n ≤ 2 ^ 25 from le) (by decide)
  exact fun dvd => small.not_ge (Nat.le_of_dvd pos dvd)

theorem matrixSpec : MatrixSpec (verifier A) := by
  intro st ch ρ _
  simp [verifier, matrixTrue, show (layout A).matrices = 0 from rfl]

theorem error_le : Compression.Verifier.error (verifier A) ≤ K30.rate := by
  have noPublic : maxPublic (layout A) = 0 :=
    Nat.eq_zero_of_le_zero (Finset.sup_le fun _ _ => le_rfl)
  have cardF : Fintype.card Fresh.F = Params.v1Modulus := ZMod.card _
  have cardE : Fintype.card E = Params.v1Modulus ^ 2 := Fq2.card _ _
  unfold Compression.Verifier.error challengeError tauError
  rw [noPublic, cardF, cardE]
  simp only [verifier, layout, shape, witness, Verifier.Params.equations, Verifier.Params.lanes,
    ite_true, Finset.sum_const, nsmul_eq_mul]
  erw [Finset.card_univ, Fintype.card_fin]
  norm_num [Params.v1Modulus, K30.rate]

theorem shaped (V : Targets) (e : Values) : Shaped (layout A) (statement A V e) := by
  exact ⟨fun _ => by change 6 ≤ 25; decide, fun _ => List.length_replicate.ge, fun _ => le_rfl⟩

theorem padded : ∀ i ≥ 2^30, Split.registered (layout A) i = 0 := by
  intro i hi
  have outside : ¬ i / ((layout A).lanes * 2 ^ (layout A).keyBlockVars) < (layout A).rows := by
    change ¬ i / (64 * 2^19) < 17
    omega
  rw [Split.registered, keyTable, ite_eq_right outside]

end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.wellFormed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.countsNonzero
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.matrixSpec
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.error_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.shaped
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.padded
