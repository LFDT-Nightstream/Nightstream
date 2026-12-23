import ProtogaLattice.Proofs.Compression.Argument.TableRounds
import ProtogaLattice.Proofs.Compression.Verifier.MainLane
import ProtogaLattice.Spec.Compression.Argument.Relation

/-! # The kind-15 main and key sum-checks on a single lane batch -/

namespace ProtogaLattice.Compression.Verifier

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane.CompressedArgument
open ProtogaLattice.Math ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
attribute [local instance] Circuit.fact_nonSquare_v1

namespace MainRounds

variable {K : Type} [Field K]

def expression : TExpr K 6 :=
  .add (.add (.mul (.tab 0) (.add (.tab 1) (.mul (.const (-1)) (.mul (.tab 2) (.tab 3)))))
    (.mul (.tab 2) (.tab 4))) (.mul (.tab 5) (.tab 3))

theorem polynomial_expression : TableRounds.polynomial (expression (K := K)) = mainComb := by
  simp [expression, TableRounds.polynomial, mainComb, sub_eq_add_neg]

end MainRounds

namespace MainLane.Batch

local notation "q" => ProtogaLattice.Params.v1Modulus

variable {κ ℓ₀ ℓ₁ ℓz s n : ℕ} (B : Batch κ ℓ₀ ℓ₁ ℓz s n)
  (τ : Fin B.params.lookups → Base) (ch : Challenges B.params)
  {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}
  (a : Argument steps valid) (four : B.params.lookups = 4)
  (fits : B.params.witnessVars < q) (draws : Fin B.params.witnessVars → E)
  (width : B.params.laneVars + B.params.keyBlockVars < q)
  (zeta : Fin (B.params.laneVars + B.params.keyBlockVars) → E)

noncomputable def reference : Argument steps valid :=
  let P := B.params
  let ρ := List.ofFn draws
  let V := inverses P B.W τ
  {a with
    rounds := ⟨⟨_,fits⟩, TableRounds.messages _ 3 (mainTables P B.statement B.W V τ ch) MainRounds.expression draws⟩
    witnessValue := mle ρ (fun x => algebraMap Base E (B.W x))
    inverseValues := fun j => columnAt P V ρ (Fin.cast four.symm j)
    keyPart := keyTrue P ch ρ
    keyRounds := ⟨⟨_,width⟩, TableRounds.messages _ 2 (keyTables ch ρ) TableRounds.product zeta⟩
    keyValue := mle (List.ofFn zeta ++ rowPoint P.rowVars ch.omega)
      (keyTable P.lanes P.keyBlockVars P.rows fun i j h => algebraMap Base E (P.key i j h))}

variable (packed : Packed B.layout (ℓ₀ + ℓ₁) B.bound B.table)
    (norm : ∀ d, B.table d = true → (negaNorm q (2 ^ ℓ₀)).vecNorm (B.witness d) ≤ B.bound d)
    (small : ∀ d, B.table d = true → 2 * B.bound d < q)
    (regular : ∀ d, B.table d = true → ∀ j, ∀ v < 2 * B.bound d + 1, τ j ≠ tableValue (B.bound d) v)
    (rows : κ ≤ 2 ^ B.rowVars) (rowPointOK : ∀ i < B.rowVars, 1 + ch.omega ^ 2 ^ i ≠ 0)
    (keyFits : ℓ₁ ≤ B.layout.keyBlockVars) (zeros : ℕ) (col : Fin 2 → E)

include packed norm small regular rows rowPointOK keyFits in
theorem aggregate :
    let out := B.reference τ ch a four fits draws width zeta
    let path : AggregateDraws out B.params := ⟨τ, ch, draws, col, zeta⟩
    ∃ main key, CheckedAggregate out path (B.verifier 2 zeros) four B.statement main key := by
  intro out path
  let P := B.params
  let ρ := List.ofFn draws
  have shaped := B.shaped packed
  have key_fits (i : Fin P.claims) : (P.shape i).witness.vars - P.laneVars ≤ P.keyBlockVars := by
    change Fin n at i
    change (B.layout.witness i).vars - ℓ₀ ≤ B.layout.keyBlockVars
    rw [packed.size, Nat.add_sub_cancel_left]
    exact keyFits
  have block_fits (i : Fin P.claims) : (uses P ch ρ i).blocks ≤ 2 ^ P.keyBlockVars :=
    (shaped.blocks_le i).trans (Nat.pow_le_pow_right (by decide) (key_fits i))
  have start : cubeSum (P.laneVars + P.keyBlockVars)
      (fun i => keyTables ch ρ 0 i * keyTables ch ρ 1 i) = keyTrue P ch ρ := by
    rw [cubeSum_eq_sum_range, show 2 ^ (P.laneVars + P.keyBlockVars) =
      P.lanes * 2 ^ P.keyBlockVars by rw [pow_add]; rfl]
    exact key_sum P.lanes P.keyBlockVars _ _ _ block_fits (pow_pos two_pos _)
  have key := TableRounds.product_checked (keyTables ch ρ) zeta
  rw [start, key_check_honest ch ρ _ (B.wellFormed packed) B.statement shaped List.length_ofFn
    List.length_ofFn rows rowPointOK key_fits] at key
  let V := inverses P B.W τ
  have wf := B.wellFormed packed
  have mat : MatrixSpec (B.verifier 2 zeros) :=
    Compress.Lane.matrixSpec_laneVerifier B.key B.lanes B.cs B.bound B.table B.lookups B.rowVars
      B.layout 2 zeros
  have main := TableRounds.checked 3 (mainTables P B.statement B.W V τ ch) MainRounds.expression draws
    (by rw [MainRounds.polynomial_expression]; exact mainComb_degree)
  have sums (f : Fin P.lookups → E) :
      ∑ j, f j = ∑ i : Fin 4, f (Fin.cast four.symm i) :=
    ((finCongr four.symm).sum_comp f).symm
  rw [MainRounds.polynomial_expression, main_truth_nil, honest_sum _ _ _ _ _ wf
      (B.relation packed norm) (B.counts_honest packed) (inverses_honest wf B.W τ)
      (tables_distinct small) regular, main_check_honest _ _ _ _ _ _ _ wf shaped List.length_ofFn mat,
    sums (fun j => ch.psi j * columnAt P V (List.ofFn draws) j),
    sums (fun j => ch.psi j * algebraMap Base E (τ j) * columnAt P V (List.ofFn draws) j)] at main
  exact ⟨_, _, rfl, rfl, main, key, shaped, regular, rowPointOK, rfl, rfl⟩

end MainLane.Batch
end ProtogaLattice.Compression.Verifier
