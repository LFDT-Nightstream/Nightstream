import ProtogaLattice.Proofs.Compression.Argument.TableRounds
import ProtogaLattice.Implementation.Compression.Argument.Fresh

/-! # The fresh kind-15 sum-check from an honest lane witness -/

namespace ProtogaLattice.Exec.Compress.Lane.FreshRounds

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Relations
open ProtogaLattice.Compression.Lib IVC.Lane.CompressedArgument
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "q" => ProtogaLattice.Params.v1Modulus

variable {κ ℓ₀ ℓ₁ ℓz s : ℕ}

def expression (terms : List (Base × List (Fin s))) (b : ℕ) (γ : E) : TExpr E (s+2) :=
  .mul (.tab 0) (.add
    (TExpr.prodList ((rangeList b).map fun a : ℤ => .add (.tab (Fin.succ 0)) (.const (-(a : E)))))
    (.mul (.const γ) (TExpr.sumList (terms.map fun term =>
      .mul (.const (algebraMap Base E term.1)) (TExpr.prodList (term.2.map fun l => .tab l.succ.succ))))))

variable (cs : FieldCCS Base (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
  (x : (Fin ℓz → Bool) → Base) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
  (b : ℕ) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E)

theorem expression_eq : TableRounds.polynomial (expression cs.terms b γ) = freshComb cs b γ := by
  simp only [expression, TableRounds.polynomial, TableRounds.sumList, TableRounds.prodList,
    List.map_map, Function.comp_def, freshComb, ncComb, combPoly, map_neg, sub_eq_add_neg]
  rw [← List.prod_toFinset _ (rangeList_nodup b), toFinset_rangeList]

theorem complete (A : Matrix (Fin κ) (Fin (2^ℓ₁)) (NegaQ q (2^ℓ₀)))
    (hb : 1 ≤ b) (norm : (negaNorm q (2^ℓ₀)).vecNorm w ≤ b - 1)
    (sat : cs.Sat (pubSubst P x (freshZ L w))) (draws : Fin (ℓ₀ + ℓ₁) → E)
    (d : ℕ) (width : 1 + max (2*b-1) cs.degree ≤ d) :
    let msgs := TableRounds.messages _ d (freshTables cs P x L w α) (expression cs.terms b γ) draws
    ∃ value, checkRounds msgs draws 0 = some value ∧
      FreshCheck b cs P x (A *ᵥ w) α γ draws value
        (honestValues L (cs.priv P) (A *ᵥ w) draws 1 w) := by
  have rows := fresh_zero (E := E) cs P x L hb w norm sat
  have zero (t : ℕ → E) (ok : ∀ i < 2 ^ (ℓ₀ + ℓ₁), t i = 0) : mle (List.ofFn α) t = 0 := by
    rw [← mle_const (List.ofFn α) 0]
    exact mle_congr _ (fun i hi => ok i (by simpa using hi))
  have check := TableRounds.checked d (freshTables cs P x L w α) (expression cs.terms b γ) draws
    (by rw [expression_eq]; exact (totalDegree_freshComb_le cs b γ).trans width)
  rw [expression_eq, freshTruth_start, zero _ rows.1, zero _ rows.2, mul_zero, add_zero] at check
  exact ⟨_, check, freshCheck_honest A b cs P x L w α γ draws⟩

end ProtogaLattice.Exec.Compress.Lane.FreshRounds

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open Circuit Compress Compress.Lane
attribute [local instance] fact_nonSquare_v1
local notation "q" => Params.v1Modulus

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block q 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans
variable (runs : Runs (v1Runs h8 seed B spans)) (c : Fin k)
  (w : Fin (2^19) → RqC q 64) (d : FreshDraws)
local notation "W" => (fun j => RqC.toRq (w j))

noncomputable def laneFresh : Fin 25 → Chunk 9 :=
  TableRounds.messages 25 8 (CompressSetup.freshTablesOf runs c W d.alpha)
    (FreshRounds.expression (X c).dk.cs.toSpec.terms (X c).b d.gamma) d.rho

/-- The run supplies both the commitment and the width of its fresh messages. -/
theorem laneFresh_checked (ok : FreshOK (X c) (runs c).fresh w) :
    ∃ value, checkRounds (laneFresh h8 seed B spans runs c w d) d.rho 0 = some value ∧
      FreshCheck (X c).b (X c).dk.cs.toSpec (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
        (fun i => RqC.toRq ((runs c).fresh.1 i)) d.alpha d.gamma d.rho value
        (honestValues (layOf X c) (privOf X c) (fun i => RqC.toRq ((runs c).fresh.1 i)) d.rho 1 W) := by
  obtain ⟨cm,norm,sat⟩ := freshOK_spec ok
  have result := FreshRounds.complete (X c).dk.cs.toSpec (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
    (layOf X c) (X c).b W d.alpha d.gamma ((X c).key.map RqC.toRq) (by change 1 ≤ 2; decide) norm sat
    d.rho 8 (freshDegree_v1 h8 seed B spans c).le
  rw [cm] at result
  exact result

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
