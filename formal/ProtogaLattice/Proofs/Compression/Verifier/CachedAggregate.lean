import ProtogaLattice.Proofs.Compression.Verifier.MainPrefix
import ProtogaLattice.Proofs.Compression.Verifier.AggregateRounds

/-! # Substituting cached lookup rounds in the kind-15 aggregate argument -/

namespace ProtogaLattice.Compression.Verifier

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane.CompressedArgument
open ProtogaLattice.Math ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
attribute [local instance] Circuit.fact_nonSquare_v1

namespace MainRounds

variable {K F : Type} [Field K] [Field F] [DecidableEq F] [Algebra F K]
  {P : Params F K} {c : Fin P.claims} {w : LookupTail.Window}
  {V : ℕ → F} {τ : Fin P.lookups → F} {codes : ℕ → ℕ}

/-- The optimized main messages agree coefficient for coefficient with the table prover. -/
theorem table_eq (r : LookupTail.Candidate P c w V τ codes) (st : Statement P) (W : ℕ → F)
    (ch : Challenges P) (split : ℕ) (draws : Fin P.witnessVars → K) (six : (6 : K) ≠ 0) :
    prover P st W V τ ch c w codes split draws =
      TableRounds.messages P.witnessVars 3 (mainTables P st W V τ ch) expression draws := by
  funext i j
  have eq := TableRounds.messages_eq 3 (mainTables P st W V τ ch) expression draws
    (by rw [polynomial_expression]; exact mainComb_degree) i
  rw [polynomial_expression, ← prover_eq r st W ch split draws i six] at eq
  have same := congrArg (fun p : Polynomial K => p.coeff j.val) eq
  simp only [← toPoly_ofFn, UPoly.coeff_toPoly, UPoly.coeff, List.getD, List.getElem?_ofFn,
    dite_eq_left j.isLt, Option.getD_some] at same
  exact same.symm

end MainRounds

namespace MainLane

open LookupTail

local notation "q" => ProtogaLattice.Params.v1Modulus

def codes (bound : ℕ) (W : ℕ → Base) (i : ℕ) : ℕ := (W i + bound).val

/-- The full slice split into chunks with at most the requested number of bits. -/
def window (vars bits : ℕ) : Window :=
  ⟨min bits vars, 0, 2 ^ (vars - min bits vars)⟩

theorem candidate {P : Params Base E} {st : Statement P} {W : ℕ → Base} (wf : WellFormed P)
    (relation : Relation P st W) (τ : Fin P.lookups → Base)
    (c : Fin P.claims) (tab : (P.shape c).lookup = true) (isolated : Isolated P c)
    (small : 2 * (P.shape c).bound < q) (bits : ℕ) :
    Candidate P c (window (P.shape c).witness.vars bits) (inverses P W τ) τ
      (codes (P.shape c).bound W) := by
  refine ⟨wf, tab, isolated, min_le_right .., ?_, ?_⟩
  · simp only [window, zero_add, ← pow_add, Nat.sub_add_cancel (min_le_right ..), le_refl]
  intro k y hy
  rw [inverses_honest wf W τ c tab k y hy]
  obtain ⟨v, hv, eq⟩ := (relation c).2.2 tab y hy
  rw [codes, eq, tableValue, sub_add_cancel, ZMod.val_natCast_of_lt (by omega),
    fromCode, ite_eq_left (by omega), tableValue]

namespace Batch

variable {κ ℓ₀ ℓ₁ ℓz s n : ℕ} (B : Batch κ ℓ₀ ℓ₁ ℓz s n)
  (τ : Fin B.params.lookups → Base) (ch : Challenges B.params)
  (c : Fin n) (bits split : ℕ) {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}
  (a : Argument steps valid) (four : B.params.lookups = 4)
  (fits : B.params.witnessVars < q) (draws : Fin B.params.witnessVars → E)
  (width : B.params.laneVars + B.params.keyBlockVars < q)
  (zeta : Fin (B.params.laneVars + B.params.keyBlockVars) → E)

variable (packed : Packed B.layout (ℓ₀ + ℓ₁) B.bound B.table)
variable (norm : ∀ d, B.table d = true →
    (negaNorm q (2 ^ ℓ₀)).vecNorm (B.witness d) ≤ B.bound d)
  (small : ∀ d, B.table d = true → 2 * B.bound d < q)

include packed norm small in
theorem eligible (tab : B.table c = true) :
    Candidate B.params c (window (B.layout.witness c).vars bits) (inverses B.params B.W τ) τ
      (codes (B.bound c) B.W) :=
  candidate (B.wellFormed packed) (B.relation packed norm) τ c tab
    (fun d ne _ => packed.separate c d ne) (small c tab) bits

noncomputable def withAggregate : Argument steps valid :=
  let V := inverses B.params B.W τ
  let msgs := MainRounds.prover B.params B.statement B.W V τ ch c (window (B.layout.witness c).vars bits)
    (codes (B.bound c) B.W) split draws
  {B.reference τ ch a four fits draws width zeta with rounds := ⟨⟨_,fits⟩,msgs⟩}

include packed norm small in
theorem withAggregate_eq (tab : B.table c = true) :
    B.withAggregate τ ch c bits split a four fits draws width zeta =
      B.reference τ ch a four fits draws width zeta := by
  have eq := MainRounds.table_eq (B.eligible τ c bits packed norm small tab) B.statement B.W ch split draws
    (by decide)
  dsimp only [withAggregate]
  rw [eq]
  rfl

end Batch
end MainLane
end ProtogaLattice.Compression.Verifier
