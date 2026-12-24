import ProtogaLattice.Foundations.Sumcheck.Refinement
import ProtogaLattice.Proofs.Compression.Verifier.AggregateRounds
import ProtogaLattice.Proofs.Folding.Sumcheck

/-! # Replacing table provers by prefix-correct sum-check machines -/

namespace ProtogaLattice.Exec

variable {K : Type} [Field K] {n : ℕ} {S : RoundSpec K n}

def Refinement.toReplacement (A : Refinement S) (P : SumcheckProverC K n)
    (same : ∀ i pre, P.toSpec i pre = S.round i pre) : SumcheckProverC.Replacement P :=
  ⟨⟨#[], A.prover⟩, fun i pre => (A.prefix_correct i pre).trans (same i pre).symm⟩

end ProtogaLattice.Exec

namespace ProtogaLattice.Compression.Verifier.MainRounds

open ProtogaLattice.Exec ProtogaLattice.Compression.Lib

variable {K : Type} [Field K] {n : ℕ}

def ofToSpec {T : Fin 6 → ℕ → K} {p : SumcheckProverC K n}
    (same : ∀ i pre, p.toSpec i pre = combRound n T mainComb (List.ofFn pre)) :
    SumcheckProverC.Replacement (TExpr.prover (TableRounds.columns n T) expression) where
  tables := #[]
  run := p
  agree i pre := by
    have ref := TableRounds.online T expression i pre
    rw [polynomial_expression] at ref
    exact (same i pre).trans ref.symm

end ProtogaLattice.Compression.Verifier.MainRounds
