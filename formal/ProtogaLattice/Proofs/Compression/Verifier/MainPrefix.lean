import ProtogaLattice.Proofs.Compression.Verifier.MainRounds
import ProtogaLattice.Foundations.Sumcheck.Computation.SumCheck

/-! # A main sum-check prover with access only to past challenges -/

namespace ProtogaLattice.Compression.Verifier.MainRounds

open ProtogaLattice.Exec ProtogaLattice.Compression.Lib LookupTail
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument

variable {K : Type} [Field K]

variable {F : Type} [Field F] [DecidableEq F] [Algebra F K] {P : Params F K}
  {c : Fin P.claims} {w : Window} {V : ℕ → F} {τ : Fin P.lookups → F} {codes : ℕ → ℕ}

/-- Round i takes only its first i challenges. The four coefficients have constant term first. -/
def online (P : Params F K) (st : Statement P) (W V : ℕ → F) (τ : Fin P.lookups → F)
    (ch : Challenges P) (c : Fin P.claims) (w : Window) (codes : ℕ → ℕ) (split : ℕ) :
    SumcheckProverC K P.witnessVars :=
  let tail := w.select (P.shape c) W codes
  let s := (P.shape c).witness
  let T := mainTables P st W V τ ch
  fun _ past => ⟨(cubicData (sample T P.witnessVars s tail split (ch.beta.take s.vars)
    (ch.xi c) (ch.lam c) (zeroInverse P τ ch.psi) (List.ofFn past))).toList⟩

theorem online_msgs (P : Params F K) (st : Statement P) (W V : ℕ → F) (τ : Fin P.lookups → F)
    (ch : Challenges P) (c : Fin P.claims) (w : Window) (codes : ℕ → ℕ) (split : ℕ)
    (draws : Fin P.witnessVars → K) (i : Fin P.witnessVars) :
    ((online P st W V τ ch c w codes split).msgs draws i).coeffs =
      List.ofFn (prover P st W V τ ch c w codes split draws i) := by
  simp only [SumcheckProverC.msgs, online, ofFn_take, prover, proverData, cached_eq, messages, cubic]
  refine List.ext_getElem (by simp) fun j h₁ h₂ => ?_
  rw [List.getElem_ofFn, Vector.getElem_toList]
  rfl

theorem online_toSpec (r : Candidate P c w V τ codes) (st : Statement P) (W : ℕ → F)
    (ch : Challenges P) (split : ℕ) (i : Fin P.witnessVars) (past : Fin i → K)
    (six : (6 : K) ≠ 0) :
    (online P st W V τ ch c w codes split).toSpec i past =
      combRound P.witnessVars (mainTables P st W V τ ch) mainComb (List.ofFn past) := by
  let draws := fun j : Fin P.witnessVars => if h : j.val < i.val then past ⟨j.val, h⟩ else 0
  have part : Fin.take i i.isLt.le draws = past := by
    funext j
    change (if h : j.val < i.val then past ⟨j.val, h⟩ else 0) = past j
    rw [dite_eq_left j.isLt]
  have quoted := online_msgs P st W V τ ch c w codes split draws i
  rw [SumcheckProverC.msgs, part] at quoted
  have short := prover_eq r st W ch split draws i six
  rw [← ofFn_take, part] at short
  rw [← short, ← toPoly_ofFn, ← quoted]
  rfl

end ProtogaLattice.Compression.Verifier.MainRounds
