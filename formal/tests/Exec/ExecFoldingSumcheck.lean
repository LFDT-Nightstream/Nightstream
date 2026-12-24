import ProtogaLattice.Proofs.Folding.Lane.Sumcheck
import ProtogaLattice.Proofs.Folding.Merged.Sumcheck
import ProtogaLattice.Proofs.Folding.Range.Sumcheck
import tests.Meta.AxiomAudit

/-! # Substitution at folding sum-check callers -/

namespace ProtogaLattice.Tests.ExecFoldingSumcheck

open Exec Relations Protocols

/-- A polynomial identity for each prior challenge prefix preserves the oracle transcript
and message encodings for all labels and fixed round widths. -/
def PrefixReplacement : Prop :=
  ∀ {q r n : ℕ} [Fact q.Prime] (P : SumcheckProverC (Fq2 q r) n)
    (S : SumcheckProverC.Replacement P) (xof : Transcript → Nat → List UInt8)
    (absL sqL : String) (K : Fin n → ℕ),
    scRoundsProve xof absL sqL K S.run = scRoundsProve xof absL sqL K P ∧
      ∀ (i : Fin n) (prior : Fin i → Fq2 q r),
        encodeRound (compress (K i) (S.run i prior)) = encodeRound (compress (K i) (P i prior))

theorem prefixReplacement : PrefixReplacement := by
  intro q r n _ P S xof absL sqL K
  exact ⟨S.rounds xof absL sqL K, fun i prior => congrArg encodeRound (S.message _ i prior)⟩

/-- For all lane circuits a new prover gives identical statements, proof bytes and fold
states. -/
def LaneExecution : Prop :=
  ∀ {q r N M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (b : ℕ) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (pp : List UInt8),
    ∀ {s : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
        (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
        (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
        (S : LaneRounds.Strategy (κ := κ) (t := t) (r := r) cs b lay idx bits),
      LaneRounds.step xof cs b lay idx bits A pp S = laneHonestStep xof cs b lay idx bits A pp ∧
      LaneRounds.run xof cs b lay idx bits A pp S = laneHonestRun xof cs b lay idx bits A pp

theorem laneExecution : LaneExecution := by
  intro q r N M κ ℓ₀ ℓ₁ ℓz ℓ₂ t _ _ _ b lay idx A pp s xof cs bits S
  exact ⟨LaneRounds.step_eq xof cs b lay idx bits A pp S,
    LaneRounds.run_eq xof cs b lay idx bits A pp S⟩

/-- The DR-015 recovered-round verifier and DR-003 range verifier agree with their
original executions for every choice of prover and challenge path. -/
def MergedRangeChecks : Prop :=
  ∀ {q r N M κ ℓ₀ ℓ₁ s t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (α ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (β : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r),
    (∀ (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
      (inst : PointAccInst (RqC q N) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
      (P : MergedProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * 2) t) (S : P.Rounds),
      MergedProverC.check b idx cs x inst (P.replace S) α β γ ρ =
        MergedProverC.check b idx cs x inst P α β γ ρ) ∧
    ∀ (P : NCRqProverC q r N (ℓ₀ + ℓ₁)) (S : P.Rounds),
      (P.replace S).accepts b idx (α, γ, ρ) = P.accepts b idx (α, γ, ρ)

theorem mergedRangeChecks : MergedRangeChecks := by
  intro q r N M κ ℓ₀ ℓ₁ s t _ _ _ b idx α ρ β γ
  exact ⟨fun cs x inst P S => MergedProverC.check_eq b idx cs x inst P α β γ ρ S,
    fun P S => NCRqProverC.accepts_eq b idx P S (α, γ, ρ)⟩

/-- On valid inputs every replacement passes the executable merged verifier with
the recovered messages, and the claims on both openings are exact. -/
def MergedComplete : Prop :=
  ∀ {q r N M κ ℓ₀ ℓ₁ s t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (x : Fin (cs.w + cs.w) → Fin q) (inst : PointAccInst (RqC q N) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (β : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (S : (mergedHonestC b idx cs inst w0 w1).Rounds),
    N ≤ M → 1 ≤ b → cs.pubOf (decodeC w1) = x →
    MergedValid (negaCoeffRep q N) idx (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))
      (binEquiv ℓ₁) b cs.toSpec cs.pubSet (cs.pubVals x) (toRqAcc inst)
      (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i)) →
    let p := (mergedHonestC b idx cs inst w0 w1).replace S
    MergedProverC.check b idx cs x inst p α β γ ρ = true ∧
      p.toSpec.Exact Fq2.basis (binEquiv ℓ₁) cs.toSpec cs.pubSet (toRqAcc inst)
        (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i)) (α, β, γ, ρ)

theorem mergedComplete : MergedComplete := @MergedProverC.complete

end ProtogaLattice.Tests.ExecFoldingSumcheck

#audit_axioms ProtogaLattice.Exec.SumcheckProverC.Replacement.toSpec
#audit_axioms ProtogaLattice.Exec.SumcheckProverC.Replacement.message
#audit_axioms ProtogaLattice.Exec.SumcheckProverC.Replacement.path
#audit_axioms ProtogaLattice.Exec.SumcheckProverC.Replacement.rounds
#audit_axioms ProtogaLattice.Exec.TExpr.Line.prover_eq
#audit_axioms ProtogaLattice.Exec.TExpr.Stored.width
#audit_axioms ProtogaLattice.Exec.TExpr.Stored.height
#audit_axioms ProtogaLattice.Exec.TExpr.Stored.tables_eq
#audit_axioms ProtogaLattice.Exec.TExpr.Stored.prover_tables
#audit_axioms ProtogaLattice.Exec.laneFsProof_replace
#audit_axioms ProtogaLattice.Exec.LaneRounds.stored
#audit_axioms ProtogaLattice.Exec.LaneRounds.step_eq
#audit_axioms ProtogaLattice.Exec.LaneRounds.run_eq
#audit_axioms ProtogaLattice.Exec.LaneRounds.step_complete
#audit_axioms ProtogaLattice.Exec.LaneRounds.run_decide
#audit_axioms ProtogaLattice.Exec.MergedProverC.replace_toSpec
#audit_axioms ProtogaLattice.Exec.MergedProverC.stored
#audit_axioms ProtogaLattice.Exec.MergedProverC.honest_toSpec
#audit_axioms ProtogaLattice.Exec.MergedProverC.messages_eq
#audit_axioms ProtogaLattice.Exec.MergedProverC.check_eq
#audit_axioms ProtogaLattice.Exec.MergedProverC.check_iff
#audit_axioms ProtogaLattice.Exec.NCRqProverC.replace_toSpec
#audit_axioms ProtogaLattice.Exec.NCRqProverC.accepts_eq
#audit_axioms ProtogaLattice.Exec.NCRqProverC.complete
#audit_axioms ProtogaLattice.Tests.ExecFoldingSumcheck.prefixReplacement
#audit_axioms ProtogaLattice.Tests.ExecFoldingSumcheck.laneExecution
#audit_axioms ProtogaLattice.Tests.ExecFoldingSumcheck.mergedRangeChecks
#audit_axioms ProtogaLattice.Exec.MergedProverC.check_of_accepts
#audit_axioms ProtogaLattice.Exec.MergedProverC.complete
#audit_axioms ProtogaLattice.Tests.ExecFoldingSumcheck.mergedComplete
