import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Auxiliary

/-! # Preseed observations in the programmed DR-011 word experiment -/

namespace ProtogaLattice.Exec.IdealDR011.KeyOracleProgramming

open KeyOracleGame OracleComp Finset
open scoped BigOperators Classical
open ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleAuxiliary (chance)

attribute [local irreducible] embed eventMass seedOf seedsRead oracleInput sample
set_option maxRecDepth 8192 in
theorem preseed_event {α : Type} (before : OracleComp Words α)
    (event : SetupSeed → α → Table → KeyCoefficients → Prop) :
    (𝔼 s : SetupSeed, eventMass (fun t : Table =>
       event s (evalWithAnswerFn ⟨t⟩ before) t (sample (t ∘ oracleInput s)))) ≤
    (𝔼 p : Table × KeyCoefficients, eventMass (fun s : SetupSeed =>
       event s (evalWithAnswerFn ⟨p.1⟩ before) (embed p.1 s p.2) p.2)) +
    (𝔼 p : Table × KeyCoefficients, ((runLog ⟨p.1⟩ before).length : ℚ) / 2^256) + 1 / 2^1132 := by
  let hybrid := fun (s : SetupSeed) (p : Table × KeyCoefficients) =>
    event s (evalWithAnswerFn ⟨embed p.1 s p.2⟩ before) (embed p.1 s p.2) p.2
  have first (s : SetupSeed) := (abs_lt.mp (joint_law s
    (fun t key => event s (evalWithAnswerFn ⟨t⟩ before) t key))).1
  have compare (p : Table × KeyCoefficients) :
      eventMass (fun s => hybrid s p) ≤ eventMass (fun s =>
        event s (evalWithAnswerFn ⟨p.1⟩ before) (embed p.1 s p.2) p.2) +
        ((runLog ⟨p.1⟩ before).length : ℚ) / 2^256 := by
    let bad := fun s : SetupSeed => s ∈ seedsRead p.1 before
    apply le_trans (eventMass_le_add _ _ bad ?_) (add_le_add_right (prequery_loss p.1 before) _)
    intro s yes
    by_cases h : bad s
    · exact Or.inr h
    · have eq := (unchanged p.1 before s (fun e => swapStream (p.1 (oracleInput s e)) (p.2 e)) h).1
      left
      change event s (evalWithAnswerFn ⟨embed p.1 s p.2⟩ before) (embed p.1 s p.2) p.2 at yes
      have he : evalWithAnswerFn ⟨p.1⟩ before = evalWithAnswerFn ⟨embed p.1 s p.2⟩ before := by
        unfold embed
        exact eq
      exact (congrArg (fun a => event s a (embed p.1 s p.2) p.2) he).mpr yes
  have exchange : (𝔼 s, eventMass (hybrid s)) = 𝔼 p, eventMass (fun s => hybrid s p) := by
    simp_rw [chance]
    exact Finset.expect_comm ..
  calc
    _ ≤ 𝔼 s : SetupSeed, (eventMass (hybrid s) + 1 / 2^1132) := by
      apply Finset.expect_le_expect
      intro s _
      change _ ≤ eventMass (fun p : Table × KeyCoefficients =>
        event s (evalWithAnswerFn ⟨embed p.1 s p.2⟩ before) (embed p.1 s p.2) p.2) + _
      exact (neg_lt_sub_iff_lt_add'.mp (first s)).le
    _ ≤ _ := by
      rw [Finset.expect_add_distrib,Fintype.expect_const,exchange]
      apply add_le_add_left
      rw [← Finset.expect_add_distrib]
      exact Finset.expect_le_expect (fun p _ => compare p)

end ProtogaLattice.Exec.IdealDR011.KeyOracleProgramming

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleWordSolver

open IdealDR011 IdealDR011.KeyOracleGame IdealDR011.KeyOracleProgramming IdealDR011.KeyOracleSimulator
  KeyOracleSolution SeededKernelCoverage Protocols.IVC OracleComp
open scoped BigOperators Classical

theorem preseed_success {α : Type} (wire : Wire) (before : OracleComp Words α)
    (post : SetupSeed → α → KeyOracleWordSolver.Solver) :
    (𝔼 s : SetupSeed, eventMass (fun t : Table =>
      rawWin wire s (post s (evalWithAnswerFn ⟨t⟩ before)) t)) ≤
    (𝔼 p : Table × KeyCoefficients, eventMass (fun s : SetupSeed =>
      uniformWin wire s (simulateQ (simulator s) (post s (evalWithAnswerFn ⟨p.1⟩ before))) p)) +
    (𝔼 p : Table × KeyCoefficients, ((runLog ⟨p.1⟩ before).length : ℚ) / 2^256) + 1 / 2^1132 := by
  unfold rawWin uniformWin
  simp_rw [simulation]
  exact preseed_event before (fun s a t key =>
    wins wire s (ringMatrix key) (evalWithAnswerFn ⟨t⟩ (post s a)))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleWordSolver
