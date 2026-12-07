import ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Profile
import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.Units

/-! # Ideal matrix success for a seeded driver that makes no oracle queries -/

namespace ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver
open Turing Protocols.IVC AdaptiveFoldGame KeyOracleSeededReduction
  IdealDR011 IdealDR011.KeyOracleGame KeyOracleSolution KeyOracleWordSolver
  SeededKernelCoverage UniformKernelBound Math FixedSetupKernel OracleComp
open scoped UniformKernelBound BigOperators
attribute [local instance] FinTM2.kFin FinTM2.ΛFin FinTM2.σFin

attribute [local irreducible] Params.v1Modulus Finset.filter Finset.univ eventMass

private theorem eligible_at_zero (wire : Wire) (s : SetupSeed) (raw : List Bool) {A : KeyOracleSolution.Key}
    (hit : wins wire s A raw) : wins wire s 0 raw := by
  have facts := hit.choose_spec.choose_spec
  exact ⟨_,_,facts.1,facts.2.1,Matrix.zero_mulVec _,facts.2.2.2⟩

open Classical in
theorem fixed_report_exact (wire : Wire) (s : SetupSeed) (raw : List Bool) :
    eventMass (fun A : KeyOracleSolution.Key => wins wire s A raw) =
      if wins wire s 0 raw then 1/(Q : ℚ)^1088 else 0 := by
  classical
  split
  next valid =>
    let v := valid.choose_spec.choose
    have facts := valid.choose_spec.choose_spec
    let z := fun j => RqC.toRq (v j)
    have keys : Finset.univ.filter (fun A => wins wire s A raw) = annihilators z := by
      ext A
      simp only [annihilators,Finset.mem_filter,Finset.mem_univ,true_and]
      constructor
      · intro hit
        have other := hit.choose_spec.choose_spec
        have same : v = hit.choose_spec.choose := congrArg (fun e => (e.2 : SeededKernelCoverage.Vector)) (Option.some.inj (facts.1.symm.trans other.1))
        dsimp only [z]
        rw [same]
        exact other.2.2.1
      · intro kernel
        exact ⟨_,v,facts.1,facts.2.1,kernel,facts.2.2.2⟩
    have density := UniformKernelUnits.short_density_eq z facts.2.1 facts.2.2.2
    unfold eventMass uniformMass
    rw [keys]
    apply (Rat.cast_inj (α := ℝ)).mp
    push_cast only [Rat.cast_div,Rat.cast_natCast,Rat.cast_one,Rat.cast_pow]
    exact density
  next impossible =>
    have empty : Finset.univ.filter (fun A => wins wire s A raw) = ∅ := by
      ext A; simp [show ¬wins wire s A raw from fun h => impossible (eligible_at_zero wire s raw h)]
    simp only [eventMass,uniformMass,empty,Finset.card_empty,Nat.cast_zero,zero_div]

theorem fixed_report (wire : Wire) (s : SetupSeed) (raw : List Bool) :
    eventMass (fun A : KeyOracleSolution.Key => wins wire s A raw) ≤ 1/(Q : ℚ)^1088 := by
  rw [fixed_report_exact]
  split
  · exact le_rfl
  · positivity

attribute [local irreducible] wins ringMatrix

private theorem add_error {x y cap loss : ℚ} (h : |x-y| < loss) (bound : y ≤ cap) : x ≤ cap+loss := by
  linarith only [(abs_lt.mp h).2,bound]

theorem raw_report (wire : Wire) (s : SetupSeed) (raw : List Bool) :
    eventMass (fun table => rawWin wire s (pure raw) table) ≤ 1/(Q : ℚ)^1088 + 1/(2^1132 : ℚ) := by
  let event := fun A => wins wire s A raw
  have h := oracle_sampler_error s (fun key => event (ringMatrix key))
  rw [eventMass_congr ringMatrix event] at h
  have bound : eventMass event ≤ 1/(Q : ℚ)^1088 := fixed_report wire s raw
  change eventMass (fun t => event (ringMatrix (sample (t ∘ oracleInput s)))) ≤ _
  exact add_error h bound

theorem pure_run (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k))
    (n b D : ℕ) (cfg : KeyOracleDriver.Config (Slots M) (Label M) (Reg M)) (used : ℕ) :
    ∃ report, KeyOracleDriver.run (program M finite n b) D cfg used = pure report := by
  induction D generalizing cfg used with
  | zero => rcases cfg with ⟨_|l,v,st⟩ <;> exact ⟨_,rfl⟩
  | succ D ih =>
    rcases cfg with ⟨_|l,v,st⟩
    · exact ⟨_,rfl⟩
    · exact ih _ _

theorem ideal_success (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k))
    (n b D : ℕ) (bits : ℕ → ℕ) (wire : Wire) :
    KeyOracleWordSolver.ideal wire (family (program M finite n b) bits D) ≤ 1/(Q : ℚ)^1088 + 1/(2^1132 : ℚ) := by
  apply Finset.expect_le Finset.univ_nonempty
  intro s _
  apply Finset.expect_le Finset.univ_nonempty
  intro r _
  unfold family
  dsimp only
  obtain ⟨report,h⟩ := pure_run M finite n b D (KeyOracleDriver.start _ _) 0
  rw [h]
  exact raw_report wire s (returnedBits report)

theorem gap_bounds (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k))
    (n b D : ℕ) (bits : ℕ → ℕ) (wire : Wire) (gap : ℚ) :
    let p := program M finite n b
    let success := evidenceChance 32 (seededRun p bits D) (solutionWins wire)
    let comparison := shakeGap wire (family p bits D) gap
    (success ≤ gap → comparison) ∧ (comparison → success ≤ gap + (1/(Q : ℚ)^1088 + 1/(2^1132 : ℚ))) := by
  classical
  intro p success comparison
  have same := deployed_average wire _ _ (represents_seededRun p bits D)
  have nonneg : 0 ≤ KeyOracleWordSolver.ideal wire (family p bits D) := by
    apply Finset.expect_nonneg
    intro s _
    apply Finset.expect_nonneg
    intro r _
    unfold eventMass uniformMass
    positivity
  have upper := ideal_success M finite n b D bits wire
  change (success ≤ gap → _ ≤ _) ∧ (_ ≤ _ → success ≤ _)
  change success = _ at same
  rw [← same]
  constructor
  · exact fun h => h.trans (le_add_of_nonneg_left nonneg)
  · intro h
    exact h.trans (by rw [add_comm]; exact add_le_add_right upper _)

theorem profile_from_gap (P : MachineProfile) (wire : Wire) (deadline : ℕ) (gap : ℚ)
    (assumption : ∀ (bits : ℕ → ℕ) (A : Run bits) (S : ExpectedTime P.time bits A),
      (∀ n, bits n ≤ P.tape.eval n) → controlSize S.machine.tm ≤ P.control →
      let p := program S.machine S.finiteAlphabet 256 (bits 256)
      shakeGap wire (family p bits (fuel P.control deadline)) gap) :
    BoundedSuccess (solutionWins wire) P
      (gap + (1/(Q : ℚ)^1088 + 1/(2^1132 : ℚ)) + ((P.time.eval 256 : ℕ) : ℚ)/(deadline+1)) := by
  intro bits A admitted
  obtain ⟨tape,S,size⟩ := admitted
  let p := program S.machine S.finiteAlphabet 256 (bits 256)
  let D := fuel P.control deadline
  have capped := (gap_bounds S.machine S.finiteAlphabet 256 (bits 256) D bits wire gap).2 (assumption bits A S tape size)
  have tail := (abs_le.mp (bounded_loss S size deadline (solutionWins wire))).2
  change evidenceChance 32 A (solutionWins wire) - evidenceChance 32 (seededRun p bits D) (solutionWins wire) ≤ _ at tail
  exact (sub_le_iff_le_add'.mp tail).trans (add_le_add_left capped _)

theorem gap_from_profile (P : MachineProfile) (wire : Wire) (deadline : ℕ) (ε : ℚ)
    (hard : BoundedSuccess (solutionWins wire) P ε) (bits : ℕ → ℕ) (A : Run bits)
    (S : ExpectedTime P.time bits A) (tape : ∀ n, bits n ≤ P.tape.eval n) (size : controlSize S.machine.tm ≤ P.control) :
    let p := program S.machine S.finiteAlphabet 256 (bits 256)
    let D := fuel P.control deadline
    shakeGap wire (family p bits D) (ε + ((P.time.eval 256 : ℕ) : ℚ)/(deadline+1)) := by
  intro p D
  apply (gap_bounds S.machine S.finiteAlphabet 256 (bits 256) D bits wire _).1
  have lower := (abs_le.mp (bounded_loss S size deadline (solutionWins wire))).1
  have original := hard bits A ⟨tape,S,size⟩
  change _ ≤ evidenceChance 32 A (solutionWins wire) - evidenceChance 32 (seededRun p bits D) (solutionWins wire) at lower
  linarith only [original,lower]

end ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver
