import ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Cutoff
import ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Driver
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.BoundedSolver
import ProtogaLattice.Implementation.Machines.Bytecode.MachineOutput

/-! # Seeded Module-SIS reduction for every profile-admitted machine -/

namespace ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver
open Turing Protocols.IVC AdaptiveFoldGame KeyOracleSeededReduction
attribute [local instance] FinTM2.kFin FinTM2.ΛFin FinTM2.σFin

def fuel (control deadline : ℕ) := deadline + 2*(deadline*control)+3

theorem agree {bits : ℕ → ℕ} {A : Run bits} {time : Polynomial ℕ} (S : ExpectedTime time bits A)
    {control deadline : ℕ} (size : controlSize S.machine.tm ≤ control)
    (x : List Bool) (r : Fin (bits x.length) → Bool) (early : S.steps x r ≤ deadline) :
    let p := program S.machine S.finiteAlphabet x.length (bits x.length)
    seededRun p bits (fuel control deadline) x r = A x r := by
  obtain ⟨h⟩ := S.computes x r
  have length := binary_output_length_le S.machine h
  rw [List.length_map] at length
  have cost := Nat.mul_le_mul early size
  let total := 1+h.steps+(2*(A x r).length+2)
  let cap := fuel control deadline
  have within : total ≤ cap := by
    dsimp [total,cap,fuel]
    have := h.steps_le_m
    omega
  have run := execute S.machine S.finiteAlphabet x (List.ofFn r) (A x r) h.steps (cap-total) h.evals_in_steps
  dsimp only at run
  rw [show 1+h.steps+(2*(A x r).length+2)+(cap-total) = cap by omega] at run
  simp only [List.length_ofFn] at run
  dsimp only [seededRun]
  rw [run]
  rfl

theorem profile {bits : ℕ → ℕ} (P : MachineProfile) (A : Run bits) (admitted : P.Admits bits A) :
    ∃ S : ExpectedTime P.time bits A, controlSize S.machine.tm ≤ P.control ∧
      ∀ (x : List Bool) (r : Fin (bits x.length) → Bool),
        let b := bits x.length
        let p := program S.machine S.finiteAlphabet x.length b
        seededRun p bits (fuel P.control (P.time.eval x.length * 2^b)) x r = A x r := by
  obtain ⟨_,S,size⟩ := admitted
  refine ⟨S,size,fun x r => agree S size x r ?_⟩
  exact (Finset.single_le_sum (f := S.steps x) (fun _ _ => Nat.zero_le _) (Finset.mem_univ r)).trans (S.expected x)

theorem deployed_profile {bits : ℕ → ℕ} (P : MachineProfile) (A : Run bits) (admitted : P.Admits bits A) :
    ∃ S : ExpectedTime P.time bits A, controlSize S.machine.tm ≤ P.control ∧
      ∀ event, let p := program S.machine S.finiteAlphabet 256 (bits 256)
               let bound := fuel P.control (P.time.eval 256 * 2^bits 256)
               evidenceChance 32 (seededRun p bits bound) event = evidenceChance 32 A event := by
  obtain ⟨S,size,same⟩ := profile P A admitted
  refine ⟨S,size,fun event => ?_⟩
  dsimp only [evidenceChance]
  apply congrArg (fun z : ℚ => z / Fintype.card (Fin 32 → UInt8))
  apply Finset.sum_congr rfl
  intro seed _
  let x := seedBits (List.ofFn seed)
  have width : x.length = 256 := by simp [x,seedBits_length]
  have matchTape := fun r => same x r
  dsimp only at matchTape
  simp only [width] at matchTape
  have eq : seededRun (program S.machine S.finiteAlphabet 256 (bits 256)) bits
      (fuel P.control (P.time.eval 256 * 2^bits 256)) x = A x := by
    funext r; exact matchTape r
  dsimp [x] at eq
  rw [eq]

open ModuleSISCoins ModuleSISExperiment Params.ModuleSISWire KeyOracleBasisHardness
attribute [local irreducible] KeyOracleBoundedSolver.solverProfile program basisSuccess KeyOracleSeededReduction.family KeyOracleSeededReduction.seededRun in
theorem seeded_bound {bits : ℕ → ℕ} (P : MachineProfile) (A : Run bits) (admitted : P.Admits bits A)
    (app : Encoding Application) (base : Wire) {I Q : Type} {k : ℕ} [Fintype Q]
    (task : BasisTask I) (δ : ℚ) (rule : TapeRule (k+3) Q) (start resume : Q) (e : ℕ)
    (bridge : BasisTransfer task δ rule start resume e) (target : ℝ) (margin : target < basisSuccess) :
    ∃ S : ExpectedTime P.time bits A, controlSize S.machine.tm ≤ P.control ∧
      let p := program S.machine S.finiteAlphabet 256 (bits 256)
      let f := fuel P.control (P.time.eval 256 * 2^bits 256)
      let w := 256+(bits 256+f*5376)
      let profile := KeyOracleBoundedSolver.solverProfile p bits f
      let u := 2^19 + ⌈1 / δ⌉₊
      ∀ gap : ℚ, KeyOracleWordSolver.shakeGap (FramedMSIS.wire base app) (family p bits f) gap →
        WorstCaseHard task u (reductionControl k (Fintype.card Q) profile w e)
          (fun i => task.fuel i*w+task.fuel i)
          (fun i => reductionDeadline k (Fintype.card Q) (task.fuel i) profile w e u (task.payload i) target) target →
        (evidenceChance 32 A (solutionWins (FramedMSIS.wire base app)) : ℝ) <
          δ+(gap:ℝ)+IdealDR011.KeyOracleGame.paddingLoss := by
  obtain ⟨S,size,same⟩ := deployed_profile P A admitted
  refine ⟨S,size,?_⟩
  intro p f w profile u gap shake hard
  rw [← same]
  exact KeyOracleBoundedSolver.worst_case p app bits f base gap shake task δ rule start resume e bridge target margin hard

theorem bounded_loss {bits : ℕ → ℕ} {A : Run bits} {time : Polynomial ℕ} (S : ExpectedTime time bits A)
    {C : ℕ} (size : controlSize S.machine.tm ≤ C) (deadline : ℕ) (event : List UInt8 → List Bool → Prop) :
    let p := program S.machine S.finiteAlphabet 256 (bits 256)
    let f := fuel C deadline
    |evidenceChance 32 A event - evidenceChance 32 (seededRun p bits f) event| ≤
      ((time.eval 256 : ℕ) : ℚ)/(deadline+1) := by
  apply AttackerCutoff.replacement_loss S
  intro seed r x early
  have width : x.length = 256 := by simp [x,seedBits_length]
  have h := agree S size x r early
  dsimp only at h
  simpa only [width] using h

attribute [local irreducible] KeyOracleBoundedSolver.solverProfile program basisSuccess family seededRun in
theorem profile_advantage (P : MachineProfile) (app : Encoding Application) (base : Wire)
    (deadline : ℕ) (gap ε : ℚ) {I Q : Type} {k : ℕ} [Fintype Q]
    (task : BasisTask I) (δ : ℚ) (rule : TapeRule (k+3) Q) (start resume : Q) (e : ℕ)
    (bridge : BasisTransfer task δ rule start resume e) (target : ℝ) (margin : target < basisSuccess)
    (assumptions : ∀ (bits : ℕ → ℕ) (A : Run bits) (S : ExpectedTime P.time bits A),
      (∀ n, bits n ≤ P.tape.eval n) → controlSize S.machine.tm ≤ P.control →
      let p := program S.machine S.finiteAlphabet 256 (bits 256)
      let f := fuel P.control deadline
      let w := 256+(bits 256+f*5376)
      let profile := KeyOracleBoundedSolver.solverProfile p bits f
      let u := 2^19 + ⌈1 / δ⌉₊
      KeyOracleWordSolver.shakeGap (FramedMSIS.wire base app) (family p bits f) gap ∧
        WorstCaseHard task u (reductionControl k (Fintype.card Q) profile w e)
          (fun i => task.fuel i*w+task.fuel i)
          (fun i => reductionDeadline k (Fintype.card Q) (task.fuel i) profile w e u (task.payload i) target) target)
    (total : (δ:ℝ)+gap+IdealDR011.KeyOracleGame.paddingLoss+(((P.time.eval 256 : ℕ) : ℚ)/(deadline+1):ℚ) ≤ ε) :
    ∀ (bits : ℕ → ℕ) (A : Run bits), P.Admits bits A →
      evidenceChance 32 A (solutionWins (FramedMSIS.wire base app)) ≤ ε := by
  intro bits A admitted
  obtain ⟨tape,S,size⟩ := admitted
  obtain ⟨shake,hard⟩ := assumptions bits A S tape size
  let p := program S.machine S.finiteAlphabet 256 (bits 256)
  let f := fuel P.control deadline
  let event := solutionWins (FramedMSIS.wire base app)
  have lattice := KeyOracleBoundedSolver.worst_case p app bits f base gap shake task δ rule start resume e bridge target margin hard
  have cost := (abs_le.mp (bounded_loss S size deadline event)).2
  change evidenceChance 32 A event - evidenceChance 32 (seededRun p bits f) event ≤ _ at cost
  change (evidenceChance 32 (seededRun p bits f) event : ℝ) < _ at lattice
  have realCost := (Rat.cast_le (K := ℝ)).mpr cost
  push_cast only [Rat.cast_sub] at realCost
  exact_mod_cast (by linarith only [total,realCost,lattice] : (evidenceChance 32 A event : ℝ) ≤ ε)

end ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver
