import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperAnswer

/-! # Deployed seeded success of the clocked Paper 2 solver -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeededReduction

open AdaptiveFoldGame IdealDR011 IdealDR011.KeyOracleGame IdealDR011.KeyOracleSimulator
  KeyOracleAuxiliary Protocols.IVC ModuleSISCoins ModuleSISExperiment OracleComp OracleSpec

def returnedBits (report : KeyOracleDriver.Report) : List Bool :=
  match report.stop with
  | .returned bits => bits
  | _ => []

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]

def family (p : KeyOracleDriver.Program K L V) (budget : ℕ → ℕ) (fuel : ℕ) :
    KeyOracleWordSolver.Family budget := fun s r =>
  let tape := (proverTape budget s).symm r
  returnedBits <$> KeyOracleDriver.run p fuel
    (KeyOracleDriver.start p (seedBits (List.ofFn s) ++ List.ofFn tape)) 0

def seededRun (p : KeyOracleDriver.Program K L V) (budget : ℕ → ℕ) (fuel : ℕ) : Run budget := fun x r =>
  returnedBits (evalWithAnswerFn ⟨shakeWords⟩ (KeyOracleDriver.run p fuel
    (KeyOracleDriver.start p (x ++ List.ofFn r)) 0))

section
attribute [local irreducible] returnedBits KeyOracleDriver.run KeyOracleDriver.start shakeWords seedBits

theorem represents_seededRun (p : KeyOracleDriver.Program K L V) (budget : ℕ → ℕ) (fuel : ℕ) :
    KeyOracleWordSolver.represents (family p budget fuel) (seededRun p budget fuel) := by
  intro s r
  simp only [family,seededRun,evalWithAnswerFn_map]
  have width : budget (seedBits (List.ofFn s)).length = budget 256 := by simp [seedBits_length]
  have tape (n m : ℕ) (eq : n = m) (r : Fin n → Bool) :
      List.ofFn (cast (congrArg (fun j => Fin j → Bool) eq) r) = List.ofFn r := by
    cases eq
    rfl
  rw [show List.ofFn ((proverTape budget s).symm r) = List.ofFn r from tape _ _ width r]

end

open KeyOracleDriver in
theorem calls_of_fuel
    (p : Program K L V) (budget : ℕ → ℕ) (fuel : ℕ) :
    KeyOracleWordSolver.rawCalls (family p budget fuel) fuel := by
  intro s r table
  simp only [family,runLog_map]
  suffices h : ∀ (cfg : Config K L V) (used : ℕ), (runLog ⟨table⟩ (KeyOracleDriver.run p fuel cfg used)).length ≤ fuel from h _ 0
  induction fuel with
  | zero =>
    intro cfg used
    cases h : cfg.l <;> simp [KeyOracleDriver.run,h]
  | succ fuel ih =>
    intro cfg used
    rw [KeyOracleDriver.run.eq_1]
    split
    · simp
    · dsimp only
      split
      · exact Nat.le_succ_of_le (ih _ _)
      · split
        · simp
        · exact Nat.succ_le_succ (ih _ _)

private theorem limited {α : Type} (f : α → List Bool) (s : SetupSeed) (key : KeyCoefficients)
    (game : OracleComp Words α) (q : ℕ) (st : _) :
    let eval := fun {β : Type} (g : OracleComp Words β) =>
      ((simulateQ KeyOracleTape.finiteReply (simulateQ (cachedReply s key) g)).run st).1
    eval (KeyOracleTape.limit q (f <$> game)) = [] ∨
      eval (KeyOracleTape.limit q (f <$> game)) = f (eval game) := by
  induction game using OracleComp.inductionOn generalizing q st with
  | pure x => cases q <;> exact Or.inr rfl
  | query_bind x k ih =>
    cases q with
    | zero => exact Or.inl rfl
    | succ q =>
      let g := fun w => KeyOracleTape.limit q (f <$> k w)
      change ((simulateQ KeyOracleTape.finiteReply (simulateQ (cachedReply s key)
        (liftM (Words.query x) >>= g))).run st).1 = [] ∨ _
      change _ ∨ ((simulateQ KeyOracleTape.finiteReply (simulateQ (cachedReply s key)
        (liftM (Words.query x) >>= g))).run st).1 = _
      simp only [simulateQ_bind,simulateQ_spec_query,StateT.run_bind]
      exact ih _ q _

theorem report_of_solution (p : KeyOracleDriver.Program K L V) (base : Wire) (app : Encoding Application)
    (budget : ℕ → ℕ) (q fuel : ℕ) (key : MatrixInput) (r : Bits (256+(budget 256+q*5376)))
    (win : solution key (answer (FramedMSIS.wire base app) (family p budget fuel) q key (decode budget q r))) :
    KeyOracleClock.reportWins p budget q fuel (FramedMSIS.wire base app) key r := by
  let coins := decode budget q r
  let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
  let report := KeyOracleTape.tapeRun coins.1 (entries key) game coins.2.2
  let raw := KeyOracleTape.tapeRun coins.1 (entries key) (KeyOracleTape.limit q (returnedBits <$> game)) coins.2.2
  have h : solution key (ModuleSISOracle.witness (FramedMSIS.wire base app) coins.1 raw) := by
    simpa only [raw,game,coins,KeyOracleSetupTape.solverInput,answer,family,Equiv.symm_apply_apply] using win
  have nonempty : raw ≠ [] := by
    intro e
    apply h.1
    rw [e]
    rfl
  have eq : raw = returnedBits report :=
    (limited returnedBits coins.1 (entries key) game q (∅,List.ofFn coins.2.2)).resolve_left nonempty
  cases stop : report.stop with
  | returned bits =>
    exact ⟨bits,stop,by simpa only [eq,returnedBits,stop] using h⟩
  | malformed => exact False.elim (nonempty (eq.trans (by simp only [returnedBits,stop])))
  | exhausted => exact False.elim (nonempty (eq.trans (by simp only [returnedBits,stop])))

open scoped BigOperators
open Classical in
theorem deployed_reports (p : KeyOracleDriver.Program K L V) (base : Wire) (app : Encoding Application)
    (budget : ℕ → ℕ) (q fuel : ℕ) (A : Run budget) (gap : ℚ)
    (same : KeyOracleWordSolver.represents (family p budget fuel) A)
    (calls : KeyOracleWordSolver.rawCalls (family p budget fuel) q)
    (shake : KeyOracleWordSolver.shakeGap (FramedMSIS.wire base app) (family p budget fuel) gap) :
    (evidenceChance 32 A (solutionWins (FramedMSIS.wire base app)) : ℝ) - gap - 1/2^1132 ≤
      𝔼 key, 𝔼 r, if KeyOracleClock.reportWins p budget q fuel (FramedMSIS.wire base app) key r then (1:ℝ) else 0 := by
  have lower := ModuleSISExperiment.deployed _ A _ q gap same calls shake
  rw [ModuleSISExperiment.success,uniformSuccess_eq] at lower
  apply lower.trans
  apply Finset.expect_le_expect
  intro key _
  rw [bit_probability]
  apply Finset.expect_le_expect
  intro r _
  split_ifs with h h' h'
  · rfl
  · exact False.elim (h' (report_of_solution p base app budget q fuel key r h))
  · norm_num
  · rfl

open Classical in
theorem transfer (p : KeyOracleDriver.Program K L V) :
    ∃ c d : BytePipeline.Routine, ∀ (app : Encoding Application) (budget : ℕ → ℕ) (q inner outer : ℕ),
      let width := 256+(budget 256+q*5376)
      let source := KeyOracleOutput.profile p (256+budget 256) inner width
      ∃ encoded : List Bool → Bits width → List Bool,
        (KeyOracleAnswerClock.profile source outer).Admits (fun _ => width) encoded ∧
        ∀ (base : Wire) (fuel : ℕ),
          let wire := FramedMSIS.wire base app
          let wins := KeyOracleClock.reportWins p budget q fuel wire
          let B := family p budget fuel
          ∃ work : MatrixInput → Bits width → ℕ,
            (∀ key r, KeyOracleClock.ReportCost p c d budget q fuel wire key r (work key r)) ∧
            ∀ (A : Run budget) (gap : ℚ), KeyOracleWordSolver.represents B A →
              KeyOracleWordSolver.rawCalls B q → KeyOracleWordSolver.shakeGap wire B gap →
              ∀ ν, Params.ModuleSISGame.Uniform ν →
                (evidenceChance 32 A (solutionWins wire) : ℝ) - gap - 1/2^1132 -
                  (𝔼 key, 𝔼 r, if wins key r then (work key r:ℝ) else 0) / (inner+1) -
                  (KeyOracleAnswerClock.meanBound source 36507222016 width : ℝ) / (outer+1) ≤
                  Params.ModuleSISGame.success ν (Params.ModuleSISWire.answerOracle
                    (KeyOraclePaperAnswer.fairTape width) (fun key => encoded (seedBits (KeyOracleMatrixTape.bytes key)))) := by
  obtain ⟨c,d,h⟩ := KeyOraclePaperAnswer.reduction p
  refine ⟨c,d,?_⟩
  intro app budget q inner outer width source
  obtain ⟨encoded,admitted,transfer⟩ := h app budget q inner outer
  refine ⟨encoded,admitted,?_⟩
  intro base fuel wire wins B
  obtain ⟨work,cost,bound⟩ := transfer base fuel
  refine ⟨work,cost,?_⟩
  intro A gap same calls shake ν uniform
  have lower := deployed_reports p base app budget q fuel A gap same calls shake
  apply sub_le_sub_right (sub_le_sub_right lower _) _ |>.trans
  have upper := bound ν uniform
  simp only [Nat.cast_add,Nat.cast_one] at upper
  have hi : 0 < (inner:ℝ)+1 := by positivity
  have ho : 0 < (outer:ℝ)+1 := by positivity
  rw [sub_le_iff_le_add,sub_le_iff_le_add]
  apply (mul_le_mul_iff_right₀ (mul_pos hi ho)).mp
  convert upper using 1
  field_simp
  ring

open Classical in
theorem deployed_transfer (p : KeyOracleDriver.Program K L V) :
    ∃ c d : BytePipeline.Routine, ∀ (app : Encoding Application) (budget : ℕ → ℕ) (fuel inner outer : ℕ),
      let width := 256+(budget 256+fuel*5376)
      let source := KeyOracleOutput.profile p (256+budget 256) inner width
      ∃ encoded : List Bool → Bits width → List Bool,
        (KeyOracleAnswerClock.profile source outer).Admits (fun _ => width) encoded ∧
        ∀ (base : Wire),
          let wire := FramedMSIS.wire base app
          let wins := KeyOracleClock.reportWins p budget fuel fuel wire
          let B := family p budget fuel
          ∃ work : MatrixInput → Bits width → ℕ,
            (∀ key r, KeyOracleClock.ReportCost p c d budget fuel fuel wire key r (work key r)) ∧
            ∀ gap : ℚ, KeyOracleWordSolver.shakeGap wire B gap →
              ∀ ν, Params.ModuleSISGame.Uniform ν →
                (evidenceChance 32 (seededRun p budget fuel) (solutionWins wire) : ℝ) - gap - 1/2^1132 -
                  (𝔼 key, 𝔼 r, if wins key r then (work key r:ℝ) else 0) / (inner+1) -
                  (KeyOracleAnswerClock.meanBound source 36507222016 width : ℝ) / (outer+1) ≤
                  Params.ModuleSISGame.success ν (Params.ModuleSISWire.answerOracle
                    (KeyOraclePaperAnswer.fairTape width) (fun key => encoded (seedBits (KeyOracleMatrixTape.bytes key)))) := by
  obtain ⟨c,d,h⟩ := transfer p
  refine ⟨c,d,?_⟩
  intro app budget fuel inner outer width source
  obtain ⟨encoded,admitted,run⟩ := h app budget fuel inner outer
  refine ⟨encoded,admitted,?_⟩
  intro base wire wins B
  obtain ⟨work,cost,compare⟩ := run base fuel
  exact ⟨work,cost,fun gap => compare (seededRun p budget fuel) gap
    (represents_seededRun p budget fuel) (calls_of_fuel p budget fuel)⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeededReduction
