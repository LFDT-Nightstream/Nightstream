import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Output
import ProtogaLattice.Spec.Security.ModuleSIS.FramedMSIS

/-! # Reading the integer Module-SIS answer from a canonical solver output -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitness

open Protocols.IVC BytePipeline AdaptiveFoldGame IdealDR011 ModuleSISCoins ModuleSISExperiment
open OracleSpec OracleComp
open scoped BigOperators

def coefficients (v : WitnessVector (2^19)) : ModuleSISOracle.Witness :=
  fun i j => centre ((v i).coeff j)

theorem coefficients_eq (v : WitnessVector (2^19)) : coefficients v = ModuleSISCoefficients.lift v := by
  funext i j
  rw [ModuleSISCoefficients.lift,RqC.cf_toRq]
  exact centre_eq_valMinAbs _

def read (app : Encoding Application) (output : List Bool) : Option ModuleSISOracle.Witness := do
  let bits ← KeyOracleOutput.payload output
  let evidence ← FramedMSIS.decodeAt (2^19) app bits
  return coefficients evidence.2

theorem read_iff (base : Wire) (app : Encoding Application) (key : MatrixInput) (seed : SetupSeed) (out : List Bool) :
    (∃ z ∈ read app out, solution key z) ↔
      ∃ bits, KeyOracleOutput.payload out = some bits ∧
        solution key (ModuleSISOracle.witness (FramedMSIS.wire base app) seed bits) := by
  cases payload : KeyOracleOutput.payload out with
  | none => simp [read,payload]
  | some bits =>
    cases parsed : FramedMSIS.decodeAt (2^19) app bits with
    | none =>
      change FramedMSIS.decodeAt 524288 app bits = none at parsed
      simp [read,payload,ModuleSISOracle.witness,FramedMSIS.wire,FramedMSIS.decode,parsed,
        solution,Params.ModuleSISGame.solution]
    | some e =>
      change FramedMSIS.decodeAt 524288 app bits = some e at parsed
      simp [read,payload,ModuleSISOracle.witness,FramedMSIS.wire,FramedMSIS.decode,parsed,coefficients_eq]

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
  (p : KeyOracleDriver.Program K L V) (c d : Routine)

def answer (app : Encoding Application) (budget : ℕ → ℕ) (q limit : ℕ) (key : MatrixInput)
    (tape : Bits (256+(budget 256+q*5376))) : Option ModuleSISOracle.Witness :=
  read app (KeyOracleOutput.output p c d (256+budget 256) limit
    (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)))

noncomputable def oracle (app : Encoding Application) (budget : ℕ → ℕ) (q limit : ℕ) (key : MatrixInput) :
    ProbComp (Option ModuleSISOracle.Witness) :=
  letI := SampleableType.ofFintype (Bits (256+(budget 256+q*5376)))
  uniformSample _ >>= fun tape => pure (answer p c d app budget q limit key tape)

open Classical in
theorem probability (app : Encoding Application) (budget : ℕ → ℕ) (q limit : ℕ) (key : MatrixInput) :
    (Pr{let out ← oracle p c d app budget q limit key}[∃ z ∈ out, solution key z]).toReal =
      𝔼 tape, if ∃ z ∈ answer p c d app budget q limit key tape, solution key z then (1 : ℝ) else 0 := by
  let _ := SampleableType.ofFintype (Bits (256+(budget 256+q*5376)))
  rw [oracle,uniform_bind]
  apply Finset.expect_congr rfl
  intro tape _
  rw [prEvent_pure]
  split <;> simp_all

open Classical in
private theorem average {T : Type} [Fintype T] (a b : T → Prop) (w : T → ℕ) (limit : ℕ)
    (lost : (limit+1)*(∑ t, if a t ∧ ¬b t then 1 else 0) ≤ ∑ t, if a t then w t else 0) :
    ((limit:ℝ)+1)*(𝔼 t, if a t then (1:ℝ) else 0) ≤
      ((limit:ℝ)+1)*(𝔼 t, if b t then (1:ℝ) else 0) + (𝔼 t, if a t then (w t:ℝ) else 0) := by
  have partition : (∑ t, if a t then 1 else 0 : ℕ) ≤
      (∑ t, if b t then 1 else 0) + (∑ t, if a t ∧ ¬b t then 1 else 0) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro t _
    by_cases ha : a t <;> by_cases hb : b t <;> simp [ha,hb]
  have natBound := (Nat.mul_le_mul_left (limit+1) partition).trans
    (show _ ≤ (limit+1)*(∑ t, if b t then 1 else 0) + (∑ t, if a t then w t else 0) by
      rw [Nat.mul_add]; exact Nat.add_le_add_left lost _)
  simp only [Fintype.expect_eq_sum_div_card,← mul_div_assoc,← add_div]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  exact_mod_cast natBound

open Classical in
theorem reduction :
    ∃ c d : Routine,
      (∀ n limit width, (KeyOracleOutput.profile p n limit width).Admits (fun _ => width)
        (fun x r => KeyOracleOutput.output p c d n limit (machineInput x (List.ofFn r)))) ∧
      ∀ (base : Wire) (app : Encoding Application) (budget : ℕ → ℕ) (q fuel : ℕ) (key : MatrixInput),
        let wire := FramedMSIS.wire base app
        let wins := KeyOracleClock.reportWins p budget q fuel wire key
        ∃ work : Bits (256+(budget 256+q*5376)) → ℕ,
          (∀ tape, KeyOracleClock.ReportCost p c d budget q fuel wire key tape (work tape)) ∧
          ∀ limit : ℕ, ((limit:ℝ)+1)*(𝔼 tape, if wins tape then (1:ℝ) else 0) ≤
            ((limit:ℝ)+1)*(Pr{let out ← oracle p c d app budget q limit key}[∃ z ∈ out, solution key z]).toReal +
            (𝔼 tape, if wins tape then (work tape:ℝ) else 0) := by
  obtain ⟨c,d,profile,go⟩ := KeyOracleOutput.budgeted_loss p
  refine ⟨c,d,profile,fun base app budget q fuel key => ?_⟩
  obtain ⟨work,prices,loss⟩ := go budget q fuel (FramedMSIS.wire base app) key
  refine ⟨work,prices,fun limit => ?_⟩
  rw [probability]
  have eqv (tape) : (∃ z ∈ answer p c d app budget q limit key tape, solution key z) ↔
      KeyOracleOutput.success p c d budget q limit (FramedMSIS.wire base app) key tape :=
    read_iff base app key _ _
  simp only [eqv]
  exact average _ _ work limit (loss limit)

noncomputable def paperOracle (app : Encoding Application) (budget : ℕ → ℕ) (q limit : ℕ) : Params.ModuleSISGame.Oracle :=
  fun key => law (oracle p c d app budget q limit key)

open scoped ENNReal in
theorem uniform_success (draw : MatrixInput → ProbComp (Option ModuleSISOracle.Witness))
    (ν : PMF MatrixInput) (uniform : Params.ModuleSISGame.Uniform ν) :
    Params.ModuleSISGame.success ν (fun key => law (draw key)) =
      𝔼 key, (Pr{let out ← draw key}[∃ z ∈ out, solution key z]).toReal := by
  unfold Params.ModuleSISGame.success Params.ModuleSISGame.event
  rw [PMF.toOuterMeasure_bind_apply,tsum_fintype]
  let chance (key : MatrixInput) := Pr{let out ← draw key}[∃ z ∈ out, solution key z]
  have term (key : MatrixInput) : ((law (draw key)).map
      (⟨key, ·⟩ : _ → Σ _ : MatrixInput, Option ModuleSISOracle.Witness)).toOuterMeasure
      {pair | ∃ z ∈ pair.2, solution pair.1 z} = chance key := by
    rw [PMF.toOuterMeasure_map_apply]
    exact law_probability _ _
  have weight (k : MatrixInput) : ν k = (Fintype.card MatrixInput : ℝ≥0∞)⁻¹ := uniform k
  simp only [term,weight,← Finset.mul_sum,ENNReal.toReal_mul,ENNReal.toReal_inv,ENNReal.toReal_natCast,
    Fintype.expect_eq_sum_div_card]
  have finite (k : MatrixInput) : chance k ≠ ∞ := ne_top_of_le_ne_top (by simp) (prEvent_le_one ..)
  rw [ENNReal.toReal_sum (fun k _ => finite k)]
  exact inv_mul_eq_div _ _

open scoped ENNReal in
theorem paper_success (app : Encoding Application) (budget : ℕ → ℕ) (q limit : ℕ)
    (ν : PMF MatrixInput) (uniform : Params.ModuleSISGame.Uniform ν) :
    Params.ModuleSISGame.success ν (paperOracle p c d app budget q limit) =
      𝔼 key, (Pr{let out ← oracle p c d app budget q limit key}[∃ z ∈ out, solution key z]).toReal :=
  uniform_success _ ν uniform

open Classical in
theorem uniform_reduction :
    ∃ c d : Routine,
      (∀ n limit width, (KeyOracleOutput.profile p n limit width).Admits (fun _ => width)
        (fun x r => KeyOracleOutput.output p c d n limit (machineInput x (List.ofFn r)))) ∧
      ∀ (base : Wire) (app : Encoding Application) (budget : ℕ → ℕ) (q fuel : ℕ),
        let wire := FramedMSIS.wire base app
        let wins := KeyOracleClock.reportWins p budget q fuel wire
        ∃ work : MatrixInput → Bits (256+(budget 256+q*5376)) → ℕ,
          (∀ key tape, KeyOracleClock.ReportCost p c d budget q fuel wire key tape (work key tape)) ∧
          ∀ (limit : ℕ) (ν : PMF MatrixInput), Params.ModuleSISGame.Uniform ν →
            ((limit:ℝ)+1)*(𝔼 key, 𝔼 tape, if wins key tape then (1:ℝ) else 0) ≤
            ((limit:ℝ)+1)*Params.ModuleSISGame.success ν (paperOracle p c d app budget q limit) +
            (𝔼 key, 𝔼 tape, if wins key tape then (work key tape:ℝ) else 0) := by
  obtain ⟨c,d,profile,go⟩ := reduction p
  refine ⟨c,d,profile,fun base app budget q fuel => ?_⟩
  choose work prices bound using go base app budget q fuel
  refine ⟨work,prices,fun limit ν uniform => ?_⟩
  rw [paper_success p c d app budget q limit ν uniform]
  have avg := Finset.expect_le_expect (s := Finset.univ) (fun key _ => bound key limit)
  simpa only [Finset.expect_add_distrib,← Finset.mul_expect] using avg

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitness
