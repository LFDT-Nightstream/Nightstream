import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.AnswerClock
import ProtogaLattice.Spec.Security.ModuleSIS.Read

/-! # Uniform Module-SIS success from the bits returned by a budgeted solver -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperAnswer

open Protocols.IVC AdaptiveFoldGame ModuleSISExperiment ModuleSISCoins KeyOracleAnswerClock Params.ModuleSISWire
open scoped BigOperators

private noncomputable def draw {width : ℕ} (encoded : List Bool → Bits width → List Bool) (key : MatrixInput) :
    ProbComp (Option ModuleSISOracle.Witness) :=
  letI := SampleableType.ofFintype (Bits width)
  uniformSample (Bits width) >>= fun r => pure (readWitness (2^19) 64 (encoded (seedBits (KeyOracleMatrixTape.bytes key)) r))

noncomputable def oracle {width : ℕ} (encoded : List Bool → Bits width → List Bool) : Params.ModuleSISGame.Oracle :=
  fun key => law (draw encoded key)

noncomputable def fairTape (width : ℕ) : PMF (Bits width) :=
  law (@uniformSample (Bits width) (SampleableType.ofFintype _))

theorem fairTape_mass (width : ℕ) (r : Bits width) : fairTape width r = (2^width : ENNReal)⁻¹ := by
  let _ := SampleableType.ofFintype (Bits width)
  rw [fairTape,law_point,SampleableType.prEvent_uniformSample_eq_singleton]
  simp

theorem oracle_eq {width : ℕ} (encoded : List Bool → Bits width → List Bool) :
    oracle encoded = answerOracle (fairTape width) (fun key => encoded (seedBits (KeyOracleMatrixTape.bytes key))) := by
  let _ := SampleableType.ofFintype (Bits width)
  funext key
  let read := fun r => readWitness (2^19) 64 (encoded (seedBits (KeyOracleMatrixTape.bytes key)) r)
  change law (uniformSample (Bits width) >>= fun r => pure (read r)) = (law (uniformSample (Bits width))).map read
  apply PMF.ext
  intro z
  rw [law_point,← PMF.toOuterMeasure_apply_singleton,PMF.toOuterMeasure_map_apply]
  change _ = (law (uniformSample (Bits width))).toOuterMeasure {r | read r = z}
  have comp : (uniformSample (Bits width) >>= fun r => pure (read r)) = read <$> uniformSample (Bits width) := bind_pure_comp ..
  rw [law_probability,comp,prEvent_map]

open Classical in
theorem success {width : ℕ} (encoded : List Bool → Bits width → List Bool) (ν : PMF MatrixInput)
    (uniform : Params.ModuleSISGame.Uniform ν) :
    Params.ModuleSISGame.success ν (oracle encoded) =
      𝔼 key, 𝔼 r, if writesSolution key (encoded (seedBits (KeyOracleMatrixTape.bytes key)) r) then (1:ℝ) else 0 := by
  change Params.ModuleSISGame.success ν (fun key => law (draw encoded key)) = _
  rw [KeyOracleWitness.uniform_success _ _ uniform]
  apply Finset.expect_congr rfl; intro key _
  let _ := SampleableType.ofFintype (Bits width)
  rw [draw,uniform_bind]
  apply Finset.expect_congr rfl; intro r _
  let xs := encoded (seedBits (KeyOracleMatrixTape.bytes key)) r
  have wins : (∃ z ∈ readWitness (2^19) 64 xs, solution key z) ↔ writesSolution key xs := by
    simp only [writesSolution,Option.mem_def,read_witness]
  rw [prEvent_pure]
  change (if ∃ z ∈ readWitness (2^19) 64 xs, solution key z then (1:ENNReal) else 0).toReal = if writesSolution key xs then (1:ℝ) else 0
  rw [if_congr wins rfl rfl]
  by_cases h : writesSolution key xs <;> simp only [h,↓reduceIte,ENNReal.toReal_one,ENNReal.toReal_zero]

open Classical in
private theorem normalize {width : ℕ} (a b : Bits width → Prop) (w : Bits width → ℕ) (i j m : ℕ)
    (lost : i*j*(∑ r, if a r ∧ ¬b r then 1 else 0) ≤ j*(∑ r, if a r then w r else 0)+i*(m*2^width)) :
    (i:ℝ)*j*(𝔼 r, if a r then (1:ℝ) else 0) ≤
      (i:ℝ)*j*(𝔼 r, if b r then (1:ℝ) else 0)+(j:ℝ)*(𝔼 r, if a r then (w r:ℝ) else 0)+(i:ℝ)*m := by
  have partition : (∑ r, if a r then 1 else 0) ≤ (∑ r, if b r then 1 else 0)+(∑ r, if a r ∧ ¬b r then 1 else 0) := by
    rw [← Finset.sum_add_distrib]; apply Finset.sum_le_sum; intro r _
    by_cases ha : a r <;> by_cases hb : b r <;> simp [ha,hb]
  have hn := Nat.mul_le_mul_left (i*j) partition
  rw [Nat.mul_add] at hn
  have total := hn.trans (Nat.add_le_add_left lost _)
  simp only [Fintype.expect_eq_sum_div_card,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,
    Nat.cast_pow,Nat.cast_ofNat,← mul_div_assoc,← add_div]
  have den : (0:ℝ) < 2^width := by positivity
  field_simp [ne_of_gt den]
  have cast := Nat.cast_le (α := ℝ) |>.mpr total
  push_cast at cast
  convert cast using 1; ring

open Classical in
theorem reduction {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : BytePipeline.Routine, ∀ (app : Encoding Application) (budget : ℕ → ℕ) (q inner outer : ℕ),
      let width := 256+(budget 256+q*5376)
      let source := KeyOracleOutput.profile p (256+budget 256) inner width
      ∃ encoded : List Bool → Bits width → List Bool, (profile source outer).Admits (fun _ => width) encoded ∧
        ∀ (base : Wire) (fuel : ℕ),
          let wire := FramedMSIS.wire base app
          let wins := KeyOracleClock.reportWins p budget q fuel wire
          ∃ work : MatrixInput → Bits width → ℕ,
            (∀ key r, KeyOracleClock.ReportCost p c d budget q fuel wire key r (work key r)) ∧
            ∀ ν, Params.ModuleSISGame.Uniform ν →
              ((inner+1:ℕ):ℝ)*(outer+1)*(𝔼 key, 𝔼 r, if wins key r then (1:ℝ) else 0) ≤
                ((inner+1:ℕ):ℝ)*(outer+1)*Params.ModuleSISGame.success ν
                  (answerOracle (fairTape width) (fun key => encoded (seedBits (KeyOracleMatrixTape.bytes key)))) +
                (outer+1)*(𝔼 key, 𝔼 r, if wins key r then (work key r:ℝ) else 0) +
                (inner+1)*meanBound source 36507222016 width := by
  obtain ⟨c,d,transfer⟩ := KeyOracleAnswerClock.transfer p
  refine ⟨c,d,?_⟩
  intro app budget q inner outer width source
  obtain ⟨encoded,admitted,bound⟩ := transfer app budget q inner outer
  refine ⟨encoded,admitted,?_⟩
  intro base fuel wire wins
  choose work costs bounds using bound base fuel
  refine ⟨work,costs,?_⟩
  intro ν uniform
  rw [← oracle_eq,success _ _ uniform]
  have per (key : MatrixInput) := normalize _ _ _ _ _ _ (bounds key)
  simp only [seedBits_length,KeyOracleMatrixTape.size,Nat.cast_add,Nat.cast_one] at per
  have avg := Finset.expect_le_expect (s := Finset.univ) (fun key _ => per key)
  simpa only [Finset.expect_add_distrib,← Finset.mul_expect,Finset.expect_const,Finset.univ_nonempty,
    Nat.cast_add,Nat.cast_one] using avg

end ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperAnswer
