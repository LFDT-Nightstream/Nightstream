import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.LoadedRun
import ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup
import ProtogaLattice.Spec.Security.ModuleSIS.ReductionRun

/-! # Canonical machine and expected time for the Paper 2 reduction -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReductionMachine

open Turing Protocols.IVC Params.ModuleSISWire AdaptiveFoldGame KeyOracleRunMean

def controlBeforeCleanup (tapes states : ℕ) (profile : MachineProfile) (bits e : ℕ) :=
  KeyOracleOuterStep.controlBound tapes states + profile.control + 6*bits + e + 4038

def timeBeforeCleanup (tapes fuel : ℕ) (profile : MachineProfile) (bits e u : ℕ) (payload : List Bool) :=
  let n := (reductionInput u payload).length
  let b := widthBase u payload
  let load := 2*n + 2*fuel + 4 + KeyOracleWidthLoader.time e u payload + b + 1
  let simulate := fuel * stepBound tapes (invocationBase profile bits) (64*b^e) + 2*(n+2*fuel)+3
  load + simulate + 2

def meanBound (tapes states fuel : ℕ) (profile : MachineProfile) (bits e u : ℕ) (payload : List Bool) :=
  (reductionInput u payload).length + (fuel*bits+fuel) + 2 +
    timeBeforeCleanup tapes fuel profile bits e u payload * (controlBeforeCleanup tapes states profile bits e + 1)

theorem admitted {k : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (profile : MachineProfile) (bits e : ℕ) (encoded : List Bool → Block bits → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ tm : TM2ComputableAux (Option Bool) Bool,
      (∀ j, Finite (tm.tm.Γ j)) ∧ controlSize tm.tm ≤ 4*controlBeforeCleanup (k+3) (Fintype.card Q) profile bits e + 5 ∧
      ∀ (fuel u : ℕ) (payload : List Bool) (reply : List Bool → Block bits → List Bool),
        let input := reductionInput u payload
        let width := 64*(widthBase u payload)^e
        (∀ a r, reply (matrix a) r = replyString width (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)) →
        (∀ raw : List Bool, raw.length = fuel*bits+fuel →
          let z := playLoaded rule start resume reply fuel input raw
          (∃ out, z.1 = some out) ∧ ∀ event ∈ z.2, ∃ a, event.1 = matrix a) →
        ∃ steps : Block (fuel*bits+fuel) → ℕ,
          (∀ raw, ∃ out, (playLoaded rule start resume reply fuel input (List.ofFn raw)).1 = some out ∧
            Nonempty (TM2OutputsInTime tm.tm ((machineInput input (List.ofFn raw)).map tm.inputAlphabet.symm)
              (some (out.map tm.outputAlphabet.symm)) (steps raw))) ∧
          ∑ raw, steps raw ≤ 2^(fuel*bits+fuel) * meanBound (k+3) (Fintype.card Q) fuel profile bits e u payload := by
  obtain ⟨P,finite,control,outer⟩ := KeyOracleOuterOutput.admitted rule start resume profile bits encoded admits
  let m := KeyOracleLoadedRun.machine bits rule start resume P e
  let tm : TM2ComputableAux (Option Bool) Bool :=
    { tm := OutputCleanup.machine m (OutputCleanup.auxiliaries m)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _ }
  let C := controlBeforeCleanup (k+3) (Fintype.card Q) profile bits e
  have cm : controlSize m ≤ C := by
    dsimp only [m,C,controlBeforeCleanup]
    rw [KeyOracleLoadedRun.control,KeyOracleInputLoader.control]
    change controlSize (KeyOracleOuterOutput.outputMachine (bits := bits) rule start resume P) + _ + 5 ≤ _
    omega
  have pushBound := (OutputCleanup.maxPushes_le m).trans cm
  refine ⟨tm,?_,(OutputCleanup.control_bound m).trans (by omega),?_⟩
  · rintro (j|(j|j))
    · exact finite j
    · cases j
      case input => exact inferInstanceAs (Finite (Option Bool))
      all_goals exact inferInstanceAs (Finite Bool)
    · exact inferInstanceAs (Finite (Option Bool))
  intro fuel u payload reply input width agrees paths
  obtain ⟨outerTime,run,avg⟩ := outer fuel width input reply agrees paths
  choose out last output halted written ran using run
  let load := 2*input.length + 2*fuel + 4 + KeyOracleWidthLoader.time e u payload + widthBase u payload + 1
  let before raw := load + outerTime raw + 2
  let rawSize := input.length + (fuel*bits+fuel) + 1
  let N := 2^(fuel*bits+fuel)
  have all (raw : Block (fuel*bits+fuel)) :
      ∃ final : m.Cfg, final.l = none ∧ final.stk m.k₁ = out raw ∧
        BytePipeline.BlockMap.Runs m (initList m (machineInput input (List.ofFn raw))) final (before raw) :=
    KeyOracleLoadedRun.run bits rule start resume P e fuel u payload _ (out raw) List.length_ofFn (outerTime raw)
      ⟨last raw,halted raw,written raw,ran raw⟩
  have counted : ∑ raw, before raw ≤ N * timeBeforeCleanup (k+3) fuel profile bits e u payload := by
    let bound := fuel * stepBound (k+3) (invocationBase profile bits) width + 2*(input.length+2*fuel)+3
    change ∑ raw, outerTime raw ≤ N * bound at avg
    change ∑ raw, (load+outerTime raw+2) ≤ N * (load+bound+2)
    simp only [Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,nsmul_eq_mul,Nat.mul_add]
    have card : Fintype.card (Block (fuel*bits+fuel)) = N := by simp [Block,N]
    rw [card]
    exact Nat.add_le_add_right (Nat.add_le_add_left avg _) _
  refine ⟨fun raw => rawSize + before raw * (C+1) + 1,?_,?_⟩
  · intro raw
    obtain ⟨final,stop,answer,path⟩ := all raw
    obtain ⟨_,⟨result⟩⟩ := OutputCleanup.clean_return m path stop
    rw [answer] at result
    refine ⟨out raw,output raw,?_⟩
    change Nonempty (TM2OutputsInTime tm.tm ((machineInput input (List.ofFn raw)).map id) (some ((out raw).map id)) _)
    simp only [List.map_id_fun]
    have size : (machineInput input (List.ofFn raw)).length = rawSize := by simp [machineInput,rawSize]; omega
    exact ⟨{ result with steps_le_m := result.steps_le_m.trans (by
      rw [size]; exact Nat.add_le_add_right (Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.add_le_add_right pushBound 1)) _) 1) }⟩
  · have card : Fintype.card (Block (fuel*bits+fuel)) = N := by simp [Block,N]
    simp only [Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,nsmul_eq_mul,← Finset.sum_mul,card]
    change N*rawSize + (∑ raw, before raw)*(C+1) + N*1 ≤ N * _
    have bound := Nat.mul_le_mul_right (C+1) counted
    change _ ≤ N * (input.length+(fuel*bits+fuel)+2+timeBeforeCleanup (k+3) fuel profile bits e u payload*(C+1))
    calc
      _ ≤ N*rawSize + (N * timeBeforeCleanup (k+3) fuel profile bits e u payload)*(C+1) + N*1 := by omega
      _ = _ := by dsimp only [rawSize]; ring

theorem reduction {k : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (profile : MachineProfile) (bits e : ℕ) (encoded : List Bool → Block bits → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ tm : TM2ComputableAux (Option Bool) Bool,
      (∀ j, Finite (tm.tm.Γ j)) ∧ controlSize tm.tm ≤ 4*controlBeforeCleanup (k+3) (Fintype.card Q) profile bits e + 5 ∧
      ∀ (fuel u : ℕ) (payload : List Bool),
        let solver := fun a => encoded (seedBits (KeyOracleMatrixTape.bytes a))
        MatrixPaths rule start resume solver e fuel u payload →
        ∃ steps : Block (fuel*bits+fuel) → ℕ,
          (∀ raw, ∃ out, (reductionRun rule start resume solver e fuel u payload (List.ofFn raw)).1 = some out ∧
            Nonempty (TM2OutputsInTime tm.tm
              ((machineInput (reductionInput u payload) (List.ofFn raw)).map tm.inputAlphabet.symm)
              (some (out.map tm.outputAlphabet.symm)) (steps raw))) ∧
          ∑ raw, steps raw ≤ 2^(fuel*bits+fuel) * KeyOracleReductionMachine.meanBound (k+3) (Fintype.card Q) fuel profile bits e u payload := by
  obtain ⟨tm,alphabet,size,run⟩ := admitted rule start resume profile bits e encoded admits
  refine ⟨tm,alphabet,size,?_⟩
  intro fuel u payload solver paths
  let width := 64*(widthBase u payload)^e
  exact run fuel u payload (matrixReply width solver) (matrixReply_at width solver) paths

def machineReturns (tm : TM2ComputableAux (Option Bool) Bool) (input : List (Option Bool))
    (good : List Bool → Prop) (steps : ℕ) : Prop :=
  ∃ out, good out ∧ Nonempty (TM2OutputsInTime tm.tm (input.map tm.inputAlphabet.symm)
    (some (out.map tm.outputAlphabet.symm)) steps)

private theorem deadline {n : ℕ} (good : Block n → Prop) (steps : Block n → ℕ) (limit mean : ℕ)
    (cost : ∑ raw, steps raw ≤ 2^n * mean) :
    tapeSuccess good - (mean:ℝ)/(limit+1) ≤ tapeSuccess (fun raw => good raw ∧ steps raw ≤ limit) := by
  classical
  let indicator (p : Block n → Prop) (r : Block n) : ℕ := if p r then 1 else 0
  let count (p : Block n → Prop) := ∑ r, indicator p r
  have freq (p : Block n → Prop) : tapeSuccess p = (count p:ℕ) / (2^n:ℝ) := by
    simp [tapeSuccess,count,indicator,Nat.card_eq_fintype_card,Fintype.card_subtype]
  let onTime (r : Block n) := good r ∧ steps r ≤ limit
  have per (r : Block n) : (limit+1)*indicator good r ≤
      (limit+1)*indicator onTime r + steps r := by
    by_cases h : good r <;> by_cases t : steps r ≤ limit <;> simp [indicator,onTime,h,t]; omega
  have total : (limit+1)*count good ≤ (limit+1)*count onTime + 2^n*mean := by
    exact (by simpa only [← Finset.mul_sum,Finset.sum_add_distrib,count] using
      Finset.sum_le_sum (s := Finset.univ) (fun r _ => per r) :
      (limit+1)*count good ≤ (limit+1)*count onTime + ∑ r, steps r).trans
        (Nat.add_le_add_left cost _)
  change tapeSuccess good - _ ≤ tapeSuccess onTime
  rw [freq,freq]
  have h := Nat.cast_le (α := ℝ) |>.mpr total
  push_cast at h
  field_simp
  linarith

theorem physical_success {k : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (profile : MachineProfile) (bits e : ℕ) (encoded : List Bool → Block bits → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ tm : TM2ComputableAux (Option Bool) Bool,
      (∀ j, Finite (tm.tm.Γ j)) ∧ controlSize tm.tm ≤ 4*controlBeforeCleanup (k+3) (Fintype.card Q) profile bits e + 5 ∧
      ∀ (fuel u : ℕ) (payload : List Bool),
        let solver := fun a => encoded (seedBits (KeyOracleMatrixTape.bytes a))
        MatrixPaths rule start resume solver e fuel u payload →
        ∃ steps : Block (fuel*bits+fuel) → ℕ,
          (∑ raw, steps raw ≤ 2^(fuel*bits+fuel) * meanBound (k+3) (Fintype.card Q) fuel profile bits e u payload) ∧
          ∀ good : List Bool → Prop,
            let wins := fun raw : Block (fuel*bits+fuel) =>
              ∃ out, (reductionRun rule start resume solver e fuel u payload (List.ofFn raw)).1 = some out ∧ good out
            let timely := fun (limit : ℕ) (raw : Block (fuel*bits+fuel)) => ∃ t ≤ limit,
              machineReturns tm (machineInput (reductionInput u payload) (List.ofFn raw)) good t
            let mean := meanBound (k+3) (Fintype.card Q) fuel profile bits e u payload
            (∀ limit, tapeSuccess wins - (mean:ℝ)/(limit+1) ≤ tapeSuccess (timely limit)) ∧
              ∀ (p target : ℝ), p ≤ tapeSuccess wins → target < p →
                target < tapeSuccess (timely ⌊(mean:ℝ)/(p-target)⌋₊) := by
  obtain ⟨tm,alphabet,size,go⟩ := reduction rule start resume profile bits e encoded admits
  refine ⟨tm,alphabet,size,?_⟩
  intro fuel u payload solver paths
  obtain ⟨steps,run,cost⟩ := go fuel u payload paths
  refine ⟨steps,cost,?_⟩
  intro good wins timely mean
  have atLimit (limit : ℕ) : tapeSuccess wins - (mean:ℝ)/(limit+1) ≤ tapeSuccess (timely limit) := by
    apply (deadline wins steps limit _ cost).trans
    apply tapeSuccess_mono
    intro raw ⟨⟨out,eq,accepted⟩,early⟩
    obtain ⟨actual,result,physical⟩ := run raw
    exact ⟨steps raw,early,out,accepted,(Option.some.inj (result.symm.trans eq)) ▸ physical⟩
  refine ⟨atLimit,?_⟩
  intro p target success margin
  let limit := ⌊(mean:ℝ)/(p-target)⌋₊
  have enough : (mean:ℝ) < (limit+1:ℝ)*(p-target) :=
    (div_lt_iff₀ (sub_pos.mpr margin)).mp (Nat.lt_floor_add_one _)
  have loss : (mean:ℝ)/(limit+1) < p-target :=
    (div_lt_iff₀ (by positivity)).mpr (by linarith only [enough])
  exact lt_of_lt_of_le (by linarith only [loss,success]) (atLimit limit)


end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReductionMachine
