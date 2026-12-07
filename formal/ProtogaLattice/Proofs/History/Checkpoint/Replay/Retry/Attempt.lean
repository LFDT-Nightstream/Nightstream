import ProtogaLattice.Proofs.History.Checkpoint.Replay.Witness.Hash

/-! # Emitting, checking, and retaining a witness in one retry attempt -/

namespace ProtogaLattice.Exec.IVC.CheckpointRetryAttempt
open AdaptiveFoldGame Protocols.IVC PhysicalBitProgram FoldProjectionMachine
open CheckpointWitnessHash Kind14History CheckpointArgumentStateRecord

theorem deterministic (profile : MachineProfile) (run : List Bool → List Bool)
    (h : profile.Admits (fun _ => 0) (fun x _ => run x)) : PhysicalPolynomial.Computes id run := by
  obtain ⟨_,cert,_⟩ := h
  refine ⟨cert.machine,profile.time,cert.finiteAlphabet,fun x => ?_⟩
  let coins : Fin 0 → Bool := default
  have time : cert.steps x coins ≤ profile.time.eval x.length := by
    classical
    exact (Finset.single_le_sum (f := cert.steps x) (fun _ _ => Nat.zero_le _) (Finset.mem_univ coins)).trans
      (by simpa only [pow_zero,Nat.mul_one] using cert.expected x)
  obtain ⟨r⟩ := cert.computes x coins
  simp only [List.ofFn_zero] at r
  exact ⟨{r with steps_le_m := r.steps_le_m.trans time}⟩

abbrev Attempt := CheckpointArgumentKeyRequest.SeededArgument × Seed × List Bool
def trialInput (a : Attempt) := comparisonTape a.1.2 a.2.1 (CheckpointArgumentKeyRequest.argument a.1.1) a.2.2
def emitted (run : List Bool → List Bool) (a : Attempt) : Input := (a.1,run (trialInput a))
def response (run : List Bool → List Bool) (a : Attempt) := frame [checked (emitted run a)] (run (trialInput a))

theorem attempt_machine (profile : MachineProfile) (run : List Bool → List Bool)
    (h : profile.Admits (fun _ => 0) (fun x _ => run x)) :
    PhysicalPolynomial.Computes trialInput (response run) := by
  have emit := (deterministic profile run h).on trialInput
  have arg (a : Attempt) : Expr.input.fst.eval (trialInput a) = CheckpointArgumentKeyRequest.source a.1 :=
    Split.fst_frame ..
  have left : PhysicalPolynomial.Computes trialInput (fun a => CheckpointArgumentKeyRequest.source a.1) :=
    (funext arg) ▸ PhysicalPolynomial.affine Expr.input.fst.compileAtCost trialInput
  have keep (a : Input) : Expr.input.snd.eval (source a) = a.2 := Split.snd_frame ..
  have retain : PhysicalPolynomial.Computes source Prod.snd :=
    (funext keep) ▸ PhysicalPolynomial.affine Expr.input.snd.compileAtCost source
  exact (left.frame emit).follow ((checker.frame retain).on (emitted run))

open HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped BigOperators Classical

theorem attempt_cost (profile : MachineProfile) (run : List Bool → List Bool)
    (admitted : profile.Admits (fun _ => 0) (fun x _ => run x)) :
    ∃ (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ), (∀ k, Finite (m.tm.Γ k)) ∧
    ∀ (s : CheckpointArgumentKeyRequest.Checked) (z : Seed) (refs : Seed → List Bool) (n : ℕ),
      let bytes := CheckpointArgumentKeyRequest.argument s
      let input w := comparisonTape z w bytes (refs w)
      let test := winsAt run z bytes refs
      let charge w := p.eval (input w).length
      (∀ w, PhysicalPolynomial.Runs m (input w) (frame [test w] (run (input w))) (charge w)) ∧
      (𝔼 tape : Retry.Tape Seed n, (searchCharge test charge n tape : ℝ)) =
        (𝔼 w : Seed, (charge w : ℝ)) * Retry.calls (Retry.rejects test) n := by
  obtain ⟨m,p,finite,exec⟩ := attempt_machine profile run admitted
  refine ⟨m,p,finite,?_⟩
  intro s z refs n bytes input test charge
  refine ⟨fun w => ?_,mean_charge test charge n⟩
  have decode : Kind14Arguments.decode bytes = some s.submission :=
    (Kind14Arguments.decode_iff ..).mpr ⟨s.args,rfl,s.valid⟩
  have result : test w = checked (emitted run ((s,z),w,refs w)) := by
    simp only [test,winsAt,decode,Option.any_some]
    rfl
  rw [result]
  exact exec ((s,z),w,refs w)

end ProtogaLattice.Exec.IVC.CheckpointRetryAttempt
