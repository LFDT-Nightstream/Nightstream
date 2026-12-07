import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Resume
import ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Input
import ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Output

/-! # An oracle driver for the complete execution of a seeded machine -/

namespace ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver
open Turing Protocols.IVC AttackerBytePlanes
open AdaptiveFoldGame.BitByteCall (Stack Alphabet extend)
variable (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k))
attribute [local instance] FinTM2.kFin FinTM2.ΛFin FinTM2.σFin
abbrev Label := Fin 3 ⊕ M.tm.Λ
abbrev Slots := Bank M.tm.K (planeWidth M.tm)
abbrev Reg := M.tm.σ × Word (planeWidth M.tm)
private def bodyCall : TypedSubroutine.Call (Stack (Slots M)) (Alphabet (K := Slots M)) M.tm.Λ (Reg M) (Label M) (Reg M) :=
  ⟨id,.inr,.inl 1,id,id,fun _ => rfl⟩
private def memory : (bodyCall M).Memory := ⟨id,fun _ _ => rfl,fun _ _ _ => rfl⟩
noncomputable def code (n b : ℕ) : Label M → TM2.Stmt (Alphabet (K := Slots M)) (Label M) (Reg M)
  | .inr l => (bodyCall M).code (compile (encoding M.tm finite) (M.tm.m l))
  | .inl phase =>
    if phase = 0 then (bodyCall M).code (AttackerInput.instruction M finite n b)
    else if phase = 1 then AttackerOutput.collect (some (M.tm.k₁,AttackerOutput.index M finite))
      (AttackerOutput.index M finite) (AttackerOutput.decode M finite) (.inl 1) (.inl 2)
    else AttackerOutput.flush (AttackerOutput.index M finite) (.inl 2)

noncomputable def program (n b : ℕ) : KeyOracleDriver.Program (Slots M) (Label M) (Reg M) where
  io := none
  main := .inl 0
  initial := (M.tm.initialState,blank)
  op l := some (code M finite n b l)
  resume := id

private theorem after_run {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) (body : L → TM2.Stmt (Alphabet (K := K)) L V)
    (linked : ∀ l, p.op l = some (body l)) (steps spare used : ℕ) {x y : KeyOracleDriver.Config K L V}
    (path : (flip Option.bind (TM2.step body))^[steps] (some x) = some y) (halt : y.l = none) :
    KeyOracleDriver.run p (steps+spare) x used = pure ⟨.returned (y.stk (.inr .result)),used+steps⟩ := by
  induction steps generalizing x used with
  | zero =>
    have eq : x=y := Option.some.inj path
    subst x
    rcases y with ⟨_|l,v,st⟩
    · simp [KeyOracleDriver.run]
    · contradiction
  | succ n ih =>
    rw [Function.iterate_succ_apply] at path
    rcases x with ⟨_|l,v,st⟩
    · have no := Function.iterate_fixed (f := flip Option.bind (TM2.step body)) (x := none) rfl n
      change (flip Option.bind (TM2.step body))^[n] none = some y at path
      rw [no] at path; contradiction
    · rw [Nat.succ_add,KeyOracleDriver.run]; dsimp only; rw [linked]
      exact (ih (used+1) path).trans (by rw [show used+1+n = used+(n+1) by omega])

theorem execute (seed coins output : List Bool) (steps spare : ℕ)
    (path : BytePipeline.BlockMap.Runs M.tm
      (initList M.tm ((machineInput seed coins).map M.inputAlphabet.symm))
      (haltList M.tm (output.map M.outputAlphabet.symm)) steps) :
    let p := program M finite seed.length coins.length
    let total := 1+steps+(2*output.length+2)
    KeyOracleDriver.run p (total+spare) (KeyOracleDriver.start p (seed++coins)) 0 =
      pure ⟨.returned output,total⟩ := by
  let p := program M finite seed.length coins.length
  let body := code M finite seed.length coins.length
  let x := initList M.tm ((machineInput seed coins).map M.inputAlphabet.symm)
  let y := haltList M.tm (output.map M.outputAlphabet.symm)
  let enc := encoding M.tm finite
  let cfg (z : M.tm.Cfg) := (bodyCall M).config (memory M) (config enc z [] [] [])
  let iter := flip Option.bind (TM2.step body)
  have loaded : iter (some (KeyOracleDriver.start p (seed++coins))) = some (cfg x) := by
    apply congrArg some
    exact ((bodyCall M).step_statement (memory M) (AttackerInput.instruction M finite seed.length coins.length)
      (M.tm.initialState,blank) (extend (fun _ => []) [] [] (seed++coins))).trans
      (congrArg ((bodyCall M).config (memory M)) (AttackerInput.initializes M finite seed coins).1)
  have simulated : iter^[steps] (some (cfg x)) = some (cfg y) := by
    apply (bodyCall M).run (memory M) (fun l => compile enc (M.tm.m l)) body (fun _ => rfl)
    have h := AttackerBytePlanes.run enc M.tm.m steps (some x) [] [] []
    change (flip Option.bind (TM2.step M.tm.m))^[steps] (some x) = some y at path
    rw [path] at h
    exact h
  let slot := some (M.tm.k₁,AttackerOutput.index M finite)
  let dest : KeyOracleDriver.Config (Slots M) (Label M) (Reg M) :=
    ⟨none,(y.var,blank),extend (Function.update (bank enc y.stk) slot []) [] [] output⟩
  have emitted : iter^[2*output.length+2] (some (cfg y)) = some dest := by
    have h := AttackerOutput.export_run M finite body (.inl 1) (.inl 2) rfl rfl y.stk y.var blank
    have ys : y.stk M.tm.k₁ = output.map M.outputAlphabet.symm := by simp [y,haltList]
    have out : (y.stk M.tm.k₁).map M.outputAlphabet = output := by simp [ys,List.map_map]
    dsimp only at h
    rw [out] at h
    rw [ys,List.length_map] at h
    convert h using 2
    rfl
  have allSteps : iter^[1+steps+(2*output.length+2)] (some (KeyOracleDriver.start p (seed++coins))) = some dest := by
    rw [Nat.add_comm (1+steps),Function.iterate_add_apply,Nat.add_comm 1 steps,Function.iterate_succ_apply iter steps,
      loaded,simulated,emitted]
  exact (after_run p body (fun _ => rfl) _ spare 0 allSteps rfl).trans (by rw [Nat.zero_add]; rfl)

def driverSize (w control n b : ℕ) :=
  control*2^w + (3+control) + 257*(control*w+1) + 10 +
    ((3+w)*(n+b)+w+3+12) + (w+2)*control

theorem solver_control (n b : ℕ) {C : ℕ} (size : controlSize M.tm ≤ C) :
    KeyOracleResume.solverControl (program M finite n b) ≤ driverSize (planeWidth M.tm) C n b := by
  let w := planeWidth M.tm
  let p := program M finite n b
  have limits : Fintype.card M.tm.σ + Fintype.card M.tm.Λ + Fintype.card M.tm.K +
      (∑ k, Nat.card (M.tm.Γ k)) + (∑ l, statementSize M.tm (M.tm.m l)) ≤ C := by
    simpa only [controlSize,Nat.card_eq_fintype_card] using size
  have inputSize := (AttackerInput.initializes M finite (List.replicate n false) (List.replicate b false)).2
  simp only [List.length_replicate] at inputSize
  have overhead : (∑ l : Fin 3, KeyOracleResume.instructionSize p (.inl l)) = (3+w)*(n+b)+w+3+12 := by
    rw [Fin.sum_univ_three]
    change TypedSubroutine.nodes ((bodyCall M).code (AttackerInput.instruction M finite n b)) + _ + _ = _
    erw [TypedSubroutine.Call.nodes_code,inputSize]
    rfl
  have term (l : M.tm.Λ) : KeyOracleResume.instructionSize p (.inr l) ≤ (w+2)*statementSize M.tm (M.tm.m l) := by
    change TypedSubroutine.nodes ((bodyCall M).code (compile (encoding M.tm finite) (M.tm.m l))) ≤ _
    erw [TypedSubroutine.Call.nodes_code]
    exact (TypedSubroutine.nodes_eq M.tm _).symm ▸ compile_nodes ..
  have sum := Finset.sum_le_sum (fun l (_ : l ∈ Finset.univ) => term l)
  rw [← Finset.mul_sum] at sum
  have states := Nat.mul_le_mul_right (2^w) (by omega : Fintype.card M.tm.σ ≤ C)
  have slots := Nat.mul_le_mul_right w (by omega : Fintype.card M.tm.K ≤ C)
  have stmts := Nat.mul_le_mul_left (w+2) (by omega : (∑ l, statementSize M.tm (M.tm.m l)) ≤ C)
  change KeyOracleResume.solverControl p ≤ _
  unfold KeyOracleResume.solverControl
  simp only [Label,Reg,Slots,Bank,Word,Fintype.card_prod,Fintype.card_sum,Fintype.card_fin,
    Fintype.card_fun,Fintype.card_bool,Fintype.card_option,Fintype.sum_sum_type,overhead,driverSize]
  change Fintype.card M.tm.σ * 2^w + (3+Fintype.card M.tm.Λ) + 257*(Fintype.card M.tm.K*w+1) + 10 +
      ((3+w)*(n+b)+w+3+12 + ∑ l, KeyOracleResume.instructionSize p (.inr l)) ≤ _
  change _ ≤ C*2^w+(3+C)+257*(C*w+1)+10+((3+w)*(n+b)+w+3+12)+(w+2)*C
  omega

theorem profile_control (n b : ℕ) {C : ℕ} (size : controlSize M.tm ≤ C) :
    KeyOracleResume.solverControl (program M finite n b) ≤ driverSize (Nat.clog 2 (1+C)) C n b := by
  apply (solver_control M finite n b size).trans
  have width : planeWidth M.tm ≤ Nat.clog 2 (1+C) := by
    apply Nat.clog_mono_right
    dsimp only [controlSize] at size
    omega
  unfold driverSize
  gcongr

end ProtogaLattice.Exec.IVC.LaneCost.AttackerDriver
