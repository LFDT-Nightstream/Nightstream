import ProtogaLattice.Implementation.Machines.Bytecode.OutputCleanup

/-! # Recording terminal status on the output stack before canonical cleanup -/

namespace ProtogaLattice.Protocols.IVC.OutputStatus

open Turing BytePipeline.BlockMap
variable (m : FinTM2)
attribute [local instance] FinTM2.kDecidableEq FinTM2.kFin FinTM2.ΛFin FinTM2.σFin

private def call : TypedSubroutine.Call m.K m.Γ m.Λ m.σ (Option m.Λ) m.σ where
  stack := id
  label := some
  resume := none
  state := id
  localState := id
  local_state _ := rfl

private def memory : (call m).Memory where
  extend := id
  stack_eq _ _ := rfl
  update_eq _ _ _ := rfl

variable (status : m.σ → m.Γ m.k₁ × m.Γ m.k₁)

def machine : FinTM2 where
  K := m.K
  k₀ := m.k₀
  k₁ := m.k₁
  Γ := m.Γ
  Γk₀Fin := m.Γk₀Fin
  Λ := Option m.Λ
  main := some m.main
  σ := m.σ
  initialState := m.initialState
  m
    | some l => (call m).code (m.m l)
    | none => .push m.k₁ (fun v => (status v).2) (.push m.k₁ (fun v => (status v).1) .halt)

noncomputable def clean := OutputCleanup.machine (machine m status) (OutputCleanup.auxiliaries (machine m status))

theorem control : controlSize (machine m status) = controlSize m + 4 := by
  let tm := machine m status
  have code (l : m.Λ) : statementSize tm (tm.m (some l)) = statementSize m (m.m l) :=
    (TypedSubroutine.nodes_eq tm _).trans (((call m).nodes_code _).trans (TypedSubroutine.nodes_eq m _).symm)
  unfold controlSize
  change Nat.card m.σ + Nat.card (Option m.Λ) + Nat.card m.K + _ +
    (∑ l : Option m.Λ, statementSize tm (tm.m l)) = _
  rw [Fintype.sum_option]
  simp only [code,Nat.card_eq_fintype_card,Fintype.card_option]
  change _ + _ + _ + (∑ k, Nat.card (m.Γ k)) + (3 + _) = _
  omega

theorem clean_output {input : List (m.Γ m.k₀)} {final : m.Cfg} {t : ℕ}
    (run : Runs m (initList m input) final t) (halt : final.l = none) :
    Nonempty (TM2OutputsInTime (clean m status) input
      (some ((status final.var).1 :: (status final.var).2 :: final.stk m.k₁))
      (input.length + (t+1)*(controlSize m+5) + 1)) := by
  let tm := machine m status
  obtain ⟨l,v,st⟩ := final
  change l = none at halt
  subst l
  have body := (call m).run (memory m) m.m tm.m (fun _ => rfl) t run
  let y := TM2.stepAux (tm.m none) v st
  have step : Runs tm ((call m).config (memory m) ⟨none,v,st⟩) y 1 := runs_step rfl
  have path : Runs tm (initList tm input) y (t+1) := runs_join body step
  obtain ⟨_,⟨proof⟩⟩ := OutputCleanup.clean_return tm path (by rfl)
  have output : y.stk tm.k₁ = (status v).1 :: (status v).2 :: st m.k₁ := by
    change Function.update _ m.k₁ _ m.k₁ = _
    erw [Function.update_self,Function.update_self]
    rfl
  rw [output] at proof
  have size := (OutputCleanup.maxPushes_le tm).trans_eq (control m status)
  exact ⟨{ proof with steps_le_m := proof.steps_le_m.trans (Nat.succ_le_succ (Nat.add_le_add_left
    (Nat.mul_le_mul_left _ (Nat.succ_le_succ size)) _)) }⟩

end ProtogaLattice.Protocols.IVC.OutputStatus
