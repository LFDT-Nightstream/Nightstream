import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinLimit.Machine
import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinLimit.Size
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.DepthAdvice

/-! # Recovering every halted output from finite control without an external clock -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

namespace Depth
open StageCoinClosureLimit.Code Turing
variable {C : ℕ} (P : Program C) (xs : List Bool)

def Stops (t : ℕ) := (P.next^[t] (P.start (machineInput xs []))).l = none

theorem stable {t u : ℕ} (halt : Stops P xs t) (le : t ≤ u) :
    P.outputStackAt xs u = P.outputStackAt xs t := by
  let last := P.next^[t] (P.start (machineInput xs []))
  have same : P.next last = last := by
    change last.l = none at halt
    simp [Program.next,halt]
  unfold Program.outputStackAt
  rw [← Nat.sub_add_cancel le,Function.iterate_add_apply]
  exact congrArg (fun z : Configuration C => z.stk P.outputStack)
    (Function.iterate_fixed same _)

noncomputable def bitsOf (symbol : Bool → U C) (out : U C) : Bool :=
  decide (out = symbol true)

noncomputable def runCode : List Bool :=
  if h : ∃ t, Stops P xs t then
    (P.outputStackAt xs h.choose).map (bitsOf P.output)
  else []

theorem read_at (t : ℕ) (halt : Stops P xs t) :
    runCode P xs = (P.outputStackAt xs t).map (bitsOf P.output) := by
  have ex : ∃ u, Stops P xs u := ⟨t,halt⟩
  rw [runCode,dite_eq_left ex]
  rcases le_total t ex.choose with le|le
  · rw [stable P xs halt le]
  · rw [stable P xs ex.choose_spec le]

theorem recover (M : TM2ComputableAux (Option Bool) Bool) (n : Names M.tm C)
    (bounded : controlSize M.tm ≤ C) (ys : List Bool) (t : ℕ)
    (w : TM2OutputsInTime M.tm ((machineInput xs []).map M.inputAlphabet.symm)
      (some (ys.map M.outputAlphabet.symm)) t) :
    runCode (compile M n) xs = ys := by
  let Q := compile M n
  have tracks := iter_tracks M n bounded
    (a := some (initList M.tm ((machineInput xs []).map M.inputAlphabet.symm)))
    (b := Q.start (machineInput xs [])) (fun a e => by cases e; exact start_tracks M n _) w.steps
  have evaluated : (flip bind M.tm.step)^[w.steps]
      (some (initList M.tm ((machineInput xs []).map M.inputAlphabet.symm))) =
      some (haltList M.tm (ys.map M.outputAlphabet.symm)) := by
    simpa using w.evals_in_steps
  obtain ⟨halt,_,output⟩ := tracks _ evaluated
  have stopped : Stops Q xs w.steps := halt
  have stack : Q.outputStackAt xs w.steps = ys.map Q.output := by
    simpa [Program.outputStackAt,Q,compile,haltList,List.map_map,Function.comp_def] using output M.tm.k₁
  have inj : Function.Injective Q.output := (n.symbol _).injective.comp M.outputAlphabet.symm.injective
  have inv (b : Bool) : bitsOf Q.output (Q.output b) = b := by
    simp [bitsOf,inj.eq_iff]
  rw [read_at Q xs _ stopped,stack,List.map_map]
  simp only [Function.comp_def,inv]
  exact List.map_id ys

theorem description {τ : Type} [Fintype τ] {p : Charge}
    {input out : τ → List Bool} (run : ObservedMachine p input out) (fits : p.control ≤ C) :
    ∃ code : Program C, ∀ t, runCode code (input t) = out t := by
  have bound := run.control.trans fits
  let n := names run.machine.tm C run.finiteAlphabet bound
  refine ⟨compile run.machine n, fun t => ?_⟩
  obtain ⟨w⟩ := run.computes t
  exact recover (input t) run.machine n bound _ _ w

end Depth
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
