import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConsumedWord

/-! # A stopped gamma scan retains only the proposals it tested -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
open CheckpointGamma (E)
open CheckpointPermutation (Block)
open CheckpointBlockChosen (World Producer)
open RoK (OracleComp)
open Lazy (Word Source)
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (s : ℕ)

def gammaBits : (h : ℕ) → GammaWords s h → ℕ → List Bool
  | 0,_,_ => []
  | _+1,_,0 => []
  | h+1,(x,t),k+1 => List.ofFn x ++ gammaBits h t k

def fillGamma : (h : ℕ) → List Bool → GammaWords s h
  | 0,_ => ()
  | h+1,xs => (Source.pad (128+s) xs,fillGamma h (xs.drop (128+s)))

theorem fill_step (h : ℕ) (x : Word (128+s)) (xs : List Bool) :
    fillGamma s (h+1) (List.ofFn x ++ xs) = (x,fillGamma s h xs) := by
  rw [fillGamma,List.drop_left' (List.length_ofFn (f := x))]
  refine Prod.ext ?_ rfl
  funext i
  simp [Source.pad,List.getElem?_append_left]

theorem gamma_size (h : ℕ) (t : GammaWords s h) (k : ℕ) :
    (gammaBits s h t k).length = (128+s) * min h k := by
  induction h generalizing k with
  | zero => simp [gammaBits]
  | succ h ih =>
    obtain ⟨x,t⟩ := t
    cases k with
    | zero => simp [gammaBits]
    | succ k =>
      rw [gammaBits,List.length_append,List.length_ofFn,ih,Nat.succ_min_succ,Nat.mul_succ,Nat.add_comm]

variable (h : ℕ) (t : GammaWords s h) (p : World)

theorem scan_prefix (test : E → OracleComp Block Block Bool) :
    let P := fun u => scan test h (decodeTape s h u)
    let u := fillGamma s h (gammaBits s h t ((P t).run p).2)
    (P u).run p = (P t).run p ∧ (P u).trace p = (P t).trace p := by
  induction h with
  | zero => exact ⟨rfl,rfl⟩
  | succ h ih =>
    obtain ⟨x,t⟩ := t
    have step (y : GammaWords s h) :
        decodeTape s (h+1) (x,y) = (drawGamma s x,decodeTape s h y) := rfl
    dsimp only
    cases hit : (test (drawGamma s x)).run p <;>
      simp only [step,scan,OracleComp.run_bind,hit,Bool.false_eq_true,↓reduceIte,OracleComp.run_map,
        OracleComp.run,gammaBits,fill_step,OracleComp.trace_bind,OracleComp.trace_map,
        (ih t).1,(ih t).2,and_self]

variable (a : Application) (seed : List UInt8) (A : Producer a seed)

noncomputable def tested :=
  gammaBits s h t (attempt a seed A h p (decodeTape s h t)).2

theorem program_prefix :
    let P := fun u => program a seed A h (decodeTape s h u)
    let u := fillGamma s h (tested s h t p a seed A)
    (P u).run p = (P t).run p ∧ (P u).trace p = (P t).trace p := by
  dsimp only [tested]
  rw [← program_run]
  simp only [program,OracleComp.run_bind,OracleComp.trace_bind]
  cases (selection a seed A).run p with
  | none => exact ⟨rfl,rfl⟩
  | some k =>
    simp only [OracleComp.run_bind,OracleComp.trace_bind,resume]
    split
    · have eq := scan_prefix s h t p (probe a seed A k ((setup k.1).run p))
      simp only [OracleComp.run_map,OracleComp.trace_map,distinctReturn,eq.1,eq.2,and_self]
    · exact ⟨rfl,rfl⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
