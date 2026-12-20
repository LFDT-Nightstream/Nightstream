import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RestoredInitial
import ProtogaLattice.Proofs.History.Checkpoint.Block.Chosen

/-! # Forward oracle access to gamma restorations from one cached six-block walk -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration

open CheckpointPermutation (Block)
open CheckpointBlockChosen (World)
open CheckpointGamma (E)
open CheckpointInitialWalk (rates profile FreshProfile path path_list)
open CheckpointInitialUniform (pack)
open CheckpointInitialResample (move Completion reset move_read)
open CheckpointRestoredInitial (withGamma)
open RoK (OracleComp)

def edit (x : Block) (p : World) (g : E) : World :=
  let a := rates p x
  let cs := profile p x
  let z := pack a
  let b := pack.symm (z.1,z.2.1,g,z.2.2.2)
  move cs 0 b (move cs a 0 p)

theorem edit_eq {h x cs} (ok : FreshProfile h x cs) (p : Completion h x cs) (g : E) :
    edit x p.val g = (withGamma ok p g).val := by
  let z := pack (rates p.val x)
  let b := pack.symm (z.1,z.2.1,g,z.2.2.2)
  change move (profile p.val x) 0 b (move (profile p.val x) (rates p.val x) 0 p.val) =
    move cs (rates (reset ok p 0).val x) b (reset ok p 0).val
  rw [p.property.2,show rates (reset ok p 0).val x = 0 from (move_read ok p 0).2.2]
  rfl

private def collect (x : Block) : (n : ℕ) → OracleComp Block Block (Fin n → Block)
  | 0 => .pure Fin.elim0
  | n+1 => .query x fun y => Fin.cons y <$> collect y n

private theorem collect_run (x : Block) (p : World) (n : ℕ) :
    List.ofFn ((collect x n).run p) = RoK.PermutationWalk.walk p x n := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    simp only [collect,OracleComp.run,OracleComp.run_map,List.ofFn_succ,Fin.cons_zero,
      Fin.cons_succ,ih,RoK.PermutationWalk.walk]

private theorem collect_bound (x : Block) (n : ℕ) : (collect x n).QueryBound n := by
  induction n generalizing x with
  | zero => exact .pure _ _
  | succ n ih => exact .query fun y => (ih y).map

def setup (x : Block) := collect x 6

theorem setup_run (x : Block) (p : World) : (setup x).run p = path (n := 6) p x :=
  List.ofFn_injective ((collect_run x p 6).trans (path_list p x).symm)

theorem setup_bound (x : Block) : (setup x).QueryBound 6 := collect_bound x 6

private def labels (cache : Fin 6 → Block) (g : E) : World :=
  let a := fun i => (cache i).1
  let cs := fun i => (cache i).2
  let z := pack a
  let b := pack.symm (z.1,z.2.1,g,z.2.2.2)
  (RoK.RateSwap.relabel cs a 0).trans (RoK.RateSwap.relabel cs 0 b)

variable {α : Type*} {N : ℕ}

private def relay (e : World) : OracleComp Block Block α → OracleComp Block Block α
  | .pure a => .pure a
  | .query t k => .query (e.symm t) fun u => relay e (k (e u))

def replay (cache : Fin 6 → Block) (g : E) (A : OracleComp Block Block α) :=
  relay (labels cache g) A

theorem replay_run (x : Block) (p : World) (g : E) (A : OracleComp Block Block α) :
    (replay (path p x) g A).run p = A.run (edit x p g) := by
  induction A with
  | pure => rfl
  | query t k ih => exact ih (edit x p g t)

theorem replay_bound (cache : Fin 6 → Block) (g : E) {A : OracleComp Block Block α}
    (h : A.QueryBound N) : (replay cache g A).QueryBound N := by
  induction h with
  | pure => exact .pure _ _
  | query _ ih => exact .query fun u => ih (labels cache g u)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
