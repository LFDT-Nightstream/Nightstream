import ProtogaLattice.Proofs.History.Checkpoint.Ideal.JointClock
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaFinite

/-! # Pay for each gamma word before invoking its probe -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation
open CheckpointGamma (E)
open Lazy.Clock (beforeSampler before_cost)
open RoK (OracleComp)

variable {β S X : Type}

def pay (price : ℕ) (next : ℕ → Option β) (ticks : ℕ) :=
  if price ≤ ticks then next (ticks-price) else none

theorem pay_add (i j : ℕ) (next : ℕ → Option β) :
    pay i (pay j next) = pay (i+j) next := by
  funext ticks
  unfold pay
  split_ifs <;> first | rfl | omega | rw [Nat.sub_sub]

theorem pay_queries (p : S → S) (next : X → ℕ → Option β) (c : OracleComp S S X) :
    beforeSampler p next c = pay (c.trace p).length (next (c.run p)) :=
  funext (before_cost p next c)

variable (s : ℕ) (probe : E → OracleComp Block Block Bool) (p : Block → Block)

def clockScan : (n : ℕ) → GammaWords s n → (Option E × ℕ → ℕ → Option β) → ℕ → Option β
  | 0,_,next => next (none,0)
  | n+1,(w,t),next => pay (128+s) fun ticks =>
    let g := drawGamma s w
    beforeSampler p (fun hit =>
      if hit then next (some g,1)
      else clockScan n t (fun z => next (z.1,z.2+1))) (probe g) ticks

theorem clock_scan_cost (n : ℕ) (t : GammaWords s n) (next : Option E × ℕ → ℕ → Option β) :
    let c := scan probe n (decodeTape s n t)
    clockScan s probe p n t next =
      pay ((c.trace p).length + (128+s)*(c.run p).2) (next (c.run p)) := by
  induction n generalizing next with
  | zero => funext i; simp [clockScan,scan,pay]
  | succ n ih =>
    obtain ⟨w,t⟩ := t
    have eq : decodeTape s (n+1) (w,t) = (drawGamma s w,decodeTape s n t) := rfl
    simp only [clockScan,eq,scan,OracleComp.trace_bind,OracleComp.run_bind,List.length_append,
      pay_queries]
    cases hit : (probe (drawGamma s w)).run p with
    | true =>
      simp only [ite_true,OracleComp.trace,OracleComp.run,List.length_nil,Nat.add_zero,Nat.mul_one,
        pay_add]
      rw [Nat.add_comm]
    | false =>
      simp only [Bool.false_eq_true,ite_false,ih,OracleComp.trace_map,OracleComp.run_map,
        pay_add,Nat.mul_succ]
      congr 1
      omega

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
