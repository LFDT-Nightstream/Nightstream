import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaRetry

/-! # Forward gamma probes stop at the first accepted return -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation
open CheckpointGamma (E)

variable (probe : E → RoK.OracleComp Block Block Bool)

def scan : (n : ℕ) → Retry.Tape E n → RoK.OracleComp Block Block (Option E × ℕ)
  | 0,_ => .pure (none,0)
  | n+1,(g,tail) => (probe g).bind fun hit =>
    if hit then .pure (some g,1)
    else (fun out => (out.1,out.2+1)) <$> scan n tail

variable (n : ℕ) (t : Retry.Tape E n) (p : Block → Block)

theorem scan_run :
    (scan probe n t).run p = Retry.search (fun g => (probe g).run p) n t := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨g,tail⟩ := t
    cases h : (probe g).run p <;> simp [scan,Retry.search,h,ih]

theorem scan_cost (N : ℕ) (bound : ∀ g, (probe g).QueryBound N) :
    ((scan probe n t).trace p).length ≤ (Retry.search (fun g => (probe g).run p) n t).2 * N := by
  induction n with
  | zero => simp [scan,Retry.search]
  | succ n ih =>
    obtain ⟨g,tail⟩ := t
    rw [scan,RoK.OracleComp.trace_bind,List.length_append,Retry.search]
    have cost := trace_bound p (bound g)
    cases h : (probe g).run p with
    | true => simpa using cost
    | false =>
      simpa only [Bool.false_eq_true,ite_false,RoK.OracleComp.trace_map,Nat.succ_mul,Nat.add_comm N]
        using Nat.add_le_add cost (ih tail)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
