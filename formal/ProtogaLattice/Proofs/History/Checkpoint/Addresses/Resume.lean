import ProtogaLattice.Implementation.Folding.Lane.Computation.GammaFork
import ProtogaLattice.Proofs.History.Checkpoint.Replay.OracleReplay

/-! # Saving an adaptive byte-oracle prover at its first read of a transcript address -/

namespace ProtogaLattice.Exec.IVC.HistoryAddressResume

open OracleSpec OracleComp

variable {α : Type} (H : Transcript → ℕ → List UInt8) (addr : Transcript)

def checkpoint : OracleComp Spec α → QueryLog Spec × OracleComp Spec α :=
  save H (fun tr => decide (tr = addr))

theorem on_pure (v : α) : checkpoint H addr (pure v) = ([],pure v) := rfl

theorem on_query (q : Spec.Domain) (next : List UInt8 → OracleComp Spec α) :
    checkpoint H addr (liftM (Spec.query q) >>= next) =
      if q.1 = addr then ([],liftM (Spec.query q) >>= next)
      else let bs := H q.1 q.2
           let (prior,rest) := checkpoint H addr (next bs)
           (⟨q,bs⟩ :: prior,rest) := by
  simpa [checkpoint] using save_query H (fun tr => decide (tr = addr)) q next


theorem replay (A : OracleComp Spec α) (G : Transcript → ℕ → List UInt8)
    (agree : ∀ tr n, tr ≠ addr → G tr n = H tr n) :
    let (prior,rest) := checkpoint H addr A
    evalWithAnswerFn (answer G) rest = evalWithAnswerFn (answer G) A ∧
      runLog (answer G) A = prior ++ runLog (answer G) rest ∧
      prior = (runLog (answer H) A).takeWhile (fun e => decide (e.1.1 ≠ addr)) := by
  simpa [checkpoint] using resume H (fun tr => decide (tr = addr)) A G
    (fun tr n h => agree tr n (by simpa using h))


variable {width : ℕ} (op : Op) (p : Transcript) (reply : Fin width → UInt8)

def localRead (q : Spec.Domain) : Bool := decide (q.1 = p ++ [op] ∧ q.2 ≤ width)

def single (tr : Transcript) := if tr = p ++ [op] then some (List.ofFn reply) else none

def simulateReply : QueryImpl Spec (OracleComp Spec) := handler (single op p reply)

theorem single_splice : splice H (single op p reply) = LaneReplyFork.program op H p reply := by
  funext tr n
  by_cases hit : tr = p ++ [op] <;> simp [splice,single,hit,LaneReplyFork.program]

theorem single_cached (q : Spec.Domain) : cachedRead (single op p reply) q = localRead (width := width) op p q := by
  by_cases hit : q.1 = p ++ [op] <;> simp [cachedRead,single,localRead,hit]

theorem simulated (q : Spec.Domain) :
    evalWithAnswerFn (answer H) (simulateReply op p reply q) =
      LaneReplyFork.program op H p reply q.1 q.2 := by
  simpa only [simulateReply,single_splice] using (one_read H (single op p reply) q).1

theorem dispatch_log (q : Spec.Domain) :
    runLog (answer H) (simulateReply op p reply q) =
      if localRead op p (width := width) q then [] else [⟨q,H q.1 q.2⟩] := by
  simpa only [simulateReply,single_cached] using (one_read H (single op p reply) q).2

theorem simulation (A : OracleComp Spec α) :
    let G := LaneReplyFork.program op H p reply
    evalWithAnswerFn (answer H) (simulateQ (simulateReply op p reply) A) = evalWithAnswerFn (answer G) A ∧
      (runLog (answer H) (simulateQ (simulateReply op p reply) A)).length =
        ((runLog (answer G) A).filter (fun e => !localRead op p (width := width) e.1)).length := by
  simpa only [simulateReply,single_splice,single_cached] using run_cost H (single op p reply) A

theorem saved_replay (A : OracleComp Spec α) :
    let G := LaneReplyFork.program op H p reply
    let (prior,rest) := checkpoint H (p ++ [op]) A
    let rerun := simulateQ (simulateReply op p reply) rest
    evalWithAnswerFn (answer H) rerun = evalWithAnswerFn (answer G) A ∧
      prior = (runLog (answer H) A).takeWhile (fun e => decide (e.1.1 ≠ p ++ [op])) ∧
      runLog (answer G) A = prior ++ runLog (answer G) rest ∧
      (runLog (answer H) rerun).length =
        ((runLog (answer G) rest).filter (fun e => !localRead op p (width := width) e.1)).length := by
  let G := LaneReplyFork.program op H p reply
  obtain ⟨same,log,prior⟩ := replay H (p ++ [op]) A G (fun tr n different => by simp [G,LaneReplyFork.program,different])
  obtain ⟨out,cost⟩ := simulation H op p reply (checkpoint H (p ++ [op]) A).2
  exact ⟨out.trans same,prior,log,cost⟩

end ProtogaLattice.Exec.IVC.HistoryAddressResume
