import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Realization
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.Capture
import ProtogaLattice.Proofs.History.Checkpoint.Bytes

/-! # Ordered byte requests and the final checkpoint shared by two v1 files -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

open HistoryFoldCollision

theorem round_widths {n : ℕ} (p : Past n) (g : Fin n → Polynomial E) :
    (List.ofFn (rounds p g)).map width = List.replicate n 16 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.ofFn_succ,List.map_cons,List.replicate_succ]
    simp only [rounds,Fin.cons_zero,Fin.cons_succ,width]
    exact congrArg (List.cons _) (ih (.step p (g 0)) (Fin.tail g))

theorem widths (t : Transcript) :
    (schedule t).map width = [400,96,16] ++ List.replicate 25 16 ++ [48,40,40,40,40] := by
  simp only [schedule,before,List.map_append,round_widths,List.map_cons,List.map_nil,
    lastKey,width,List.append_assoc,List.cons_append,List.nil_append]

private theorem pairs {α β : Type} {xs ys : List (α × β)}
    (h : xs.map Prod.fst = ys.map Prod.fst) (e : xs.map Prod.snd = ys.map Prod.snd) : xs = ys := by
  induction xs generalizing ys with
  | nil => simpa using h.symm
  | cons x xs ih =>
    cases ys with
    | nil => simp at h
    | cons y ys =>
      simp only [List.map_cons,List.cons.injEq] at h e
      exact congrArg₂ List.cons (Prod.ext h.1 e.1) (ih h.2 e.2)

variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)

theorem requests :
    (schedule (fileTranscript a seed f)).map (fun k => (encodeKey (origin a seed f) k,width k)) =
      HistoryFileSchedule.reads a seed f := by
  apply pairs
  · rw [List.map_map]
    exact file_schedule a seed f
  · rw [List.map_map]
    change (schedule _).map width = _
    rw [widths]
    exact (HistoryChallengeSchedule.chart_sizes (a.lane seed).xof (fileStatement a seed f) f.proof).symm

theorem final_request :
    encodeKey (origin a seed f) (lastKey (fileTranscript a seed f)) = HistoryAdaptiveFork.checkpoint a seed f := by
  have h := CheckpointCapture.addresses_last a seed f
  rw [← file_schedule] at h
  simpa [schedule] using h

set_option maxRecDepth 5000 in
theorem shared_key (g : FoldClaim (a.lane seed).types) (left : f.folds < 64) (right : g.folds < 64)
    (eq : HistoryAdaptiveFork.checkpoint a seed f = HistoryAdaptiveFork.checkpoint a seed g) :
    f.folds = g.folds ∧ f.fresh = g.fresh ∧ f.proof = g.proof ∧
      ((f.running = g.running ∧ lastKey (fileTranscript a seed f) = lastKey (fileTranscript a seed g)) ∨
       (f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running)) := by
  obtain ⟨index,fresh,digest⟩ := HistoryCheckpointBytes.same_inputs a seed f eq left right
  have proof := HistoryCheckpointBytes.same_proof a seed f g eq
  refine ⟨index,fresh,proof,?_⟩
  by_cases same : f.running = g.running
  · refine Or.inl ⟨same,?_⟩
    cases f
    cases g
    dsimp only at index fresh proof same
    cases index
    cases fresh
    cases proof
    cases same
    rfl
  · exact Or.inr ⟨same,digest⟩

theorem programmed (H : Exec.Transcript → ℕ → List UInt8) :
    readPath (decoded H (origin a seed f)) (fileTranscript a seed f) =
      stackTuple (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof H) (fileStatement a seed f) f.proof) := by
  have h := decode_path (LaneReplyFork.withOracle (a.lane seed).xof H) (fileStatement a seed f) (fileTranscript a seed f)
  rw [LaneReplyFork.withOracle_reads,file_proof] at h
  exact h

variable {I : Type} (A : StrategyTree I) (stmt : I → Statement seed)

noncomputable def deployedTable (k : I × Key) := deployed (stmt k.1) k.2

theorem file_accepts (i : I) (st : stmt i = ⟨a,f.folds,f.running,f.fresh⟩)
    (submission : A.run (deployedTable seed stmt) = (i,fileTranscript a seed f))
    (ok : f.Accepted (a.scheme seed) (a.relation seed)) :
    Accepts A stmt (deployedTable seed stmt) := by
  unfold Accepts
  rw [submission]
  change checkedPath (stmt i) _ (deployed (stmt i))
  rw [st]
  exact file_checked a seed f ok

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
