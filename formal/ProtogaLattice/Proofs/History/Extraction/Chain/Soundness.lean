import ProtogaLattice.Proofs.History.Extraction.Chain.Initial
import ProtogaLattice.Proofs.History.Recovery.ReachableTerminal

/-! # Reachability of the history record on a successful opening tape -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryChainSoundness

open Protocols.IVC InitialHistoryRecord CompactRecursiveChain AdaptiveChildStage

attribute [local instance] Circuit.fact_nonSquare_v1

def Invariant (k : ℕ) (r : Record) : Prop :=
  Reached r.1.app (List.ofFn r.1.seed) r.2.1 r.2.2 ∧
    r.2.2.Good r.1.lane.scheme (r.1.app.relation (List.ofFn r.1.seed)) k r.2.1

def Opens (r : Record) (o : Opening (2^19)) : Prop :=
  ∀ i z0 zi ws f, r.2.2 = .fold i z0 zi ws f →
    f.Extracted (r.1.app.relation (List.ofFn r.1.seed)) o

theorem initial (x : Input) {n : ℕ} (within : x.2.steps ≤ n)
    (accept : clearAccepts x.1.app (List.ofFn x.1.seed) x.2) : Invariant n (record x) := by
  refine ⟨.start, Pending.good_start (S := x.1.lane.scheme) (R := x.1.app.relation (List.ofFn x.1.seed)) (ext := fun _ _ w => w) ?_ within⟩
  exact x.1.lane.scheme.accepts_mono (fun _ _ _ h =>
    x.1.lane.finalCheck_relaxes v1LaneGamma
      (v1LaneGamma_ge x.1.app.room (List.ofFn x.1.seed) x.1.app.block x.1.app.spans) h)
    ((x.1.lane.verifyAccepts x.2.steps x.2.z0 x.2.zn x.2.proof).mp accept)

theorem next {r : Record} {o : Opening (2^19)} {k : ℕ}
    (h : Invariant (k+1) r) (opened : Opens r o) : Invariant k (advance (r,o)) :=
  ⟨.advance h.1 opened,
    Pending.good_advance (ReachableTerminal.circuit r.1.app (List.ofFn r.1.seed)) h.2 opened⟩

/-- The initial predicate and each required opening are tested on the ancestors of this tape. -/
def Successful {s : TapeState} {n : ℕ} (ch : Chain s n) (initialOK : s.Tape → Prop) :
    ch.finalState.Tape → Prop :=
  match ch with
  | .nil _ => initialOK
  | .cons _ _ _ answer _ _ rest => Successful rest fun u =>
      initialOK u.1 ∧ Opens (s.record u.1) (answer u.1 u.2)

theorem terminal {s : TapeState} {n : ℕ} (ch : Chain s n) (t : ch.finalState.Tape)
    (ok : Successful ch (fun u => Invariant n (s.record u)) t) :
    let r := ch.finalState.record t
    ∃ result, r.2.2 = .done result ∧ Reached r.1.app (List.ofFn r.1.seed) r.2.1 (.done result) ∧
      result.Valid r.1.lane.scheme (r.1.app.relation (List.ofFn r.1.seed)) r.2.1 := by
  suffices h : ∀ (pred : s.Tape → Prop), (∀ u, pred u → Invariant n (s.record u)) →
      Successful ch pred t → Invariant 0 (ch.finalState.record t) by
    obtain ⟨reachable, good⟩ := h _ (fun _ h => h) ok
    cases hp : (ch.finalState.record t).2.2 with
    | done result =>
      rw [hp] at reachable good
      exact ⟨result,hp,reachable,good⟩
    | fold i z0 zi ws f =>
      rw [hp] at good
      exact False.elim (Nat.not_succ_le_zero 0 (good.1.trans good.2.1))
  clear ok
  induction ch with
  | nil s => exact fun _ start hit => start t hit
  | cons k ext run answer admitted correct rest ih =>
    intro pred start hits
    exact ih t _ (fun u h => next (start u.1 h.1) h.2) hits

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryChainSoundness
