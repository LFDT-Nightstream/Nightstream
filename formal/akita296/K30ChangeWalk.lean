import K30WalkCore

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.K30.Change.Walk

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane AdaptiveFoldGame
open K30.Walk

attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8) (prior : ℕ)
local notation "T" => LaneIVC.types (a.lane seed)
local notation "R" => AdaptiveFoldGame.Application.relation a seed
local notation "Terminal" => RunProof (ℓ₀ := 6) (a.lane seed)

def run (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T) : Result T :=
  let p := Pending.startSplit (P := Unit) (Core.scheme a seed) R (fun _ _ _ _ => (W, w)) (terminal.claim ())
  Core.loop a seed solver prior p

theorem run_correct (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = prior + 1) (pre : terminal.Pre)
    (running : (R).running prior terminal.running W) (fresh : (R).fresh terminal.fresh w) :
    Core.Correct a seed solver prior (terminal.claim ()) (run a seed prior terminal W w) := by
  let ext : ℕ → (T).Running → (T).Fresh → Unit → (T).RunningWitness × (T).FreshWitness :=
    fun _ _ _ _ => (W, w)
  have accepted : (a.scheme seed).AcceptsSplit (fun n U u d =>
      (R).running (n - 1) U (ext n U u d).1 ∧ (R).fresh u (ext n U u d).2) (terminal.claim ()) := by
    refine ⟨pre.1, pre.2.2.1, ?_, fresh⟩
    change (R).running (terminal.steps - 1) terminal.running W
    rw [steps, Nat.add_sub_cancel]
    exact running
  have cap : terminal.steps ≤ 64 := pre.2.1
  have good := Pending.good_startSplit (ReachableTerminal.circuit a seed) (ext := ext)
    (k := prior) accepted steps.le
  have safe := CompressedFileHistory.Counters.split_safe a seed ext (terminal.claim ())
    (cap.trans_lt (by decide)) accepted
  unfold run
  simp only [Core.scheme_eq]
  exact Core.loop_correct a seed solver (terminal.claim ()) _ _ _ le_rfl good safe

theorem failure (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = prior + 1) (pre : terminal.Pre)
    (running : (R).running prior terminal.running W) (fresh : (R).fresh terminal.fresh w)
    {f : FoldClaim T} (failed : run a seed prior terminal W w solver = .inl f) :
    f.folds < prior ∧ prior ≤ 63 ∧ f.Accepted (a.lane seed).scheme R ∧
      ∀ ans, solver f = some ans → ¬ f.Extracted R ans := by
  rcases run_correct a seed prior terminal W w solver steps pre running fresh with
    ⟨_, done, _⟩ | ⟨g, eq, lt, accepted, miss, _⟩
  · cases failed.symm.trans done
  · cases Sum.inl.inj (eq.symm.trans failed)
    have cap : terminal.steps ≤ 64 := pre.2.1
    exact ⟨lt, by omega, accepted, miss⟩

theorem replay (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = prior + 1) (pre : terminal.Pre)
    (running : (R).running prior terminal.running W) (fresh : (R).fresh terminal.fresh w)
    {f : FoldClaim T} (failed : run a seed prior terminal W w solver = .inl f)
    (other : Solver T) (agree : ∀ g, f.folds < g.folds → other g = solver g) (stop : other f = none) :
    run a seed prior terminal W w other = .inl f := by
  rcases run_correct a seed prior terminal W w solver steps pre running fresh with
    ⟨_, done, _⟩ | ⟨g, eq, _, _, _, same⟩
  · cases failed.symm.trans done
  · cases Sum.inl.inj (eq.symm.trans failed)
    exact same other agree stop

def history : Result T → List (T).Witness
  | .inr (.history ws) => ws
  | _ => []

def Recovered (terminal : Terminal) (result : Result T) : Prop :=
  let ws := history a seed result
  ws.length = prior + 1 ∧ (a.scheme seed).ValidRun terminal.z0 ws ∧
    ws.foldl (a.scheme seed).step terminal.z0 = terminal.zn

def reached (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (k : ℕ) : Option (FoldClaim T) :=
  match run a seed prior terminal W w (fun g => if k < g.folds then solver g else none) with
  | .inl f => if f.folds = k then some f else none
  | .inr _ => none

theorem reached_congr (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (other : Solver T) (k : ℕ)
    (agree : ∀ g, k < g.folds → other g = solver g) :
    reached a seed prior terminal W w other k = reached a seed prior terminal W w solver k := by
  have eq : (fun g => if k < g.folds then other g else none) =
      (fun g => if k < g.folds then solver g else none) := by
    funext g
    split
    · exact agree g ‹_›
    · rfl
  unfold reached
  rw [eq]

theorem reached_accepted (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = prior + 1) (pre : terminal.Pre)
    (running : (R).running prior terminal.running W) (fresh : (R).fresh terminal.fresh w)
    {k : ℕ} {f : FoldClaim T} (hit : reached a seed prior terminal W w solver k = some f) :
    f.folds = k ∧ k < prior ∧ f.Accepted (a.scheme seed) R := by
  unfold reached at hit
  split at hit
  · split at hit
    · cases Option.some.inj hit
      obtain ⟨lt, _, accepted, _⟩ := failure a seed prior terminal W w _ steps pre running fresh ‹_›
      exact ⟨‹_›, by omega, accepted⟩
    · cases hit
  · cases hit

theorem stopped_at (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = prior + 1) (pre : terminal.Pre)
    (running : (R).running prior terminal.running W) (fresh : (R).fresh terminal.fresh w)
    {f : FoldClaim T} (failed : run a seed prior terminal W w solver = .inl f) :
    reached a seed prior terminal W w solver f.folds = some f := by
  have same := replay a seed prior terminal W w solver steps pre running fresh failed
    (fun g => if f.folds < g.folds then solver g else none) (fun _ h => ite_eq_left h)
    (ite_eq_right (Nat.lt_irrefl _))
  simp only [reached, same, ite_true]

end ProtogaLattice.Akita.K30.Change.Walk

#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.run
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.run_correct
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.replay
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.history
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.Recovered
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.reached
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.reached_congr
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.reached_accepted
#audit_axioms ProtogaLattice.Akita.K30.Change.Walk.stopped_at
