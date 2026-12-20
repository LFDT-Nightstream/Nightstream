import K30WalkCore
import ProtogaLattice.Proofs.Compression.History.JointRun

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Joint.Walk

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane AdaptiveFoldGame
open JointHistory K30.Walk

attribute [local instance] Circuit.fact_nonSquare_v1

variable {e : ℕ} (r : RunSpec e) (seed : List UInt8) (prior : ℕ)
local notation "T" => LaneIVC.types (r.app.lane seed)
local notation "R" => AdaptiveFoldGame.Application.relation r.app seed
local notation "Terminal" => RunProof (ℓ₀ := 6) (r.app.lane seed)

def run (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T) : Result T :=
  let a := r.app
  let p := Pending.startSplit (P := Unit) (Core.scheme a seed) R (fun _ _ _ _ => (W, w)) (terminal.claim ())
  Core.loop a seed solver prior p

theorem run_correct (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = prior + 1) (pre : terminal.Pre)
    (running : (R).running prior terminal.running W) (fresh : (R).fresh terminal.fresh w) :
    Core.Correct r.app seed solver prior (terminal.claim ()) (run r seed prior terminal W w) := by
  let a := r.app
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
    {f : FoldClaim T} (failed : run r seed prior terminal W w solver = .inl f) :
    f.folds < prior ∧ prior ≤ 63 ∧ f.Accepted (r.app.lane seed).scheme R ∧
      ∀ ans, solver f = some ans → ¬ f.Extracted R ans := by
  rcases run_correct r seed prior terminal W w solver steps pre running fresh with
    ⟨_, done, _⟩ | ⟨g, eq, lt, accepted, miss, _⟩
  · cases failed.symm.trans done
  · cases Sum.inl.inj (eq.symm.trans failed)
    have cap : terminal.steps ≤ 64 := pre.2.1
    exact ⟨lt, by omega, accepted, miss⟩

theorem replay (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = prior + 1) (pre : terminal.Pre)
    (running : (R).running prior terminal.running W) (fresh : (R).fresh terminal.fresh w)
    {f : FoldClaim T} (failed : run r seed prior terminal W w solver = .inl f)
    (other : Solver T) (agree : ∀ g, f.folds < g.folds → other g = solver g) (stop : other f = none) :
    run r seed prior terminal W w other = .inl f := by
  rcases run_correct r seed prior terminal W w solver steps pre running fresh with
    ⟨_, done, _⟩ | ⟨g, eq, _, _, _, same⟩
  · cases failed.symm.trans done
  · cases Sum.inl.inj (eq.symm.trans failed)
    exact same other agree stop

def history : Result T → List (T).Witness
  | .inr (.history ws) => ws
  | _ => []

def Recovered (o : r.Output) (result : Result T) : Prop :=
  (history r seed result).length = prior + 1 ∧
    (r.statement (prior + 1) o).Executes (r.trace (history r seed result))

inductive Collision
  | lane (pair : SpongePair)
  | boundary (report : r.Report)

def Collision.Wins {r : RunSpec e} : Collision r → Prop
  | .lane p => p.AtDomainWidth ∧ p.Wins
  | .boundary c => c.Valid

def collision (o : r.Output) : Result T → Option (Collision r)
  | .inr (.collision x y) => some (.lane (spongePair (r.app.lane seed) x y))
  | .inr (.history ws) => (r.report o ws).map Collision.boundary
  | _ => none

theorem classify (terminal : Terminal) (o : r.Output) (W : (T).RunningWitness) (w : (T).FreshWitness)
    (solver : Solver T) (steps : terminal.steps = prior + 1)
    (start : terminal.z0 = (r.statement (prior + 1) o).start)
    (finish : terminal.zn = (r.statement (prior + 1) o).finish)
    (pre : terminal.Pre) (running : (R).running prior terminal.running W)
    (fresh : (R).fresh terminal.fresh w) :
    let result := run r seed prior terminal W w solver
    Recovered r seed prior o result ∨
      (∃ p, collision r seed o result = some p ∧ p.Wins) ∨
      (∃ b, result = .inr (.broken b) ∧ (R).breaks b) ∨
      ∃ f, result = .inl f ∧ f.folds < prior ∧ prior ≤ 63 ∧
        f.Accepted (r.app.scheme seed) R ∧ ∀ ans, solver f = some ans → ¬ f.Extracted R ans := by
  dsimp only
  rcases run_correct r seed prior terminal W w solver steps pre running fresh with
    ⟨result, eq, valid, safe⟩ | ⟨f, eq, lt, acc, miss, _⟩
  · rw [eq]
    cases result with
    | history ws =>
      have length : ws.length = prior + 1 := valid.1.trans steps
      have ran : (r.app.scheme seed).ValidRun terminal.z0 ws := valid.2.1
      have last : ws.foldl (r.app.scheme seed).step terminal.z0 = terminal.zn := valid.2.2
      rw [start] at ran last
      rw [finish] at last
      rcases r.sound seed (prior + 1) o ws length ran last with execution | ⟨c, report, hit⟩
      · exact .inl ⟨length, execution⟩
      · exact .inr (.inl ⟨.boundary c, by rw [collision, report]; rfl, hit⟩)
    | collision x y =>
      exact .inr (.inl ⟨.lane (spongePair (r.app.lane seed) x y), rfl,
        spongePair_width seed r.app x y,
        spongePair_wins (r.app.lane seed) rfl rfl rfl rfl x y safe.1 safe.2 valid.1 valid.2⟩)
    | broken b => exact .inr (.inr (.inl ⟨b, rfl, valid⟩))
  · have cap : terminal.steps ≤ 64 := pre.2.1
    exact .inr (.inr (.inr ⟨f, eq, lt, by omega, acc, miss⟩))

end ProtogaLattice.Akita.K30.Joint.Walk

#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.run
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.history
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.Recovered
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.Collision
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.Collision.Wins
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.collision
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.run_correct
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.failure
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.replay
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.classify
