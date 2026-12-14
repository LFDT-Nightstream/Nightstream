import K30WalkCore
import RecursiveFoldPrimitive

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.K30.Walk

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold AdaptiveFoldGame
open Fresh24 Fresh24.Transaction Exec.Memory
open Starstream.LaneHash (candidate)
open Starstream (chainPair chainPair_iff chainPair_sound)
open Compact.Collision (raw raw_wins)
open Round.Target (RelationAt challenge)
open Fin.CommRing

attribute [local instance] Circuit.fact_nonSquare_v1

variable {e : ℕ} (r : Registration e 1)
local notation "T" => LaneIVC.types (r.lane 0)
local notation "R" => AdaptiveFoldGame.Application.relation (r.app 0) r.seed

def run (terminal : r.Proof 0) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T) : Result T :=
  let a := r.app 0
  let p := Pending.startSplit (P := Unit) (Core.scheme a r.seed) R (fun _ _ _ _ => (W, w)) (terminal.claim ())
  Core.loop a r.seed solver (r.prior 0) p

theorem run_correct (terminal : r.Proof 0) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = r.prior 0 + 1) (pre : terminal.Pre)
    (running : (R).running (r.prior 0) terminal.running W) (fresh : (R).fresh terminal.fresh w) :
    Core.Correct (r.app 0) r.seed solver (r.prior 0) (terminal.claim ()) (run r terminal W w) := by
  let a := r.app 0
  let ext : ℕ → (T).Running → (T).Fresh → Unit → (T).RunningWitness × (T).FreshWitness :=
    fun _ _ _ _ => (W, w)
  have accepted : (a.scheme r.seed).AcceptsSplit (fun n U u d =>
      (R).running (n - 1) U (ext n U u d).1 ∧ (R).fresh u (ext n U u d).2) (terminal.claim ()) := by
    refine ⟨pre.1, pre.2.2.1, ?_, fresh⟩
    change (R).running (terminal.steps - 1) terminal.running W
    rw [steps, Nat.add_sub_cancel]
    exact running
  have cap : terminal.steps ≤ 64 := pre.2.1
  have good := Pending.good_startSplit (ReachableTerminal.circuit a r.seed) (ext := ext)
    (k := r.prior 0) accepted steps.le
  have safe := CompressedFileHistory.Counters.split_safe a r.seed ext (terminal.claim ())
    (cap.trans_lt (by decide)) accepted
  unfold run
  simp only [Core.scheme_eq]
  exact Core.loop_correct a r.seed solver (terminal.claim ()) _ _ _ le_rfl good safe

theorem failure (terminal : r.Proof 0) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = r.prior 0 + 1) (pre : terminal.Pre)
    (running : (R).running (r.prior 0) terminal.running W) (fresh : (R).fresh terminal.fresh w)
    {f : FoldClaim T} (failed : run r terminal W w solver = .inl f) :
    f.folds < r.prior 0 ∧ r.prior 0 ≤ 63 ∧ f.Accepted (r.lane 0).scheme R ∧
      ∀ ans, solver f = some ans → ¬ f.Extracted R ans := by
  rcases run_correct r terminal W w solver steps pre running fresh with
    ⟨_, done, _⟩ | ⟨g, eq, lt, accepted, miss, _⟩
  · cases failed.symm.trans done
  · cases Sum.inl.inj (eq.symm.trans failed)
    have cap : terminal.steps ≤ 64 := pre.2.1
    exact ⟨lt, by omega, accepted, miss⟩

theorem replay (terminal : r.Proof 0) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = r.prior 0 + 1) (pre : terminal.Pre)
    (running : (R).running (r.prior 0) terminal.running W) (fresh : (R).fresh terminal.fresh w)
    {f : FoldClaim T} (failed : run r terminal W w solver = .inl f)
    (other : Solver T) (agree : ∀ g, f.folds < g.folds → other g = solver g) (stop : other f = none) :
    run r terminal W w other = .inl f := by
  rcases run_correct r terminal W w solver steps pre running fresh with
    ⟨_, done, _⟩ | ⟨g, eq, _, _, _, same⟩
  · cases failed.symm.trans done
  · cases Sum.inl.inj (eq.symm.trans failed)
    exact same other agree stop

def history : Result T → List (T).Witness
  | .inr (.history ws) => ws
  | _ => []

def Recovered (o : Result T) : Prop :=
  (history r o).length = r.prior 0 + 1 ∧ Pieces.Execution (r.data 0) (history r o)

theorem endpoints (o : Result T) (ok : Recovered r o) (boundary : Endpoints) (c : Fin 3)
    (start : boundary.initial c = List.ofFn (r.checked 0).claim.initial)
    (finish : boundary.final c = List.ofFn (r.checked 0).claim.final) :
    RunEndpoints (r.data 0) (history r o) boundary c :=
  ⟨start, finish, ok.2.2.2.2.2.executes⟩

noncomputable section

def memoryReport (o : Result T) := Pieces.report (r.data 0) (history r o)

def candidates (o : Result T) : List Collision :=
  let m := memoryReport r o
  m.states.map (Collision.nebula ∘ candidate) ++
    (chainPair (m.chain.map blocks)).toList.map (Collision.nebula ∘ raw)

def collision (o : Result T) : Option Collision :=
  match o with
  | .inr (.collision x y) => some (.lane (spongePair (r.lane 0) x y))
  | .inr (.history _) => (candidates r o).find? fun p => decide p.Wins
  | _ => none

def requests (o : Result T) : List Round.Target.Input :=
  match o with
  | .inr (.history _) => (memoryReport r o).targets.map fun v =>
      ⟨(r.run 0).plan.toGeometry, v.openTs, v.records⟩
  | _ => []

theorem solved (ws : List (T).Witness) (p : Collision)
    (inside : p ∈ candidates r (.inr (.history ws))) (win : p.Wins) :
    ∃ q, collision r (.inr (.history ws)) = some q ∧ q.Wins := by
  have found : (collision r (.inr (.history ws))).isSome :=
    List.find?_isSome.mpr ⟨p, inside, decide_eq_true win⟩
  obtain ⟨q, eq⟩ := Option.isSome_iff_exists.mp found
  exact ⟨q, eq, of_decide_eq_true (List.find?_some (p := fun a : Collision => decide a.Wins)
    (l := candidates r (.inr (.history ws))) eq)⟩

theorem reduce (gate : r.Gates 145) (ws : List (T).Witness)
    (hit : Pieces.MemoryHit (r.data 0) (memoryReport r (.inr (.history ws)))) :
    (∃ p, collision r (.inr (.history ws)) = some p ∧ p.Wins) ∨
      ∃ x ∈ requests r (.inr (.history ws)), RelationAt 145 x (challenge x) := by
  rcases hit with state | chain | round
  · obtain ⟨xy, inside, win⟩ := state
    left
    apply solved r ws (.nebula (candidate xy)) _ (Compact.RunHash.candidateWins (r.run 0) _ _ win)
    exact List.mem_append_left _ (List.mem_map.mpr ⟨xy, inside, rfl⟩)
  · obtain ⟨canonical, pair⟩ := chain
    obtain ⟨a, ha, b, hb, bad⟩ :=
      collision_transcript (ctx := context (r.run 0).plan) rfl (r.run 0).planValid
        (r.run 0).fieldValid.toFitsField canonical canonical pair
    have found := (chainPair_iff ((memoryReport r (.inr (.history ws))).chain.map blocks)).mpr
      ⟨blocks a, List.mem_map.mpr ⟨a, ha, rfl⟩, blocks b, List.mem_map.mpr ⟨b, hb, rfl⟩, bad⟩
    obtain ⟨z, eq⟩ := Option.isSome_iff_exists.mp found
    left
    apply solved r ws (.nebula (raw z)) _ (raw_wins (chainPair_sound _ eq))
    exact List.mem_append_right _ (List.mem_map.mpr ⟨z, by simp [eq], rfl⟩)
  · obtain ⟨v, inside, closes, unbalanced⟩ := round
    right
    refine ⟨⟨(r.run 0).plan.toGeometry, v.openTs, v.records⟩, List.mem_map.mpr ⟨v, inside, rfl⟩, ?_⟩
    exact Round.Target.reduceAt 145 (r.run 0).plan v
      ⟨unbalanced, closes.length, closes.rows, closes.opsRoot, closes.initialRoot, closes.finalRoot⟩
      ⟨closes, unbalanced⟩ (r.run 0).planValid (gate 0)

theorem classify (terminal : r.Proof 0) (W : (T).RunningWitness) (w : (T).FreshWitness)
    (solver : Solver T) (gate : r.Gates 145) (steps : terminal.steps = r.prior 0 + 1)
    (start : terminal.z0 = (r.checked 0).start) (finish : terminal.zn = (r.checked 0).final)
    (pre : terminal.Pre) (running : (R).running (r.prior 0) terminal.running W)
    (fresh : (R).fresh terminal.fresh w) :
    let o := run r terminal W w solver
    Recovered r o ∨ (∃ p, collision r o = some p ∧ p.Wins) ∨
      (∃ x ∈ requests r o, RelationAt 145 x (challenge x)) ∨
      (∃ b, o = .inr (.broken b) ∧ (R).breaks b) ∨
      ∃ f, o = .inl f ∧ f.folds < r.prior 0 ∧ r.prior 0 ≤ 63 ∧
        f.Accepted (r.lane 0).scheme R ∧ ∀ ans, solver f = some ans → ¬ f.Extracted R ans := by
  dsimp only
  rcases run_correct r terminal W w solver steps pre running fresh with
    ⟨result, eq, valid, safe⟩ | ⟨f, eq, lt, acc, miss, _⟩
  · rw [eq]
    cases result with
    | history ws =>
      have length : ws.length = r.prior 0 + 1 := valid.1.trans steps
      have ran : (r.lane 0).scheme.ValidRun terminal.z0 ws := valid.2.1
      have last : ws.foldl (r.lane 0).scheme.step terminal.z0 = terminal.zn := valid.2.2
      rw [start] at ran last
      rw [finish] at last
      rcases Pieces.execution_or_hit (r.data 0) ws (by erw [length]; exact (r.checked 0).checks)
          ran last with execution | hit
      · exact .inl ⟨length, execution⟩
      rcases reduce r gate ws hit with pair | target
      · exact .inr (.inl pair)
      · exact .inr (.inr (.inl target))
    | collision x y =>
      exact .inr (.inl ⟨.lane (spongePair (r.lane 0) x y), rfl,
        spongePair_width r.seed (r.app 0) x y,
        spongePair_wins (r.lane 0) rfl rfl rfl rfl x y safe.1 safe.2 valid.1 valid.2⟩)
    | broken b => exact .inr (.inr (.inr (.inl ⟨b, rfl, valid⟩)))
  · have cap : terminal.steps ≤ 64 := pre.2.1
    exact .inr (.inr (.inr (.inr ⟨f, eq, lt, by omega, acc, miss⟩)))

end
end ProtogaLattice.Akita.K30.Walk

#audit_axioms ProtogaLattice.Akita.K30.Walk.run
#audit_axioms ProtogaLattice.Akita.K30.Walk.history
#audit_axioms ProtogaLattice.Akita.K30.Walk.Recovered
#audit_axioms ProtogaLattice.Akita.K30.Walk.memoryReport
#audit_axioms ProtogaLattice.Akita.K30.Walk.candidates
#audit_axioms ProtogaLattice.Akita.K30.Walk.collision
#audit_axioms ProtogaLattice.Akita.K30.Walk.requests
#audit_axioms ProtogaLattice.Akita.K30.Walk.run_correct
#audit_axioms ProtogaLattice.Akita.K30.Walk.failure
#audit_axioms ProtogaLattice.Akita.K30.Walk.replay
#audit_axioms ProtogaLattice.Akita.K30.Walk.endpoints
#audit_axioms ProtogaLattice.Akita.K30.Walk.solved
#audit_axioms ProtogaLattice.Akita.K30.Walk.reduce
#audit_axioms ProtogaLattice.Akita.K30.Walk.classify
