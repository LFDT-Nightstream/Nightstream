import ProtogaLattice.Proofs.History.Checkpoint.Replay.ProducerCall

/-! # Building the retry queue from a shared private tape and a list of seeds -/

namespace ProtogaLattice.Exec.IVC.CheckpointQueueMaker
open AdaptiveFoldGame Protocols.IVC PhysicalBitProgram FoldProjectionMachine Kind14History CheckpointRetryDriver
abbrev Cursor := List Bool × List Seed × List Reference

def seeds : List Seed → List Bool
  | [] => []
  | z::zs => frame (seedBits (List.ofFn z)) (seeds zs)

def state (c : Cursor) := frame c.1 (frame (seeds c.2.1) (queue c.2.2))
def first (c : Cursor) := c.2.1.headD (fun _ => 0)
def query (c : Cursor) := seedBits (List.ofFn (first c)) ++ c.1
def advance (run : List Bool → List Bool) (c : Cursor) : Cursor :=
  (c.1,c.2.1.tail,(first c,run (query c))::c.2.2)

def transition (run : List Bool → List Bool) (c : Cursor) :=
  if c.2.1.isEmpty then false :: queue c.2.2 else true :: state (advance run c)

private theorem seeds_empty (zs : List Seed) : seeds zs = [] ↔ zs = [] := by
  cases zs with
  | nil => simp [seeds]
  | cons z zs =>
    constructor
    · intro eqn
      have len := FramedMSIS.frame_length (seedBits (List.ofFn z)) (seeds zs)
      change frame _ _ = [] at eqn
      rw [eqn,List.length_nil] at len
      omega
    · simp

def selected := Expr.choice (.equal Expr.input.snd.fst (.const []))
  (.const (seedBits (List.ofFn (fun _ : Fin 32 => (0 : UInt8))))) Expr.input.snd.fst.fst

theorem selected_eval (c : Cursor) : selected.eval (state c) = seedBits (List.ofFn (first c)) := by
  obtain ⟨t,zs,rs⟩ := c
  cases zs with
  | nil => simp [selected,state,Expr.eval,seeds,first]
  | cons z zs =>
    have ne : seeds (z::zs) ≠ [] := fun e => by cases (seeds_empty _).mp e
    simp only [selected,state,Expr.eval,Split.fst_frame,Split.snd_frame,List.headD_cons,decide_eq_true_eq,ne,ite_false]
    simp [seeds,first]

noncomputable def request := PhysicalOpeningParts.append selected Expr.input.fst

theorem request_eval (c : Cursor) : request.eval (state c) = query c := by
  rw [request,PhysicalOpeningParts.append_eval,selected_eval]
  change _ ++ Split.fst (frame _ _) = _
  rw [Split.fst_frame]; rfl

def finish : Expr :=
  let old := Expr.input.fst
  let rest := old.snd.fst
  let stored := old.snd.snd
  let ref := Expr.frame (.seq old selected) Expr.input.snd
  .choice (.equal rest (.const [])) (.tag false stored)
    (.tag true (.frame old.fst (.frame rest.snd (.frame ref stored))))

theorem finish_eval (run : List Bool → List Bool) (c : Cursor) :
    finish.eval (frame (state c) (run (query c))) = transition run c := by
  simp only [finish,Expr.eval,Split.fst_frame,Split.snd_frame,selected_eval,List.headD_cons,decide_eq_true_eq]
  obtain ⟨t,zs,rs⟩ := c
  cases zs with
  | nil => simp [state,seeds,transition]
  | cons z zs =>
    have ne : seeds (z::zs) ≠ [] := fun e => by cases (seeds_empty _).mp e
    simp only [state,Split.fst_frame,Split.snd_frame,ne,ite_false]
    simp [transition,advance,state,queue,refTape,first,seeds]

theorem step (run : List Bool → List Bool) (routine : PhysicalPolynomial.Computes id run) :
    PhysicalPolynomial.Computes state (transition run) := by
  have input : PhysicalPolynomial.Computes state query :=
    (funext request_eval) ▸ PhysicalPolynomial.affine request.compileAtCost state
  have keep : PhysicalPolynomial.Computes state state := PhysicalPolynomial.affine Expr.input.compileAtCost state
  let both c := frame (state c) (run (query c))
  have last : PhysicalPolynomial.Computes both (fun c => finish.eval (both c)) :=
    PhysicalPolynomial.affine finish.compileAtCost both
  have eqn : (fun c => finish.eval (both c)) = transition run := funext (finish_eval run)
  rw [eqn] at last
  exact (keep.frame (input.follow (routine.on query))).follow last

def entry (run : List Bool → List Bool) (coins : List Bool) (z : Seed) : Reference :=
  (z,run (seedBits (List.ofFn z) ++ coins))

def charge (p : Polynomial ℕ) (run : List Bool → List Bool) (coins : List Bool) :
    List Seed → List Reference → ℕ
  | [],rs => p.eval (state (coins,[],rs)).length+1
  | z::zs,rs =>
    let stored := entry run coins z :: rs
    p.eval (state (coins,z::zs,rs)).length + (2*(state (coins,zs,stored)).length+3) + charge p run coins zs stored

private theorem trace {m : PhysicalPolynomial.Machine} {p : Polynomial ℕ} {run : List Bool → List Bool}
    (one : ∀ c, PhysicalPolynomial.Runs m (state c) (transition run c) (p.eval (state c).length))
    (coins : List Bool) (zs : List Seed) (rs : List Reference) :
    PhysicalTapeLoop.Trace m (state (coins,zs,rs)) (queue ((zs.reverse.map (entry run coins))++rs))
      (charge p run coins zs rs) := by
  induction zs generalizing rs with
  | nil => exact PhysicalTapeLoop.Trace.stop (one (coins,[],rs)).some
  | cons z zs ih =>
    have step := one (coins,z::zs,rs)
    change PhysicalPolynomial.Runs m _ (true :: state (coins,zs,entry run coins z :: rs)) _ at step
    rw [charge]
    simpa only [List.reverse_cons,List.map_append,List.map_cons,List.map_nil,List.append_assoc,List.singleton_append] using
      PhysicalTapeLoop.Trace.again step.some (ih (entry run coins z :: rs))

def input (coins : List Bool) (zs : List Seed) := state (coins,zs.reverse,[])

theorem builder (run : List Bool → List Bool) (routine : PhysicalPolynomial.Computes id run) :
    ∃ (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ), (∀ k, Finite (m.tm.Γ k)) ∧
      ∀ coins zs, PhysicalPolynomial.Runs m (input coins zs) (queue (zs.map (entry run coins)))
        (charge p run coins zs.reverse []) := by
  obtain ⟨m,p,finite,one⟩ := step run routine
  refine ⟨PhysicalTapeLoop.machine m,p,?_,fun coins zs => ?_⟩
  · rintro (k|u)
    · exact finite k
    · exact inferInstanceAs (Finite Bool)
  · have path := trace one coins zs.reverse []
    rw [List.reverse_reverse,List.append_nil] at path
    exact PhysicalTapeLoop.outputs m path

open CheckpointArgumentStateRecord CheckpointGeneratedQueue Finset Fintype
open scoped BigOperators Classical
variable {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits) {budget : Polynomial ℕ} (S : ExpectedTime budget bits A)

theorem loss (limit : ℕ) (run : List Bool → List Bool)
    (agree : ∀ z t, generationSteps A S t z ≤ limit → run (CheckpointProducerCall.input z t) = produced A t z)
    (zs : List Seed) :
    (𝔼 t : Fin (bits 256) → Bool,
      if queue (zs.map (entry run (List.ofFn t))) = wire A t zs then (0:ℝ) else 1) ≤
      ((zs.length * budget.eval 256 : ℕ) : ℝ)/(limit+1) := by
  have same (t : Fin (bits 256) → Bool) (small : calls A S t zs ≤ limit) :
      queue (zs.map (entry run (List.ofFn t))) = wire A t zs := by
    apply congrArg queue
    apply List.map_congr_left
    intro z hz
    have one : generationSteps A S t z ≤ calls A S t zs :=
      List.single_le_sum (fun _ _ => Nat.zero_le _) _ (List.mem_map.mpr ⟨z,hz,rfl⟩)
    exact congrArg (Prod.mk z) (agree z t (one.trans small))
  apply (le_div_iff₀ (by positivity)).mpr
  rw [Finset.expect_mul,Nat.cast_mul]
  apply le_trans _ (generation A S zs)
  apply expect_le_expect fun t _ => ?_
  split
  · simp
  · rename_i bad
    have late : limit+1 ≤ calls A S t zs := by
      by_contra! small
      exact bad (same t (by omega))
    rw [one_mul]
    exact_mod_cast late

theorem pipeline (profile : MachineProfile) (emitter : List Bool → List Bool)
    (admitted : profile.Admits (fun _ => 0) (fun x _ => emitter x)) (n extra limit : ℕ) :
    ∃ (m : PhysicalPolynomial.Machine) (prep validate : Polynomial ℕ)
      (produce check : List Bool → List Bool), (∀ k, Finite (m.tm.Γ k)) ∧
    ∀ (z : Seed) (zs : List Seed), zs.length = n →
      let seeds := z::zs
      let built (t : Fin (bits 256) → Bool) := queue (seeds.map (entry produce (List.ofFn t)))
      (∀ t, PhysicalPolynomial.Runs m (input (List.ofFn t) seeds) (check (built t))
        (charge prep produce (List.ofFn t) seeds.reverse [] + validate.eval (built t).length + 2*(built t).length+4)) ∧
      (𝔼 t, if ∃ s : CheckpointArgumentKeyRequest.Checked, CheckpointArgumentKeyRequest.argument s = produced A t z ∧
        check (built t) ≠ result emitter (s,z) (zs.map fun w => (w,produced A t w)) then (1:ℝ) else 0) ≤
        (((n+1)*budget.eval 256 : ℕ) : ℝ)/(limit+1) +
        ((2*controlSize S.machine.tm*(n+1)*budget.eval 256 : ℕ) : ℝ)/(extra+1) := by
  obtain ⟨produce,cert,agree,_⟩ := CheckpointProducerCall.clocked A S limit
  obtain ⟨b,p,bfin,bexec⟩ := builder produce (CheckpointRetryAttempt.deterministic _ _ cert)
  obtain ⟨_,_,clock⟩ := CheckpointGeneratedQueue.clocked A S profile emitter admitted
  obtain ⟨check,checkCert,correct⟩ := clock n extra
  obtain ⟨v,q,vfin,vexec⟩ := CheckpointRetryAttempt.deterministic _ _ checkCert
  refine ⟨PhysicalTapeSequence.machine b v,p,q,produce,check,?_,?_⟩
  · rintro (k | k | k)
    · exact bfin k
    · exact vfin k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  intro z zs count seeds built
  constructor
  · intro t
    exact PhysicalTapeSequence.outputs b v (bexec (List.ofFn t) seeds).some (vexec (built t)).some
  · have point (t : Fin (bits 256) → Bool) :
        (if ∃ s : CheckpointArgumentKeyRequest.Checked, CheckpointArgumentKeyRequest.argument s = produced A t z ∧
          check (built t) ≠ result emitter (s,z) (zs.map fun w => (w,produced A t w)) then (1:ℝ) else 0) ≤
        (if built t = wire A t seeds then (0:ℝ) else 1) +
        (if disagreement A emitter check z zs t then (1:ℝ) else 0) := by
      by_cases same : built t = wire A t seeds
      · simp only [same,ite_true,zero_add]
        rfl
      · simp only [ite_eq_right same]
        split <;> split <;> norm_num
    have avg := expect_le_expect (s := univ) fun t _ => point t
    rw [expect_add_distrib] at avg
    apply avg.trans
    apply add_le_add _ (correct z zs count)
    simpa only [seeds,List.length_cons,count,built] using loss A S limit produce agree seeds

end ProtogaLattice.Exec.IVC.CheckpointQueueMaker
