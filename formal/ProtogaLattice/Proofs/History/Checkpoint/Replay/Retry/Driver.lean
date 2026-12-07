import ProtogaLattice.Proofs.History.Checkpoint.Replay.Retry.Attempt

/-! # Running the reference retry search on a supplied sequence of seeded argument tapes -/

namespace ProtogaLattice.Exec.IVC.CheckpointRetryDriver
open AdaptiveFoldGame Protocols.IVC PhysicalBitProgram FoldProjectionMachine Kind14History
open CheckpointRetryAttempt (Attempt trialInput response emitted)
open CheckpointArgumentKeyRequest (SeededArgument)

abbrev Reference := Seed × List Bool
abbrev Cursor := SeededArgument × List Reference
def refTape (r : Reference) := frame (seedBits (List.ofFn r.1)) r.2
def queue : List Reference → List Bool
  | [] => []
  | r::rs => frame (refTape r) (queue rs)
def source (c : Cursor) := frame (CheckpointArgumentKeyRequest.source c.1) (queue c.2)
def head (c : Cursor) : Attempt :=
  (c.1,c.2.headD (c.1.2,CheckpointArgumentKeyRequest.argument c.1.1))
def next (c : Cursor) : Cursor := (c.1,c.2.tail)
def tailSource (c : Cursor) := source (next c)
def done (c : Cursor) := c.2.isEmpty

theorem queue_empty (rs : List Reference) : queue rs = [] ↔ rs = [] := by
  cases rs with
  | nil => simp [queue]
  | cons r rs =>
    have len := FramedMSIS.frame_length (refTape r) (queue rs)
    constructor
    · intro h
      change frame _ _ = [] at h
      rw [h,List.length_nil] at len
      omega
    · simp

def query := Expr.frame Expr.input.fst
  (.choice (.equal Expr.input.snd (.const [])) Expr.input.fst Expr.input.snd.fst)

theorem query_eval (c : Cursor) : query.eval (source c) = trialInput (head c) := by
  obtain ⟨s,rs⟩ := c
  cases rs with
  | nil => simp [query,source,queue,head,trialInput,Expr.eval,CheckpointArgumentStateRecord.comparisonTape,
      CheckpointArgumentKeyRequest.source]
  | cons r rs =>
    have ne : queue (r::rs) ≠ [] := fun eqn => by cases (queue_empty _).mp eqn
    simp only [query,source,Expr.eval,Split.fst_frame,Split.snd_frame,List.headD_cons,decide_eq_true_eq,
      ne,ite_false]
    simp [queue,head,trialInput,CheckpointArgumentStateRecord.comparisonTape,refTape,CheckpointArgumentKeyRequest.source]

def nextTape := Expr.frame Expr.input.fst Expr.input.snd.snd
theorem next_eval (c : Cursor) : nextTape.eval (source c) = tailSource c := by
  obtain ⟨s,rs⟩ := c
  cases rs <;> simp [nextTape,source,Expr.eval,tailSource,next,queue]; rfl

def transition (run : List Bool → List Bool) (c : Cursor) :=
  if done c then [false] else if CheckpointWitnessHash.checked (emitted run (head c)) then
    false :: run (trialInput (head c)) else true :: tailSource c

def choose := Expr.choice (.equal Expr.input.fst.snd (.const [])) (.const [false])
  (.choice Expr.input.snd.fst (.tag false Expr.input.snd.snd) (.tag true (.seq Expr.input.fst nextTape)))

theorem choose_eval (run : List Bool → List Bool) (c : Cursor) :
    choose.eval (frame (source c) (response run (head c))) = transition run c := by
  have empty : decide (queue c.2 = []) = done c := by cases c with | mk s rs => cases rs <;> simp [done,queue_empty]
  have empty' : decide (Split.snd (source c) = []) = done c := by simpa only [source,Split.snd_frame] using empty
  simp only [choose,Expr.eval.eq_6,Expr.eval.eq_10,Expr.eval.eq_2,Expr.eval.eq_3,Expr.eval.eq_1,Expr.eval.eq_5,
    Expr.eval.eq_7,Expr.eval.eq_13,Split.fst_frame,Split.snd_frame,List.headD_cons,response,empty',next_eval]
  rfl

attribute [local irreducible] choose source response head in
theorem one_step (profile : MachineProfile) (run : List Bool → List Bool)
    (admitted : profile.Admits (fun _ => 0) (fun x _ => run x)) :
    PhysicalPolynomial.Computes source (transition run) := by
  have input : PhysicalPolynomial.Computes source (fun c => trialInput (head c)) := (funext query_eval) ▸ PhysicalPolynomial.affine query.compileAtCost source
  have attempt := input.follow ((CheckpointRetryAttempt.attempt_machine profile run admitted).on head)
  have keep : PhysicalPolynomial.Computes source source := PhysicalPolynomial.affine Expr.input.compileAtCost source
  let both c := frame (source c) (response run (head c))
  have last : PhysicalPolynomial.Computes both (fun c => choose.eval (both c)) :=
    PhysicalPolynomial.affine (input := raw) (output := raw) (f := choose.eval) choose.compileAtCost both
  have eqn : (fun c => choose.eval (both c)) = transition run := funext (choose_eval run)
  rw [eqn] at last
  exact (keep.frame attempt).follow last

def result (run : List Bool → List Bool) (s : SeededArgument) : List Reference → List Bool
  | [] => []
  | r::rs => if CheckpointWitnessHash.checked (emitted run (s,r)) then run (trialInput (s,r)) else result run s rs

def charge (p : Polynomial ℕ) (run : List Bool → List Bool) (s : SeededArgument) : List Reference → ℕ
  | [] => p.eval (source (s,[])).length + 1
  | r::rs => p.eval (source (s,r::rs)).length +
      if CheckpointWitnessHash.checked (emitted run (s,r)) then 1 else 2*(source (s,rs)).length+3 + charge p run s rs

theorem trace {m : PhysicalPolynomial.Machine} {p : Polynomial ℕ} {run : List Bool → List Bool}
    (one : ∀ c, PhysicalPolynomial.Runs m (source c) (transition run c) (p.eval (source c).length))
    (s : SeededArgument) (rs : List Reference) :
    PhysicalTapeLoop.Trace m (source (s,rs)) (result run s rs) (charge p run s rs) := by
  induction rs with
  | nil =>
    exact PhysicalTapeLoop.Trace.stop (one (s,[])).some
  | cons r rs ih =>
    have step := one (s,r::rs)
    cases hit : CheckpointWitnessHash.checked (emitted run (s,r)) with
    | true =>
      simp only [transition,done,List.isEmpty_cons,Bool.false_eq_true,ite_false,head,List.headD_cons,hit,ite_true] at step
      simpa only [result,charge,hit,ite_true] using PhysicalTapeLoop.Trace.stop step.some
    | false =>
      simp only [transition,done,List.isEmpty_cons,Bool.false_eq_true,ite_false,head,List.headD_cons,hit,tailSource,next,List.tail_cons] at step
      simpa only [result,charge,hit,Bool.false_eq_true,ite_false,Nat.add_assoc] using PhysicalTapeLoop.Trace.again step.some ih

theorem driver (profile : MachineProfile) (run : List Bool → List Bool)
    (admitted : profile.Admits (fun _ => 0) (fun x _ => run x)) :
    ∃ (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ), (∀ k, Finite (m.tm.Γ k)) ∧
      ∀ s rs, PhysicalPolynomial.Runs m (source (s,rs)) (result run s rs) (charge p run s rs) := by
  obtain ⟨m,p,finite,one⟩ := one_step profile run admitted
  refine ⟨PhysicalTapeLoop.machine m,p,?_,fun s rs => PhysicalTapeLoop.outputs m (trace one s rs)⟩
  rintro (k|u)
  · exact finite k
  · exact inferInstanceAs (Finite Bool)

noncomputable def per (p : Polynomial ℕ) := p + 2*Polynomial.X + 4

private theorem shrinking (s : SeededArgument) (r : Reference) (rs : List Reference) :
    (source (s,rs)).length < (source (s,r::rs)).length := by
  simp only [source,queue,FramedMSIS.frame_length]
  omega

theorem charge_le (p : Polynomial ℕ) (run : List Bool → List Bool) (s : SeededArgument) (rs : List Reference) :
    charge p run s rs ≤ (rs.length+1)*(per p).eval (source (s,rs)).length := by
  induction rs with
  | nil => simp [charge,per]; omega
  | cons r rs ih =>
    have smaller := shrinking s r rs
    have mono := BytePipeline.monotone_eval (per p) smaller.le
    have tail := ih.trans (Nat.mul_le_mul_left _ mono)
    change charge p run s rs ≤ (rs.length+1)*((per p).eval (source (s,r::rs)).length) at tail
    have rate : (per p).eval (source (s,r::rs)).length =
        p.eval (source (s,r::rs)).length + 2*(source (s,r::rs)).length+4 := by simp [per]
    rw [charge,List.length_cons,Nat.succ_mul (rs.length+1) ((per p).eval (source (s,r::rs)).length)]
    split <;> omega

open HistoryAdaptiveFork.ChosenFile CheckpointArgumentStateRecord

def references (refs : Seed → List Bool) : (n : ℕ) → Retry.Tape Seed n → List Reference
  | 0,_ => []
  | n+1,(w,t) => (w,refs w) :: references refs n t

theorem search_result (run : List Bool → List Bool) (s : SeededArgument) (refs : Seed → List Bool)
    (n : ℕ) (t : Retry.Tape Seed n) :
    let bytes := CheckpointArgumentKeyRequest.argument s.1
    let test := winsAt run s.2 bytes refs
    result run s (references refs n t) =
      ((Retry.search test n t).1.map fun w => run (comparisonTape s.2 w bytes (refs w))).getD [] := by
  intro bytes test
  have decoded : Kind14Arguments.decode bytes = some s.1.submission :=
    (Kind14Arguments.decode_iff ..).mpr ⟨s.1.args,rfl,s.1.valid⟩
  have same (w : Seed) : test w = CheckpointWitnessHash.checked (emitted run (s,w,refs w)) := by
    simp only [test,winsAt,decoded,Option.any_some]; rfl
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨w,t⟩ := t
    simp only [references,result,Retry.search,← same]
    cases test w <;> first | rfl | exact ih t

theorem search_cost (profile : MachineProfile) (run : List Bool → List Bool)
    (admitted : profile.Admits (fun _ => 0) (fun x _ => run x)) :
    ∃ (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ), (∀ k, Finite (m.tm.Γ k)) ∧
      ∀ (s : SeededArgument) (refs : Seed → List Bool) (n : ℕ) (t : Retry.Tape Seed n),
      let bytes := CheckpointArgumentKeyRequest.argument s.1
      let test := winsAt run s.2 bytes refs
      let rs := references refs n t
      let out := ((Retry.search test n t).1.map fun w => run (comparisonTape s.2 w bytes (refs w))).getD []
      PhysicalPolynomial.Runs m (source (s,rs)) out (charge p run s rs) ∧
        charge p run s rs ≤ (n+1)*(per p).eval (source (s,rs)).length := by
  obtain ⟨m,p,fin,exec⟩ := driver profile run admitted
  refine ⟨m,p,fin,?_⟩
  intro s refs n t bytes test rs out
  have len : ∀ k (u : Retry.Tape Seed k), (references refs k u).length = k := by
    intro k
    induction k with
    | zero => intro; rfl
    | succ k ih => intro u; obtain ⟨w,tape⟩ := u; simp [references,ih]
  have answer : result run s rs = out := search_result run s refs n t
  exact ⟨answer ▸ exec s rs,by simpa only [rs,len] using charge_le p run s rs⟩

open Finset Fintype
open scoped BigOperators Classical

private theorem search_hit (test : Seed → Bool) (n : ℕ) (t : Retry.Tape Seed n) (w : Seed)
    (h : (Retry.search test n t).1 = some w) : test w := by
  induction n with
  | zero => cases h
  | succ n ih =>
    obtain ⟨v,tail⟩ := t
    rw [Retry.search] at h
    split at h
    next hit => cases h; exact hit
    next => exact ih tail h

theorem search_failure (run : List Bool → List Bool) (s : SeededArgument) (refs : Seed → List Bool)
    (n : ℕ) (t : Retry.Tape Seed n) :
    let bytes := CheckpointArgumentKeyRequest.argument s.1
    let valid := checkedOutput s.2 bytes (result run s (references refs n t))
    (if valid then (0:ℝ) else 1) = Retry.miss (fun _ => false) (Retry.search (winsAt run s.2 bytes refs) n t).1 := by
  intro bytes valid
  have out := search_result run s refs n t
  change result run s (references refs n t) = ((Retry.search (winsAt run s.2 bytes refs) n t).1.map _).getD [] at out
  cases h : (Retry.search (winsAt run s.2 bytes refs) n t).1 with
  | none =>
    apply ite_eq_right
    rintro ⟨_,e,_,read,_⟩
    simp only [h,Option.map_none,Option.getD_none] at out
    rw [out] at read
    have empty : witnessRead [] = none := rfl
    rw [empty] at read
    cases read
  | some w =>
    apply ite_eq_left
    change checkedOutput s.2 bytes _
    simp only [h,Option.map_some,Option.getD_some] at out
    rw [out]
    exact (winsAt_iff run s.2 bytes refs w).mp (search_hit _ n t w h)

theorem matched_search :
    ∃ (control : ℕ) (time : Polynomial ℕ), ∀ width : ℕ,
      ∃ (run : List Bool → List Bool) (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ),
      (ClockedOutput.profile control (time.eval width) 0).Admits (fun _ => 0) (fun x _ => run x) ∧
      (∀ k, Finite (m.tm.Γ k)) ∧
      ∀ (s : SeededArgument) (refs : Seed → List Bool) (v : CheckpointCrossApplication.Label) (n : ℕ),
      let bytes := CheckpointArgumentKeyRequest.argument s.1
      CheckpointReferenceRetry.verifiedLabel s.2 bytes = some v →
      let rs (t : Retry.Tape Seed n) := references refs n t
      let out t := result run s (rs t)
      (∀ t, PhysicalPolynomial.Runs m (source (s,rs t)) (out t) (charge p run s (rs t))) ∧
      (𝔼 t : Retry.Tape Seed n, if checkedOutput s.2 bytes (out t) then (0:ℝ) else 1) ≤
        missedMatch width s.2 bytes refs v ^ n := by
  obtain ⟨control,time,available⟩ := retry_profile
  refine ⟨control,time,fun width => ?_⟩
  obtain ⟨run,profile,bound⟩ := available width
  obtain ⟨m,p,finite,exec⟩ := driver _ run profile
  refine ⟨run,m,p,profile,finite,?_⟩
  intro s refs v n bytes label rs out
  refine ⟨fun t => exec s (rs t),?_⟩
  calc
    _ = 𝔼 t : Retry.Tape Seed n, Retry.miss (fun _ => false) (Retry.search (winsAt run s.2 bytes refs) n t).1 :=
      Finset.expect_congr rfl fun t _ => search_failure run s refs n t
    _ ≤ _ := (bound s.2 bytes refs v n label).1

end ProtogaLattice.Exec.IVC.CheckpointRetryDriver
