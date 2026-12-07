import ProtogaLattice.Proofs.History.Checkpoint.Replay.QueueMaker

/-! # Failure of the generated reference search at the original verified label -/

namespace ProtogaLattice.Exec.IVC.CheckpointGeneratedSearch
open AdaptiveFoldGame Protocols.IVC Kind14History HistoryAdaptiveFork.ChosenFile
open CheckpointArgumentStateRecord
open CheckpointArgumentKeyRequest (Checked argument)
open Finset Fintype
open scoped BigOperators Classical

def seeds : (n : ℕ) → Retry.Tape Seed n → List Seed
  | 0,_ => []
  | n+1,(w,t) => w :: seeds n t

theorem size (n : ℕ) (t : Retry.Tape Seed n) : (seeds n t).length = n := by
  induction n with
  | zero => rfl
  | succ n ih => obtain ⟨w,t⟩ := t; simp [seeds,ih]

theorem entries (refs : Seed → List Bool) (n : ℕ) (t : Retry.Tape Seed n) :
    (seeds n t).map (fun w => (w,refs w)) = CheckpointRetryDriver.references refs n t := by
  induction n with
  | zero => rfl
  | succ n ih => obtain ⟨w,t⟩ := t; simp [seeds,CheckpointRetryDriver.references,ih]

variable {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits)

def differs (emitter : List Bool → List Bool) (z : Seed) (n : ℕ)
    (output : (Fin (bits 256) → Bool) → Retry.Tape Seed n → List Bool)
    (t : Fin (bits 256) → Bool) (u : Retry.Tape Seed n) : Prop :=
  ∃ s : Checked, argument s = produced A t z ∧ output t u ≠
    CheckpointRetryDriver.result emitter (s,z) (CheckpointRetryDriver.references (produced A t) n u)

noncomputable def failure (z : Seed) (bytes out : List Bool) : ℝ :=
  if CheckpointReferenceRetry.verifiedLabel z bytes ≠ none ∧ ¬checkedOutput z bytes out then 1 else 0

private theorem transfer (emitter : List Bool → List Bool) (z : Seed) (n : ℕ)
    (out : (Fin (bits 256) → Bool) → Retry.Tape Seed n → List Bool)
    (t : Fin (bits 256) → Bool) (u : Retry.Tape Seed n) :
    let bytes := produced A t z
    let ideal := Retry.miss (fun _ => false) (Retry.search (winsAt emitter z bytes (produced A t)) n u).1
    failure z bytes (out t u) ≤ (if differs A emitter z n out t u then (1:ℝ) else 0) +
      (if CheckpointReferenceRetry.verifiedLabel z bytes ≠ none then ideal else 0) := by
  intro bytes ideal
  unfold failure
  cases label : CheckpointReferenceRetry.verifiedLabel z bytes with
  | some v =>
    obtain ⟨s,decoded,_⟩ := Option.bind_eq_some_iff.mp label
    obtain ⟨args,wire,valid⟩ := (Kind14Arguments.decode_iff bytes s).mp decoded
    let original : Checked := ⟨args,s,valid⟩
    have input : argument original = bytes := wire
    have miss := CheckpointRetryDriver.search_failure emitter (original,z) (produced A t) n u
    change (if checkedOutput z (argument original) _ then (0:ℝ) else 1) = _ at miss
    simp only [input] at miss
    change (if checkedOutput z bytes _ then (0:ℝ) else 1) = ideal at miss
    simp only [ne_eq,Option.some_ne_none,not_false_eq_true,true_and,ite_true]
    by_cases diff : differs A emitter z n out t u
    · simp only [diff,ite_true,← miss]
      split <;> split <;> norm_num
    · have same : out t u = CheckpointRetryDriver.result emitter (original,z)
          (CheckpointRetryDriver.references (produced A t) n u) :=
        Classical.byContradiction fun ne => diff ⟨original,input,ne⟩
      simp only [diff,ite_false,zero_add,←miss,same]
      split <;> simp_all
  | none => simp; split <;> norm_num

noncomputable def residual (width : ℕ) (z : Seed)
    (n : ℕ) (t : Fin (bits 256) → Bool) : ℝ :=
  let bytes := produced A t z
  match CheckpointReferenceRetry.verifiedLabel z bytes with
  | some v => missedMatch width z bytes (produced A t) v ^ n
  | none => 0

theorem matched {budget : Polynomial ℕ} (S : ExpectedTime budget bits A) (width n extra limit : ℕ) :
    ∃ (m : PhysicalPolynomial.Machine) (p q : Polynomial ℕ) (produce check : List Bool → List Bool),
    (∀ k, Finite (m.tm.Γ k)) ∧ ∀ z : Seed,
    let order (u : Retry.Tape Seed n) := z :: seeds n u
    let built (t : Fin (bits 256) → Bool) u := CheckpointRetryDriver.queue
      ((order u).map (CheckpointQueueMaker.entry produce (List.ofFn t)))
    let out t u := check (built t u)
    (∀ t u, PhysicalPolynomial.Runs m (CheckpointQueueMaker.input (List.ofFn t) (order u)) (out t u)
      (CheckpointQueueMaker.charge p produce (List.ofFn t) (order u).reverse [] +
        q.eval (built t u).length + 2*(built t u).length+4)) ∧
    (𝔼 t, 𝔼 u, failure z (produced A t z) (out t u)) ≤
      (((n+1)*budget.eval 256 : ℕ) : ℝ)/(limit+1) +
      ((2*controlSize S.machine.tm*(n+1)*budget.eval 256 : ℕ) : ℝ)/(extra+1) +
      𝔼 t, residual A width z n t := by
  obtain ⟨_,_,avail⟩ := retry_profile
  obtain ⟨emitter,admitted,miss⟩ := avail width
  obtain ⟨m,p,q,produce,check,fin,exec⟩ := CheckpointQueueMaker.pipeline A S _ emitter admitted n extra limit
  refine ⟨m,p,q,produce,check,fin,?_⟩
  intro z order built out
  refine ⟨fun t u => (exec z (seeds n u) (size n u)).1 t,?_⟩
  let error (t : Fin (bits 256) → Bool) (u : Retry.Tape Seed n) : ℝ :=
    if differs A emitter z n out t u then 1 else 0
  let ideal (t : Fin (bits 256) → Bool) (u : Retry.Tape Seed n) : ℝ :=
    if CheckpointReferenceRetry.verifiedLabel z (produced A t z) ≠ none then
      Retry.miss (fun _ => false) (Retry.search (winsAt emitter z (produced A t z) (produced A t)) n u).1 else 0
  have machineLoss (u : Retry.Tape Seed n) : (𝔼 t, error t u) ≤
      (((n+1)*budget.eval 256 : ℕ) : ℝ)/(limit+1) + ((2*controlSize S.machine.tm*(n+1)*budget.eval 256 : ℕ) : ℝ)/(extra+1) := by
    simpa only [error,differs,←entries] using (exec z (seeds n u) (size n u)).2
  have idealLoss (t : Fin (bits 256) → Bool) : (𝔼 u, ideal t u) ≤ residual A width z n t := by
    cases label : CheckpointReferenceRetry.verifiedLabel z (produced A t z) with
    | some v => simpa [ideal,residual,label] using (miss z (produced A t z) (produced A t) v n label).1
    | none => simp [ideal,residual,label]
  have avg := expect_le_expect (s := univ) fun t _ =>
    expect_le_expect (s := univ) fun u _ => transfer A emitter z n out t u
  change (𝔼 t, 𝔼 u, failure z (produced A t z) (out t u)) ≤ (𝔼 t, 𝔼 u, (error t u + ideal t u)) at avg
  simp_rw [expect_add_distrib] at avg
  apply avg.trans
  rw [expect_comm (f := error)]
  exact add_le_add (expect_le univ_nonempty fun u _ => machineLoss u) (expect_le_expect fun t _ => idealLoss t)

end ProtogaLattice.Exec.IVC.CheckpointGeneratedSearch
