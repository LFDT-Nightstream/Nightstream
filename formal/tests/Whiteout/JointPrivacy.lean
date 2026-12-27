import tests.Whiteout.Prover
import tests.Whiteout.HistoryPrivacy

namespace Whiteout.Execution
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh Privacy Retry
attribute [local instance] Circuit.fact_nonSquare_v1 Privacy.Game.finite
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

abbrev Header := ByteArray × ByteArray
abbrev PublicRounds := Option (Slots E × Trace)

structure AttemptView (α : Type) where
  commitments : Header
  rounds : PublicRounds
  outcome : Attempt α

variable {α : Type} {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)

def actualView (W : ℕ → ZMod Q) (commit : Slots E → Game Header)
    (finish : Slots E → Header → PublicRounds → Game (Attempt α)) : Game (AttemptView α) :=
  Game.uniform fun pads => (commit pads).bind fun h =>
    let sent := prove r shape h.1 h.2 W pads
    (finish pads h sent).map (AttemptView.mk h sent)

def simulatedView (commit : Game Header)
    (finish : Header → PublicRounds → Game (Attempt α)) : Game (AttemptView α) :=
  commit.bind fun h => Game.uniform fun wire : Slots E =>
    let sent := ((session r shape h.1 h.2).read wire).map (wire, ·)
    (finish h sent).map (AttemptView.mk h sent)

private theorem swap {A B : Type} [Fintype A] (g : Game B) (f : A → B → ℝ) :
    average (fun x => g.mean (f x)) = g.mean (fun y => average (fun x => f x y)) := by
  simp only [average,Game.mean,← mul_div_assoc,← Finset.sum_div,Finset.mul_sum]
  exact congrArg (fun v : ℝ => v / Fintype.card A) (Finset.sum_comm
    (f := fun x t => g.coins.weight t * f x (g.out t)))

structure Simulation (W : ℕ → ZMod Q)
    (commit : Slots E → Game Header) (headers : Game Header)
    (real : Slots E → Header → PublicRounds → Game (Attempt α))
    (sim : Header → PublicRounds → Game (Attempt α)) where
  hide : Slots E → ℝ
  tail : Slots E → Header → ℝ
  hidden : ∀ pads, Close (commit pads) headers (hide pads)
  residual : ∀ pads h, let sent := prove r shape h.1 h.2 W pads
    Close (real pads h sent) (sim h sent) (tail pads h)

variable {r shape} {W : ℕ → ZMod Q} {commit : Slots E → Game Header} {headers : Game Header}
  {real : Slots E → Header → PublicRounds → Game (Attempt α)}
  {sim : Header → PublicRounds → Game (Attempt α)}

def Simulation.loss (s : Simulation r shape W commit headers real sim) :=
  average (fun pads => (commit pads).mean (s.tail pads) + s.hide pads)

theorem Simulation.joint (s : Simulation r shape W commit headers real sim) :
    Close (actualView r shape W commit real) (simulatedView r shape headers sim) s.loss := by
  intro test ht
  let see := fun h sent => ((sim h sent).map (AttemptView.mk h sent)).mean test
  let ideal := fun pads h => see h (prove r shape h.1 h.2 W pads)
  have order : (simulatedView r shape headers sim).mean test =
      average (fun pads => headers.mean (ideal pads)) := by
    rw [simulatedView,Game.mean_bind,swap]
    apply congrArg headers.mean
    funext h
    rw [Game.mean_uniform]
    exact (issue_uniform shape r.split.group r.weights (publicTable r) (session r shape h.1 h.2)
      (RegisteredLanes.embedTable W) (see h)).symm
  rw [actualView,Game.mean_uniform,order]
  unfold Simulation.loss average
  rw [← sub_div,abs_div,abs_of_nonneg (Nat.cast_nonneg (Fintype.card (Slots E)) : (0 : ℝ) ≤ _),
    ← Finset.sum_sub_distrib]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro pads _
  let hybrid := fun h =>
    let sent := prove r shape h.1 h.2 W pads
    (sim h sent).map (AttemptView.mk h sent)
  have bound := (s.hidden pads).bind (l := hybrid) (e := s.tail pads)
    (fun h => (s.residual pads h).map (AttemptView.mk h (prove r shape h.1 h.2 W pads))) test ht
  rw [Game.mean_bind headers] at bound
  exact bound

def observeAttempt (tail : Game (List (AttemptView α))) (view : AttemptView α) :=
  match view.outcome with
  | .retryable => tail.map (view :: ·)
  | _ => Game.pure [view]

def observedTrials (trial : Game (AttemptView α)) : ℕ → Game (List (AttemptView α))
  | 0 => Game.pure []
  | k + 1 => trial.bind (observeAttempt (observedTrials trial k))

def retryRate (trial : Game (AttemptView α)) :=
  trial.mean (fun view => again view.outcome)

private theorem next_observation {a b : Game (AttemptView α)} {ε δ : ℝ} (h : Close a b ε)
    {l t : Game (List (AttemptView α))} (later : Close l t δ) :
    Close (a.bind (observeAttempt l)) (b.bind (observeAttempt t)) (retryRate a * δ + ε) := by
  rw [show retryRate a * δ = a.mean (fun v => again v.outcome * δ) by
    simp only [retryRate,Game.mean,Finset.sum_mul,mul_assoc]]
  apply h.bind
  intro v
  cases e : v.outcome with
  | retryable => simpa [observeAttempt,e,again] using later.map (v :: ·)
  | success | fatal => simp only [observeAttempt,e,again,zero_mul]; exact Close.refl _

theorem Simulation.with_retries (s : Simulation r shape W commit headers real sim)
    {δ : ℝ} (actual : Game (List (AttemptView α)))
    (shared : Close actual (observedTrials (actualView r shape W commit real) 3) δ) :
    let p := retryRate (actualView r shape W commit real)
    Close actual (observedTrials (simulatedView r shape headers sim) 3)
      (δ + (1 + p + p^2) * s.loss) := by
  let p := retryRate (actualView r shape W commit real)
  have step := next_observation s.joint
    (next_observation s.joint (next_observation s.joint (Close.refl (.pure []))))
  dsimp only
  rw [show (1 + p + p^2) * s.loss = p * (p * (p * 0 + s.loss) + s.loss) + s.loss by ring]
  exact shared.trans step

end
end Whiteout.Execution
