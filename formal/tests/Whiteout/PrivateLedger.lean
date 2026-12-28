import tests.Whiteout.PrivateAttempts
import tests.Whiteout.PrivateTrial

/-! # Privacy of retries, failure and the successful ledger packet -/

namespace Whiteout.PrivateLedger
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh Whiteout.Execution Whiteout.Privacy
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

run_cmd do
  for m in [`PrivateCompletion,`PrivateLaw,`PrivateTrial,`PrivateAttempts] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.JointPrivacy `Whiteout.Execution
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)
    {Side Extra : Type} (k : Procedure Extra)

private theorem image_cost (sim : PublicLaw Side) (src : Issuance Side)
    (a : Early) (l : Late) (g : Mask)
    {D : Type} [AddCommGroup D] [Fintype D] (noise : Game D)
    (message : D) (publish : D → Images)
    (realLaw : Close (Issuance.images src a l g) (noise.map fun x => publish (message+x)) 0)
    (publicLaw : Close (Game.uniform fun x => Game.pure (publish x)) (PublicLaw.images sim) 0) :
    deficit (Issuance.images src a l g) (PublicLaw.images sim) ≤
      deficit noise (Game.uniform Game.pure) := by
  apply minimal
  have h := (realLaw.trans (hide_images noise message publish)).trans publicLaw
  rwa [zero_add,add_zero] at h

private theorem inner_cost (sim : PublicLaw ℕ) (src : Issuance ℕ)
    (a : Early) (l : Late) (g : Mask) (x : Images)
    {H : Type} (hidden : Game H) (one : H → Game (Retry.Attempt Answer))
    (ideal : Game (Retry.Attempt Answer))
    (realLaw : Close (Issuance.answers src a l g x) (hidden.bind fun h => inner (one h) 32) 0)
    (publicLaw : Close (inner ideal 32) (PublicLaw.answers sim x (rounds r shape k src a x)
      (wires r shape k src a l x) (Issuance.square src a l x g)) 0) :
    responseLoss r shape k sim src a l g x ≤ budget hidden one ideal 32 := by
  delta responseLoss
  apply minimal
  simpa only [zero_add,add_zero] using (realLaw.trans (shared hidden one ideal 32)).trans publicLaw

private def ledger (xs : List (View Side Extra)) : Option Bytes :=
  traceResult (xs.map fun v => v.record.outcome)

private def history (trial : Game (View Side Extra)) := observedTrials trial 3

private theorem wrapper_mean (t : Game (View Side Extra)) (f : Option Bytes → ℝ) :
    ((history t).map ledger).mean f = (wrapper (t.map fun v => v.record.outcome)).mean f := by
  let step := fun rest => t.bind (observeAttempt rest)
  let next := fun rest => Privacy.step (t.map fun v => v.record.outcome) rest
  have same (a : Game (List (View Side Extra))) (b : Game (Option Bytes))
      (ih : a.mean (fun xs => f (ledger xs)) = b.mean f) :
      (step a).mean (fun xs => f (ledger xs)) = (next b).mean f := by
    simp only [step,next,Privacy.step,Game.map,Game.mean_bind,Game.mean_pure]
    apply congrArg t.mean
    funext v
    cases h : v.record.outcome <;>
      simp only [observeAttempt,h,Game.map,Game.mean_pure,Game.mean_bind,Privacy.next,
        ledger,traceResult,List.map_cons,List.map_nil,List.foldr_cons,
        Retry.Attempt.result]
    exact ih
  rw [Game.map,Game.mean_bind]
  simp only [Game.mean_pure]
  exact same _ _ (same _ _ (same (.pure []) (.pure none) (by rw [Game.mean_pure,Game.mean_pure]; rfl)))

variable (sim : PublicLaw Side) (src : Issuance Side)

private def cost3 :=
  let p := retryRate (actual r shape k src)
  (1 + p + p^2) * loss r shape k sim src

private theorem observed_three (mask : ∀ a l x, Fresh (Issuance.square src a l x)) :
    Close (history (actual r shape k src)) (history (simulate r shape k sim))
      (cost3 r shape k sim src) := by
  have h := trial r shape k sim src mask
  have seq := next_observation h (next_observation h (next_observation h (Close.refl (.pure []))))
  let d := loss r shape k sim src
  let p := retryRate (actual r shape k src)
  change Close _ _ ((1 + p + p^2) * d)
  rw [show (1 + p + p^2) * d = p * (p * (p * 0 + d) + d) + d by ring]
  exact seq

private def output := (history (simulate r shape k sim)).map ledger

private def batch (draw : List (View Side Extra) → Game (View Side Extra)) :
    ℕ → List (View Side Extra) → Game (List (View Side Extra)) :=
  Nat.rec (motive := fun _ => List (View Side Extra) → Game (List (View Side Extra)))
    (fun _ => .pure []) fun _ rest prev => (draw prev).bind fun v =>
      observeAttempt (rest (v :: prev)) v

private def drift (draw : List (View Side Extra) → Game (View Side Extra)) :
    ℕ → List (View Side Extra) → ℝ :=
  Nat.rec (motive := fun _ => List (View Side Extra) → ℝ) (fun _ => 0) fun _ rest prev =>
    (draw prev).mean (fun v => again v.record.outcome * rest (v :: prev)) +
      deficit (draw prev) (actual r shape k src)

private theorem shared_history (draw : List (View Side Extra) → Game (View Side Extra))
    (n : ℕ) (prev : List (View Side Extra)) :
    Close (batch draw n prev) (observedTrials (actual r shape k src) n)
      (drift r shape k src draw n prev) := by
  induction n generalizing prev with
  | zero => exact Close.refl _
  | succ n ih =>
    change Close ((draw prev).bind fun v => observeAttempt (batch draw n (v :: prev)) v) _
      ((draw prev).mean (fun v => again v.record.outcome * drift r shape k src draw n (v :: prev)) +
        deficit (draw prev) (actual r shape k src))
    refine (joint (draw prev) (actual r shape k src)).bind
      (l := observeAttempt (observedTrials (actual r shape k src) n)) ?_
    intro v
    cases h : v.record.outcome with
    | retryable => simpa [observeAttempt,h,again] using (ih (v :: prev)).map (v :: ·)
    | fatal | success _ => simp only [observeAttempt,h,again,zero_mul]; exact Close.refl _

private theorem persistent (draw : List (View Side Extra) → Game (View Side Extra))
    (mask : ∀ a l x, Fresh (Issuance.square src a l x)) :
    Close ((batch draw 3 []).map ledger) (output r shape k sim)
      (drift r shape k src draw 3 [] + cost3 r shape k sim src) :=
  ((shared_history r shape k src draw 3 []).trans (observed_three r shape k sim src mask)).map ledger

private theorem packet_law (mask : ∀ a l x, Fresh (Issuance.square src a l x)) :
    Close ((history (actual r shape k src)).map ledger) (output r shape k sim)
      (cost3 r shape k sim src) :=
  (observed_three r shape k sim src mask).map ledger

private def OnSuccess (a b : Game (Option Bytes)) (ε : ℝ) :=
  0 < success a → 0 < success b → ∀ f, Test f → |given a f - given b f| ≤ ε / success a

private theorem accepted (mask : ∀ a l x, Fresh (Issuance.square src a l x)) :
    OnSuccess ((history (actual r shape k src)).map ledger) (output r shape k sim)
      (cost3 r shape k sim src) :=
  (packet_law r shape k sim src mask).condition

private theorem two_sources (other : Issuance Side)
    (left : ∀ a l x, Fresh (Issuance.square src a l x))
    (right : ∀ a l x, Fresh (Issuance.square other a l x)) :
    Close (history (actual r shape k src)) (history (actual r shape k other))
      (cost3 r shape k sim src + cost3 r shape k sim other) := by
  apply (observed_three r shape k sim src left).trans
  intro f hf
  rw [abs_sub_comm]
  exact observed_three r shape k sim other right f hf

end
end Whiteout.PrivateLedger
