import tests.Whiteout.PrivateLedger
import tests.Whiteout.BoundResult

/-! # Completeness and conditional privacy for the same registered verifier -/

namespace Whiteout.PrivateBoundary
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh Whiteout.Execution Whiteout.Privacy
open Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 Game.finite
noncomputable section

run_cmd do
  for m in [`PrivateCompletion,`PrivateTrial,`PrivateLedger,`BindingPCS,`BindingReplay,
      `BindingVerifier,`BoundPolicy,`SetupProfile,`BindingOpenings,`BoundResult] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Retry `Whiteout.Retry
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private structure Backend (Extra : Type) where
  setup : Loaded
  render : Render
  complete : Request → Game (Recorded Opening.Completion Extra)
  opening : PCS

variable {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)
    {Side Extra : Type} (b : Backend Extra)

private def prover : Procedure Extra := Procedure.mk b.setup policy b.render b.complete

private def verifier := direct (concrete b.setup policy) b.opening

private def retain : Option Bytes → Option Bytes
  | none => none
  | some bs => if Execution.verify r shape (verifier b) bs then some bs else none

private def Honest (src : Issuance Side) (bs : Bytes) : Prop :=
  ∃ (body : Packet.Body) (t : Trace) (pads : Slots E) (v : Reconstruction),
    let reg := registration r shape
    let c := honestClaim r shape body t
    let p := concrete b.setup policy
    prove r shape body.commitment body.payload.padCommitment (Issuance.witness src) pads =
      some (body.wire,t) ∧
    Packet.read reg bs = some body ∧ Replayed p reg c none v ∧
    pcsCheck b.opening body.payload (Reconstruction.point v) (Reconstruction.tag v) = true ∧
    Completion.check body.payload (assembled p c v) = true

variable (sim : PublicLaw Side) (src : Issuance Side)

private theorem complete_packet (lanes : PrivateLanes r)
    (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable (Issuance.witness src))
      r.profile.wVars) {bs : Bytes} (ok : Honest r shape b src bs) :
    Execution.verify r shape (verifier b) bs = true := by
  obtain ⟨body,t,pads,v,sent,parsed,channel,opened,terminal⟩ := ok
  exact packet_iff.mpr ⟨honestClaim r shape body t,v,
    (Execution.complete r shape lanes _ pads clear sent parsed).1,channel,opened,terminal⟩

private theorem checked_response {t : Prover} {ω : Oracle} {key : Key}
    (u : Checked r shape (native (concrete b.setup policy) b.opening) t ω key)
    (reliable : Reliable b.opening u.claim.body.payload (Reconstruction.point (runOf u))
      (Reconstruction.tag (runOf u))) : ResponseAt u :=
  response_at reliable

private def release := (output r shape (prover b) sim).map (retain r shape b)

private def present (v : Option Bytes) : ℝ := v.elim 0 (fun _ => 1)

private theorem conditioned {a s : Game (Option Bytes)} {ε failure : ℝ} (h : Close a s ε)
    (good : 1 - failure ≤ success a) (room : failure + ε < 1) :
    1 - (failure + ε) ≤ success s ∧ 0 < success s ∧
    ∀ f, Test f → |given a f - given s f| ≤ ε / (1 - failure) := by
  have diff : |success a - success s| ≤ ε :=
    h present (by rintro (_|x) <;> simp [present])
  have pos := (abs_nonneg _).trans diff
  have gap : 0 < 1 - failure := by linarith
  have lower : 1 - (failure + ε) ≤ success s := by linarith [le_abs_self (success a - success s)]
  have hs : 0 < success s := by linarith
  refine ⟨lower,hs,fun f hf => ?_⟩
  exact (h.condition (gap.trans_le good) hs f hf).trans
    (div_le_div_of_nonneg_left pos gap good)

variable {Ω : Type} [Fintype Ω] (μ : Retry.Law Ω) (a : Ω → Retry.Attempts Bytes)

private def returned : Game (Option Bytes) := ⟨Ω,μ,fun i => (a i).run⟩

private theorem returns {δ ε : ℝ} (hδ : 0 ≤ δ) (hε : 0 ≤ ε)
    (bounds : Retry.Bounds μ a δ ε) :
    1 - (δ * (1 + ε + ε^2) + ε^3) ≤ success (returned μ a) := by
  have eq : 1 - success (returned μ a) = μ.prob (fun i => (a i).run = none) := by
    rw [← μ.total]
    delta Privacy.success
    delta Game.mean returned Retry.Law.prob
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    change μ.weight i - μ.weight i * ((a i).run.elim 0 (fun _ => 1)) = _
    delta eventWeight
    cases e : (a i).run <;> simp [e]
  linarith only [eq,Retry.failure_probability_le hδ hε bounds]

private theorem release_law (draw : List (View Side Extra) → Game (View Side Extra))
    (model : Close (returned μ a) ((batch draw 3 []).map ledger) 0)
    (lanes : PrivateLanes r)
    (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable (Issuance.witness src))
      r.profile.wVars)
    (emitted : ∀ i, (a i).Checked (Honest r shape b src))
    (mask : ∀ x y z, Fresh (Issuance.square src x y z)) :
    Close (returned μ a) (release r shape b sim)
      (drift r shape (prover b) src draw 3 [] + cost3 r shape (prover b) sim src) := by
  have h := model.trans (persistent r shape (prover b) sim src draw mask)
  rw [zero_add] at h
  intro f hf
  have valid (i : Ω) : retain r shape b (a i).run = (a i).run := by
    cases e : (a i).run with
    | none => rfl
    | some bs =>
      have ok := complete_packet r shape b src lanes clear (Retry.returned_accepted (emitted i) e)
      rw [retain,ite_eq_left ok]
  have eq : ((returned μ a).map (retain r shape b)).mean f = (returned μ a).mean f := by
    rw [Game.map,Game.mean_bind]
    simp only [Game.mean_pure]
    simp only [Game.mean,returned,valid]
  rw [← eq]
  exact h.map (retain r shape b) f hf

private theorem verified_privacy (draw : List (View Side Extra) → Game (View Side Extra))
    (model : Close (returned μ a) ((batch draw 3 []).map ledger) 0)
    (lanes : PrivateLanes r)
    (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable (Issuance.witness src))
      r.profile.wVars)
    (emitted : ∀ i, (a i).Checked (Honest r shape b src))
    (mask : ∀ x y z, Fresh (Issuance.square src x y z))
    {δ ε : ℝ} (hδ : 0 ≤ δ) (hε : 0 ≤ ε) (bounds : Retry.Bounds μ a δ ε) :
    let d := drift r shape (prover b) src draw 3 [] + cost3 r shape (prover b) sim src
    let abort := δ * (1 + ε + ε^2) + ε^3
    abort + d < 1 →
      1 - (abort + d) ≤ success (release r shape b sim) ∧ 0 < success (release r shape b sim) ∧
      ∀ f, Test f → |given (returned μ a) f - given (release r shape b sim) f| ≤ d / (1 - abort) :=
  conditioned (release_law r shape b sim src μ a draw model lanes clear emitted mask)
    (returns μ a hδ hε bounds)

end
end Whiteout.PrivateBoundary
