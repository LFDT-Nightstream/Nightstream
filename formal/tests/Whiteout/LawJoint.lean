import tests.Whiteout.LawPad
import tests.Whiteout.LawTransport

/-! # Accepted joint response, counted retries and the programmed Sigma view -/

namespace Whiteout.LawJoint
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open Whiteout.FiatShamir Whiteout.Privacy Whiteout.Retry Whiteout.Execution
open Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

run_cmd do
  for m in [`PrivateAttempts,`PrivateCompletion,`PrivateInput,`LawGeometry,`LawNonce,
      `LawTransport,`LawPad,`BindingLift] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteExt

private abbrev LiftResponse := Nonce × Signed
private abbrev Selected := Recorded (Ticket × LiftResponse) ℕ
private abbrev View := Out 1280 × Recorded (Answer × FiatShamir.Prefix × Oracle) ℕ

private def answer (t : Ticket) (p : LiftResponse) (e : ExtRing) : Answer :=
  Answer.mk t.1 p.1 t.2.2 p.2 e

private def capped (keep : OracleLabel.Label → Finset LiftResponse) (t : Ticket) : Finset LiftResponse :=
  (keep t.2.2).filter fun p => liftCheck (respond t) p.1 = true

private theorem checked (keep : OracleLabel.Label → Finset LiftResponse) {t : Ticket} {p : LiftResponse}
    (mem : p ∈ capped keep t) (ω : Oracle) (a : FiatShamir.Prefix) :
    let r := program ω a t (some a)
    (raw r).1 = false ∧ (raw r).2.2 = t.2.2 ∧ liftCheck r p.1 = true := by
  classical
  have pass := (programmed ω a t).1
  refine ⟨pass.1,pass.2,?_⟩
  delta program
  rw [Function.update_self]
  exact (Finset.mem_filter.mp mem).2

private def report (ω : Oracle) (rebuild : Out 1280 → Answer → FiatShamir.Prefix)
    (u : Out 1280) (x : Selected) (e : ExtRing) : Game View :=
  Game.pure (u,⟨match x.outcome with
    | .fatal => .fatal
    | .retryable => .retryable
    | .success (t,p) =>
      let v := answer t p e
      let a := rebuild u v
      .success (v,a,program ω a t),x.visible⟩)

variable {L : Type} (keep : OracleLabel.Label → Finset LiftResponse) (n : OracleLabel.Label → ℕ)
    (target : OracleLabel.Label → LiftResponse → ℝ)
    (positive : ∀ l z, 0 ≤ target l z) (total : ∀ l, ∑' z, target l z = 1)

private def selectIdeal : Game Selected :=
  inner (idealTrial (search 256) (capped keep) (fun t => n t.2.2) (fun t => target t.2.2)
    (fun t => positive t.2.2) (fun t => total t.2.2)) 32

private def selectReal
    (plan : Plan L (fun t : Ticket => n t.2.2) (fun t => target t.2.2)) : Game Selected :=
  inner (trial (search 256) (capped keep) plan
    (fun t => positive t.2.2) (fun t => total t.2.2)) 32

private theorem joint_response
    (plan : Out 1280 → ExtRing → Plan L (fun t : Ticket => n t.2.2) (fun t => target t.2.2))
    (cross : Out 1280 → Selected → ExtRing)
    (ω : Oracle) (rebuild : Out 1280 → Answer → FiatShamir.Prefix) (see : View → ℝ) :
    (Game.uniform fun p : Out 1408 =>
      let a := splitPad p
      (selectReal keep n target positive total (plan a.1 a.2)).bind fun x =>
        report ω rebuild a.1 x (a.2 + cross a.1 x)).mean see =
    (Game.uniform fun u => (selectIdeal keep n target positive total).bind fun x =>
      Game.uniform fun e => report ω rebuild u x e).mean see := by
  have same (u : Out 1280) (e : ExtRing) :
      selectReal keep n target positive total (plan u e) = selectIdeal keep n target positive total := by
    delta selectReal selectIdeal
    rw [trial_eq_ideal]
  refine Eq.trans ?_ (separation (fun _ => selectIdeal keep n target positive total) cross
    (report ω rebuild) see)
  rw [Game.mean_uniform,Game.mean_uniform]
  apply congrArg average
  funext a
  dsimp only
  rw [same]

end
end Whiteout.LawJoint
