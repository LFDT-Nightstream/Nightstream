import tests.Whiteout.CoinErase
import tests.Whiteout.LawJoint

/-! # Shared Sigma table at the typed packet prefix -/

namespace Whiteout.CoinAddress
open ProtogaLattice.RoK Whiteout.Privacy Whiteout.FiatShamir Whiteout.Retry
open scoped Classical
noncomputable section

run_cmd do
  for m in [`BindingLift,`LawNonce,`LawJoint,`CoinErase] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def lastNonce (p : Prefix) : Nonce := p.2.2.2.2.2.2.2

private theorem packet (c : Whiteout.Packet.Claim) :
    lastNonce (address c) = c.body.payload.sigma.attempt := rfl

variable {V : Type} (build : V → Nonce → Prefix)
    (post : V → Attempt Ticket → OracleComp Key Reply ℝ)
    (prior : OracleComp Key Reply V)

private def keyAt (v : V) (n : Nonce) : Key := some (build v n)

private theorem separate (written : ∀ v n, lastNonce (build v n) = n)
    (v : V) : Function.Injective (keyAt build v) := by
  intro a b h
  exact (written v a).symm.trans ((congrArg lastNonce (Option.some.inj h)).trans (written v b))

private def published (v : V) (ω : Oracle) (t : Ticket) :=
  (post v (.success t)).run (program ω (build v t.1) t)

private theorem first_good (written : ∀ v n, lastNonce (build v n) = n)
    {q r : ℕ} (bound : prior.QueryBound q) (aux : ∀ v x, (post v x).QueryBound r)
    (test : ∀ v x, Test (post v x).run) :
    |average (fun ω => realOnce (keyAt build) post 256 (prior.run ω) ω) -
      average (fun ω => (1/2 : ℝ)^256 * (post (prior.run ω) .fatal).run ω +
        (1 - (1/2 : ℝ)^256) * average (published build post (prior.run ω) ω))| ≤
      256 * (q + (r : ℝ) + 256) / 2^256 := by
  have h := only_selected (keyAt build) post prior (separate build written) bound aux test 256
  have eq (ω : Oracle) : (search 256).mean (release (keyAt build) post (prior.run ω) ω) =
      (1/2 : ℝ)^256 * (post (prior.run ω) .fatal).run ω +
        (1 - (1/2 : ℝ)^256) * average (published build post (prior.run ω) ω) := by
    rw [law]
    rfl
  rw [funext eq] at h
  push_cast at h
  exact h

private theorem recovers (keep : OracleLabel.Label → Finset LiftResponse) (v : V)
    (t : Ticket) (p : LiftResponse) (mem : p ∈ capped keep t) (ω : Oracle) :
    let table := program ω (build v t.1) t
    let r := table (keyAt build v t.1)
    (raw r).1 = false ∧ (raw r).2.2 = t.2.2 ∧ liftCheck r p.1 = true ∧
      ∀ b, b ≠ keyAt build v t.1 → table b = ω b := by
  obtain ⟨a,b,c⟩ := checked keep mem ω (build v t.1)
  exact ⟨a,b,c,(programmed ω (build v t.1) t).2⟩

end
end Whiteout.CoinAddress
