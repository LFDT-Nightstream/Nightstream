import tests.Whiteout.StepBinding
import tests.Whiteout.StepCheck

/-! # Pointwise comparison for the concrete integer loop on one shared oracle -/

namespace Whiteout.StepKernel
open ProtogaLattice.RoK Whiteout.Privacy Whiteout.FiatShamir Whiteout.Native
open scoped Classical
noncomputable section

run_cmd do
  for m in [`StepCheck,`StepWords,`StepChart,`StepGram,`StepResponse,`StepMessage,`StepAccess,
      `StepBinding,`StepCap,`CoinKernel,`CoinShared,`CoinTape,`CoinForget,`LawNonce] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {V X : Type} {q b : ℕ} (p : Channel V X q b) (w : V → Witness)
    (f : X → ℝ) (hf : Test f)

private def experiment :=
  average fun ω => runReal (typed (fun v (c : Tape) => issue p w v c.1))
    (drawTape 64) (filtered w) (watch (context p) (visible p w) f hf)
    256 32 ((Channel.prior p).run ω) ω

private theorem transport (ok : HonestAt p w) :
    |experiment p w f hf -
      ((pair (context p)).bind fun r => publish (context p) r
        (visible p w ((Channel.prior p).run r.1) r.2)).mean f| ≤
      charge q b + 1/2^144 := by
  delta experiment
  rw [filter_eq]
  exact kernel (context p) (visible p w) (fusedRun p w ok) f hf

private structure AlignedAt (r : V → Vec slices) (e : ExtRing) : Prop where
  honest : HonestAt p w
  pad : ∀ v, blind (Channel.statement p v) (w v) = e
  fixed : ∀ v, Radical (Channel.statement p v) (secret (w v) - r v)

private def post (r : V → Vec slices) (e : ExtRing) :=
  (pair (context p)).bind fun o =>
    let v := (Channel.prior p).run o.1
    publish (context p) o (e + correction (Channel.statement p v) (r v) o.2)

private theorem bound (r : V → Vec slices) (e : ExtRing) (ok : AlignedAt p w r e) :
    |experiment p w f hf - (post p r e).mean f| ≤ charge q b + 1/2^144 := by
  have eq : visible p w =
      fun v o => e + correction (Channel.statement p v) (r v) o :=
    funext fun v => separate _ _ _ e (ok.pad v) (ok.fixed v)
  have h := transport p w f hf ok.honest
  rw [eq] at h
  exact h

private theorem supported {A : Type} (g : Game A) {a b : A → ℝ} {e : ℝ}
    (le : ∀ t, |a (g.out t) - b (g.out t)| ≤ e) : |g.mean a - g.mean b| ≤ e := by
  let : Fintype g.tape := g.finite
  refine le_trans ?_ (g.mean_const e).le
  delta Game.mean
  rw [← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun t _ => ?_)
  rw [← mul_sub,abs_mul,abs_of_nonneg (g.coins.nonneg t)]
  exact mul_le_mul_of_nonneg_left (le t) (g.coins.nonneg t)

end
end Whiteout.StepKernel
