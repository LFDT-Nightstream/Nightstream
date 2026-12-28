import tests.Whiteout.CoinSystem
import tests.Whiteout.CoinTape

/-! # Salted create with a fixed challenge-independent reference sampler -/

namespace Whiteout.CoinCreate
open Whiteout.Privacy Whiteout.Native
noncomputable section

run_cmd do
  for m in [`CoinTape,`CoinSystem,`CoinKernel,`CoinRows,`CoinAddress,`CoinForget,`CoinShared,
      `LawNonce,`LawTransport,`LawGeometry,`LawCreate,`LawSchedule,`LawSalt,`LawOrdered] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hide := if m == `LawCreate then [`create] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hide :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinTape `Whiteout.CoinTape
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `StartPair (ns ++ `Pair) :: s.openDecls }

attribute [local instance] finiteRing
variable {K X V Y L : Type} {q b : ℕ}

private structure Instance (L : Type) (u : Public V Y X q b)
    (e : V → Result Y → ExtRing) where
  plan : V → Plan L (Public.n u) (Public.target u)
  data : ∀ v, Data (plan v)
  first : V → StartPair → ℕ → Nonce → Whiteout.FiatShamir.Prefix
  written : ∀ v a k i, lastNonce (first v a k i) = i
  binds : ∀ v (c : Tape) k t y,
    clip (Public.cap u) (fun w => response (plan w) (data w)) v c t = some y →
    image u e v (k+1) t y = some (first v c.1 k t.1)

private def run {u : Public V Y X q b} {e : V → Result Y → ExtRing}
    (a : Instance L u e) : Run Tape L u e :=
  Run.mk a.plan a.data (fun v c => a.first v c.1) (sampleTape 64)
    (fun v => response (a.plan v) (a.data v))
    (fun v => realize (a.plan v) (a.data v) (Public.limit u)) (fun v c => a.written v c.1)
    a.binds

private theorem reference (p : SaltLayout K X) (pub : K → X → Out 1280 → Public V Y X q b)
    (cross : K → X → Out 1280 → V → Result Y → ExtRing)
    (setup : Game K) (start : K → Game X)
    (a : ∀ k x u e, Instance L (pub k x u) (shift cross k x u e))
    (outer : ∀ i, Marginal setup (Draw.key (SaltLayout.outer p i)))
    (residual : Marginal setup (Draw.key (SaltLayout.residual p)))
    (pad : Marginal setup (Draw.key (SaltLayout.pad p)))
    (f : K × X → ℝ) (hf : Test f) :
    |score p pub cross setup start (fun k x u e => run (a k x u e)) f hf -
      (startRun p setup start Step.ideal (simulator p pub)).mean f| ≤
      charge q b + 1/2^144 + 1/2^317 :=
  create p pub cross setup start (fun k x u e => run (a k x u e)) outer residual pad f hf

end
end Whiteout.CoinCreate
