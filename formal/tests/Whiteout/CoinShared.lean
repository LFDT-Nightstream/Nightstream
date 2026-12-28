import tests.Whiteout.CoinForget
import tests.Whiteout.CoinRows
import tests.Whiteout.CoinReserve
import tests.Whiteout.CoinProgress
import tests.Whiteout.CoinCombined

/-! # Finite create responses on one oracle, including the failure continuation -/

namespace Whiteout.CoinShared
open ProtogaLattice.RoK Whiteout.Privacy Whiteout.Retry Whiteout.FiatShamir
open scoped Classical
noncomputable section

run_cmd do
  for m in [`CoinForget,`CoinBudget,`CoinRows,`CoinErase,`CoinRepeat,`CoinAddress,
      `CoinSelected,`CoinTransport,`LawNonce,`LawTransport,`PrivateAttempts] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hide := if m == `LawTransport then [`trial] else if m == `CoinRepeat then [`address] else if m == `CoinErase then [`single] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hide :: s.openDecls }

variable {V X L C : Type} {n : Ticket → ℕ} {target : Ticket → X → ℝ} {q b : ℕ}

private def out (p : Plan L n target) (d : Data p) (t : Ticket) :=
  finiteRun (Plan.steps p t) (Coins.g (coins p d) t) (Coins.start (coins p d) t) (n t)

private def charge (q b : ℕ) :=
  (8192 * (q + (b : ℝ) + 8192) + 32 * b) / 2^256

private theorem shared (p : V → Plan L n target) (d : ∀ v, Data (p v)) (cap : Ticket → Finset X)
    (limit : ∀ t, n t ≤ 64) (nn : ∀ t z, 0 ≤ target t z) (total : ∀ t, ∑' z, target t z = 1)
    (build : V → C → ℕ → Nonce → Prefix) (key : V → ℕ → Ticket → X → Key)
    (tape : Game C) (sample : V → C → Ticket → Option X)
    (realize : ∀ v t f, tape.mean (fun c => f (sample v c t)) = (out (p v) (d v) t).mean f)
    (written : ∀ v c k i, lastNonce (build v c k i) = i)
    (binds : ∀ v c k t x, clip cap sample v c t = some x → key v (k+1) t x = typed build v c k t.1)
    (post : Observer Key (V × Result X) b)
    (prior : OracleComp Key Reply V) (bound : prior.QueryBound q) :
    |average (fun ω => runReal (typed build) tape (clip cap sample) post
        256 32 (prior.run ω) ω) -
      average (fun ω => (inner (idealTrial (search 256) cap n target nn total) 32).mean
        fun s => (reported post key (prior.run ω) s).run ω)| ≤ charge q b + 1 / 2^144 := by
  have inj (v : V) (c : C) (k : ℕ) : Function.Injective (typed build v c k) :=
    separate (fun _ : Unit => build v c k) (fun _ => written v c k) ()
  have h := counted (typed build) tape (clip cap sample) post key binds inj prior bound
  refine (abs_sub_le _ _ _).trans (add_le_add h (avg_gap ?_))
  intro ω
  let v := prior.run ω
  let law := fun w => out (p w) (d w)
  have match_trial := response_law tape cap sample law realize 256 v
  rw [inner_congr match_trial 32]
  exact budget (search 256) cap (p v) (coins (p v) (d v)) limit nn total _
    (fun s => (reported_test post key v s).2 ω)

end
end Whiteout.CoinShared
