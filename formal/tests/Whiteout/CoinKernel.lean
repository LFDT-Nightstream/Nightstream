import tests.Whiteout.CoinShared

/-! # Public response and bounded observation on the same oracle table -/

namespace Whiteout.CoinKernel
open ProtogaLattice.RoK Whiteout.Privacy Whiteout.FiatShamir Whiteout.Native
open scoped Classical
noncomputable section

run_cmd do
  for m in [`CoinForget,`CoinShared,`CoinRows,`CoinRepeat,`CoinAddress,`LawNonce,
      `LawTransport,`PrivateAttempts] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private structure Public (V Y X : Type) (q b : ℕ) where
  cap : Ticket → Finset Y
  n : Ticket → ℕ
  target : Ticket → Y → ℝ
  limit : ∀ t, n t ≤ 64
  nn : ∀ t z, 0 ≤ target t z
  total : ∀ t, ∑' z, target t z = 1
  prior : OracleComp Key Reply V
  bound : prior.QueryBound q
  key : V → ℕ → Ticket → Y → ExtRing → Key
  read : V → Result Y → ExtRing → OracleComp Key Reply X
  reads : ∀ v s e, (read v s e).QueryBound b

variable {V Y X C L : Type} {q b : ℕ} (u : Public V Y X q b)

private def image (shift : V → Result Y → ExtRing) (v : V) (k : ℕ) (t : Ticket) (y : Y) :=
  u.key v k t y (shift v ⟨.success (t,y),k⟩)

private structure Run (C L : Type) (u : Public V Y X q b)
    (shift : V → Result Y → ExtRing) where
  plan : V → Plan L u.n u.target
  data : ∀ v, Data (plan v)
  build : V → C → ℕ → Nonce → FiatShamir.Prefix
  tape : Game C
  sample : V → C → Ticket → Option Y
  realize : ∀ v t f, tape.mean (fun c => f (sample v c t)) = (out (plan v) (data v) t).mean f
  written : ∀ v c k i, lastNonce (build v c k i) = i
  binds : ∀ v c k t y, clip u.cap sample v c t = some y →
    image u shift v (k+1) t y = typed build v c k t.1

private def oracleDraw : Game Oracle := Game.uniform Game.pure

private def pair : Game (Oracle × Result Y) :=
  oracleDraw.bind fun ω =>
    (inner (idealTrial (search 256) u.cap u.n u.target u.nn u.total) 32).map (Prod.mk ω)

private def publish (w : Oracle × Result Y) (e : ExtRing) : Game X :=
  let v := u.prior.run w.1
  let table := match w.2.outcome with
    | .success (t,y) => Function.update w.1 (u.key v w.2.visible t y e) (respond t)
    | _ => w.1
  Game.pure ((u.read v w.2 e).run table)

variable (shift : V → Result Y → ExtRing) (r : Run C L u shift)

private def watch (f : X → ℝ) (hf : Test f) : Observer Key (V × Result Y) b :=
  ⟨fun p => f <$> u.read p.1 p.2 (shift p.1 p.2),fun p =>
    ⟨(u.reads _ _ _).map,fun ω => by rw [OracleComp.run_map]; exact hf _⟩⟩

private def real (f : X → ℝ) (hf : Test f) : ℝ :=
  average fun ω => runReal (typed r.build) r.tape (clip u.cap r.sample) (watch u shift f hf)
    256 32 (u.prior.run ω) ω

private theorem observe (f : X → ℝ) (hf : Test f) (ω : Oracle) (s : Result Y) :
    (reported (watch u shift f hf) (image u shift) (u.prior.run ω) s).run ω =
    (publish u (ω,s) (shift (u.prior.run ω) s)).mean f := by
  delta publish reported
  rw [Game.mean_pure]
  dsimp only
  cases s with
  | mk a k =>
    cases a with
    | fatal | retryable => exact OracleComp.run_map _ _ _
    | success p =>
      rcases p with ⟨t,y⟩
      rw [override_run]
      exact OracleComp.run_map _ _ _

private theorem kernel (f : X → ℝ) (hf : Test f) :
    |real u shift r f hf -
      ((pair u).bind fun w => publish u w (shift (u.prior.run w.1) w.2)).mean f| ≤
        charge q b + 1 / 2^144 := by
  have h := shared r.plan r.data u.cap u.limit u.nn u.total r.build (image u shift)
    r.tape r.sample r.realize r.written r.binds (watch u shift f hf) u.prior u.bound
  delta real pair oracleDraw
  rw [Game.mean_bind,Game.mean_bind,Game.mean_uniform]
  apply le_trans _ h
  apply le_of_eq
  apply congrArg (fun z => |average (fun ω => runReal (typed r.build) r.tape (clip u.cap r.sample)
    (watch u shift f hf) 256 32 (u.prior.run ω) ω) - z|)
  apply congrArg average
  funext ω
  rw [Game.mean_pure,Game.map,Game.mean_bind]
  apply congrArg (inner (idealTrial (search 256) u.cap u.n u.target u.nn u.total) 32).mean
  funext s
  rw [Game.mean_pure]
  exact (observe u shift f hf ω s).symm

end
end Whiteout.CoinKernel
