import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaim
import ProtogaLattice.Proofs.Compression.Commit.PublicGame

/-!
# The shared sum-check as a game with public messages

Decision record: `paper/decisions/DR-050-final-composition.md`.

`sharedGame` reads its table in the bad sets of its draws and in the last test of the scalar
main sum-check. Its messages, its coins, the claims between its rounds and its middle check
are public, given the side claim's number of rounds and claimed sum. So it is a `TGame` over
the table followed by one test.

* `publicSumcheck`, `publicSumcheck_run`: `Game.codedSumcheck` with the true rounds read
  from the tables.
* `publicMainGame`, `mainTest`, `compactMainGame_eq_public`: the scalar main sum-check up to
  its last test, and the test.
* `publicSharedGame`, `sharedTest`, `sharedGame_eq_public`: **the shared sum-check is its
  public game followed by the last test.**
* `codedSumcheck_drawsLe`, `compactMainGame_drawsLe`, `sharedGame_drawsLe`: the number of
  draws on a path.
-/

namespace ProtogaLattice.Compression.Game

variable {α β : Type}

theorem DrawsLe.of_bind_pure (f : α → β) : ∀ {g : Game α} {n : ℕ},
    (g.bind fun a => .pure (f a)).DrawsLe n → g.DrawsLe n
  | Game.pure _, _, _ => trivial
  | Game.draw _ _ _, _, ⟨j, eq, h⟩ => ⟨j, eq, fun c => DrawsLe.of_bind_pure f (h c)⟩
  | Game.recv _ _, _, h => fun m => DrawsLe.of_bind_pure f (h m)

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Sumcheck

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {Ts : Type}

/-- `Game.codedSumcheck` with the true round polynomials a function of the tables. The
messages, the coins and the claims read no table. -/
noncomputable def publicSumcheck {d : ℕ} (codec : RoundCodec K d) (round : Ts → List K → K[X]) :
    ℕ → List K → K → TGame Ts (List K × K)
  | 0, point, claim => .pure (point, claim)
  | rounds + 1, point, claim =>
      .recv codec.Msg fun m =>
        .draw K (fun ts => zeros (codec.decode point claim m - round ts point)) fun c =>
          publicSumcheck codec round rounds (point ++ [c]) ((codec.decode point claim m).eval c)

theorem publicSumcheck_run {d : ℕ} (codec : RoundCodec K d) (round : Ts → List K → K[X])
    (ts : Ts) : ∀ (rounds : ℕ) (point : List K) (claim : K),
      (publicSumcheck codec round rounds point claim).run ts =
        codedSumcheck codec (round ts) rounds point claim := by
  intro rounds
  induction rounds with
  | zero => exact fun _ _ => rfl
  | succ rounds ih =>
      intro point claim
      exact congrArg (Game.recv codec.Msg) (funext fun m =>
        congrArg (Game.draw K _) (funext fun c => ih _ _))

theorem codedSumcheck_drawsLe {d : ℕ} (codec : RoundCodec K d) (round : List K → K[X]) :
    ∀ (rounds : ℕ) (point : List K) (claim : K),
      (codedSumcheck codec round rounds point claim).DrawsLe rounds := by
  intro rounds
  induction rounds with
  | zero => exact fun _ _ => trivial
  | succ rounds ih => exact fun point claim m => ⟨rounds, rfl, fun c => ih _ _⟩

end Sumcheck

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {Ts : Type}

section Main

/-- The scalar main sum-check up to its last test: the two challenges and the rounds. Its
result is the two challenges, the point and the final claim. -/
noncomputable def publicMainGame (wVars k eCount : ℕ) (W : Ts → ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    TGame Ts (E × E × List E × E) :=
  .draw E (fun ts => omegaBad wVars k eCount (W ts) G v) fun ω =>
    .draw E (fun ts => muBad wVars k eCount (W ts) G v ω) fun μ =>
      (publicSumcheck (RoundCodec.derived 1)
        (fun ts => combRound wVars
          (Fin.cases (W ts) (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E) productComb) wVars []
        (combinedClaim v ω μ)).bind fun res => .pure (ω, μ, res)

/-- The last test of the scalar main sum-check: the final claim is the product of the table
and the combined weights at the point. -/
noncomputable def mainTest {k eCount : ℕ} (W : ℕ → E) (G : Fin k → Fin eCount → ℕ → E)
    (p : E × E × List E × E) : Bool :=
  decide (p.2.2.2 = mle p.2.2.1 W * mle p.2.2.1 (combinedG G p.1 p.2.1))

theorem compactMainGame_eq_public (wVars k eCount : ℕ) (W : Ts → ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) (ts : Ts) :
    compactMainGame wVars k eCount (W ts) G v =
      ((publicMainGame wVars k eCount W G v).run ts).bind fun p =>
        .pure (mainTest (W ts) G p) := by
  simp only [compactMainGame, publicMainGame, TGame.run, TGame.run_bind, publicSumcheck_run,
    Game.bind, Game.bind_assoc, mainTest]

theorem compactMainGame_drawsLe (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    (compactMainGame wVars k eCount W G v).DrawsLe (wVars + 2) :=
  ⟨wVars + 1, rfl, fun _ => ⟨wVars, rfl, fun _ =>
    (DrawsLe.bind (codedSumcheck_drawsLe _ _ wVars _ _) (k := 0) fun _ => trivial)⟩⟩

end Main

section Shared

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E)
  (W : Ts → ℕ → E) (w : ℕ)

/-- **The shared sum-check up to its last test.** The table and the side claim's true sums
are functions of the tables. The side claim's number of rounds `sideRounds` and claimed sum
`sideClaim` are public. The result is nothing if the middle check fails, and otherwise the
point, the named message and the result of the main sum-check. -/
noncomputable def publicSharedGame {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D)
    (side : Ts → SideClaim E) (sideRounds : ℕ) (sideClaim : E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) :
    TGame Ts (Option (List E × Named × E × E × List E × E)) :=
  .draw (Fin B.n → E) (fun ts => batchAlphaBad B.n B.members
      (fun j => B.residual (B.lane j) (B.columns w (W ts) A))
      (fun j => B.residual (B.ccs j) (B.columns w (W ts) A))) fun α =>
    .draw E (fun ts => batchGammaBad (fun j => B.residual (B.lane j) (B.columns w (W ts) A))
        (fun j => B.residual (B.ccs j) (B.columns w (W ts) A)) α) fun γ =>
      .draw E (fun ts => batchBetaBad (fun j => B.residual (B.lane j) (B.columns w (W ts) A))
          (fun j => B.residual (B.ccs j) (B.columns w (W ts) A)) α γ) fun β =>
        .draw E (fun ts => sideBad (B.truth (B.columns w (W ts) A) α γ β []) (side ts)
            (B.n - sideRounds)) fun mix =>
          (publicSumcheck (codec α)
            (fun ts point => B.rounds (B.columns w (W ts) A) α γ β point +
              C mix * padRound sideRounds B.n (side ts).truth (side ts).round point) B.n []
            (mix * (2 ^ (B.n - sideRounds) * sideClaim))).bind fun res =>
              .recv Named fun m =>
                if res.2 = terminal B (α, γ, β, res.1, res.2) (named m) +
                    mix * finish res.1 (named m) then
                  (publicMainGame w k eqs W (G res.1) (named m)).bind fun p =>
                    .pure (some (res.1, m, p))
                else .pure none

/-- The last test of the shared sum-check, on the public result. -/
noncomputable def sharedTest {Named : Type} (W : ℕ → E) (G : List E → Fin k → Fin eqs → ℕ → E) :
    Option (List E × Named × E × E × List E × E) → Bool
  | none => false
  | some p => mainTest W (G p.1) p.2.2

/-- **The shared sum-check is its public game followed by the last test**, when the side
claim's number of rounds and claimed sum are the public ones. -/
theorem sharedGame_eq_public {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D)
    (side : Ts → SideClaim E) (sideRounds : ℕ) (sideClaim : E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) (ts : Ts)
    (rounds : (side ts).rounds = sideRounds) (claim : (side ts).claim = sideClaim) :
    sharedGame B A (W ts) w codec (side ts) G finish Named named =
      ((publicSharedGame B A W w codec side sideRounds sideClaim G finish Named named).run
        ts).bind fun o => .pure (sharedTest (W ts) G o) := by
  subst rounds claim
  simp only [sharedGame, publicSharedGame, TGame.run, TGame.run_bind, publicSumcheck_run,
    Game.bind, Game.bind_assoc]
  refine congrArg (Game.draw _ _) (funext fun α => congrArg (Game.draw E _) (funext fun γ =>
    congrArg (Game.draw E _) (funext fun β => congrArg (Game.draw E _) (funext fun mix =>
      congrArg (Game.bind _) (funext fun res => congrArg (Game.recv Named) (funext fun m => ?_))))))
  by_cases check : res.2 = terminal B (α, γ, β, res.1, res.2) (named m) +
      mix * finish res.1 (named m)
  · simp only [ite_eq_left check, TGame.run_bind, Game.bind_assoc, compactMainGame_eq_public,
      TGame.run, Game.bind, sharedTest]
  · simp only [ite_eq_right check, TGame.run, Game.bind, sharedTest]

theorem sharedGame_drawsLe {D : ℕ} (W : ℕ → E) (codec : (Fin B.n → E) → RoundCodec E D)
    (S : SideClaim E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E) (Named : Type) [Nonempty Named]
    (named : Named → Fin k → Fin eqs → E) :
    (sharedGame B A W w codec S G finish Named named).DrawsLe (B.n + (w + 2) + 4) :=
  ⟨_, rfl, fun _ => ⟨_, rfl, fun _ => ⟨_, rfl, fun _ => ⟨_, rfl, fun _ =>
    DrawsLe.bind (codedSumcheck_drawsLe _ _ B.n _ _) fun res m => by
      beta_reduce
      split
      · exact compactMainGame_drawsLe w k eqs W _ _
      · trivial⟩⟩⟩⟩

end Shared

end ProtogaLattice.Exec.IVC.DirectFresh
