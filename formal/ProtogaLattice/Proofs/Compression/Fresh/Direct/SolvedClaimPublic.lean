import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedClaim
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimPublic

/-!
# The sum-check in two phases with values left out, as a game with public messages

Decision records: `paper/decisions/DR-050-final-composition.md`,
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 17.

`solvedSplitGame` reads its table in the bad sets of its draws and in the last test of the
scalar main sum-check, as `sharedGame` does. Its messages, its coins, the element between
its two phases and the forms and values of its main sum-check are public, given the side
claim's number of rounds and claimed sum. So it is a `TGame` over the table followed by one
test, and the committed protocol of `Proofs.Compression.Commit.PublicGame` is defined for it.

The game compares nothing before the main sum-check, so its public result is never absent:
it holds the four challenges, the first as the list of its coordinates, the point and the final claim of the sum-check, the sent
message and the result of the main sum-check. The last test reads them all, because the
forms of the main sum-check are those of the last check's function (`solvedForms`).

* `publicSplitSumcheck`, `publicSplitSumcheck_run`: `Game.splitSumcheck` with the true
  rounds read from the tables.
* `getD_ofFn`: the batch's `α` is read back from the list of its coordinates.
* `SolvedEnd`, `publicSolvedSplitGame`, `solvedTest`, `solvedSplitGame_eq_public`: **the
  game is its public game followed by the last test.**
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Sumcheck

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {Ts : Type}

/-- `Game.splitSumcheck` with the true round polynomials a function of the tables. -/
noncomputable def publicSplitSumcheck {d : ℕ} (head : RoundCodec K d)
    (tail : K → RoundCodec K d) (round : Ts → List K → K[X]) (first rest : ℕ) (claim : K) :
    TGame Ts (List K × K) :=
  (publicSumcheck head round first [] claim).bind fun mid =>
    .recv K fun hint => publicSumcheck (tail hint) round rest mid.1 mid.2

theorem publicSplitSumcheck_run {d : ℕ} (head : RoundCodec K d) (tail : K → RoundCodec K d)
    (round : Ts → List K → K[X]) (first rest : ℕ) (claim : K) (ts : Ts) :
    (publicSplitSumcheck head tail round first rest claim).run ts =
      splitSumcheck head tail (round ts) first rest claim := by
  simp only [publicSplitSumcheck, splitSumcheck, TGame.run_bind, TGame.run, publicSumcheck_run]

end Sumcheck

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {Ts : Type} {k eqs : ℕ}

/-- **The public result of the game**: the batch's `α`, `γ` and `β` and the mixing
challenge, the point and the final claim of the sum-check, the sent message, and the two
challenges, the point and the final claim of the main sum-check. -/
abbrev SolvedEnd (E Sent : Type) : Type :=
  (List E × E × E × E) × (List E × E) × Sent × (E × E × List E × E)

omit [Fintype E] [DecidableEq E] in
/-- A function on `Fin n` is read back from the list of its values. -/
theorem getD_ofFn {n : ℕ} (α : Fin n → E) : (fun i : Fin n => (List.ofFn α).getD i 0) = α :=
  funext fun i => by simp

variable (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : Ts → ℕ → E) (w : ℕ)

/-- **`solvedSplitGame` up to its last test.** The table and the side claim's true sums
`truth` and true rounds `round` are functions of the tables. The side claim's number of
rounds `sideRounds` and claimed sum `sideClaim` are public. -/
noncomputable def publicSolvedSplitGame {D : ℕ} (head : (Fin B.n → E) → RoundCodec E D)
    (tail : (Fin B.n → E) → E → RoundCodec E D) (sideRounds : ℕ) (sideClaim : E)
    (truth : Ts → List E → E) (round : Ts → List E → E[X])
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (free : Fin k → Fin eqs → Bool) (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) : TGame Ts (SolvedEnd E Sent) :=
  .draw (Fin B.n → E) (fun ts => batchAlphaBad B.n B.members
      (fun j => B.residual (B.lane j) (B.columns w (W ts) A))
      (fun j => B.residual (B.ccs j) (B.columns w (W ts) A))) fun α =>
    .draw E (fun ts => batchGammaBad (fun j => B.residual (B.lane j) (B.columns w (W ts) A))
        (fun j => B.residual (B.ccs j) (B.columns w (W ts) A)) α) fun γ =>
      .draw E (fun ts => batchBetaBad (fun j => B.residual (B.lane j) (B.columns w (W ts) A))
          (fun j => B.residual (B.ccs j) (B.columns w (W ts) A)) α γ) fun β =>
        .draw E (fun ts => sideBad (B.truth (B.columns w (W ts) A) α γ β [])
            ⟨sideRounds, sideClaim, truth ts, round ts⟩ (B.n - sideRounds)) fun mix =>
          (publicSplitSumcheck (head α) (tail α)
            (fun ts point => B.rounds (B.columns w (W ts) A) α γ β point +
              C mix * padRound sideRounds B.n (truth ts) (round ts) point) sideRounds
            (B.n - sideRounds) (mix * (2 ^ (B.n - sideRounds) * sideClaim))).bind fun res =>
              .recv Sent fun m =>
                (publicMainGame w k eqs W
                  (solvedForms (fun v => terminal B (α, γ, β, res.1, res.2) v +
                    mix * finish res.1 v) free pivot (G res.1) (sent m))
                  (solvedValues (fun v => terminal B (α, γ, β, res.1, res.2) v +
                    mix * finish res.1 v) free pivot res.2 (sent m))).bind fun p =>
                    .pure ((List.ofFn α, γ, β, mix), res, m, p)

/-- **The last test of the game, on the public result**: the final claim of the main
sum-check against the table, at the forms of the last check's function. -/
noncomputable def solvedTest {Sent : Type} (W : ℕ → E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E) (free : Fin k → Fin eqs → Bool)
    (pivot : Fin k × Fin eqs) (sent : Sent → Fin k → Fin eqs → E)
    (o : SolvedEnd E Sent) : Bool :=
  mainTest W
    (solvedForms (fun v => terminal B ((fun i : Fin B.n => o.1.1.getD i 0), o.1.2.1, o.1.2.2.1,
        o.2.1.1, o.2.1.2) v +
      o.1.2.2.2 * finish o.2.1.1 v) free pivot (G o.2.1.1) (sent o.2.2.1)) o.2.2.2

/-- **The game is its public game followed by the last test.** -/
theorem solvedSplitGame_eq_public {D : ℕ} (head : (Fin B.n → E) → RoundCodec E D)
    (tail : (Fin B.n → E) → E → RoundCodec E D) (sideRounds : ℕ) (sideClaim : E)
    (truth : Ts → List E → E) (round : Ts → List E → E[X])
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (free : Fin k → Fin eqs → Bool) (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) (ts : Ts) :
    solvedSplitGame B A (W ts) w head tail ⟨sideRounds, sideClaim, truth ts, round ts⟩ G finish
        free pivot Sent sent =
      ((publicSolvedSplitGame B A W w head tail sideRounds sideClaim truth round G finish free
        pivot Sent sent).run ts).bind fun o =>
          .pure (solvedTest B (W ts) G finish free pivot sent o) := by
  simp only [solvedSplitGame, solvedGame, publicSolvedSplitGame, TGame.run, TGame.run_bind,
    publicSplitSumcheck_run, Game.bind, Game.bind_assoc, compactMainGame_eq_public, solvedTest, getD_ofFn]

end ProtogaLattice.Exec.IVC.DirectFresh
