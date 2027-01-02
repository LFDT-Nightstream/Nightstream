import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArgued
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinHonestWithin
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedClaimPublic

/-!
# Variant R: the argument of a register of degree 4 is an argument with public rounds

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, sections 17 and 18.

`DirectCloseCoin.Solved` is the register that leaves out of its message the values its last
check is affine in, on a register with side sums whose sum-check has two phases. Its game is
the first game's moves around `DirectFresh.solvedSplitGame`, with the main sum-check
`DirectFresh.pairMainGame` on the register's two committed tables. Here its argument meets the
interface `DirectCloseCoin.Argued` of the theorems past the game: it is a game with public
messages over the two messages followed by one test. So those theorems are stated for the game
of this register, with no second proof, and the game they are stated for is `Solved.game`
itself.

* `DirectFresh.splitSumcheck_drawsLe`, `DirectFresh.pairMainGame_drawsLe`,
  `DirectFresh.solvedSplitGame_drawsLe`: the draws of the sum-check in two phases, of the main
  sum-check on two committed tables and of the game: its four challenges, its rounds, and the
  main sum-check.
* `Solved.argued`: **the register's argument with its public rounds and its last test.** The
  public result is the mixing challenge and `DirectFresh.SolvedEnd`. The test reads one value
  of the table committed with the first message and one value of the table committed with the
  main message.
* `Solved.argued_game`: **its game is the register's game.**
* `Solved.argued_fits`: **its draws fit where the register's do**, with at most
  `rounds + wVars + 7` draws on a path of the rounds, the count of the first game.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- A sum-check in two phases has the draws of its two phases on every path. -/
theorem splitSumcheck_drawsLe {d : ℕ} (head : RoundCodec E d) (tail : E → RoundCodec E d)
    (round : List E → E[X]) (first rest : ℕ) (claim : E) :
    (splitSumcheck head tail round first rest claim).DrawsLe (first + rest) :=
  DrawsLe.bind (codedSumcheck_drawsLe head round first [] claim) fun mid hint =>
    codedSumcheck_drawsLe (tail hint) round rest mid.1 mid.2

/-- The main sum-check on two committed tables has its two challenges and its rounds' draws,
the count of `compactMainGame_drawsLe`. -/
theorem pairMainGame_drawsLe (wVars k eCount : ℕ) (early : ℕ → Bool) (F M : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    (pairMainGame wVars k eCount early F M G v).DrawsLe (wVars + 2) := by
  refine ⟨Nat.succ_pos _, fun _ => ⟨Nat.succ_pos _, fun _ => ?_⟩⟩
  refine DrawsLe.mono (d := wVars + 0) ?_ (by omega)
  refine DrawsLe.bind (codedSumcheck_drawsLe _ _ wVars _ _) fun _ => ?_
  exact trivial

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)
  (w : ℕ)

/-- **The game with values left out, on two committed tables, has at most `B.n + w + 6` draws
on every path**, as `sharedGame`: its four challenges, its rounds, and the main sum-check. -/
theorem solvedSplitGame_drawsLe (early : ℕ → Bool) (F M : ℕ → E) {D : ℕ}
    (head : (Fin B.n → E) → RoundCodec E D)
    (tail : (Fin B.n → E) → E → RoundCodec E D) (S : SideClaim E) (short : S.rounds ≤ B.n)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (free : Fin k → Fin eqs → Bool) (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) :
    (solvedSplitGame B A W w (pairMainGame w k eqs early F M) head tail S G finish free pivot
      Sent sent).DrawsLe (B.n + w + 6) := by
  refine ⟨Nat.succ_pos _, fun α => ⟨Nat.succ_pos _, fun γ => ⟨Nat.succ_pos _, fun β =>
    ⟨Nat.succ_pos _, fun mix => ?_⟩⟩⟩⟩
  refine DrawsLe.mono (d := S.rounds + (B.n - S.rounds) + (w + 2)) ?_ (by omega)
  refine DrawsLe.bind (splitSumcheck_drawsLe _ _ _ _ _ _) fun res m => ?_
  exact pairMainGame_drawsLe _ _ _ _ _ _ _ _

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

namespace Solved

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Solved)

/-- **The register's argument, as an argument with public rounds.** The rounds at a view are
the mixing challenge and `publicSolvedSplitGame` at the view's batch, weights, encodings,
forms and sent values, with the sums' claimed values of the view. The public result is the
mixing challenge with the result of that game, and the test is `solvedTest` on the table
committed with the first message and the table committed with the main message. -/
noncomputable def argued : S.Argued where
  End := E × SolvedEnd E D.Sent
  rounds V :=
    .draw E (fun ts => D.split.base.mixBad V.places ts.1 V.point ts.2 V.batch) fun ζ =>
      (publicSolvedSplitGame (D.split.base.batch V) (D.split.base.weights V)
        (fun ts : S.First × S.Main => S.table ts.1 ts.2) S.wVars D.groups.early
        (fun ts => D.groups.group ts.1) (fun ts => D.groups.main ts.2) (D.split.base.codec V)
        (D.split.tail V) (ℓ₀ + ℓ₁) (D.split.base.mix ζ (D.split.base.claimed V))
        (fun ts => (D.split.base.side V.places ts.1 V.point ts.2 V.batch ζ).truth)
        (fun ts => (D.split.base.side V.places ts.1 V.point ts.2 V.batch ζ).round)
        (D.split.base.forms V) (D.split.base.finish V ζ) D.free D.pivot D.Sent
        (D.sent V)).bind fun o => .pure (ζ, o)
  test V ts o :=
    solvedTest (D.split.base.batch V) D.groups.early (D.groups.group ts.1) (D.groups.main ts.2)
      (D.split.base.forms V) (D.split.base.finish V o.1) D.free D.pivot (D.sent V) o.2
  argument := D.argument
  argument_eq pl f point m batch := by
    simp only [TGame.run, TGame.run_bind, Game.bind, Game.bind_assoc]
    refine congrArg (Game.draw E _) (funext fun ζ => ?_)
    exact solvedSplitGame_eq_public (D.split.base.batch (S.view pl f point m batch))
      (D.split.base.weights (S.view pl f point m batch))
      (fun ts : S.First × S.Main => S.table ts.1 ts.2) S.wVars D.groups.early
      (fun ts => D.groups.group ts.1) (fun ts => D.groups.main ts.2)
      (D.split.base.codec (S.view pl f point m batch)) (D.split.tail (S.view pl f point m batch))
      (ℓ₀ + ℓ₁) (D.split.base.mix ζ (D.split.base.claimed (S.view pl f point m batch)))
      (fun ts => (D.split.base.side pl ts.1 point ts.2 batch ζ).truth)
      (fun ts => (D.split.base.side pl ts.1 point ts.2 batch ζ).round)
      (D.split.base.forms (S.view pl f point m batch))
      (D.split.base.finish (S.view pl f point m batch) ζ) D.free D.pivot D.Sent
      (D.sent (S.view pl f point m batch)) (f, m)
  Clear := R.Seen
  clear := id
  fill := id
  fill_statement _ := rfl
  rounds_fill _ _ _ _ _ := rfl
  test_fill _ _ _ _ _ := rfl

/-- **The game around the register's argument in this form is the register's game.** -/
theorem argued_game : D.argued.game = D.game :=
  rfl

omit [DecidableEq K] in
/-- **The draws fit where the register's do**, and a path of the rounds has at most
`rounds + wVars + 7` draws where every batch has at most `rounds` rounds: the mixing
challenge, the batch's four challenges, the rounds of the sum-check in its two phases, and
the two challenges and the `wVars` rounds of the main sum-check on the two committed tables.
The element that the prover names between the phases is a message and no draw. -/
theorem argued_fits {ε : ℝ} (fits : D.split.base.Fits ε) {rounds : ℕ}
    (bound : ∀ V, (D.split.base.batch V).n ≤ rounds) :
    D.argued.Fits ε (rounds + S.wVars + 7) := by
  have shared : ∀ (V : R.CompactView Ds Shown E) (ts : S.First × S.Main) (ζ : E),
      solvedSplitGame (D.split.base.batch V) (D.split.base.weights V) (S.table ts.1 ts.2)
          S.wVars (pairMainGame S.wVars D.split.base.lanes D.split.base.values D.groups.early
            (D.groups.group ts.1) (D.groups.main ts.2)) (D.split.base.codec V) (D.split.tail V)
          ⟨ℓ₀ + ℓ₁, D.split.base.mix ζ (D.split.base.claimed V),
            (D.split.base.side V.places ts.1 V.point ts.2 V.batch ζ).truth,
            (D.split.base.side V.places ts.1 V.point ts.2 V.batch ζ).round⟩
          (D.split.base.forms V) (D.split.base.finish V ζ) D.free D.pivot D.Sent (D.sent V) =
        ((publicSolvedSplitGame (D.split.base.batch V) (D.split.base.weights V)
          (fun ts : S.First × S.Main => S.table ts.1 ts.2) S.wVars D.groups.early
          (fun ts => D.groups.group ts.1) (fun ts => D.groups.main ts.2) (D.split.base.codec V)
          (D.split.tail V) (ℓ₀ + ℓ₁) (D.split.base.mix ζ (D.split.base.claimed V))
          (fun ts => (D.split.base.side V.places ts.1 V.point ts.2 V.batch ζ).truth)
          (fun ts => (D.split.base.side V.places ts.1 V.point ts.2 V.batch ζ).round)
          (D.split.base.forms V) (D.split.base.finish V ζ) D.free D.pivot D.Sent
          (D.sent V)).run ts).bind fun o =>
            .pure (solvedTest (D.split.base.batch V) D.groups.early (D.groups.group ts.1)
              (D.groups.main ts.2) (D.split.base.forms V) (D.split.base.finish V ζ) D.free
              D.pivot (D.sent V) o) :=
    fun V ts ζ => solvedSplitGame_eq_public (D.split.base.batch V) (D.split.base.weights V)
      (fun ts : S.First × S.Main => S.table ts.1 ts.2) S.wVars D.groups.early
      (fun ts => D.groups.group ts.1) (fun ts => D.groups.main ts.2) (D.split.base.codec V)
      (D.split.tail V) (ℓ₀ + ℓ₁) (D.split.base.mix ζ (D.split.base.claimed V))
      (fun ts => (D.split.base.side V.places ts.1 V.point ts.2 V.batch ζ).truth)
      (fun ts => (D.split.base.side V.places ts.1 V.point ts.2 V.batch ζ).round)
      (D.split.base.forms V) (D.split.base.finish V ζ) D.free D.pivot D.Sent (D.sent V) ts
  refine ⟨fits.shell, fun V ts => ?_, fun V ts => ?_⟩
  · refine ⟨(density_zeros_le (coeffPoly_natDegree_le _)).trans fits.mix, fun ζ => ?_⟩
    refine (congrArg (fun g => Game.DensityLe g ε) (TGame.run_bind _ _ ts)).mpr ?_
    refine densityLe_bind (DensityLe.of_bind_pure _
      ((congrArg (fun g => Game.DensityLe g ε) (shared V ts ζ)).mp
        (solvedSplitGame_densityLe (D.split.base.degrees V) (D.split.base.fits V)
          D.split.base.positive
          (D.split.base.side_truth V.places ts.1 V.point ts.2 V.batch ζ)
          (D.split.base.rounds V) (fits.shared V)
          fun _ _ => pairMainGame_densityLe.mono fits.main)))
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial
  · refine ⟨by omega, fun ζ => ?_⟩
    refine (congrArg (fun g => Game.DrawsLe g _) (TGame.run_bind _ _ ts)).mpr ?_
    refine DrawsLe.mono (d := (D.split.base.batch V).n + S.wVars + 6 + 0) ?_
      (by have := bound V; omega)
    refine DrawsLe.bind (DrawsLe.of_bind_pure _
      ((congrArg (fun g => Game.DrawsLe g _) (shared V ts ζ)).mp
        (solvedSplitGame_drawsLe _ _ _ _ _ _ _ _ _ _ (D.split.base.rounds V) _ _ _ _ _ _))) ?_
    exact fun _ => trivial

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
