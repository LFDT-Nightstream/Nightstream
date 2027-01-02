import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin
import ProtogaLattice.Proofs.Compression.Game.DrawRuns

/-!
# Variant R: the runs of draws of the direct close's game

Decision records: `paper/decisions/DR-045-direct-close-compression.md`, section 10, and
`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The compile theorem `Game.compiled_le_restoreValue`
(`Proofs.Transcript.Duplex.GameCompile.Sound`) charges `D` restorations for each permutation
call when no more than `D` draws of the game follow one another with no message between them
(`Game.RunsLe`). The game of the direct close with drawn positions, `DirectCloseCoin.game`, has
three runs: the positions and the consistency point; the batching challenge, the mixing
challenge `ζ` and the shared sum-check's `α`, `γ`, `β` and mix; and the scalar main sum-check's
`ω` and `μ`. The longest has six draws.

* `runsLe_compactMainGame`, `runsLe_sharedGame`: the scalar main sum-check has a run of two
  draws, and the shared game one of four.
* `DirectCloseCoin.argument_runsLe`, `DirectCloseCoin.game_runsLe`: **the game has runs of at
  most six draws.**
* `DirectCloseCoin.game_not_runsLe_five`: with a first and a main message it has a run of six,
  so six is the least bound.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- After `j` draws with `j + 2 ≤ D`, the scalar main sum-check has runs of at most `D` draws. -/
theorem runsLe_compactMainGame {D j : ℕ} (room : j + 2 ≤ D) (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    RunsLe D (compactMainGame wVars k eCount W G v) j := by
  unfold compactMainGame
  exact ⟨by omega, fun ω => ⟨by omega, fun μ =>
    RunsLe.bind (runsLe_codedSumcheck (by omega) _ _ _ _ _ _) fun _ _ => trivial⟩⟩

/-- After `j` draws with `j + 4 ≤ D`, the shared game has runs of at most `D` draws. -/
theorem runsLe_sharedGame {k eqs : ℕ} {D j : ℕ} (room : j + 4 ≤ D) (B : DirectBatch E k eqs)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E) (w : ℕ) {d : ℕ}
    (codec : (Fin B.n → E) → RoundCodec E d) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) :
    RunsLe D (sharedGame B A W w codec S G finish Named named) j := by
  unfold sharedGame
  refine ⟨by omega, fun α => ⟨by omega, fun γ => ⟨by omega, fun β => ⟨by omega, fun mix =>
    RunsLe.bind (runsLe_codedSumcheck (by omega) _ _ _ _ _ _) fun res _ m => ?_⟩⟩⟩⟩
  dsimp only
  split
  · exact runsLe_compactMainGame (by omega) _ _ _ _ _ _
  · trivial

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]
  {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

omit [DecidableEq K] in
/-- After `j` draws with `j + 5 ≤ D`, the argument has runs of at most `D` draws. -/
theorem argument_runsLe {D j : ℕ} (room : j + 5 ≤ D)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) : RunsLe D (S.argument pl f point m batch) j :=
  ⟨by omega, fun _ => runsLe_sharedGame (by omega) _ _ _ _ _ _ _ _ _ _⟩

/-- **The game of the direct close has runs of at most six draws**: the batching challenge, the
mixing challenge and the four challenges of the shared sum-check follow one another with no
message between them. -/
theorem game_runsLe : RunsLe 6 S.game 0 := by
  intro first
  cases first with
  | none => trivial
  | some f =>
    refine ⟨by omega, fun x => ⟨by omega, fun point main => ?_⟩⟩
    cases main with
    | none => trivial
    | some m =>
      exact ⟨by omega, fun batch =>
        RunsLe.bind (S.argument_runsLe (by omega) _ f point m batch) fun _ _ => trivial⟩

/-- With a first and a main message, the game has a run of six draws. -/
theorem game_not_runsLe_five (f : S.First) (m : S.Main) : ¬ RunsLe 5 S.game 0 := by
  intro runs
  have unbound : ∀ {g : Game Bool} {h : Bool → Game (Option (R.CoinTranscript Ds E))} {j : ℕ},
      RunsLe 5 (g.bind h) j → RunsLe 5 g j := by
    intro g
    induction g with
    | pure a => exact fun _ => trivial
    | recv M next ih => exact fun bound msg => ih msg (bound msg)
    | draw C bad next ih => exact fun bound => ⟨bound.1, fun c => ih c (bound.2 c)⟩
  have mix := unbound ((((runs (some f)).2 (fun _ => 0, fun _ => 0)).2 0 (some m)).2 0)
  have last := ((((mix.2 0).2 0).2 0).2 0).1
  omega

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
