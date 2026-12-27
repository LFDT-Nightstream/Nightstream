import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLoggedComplete
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLift
import ProtogaLattice.Proofs.Compression.Game.HonestRestoreWithin

/-!
# The honest run of the game with the list, with a stated number of restorations

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 10.

`DirectCloseCoin.honest_run` gives a run with legal positions that the game accepts, with some
number of restorations. Here the number is the game's draws: after a first message every path
has at most `rounds + wVars + 10` draws, where `rounds` bounds the rounds of the shared
sum-check and `wVars` is the rounds of the scalar main sum-check. The ten are the positions,
the consistency point, the batching challenge, the mixing challenge, the four challenges of
the shared sum-check and the two of the main one.

* `DirectFresh.codedSumcheck_drawsLe`, `compactMainGame_drawsLe`, `sharedGame_drawsLe`: the
  draws of the sum-checks.
* `DirectCloseCoin.afterFirst_drawsLe`: the draws of the game after a first message.
* `DirectCloseCoin.honest_run_within`: **a run with legal positions that the game accepts,
  with `rounds + wVars + 10` restorations.**
* `DirectCloseCoin.game_drawsLe`, `DirectCloseCoin.honest_prover_within`: **a prover with
  positions of the game without the list**, with `rounds + wVars + 10` restorations and no
  query, whose output on every oracle is the game's result, in any end that the prover can
  ensure.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Draws

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- A sum-check of `rounds` rounds has `rounds` draws on every path. -/
theorem codedSumcheck_drawsLe {d : ℕ} (codec : RoundCodec E d) (round : List E → E[X]) :
    ∀ (rounds : ℕ) (point : List E) (claim : E),
      (codedSumcheck codec round rounds point claim).DrawsLe rounds := by
  intro rounds
  induction rounds with
  | zero => exact fun _ _ => trivial
  | succ rounds ih => exact fun point claim m => ⟨Nat.succ_pos _, fun c => ih _ _⟩

/-- The scalar main sum-check has its two challenges and its rounds' draws. -/
theorem compactMainGame_drawsLe (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    (compactMainGame wVars k eCount W G v).DrawsLe (wVars + 2) := by
  refine ⟨Nat.succ_pos _, fun _ => ⟨Nat.succ_pos _, fun _ => ?_⟩⟩
  refine DrawsLe.mono (d := wVars + 0) ?_ (by omega)
  refine DrawsLe.bind (codedSumcheck_drawsLe _ _ wVars _ _) fun _ => ?_
  exact trivial

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)
  (w : ℕ)

/-- **The shared sum-check has at most `B.n + w + 6` draws on every path**: its four
challenges, its rounds, and the scalar main sum-check. -/
theorem sharedGame_drawsLe {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) :
    (sharedGame B A W w codec S G finish Named named).DrawsLe (B.n + w + 6) := by
  refine ⟨Nat.succ_pos _, fun α => ⟨Nat.succ_pos _, fun γ => ⟨Nat.succ_pos _, fun β =>
    ⟨Nat.succ_pos _, fun mix => ?_⟩⟩⟩⟩
  refine DrawsLe.mono (d := B.n + (w + 2)) ?_ (by omega)
  refine DrawsLe.bind (codedSumcheck_drawsLe _ _ B.n _ _) fun res => ?_
  intro m
  beta_reduce
  split_ifs
  · exact compactMainGame_drawsLe _ _ _ _ _ _
  · exact trivial

end Draws

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {E : Type}

namespace DirectCloseCoin

variable [Field E] [Fintype E] [DecidableEq E] [Algebra E K] {Shown : Type}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- **After a first message every path of the game has at most `rounds + wVars + 10` draws**,
where the shared sum-check has at most `rounds` rounds at every view. -/
theorem afterFirst_drawsLe {rounds : ℕ} (short : ∀ V, (S.batch V).n ≤ rounds) (f : S.First) :
    (S.afterFirst f).DrawsLe (rounds + S.wVars + 10) := by
  refine ⟨Nat.succ_pos _, fun x => ⟨Nat.succ_pos _, fun point => ?_⟩⟩
  rintro (_ | m)
  · trivial
  refine ⟨Nat.succ_pos _, fun batch => ?_⟩
  have argument : (S.argument (R.placesAt Ds x.lists) f point m batch).DrawsLe
      (rounds + S.wVars + 7) :=
    ⟨Nat.succ_pos _, fun ζ => (sharedGame_drawsLe _ _ _ _ _ _ _ _ _ _).mono
      (by have := short (S.view (R.placesAt Ds x.lists) f point m batch); omega)⟩
  refine DrawsLe.mono (d := rounds + S.wVars + 7 + 0) ?_ (by omega)
  refine DrawsLe.bind argument fun _ => ?_
  exact trivial

/-- **A run with legal positions that the game accepts, with a stated number of
restorations.** As `honest_run`, where the shared sum-check has at most `rounds` rounds at
every view: the run has `rounds + S.wVars + 10` restorations, one for each draw of the game
on its longest path. -/
theorem honest_run_within (lossless : S.Lossless) {rounds : ℕ}
    (short : ∀ V, (S.batch V).n ≤ rounds)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (ts : List (PermQuery (Block (ZMod q) rt cp))) (f : S.First)
    (fixed : ∀ kind a, (S.opening f).first kind = some a →
      (R.steps kind).RootFixed (ts.map fun t => (t, O' t)) a.1.root)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      S.Clears (R.placesAt Ds x.lists) f point m batch ∧
        Bundled (S.transcript f point m batch) ∧
        Good ⟨S.transcript f point m batch, x,
          wordUnder (S.opening f) (ts.map fun t => (t, O' t))⟩) :
    ∃ I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (Option (Option (R.CoinTranscript Ds E))),
      Restores O' id S.withLog.game S.LogLegal [] (rounds + S.wVars + 10) [] I ∧
        I.QueryBound ts.length ∧
        prob O' I (fun _ res => ∃ b, res = some b ∧ ∃ T, b = some T ∧ Good T) = 1 := by
  refine exists_honest_run_within O' _ S.LogLegal ts (some (f, ts.map fun t => (t, O' t)))
    (fun res => ∃ T, res = some T ∧ Good T) ?_ ?_ ?_
    (S.withLog.afterFirst_drawsLe short (f, ts.map fun t => (t, O' t)))
  · intro f' log' first
    cases first
  · intro p f' log' first
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj first)
    exact ⟨List.prefix_refl _, fixed⟩
  · intro x point
    obtain ⟨m, each⟩ := honest x point
    refine ⟨some m, fun batch => ?_⟩
    obtain ⟨cleared, bundled, good⟩ := each batch
    refine (S.withLog.argument_complete (S.withLog_lossless lossless) _
      (f, ts.map fun t => (t, O' t)) point m batch cleared bundled).bind _ ?_
    rintro _ rfl
    exact ⟨_, rfl, good⟩

/-- **Every path of the game has at most `rounds + wVars + 10` draws.** -/
theorem game_drawsLe {rounds : ℕ} (short : ∀ V, (S.batch V).n ≤ rounds) :
    S.game.DrawsLe (rounds + S.wVars + 10) := by
  rintro (_ | f)
  · trivial
  · exact S.afterFirst_drawsLe short f

/-- **A state-restoration prover of the game without the list, with a stated number of
restorations.** Where the shared sum-check has at most `rounds` rounds at every view and the
prover can ensure the end `P` of the game: some prover with its positions as data asks no
query, has `rounds + S.wVars + 10` restorations on every path, and on every oracle its
output is the game's result on its final path, which is in `P`, with probability one. -/
theorem honest_prover_within {rounds : ℕ} (short : ∀ V, (S.batch V).n ≤ rounds)
    (P : Option (R.CoinTranscript Ds E) → Prop) (ensure : CanEnsure S.game P) :
    ∃ prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game
        (Option (R.CoinTranscript Ds E)),
      prover.Rounds (rounds + S.wVars + 10) ∧ prover.Asks 0 ∧
        ∀ O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp,
          prob O' (prover.erase []) (fun _ y => y.2 = some y.1 ∧ P y.1) = 1 :=
  Restorer.exists_honest (S.game_drawsLe short) ensure

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
