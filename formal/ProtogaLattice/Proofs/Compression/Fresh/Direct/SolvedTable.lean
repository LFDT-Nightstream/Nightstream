import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedClaim
import ProtogaLattice.Proofs.Compression.Fresh.Direct.PairMain
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedTable

/-!
# The game with values left out reads its tables below `2^w` alone

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`SharedTable` proves that `sharedGame` is one game for two tables that agree below `2^w`.
Here is the same statement for the main sum-check on two committed tables and for the game
with the sum-check in two phases and values left out of its message.

* `pairMainGame_congr`: **the main sum-check on two pairs of tables that agree below
  `2^wVars`, table by table, is one game.**
* `solvedSplitGame_congr`: **the game with values left out, on two tables that agree below
  `2^w`, is one game**, for one main sum-check.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- **The main sum-check on two pairs of tables that agree below `2^wVars`, table by table,
is one game.** -/
theorem pairMainGame_congr (wVars k eCount : ℕ) (early : ℕ → Bool) {F F' M M' : ℕ → E}
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E)
    (first : ∀ x < 2 ^ wVars, F x = F' x) (main : ∀ x < 2 ^ wVars, M x = M' x) :
    pairMainGame wVars k eCount early F M G v = pairMainGame wVars k eCount early F' M' G v := by
  have same : ∀ x < 2 ^ wVars, mergeTable early F M x = mergeTable early F' M' x :=
    fun x below => by
      unfold mergeTable
      rw [first x below, main x below]
  have sums : ∀ H : ℕ → E, cubeSum wVars (fun x => mergeTable early F M x * H x) =
      cubeSum wVars fun x => mergeTable early F' M' x * H x := fun H =>
    cubeSum_congr wVars fun x below => by rw [same x below]
  have omega : omegaBad wVars k eCount (mergeTable early F M) G v =
      omegaBad wVars k eCount (mergeTable early F' M') G v := by
    unfold omegaBad
    simp only [sums]
  have mu : ∀ ω, muBad wVars k eCount (mergeTable early F M) G v ω =
      muBad wVars k eCount (mergeTable early F' M') G v ω := fun ω => by
    unfold muBad claimResidual
    simp only [sums]
  unfold pairMainGame
  rw [omega]
  refine congrArg (Game.draw E _) (funext fun ω => ?_)
  rw [mu ω]
  refine congrArg (Game.draw E _) (funext fun μ => ?_)
  have tables : ∀ j : Fin 4, ∀ i < 2 ^ wVars,
      pairTables early F M (combinedG G ω μ) j i =
        pairTables early F' M' (combinedG G ω μ) j i := fun j i below =>
    match j with
    | 0 => first i below
    | 1 => rfl
    | 2 => main i below
    | 3 => rfl
  rw [codedSumcheck_congr (RoundCodec.derived 1) wVars [] _ fun cs short =>
    combRound_congr wVars pairComb tables ([] ++ cs) (by simpa using short)]
  refine bind_congr (codedSumcheck_ends (RoundCodec.derived 1) _ wVars [] _) fun res ends => ?_
  obtain ⟨cs, point, length⟩ := ends
  have long : res.1.length = wVars := by rw [point, List.nil_append, length]
  rw [mle_congr res.1 fun i below => first i (long ▸ below),
    mle_congr res.1 fun i below => main i (long ▸ below)]

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E)

/-- **The game with values left out, on two tables that agree below `2^w`, is one game**, for
one main sum-check. -/
theorem solvedSplitGame_congr {W W' : ℕ → E} (w : ℕ) {D : ℕ}
    (main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool)
    (head : (Fin B.n → E) → RoundCodec E D) (tail : (Fin B.n → E) → E → RoundCodec E D)
    (S : SideClaim E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E) (free : Fin k → Fin eqs → Bool)
    (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent] (sent : Sent → Fin k → Fin eqs → E)
    (same : ∀ x < 2 ^ w, W x = W' x) :
    solvedSplitGame B A W w main head tail S G finish free pivot Sent sent =
      solvedSplitGame B A W' w main head tail S G finish free pivot Sent sent := by
  have columns : B.columns w W A = B.columns w W' A := funext fun s => funext fun i => by
    unfold DirectBatch.columns
    cases s.2 with
    | none => rfl
    | some e =>
      exact congrArg (B.known s i + ·) (cubeSum_congr w fun x below => by rw [same x below])
  unfold solvedSplitGame solvedGame
  simp only [columns]

end ProtogaLattice.Exec.IVC.DirectFresh
