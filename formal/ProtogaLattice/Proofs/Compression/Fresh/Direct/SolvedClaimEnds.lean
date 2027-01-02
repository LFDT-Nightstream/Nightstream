import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedClaimPublic
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimEnds

/-!
# The public result of the game on two committed tables has a point of the tables' length

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, sections 17 and 20.

The last test of `solvedSplitGame` on two committed tables evaluates each table at the point
of the main sum-check. Every public result has a point of `w` coordinates, so the test reads
the first `2^w` cells of each of the two tables and no other.

* `publicPairMainGame_ends`, `publicSolvedSplitGame_ends`: the length of the point of each
  public result.
* `pairTest_congr`, `solvedTest_congr`: **the last test of two pairs of tables that agree
  below `2^w`, table by table, is one test**, at a result whose point has `w` coordinates.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {Ts : Type} {k eqs : ℕ}

omit [Field E] [Fintype E] [DecidableEq E] in
theorem ends_true {P : Type} (g : TGame Ts P) : g.Ends fun _ => True := by
  induction g with
  | pure p => trivial
  | draw C bad next ih => exact fun c => ih c
  | recv M next ih => exact fun m => ih m

theorem publicPairMainGame_ends (wVars k eCount : ℕ) (early : ℕ → Bool) (F M : Ts → ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    (publicPairMainGame wVars k eCount early F M G v).Ends fun p => p.2.2.1.length = wVars :=
  fun _ _ => (publicSumcheck_ends _ _ wVars [] _).bind fun res same => by
    show res.1.length = wVars
    rw [same]
    exact Nat.zero_add _

omit [Fintype E] in
/-- **The last test of the main sum-check on two pairs of tables that agree below `2^w`,
table by table, is one test**, at a result whose point has `w` coordinates. -/
theorem pairTest_congr {w k eCount : ℕ} (early : ℕ → Bool) {F F' M M' : ℕ → E}
    (G : Fin k → Fin eCount → ℕ → E) (p : E × E × List E × E) (sized : p.2.2.1.length = w)
    (first : ∀ x < 2 ^ w, F x = F' x) (main : ∀ x < 2 ^ w, M x = M' x) :
    pairTest early F M G p = pairTest early F' M' G p := by
  unfold pairTest
  rw [mle_congr p.2.2.1 fun i below => first i (sized ▸ below),
    mle_congr p.2.2.1 fun i below => main i (sized ▸ below)]

variable (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : Ts → ℕ → E) (w : ℕ)

theorem publicSolvedSplitGame_ends (early : ℕ → Bool) (F M : Ts → ℕ → E) {D : ℕ}
    (head : (Fin B.n → E) → RoundCodec E D)
    (tail : (Fin B.n → E) → E → RoundCodec E D) (sideRounds : ℕ) (sideClaim : E)
    (truth : Ts → List E → E) (round : Ts → List E → E[X])
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (free : Fin k → Fin eqs → Bool) (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) :
    (publicSolvedSplitGame B A W w early F M head tail sideRounds sideClaim truth round G
      finish free pivot Sent sent).Ends fun o => o.2.2.2.2.2.1.length = w := by
  intro α γ β mix
  refine TGame.Ends.bind (Q := fun _ => True) (fun res _ => ?_) (ends_true _)
  intro m
  exact TGame.Ends.bind (fun p same => same) (publicPairMainGame_ends w k eqs early F M _ _)

omit [Fintype E] in
/-- **The last test of the game on two pairs of tables that agree below `2^w`, table by
table, is one test**, at a public result whose point has `w` coordinates. -/
theorem solvedTest_congr {Sent : Type} (early : ℕ → Bool) {F F' M M' : ℕ → E}
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (free : Fin k → Fin eqs → Bool) (pivot : Fin k × Fin eqs)
    (sent : Sent → Fin k → Fin eqs → E) (o : SolvedEnd E Sent)
    (sized : o.2.2.2.2.2.1.length = w) (first : ∀ x < 2 ^ w, F x = F' x)
    (main : ∀ x < 2 ^ w, M x = M' x) :
    solvedTest B early F M G finish free pivot sent o =
      solvedTest B early F' M' G finish free pivot sent o :=
  pairTest_congr early _ o.2.2.2 sized first main

end ProtogaLattice.Exec.IVC.DirectFresh
