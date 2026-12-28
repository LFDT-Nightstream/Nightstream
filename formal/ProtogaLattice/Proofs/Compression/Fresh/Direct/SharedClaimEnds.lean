import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimPublic
import ProtogaLattice.Proofs.Compression.Commit.PublicGameReads

/-!
# The shared sum-check's public result has a point of the table's length

The last test of the shared sum-check evaluates the table at the point of the main
sum-check. Every public result has a point of `w` coordinates, so the test reads the first
`2^w` cells of the table and no other.

* `publicSumcheck_ends`, `publicMainGame_ends`, `publicSharedGame_ends`: the length of the
  point of each public result.
* `sharedTest_congr`: **the last test of two tables that agree below `2^w` is one test**, at
  a result whose point has `w` coordinates.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Sumcheck

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {Ts : Type}

theorem publicSumcheck_ends {d : ℕ} (codec : RoundCodec K d) (round : Ts → List K → K[X]) :
    ∀ (rounds : ℕ) (point : List K) (claim : K),
      (publicSumcheck codec round rounds point claim).Ends fun res =>
        res.1.length = point.length + rounds
  | 0, _, _ => rfl
  | rounds + 1, point, claim => fun m c =>
      (publicSumcheck_ends codec round rounds (point ++ [c]) _).mono fun res same => by
        rw [same, List.length_append, List.length_singleton]
        omega

end Sumcheck

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {Ts : Type}

theorem publicMainGame_ends (wVars k eCount : ℕ) (W : Ts → ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    (publicMainGame wVars k eCount W G v).Ends fun p => p.2.2.1.length = wVars :=
  fun _ _ => (publicSumcheck_ends _ _ wVars [] _).bind fun res same => by
    show res.1.length = wVars
    rw [same]
    exact Nat.zero_add _

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E)
  (W : Ts → ℕ → E) (w : ℕ)

theorem publicSharedGame_ends {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D)
    (sideRounds : ℕ) (sideClaim : E) (truth : Ts → List E → E) (round : Ts → List E → E[X])
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) :
    (publicSharedGame B A W w codec sideRounds sideClaim truth round G finish Named named).Ends
      fun o => ∀ p, o = some p → p.2.2.2.2.1.length = w := by
  intro α γ β mix
  refine TGame.Ends.bind (Q := fun _ => True) (fun res _ => ?_)
    ((publicSumcheck_ends _ _ _ _ _).mono fun _ _ => trivial)
  intro m
  by_cases middle : res.2 = terminal B (α, γ, β, res.1, res.2) (named m) +
      mix * finish res.1 (named m)
  · beta_reduce
    rw [ite_eq_left middle]
    refine TGame.Ends.bind (fun p same => ?_) (publicMainGame_ends w k eqs W (G res.1) (named m))
    intro q result
    obtain rfl := Option.some.inj result
    exact same
  · beta_reduce
    rw [ite_eq_right middle]
    exact fun q result => nomatch result

omit [Fintype E] in
/-- **The last test of two tables that agree below `2^w` is one test**, at a public result
whose point has `w` coordinates. -/
theorem sharedTest_congr {Named : Type} {W W' : ℕ → E} (G : List E → Fin k → Fin eqs → ℕ → E)
    (o : Option (List E × Named × E × E × List E × E))
    (sized : ∀ p, o = some p → p.2.2.2.2.1.length = w) (same : ∀ x < 2 ^ w, W x = W' x) :
    sharedTest W G o = sharedTest W' G o := by
  cases o with
  | none => rfl
  | some p =>
    have length := sized p rfl
    show mainTest W (G p.1) p.2.2 = mainTest W' (G p.1) p.2.2
    unfold mainTest
    rw [mle_congr p.2.2.2.2.1 fun i below => same i (length ▸ below)]

end ProtogaLattice.Exec.IVC.DirectFresh
