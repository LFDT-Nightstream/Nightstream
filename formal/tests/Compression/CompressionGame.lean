import ProtogaLattice.Spec.Compression.Argument
import tests.Meta.AxiomAudit

/-!
# The compression games: public-coin games, state restoration and the sum-check

Decision record: `paper/decisions/DR-028-akita-compression.md`, unit C2. The compression game library is
ported from SuperNeo at `b4e170d` (`NOTICE`). Each target states theorems of the library as they
are.

* `SumCheckGameSound`: the sum-check as a game. On a path that avoids the bad sets, an accepted
  false claim ends in a false final claim (`sumcheck_avoids`), and each draw has density at most
  `d / |K|` (`sumcheck_densityLe`).
* `StateRestorationSound`: the state-restoration lemma. A prover that asks for at most `q`
  challenges and then names a path breaks a game whose paths that avoid the bad sets end in `Q`
  with probability at most `q ε`, for `ε` a bound on each draw's bad-set density
  (`restore_sound`).
-/

namespace ProtogaLattice.Tests.CompressionGame

open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game

/-- The sum-check as a game of `rounds` rounds of degree `d`: a path that avoids the bad sets and
accepts a false claim ends in a false final claim, and each draw has density at most `d / |K|`. The
first holds when `round` gives the true round polynomials of `truth` below `bound` coordinates, the
second when each round polynomial has degree at most `d`. -/
def SumCheckGameSound : Prop :=
  ∀ (K : Type) [Field K] [Fintype K] [DecidableEq K] (d bound : ℕ),
    (∀ (truth : List K → K) (round : List K → K[X]), RoundTruth d bound truth round →
      ∀ (rounds : ℕ) (point : List K) (claim : K), point.length + rounds ≤ bound →
        (sumcheck d round rounds point claim).Avoids fun result =>
          ∀ final value, result = some (final, value) → claim ≠ truth point →
            value ≠ truth final) ∧
    ∀ round : List K → K[X], (∀ point : List K, point.length < bound → (round point).natDegree ≤ d) →
      ∀ (rounds : ℕ) (point : List K) (claim : K), point.length + rounds ≤ bound →
        (sumcheck d round rounds point claim).DensityLe ((d : ℝ) / Fintype.card K)

theorem sumCheckGameSound : SumCheckGameSound := by
  intro K _ _ _ d bound
  exact ⟨sumcheck_avoids d bound, sumcheck_densityLe d bound⟩

/-- The state-restoration lemma (Fiat–Shamir with a random oracle): if every path of `g` that
avoids the bad sets ends in `Q` and every draw's bad set has density at most `ε ≥ 0`, a strategy
that asks for at most `q` challenges in `restore g q` names a path that is answered and does not end
in `Q` with probability at most `q ε`. -/
def StateRestorationSound : Prop :=
  ∀ (α : Type) (g : Game α) (s : Strategy (Option α)) (Q : α → Prop) (ε : ℝ),
    g.Avoids Q → g.DensityLe ε → 0 ≤ ε → ∀ q : ℕ,
      prob s (restore g q []) (fun r => ¬ ∀ a, r = some a → Q a) ≤ q * ε

theorem stateRestorationSound : StateRestorationSound := fun _ => restore_sound

/-! ## Axiom audit: compression games -/

#audit_axioms ProtogaLattice.Tests.CompressionGame.sumCheckGameSound
#audit_axioms ProtogaLattice.Tests.CompressionGame.stateRestorationSound
#audit_axioms ProtogaLattice.Compression.Game.prob_le_one
#audit_axioms ProtogaLattice.Compression.Game.CostLe.nonneg
#audit_axioms ProtogaLattice.Compression.Game.CostLe.mono
#audit_axioms ProtogaLattice.Compression.Game.expect_mem
#audit_axioms ProtogaLattice.Compression.Game.prob_not_le
#audit_axioms ProtogaLattice.Compression.Game.Avoids.mono
#audit_axioms ProtogaLattice.Compression.Game.avoids_bind
#audit_axioms ProtogaLattice.Compression.Game.Ends.of_forall
#audit_axioms ProtogaLattice.Compression.Game.Ends.mono
#audit_axioms ProtogaLattice.Compression.Game.Avoids.and_ends
#audit_axioms ProtogaLattice.Compression.Game.ends_bind
#audit_axioms ProtogaLattice.Compression.Game.costLe_bind_of
#audit_axioms ProtogaLattice.Compression.Game.costLe_bind
#audit_axioms ProtogaLattice.Compression.Game.density_le
#audit_axioms ProtogaLattice.Compression.Game.draw_step
#audit_axioms ProtogaLattice.Compression.Game.event_ne_top
#audit_axioms ProtogaLattice.Compression.Game.prob_eq_law
#audit_axioms ProtogaLattice.Compression.Game.walk_sound
#audit_axioms ProtogaLattice.Compression.Game.DensityLe.mono
#audit_axioms ProtogaLattice.Compression.Game.CostLe.densityLe
#audit_axioms ProtogaLattice.Compression.Game.DensityLe.node
#audit_axioms ProtogaLattice.Compression.Game.densityLe_bind
#audit_axioms ProtogaLattice.Compression.Game.prob_mono
#audit_axioms ProtogaLattice.Compression.Game.restore_avoids
#audit_axioms ProtogaLattice.Compression.Game.restore_cost
#audit_axioms ProtogaLattice.Compression.Game.restore_sound
#audit_axioms ProtogaLattice.Compression.Game.sumcheck_ends
#audit_axioms ProtogaLattice.Compression.Game.sumcheck_avoids
#audit_axioms ProtogaLattice.Compression.Game.sumcheck_densityLe
#audit_axioms ProtogaLattice.Compression.Game.sumcheck_costLe

end ProtogaLattice.Tests.CompressionGame
