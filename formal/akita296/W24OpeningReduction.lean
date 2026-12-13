import W24OpeningLimit
import W24ReportSolver

set_option autoImplicit false
set_option maxRecDepth 6144
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.W24.Opening

open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec
open W24Link (Coord Path)
open scoped BigOperators

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

abbrev ProverFamily (Wire Seed : Type) := SetupVector → Seed → Prover Wire Coord 568

variable {Wire Seed : Type} {f : Format Wire} {accept : SetupVector → Path E Wire → Prop}
  (family : ∀ s, Engine f s (accept s)) (program : ProverFamily Wire Seed)
  (q : ℕ) (stream : Lazy.StreamFees) (fees : SolverFees)

def run : Computation (Raw.Coins Seed) := fun s coins =>
  (family s).action (program s coins.1) q stream coins.2

def search := stopped (run family program q stream) (time q stream)

theorem search_eq (s : SetupVector) (coins : Raw.Coins Seed) :
    search family program q stream s coins =
      (family s).select ((family s).observed (program s coins.1) q stream coins.2) := by
  have h := (family s).action_within (program s coins.1) q stream coins.2
  unfold search stopped run
  rw [Steps.runFor_eq, ite_eq_left h.2, Option.join_some, h.1]

def solver := strictSolver fees (run family program q stream) (time q stream)

theorem solver_cost (i : Index) (matrix : Challenge i) (coins : SetupVector × Raw.Coins Seed) :
    (solver family program q stream fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + time q stream) :=
  (strictSolver_within fees (run family program q stream) (time q stream) i matrix coins).2

variable [Fintype Seed]

def fixed (s : SetupVector) : ℝ :=
  𝔼 coins : Raw.Coins Seed,
    if (finder (search family program q stream) s coins).isSome then (1 : ℝ) else 0

def fixedView (s : SetupVector) (i : Index) : ℝ :=
  𝔼 coins : Raw.Coins Seed,
    let action := solver family program q stream fees i (Setup.view (views.get i) s) (s, coins)
    if action.cost ≤ fees.limit (time q stream) i ∧ action.result.isSome then (1 : ℝ) else 0

def ordinary (i : Index) : ℝ :=
  𝔼 matrix : Challenge i, 𝔼 coins : SetupVector × Raw.Coins Seed,
    let action := solver family program q stream fees i matrix coins
    if action.cost ≤ fees.limit (time q stream) i ∧ action.result.isSome then (1 : ℝ) else 0

private theorem named (s : SetupVector) (i : Index) :
    fixedView family program q stream fees s i =
      𝔼 coins : Raw.Coins Seed, if ∃ out,
        finder (search family program q stream) s coins = some out ∧ out.1 = i then (1 : ℝ) else 0 := by
  refine Finset.expect_congr rfl fun coins _ => if_congr ?_ rfl rfl
  rw [SolverFees.limit, and_iff_right (solver_cost family program q stream fees i _ _)]
  unfold solver
  rw [(strictSolver_within _ _ _ _ _ _).1]
  unfold solve
  rw [Setup.embedded_isSome]
  change (∃ out, finder (search family program q stream)
    (Setup.embed (views.get i) (Setup.view (views.get i) s) s) coins = some out ∧ out.1 = i) ↔ _
  rw [Setup.embed_view]

theorem fixed_sum (s : SetupVector) :
    fixed family program q stream s = ∑ i, fixedView family program q stream fees s i := by
  simp only [named, fixed]
  rw [← Finset.expect_sum_comm]
  refine Finset.expect_congr rfl fun coins _ => ?_
  rcases finder (search family program q stream) s coins with _ | out <;> simp

theorem ordinary_eq (i : Index) :
    ordinary family program q stream fees i = advantage (search family program q stream) i := by
  rw [search, ← strictSolver_chance fees]
  refine Finset.expect_congr rfl fun matrix _ => Finset.expect_congr rfl fun coins _ => ?_
  exact if_congr (and_iff_right (solver_cost family program q stream fees i matrix coins)) rfl rfl

theorem ordinary_sum :
    (𝔼 s : SetupVector, fixed family program q stream s) =
      ∑ i, ordinary family program q stream fees i := by
  simp only [ordinary_eq, fixed, finder_iff]
  exact shared_setup_eq (search family program q stream)

variable [Finite Wire] [Nonempty Seed]

def missed (s : SetupVector) : ℝ :=
  𝔼 seed, (family s).failure (program s seed) (2 ^ 47)

theorem pinned_bound (s : SetupVector) (bound : ∀ seed, (program s seed).QueryBound q)
    (fits : q ≤ 2 ^ 21) :
    missed family program s ≤ 22 / 2 ^ 18 + fixed family program q stream s := by
  unfold missed fixed
  rw [expect_pair, ← Finset.expect_const (Finset.univ_nonempty (α := Seed)) ((22 : ℝ) / 2 ^ 18),
    ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun seed _ =>
    ((family s).failure_stopped (program s seed) q stream (bound seed) fits).trans
      (add_le_add le_rfl (Finset.expect_le_expect fun raw _ => le_of_eq ?_))
  unfold Engine.hit
  refine if_congr ?_ rfl rfl
  rw [finder_iff, search_eq]

theorem uniform_bound (bound : ∀ s seed, (program s seed).QueryBound q) (fits : q ≤ 2 ^ 21) :
    (𝔼 s : SetupVector, missed family program s) ≤
      22 / 2 ^ 18 + ∑ i, ordinary family program q stream fees i := by
  rw [← ordinary_sum, ← Finset.expect_const (Finset.univ_nonempty (α := SetupVector)) ((22 : ℝ) / 2 ^ 18),
    ← Finset.expect_add_distrib]
  exact Finset.expect_le_expect fun s _ => pinned_bound family program q stream s (bound s) fits

end
end ProtogaLattice.Akita.Fresh24.W24.Opening

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.solver_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.fixed_sum
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.ordinary_sum
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.pinned_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.uniform_bound
