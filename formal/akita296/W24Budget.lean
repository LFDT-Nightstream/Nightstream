import W24Recovery
import W24ReportSolver
import W24ReportEvent
import W24ErrorTight

/-! Akita (198)–(200) and Theorem 10.45, specialized to DR-034.
The probabilities below are joint with original acceptance. Matrix assumptions
are indexed by the actual solver, its fresh matrix and its time limit. -/

set_option maxRecDepth 8192
set_option maxHeartbeats 3000000
namespace ProtogaLattice.Akita.Fresh24.Starstream

open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec
open W24Link (Coord)
open W24 (SetupVector Index Challenge)
open scoped BigOperators

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

abbrev Program (Id Seed : Type) := SetupVector → Seed → Producer Id
abbrev Randomness (Id Seed : Type) := W24.Samples Seed (Message Id) Coord 568 (2 ^ 47)
abbrev MatrixCoins (Seed : Type) := SetupVector × W24.Raw.Coins Seed

variable {Id Seed : Type} {A : Type} [Registration A] (registry : Id → A) (program : Program Id Seed)

def Limited (queries : ℕ) : Prop := ∀ setup seed, (program setup seed).QueryBound queries

structure Budget where
  queries : ℕ
  upper : queries ≤ 2 ^ 21
  work : W24.Lazy.StreamFees

def Budget.time (p : Budget) := W24.Priced.time p.queries p.work

def Miss (setup : SetupVector) (sample : Randomness Id Seed) : Prop :=
  Accepted registry setup (original registry setup (program setup sample.1) sample.2.1) ∧
    ¬ Recovered registry setup (program setup sample.1) sample.2

variable (prices : Budget) (fees : W24.SolverFees)

def limit (i : Index) := fees.limit prices.time i

def solver (i : Index) :=
  W24.strictSolver fees (W24.Priced.run prices.queries prices.work (experiment registry) program)
    prices.time i

theorem solver_cost (i : Index) (matrix : Challenge i) (coins : MatrixCoins Seed) :
    (solver registry program prices fees i matrix coins).cost ≤ limit prices fees i :=
  (W24.strictSolver_within fees (W24.Priced.run prices.queries prices.work (experiment registry) program)
    prices.time i matrix coins).2

variable [Finite Id] [Fintype Seed]

/-- Fix the program before drawing setup. Sample setup, the program's random
tape, the original challenge table and private retry tables independently. -/
def probability (event : SetupVector → Randomness Id Seed → Prop) : ℝ :=
  𝔼 s : SetupVector, 𝔼 sample : Randomness Id Seed, if event s sample then (1 : ℝ) else 0

theorem probability_mono {a b : SetupVector → Randomness Id Seed → Prop}
    (contained : ∀ s sample, a s sample → b s sample) :
    probability a ≤ probability b := by
  refine Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun sample _ => ?_
  split_ifs with ha hb hb
  · exact le_rfl
  · exact (hb (contained _ _ ha)).elim
  · exact zero_le_one
  · exact le_rfl

def matrixSuccess (i : Index) : ℝ :=
  𝔼 M : Challenge i, 𝔼 coins : MatrixCoins Seed,
    let action := solver registry program prices fees i M coins
    if action.cost ≤ limit prices fees i ∧ action.result.isSome then (1 : ℝ) else 0

omit [Finite Id] in
theorem matrix_exact (i : Index) :
    matrixSuccess registry program prices fees i =
      W24.advantage (W24.stopped (W24.Priced.run prices.queries prices.work (experiment registry) program)
        prices.time) i := by
  rw [← W24.strictSolver_chance fees]
  refine Finset.expect_congr rfl fun M _ => Finset.expect_congr rfl fun coins _ => ?_
  exact if_congr (and_iff_right (solver_cost registry program prices fees i M coins)) rfl rfl

private theorem indicator_mono {a b : Prop} [Decidable a] [Decidable b]
    (implies : a → b) : (if a then (1 : ℝ) else 0) ≤ if b then 1 else 0 := by
  split_ifs with ha hb hb
  · exact le_rfl
  · exact (hb (implies ha)).elim
  · exact zero_le_one
  · exact le_rfl

theorem miss_le_failure :
    probability (Miss registry program) ≤ W24.failure (experiment registry) program (2 ^ 47) := by
  unfold probability W24.failure
  refine Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun sample _ => ?_
  refine indicator_mono fun bad => ?_
  exact ⟨(accepted_original registry s (program s sample.1) sample.2).mpr bad.1,
    fun ok => bad.2 (recovered_original registry s (program s sample.1) sample.2 ok)⟩

theorem numerical_checkpoint :
    W24.extractionError prices.queries (2 ^ 47) (towerError E Replay.CodeSlot.kept64) ≤ 1 / 2 ^ 17 :=
  Moments.checkpointError_le («E» := Fq2 Memory.fieldModulus 2) (budget := 2 ^ 47) rfl prices.upper le_rfl

variable [Nonempty Seed]

theorem reduction (limited : Limited program prices.queries) :
    probability (Miss registry program) ≤ 1 / 2 ^ 17 + 1 / 2 ^ 14 + 1 / 2 ^ 16 +
      ∑ i : Index, matrixSuccess registry program prices fees i := by
  have h := W24.Priced.failure_add_event prices.queries prices.work (experiment registry) program
    (fun _ _ _ => False) (fun _ _ _ impossible => impossible.elim) prices.upper limited (Fintype.card_fin _) rfl
    (fun s => (stages registry s).le) Moments.filtered64 Moments.filtered128
  simp only [W24.Raw.chance, W24.Priced.rawChance, W24.Raw.occurs, and_false, exists_false,
    ite_false, Finset.expect_const_zero, add_zero] at h
  refine (miss_le_failure registry program).trans (h.trans ?_)
  rw [add_assoc, add_assoc]
  apply add_le_add (numerical_checkpoint prices)
  apply add_le_add le_rfl
  apply le_of_eq
  exact congrArg (_ + ·) (Finset.sum_congr rfl fun i _ => (matrix_exact registry program prices fees i).symm)

theorem opening_loss (limited : Limited program prices.queries)
    (msis : ∀ i : Index, matrixSuccess registry program prices fees i ≤ 1 / 2 ^ 18) :
    probability (Miss registry program) ≤ 61 / 2 ^ 18 := by
  refine (reduction registry program prices fees limited).trans ?_
  have total := Finset.sum_le_sum (s := Finset.univ) (fun i _ => msis i)
  refine (add_le_add_right total _).trans ?_
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, W24.occurrences]
  norm_num

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.solver_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.probability_mono
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.matrix_exact
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.miss_le_failure
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.numerical_checkpoint
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.reduction
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.opening_loss

end
end ProtogaLattice.Akita.Fresh24.Starstream
