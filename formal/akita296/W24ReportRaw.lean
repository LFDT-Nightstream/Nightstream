import W24ReportSampled

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24.Raw
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open ProtogaLattice.Exec
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Coins (Seed : Type) := Seed × (Fin (2 ^ 110) → Word)

variable {Wire Coord Seed : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  (p : Lazy.StreamFees) (family : ∀ s, Experiment Wire Coord total s)
  (program : SetupVector → Seed → Prover Wire Coord total)

def query (s : SetupVector) (seed : Seed) :=
  Lazy.limit Lazy.requestCap (Lazy.request (family s) (program s seed) (2 ^ 47))

/-- The common computation on raw words. The request fee covers at most four
64-bit attempts per field coordinate, one plain 131-bit word and up to 4096
candidate decodings for each filter, plus cache and continuation work. -/
def run : Computation (Coins Seed) := fun s coins =>
  Steps.reserve (fun _ =>
    (lookup slot p.request (query family program s coins.1) (fun _ => none)
      (2 ^ 110) coins.2).bind fun out =>
        Steps.paid p.output (fun _ => Lazy.select (family s) out.join)) p.setup

def finder := stopped (run p family program) p.time

theorem run_within (s : SetupVector) (coins : Coins Seed) :
    (run p family program s coins).Within
      (Lazy.select (family s)
        (lookup slot p.request (query family program s coins.1) (fun _ => none)
          (2 ^ 110) coins.2).result.join) p.time := by
  unfold run Lazy.StreamFees.time
  refine Steps.reserve_within _ ?_
  have price := lookup_cost slot p.request
    (Lazy.limit_bound Lazy.requestCap (Lazy.request (family s) (program s coins.1) (2 ^ 47)))
    (fun _ => none) coins.2
  refine Steps.Within.bind (a := _) ⟨rfl, price⟩ ?_
  exact Steps.paid_within _ _

theorem finder_eq (s : SetupVector) (coins : Coins Seed) :
    finder p family program s coins =
      Lazy.select (family s)
        (lookup slot p.request (query family program s coins.1) (fun _ => none)
          (2 ^ 110) coins.2).result.join := by
  have h := run_within p family program s coins
  unfold finder stopped
  rw [Steps.runFor_eq, ite_eq_left h.2, Option.join_some, h.1]

theorem stream_le (s : SetupVector) (seed : Seed)
    (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64)) (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128)) :
    (𝔼 tape, if ∃ z, Lazy.finiteFinder p family program s (seed, tape) = some z ∧ Held s z
      then (1 : ℝ) else 0) ≤
    (𝔼 raw, if ∃ z, finder p family program s (seed, raw) = some z ∧ Held s z
      then (1 : ℝ) else 0) + 1 / 2 ^ 16 := by
  simp only [Lazy.finiteFinder_eq, finder_eq]
  exact transfer slot p.request (Lazy.request (family s) (program s seed) (2 ^ 47))
    Lazy.requestCap (tape_law f64 f128) (Lazy.succeeds (family s))
    (by intro out; unfold Lazy.succeeds; split <;> norm_num)

variable [Fintype Seed] [Nonempty Seed]

theorem sampling_le
    (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64)) (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128)) :
    (∑ i : Index, advantage (Lazy.finiteFinder p family program) i) ≤
      1 / 2 ^ 16 + ∑ i : Index, advantage (finder p family program) i := by
  rw [← shared_setup_eq, ← shared_setup_eq, add_comm,
    ← Finset.expect_const (Finset.univ_nonempty (α := SetupVector)) ((1 : ℝ) / 2 ^ 16),
    ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => ?_
  rw [expect_pair, expect_pair, ← Finset.expect_const (Finset.univ_nonempty (α := Seed))
    ((1 : ℝ) / 2 ^ 16), ← Finset.expect_add_distrib]
  exact Finset.expect_le_expect fun seed _ => stream_le p family program s seed f64 f128

/-- Original joint failure on a uniformly sampled setup and independently
sampled prover coins, table and retry tape. The ordinary MSIS solvers use
bounded independent raw words, with a single request tail and a single
sampling loss before the matrix split. The two counts concern words accepted
by the actual filtered slot decoders. -/
theorem failure_le [Finite Wire]
    (bounded : ∀ s seed, (program s seed).QueryBound (2 ^ 21))
    (size : Fintype.card Coord = 128) (length : total = 568)
    {towerError : ℝ} (stages : ∀ s, (family s).error ≤ towerError)
    (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64)) (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128)) :
    failure family program (2 ^ 47) ≤ extractionError (2 ^ 21) (2 ^ 47) towerError +
      (1 / 2 ^ 14 + (1 / 2 ^ 16 + ∑ i : Index, advantage (finder p family program) i)) :=
  (Lazy.failure_finite p family program bounded size length stages).trans
    (add_le_add_right (add_le_add_right (sampling_le p family program f64 f128) _) _)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.run_within
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.sampling_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.failure_le

end
end ProtogaLattice.Akita.Fresh24.W24.Raw
