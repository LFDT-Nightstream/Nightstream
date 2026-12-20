import W24ReportSolver
import W24ReportFuel
import W24ReportTape

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.W24.Lazy
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec
open scoped BigOperators

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E

noncomputable section

def expectedRequests : ℕ := (129 * (2 ^ 21 + 568) + 2) * 949980807793672191

def requestCap : ℕ := 2 ^ 14 * expectedRequests

theorem fits_stream : 0 < requestCap ∧ requestCap ≤ 2 ^ 110 := by decide

/-- Additional transition fees. Initialization covers the setup registry, the
adaptive statement and work through the first oracle request. Each request
covers addressing, cache access, sampling and the entire continuation to the
next request or final result, including any verifier, nonce and algebra work.
Output covers conversion of that result to a break. -/
structure StreamFees where
  setup : ℕ
  request : ℕ
  output : ℕ

def StreamFees.time (p : StreamFees) :=
  p.setup + 1 + ((p.request + 1) * requestCap + (p.output + 1))

abbrev Frozen (Seed : Type) := Seed × (Fin (2 ^ 110) → Slot)

variable {Wire Coord Seed : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {s : SetupVector} (x : Experiment Wire Coord total s) (prover : Prover Wire Coord total)

def select (out : Option (Observation x)) : Option (Break s) :=
  out.bind fun y => y.2.bind Sum.getRight?

def succeeds (out : Option (Observation x)) : ℝ :=
  if ∃ z, select x out = some z ∧ Held s z then 1 else 0

theorem solver_transfer [Finite Wire] (h : prover.QueryBound (2 ^ 21))
    (size : Fintype.card Coord = 128) (length : total = 568) :
    (𝔼 coins : Coins Wire Coord total (2 ^ 47),
      if ∃ z, x.attempt prover coins = some z ∧ Held s z then (1 : ℝ) else 0) ≤
    1 / 2 ^ 14 + (𝔼 tape : Fin (2 ^ 110) → Slot,
      succeeds x (stream (request x prover (2 ^ 47)) requestCap tape)) := by
  have bound := ideal_le_stream (request x prover (2 ^ 47)) fits_stream.2 fits_stream.1
    (succeeds x) (fun _ => by unfold succeeds; split <;> norm_num)
  refine le_of_eq_of_le ?_ (bound.trans (add_le_add_left ?_ _))
  · refine (Fintype.expect_equiv (experiments x (2 ^ 47)) _ _ fun σ => ?_).symm
    rw [(reads x prover h σ).1]
    rfl
  · refine (div_le_div_of_nonneg_right (requests_le x prover h _) (by positivity)).trans ?_
    rw [volume, Fintype.card_option, size, length]
    norm_num [requestCap, expectedRequests]

variable (p : StreamFees) (family : ∀ s, Experiment Wire Coord total s)
  (program : SetupVector → Seed → Prover Wire Coord total)

def finiteRun : Computation (Frozen Seed) :=
  fun s sample =>
    Steps.reserve (fun _ =>
      let q := request (family s) (program s sample.1) (2 ^ 47)
      (paidDraw p.request (limit requestCap q) ∅ (fun _ => Classical.arbitrary Slot)
        (2 ^ 110) sample.2).bind fun out =>
          Steps.paid p.output (fun _ => select (family s) out.join)) p.setup

theorem finiteRun_within (s : SetupVector) (sample : Frozen Seed) :
    (finiteRun p family program s sample).Within
      (select (family s)
        (stream (request (family s) (program s sample.1) (2 ^ 47)) requestCap sample.2)) p.time := by
  unfold finiteRun StreamFees.time
  refine Steps.reserve_within _ ?_
  refine (paidDraw_within p.request (limit_bound requestCap _) _ _ _).bind ?_
  exact Steps.paid_within _ _

def finiteFinder : Attempt (Frozen Seed) := stopped (finiteRun p family program) p.time

theorem finiteFinder_eq (s : SetupVector) (sample : Frozen Seed) :
    finiteFinder p family program s sample = select (family s)
      (stream (request (family s) (program s sample.1) (2 ^ 47)) requestCap sample.2) := by
  have h := finiteRun_within p family program s sample
  unfold finiteFinder stopped
  rw [Steps.runFor_eq, ite_eq_left h.2, Option.join_some, h.1]

variable [Finite Wire] [Fintype Seed] [Nonempty Seed]

theorem binding_finite
    (bounded : ∀ s seed, (program s seed).QueryBound (2 ^ 21))
    (size : Fintype.card Coord = 128) (length : total = 568) :
    bindingChance family program (2 ^ 47) ≤ 1 / 2 ^ 14 +
      ∑ i : Index, advantage (finiteFinder p family program) i := by
  rw [← shared_setup_eq, ← Finset.expect_const (Finset.univ_nonempty (α := SetupVector))
    ((1 : ℝ) / 2 ^ 14), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => ?_
  rw [expect_pair, expect_pair, ← Finset.expect_const (Finset.univ_nonempty (α := Seed))
    ((1 : ℝ) / 2 ^ 14), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun seed _ => ?_
  simp only [finiteFinder_eq]
  exact solver_transfer (family s) (program s seed) (bounded s seed) size length

/-- The original joint failure event is bounded by stage and retry errors, one
common request tail and 39 ordinary MSIS solvers. Each solver uses one matrix,
a finite uniform setup complement, an independent prover seed and a finite iid
slot stream. The request cap also bounds the number of new samples. -/
theorem failure_finite
    (bounded : ∀ s seed, (program s seed).QueryBound (2 ^ 21))
    (size : Fintype.card Coord = 128) (length : total = 568)
    {towerError : ℝ} (stages : ∀ s, (family s).error ≤ towerError) :
    failure family program (2 ^ 47) ≤ extractionError (2 ^ 21) (2 ^ 47) towerError +
      (1 / 2 ^ 14 + ∑ i : Index, advantage (finiteFinder p family program) i) :=
  (failure_le_binding family program bounded stages (by decide)).trans
    (add_le_add_right (binding_finite p family program bounded size length) _)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.solver_transfer
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.finiteRun_within
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.binding_finite
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.failure_finite

end
end ProtogaLattice.Akita.Fresh24.W24.Lazy
