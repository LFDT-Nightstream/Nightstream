import W24HistoryObserverQuery

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.W24.HistoryObserver

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open ProtogaLattice.Exec
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Wire Coord Seed : Type} [Fintype Coord] [DecidableEq Coord] {total n : ℕ}
  (p : Lazy.StreamFees) (family : ∀ s, Experiment Wire Coord total s)
  (program : Fin n → SetupVector → Seed → Prover Wire Coord total)
  (event : ∀ s, Seed → Observations (family s) n → Prop)
  {Output : SetupVector → Type}
  (project : ∀ s, Seed → Observations (family s) n → Option (Output s))
  (s : SetupVector)

/-- Setup covers the common challenge and initialization of all runs. Each
request covers the cache lookup, any sampling and the continuation through
the next request, including run boundaries. Output covers the joint projection. -/
def time (length : ℕ) : ℕ := p.setup + 1 + ((p.request + 1) * HistoryCost.fuel length + (p.output + 1))

def query (seed : Seed) :=
  Lazy.limit (HistoryCost.fuel n) (request (family s) (fun i => program i s seed))

def observed (coins : Raw.Coins Seed) : Option (Observations (family s) n) :=
  (Raw.lookup Raw.slot p.request (query family program s coins.1) (fun _ => none)
    (2 ^ 110) coins.2).result.join

def action (coins : Raw.Coins Seed) : Steps (Option (Output s)) :=
  Steps.reserve (fun _ =>
    (Raw.lookup Raw.slot p.request (query family program s coins.1) (fun _ => none)
      (2 ^ 110) coins.2).bind fun out =>
        Steps.paid p.output (fun _ => out.join.bind (project s coins.1))) p.setup

theorem action_within (coins : Raw.Coins Seed) :
    (action p family program project s coins).Within
      ((observed p family program s coins).bind (project s coins.1)) (time p n) := by
  unfold action time
  refine Steps.reserve_within _ ?_
  have price := Raw.lookup_cost Raw.slot p.request
    (Lazy.limit_bound (HistoryCost.fuel n) (request (family s) (fun i => program i s coins.1)))
    (fun _ => none) coins.2
  refine Steps.Within.bind (a := _) ⟨rfl, price⟩ ?_
  exact Steps.paid_within _ _

def occurs (seed : Seed) (out : Option (Observations (family s) n)) : Prop :=
  ∃ obs, out = some obs ∧ event s seed obs

variable [Fintype Seed]

def rawChance : ℝ :=
  𝔼 coins : Raw.Coins Seed,
    if occurs family event s coins.1 (observed p family program s coins) then (1 : ℝ) else 0

theorem rawChance_le_action (success : ∀ s, Seed → Output s → Prop)
    (checked : ∀ seed obs, event s seed obs → ∃ z, project s seed obs = some z ∧ success s seed z) :
    rawChance p family program event s ≤ 𝔼 coins : Raw.Coins Seed,
      if ∃ z, (action p family program project s coins).runFor (time p n) = some (some z) ∧
        success s coins.1 z then (1 : ℝ) else 0 := by
  refine Finset.expect_le_expect fun coins _ => ?_
  have act := action_within p family program project s coins
  rw [Steps.runFor_eq, ite_eq_left act.2, act.1]
  split
  · rename_i occurred
    obtain ⟨obs, eq, hit⟩ := occurred
    obtain ⟨z, hz, ok⟩ := checked coins.1 obs hit
    exact le_of_eq (ite_eq_left ⟨z, by rw [eq, Option.bind_some, hz], ok⟩).symm
  · split <;> norm_num

variable [Finite Wire]

def chance : ℝ :=
  𝔼 sample : Samples Seed Wire Coord total (2 ^ 47),
    if event s sample.1 (observe (family s) (fun i => program i s sample.1) sample.2)
      then (1 : ℝ) else 0

theorem transfer_event [Nonempty Seed]
    (length_le : n ≤ 64) (bounded : ∀ i seed, (program i s seed).QueryBound (HistoryCost.queries n))
    (size : Fintype.card Coord = 128) (length : total = 568) :
    chance family program event s ≤
      1 / 2 ^ 20 + (1 / 2 ^ 20 + rawChance p family program event s) := by
  unfold chance rawChance
  rw [← add_assoc, expect_pair, expect_pair, ← Finset.expect_const (Finset.univ_nonempty (α := Seed))
    ((1 : ℝ) / 2 ^ 20 + 1 / 2 ^ 20), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun seed _ => ?_
  let test := fun out => if occurs family event s seed out then (1 : ℝ) else 0
  have valid : Raw.Valid test := by intro out; unfold test; split <;> norm_num
  let batch := fun i => program i s seed
  have limited : ∀ i, (batch i).QueryBound (HistoryCost.queries n) := fun i => bounded i seed
  have ideal := Lazy.ideal_le_stream (request (family s) batch) (HistoryCost.fits n).2 (HistoryCost.fits n).1 test valid
  rw [add_assoc]
  refine le_of_eq_of_le ?_ (ideal.trans (add_le_add (overflow (family s) batch length_le limited size length) ?_))
  · refine (Fintype.expect_equiv (Lazy.experiments (family s) (2 ^ 47)) _ _ fun σ => ?_).symm
    rw [reads _ _ limited σ]
    simp only [batch, test, occurs, Option.some.injEq, exists_eq_left']
  · rw [add_comm]
    exact Raw.transfer Raw.slot p.request (request (family s) batch) (HistoryCost.fuel n) SmallLoss.tape_law test valid

theorem transfer_action [Nonempty Seed] (success : ∀ s, Seed → Output s → Prop)
    (checked : ∀ seed obs, event s seed obs → ∃ z, project s seed obs = some z ∧ success s seed z)
    (length_le : n ≤ 64) (bounded : ∀ i seed, (program i s seed).QueryBound (HistoryCost.queries n))
    (size : Fintype.card Coord = 128) (length : total = 568) :
    chance family program event s ≤ 1 / 2 ^ 20 + (1 / 2 ^ 20 + 𝔼 coins : Raw.Coins Seed,
      if ∃ z, (action p family program project s coins).runFor (time p n) = some (some z) ∧
        success s coins.1 z then (1 : ℝ) else 0) :=
  (transfer_event p family program event s length_le bounded size length).trans
    (add_le_add le_rfl (add_le_add le_rfl
      (rawChance_le_action p family program event project s success checked)))

end
end ProtogaLattice.Akita.Fresh24.W24.HistoryObserver

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.action_within
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.rawChance_le_action
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.transfer_event
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.transfer_action
