import W24ReportRaw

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

variable {Wire Coord Seed : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  (p : Lazy.StreamFees) (family : ∀ s, Experiment Wire Coord total s)
  (program : SetupVector → Seed → Prover Wire Coord total)
  (event : ∀ s, Seed → Lazy.Observation (family s) → Prop)
  {Output : SetupVector → Type}
  (project : ∀ s, Seed → Lazy.Observation (family s) → Option (Output s))

def observed (s : SetupVector) (coins : Coins Seed) : Option (Lazy.Observation (family s)) :=
  (lookup slot p.request (query family program s coins.1) (fun _ => none)
    (2 ^ 110) coins.2).result.join

/-- The output fee covers the entire projection on completed observations. -/
def action (s : SetupVector) (coins : Coins Seed) : Steps (Option (Output s)) :=
  Steps.reserve (fun _ =>
    (lookup slot p.request (query family program s coins.1) (fun _ => none)
      (2 ^ 110) coins.2).bind fun out =>
        Steps.paid p.output (fun _ => out.join.bind (project s coins.1))) p.setup

theorem action_within (s : SetupVector) (coins : Coins Seed) :
    (action p family program project s coins).Within
      ((observed p family program s coins).bind (project s coins.1)) p.time := by
  unfold action Lazy.StreamFees.time
  refine Steps.reserve_within _ ?_
  have price := lookup_cost slot p.request
    (Lazy.limit_bound Lazy.requestCap (Lazy.request (family s) (program s coins.1) (2 ^ 47)))
    (fun _ => none) coins.2
  refine Steps.Within.bind (a := _) ⟨rfl, price⟩ ?_
  exact Steps.paid_within _ _

def occurs (s : SetupVector) (seed : Seed) (out : Option (Lazy.Observation (family s))) : Prop :=
  ∃ y, out = some y ∧ event s seed y

variable [Fintype Seed]

def rawChance : ℝ :=
  𝔼 s : SetupVector, 𝔼 coins : Coins Seed,
    if occurs family event s coins.1 (observed p family program s coins) then (1 : ℝ) else 0

theorem rawChance_le_action (success : ∀ s, Seed → Output s → Prop)
    (checked : ∀ s seed obs, event s seed obs → ∃ z, project s seed obs = some z ∧ success s seed z) :
    rawChance p family program event ≤ 𝔼 s : SetupVector, 𝔼 coins : Coins Seed,
      if ∃ z, (action p family program project s coins).runFor p.time = some (some z) ∧
        success s coins.1 z then (1 : ℝ) else 0 := by
  refine Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun coins _ => ?_
  split
  · rename_i h
    obtain ⟨y, hy, hey⟩ := h
    obtain ⟨z, hz, ok⟩ := checked s coins.1 y hey
    refine le_of_eq (ite_eq_left ⟨z, ?_, ok⟩).symm
    have ha := action_within p family program project s coins
    rw [Steps.runFor_eq, ite_eq_left ha.2, ha.1, hy, Option.bind_some, hz]
  · split <;> norm_num

variable [Finite Wire] [Nonempty Seed]

def chance : ℝ :=
  𝔼 s : SetupVector, 𝔼 sample : Samples Seed Wire Coord total (2 ^ 47),
    if event s sample.1 (Lazy.observe (family s) (program s sample.1) sample.2)
      then (1 : ℝ) else 0

theorem transfer_event
    (bounded : ∀ s seed, (program s seed).QueryBound (2 ^ 21))
    (size : Fintype.card Coord = 128) (length : total = 568)
    (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64)) (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128)) :
    chance family program event ≤ 1 / 2 ^ 14 + (1 / 2 ^ 16 + rawChance p family program event) := by
  unfold chance rawChance
  rw [← add_assoc, ← Finset.expect_const (Finset.univ_nonempty (α := SetupVector))
    ((1 : ℝ) / 2 ^ 14 + 1 / 2 ^ 16), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => ?_
  rw [expect_pair, expect_pair, ← Finset.expect_const (Finset.univ_nonempty (α := Seed))
    ((1 : ℝ) / 2 ^ 14 + 1 / 2 ^ 16), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun seed _ => ?_
  let test := fun out => if occurs family event s seed out then (1 : ℝ) else 0
  have ok : Valid test := by intro out; unfold test; split <;> norm_num
  have bound := Lazy.ideal_le_stream (Lazy.request (family s) (program s seed) (2 ^ 47))
    Lazy.fits_stream.2 Lazy.fits_stream.1 test ok
  rw [add_assoc]
  refine le_of_eq_of_le ?_ (bound.trans (add_le_add ?_ ?_))
  · refine (Fintype.expect_equiv (Lazy.experiments (family s) (2 ^ 47)) _ _ fun σ => ?_).symm
    rw [(Lazy.reads _ _ (bounded s seed) σ).1]
    simp only [test, occurs, Option.some.injEq, exists_eq_left']
  · refine (div_le_div_of_nonneg_right (Lazy.requests_le _ _ (bounded s seed) _) (by positivity)).trans ?_
    rw [Lazy.volume, Fintype.card_option, size, length]
    norm_num [Lazy.requestCap, Lazy.expectedRequests]
  · rw [add_comm]
    exact transfer slot p.request (Lazy.request (family s) (program s seed) (2 ^ 47))
      Lazy.requestCap (tape_law f64 f128) test ok

def either (s : SetupVector) (seed : Seed) (obs : Lazy.Observation (family s)) :=
  (∃ z, Lazy.select (family s) (some obs) = some z ∧ Held s z) ∨ event s seed obs

theorem combined
    (bounded : ∀ s seed, (program s seed).QueryBound (2 ^ 21))
    (size : Fintype.card Coord = 128) (length : total = 568)
    (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64)) (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128)) :
    chance family program (either family event) ≤ 1 / 2 ^ 14 + (1 / 2 ^ 16 +
      ((∑ i : Index, advantage (finder p family program) i) + rawChance p family program event)) := by
  refine (transfer_event p family program (either family event) bounded size length f64 f128).trans
    (add_le_add_right (add_le_add_right ?_ _) _)
  unfold rawChance
  rw [← shared_setup_eq, ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => ?_
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun coins _ => ?_
  split
  · rename_i h
    obtain ⟨y, hy, hb | he⟩ := h
    · have eq : finder p family program s coins =
          Lazy.select (family s) (observed p family program s coins) := finder_eq _ _ _ _ _
      rw [eq, hy, ite_eq_left hb]
      split <;> norm_num
    · rw [ite_eq_left (show occurs family event s coins.1 (observed p family program s coins)
        from ⟨y, hy, he⟩)]
      split <;> norm_num
  · split <;> split <;> norm_num

theorem binding_add_event
    (disjoint : ∀ s seed obs, event s seed obs → Lazy.select (family s) (some obs) = none)
    (bounded : ∀ s seed, (program s seed).QueryBound (2 ^ 21))
    (size : Fintype.card Coord = 128) (length : total = 568)
    (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64)) (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128)) :
    bindingChance family program (2 ^ 47) + chance family program event ≤
      1 / 2 ^ 14 + (1 / 2 ^ 16 +
        ((∑ i : Index, advantage (finder p family program) i) + rawChance p family program event)) := by
  refine le_of_eq_of_le ?_ (combined p family program event bounded size length f64 f128)
  unfold bindingChance chance
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun s _ => ?_
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun sample _ => ?_
  let obs := Lazy.observe (family s) (program s sample.1) sample.2
  have eq : extractBreak family program (2 ^ 47) s sample =
      Lazy.select (family s) (some obs) := rfl
  rw [eq]
  by_cases he : event s sample.1 obs
  · have hd := disjoint s sample.1 obs he
    simp only [either, ← show obs = Lazy.observe (family s) (program s sample.1) sample.2 from rfl, hd, he, reduceCtorEq, false_and,
      exists_false, false_or, ite_true, ite_false, zero_add]
  · simp only [either, show ¬event s sample.1 (Lazy.observe _ _ _) from he,
      or_false, ite_false, add_zero]
    rfl

theorem failure_add_event
    (disjoint : ∀ s seed obs, event s seed obs → Lazy.select (family s) (some obs) = none)
    (bounded : ∀ s seed, (program s seed).QueryBound (2 ^ 21))
    (size : Fintype.card Coord = 128) (length : total = 568)
    {towerError : ℝ} (stages : ∀ s, (family s).error ≤ towerError)
    (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64)) (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128)) :
    failure family program (2 ^ 47) + chance family program event ≤
      extractionError (2 ^ 21) (2 ^ 47) towerError + (1 / 2 ^ 14 + (1 / 2 ^ 16 +
        ((∑ i : Index, advantage (finder p family program) i) + rawChance p family program event))) := by
  refine (add_le_add_left (failure_le_binding family program bounded stages (by decide)) _).trans ?_
  rw [add_assoc]
  exact add_le_add_right (binding_add_event p family program event disjoint bounded size length f64 f128) _

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.action_within
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.rawChance_le_action
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.transfer_event
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.combined
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.binding_add_event
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.failure_add_event

end
end ProtogaLattice.Akita.Fresh24.W24.Raw
