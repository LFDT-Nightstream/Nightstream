import W24ReportEvent

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24.Fixed

open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open ProtogaLattice.Exec
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Wire Coord Seed : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  (q : ℕ) (p : Lazy.StreamFees) (family : ∀ s, Experiment Wire Coord total s)
  (program : SetupVector → Seed → Prover Wire Coord total)
  (event : ∀ s, Seed → Lazy.Observation (family s) → Prop)
  {Output : SetupVector → Type}
  (project : ∀ s, Seed → Lazy.Observation (family s) → Option (Output s))
  (s : SetupVector)

private theorem split_event
    (disjoint : ∀ seed obs, event s seed obs → Lazy.select (family s) (some obs) = none)
    (seed : Seed) (out : Option (Lazy.Observation (family s))) :
    (if Raw.occurs family (Raw.either family event) s seed out then (1 : ℝ) else 0) =
    (if ∃ z, Lazy.select (family s) out = some z ∧ Held s z then (1 : ℝ) else 0) +
      (if Raw.occurs family event s seed out then (1 : ℝ) else 0) := by
  cases out with
  | none => simp [Raw.occurs, Lazy.select]
  | some obs =>
    simp only [Raw.occurs, Option.some.injEq, exists_eq_left', Raw.either]
    by_cases he : event s seed obs
    · simp [disjoint seed obs he, he]
    · simp [he]

variable [Fintype Seed]

def kernelChance : ℝ :=
  𝔼 coins : Raw.Coins Seed,
    if (W24.finder (Priced.finder q p family program) s coins).isSome then (1 : ℝ) else 0

def rawChance : ℝ :=
  𝔼 coins : Raw.Coins Seed,
    if Raw.occurs family event s coins.1 (Priced.observed q p family program s coins)
      then (1 : ℝ) else 0

theorem rawChance_le_action (success : ∀ s, Seed → Output s → Prop)
    (checked : ∀ seed obs, event s seed obs → ∃ z, project s seed obs = some z ∧ success s seed z) :
    rawChance q p family program event s ≤ 𝔼 coins : Raw.Coins Seed,
      if ∃ z, (Priced.action q p family program project s coins).runFor (Priced.time q p) = some (some z) ∧
        success s coins.1 z then (1 : ℝ) else 0 := by
  refine Finset.expect_le_expect fun coins _ => ?_
  have act := Priced.action_within q p family program project s coins
  rw [Steps.runFor_eq, ite_eq_left act.2, act.1]
  split
  · rename_i occurs
    obtain ⟨obs, eq, hit⟩ := occurs
    obtain ⟨z, hz, ok⟩ := checked coins.1 obs hit
    exact le_of_eq (ite_eq_left ⟨z, by rw [eq, Option.bind_some, hz], ok⟩).symm
  · split <;> norm_num

theorem raw_split
    (disjoint : ∀ seed obs, event s seed obs → Lazy.select (family s) (some obs) = none) :
    rawChance q p family program (Raw.either family event) s =
      kernelChance q p family program s + rawChance q p family program event s := by
  unfold rawChance kernelChance
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun coins _ => ?_
  simp only [split_event family event s disjoint coins.1, W24.finder_iff, Priced.finder_eq]

variable [Finite Wire]

def chance : ℝ :=
  𝔼 sample : Samples Seed Wire Coord total (2 ^ 47),
    if event s sample.1 (Lazy.observe (family s) (program s sample.1) sample.2)
      then (1 : ℝ) else 0

def failure : ℝ :=
  𝔼 sample : Samples Seed Wire Coord total (2 ^ 47),
    if (family s).accepted (program s sample.1) sample.2 ∧
        ¬(family s).recovered (program s sample.1) sample.2 then (1 : ℝ) else 0

variable [Nonempty Seed]

theorem failure_le_either
    (disjoint : ∀ seed obs, event s seed obs → Lazy.select (family s) (some obs) = none)
    (bounded : ∀ seed, (program s seed).QueryBound q)
    {towerError : ℝ} (stages : (family s).error ≤ towerError) :
    failure family program s + chance family program event s ≤
      extractionError q (2 ^ 47) towerError + chance family program (Raw.either family event) s := by
  unfold failure chance
  rw [← Finset.expect_add_distrib, expect_pair, expect_pair,
    ← Finset.expect_const (Finset.univ_nonempty (α := Seed)) (extractionError q (2 ^ 47) towerError),
    ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun seed _ => ?_
  rw [Finset.expect_add_distrib]
  refine (add_le_add_left ((family s).failure_le (program s seed) (bounded seed)
    (by decide : 0 < 2 ^ 47)) _).trans ?_
  rw [add_assoc, ← Finset.expect_add_distrib]
  refine add_le_add ?_ (Finset.expect_le_expect fun coins _ => ?_)
  · exact add_le_add_left (mul_le_mul_of_nonneg_left (add_le_add_right stages _) (by positivity)) _
  · have eq := split_event family event s disjoint seed
      (some (Lazy.observe (family s) (program s seed) coins))
    simp only [Raw.occurs, Option.some.injEq, exists_eq_left'] at eq
    exact eq.symm.le

variable (limit : q ≤ 2 ^ 21) (bounded : ∀ seed, (program s seed).QueryBound q)
  (size : Fintype.card Coord = 128) (length : total = 568)
  (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64)) (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128))

include limit bounded size length f64 f128 in
theorem transfer_event :
    chance family program event s ≤ 1 / 2 ^ 14 + (1 / 2 ^ 16 + rawChance q p family program event s) := by
  unfold chance rawChance
  rw [← add_assoc, expect_pair, expect_pair, ← Finset.expect_const (Finset.univ_nonempty (α := Seed))
    ((1 : ℝ) / 2 ^ 14 + 1 / 2 ^ 16), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun seed _ => ?_
  let test := fun out => if Raw.occurs family event s seed out then (1 : ℝ) else 0
  have valid : Raw.Valid test := by intro out; unfold test; split <;> norm_num
  obtain ⟨pos, fits⟩ := Priced.fits q limit
  have ideal := Lazy.ideal_le_stream (Lazy.request (family s) (program s seed) (2 ^ 47)) fits pos test valid
  rw [add_assoc]
  refine le_of_eq_of_le ?_ (ideal.trans (add_le_add ?_ ?_))
  · refine (Fintype.expect_equiv (Lazy.experiments (family s) (2 ^ 47)) _ _ fun σ => ?_).symm
    rw [(Lazy.reads _ _ (bounded seed) σ).1]
    simp only [test, Raw.occurs, Option.some.injEq, exists_eq_left']
  · refine (div_le_div_of_nonneg_right (Lazy.requests_le _ _ (bounded seed) _) (by positivity)).trans ?_
    rw [Lazy.volume, Fintype.card_option, size, length,
      div_le_div_iff₀ (by exact_mod_cast pos : (0 : ℝ) < Priced.cap q) (by positivity)]
    push_cast [Priced.cap]
    norm_num
    exact le_of_eq (by ring)
  · rw [add_comm]
    exact Raw.transfer Raw.slot p.request (Lazy.request (family s) (program s seed) (2 ^ 47))
      (Priced.cap q) (Raw.tape_law f64 f128) test valid

theorem failure_add_event
    (disjoint : ∀ seed obs, event s seed obs → Lazy.select (family s) (some obs) = none)
    (limit : q ≤ 2 ^ 21) (bounded : ∀ seed, (program s seed).QueryBound q)
    (size : Fintype.card Coord = 128) (length : total = 568)
    {towerError : ℝ} (stages : (family s).error ≤ towerError)
    (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64)) (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128)) :
    failure family program s + chance family program event s ≤
      extractionError q (2 ^ 47) towerError + (1 / 2 ^ 14 + (1 / 2 ^ 16 +
        (kernelChance q p family program s + rawChance q p family program event s))) := by
  rw [← raw_split q p family program event s disjoint]
  exact (failure_le_either q family program event s disjoint bounded stages).trans
    (add_le_add_right (transfer_event q p family program (Raw.either family event) s
      limit bounded size length f64 f128) _)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Fixed.rawChance_le_action
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Fixed.raw_split
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Fixed.failure_le_either
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Fixed.transfer_event
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Fixed.failure_add_event

end
end ProtogaLattice.Akita.Fresh24.W24.Fixed
