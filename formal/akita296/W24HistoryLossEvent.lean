import W24SmallLossSampler
import W24FixedEvent

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24.HistoryLoss

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open ProtogaLattice.Exec
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

def queries : ℕ := 1023 + 568 * 64

theorem queries_eq : queries = 37375 := rfl

/-- Index used solely to price the stopped solver for one history projection. -/
def capIndex : ℕ := 300987

theorem cap_size :
    Priced.cap capIndex = 86898311549580633045350023168 ∧ Priced.cap capIndex < 2 ^ 97 ∧
    Priced.cap (capIndex - 1) < 64 * Priced.cap queries ∧ 64 * Priced.cap queries ≤ Priced.cap capIndex :=
  by decide

theorem checkpoint :
    extractionError queries (2 ^ 47) (towerError E Replay.CodeSlot.kept64) ≤ 1 / 2 ^ 20 := by
  unfold extractionError
  have tower := Moments.towerError_le («E» := Fq2 Memory.fieldModulus 2) rfl
  refine (add_le_add_left (mul_le_mul_of_nonneg_left (add_le_add_right tower _) (by positivity)) _).trans ?_
  rw [Key20.card_field]
  norm_num [queries_eq, NightstreamFPrime.Spec.fieldModulus]

variable {Wire Coord Seed : Type} [Fintype Coord] [DecidableEq Coord] [Finite Wire]
  [Fintype Seed] [Nonempty Seed] {total : ℕ}
  (p : Lazy.StreamFees) (family : ∀ s, Experiment Wire Coord total s)
  (program : SetupVector → Seed → Prover Wire Coord total)
  (event : ∀ s, Seed → Lazy.Observation (family s) → Prop)
  (s : SetupVector)

theorem transfer_event
    (bounded : ∀ seed, (program s seed).QueryBound queries)
    (size : Fintype.card Coord = 128) (length : total = 568) :
    Fixed.chance family program event s ≤
      1 / 2 ^ 20 + (1 / 2 ^ 20 + Fixed.rawChance capIndex p family program event s) := by
  unfold Fixed.chance Fixed.rawChance
  rw [← add_assoc, expect_pair, expect_pair, ← Finset.expect_const (Finset.univ_nonempty (α := Seed))
    ((1 : ℝ) / 2 ^ 20 + 1 / 2 ^ 20), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun seed _ => ?_
  let test := fun out => if Raw.occurs family event s seed out then (1 : ℝ) else 0
  have valid : Raw.Valid test := by intro out; unfold test; split <;> norm_num
  obtain ⟨pos, fits⟩ := Priced.fits capIndex (by decide)
  have ideal := Lazy.ideal_le_stream (Lazy.request (family s) (program s seed) (2 ^ 47)) fits pos test valid
  rw [add_assoc]
  refine le_of_eq_of_le ?_ (ideal.trans (add_le_add ?_ ?_))
  · refine (Fintype.expect_equiv (Lazy.experiments (family s) (2 ^ 47)) _ _ fun σ => ?_).symm
    rw [(Lazy.reads _ _ (bounded seed) σ).1]
    simp only [test, Raw.occurs, Option.some.injEq, exists_eq_left']
  · refine (div_le_div_of_nonneg_right (Lazy.requests_le _ _ (bounded seed) _) (by positivity)).trans ?_
    rw [Lazy.volume, Fintype.card_option, size, length, cap_size.1]
    norm_num [queries_eq]
  · rw [add_comm]
    exact Raw.transfer Raw.slot p.request (Lazy.request (family s) (program s seed) (2 ^ 47))
      (Priced.cap capIndex) SmallLoss.tape_law test valid

theorem failure_add_event
    (disjoint : ∀ seed obs, event s seed obs → Lazy.select (family s) (some obs) = none)
    (bounded : ∀ seed, (program s seed).QueryBound queries)
    (size : Fintype.card Coord = 128) (length : total = 568)
    (stages : (family s).error ≤ towerError E Replay.CodeSlot.kept64) :
    Fixed.failure family program s + Fixed.chance family program event s ≤
      1 / 2 ^ 20 + (1 / 2 ^ 20 + (1 / 2 ^ 20 + (Fixed.kernelChance capIndex p family program s +
        Fixed.rawChance capIndex p family program event s))) := by
  rw [← Fixed.raw_split capIndex p family program event s disjoint]
  exact (Fixed.failure_le_either queries family program event s disjoint bounded stages).trans
    (add_le_add checkpoint (transfer_event p family program (Raw.either family event) s bounded size length))

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryLoss.queries_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryLoss.cap_size
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryLoss.checkpoint
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryLoss.transfer_event
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryLoss.failure_add_event

end
end ProtogaLattice.Akita.Fresh24.W24.HistoryLoss
