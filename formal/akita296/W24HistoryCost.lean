import W24ReportEvent

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.Fresh24.W24.HistoryCost

def queries (n : ℕ) := 1023 + min n 64 * 568

theorem queries_le (n : ℕ) : queries n ≤ 37375 := by
  unfold queries
  omega

theorem counted (n : ℕ) (h : n ≤ 64) : queries n = 1023 + n * 568 := by
  rw [queries, min_eq_left h]

theorem cap_mono : Monotone Priced.cap := by
  intro a b h
  unfold Priced.cap
  gcongr

private theorem available (n : ℕ) : ∃ k, 64 * Priced.cap (queries n) ≤ Priced.cap k :=
  ⟨300987, (Nat.mul_le_mul_left 64 (cap_mono (queries_le n))).trans (by decide)⟩

/-- Least index in the stopped sampler's pricing schedule for a 2⁻²⁰ timeout charge. -/
noncomputable def index (n : ℕ) : ℕ := Nat.find (available n)

theorem enough (n : ℕ) : 64 * Priced.cap (queries n) ≤ Priced.cap (index n) :=
  Nat.find_spec (available n)

theorem index_le {n k : ℕ} (h : 64 * Priced.cap (queries n) ≤ Priced.cap k) : index n ≤ k :=
  Nat.find_min' (available n) h

theorem index_mono : Monotone index := by
  intro a b h
  apply index_le
  refine le_trans (Nat.mul_le_mul_left _ (cap_mono ?_)) (enough b)
  unfold queries
  omega

theorem index_bound (n : ℕ) : index n ≤ 300987 :=
  index_le ((Nat.mul_le_mul_left 64 (cap_mono (queries_le n))).trans (by decide))

private theorem compute {n k : ℕ}
    (lower : Priced.cap (k - 1) < 64 * Priced.cap (queries n))
    (upper : 64 * Priced.cap (queries n) ≤ Priced.cap k) : index n = k := by
  apply le_antisymm (index_le upper)
  by_contra h
  exact (Nat.not_le_of_gt lower) ((enough n).trans (cap_mono (by omega)))

theorem index_one : index 1 = 14554 := compute (by decide) (by decide)
theorem index_eight : index 8 = 46478 := compute (by decide) (by decide)
theorem index_full : index 64 = 300987 := compute (by decide) (by decide)

noncomputable def fuel (n : ℕ) := max 1 (min n 64) * Priced.cap (index n)

theorem fuel_mono : Monotone fuel := by
  intro a b le
  exact Nat.mul_le_mul (by omega) (cap_mono (index_mono le))

theorem fuel_eq (n : ℕ) (pos : 1 ≤ n) (le : n ≤ 64) :
    fuel n = n * Priced.cap (index n) := by rw [fuel, min_eq_left le, max_eq_right pos]

theorem full : Priced.cap (index 64) = 86898311549580633045350023168 ∧
    fuel 64 = 5561491939173160514902401482752 := by
  rw [fuel, index_full]
  decide

theorem fits (n : ℕ) : 0 < fuel n ∧ fuel n ≤ 2 ^ 110 := by
  unfold fuel
  have pos := (Priced.fits (index n) ((index_bound n).trans (by decide))).1
  exact ⟨Nat.mul_pos (by omega) pos,
    (Nat.mul_le_mul (show max 1 (min n 64) ≤ 64 by omega) (cap_mono (index_bound n))).trans (by decide)⟩

theorem small : Priced.cap (index 8) = 2093548973739879191834394624 ∧ fuel 8 = 16748391789919033534675156992 := by
  rw [fuel, index_eight]
  decide

theorem one : Priced.cap (index 1) = 210739470162628722673909760 ∧ fuel 1 = 210739470162628722673909760 := by
  rw [fuel, index_one]
  decide

theorem timeout (n : ℕ) :
    ((129 * (queries n + 568) + 2 : ℕ) : ℝ) *
      (452985716736 + (queries n + 1 : ℝ) * 452985716735) * 2 ^ 20 ≤
        (Priced.cap (index n) : ℝ) := by
  have h : ((64 * Priced.cap (queries n) : ℕ) : ℝ) ≤ (Priced.cap (index n) : ℝ) :=
    by exact_mod_cast enough n
  refine le_trans (le_of_eq ?_) h
  unfold Priced.cap
  push_cast
  ring

theorem slot_fits (n : ℕ) : 0 < Priced.cap (index n) ∧ Priced.cap (index n) ≤ 2 ^ 110 :=
  Priced.fits (index n) ((index_bound n).trans (by decide))

theorem projection (n : ℕ) :
    ((129 * (queries n + 568) + 2 : ℕ) : ℝ) *
      (452985716736 + (queries n + 1 : ℝ) * 452985716735) / Priced.cap (index n) ≤
        1 / 2 ^ 20 := by
  have pos : (0 : ℝ) < Priced.cap (index n) := by exact_mod_cast (slot_fits n).1
  rw [div_le_div_iff₀ pos (by positivity), one_mul]
  exact timeout n

theorem together (n : ℕ) (h : n ≤ 64) :
    (n : ℝ) * (((129 * (queries n + 568) + 2 : ℕ) : ℝ) *
      (452985716736 + (queries n + 1 : ℝ) * 452985716735)) / fuel n ≤ 1 / 2 ^ 20 := by
  have pos : (0 : ℝ) < fuel n := by exact_mod_cast (fits n).1
  rw [div_le_div_iff₀ pos (by positivity), one_mul, mul_assoc]
  refine (mul_le_mul_of_nonneg_left (timeout n) (by positivity : (0 : ℝ) ≤ n)).trans ?_
  exact_mod_cast Nat.mul_le_mul_right (Priced.cap (index n))
    (show n ≤ max 1 (min n 64) by omega)

end ProtogaLattice.Akita.Fresh24.W24.HistoryCost

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.queries_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.counted
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.cap_mono
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.enough
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.index_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.index_mono
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.index_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.index_one
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.index_eight
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.index_full
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.fuel_mono
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.fuel_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.full
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.fits
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.small
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.one
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.timeout
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.slot_fits
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.projection
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.together
