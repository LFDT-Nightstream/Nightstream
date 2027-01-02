import ProtogaLattice.Spec.IVC.Scheme.TwoSlotHonestLog
import tests.Meta.AxiomAudit

/-!
# The steps of each kind at v1's cap of 64, in closed form

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 1 (the pending set) and
"Parameters at v1". The schedule of `Spec.Folding.TwoSlot.Schedule` at the cap `64` is periodic
from fold `65` with period `4225 = 65²`: 64 rounds of 65 light folds, the first of them into
the refresh slot, and a refresh of the light slot, then a refresh of the refresh slot.

* `v1Schedule`, `afterFolds_v1`: the schedule's state after every number of folds.
* `stepKind_v1`: step `j` runs the refresh circuit exactly when `j ≥ 65` and
  `(j − 65) mod 4225` is a multiple of `66`.
* `v1RefreshSteps`, `kindCount_refresh_v1`, `kindCount_light_v1`: among the first `n` steps,
  `1 + 65 ⌊(n − 66)/4225⌋ + ⌊((n − 66) mod 4225)/66⌋` are refresh ones from `n = 66` and none
  before, and the others are light.
* `kindCount_refresh_le_light`: the light steps are at least the refresh steps.
* `certCount_le_iff`, `certCount_mono`: `⌈n / width⌉ ≤ c` exactly when `n ≤ c · width`.
* `v1_kindSteps_le_iff`: both kinds have at most `2^20` steps exactly in the runs of at most
  1,064,959 steps.
* `v1CertRun`, `kindCount_light_le_iff`, `v1_certCounts_le_iff`: at every `bound`, both kinds
  have at most `bound` certificates of 65 exactly in the runs of at most
  `v1CertRun bound = 66 bound + ⌊(bound − 1)/64⌋` steps.
* `v1CertRun_values`: it is 1,064,964 at 16,132, 70,883,737,599 at `2^30` and
  37,163,493,018,828,799 at `2^49`.
-/

namespace ProtogaLattice.Tests.TwoSlotStepCount

open ProtogaLattice.Protocols.TwoSlot

/-- The schedule's state after `k` folds at the cap `64`: the light slot's depth is `k` up to
fold `64`; from fold `65`, with `t = (k − 65) mod 4225`, a refresh was the last fold when `66`
divides `t`, and otherwise the light slot is at depth `t mod 66 − 1`. -/
def v1Schedule (k : ℕ) : Schedule :=
  if k < 65 then ⟨.light, ⟨k, 0⟩⟩
  else if (k - 65) % 4225 % 66 = 0 then ⟨.refresh, ⟨0, (k - 65) % 4225 / 66⟩⟩
  else ⟨.light, ⟨(k - 65) % 4225 % 66 - 1, (k - 65) % 4225 / 66 + 1⟩⟩

theorem v1Schedule_succ (k : ℕ) : v1Schedule (k + 1) = (v1Schedule k).advance 64 := by
  unfold v1Schedule
  by_cases h64 : k < 64
  · rw [ite_eq_left (by omega), ite_eq_left (by omega)]
    simp [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace, h64]
  by_cases h65 : k < 65
  · obtain rfl : k = 64 := by omega
    rfl
  rw [ite_eq_right (by omega), ite_eq_right h65]
  by_cases hend : (k - 65) % 4225 = 4224
  · have hnext : (k + 1 - 65) % 4225 = 0 := by omega
    rw [hnext, hend]
    rfl
  have hnext : (k + 1 - 65) % 4225 = (k - 65) % 4225 + 1 := by omega
  rw [hnext]
  by_cases hzero : (k - 65) % 4225 % 66 = 0
  · have hdepth : (k - 65) % 4225 / 66 < 64 := by omega
    rw [ite_eq_left hzero, ite_eq_right (by omega)]
    simp only [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace,
      hdepth, ↓reduceIte, Schedule.mk.injEq, Slots.mk.injEq, true_and]
    omega
  rw [ite_eq_right hzero]
  by_cases hfull : (k - 65) % 4225 % 66 = 65
  · have hdepth : ¬ (k - 65) % 4225 % 66 - 1 < 64 := by omega
    rw [ite_eq_left (by omega)]
    simp only [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace,
      hdepth, ↓reduceIte, Schedule.mk.injEq, Slots.mk.injEq, true_and]
    omega
  · have hdepth : (k - 65) % 4225 % 66 - 1 < 64 := by omega
    rw [ite_eq_right (by omega)]
    simp only [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace,
      hdepth, ↓reduceIte, Schedule.mk.injEq, Slots.mk.injEq, true_and]
    omega

/-- **The schedule at the cap `64` in closed form.** -/
theorem afterFolds_v1 (k : ℕ) : afterFolds 64 k = v1Schedule k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [afterFolds, ih, v1Schedule_succ]

theorem kind_eq_refresh (s : Schedule) (cap : ℕ) : s.kind cap = .refresh ↔ cap ≤ s.activeDepth := by
  unfold Schedule.kind
  split_ifs <;> simp <;> omega

/-- **The refresh steps at the cap `64`**: step `j`, counted from `0`, runs the refresh circuit
exactly when `j ≥ 65` and `(j − 65) mod 4225` is a multiple of `66`. -/
theorem stepKind_v1 (j : ℕ) :
    stepKind 64 j = .refresh ↔ 65 ≤ j ∧ (j - 65) % 4225 % 66 = 0 := by
  cases j with
  | zero => simp [stepKind]
  | succ j =>
    rw [stepKind, afterFolds_v1, v1Schedule, kind_eq_refresh]
    by_cases h65 : j < 65
    · rw [ite_eq_left h65]
      simp only [Schedule.activeDepth, Slots.get]
      omega
    rw [ite_eq_right h65]
    have hlt : (j - 65) % 4225 < 4225 := Nat.mod_lt _ (by norm_num)
    by_cases hend : (j - 65) % 4225 = 4224
    · have hnext : (j + 1 - 65) % 4225 = 0 := by omega
      rw [hnext, hend]
      simp [Schedule.activeDepth, Slots.get]
      omega
    have hnext : (j + 1 - 65) % 4225 = (j - 65) % 4225 + 1 := by omega
    rw [hnext]
    generalize (j - 65) % 4225 = t at hlt hend
    split_ifs <;> simp only [Schedule.activeDepth, Slots.get] <;> omega

theorem kindCount_succ (cap : ℕ) (kind : CircuitKind) (n : ℕ) :
    kindCount cap kind (n + 1) =
      kindCount cap kind n + if stepKind cap n = kind then 1 else 0 := by
  simp [kindCount, List.range_succ, List.countP_append, List.countP_singleton]

theorem kindCount_mono (cap : ℕ) (kind : CircuitKind) {n m : ℕ} (h : n ≤ m) :
    kindCount cap kind n ≤ kindCount cap kind m := by
  induction h with
  | refl => exact le_rfl
  | step _ ih => exact ih.trans (by rw [kindCount_succ]; exact Nat.le_add_right _ _)

/-- Every step is of one of the two kinds. -/
theorem kindCount_light_add_refresh (cap n : ℕ) :
    kindCount cap .light n + kindCount cap .refresh n = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [kindCount_succ, kindCount_succ]
    cases stepKind cap n <;> simp <;> omega

/-- The refresh steps among the first `n` at the cap `64`: none up to `n = 65`, and from `66`
one, 65 a period of 4225 steps, and one every 66 steps of the period under way. -/
def v1RefreshSteps (n : ℕ) : ℕ :=
  if n < 66 then 0 else 1 + 65 * ((n - 66) / 4225) + (n - 66) % 4225 / 66

/-- **The refresh steps of a run of `n` steps at the cap `64`.** -/
theorem kindCount_refresh_v1 (n : ℕ) : kindCount 64 .refresh n = v1RefreshSteps n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [kindCount_succ, ih]
    simp only [stepKind_v1, v1RefreshSteps]
    by_cases h65 : n < 65
    · rw [ite_eq_left (show n < 66 by omega), ite_eq_left (show n + 1 < 66 by omega),
        ite_eq_right (by omega)]
    by_cases h66 : n < 66
    · obtain rfl : n = 65 := by omega
      decide
    rw [ite_eq_right h66, ite_eq_right (show ¬ n + 1 < 66 by omega)]
    by_cases hend : (n - 66) % 4225 = 4224
    · have hquot : (n + 1 - 66) / 4225 = (n - 66) / 4225 + 1 := by omega
      have hnext : (n + 1 - 66) % 4225 = 0 := by omega
      have hstep : (n - 65) % 4225 = 0 := by omega
      rw [hquot, hnext, hstep, hend]
      split_ifs <;> omega
    · have hquot : (n + 1 - 66) / 4225 = (n - 66) / 4225 := by omega
      have hnext : (n + 1 - 66) % 4225 = (n - 66) % 4225 + 1 := by omega
      have hstep : (n - 65) % 4225 = (n - 66) % 4225 + 1 := by omega
      rw [hquot, hnext, hstep]
      split_ifs <;> omega

theorem v1RefreshSteps_le (n : ℕ) : 2 * v1RefreshSteps n ≤ n := by
  unfold v1RefreshSteps
  split_ifs <;> omega

/-- **The light steps of a run of `n` steps at the cap `64`.** -/
theorem kindCount_light_v1 (n : ℕ) : kindCount 64 .light n = n - v1RefreshSteps n := by
  have h := kindCount_light_add_refresh 64 n
  rw [kindCount_refresh_v1] at h
  omega

/-- At the cap `64` a run has at least as many light steps as refresh steps. -/
theorem kindCount_refresh_le_light (n : ℕ) : kindCount 64 .refresh n ≤ kindCount 64 .light n := by
  have h := v1RefreshSteps_le n
  rw [kindCount_light_v1, kindCount_refresh_v1]
  omega

theorem certCount_le_iff {width : ℕ} (hw : 0 < width) (n c : ℕ) :
    certCount width n ≤ c ↔ n ≤ c * width := by
  rw [certCount, ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hw, Nat.succ_mul]
  omega

theorem certCount_mono (width : ℕ) {n m : ℕ} (h : n ≤ m) : certCount width n ≤ certCount width m :=
  Nat.div_le_div_right (by omega)

/-- **The runs with at most `2^20` steps of each kind** at the cap `64` are the runs of at most
1,064,959 steps: 16,383 refresh steps and `2^20` light ones. -/
theorem v1_kindSteps_le_iff (n : ℕ) :
    (∀ kind, kindCount 64 kind n ≤ 2 ^ 20) ↔ n ≤ 1064959 := by
  have hat : kindCount 64 .light 1064959 = 2 ^ 20 := by
    rw [kindCount_light_v1]
    decide
  have hnext : kindCount 64 .light 1064960 = 2 ^ 20 + 1 := by
    rw [kindCount_light_v1]
    decide
  constructor
  · intro h
    by_contra hn
    have hmono := kindCount_mono 64 .light (show 1064960 ≤ n by omega)
    have hle := h .light
    omega
  · intro hn kind
    have hlight := (kindCount_mono 64 .light hn).trans_eq hat
    cases kind
    · exact hlight
    · exact (kindCount_refresh_le_light n).trans hlight

/-- **The longest run at the cap `64` whose chains each have at most `bound` certificates of 65
steps**: `66 bound + ⌊(bound − 1)/64⌋` steps, the `65 bound` light steps that fill `bound`
certificates and the refresh steps before the next light one. -/
def v1CertRun (bound : ℕ) : ℕ :=
  66 * bound + (bound - 1) / 64

theorem v1CertRun_mono {bound bound' : ℕ} (h : bound ≤ bound') :
    v1CertRun bound ≤ v1CertRun bound' := by
  unfold v1CertRun
  omega

/-- **The runs with at most `65 bound` light steps** at the cap `64` are the runs of at most
`v1CertRun bound` steps. -/
theorem kindCount_light_le_iff (bound n : ℕ) :
    kindCount 64 .light n ≤ bound * 65 ↔ n ≤ v1CertRun bound := by
  rw [kindCount_light_v1, v1RefreshSteps, v1CertRun]
  split_ifs <;> omega

/-- **The runs with at most `bound` certificates of 65 steps of each kind** at the cap `64` are
the runs of at most `v1CertRun bound` steps, at every `bound`. The light chain is the longer
one. -/
theorem v1_certCounts_le_iff (bound n : ℕ) :
    max (certCount 65 (kindCount 64 .light n)) (certCount 65 (kindCount 64 .refresh n)) ≤ bound ↔
      n ≤ v1CertRun bound := by
  rw [max_eq_left (certCount_mono 65 (kindCount_refresh_le_light n)),
    certCount_le_iff (by norm_num), kindCount_light_le_iff]

/-- `v1CertRun` at 16,132 certificates a kind, which hold `2^20` steps of a kind, at `2^30` and
at `2^49`: 1,064,964 steps, 70,883,737,599 steps and 37,163,493,018,828,799 steps. -/
theorem v1CertRun_values :
    v1CertRun 16132 = 1064964 ∧ v1CertRun (2 ^ 30) = 70883737599 ∧
      v1CertRun (2 ^ 49) = 37163493018828799 := by
  decide

end ProtogaLattice.Tests.TwoSlotStepCount

#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.v1Schedule_succ
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.afterFolds_v1
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.kind_eq_refresh
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.stepKind_v1
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.kindCount_succ
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.kindCount_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.kindCount_light_add_refresh
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.kindCount_refresh_v1
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.v1RefreshSteps_le
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.kindCount_light_v1
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.kindCount_refresh_le_light
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.certCount_le_iff
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.certCount_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.v1_kindSteps_le_iff
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.v1CertRun_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.kindCount_light_le_iff
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.v1_certCounts_le_iff
#audit_axioms ProtogaLattice.Tests.TwoSlotStepCount.v1CertRun_values
