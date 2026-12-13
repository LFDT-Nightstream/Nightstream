import W24ReportCreate
import NightstreamFPrime.Spec.Checkpoint.Runs

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.W24
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E

noncomputable section

abbrev Prover (Wire Coord : Type) (total : ℕ) :=
  OracleComp (Address Wire total) (Option Coord → Slot) (ℕ → Wire)

abbrev Coins (Wire Coord : Type) (total budget : ℕ) :=
  (Address Wire total → Option Coord → Slot) × Tape (Address Wire total) (Option Coord) Slot budget total

structure Experiment (Wire Coord : Type) [Fintype Coord] [DecidableEq Coord] (total : ℕ)
    (S : SetupVector) where
  Inner : Type
  CandT : Type
  KeyT : Type
  accept : Prefix Wire (Option Coord → Slot) total → Prop
  registered : Wire → Early.ApplicationRows
  initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload
  error : ℝ
  create : BoundCreate (Inner := Inner) (CandT := CandT) (KeyT := KeyT)
    S accept registered initialCommit error

variable {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total budget : ℕ}
  {S : SetupVector}

def BoundCreate.experiment {Inner CandT KeyT : Type}
    {accept : Prefix Wire (Option Coord → Slot) total → Prop} {registered : Wire → Early.ApplicationRows}
    {initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload} {error : ℝ}
    (create : BoundCreate (Inner := Inner) (CandT := CandT) (KeyT := KeyT)
      S accept registered initialCommit error) : Experiment Wire Coord total S :=
  ⟨Inner, CandT, KeyT, accept, registered, initialCommit, error, create⟩

namespace Experiment
variable (x : Experiment Wire Coord total S) (prover : Prover Wire Coord total)


def tapeEquiv (budget : ℕ) :
    Tape (Address Wire total) (Option Coord) Slot budget total ≃
    Tape (Address Wire total) (Option Coord) Slot budget x.create.row.checkpoint.protocol.stages :=
  Equiv.cast (congrArg (Tape (Address Wire total) (Option Coord) Slot budget)
    (congrArg Protocol.stages x.create.row.checked.protocol).symm)

def output (coins : Coins Wire Coord total budget) : Option (x.Inner ⊕ Break S) :=
  NightstreamFPrime.Spec.Checkpoint.extract x.create.row.checkpoint prover budget coins.1 (x.tapeEquiv budget coins.2)

def attempt (coins : Coins Wire Coord total budget) : Option (Break S) :=
  (x.output prover coins).bind Sum.getRight?

def accepted (coins : Coins Wire Coord total budget) :=
  x.accept (x.create.row.checkpoint.protocol.final prover coins.1)

def recovered (coins : Coins Wire Coord total budget) :=
  ∃ c, x.output prover coins = some (.inl c) ∧
    Early.RegisteredWitness x.registered (rootKey S) x.initialCommit
      (x.create.row.checkpoint.protocol.input prover coins.1 0) (x.create.row.checkpoint.witness c)

def runs (coins : Coins Wire Coord total budget) :=
  extractRuns x.create.row.checkpoint prover budget coins.1 (x.tapeEquiv budget coins.2)

variable [Finite Wire] {queries : ℕ}

theorem runs_le (bounded : prover.QueryBound queries) (budget : ℕ) :
    (𝔼 coins : Coins Wire Coord total budget, (x.runs prover coins : ℝ)) ≤
      452985716736 + (queries + 1 : ℝ) * 452985716735 := by
  have h := extract_runs_le x.create.row.checkpoint prover bounded budget
  rw [Structure.treeSize, x.create.row.checked.treeSize] at h
  norm_num at h
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine le_of_eq_of_le ?_ h
  exact Finset.expect_congr rfl fun _ _ =>
    Fintype.expect_equiv (x.tapeEquiv budget) _ _ fun _ => rfl

theorem failure_le (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (𝔼 coins : Coins Wire Coord total budget,
      if x.accepted prover coins ∧ ¬x.recovered prover coins then (1 : ℝ) else 0) ≤
    (queries + 1) * (75 * (32 / (Fintype.card E : ℝ)) + x.error) + (queries + 1) * 268 / budget +
      (𝔼 coins : Coins Wire Coord total budget,
        if ∃ z, x.attempt prover coins = some z ∧ Held S z then (1 : ℝ) else 0) := by
  obtain ⟨sound, miss⟩ := x.create.row.extraction prover bounded positive
  have missed :
      (𝔼 coins : Coins Wire Coord total budget,
        if x.accepted prover coins ∧ x.output prover coins = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (75 * (32 / (Fintype.card E : ℝ)) + x.error) + (queries + 1) * 268 / budget := by
    rw [← Finset.univ_product_univ, Finset.expect_product]
    refine le_of_eq_of_le ?_ miss
    exact Finset.expect_congr rfl fun _ _ =>
      Fintype.expect_equiv (x.tapeEquiv budget) _ _ fun _ => rfl
  refine le_trans ?_ (add_le_add_left missed _)
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun coins _ => ?_
  split
  · rename_i bad
    cases found : x.output prover coins with
    | none => simp [bad.1, attempt, found]
    | some out =>
      have valid := (sound coins.1 (x.tapeEquiv budget coins.2) out found).2
      cases out with
      | inl c => exact (bad.2 ⟨c, found, valid⟩).elim
      | inr z =>
        have held : Held S z := x.create.holds ▸ (show x.create.row.checkpoint.breaks z from valid)
        simp [attempt, found, held]
  · split <;> split <;> norm_num

end Experiment

abbrev Samples (Seed Wire Coord : Type) (total budget : ℕ) :=
  Seed × Coins Wire Coord total budget

variable {Seed : Type} (family : ∀ s, Experiment Wire Coord total s)
  (program : SetupVector → Seed → Prover Wire Coord total)

def extractBreak (budget : ℕ) : Attempt (Samples Seed Wire Coord total budget) :=
  fun s sample => (family s).attempt (program s sample.1) sample.2

variable [Finite Wire] [Fintype Seed]

def failure (budget : ℕ) : ℝ :=
  𝔼 s : SetupVector, 𝔼 sample : Samples Seed Wire Coord total budget,
    if (family s).accepted (program s sample.1) sample.2 ∧
        ¬(family s).recovered (program s sample.1) sample.2 then (1 : ℝ) else 0

def bindingChance (budget : ℕ) : ℝ :=
  𝔼 s : SetupVector, 𝔼 sample : Samples Seed Wire Coord total budget,
    if ∃ z, extractBreak family program budget s sample = some z ∧ Held s z then (1 : ℝ) else 0

def extractionError (queries budget : ℕ) (towerError : ℝ) : ℝ :=
  (queries + 1) * (75 * (32 / (Fintype.card E : ℝ)) + towerError) +
    (queries + 1) * 268 / budget

variable [Nonempty Seed] {queries : ℕ} {towerError : ℝ}
    (bounded : ∀ s seed, (program s seed).QueryBound queries)
    (stages : ∀ s, (family s).error ≤ towerError)
    (positive : 0 < budget)

include bounded in
theorem expected_runs (budget : ℕ) :
    (𝔼 s : SetupVector, 𝔼 sample : Samples Seed Wire Coord total budget,
      ((family s).runs (program s sample.1) sample.2 : ℝ)) ≤
      452985716736 + (queries + 1 : ℝ) * 452985716735 := by
  refine le_trans ?_ (Finset.expect_const (Finset.univ_nonempty (α := SetupVector)) _).le
  refine Finset.expect_le_expect fun s _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  exact le_trans (Finset.expect_le_expect fun seed _ =>
    (family s).runs_le (program s seed) (bounded s seed) budget)
    (Finset.expect_const Finset.univ_nonempty _).le

include bounded stages positive in
theorem failure_le_binding :
    failure family program budget ≤
      extractionError queries budget towerError + bindingChance family program budget := by
  unfold failure bindingChance
  rw [← Finset.expect_const (Finset.univ_nonempty (α := SetupVector))
    (extractionError queries budget towerError), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product, Finset.expect_product,
    ← Finset.expect_const (Finset.univ_nonempty (α := Seed)) (extractionError queries budget towerError),
    ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun seed _ =>
    ((family s).failure_le (program s seed) (bounded s seed) positive).trans ?_
  unfold extractionError extractBreak
  exact add_le_add_left (add_le_add_left
    (mul_le_mul_of_nonneg_left (add_le_add_right (stages s) _) (by positivity)) _) _

include bounded stages positive in
/-- Joint acceptance and failure to recover the original registered witness.
The program and its seed law are fixed before setup sampling. One sampled seed
selects a deterministic oracle program for the original run and all rewinds.
This statement concerns the checkpoint relation and charges each actual MSIS solver. -/
theorem failure_le_msis :
    failure family program budget ≤ extractionError queries budget towerError +
      ∑ i : Index, advantage (extractBreak family program budget) i := by
  rw [← shared_setup_eq]
  exact failure_le_binding family program bounded stages positive

include bounded stages positive in
theorem failure_le_stopped
    (run : Computation (Samples Seed Wire Coord total budget))
    (same : ∀ s sample, (run s sample).result = extractBreak family program budget s sample)
    {t : ℕ} (time : 0 < t) :
    failure family program budget ≤ extractionError queries budget towerError +
      (expectedSteps run / t + ∑ i : Index, advantage (stopped run t) i) := by
  refine (failure_le_binding family program bounded stages positive).trans
    (add_le_add_right ?_ _)
  have tail := timeout run time
  simp only [same] at tail
  exact tail

include bounded in
theorem expected_runs_profile (limit : queries ≤ 2 ^ 21) :
    (𝔼 s : SetupVector, 𝔼 sample : Samples Seed Wire Coord total (2 ^ 47),
      ((family s).runs (program s sample.1) sample.2 : ℝ)) ≤ 949980807793672191 := by
  refine (expected_runs family program bounded _).trans ?_
  have h : (queries : ℝ) ≤ 2 ^ 21 := by exact_mod_cast limit
  linarith

include bounded in
theorem expectedSteps_le (budget : ℕ) (run : Computation (Samples Seed Wire Coord total budget))
    (base perRun : ℕ)
    (cost : ∀ s sample, (run s sample).cost ≤
      base + perRun * (family s).runs (program s sample.1) sample.2) :
    expectedSteps run ≤ base + (perRun : ℝ) * (452985716736 + (queries + 1 : ℝ) * 452985716735) := by
  refine le_trans ?_ (add_le_add_right
    (mul_le_mul_of_nonneg_left (expected_runs family program bounded budget)
      (Nat.cast_nonneg perRun)) (base : ℝ))
  unfold expectedSteps
  rw [Finset.mul_expect, ← Finset.expect_const (Finset.univ_nonempty (α := SetupVector))
    (base : ℝ), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => ?_
  rw [Finset.mul_expect, ← Finset.expect_const
    (Finset.univ_nonempty (α := Samples Seed Wire Coord total budget)) (base : ℝ),
    ← Finset.expect_add_distrib]
  exact Finset.expect_le_expect fun sample _ => by exact_mod_cast cost s sample

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.expectedSteps_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Experiment.runs_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Experiment.failure_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.expected_runs
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.expected_runs_profile
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.failure_le_msis
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.failure_le_stopped

end
end ProtogaLattice.Akita.Fresh24.W24
