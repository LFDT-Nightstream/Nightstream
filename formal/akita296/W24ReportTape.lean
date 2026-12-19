import W24ReportMemo
import W24ReportSimulation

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

variable {Wire Coord Seed : Type} [Fintype Coord] [DecidableEq Coord]
  {total budget queries : ℕ} {s : SetupVector}
  (x : Experiment Wire Coord total s) (prover : Prover Wire Coord total)

abbrev Observation :=
  Prefix Wire (Option Coord → Slot) total × Option (x.Inner ⊕ Break s)

def observe (coins : Coins Wire Coord total budget) : Observation x :=
  (x.create.row.checkpoint.protocol.final prover coins.1, x.output prover coins)

def failed : Option (Observation x) → Prop
  | none => True
  | some (point, out) =>
    x.accept point ∧ ¬∃ cert, out = some (.inl cert) ∧
      Early.RegisteredWitness x.registered (rootKey s) x.initialCommit
        (Meter.inputOf x.create.row.checkpoint 0 point) (x.create.row.checkpoint.witness cert)

theorem failed_iff (coins : Coins Wire Coord total budget) :
    failed x (some (observe x prover coins)) ↔ x.accepted prover coins ∧ ¬x.recovered prover coins := by
  simp only [failed, observe, Meter.inputOf_final _ _ _ (Nat.zero_le _)]
  rfl

abbrev CellsOf (budget : ℕ) :=
  Cell (Address Wire total) (Option Coord) budget x.create.row.checkpoint.protocol.stages

def experiments (budget : ℕ) : (CellsOf x budget → Slot) ≃ Coins Wire Coord total budget :=
  environment.trans (Equiv.prodCongr (Equiv.refl _) (x.tapeEquiv budget).symm)

def request (budget : ℕ) := simulate x.create.row.checkpoint prover budget

theorem reads (h : prover.QueryBound queries) (σ : CellsOf x budget → Slot) :
    Probe.Reads σ (request x prover budget) (observe x prover (experiments x budget σ))
      (volume (Option Coord) queries total * x.runs prover (experiments x budget σ)) := by
  have got := simulate_reads x.create.row.checkpoint prover h x.create.locality σ
  have stages : x.create.row.checkpoint.protocol.stages = total :=
    congrArg Protocol.stages x.create.row.checked.protocol
  rw [congrArg (volume (Option Coord) queries) stages] at got
  unfold observe Experiment.output Experiment.runs experiments
  simp only [Equiv.trans_apply, Equiv.prodCongr_apply, Prod.map, Equiv.refl_apply, Equiv.apply_symm_apply]
  exact got

def onTape (budget : ℕ) {n : ℕ} (tape : Fin n → Slot) :=
  memo (request x prover budget) tape

variable [Finite Wire]

theorem requests_le (h : prover.QueryBound queries) (budget : ℕ) :
    (𝔼 σ : CellsOf x budget → Slot, (((request x prover budget).queries σ).length : ℝ)) ≤
      volume (Option Coord) queries total *
        (452985716736 + (queries + 1 : ℝ) * 452985716735) := by
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (x.runs_le prover h budget) (by positivity))
  rw [Finset.mul_expect]
  refine le_trans ?_ (Fintype.expect_equiv (experiments x budget)
    (fun σ => (volume (Option Coord) queries total : ℝ) *
      x.runs prover (experiments x budget σ)) _ (fun _ => rfl)).le
  exact Finset.expect_le_expect fun σ _ => by exact_mod_cast (reads x prover h σ).2

theorem tape_le (h : prover.QueryBound queries) (budget : ℕ)
    {n : ℕ} (positive : 0 < n) (test : Option (Observation x) → ℝ)
    (range : ∀ out, 0 ≤ test out ∧ test out ≤ 1) :
    (𝔼 tape : Fin n → Slot, test (onTape x prover budget tape)) ≤
      (𝔼 coins : Coins Wire Coord total budget, test (some (observe x prover coins))) +
        volume (Option Coord) queries total *
          (452985716736 + (queries + 1 : ℝ) * 452985716735) / n := by
  refine (memo_le (request x prover budget) positive test range).trans (add_le_add ?_
    (div_le_div_of_nonneg_right (requests_le x prover h budget) (by positivity)))
  exact (Fintype.expect_equiv (experiments x budget) _ _ fun σ =>
    congrArg (fun y => test (some y)) (reads x prover h σ).1).le

/-- W24 with 128 fold coordinates plus the work slot. The test can examine the
original transcript and actual extractor result. The additional error charges
exhaustion of the iid slot stream, including reads on hidden rewinds. -/
theorem profile_le (h : prover.QueryBound (2 ^ 21)) (size : Fintype.card Coord = 128)
    (length : total = 568) (test : Option (Observation x) → ℝ)
    (range : ∀ out, 0 ≤ test out ∧ test out ≤ 1) :
    (𝔼 tape : Fin (2 ^ 110) → Slot, test (onTape x prover (2 ^ 47) tape)) ≤
      (𝔼 coins : Coins Wire Coord total (2 ^ 47), test (some (observe x prover coins))) +
        1 / 2 ^ 22 := by
  refine (tape_le x prover h _ (by decide : 0 < 2 ^ 110) test range).trans (add_le_add_right ?_ _)
  rw [volume, Fintype.card_option, size, length]
  norm_num

variable [Fintype Seed] [Nonempty Seed]
  (family : ∀ s, Experiment Wire Coord total s)
  (program : SetupVector → Seed → Prover Wire Coord total)

theorem profile_failure_le
    (bounded : ∀ s seed, (program s seed).QueryBound (2 ^ 21))
    (size : Fintype.card Coord = 128) (length : total = 568) :
    (𝔼 s : SetupVector, 𝔼 seed : Seed, 𝔼 tape : Fin (2 ^ 110) → Slot,
      if failed (family s) (onTape (family s) (program s seed) (2 ^ 47) tape) then (1 : ℝ) else 0) ≤
      failure family program (2 ^ 47) + 1 / 2 ^ 22 := by
  unfold failure
  rw [← Finset.expect_const (Finset.univ_nonempty (α := SetupVector)) ((1 : ℝ) / 2 ^ 22),
    ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => ?_
  rw [expect_pair, ← Finset.expect_const (Finset.univ_nonempty (α := Seed)) ((1 : ℝ) / 2 ^ 22),
    ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun seed _ => ?_
  have h := profile_le (family s) (program s seed) (bounded s seed) size length
    (fun out => if failed (family s) out then (1 : ℝ) else 0) (fun _ => by split <;> norm_num)
  simp only [failed_iff] at h
  exact h

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.requests_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.profile_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.profile_failure_le

end
end ProtogaLattice.Akita.Fresh24.W24.Lazy
