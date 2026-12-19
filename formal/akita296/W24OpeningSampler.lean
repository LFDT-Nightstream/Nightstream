import W24OpeningProbability

set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.W24.Opening

open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open ProtogaLattice.Exec
open W24Link (Coord Path)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E

noncomputable section

def executions (q : ℕ) := 226492858368 + (q + 1) * 226492858367
def requests (q : ℕ) := (129 * (q + 568) + 2) * executions q
def cap (q : ℕ) := 2 ^ 14 * requests q

theorem fits {q : ℕ} (bound : q ≤ 2 ^ 21) : 0 < cap q ∧ cap q ≤ 2 ^ 110 := by
  have h : cap q ≤ cap (2 ^ 21) := by
    unfold cap requests executions
    exact Nat.mul_le_mul_left _ (Nat.mul_le_mul (by omega) (by omega))
  exact ⟨by unfold cap requests executions; positivity, h.trans (by decide)⟩

namespace Engine

variable {Wire : Type} {s : SetupVector} {f : Format Wire} {accept : Path E Wire → Prop}
  (x : Engine f s accept) (prover : Prover Wire Coord 568) {q b : ℕ}

abbrev Cells (budget : ℕ) :=
  Lazy.Cell (Address Wire 568) (Option Coord) budget x.body.protocol.stages

def flatten (budget : ℕ) : (x.Cells budget → Slot) ≃ Coins Wire Coord 568 budget :=
  Lazy.environment.trans (Equiv.prodCongr (Equiv.refl _) (x.tape budget).symm)

def request (budget : ℕ) := Lazy.simulate (afterPrefix x.body 75) prover budget

theorem reads (bounded : prover.QueryBound q) (σ : x.Cells b → Slot) :
    Lazy.Probe.Reads σ (x.request prover b)
      (x.body.protocol.final prover (x.flatten b σ).1, x.output prover (x.flatten b σ))
      (Lazy.volume (Option Coord) q 568 * x.runs prover (x.flatten b σ)) := by
  have h := Lazy.simulate_reads (afterPrefix x.body 75) prover bounded
    (prefix_local x.body 75 x.localRule) σ
  have stages : (afterPrefix x.body 75).protocol.stages = 568 :=
    congrArg Protocol.stages x.suffix.protocol
  rw [congrArg (Lazy.volume (Option Coord) q) stages] at h
  unfold output runs flatten
  simp only [Equiv.trans_apply, Equiv.prodCongr_apply, Prod.map, Equiv.refl_apply, Equiv.apply_symm_apply]
  exact h

variable [Finite Wire]

theorem expected_requests (bounded : prover.QueryBound q) (budget : ℕ) :
    (𝔼 σ : x.Cells budget → Slot, (((x.request prover budget).queries σ).length : ℝ)) ≤ requests q := by
  have cost : (requests q : ℝ) = (Lazy.volume (Option Coord) q 568 : ℝ) *
      (226492858368 + (q + 1 : ℝ) * 226492858367) := by
    simp [requests, executions, Lazy.volume, W24Link.Coord]
  rw [cost]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (x.expected_runs prover bounded budget) (by positivity))
  rw [Finset.mul_expect]
  refine le_trans ?_ (Fintype.expect_equiv (x.flatten budget)
    (fun σ => (Lazy.volume (Option Coord) q 568 : ℝ) *
      x.runs prover (x.flatten budget σ)) _ (fun _ => rfl)).le
  exact Finset.expect_le_expect fun σ _ => by exact_mod_cast (x.reads prover bounded σ).2

theorem timeout (bounded : prover.QueryBound q) (budget : ℕ) :
    (𝔼 σ : x.Cells budget → Slot,
      if cap q < ((x.request prover budget).queries σ).length then (1 : ℝ) else 0) ≤ 1 / 2 ^ 14 := by
  have pos : (0 : ℝ) < requests q := by unfold requests executions; positivity
  have rate : (requests q : ℝ) / cap q = 1 / 2 ^ 14 := by
    rw [cap, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat]
    field_simp
  refine le_trans ?_ ((div_le_div_of_nonneg_right (x.expected_requests prover bounded budget)
    (Nat.cast_nonneg (cap q))).trans rate.le)
  rw [Finset.expect_div]
  refine Finset.expect_le_expect fun σ _ => ?_
  split
  · rename_i high
    apply (one_le_div (by unfold cap; push_cast; positivity)).mpr
    exact_mod_cast high.le
  · positivity

end Engine
end
end ProtogaLattice.Akita.Fresh24.W24.Opening

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.fits
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Engine.reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Engine.expected_requests
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Engine.timeout
