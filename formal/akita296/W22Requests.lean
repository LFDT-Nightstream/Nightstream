import W22Packet
import W24ReportSimulation

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.W22.Format

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
open Fresh24.W24.Opening (afterPrefix prefix_local)
open Fresh24.W24
open scoped BigOperators

noncomputable section
attribute [local instance low] Classical.propDecidable

variable {Wire : Type} {b q : ℕ} (f : Format Wire) (s : Supply) (p : Prover Wire)

abbrev Cells (budget : ℕ) :=
  Lazy.Cell (Address Wire 507) (Option Coord) budget (f.body s).protocol.stages

noncomputable def flatten (budget : ℕ) : (f.Cells s budget → Replay.CodeSlot E) ≃ Coins Wire budget :=
  Lazy.environment.trans (Equiv.prodCongr (Equiv.refl _) (f.tape s budget).symm)

noncomputable def request (budget : ℕ) := Lazy.simulate (afterPrefix (f.body s) 0) p budget

/-- Akita Theorem 10.17. The request log counts every slot read, including
repeated reads and retries. Each full answer has 128 coordinates and a work slot. -/
theorem reads (bounded : p.QueryBound q) (σ : f.Cells s b → Replay.CodeSlot E) :
    Lazy.Probe.Reads σ (f.request s p b)
      ((transcript 507 (f.Accept s)).final p (f.flatten s b σ).1,
        f.output s p (f.flatten s b σ))
      ((129 * (q + 507) + 2) * f.runs s p (f.flatten s b σ)) := by
  have h := Lazy.simulate_reads (afterPrefix (f.body s) 0) p bounded
    (prefix_local _ _ (f.locality s)) σ
  have volume : Lazy.volume (Option Coord) q (afterPrefix (f.body s) 0).protocol.stages =
      129 * (q + 507) + 2 := by
    have stages : (afterPrefix (f.body s) 0).protocol.stages = 507 :=
      congrArg Protocol.stages (f.suffix s).protocol
    rw [stages]
    simp [Lazy.volume, Coord]
  rw [volume] at h
  rw [← (f.suffix s).protocol]
  unfold output runs flatten
  simp only [Equiv.trans_apply, Equiv.prodCongr_apply, Prod.map, Equiv.refl_apply,
    Equiv.apply_symm_apply]
  exact h

noncomputable def requests (coins : Coins Wire b) : ℕ :=
  ((f.request s p b).queries ((f.flatten s b).symm coins)).length

theorem request_output (bounded : p.QueryBound q) (coins : Coins Wire b) :
    (f.request s p b).run ((f.flatten s b).symm coins) =
      ((transcript 507 (f.Accept s)).final p coins.1, f.output s p coins) := by
  simpa only [Equiv.apply_symm_apply] using (f.reads s p bounded ((f.flatten s b).symm coins)).1

theorem requests_le (bounded : p.QueryBound q) (coins : Coins Wire b) :
    f.requests s p coins ≤ (129 * (q + 507) + 2) * f.runs s p coins := by
  simpa only [requests, Equiv.apply_symm_apply] using (f.reads s p bounded ((f.flatten s b).symm coins)).2

variable [Finite Wire]

theorem expected_requests (bounded : p.QueryBound q) (budget : ℕ) :
    (𝔼 coins : Coins Wire budget, (f.requests s p coins : ℝ)) ≤
      (129 * (q + 507 : ℝ) + 2) *
        (𝔼 coins : Coins Wire budget, (f.runs s p coins : ℝ)) := by
  rw [Finset.mul_expect]
  exact Finset.expect_le_expect fun coins _ => by exact_mod_cast f.requests_le s p bounded coins

theorem expected (bounded : p.QueryBound q) (budget : ℕ) :
    (𝔼 coins : Coins Wire budget, (f.runs s p coins : ℝ)) ≤
      71217709056 + (q + 1 : ℝ) * (71217709056 - 1) := by
  have h := Fresh24.W24.Opening.runs_le (f.suffix s) p bounded budget
  rw [← Finset.univ_product_univ, Finset.expect_product]
  push_cast at h
  refine le_of_eq_of_le ?_ h
  exact Finset.expect_congr rfl fun _ _ =>
    Fintype.expect_equiv (f.tape s budget) _ _ fun _ => rfl

theorem request_bound (bounded : p.QueryBound q) (budget : ℕ) :
    (𝔼 coins : Coins Wire budget, (f.requests s p coins : ℝ)) ≤
      (129 * (q + 507 : ℝ) + 2) * (71217709056 + (q + 1 : ℝ) * (71217709056 - 1)) :=
  (f.expected_requests s p bounded budget).trans
    (mul_le_mul_of_nonneg_left (f.expected s p bounded budget) (by positivity))

end
end ProtogaLattice.Akita.W22.Format

#audit_axioms ProtogaLattice.Akita.W22.Format.reads
#audit_axioms ProtogaLattice.Akita.W22.Format.request_output
#audit_axioms ProtogaLattice.Akita.W22.Format.requests_le
#audit_axioms ProtogaLattice.Akita.W22.Format.expected_requests
#audit_axioms ProtogaLattice.Akita.W22.Format.expected
#audit_axioms ProtogaLattice.Akita.W22.Format.request_bound
