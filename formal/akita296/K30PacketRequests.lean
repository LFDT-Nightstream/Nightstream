import K30PacketRequestsLocal
import W24ReportSimulation

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.K30.Packet

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open K30Schedule (Registered)
open Fresh24.W24.Opening (afterPrefix prefix_local)
open Fresh24.W24
open scoped BigOperators

noncomputable section
attribute [local instance low] Classical.propDecidable

variable {r : Registered} {E Wire Mid : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra Zq E] [Degree2 E] {total b q : ℕ}
  (x : Packet r E Wire Mid total) (s : Supply) (p : Prover Wire E total)

abbrev Cells (budget : ℕ) :=
  Lazy.Cell (Address Wire total) (Option Coord) budget (x.body s).protocol.stages

def flatten (budget : ℕ) : (x.Cells s budget → Replay.CodeSlot E) ≃ Coins Wire E total budget :=
  Lazy.environment.trans (Equiv.prodCongr (Equiv.refl _) (x.tape s budget).symm)

def request (budget : ℕ) := Lazy.simulate (afterPrefix (x.body s) 0) p budget

/-- Akita Theorem 10.17. The request log counts every slot read, including
repeated reads and retries. Each full answer has 2048 coordinates and a work slot. -/
theorem reads (bounded : p.QueryBound q) (σ : x.Cells s b → Replay.CodeSlot E) :
    Lazy.Probe.Reads σ (x.request s p b)
      ((transcript total (x.Accept s)).final p (x.flatten s b σ).1,
        x.output s p (x.flatten s b σ))
      ((2049 * (q + total) + 2) * x.runs s p (x.flatten s b σ)) := by
  have h := Lazy.simulate_reads (afterPrefix (x.body s) 0) p bounded
    (prefix_local _ _ (x.locality s)) σ
  have volume : Lazy.volume (Option Coord) q (afterPrefix (x.body s) 0).protocol.stages =
      2049 * (q + total) + 2 := by
    have stages : (afterPrefix (x.body s) 0).protocol.stages = total :=
      congrArg Protocol.stages (x.suffix s).protocol
    rw [stages]
    simp [Lazy.volume, Coord]
  rw [volume] at h
  rw [← (x.suffix s).protocol]
  unfold output runs flatten
  simp only [Equiv.trans_apply, Equiv.prodCongr_apply, Prod.map, Equiv.refl_apply,
    Equiv.apply_symm_apply]
  exact h

def requests (coins : Coins Wire E total b) : ℕ :=
  ((x.request s p b).queries ((x.flatten s b).symm coins)).length

theorem request_output (bounded : p.QueryBound q) (coins : Coins Wire E total b) :
    (x.request s p b).run ((x.flatten s b).symm coins) =
      ((transcript total (x.Accept s)).final p coins.1, x.output s p coins) := by
  simpa only [Equiv.apply_symm_apply] using (x.reads s p bounded ((x.flatten s b).symm coins)).1

theorem requests_le (bounded : p.QueryBound q) (coins : Coins Wire E total b) :
    x.requests s p coins ≤ (2049 * (q + total) + 2) * x.runs s p coins := by
  simpa only [requests, Equiv.apply_symm_apply] using (x.reads s p bounded ((x.flatten s b).symm coins)).2

variable [Finite Wire]

theorem expected_requests (bounded : p.QueryBound q) (budget : ℕ) :
    (𝔼 coins : Coins Wire E total budget, (x.requests s p coins : ℝ)) ≤
      (2049 * (q + total : ℝ) + 2) *
        (𝔼 coins : Coins Wire E total budget, (x.runs s p coins : ℝ)) := by
  rw [Finset.mul_expect]
  exact Finset.expect_le_expect fun coins _ => by exact_mod_cast x.requests_le s p bounded coins

theorem request_bound (bounded : p.QueryBound q) (budget : ℕ) :
    (𝔼 coins : Coins Wire E total budget, (x.requests s p coins : ℝ)) ≤
      (2049 * (q + total : ℝ) + 2) * (4 * r.tree + (q + 1 : ℝ) * (4 * r.tree - 1)) := by
  refine (x.expected_requests s p bounded budget).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
  have h := Fresh24.W24.Opening.runs_le (x.suffix s) p bounded budget
  rw [← Finset.univ_product_univ, Finset.expect_product]
  push_cast at h
  refine le_of_eq_of_le ?_ h
  exact Finset.expect_congr rfl fun _ _ =>
    Fintype.expect_equiv (x.tape s budget) _ _ fun _ => rfl

end
end ProtogaLattice.Akita.K30.Packet

#audit_axioms ProtogaLattice.Akita.K30.Packet.reads
#audit_axioms ProtogaLattice.Akita.K30.Packet.request_output
#audit_axioms ProtogaLattice.Akita.K30.Packet.requests_le
#audit_axioms ProtogaLattice.Akita.K30.Packet.expected_requests
#audit_axioms ProtogaLattice.Akita.K30.Packet.request_bound
