import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Spans
import ProtogaLattice.Implementation.Nebula.Circuit.FirstPlan

/-!
# The whole-run block on the first test plan

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. SuperNeo's first
test plan, the plan `vectors/memory_run/` emits, on the whole-run step block of its two steps.

* `FirstPlan.plan_valid`: the first test plan keeps rules 1 to 5, and its images are 32-bit words.
* `FirstPlan.runBlock_sized`: its whole-run block of two steps has 6,838 own columns and 6,836
  rows (computed).
* `FirstPlan.runBlock_fits`, `FirstPlan.runJoined_fits`: the block, and the block joined to two
  copies of cells with no own columns and at most one row, fit v1's step from `2^17` columns on the
  block's spans, where `F'` leaves a block `2^{ℓz} − 97,635` own columns and 33,460,570 rows
  (`Circuit.v1LaneFits_room`).
-/

namespace ProtogaLattice.Exec.Memory.FirstPlan

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

local notation "Q" => fieldModulus

/-- The first test plan keeps rules 1 to 5, and its images are 32-bit words. -/
theorem plan_valid : plan.Valid where
  toValid := valid.toValid
  romWords := by decide
  ramWords := by decide

/-- The first test plan's whole-run block of its two steps: 6,838 own columns and 6,836 rows. -/
theorem runBlock_sized :
    (WholeRun.RunBlock.block geometry app 2).k = 6838 ∧
      (WholeRun.RunBlock.block geometry app 2).rows.length = 6836 := by
  rw [(WholeRun.RunBlock.block_sized geometry app 2).1,
    (WholeRun.RunBlock.block_sized geometry app 2).2]
  exact ⟨by decide +kernel, by decide +kernel⟩

/-- The first test plan's whole-run block of two steps fits v1's step from `2^17` columns on its
spans: `97,635 + 6,838 ≤ 2^17`. -/
theorem runBlock_fits {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (h17 : 17 ≤ ℓz) :
    Circuit.V1LaneFits h8 (WholeRun.RunBlock.block geometry app 2)
      (WholeRun.RunBlock.spans geometry app 2) := by
  have hbits : WholeRun.RunBlock.bitWords geometry = 163 := by decide
  rw [WholeRun.RunBlock.v1LaneFits_spans, runBlock_sized.1, runBlock_sized.2, hbits]
  exact ⟨by norm_num, le_trans (by norm_num) (Nat.pow_le_pow_right (by norm_num) h17), by norm_num⟩

/-- Cells with no own columns and at most one row, joined to the first test plan's whole-run block
of two steps, fit v1's step from `2^17` columns on the block's spans. -/
theorem runJoined_fits {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (h17 : 17 ≤ ℓz) (C : Circuit.CellBlock Q)
    (hk : C.k = 0) (hu : C.used ≤ 1) :
    Circuit.V1LaneFits h8 (WholeRun.RunBlock.joined geometry app 2 C)
      (WholeRun.RunBlock.spans geometry app 2 ++ []) := by
  have hbits : WholeRun.RunBlock.bitWords geometry = 163 := by decide
  rw [WholeRun.RunBlock.v1LaneFits_joined, runBlock_sized.1, runBlock_sized.2, hbits, hk]
  refine ⟨by omega, le_trans (by norm_num) (Nat.pow_le_pow_right (by norm_num) h17), rfl, by simp⟩

end ProtogaLattice.Exec.Memory.FirstPlan
