import ProtogaLattice.Implementation.Nebula.Circuit.MemorySize
import ProtogaLattice.Implementation.Nebula.Circuit.FirstPlan
import ProtogaLattice.Proofs.FPrime.V1

/-!
# The memory block on v1's step

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-030-hybrid-encoding.md`, unit H6e, and
`paper/decisions/DR-033-superneo-configuration.md`, item 7. What `V1LaneMemory` asks of the memory block
beyond its refinement (`MemoryApp.block_refines`): the start words that decode to the start carry,
and a block that fits v1's step on the lane cube beside `F'`.

* `MemoryApp.start_decode`: the start carry's words decode back to it.
* `FirstPlan.plan_valid`: the first test plan keeps rules 1 to 5, and its images are 32-bit words.
* `FirstPlan.block_sized`: its memory block of its segment's two steps has 10,878 own columns and
  10,898 rows (computed).
* `FirstPlan.block_fits`: so it fits v1's step from `2^17` columns on its `field` spans, where
  `F'` leaves a block `2^{ℓz} − 97,635` own columns and 33,460,570 rows
  (`Circuit.v1LaneFits_room`).
-/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

namespace MemoryApp

/-- The start carry's words decode back to the start carry. -/
theorem start_decode (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) :
    (blockBinding plan.toGeometry app).decode (carryVector (startCarry (context plan))) =
      startCarry (context plan) :=
  decodeCarry_carryVector ⟨show 0 < fieldModulus by decide, Geometry.n_lt valid,
    show 0 < fieldModulus by decide⟩

end MemoryApp

namespace FirstPlan

/-- The first test plan keeps rules 1 to 5, and its images are 32-bit words. -/
theorem plan_valid : plan.Valid where
  toValid := valid.toValid
  romWords := by decide
  ramWords := by decide

/-- The first test plan's memory block of its segment's two steps: 10,878 own columns and 10,898
rows. -/
theorem block_sized :
    (MemoryApp.block geometry app 2).k = 10878 ∧ (MemoryApp.block geometry app 2).rows.length = 10898 := by
  rw [(MemoryApp.block_sized geometry app 2).1, (MemoryApp.block_sized geometry app 2).2]
  exact ⟨by decide +kernel, by decide +kernel⟩

/-- The first test plan's memory block of two steps fits v1's step from `2^17` columns on its
`field` spans: `97,635 + 10,878 ≤ 2^17`. -/
theorem block_fits {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (h17 : 17 ≤ ℓz) :
    Circuit.V1LaneFits h8 (MemoryApp.block geometry app 2) (MemoryApp.block geometry app 2).fields := by
  rw [Circuit.v1LaneFits_room, Circuit.Block.length_fields, block_sized.1, block_sized.2]
  refine ⟨by norm_num, le_trans (by norm_num) (Nat.pow_le_pow_right (by norm_num) h17), rfl, ?_⟩
  simp only [Circuit.Block.fields, List.count_replicate, block_sized.1]
  norm_num

end FirstPlan

end ProtogaLattice.Exec.Memory
