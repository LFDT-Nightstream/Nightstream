import ProtogaLattice.Implementation.Machines.Cost.Lane
import ProtogaLattice.Implementation.Machines.Bytecode.ReadPrefix

/-!
# Bounded reads of adversarial v1 fold messages (HyperNova Definition 8)
-/

namespace ProtogaLattice.Exec.IVC.LaneCost

open Circuit

attribute [local instance] fact_nonSquare_v1

set_option maxRecDepth 100000 in
/-- Truncating the fold message at 5,953 bytes preserves the full verifier output. -/
theorem check_message_prefix (s : KeyInput) (c : CheckArgs s.lane) :
    Check.output ⟨s, { c with message := c.message.take 5953 }⟩ = Check.output ⟨s, c⟩ := by
  by_cases small : c.message.length ≤ 5953
  · rw [List.take_of_length_le small]
  · have long : 5953 ≤ c.message.length := by omega
    have truncated : (c.message.take 5953).length = 5953 := by simp [List.length_take, Nat.min_eq_left long]
    have reject (bs : List UInt8) (h : bs.length ≠ 5952) :
        Check.output ⟨s, {c with message := bs}⟩ = [0] := by
      unfold Check.output
      dsimp only
      rw [laneFsVerify_eq_none_of_length _ _ _ _ _ _ _ h]
    exact (reject _ (by omega)).trans (reject c.message (by omega)).symm

open Protocols.IVC

/-- A finite machine retains the first 5,953 message bytes. Its budget includes one
transition for every excess byte that must be removed from the input stack. -/
theorem message_prefix_time :
    computesWithin (controlSize (ReadPrefix.machine 5953)) id (List.take 5953)
      (fun bytes => 11909 + (bytes.length - 5953)) := by
  refine ⟨⟨ReadPrefix.machine 5953, Equiv.refl _, Equiv.refl _⟩,
    fun _ => (inferInstance : Finite UInt8), le_rfl, fun bytes => ?_⟩
  change Nonempty (Turing.TM2OutputsInTime (ReadPrefix.machine 5953) (bytes.map id) (some ((bytes.take 5953).map id)) _)
  erw [List.map_id, List.map_id]
  exact ReadPrefix.take_cost 5953 bytes

end ProtogaLattice.Exec.IVC.LaneCost
