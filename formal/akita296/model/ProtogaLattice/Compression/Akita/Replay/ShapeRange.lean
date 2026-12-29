import ProtogaLattice.Compression.Akita.Replay.ShapeErase

set_option autoImplicit false

namespace ProtogaLattice.Compression.Akita.Replay

namespace Replayer

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

section States

variable (ops : Array Op)

/-- The run up to `j'` is the run up to `j ≤ j'` and then the operations between them. -/
theorem stateBefore_le {j j' : ℕ} (le : j ≤ j')
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take j') (channelStart pub)).1 = .ok ()) :
    (runFrom pub proof messages (ops.zipIdx.toList.take j) (channelStart pub)).1 = .ok () ∧
      (runFrom pub proof messages ((ops.zipIdx.toList.take j').drop j)
        (stateBefore pub proof messages ops j)).1 = .ok () ∧
      stateBefore pub proof messages ops j' = (runFrom pub proof messages
        ((ops.zipIdx.toList.take j').drop j) (stateBefore pub proof messages ops j)).2 := by
  have cut : ops.zipIdx.toList.take j' =
      ops.zipIdx.toList.take j ++ (ops.zipIdx.toList.take j').drop j := by
    conv_lhs => rw [← List.take_append_drop j (ops.zipIdx.toList.take j')]
    rw [List.take_take, Nat.min_eq_left le]
  rw [cut, runFrom_append_fst] at ok
  refine ⟨ok.1, ok.2, ?_⟩
  unfold stateBefore
  conv_lhs => rw [cut]
  rw [runFrom_append_snd pub proof messages _ _ _ ok.1]

/-- The state after the operation `j`: its step on the state before it, without a stop. -/
theorem stateBefore_succ {j : ℕ} {op : Op} (at_ : ops[j]? = some op)
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take (j + 1)) (channelStart pub)).1 =
      .ok ()) :
    (((step pub proof messages j op).run).run (stateBefore pub proof messages ops j)).1 = .ok () ∧
      stateBefore pub proof messages ops (j + 1) =
        (((step pub proof messages j op).run).run (stateBefore pub proof messages ops j)).2 := by
  rw [take_succ_zipIdx ops at_, runFrom_append_fst, runFrom_cons_fst] at ok
  refine ⟨ok.2.1, ?_⟩
  unfold stateBefore
  rw [take_succ_zipIdx ops at_, runFrom_append_snd pub proof messages _ _ _ ok.1,
    runFrom_cons_snd pub proof messages _ _ _ ok.2.1]
  rfl

end States
end Replayer
end ProtogaLattice.Compression.Akita.Replay
