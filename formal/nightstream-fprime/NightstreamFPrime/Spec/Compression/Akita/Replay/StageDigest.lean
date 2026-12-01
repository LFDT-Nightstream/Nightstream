import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinStage
import NightstreamFPrime.Spec.Compression.Akita.Replay.Resolve

/-! A key that no operation writes between two states has the same bytes on both states
(`stateBefore_bytes`; Akita revision `d50f700`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Frames

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- A key that no operation from `c` to `c'` writes has the same bytes before `c` and before
`c'`. -/
theorem stateBefore_bytes {ops : Array Op} {c c' : ℕ} (le : c ≤ c') {K R : List Key}
    (free : frees ((ops.zipIdx.toList.take c').drop c) K R = true) :
    ∀ k ∈ K, (stateBefore pub proof messages ops c').derived.bytes.get? k =
      (stateBefore pub proof messages ops c).derived.bytes.get? k := by
  have split : ops.zipIdx.toList.take c' =
      ops.zipIdx.toList.take c ++ (ops.zipIdx.toList.take c').drop c := by
    conv_lhs => rw [← List.take_append_drop c (ops.zipIdx.toList.take c')]
    rw [List.take_take, Nat.min_eq_left le]
  unfold stateBefore
  rw [split, runFrom_append]
  rcases runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub) with
    ⟨_ | _, s₁⟩
  · exact fun _ _ => rfl
  · exact fun k inside => ((runFrom_grows pub proof messages _ s₁).same k fun written => by
      obtain ⟨y, member, found⟩ := List.mem_flatMap.mp written
      exact frees_writes free inside y member found).2.2.2

end Frames

end NightstreamFPrime.Spec.Compression.Akita.Replay
