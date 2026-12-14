import W22NativeCheckpoints
import W24CanonicalDataLengths

/-! # W22 point lengths from checked replay -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (foldResult tensorResult)

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

structure Lengths (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (state : Fin 6 → Replayer) (last : Replayer) : Prop where
  first : (foldResult E (state 0) 0).1.length = 23
  second : (foldResult E (state 1) 1).1.length = 21
  third : (tensorResult E (state 3) 2).1.length = 19
  fourth : (tensorResult E (state 4) 3).1.length = 17
  fifth : (tensorResult E (state 5) 4).1.length = 16
  terminal : (tensorResult E last 5).1.length = 16

private abbrev sk := skeleton (layout22 0 0)

private def measured (i : Fin 6) (n : ℕ) :=
  drawnCount ⟨i, "fused.point", none⟩ (sk.zipIdx.take (fusedIndex (layout22 0 0) i)) == some n

private theorem first : measured 0 23 = true := by decide +kernel
private theorem second : measured 1 21 = true := by decide +kernel

variable [Fintype E] [DecidableEq E] {pub : Public} {proof : ByteArray}
    {ms : Array Message} {full : Array Fq} {z : Array ℤ}
    (cp : Checkpoints E pub proof ms full z)

include cp

private theorem fold_length {i : Fin 6} {n : ℕ} (h : measured i n = true) :
    (foldResult E (foldState pub proof ms i) i).1.length = n := by
  have erased : pub.ops.toList.map Op.erase = sk := by
    rw [script_erase (cp.layout ▸ cp.scripted)]; rfl
  have count : drawnCount ⟨i, "fused.point", none⟩
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout i)) = some n := by
    rw [cp.layout]
    exact joined_drawnCount erased _ _ (eq_of_beq h)
  have size := size_drawnCount pub proof ms _ _ _ count (before_of_replay pub proof ms cp.replayed _)
  rw [channelStart_fresh, Array.size_empty, Nat.zero_add] at size
  simp only [foldResult, List.length_map, Array.length_toList]
  exact size

private theorem tensor_length {level n c t next : ℕ}
    (frame : TensorFrame pub.ops level n c t next) :
    (tensorResult E (stateBefore pub proof ms pub.ops next) level).1.length = n := by
  obtain ⟨ran, stepped⟩ := replay_step_ok pub proof ms cp.replayed frame.at_
  have len := (tensorLink_before (E := E) pub proof (decode_aligned cp.decoded)
    frame.rounds ran stepped frame.after frame.kept (fun _ => 0)).1
  simp only [tensorResult, List.length_map]
  exact len

theorem lengthsOfCheckpoints : Lengths E (foldState pub proof ms) (lastState pub proof ms) := by
  have scripted : script Registered.layout pub.plan = .ok pub.ops := cp.layout ▸ cp.scripted
  refine ⟨fold_length cp first, fold_length cp second, ?_, ?_, ?_,
    tensor_length cp (terminalFrame scripted)⟩
  all_goals unfold foldState; rw [cp.layout]
  · exact tensor_length cp (tensorFrame scripted .third)
  · exact tensor_length cp (tensorFrame scripted .fourth)
  · exact tensor_length cp (tensorFrame scripted .fifth)

end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.lengthsOfCheckpoints
