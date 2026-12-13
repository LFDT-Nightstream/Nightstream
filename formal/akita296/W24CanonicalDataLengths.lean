import W24OracleFields
import W24LinkHonest

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2400000

namespace ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Terminal

noncomputable section

private abbrev sk := skeleton (layout24 0 0)

private def measured (level : Fin 6) (k : Replay.Key) (n : ℕ) :=
  drawnCount k (sk.zipIdx.take (fusedIndex (layout24 0 0) level)) == some n

private theorem prefixSize : measured 0 ⟨0, "stage3.point", none⟩ 20 = true := by decide +kernel
private theorem witnessSize : measured 0 ⟨0, "fused.point", none⟩ 24 = true := by decide +kernel
private theorem packingSize : measured 1 ⟨1, "fused.point", none⟩ 22 = true := by decide +kernel

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Replay.Message} {full : Array Fq} {z : Array ℤ}
  {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (cp : Checkpoints E pub proof messages full z)

include layout scripted cp

private theorem recorded_size {level : Fin 6} {k : Replay.Key} {n : ℕ}
    (h : measured level k n = true) :
    (recordedIn (foldState pub proof messages level) k).size = n := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  have count : drawnCount k (pub.ops.zipIdx.toList.take (fusedIndex pub.layout level)) = some n := by
    rw [layout]
    exact joined_drawnCount erased _ _ (eq_of_beq h)
  have sz := size_drawnCount pub proof messages _ _ _ count
    (before_of_replay pub proof messages cp.replayed _)
  rw [channelStart_fresh, Array.size_empty, Nat.zero_add] at sz
  exact sz

theorem prefix_length :
    (prefixResult E (foldState pub proof messages 0)).1.length = 20 := by
  rw [prefixResult_eq layout scripted cp]
  simp only [List.length_map, Array.length_toList]
  exact recorded_size layout scripted cp prefixSize

theorem witness_length :
    (foldResult E (foldState pub proof messages 0) 0).1.length = 24 := by
  simp only [foldResult, List.length_map, Array.length_toList]
  exact recorded_size layout scripted cp witnessSize

theorem packing_length :
    (foldResult E (foldState pub proof messages 1) 1).1.length = 22 := by
  simp only [foldResult, List.length_map, Array.length_toList]
  exact recorded_size layout scripted cp packingSize

theorem tensor_length (t : TraceStage) :
    (tensorResult E (tensorState pub proof messages (some t)) t.previous).1.length =
      (fold24 t.previous).vars - 1 := by
  obtain ⟨j, at_, rounds, _, after, _, kept⟩ := replayTensorFrame pub layout scripted (some t)
  obtain ⟨ran, stepped⟩ := replay_step_ok pub proof messages cp.replayed at_
  have len := (tensorLink_before (E := E) pub proof (decode_aligned cp.decoded)
    rounds ran stepped after kept (fun _ => 0)).1
  simp only [tensorResult, List.length_map]
  exact len

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.prefix_length
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.witness_length
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.packing_length
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.tensor_length

end
end ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData
