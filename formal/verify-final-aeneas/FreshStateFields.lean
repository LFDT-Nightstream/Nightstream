import SpongeAbsorb
import AkitaOpeningRequests
import NightstreamFPrime.Lifecycle.BoundedDepth.State

open Aeneas Aeneas.Std Result ControlFlow nightstream CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.BoundedDepth

namespace Nightstream.FreshStateHash

open nightstream_fprime.bounded_depth.words

def slotFields (s : Slot) : List F :=
  SpongeAbsorb.decode s.commitment.val ++ (s.evaluations.val.flatMap fun p => SpongeAbsorb.decode p.val) ++
    (s.point.val.flatMap fun p => SpongeAbsorb.decode p.val) ++ SpongeAbsorb.decode s.public_input.val ++
    [Poseidon2.ofNat s.depth.val]

def inner (s : Slot) := Poseidon2.hash (slotDomainChunk ++ slotFields s)

def stateFields (s : nightstream_fprime.bounded_depth.words.State) : List F :=
  BoundedDepth.stateDomainChunk ++ SpongeAbsorb.decode s.keys.val[0]!.val ++ SpongeAbsorb.decode s.keys.val[1]!.val ++
    [Poseidon2.ofNat s.iteration.val] ++ SpongeAbsorb.decode s.z0.val ++ SpongeAbsorb.decode s.current.val ++
    [Poseidon2.ofNat s.pc.val] ++ inner (s.slots.val.get ⟨0, by simp⟩) ++ inner (s.slots.val.get ⟨1, by simp⟩)

theorem padded (xs : List F) :
    (Transcript.absorb Transcript.initialState (xs ++ [1])).take Poseidon2.digestLen = Poseidon2.hash xs := by
  rw [Poseidon2.hash_eq_hashFast]
  unfold Transcript.absorb Poseidon2.hashFast
  rw [Poseidon2.absorbBlocksFast_eq_indexed]
  have count : ((xs ++ [(1 : F)]).length + Poseidon2.rate - 1) / Poseidon2.rate =
      xs.length / Poseidon2.rate + 1 := by simp [Poseidon2.rate]
  rw [count, List.range_succ, List.map_append, List.foldl_append]
  simp only [List.map_cons, List.map_nil, List.foldl_cons, List.foldl_nil]
  congr 2
  · congr 1
    apply List.map_congr_left
    intro i hi
    rw [List.mem_range] at hi
    have room : (i+1)*Poseidon2.rate ≤ xs.length := (Nat.le_div_iff_mul_le (by decide)).mp hi
    rw [Nat.succ_mul] at room
    rw [List.drop_append_of_le_length (by omega), List.take_append_of_le_length]
    rw [List.length_drop]
    omega
  · unfold Poseidon2.lastWords
    have bound := Nat.div_mul_le_self xs.length Poseidon2.rate
    rw [List.drop_append_of_le_length bound, List.take_of_length_le]
    simp only [List.length_append, List.length_drop, List.length_cons, List.length_nil, Poseidon2.rate] at *
    omega

end Nightstream.FreshStateHash
