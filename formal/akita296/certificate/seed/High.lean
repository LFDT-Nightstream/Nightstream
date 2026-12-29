import Canonical
open Sweep ProtogaLattice.Compression.Akita.AjtaiSetupV1 ProtogaLattice.Compression.Akita.Replay
set_option maxHeartbeats 1900000
set_option maxRecDepth 5000
set_option exponentiation.threshold 20000

namespace Canonical
structure High (s : WState) : Prop where
  a00 : common s.a00 32 = 0
  a10 : common s.a10 32 = 0
  a20 : common s.a20 32 = 0
  a30 : common s.a30 32 = 0
  a40 : common s.a40 32 = 0
  a01 : common s.a01 32 = 0
  a11 : common s.a11 32 = 0
  a21 : common s.a21 32 = 0
  a31 : common s.a31 32 = 0
  a41 : common s.a41 32 = 0
  a02 : common s.a02 32 = 0
  a12 : common s.a12 32 = 0
  a22 : common s.a22 32 = 0
  a32 : common s.a32 32 = 0
  a42 : common s.a42 32 = 0
  a03 : common s.a03 32 = 0
  a13 : common s.a13 32 = 0
theorem allValid {s : WState} {t : Shake128.State} {p : Fin 256}
    (r : Good p s t) (checked : High s) (i : Fin 17) :
    let w := (Keccak.ofState t)[i.val]!
    Fq.ofWord? w = some ⟨w⟩ := by
  by_cases hi0 : i.val = 0
  · simpa [hi0, Keccak.ofState, ← Array.getElem!_toList] using word r.a00 checked.a00
  by_cases hi1 : i.val = 1
  · simpa [hi1, Keccak.ofState, ← Array.getElem!_toList] using word r.a10 checked.a10
  by_cases hi2 : i.val = 2
  · simpa [hi2, Keccak.ofState, ← Array.getElem!_toList] using word r.a20 checked.a20
  by_cases hi3 : i.val = 3
  · simpa [hi3, Keccak.ofState, ← Array.getElem!_toList] using word r.a30 checked.a30
  by_cases hi4 : i.val = 4
  · simpa [hi4, Keccak.ofState, ← Array.getElem!_toList] using word r.a40 checked.a40
  by_cases hi5 : i.val = 5
  · simpa [hi5, Keccak.ofState, ← Array.getElem!_toList] using word r.a01 checked.a01
  by_cases hi6 : i.val = 6
  · simpa [hi6, Keccak.ofState, ← Array.getElem!_toList] using word r.a11 checked.a11
  by_cases hi7 : i.val = 7
  · simpa [hi7, Keccak.ofState, ← Array.getElem!_toList] using word r.a21 checked.a21
  by_cases hi8 : i.val = 8
  · simpa [hi8, Keccak.ofState, ← Array.getElem!_toList] using word r.a31 checked.a31
  by_cases hi9 : i.val = 9
  · simpa [hi9, Keccak.ofState, ← Array.getElem!_toList] using word r.a41 checked.a41
  by_cases hi10 : i.val = 10
  · simpa [hi10, Keccak.ofState, ← Array.getElem!_toList] using word r.a02 checked.a02
  by_cases hi11 : i.val = 11
  · simpa [hi11, Keccak.ofState, ← Array.getElem!_toList] using word r.a12 checked.a12
  by_cases hi12 : i.val = 12
  · simpa [hi12, Keccak.ofState, ← Array.getElem!_toList] using word r.a22 checked.a22
  by_cases hi13 : i.val = 13
  · simpa [hi13, Keccak.ofState, ← Array.getElem!_toList] using word r.a32 checked.a32
  by_cases hi14 : i.val = 14
  · simpa [hi14, Keccak.ofState, ← Array.getElem!_toList] using word r.a42 checked.a42
  by_cases hi15 : i.val = 15
  · simpa [hi15, Keccak.ofState, ← Array.getElem!_toList] using word r.a03 checked.a03
  have hi16 : i.val = 16 := by have := i.isLt; omega
  simpa [hi16, Keccak.ofState, ← Array.getElem!_toList] using word r.a13 checked.a13
end Canonical
