import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Bytes

/-! Locality of the replay of the bytes of given wire messages of a row of `key30.aks` (Akita
revision `d50f700`; `run_alike_of_inputs` of `Replay/CausalTrace.lean`; ePrint 2026/1983,
revision of 2026-11-23, Section 10.3).

- `datum30_agree`: two families of wire messages and nonces that agree at each stage up to `k`
  give the same datum `datum30` at each reading operation of a stage up to `k`.
- `stateBefore_local30`: the state of the replay of `bytesOf30` before the operation `c` is a
  function of the wire messages and the nonces of the stages up to `k`, when each operation
  before `c` is in a stage up to `k`: two such families give alike states (one sponge and one
  core), on runs without a stop before `c`.
- `stateBefore_work30`: the form after the work `w` of the stage `k`, where the code squeezes
  the challenges of the stage: the state before `w + 1` is a function of the wire messages and
  the nonces of the stages up to `k`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {wires wires' : ℕ → Key30.Wire r E} {work work' respond respond' : ℕ → ℕ}

/-- Two families of wire messages and nonces that agree at each stage up to `k` give the same
datum at each reading operation of a stage up to `k`. -/
theorem datum30_agree {k : ℕ}
    (agree : ∀ j ≤ k, wires j = wires' j ∧ work j = work' j ∧ respond j = respond' j)
    {i : ℕ} (early : stageAt pub.ops.toList i ≤ k) (op : Op) :
    datum30 r pub (wires (stageAt pub.ops.toList i)) (work (stageAt pub.ops.toList i))
        (respond (stageAt pub.ops.toList i)) op =
      datum30 r pub (wires' (stageAt pub.ops.toList i)) (work' (stageAt pub.ops.toList i))
        (respond' (stageAt pub.ops.toList i)) op := by
  obtain ⟨same, sameWork, sameRespond⟩ := agree _ early
  rw [same, sameWork, sameRespond]

/-- The state of the replay of `bytesOf30` before the operation `c` is a function of the wire
messages and the nonces of the stages up to `k`, when each operation before `c` is in a stage up
to `k`, on runs without a stop before `c`. -/
theorem stateBefore_local30 (fit : Fit30 r pub wires work respond)
    (fit' : Fit30 r pub wires' work' respond') {k : ℕ}
    (agree : ∀ j ≤ k, wires j = wires' j ∧ work j = work' j ∧ respond j = respond' j) {c : ℕ}
    (early : ∀ i < c, stageAt pub.ops.toList i ≤ k)
    (ran : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ())
    (ran' : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray
      (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ()) :
    Alike (stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops c)
      (stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray pub.ops
        c) :=
  stateBefore_alike_honest pub (dataFit_bytesOf30 fit) (dataFit_bytesOf30 fit')
    (fun i lt op _ _ => datum30_agree agree (early i lt) op) ran ran'

/-- After the work `w` of the stage `k` (the operation `w` is in the stage `k`), the state of the
replay of `bytesOf30` is a function of the wire messages and the nonces of the stages up to `k`, on
runs without a stop up to and with `w`. -/
theorem stateBefore_work30 (fit : Fit30 r pub wires work respond)
    (fit' : Fit30 r pub wires' work' respond') {k : ℕ}
    (agree : ∀ j ≤ k, wires j = wires' j ∧ work j = work' j ∧ respond j = respond' j) {w : ℕ}
    (stage : stageAt pub.ops.toList w = k)
    (ran : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (pub.ops.zipIdx.toList.take (w + 1)) (channelStart pub)).1 = .ok ())
    (ran' : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray
      (pub.ops.zipIdx.toList.take (w + 1)) (channelStart pub)).1 = .ok ()) :
    Alike (stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops
        (w + 1))
      (stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray pub.ops
        (w + 1)) :=
  stateBefore_local30 fit fit' agree
    (fun _ lt => stage ▸ stageAt_mono _ (Nat.le_of_lt_succ lt)) ran ran'

end NightstreamFPrime.Spec.Compression.Akita.Replay
