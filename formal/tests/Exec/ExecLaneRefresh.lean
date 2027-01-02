import ProtogaLattice.Implementation.Folding.Lane.Computation.RefreshStepSpec
import tests.Exec.ExecLane

/-!
# The executable refresh step on the lane cube

`Implementation/Folding/Lane/Computation/RefreshStep.lean` and its spec file. The `#guard` lines
are tests, not proofs. Over `q = 2^64 − 59` with `ℤ_q[X]/(X^4 + 1)`, two elements and `boolCCS 3`,
they refresh the accumulator of `ExecLane`'s two honest light steps at the radix `3` with `K = 4`
children and `b = 2`:

* the honest proof is accepted, and the verifier's output with the folded witness passes the final
  check at `(K + 1) T = 40` and fails it with `e` changed;
* a changed byte of a child's commitment is rejected as `recombination`, a changed byte of the
  values as `finalCheck`, and a changed coefficient of a claim makes the output fail the final
  check;
* a proof whose prover drew its challenges for another `pp` is rejected, and the output
  recomputed with one coordinate of `c` changed fails the final check;
* the light verifier rejects the refresh proof and the refresh verifier rejects a light proof,
  each for its length, and the two sponge tags differ.
-/

namespace ProtogaLattice.Tests.ExecLaneRefresh

open ProtogaLattice.Exec ProtogaLattice.Tests.ExecLane
open Export (q)
open Export.Fs (nr kap)

local instance : Fact q.Prime := ⟨Params.v1_prime⟩

local instance : Fact (NonSquare q nr) := ⟨nonSquare_v1⟩

/-- The toy parameter words of `ExecLane`'s hashes. -/
def words : List Nat :=
  { Params.v1 with N := 4, κ := kap, m := 2 ^ 1, n := 3 * 2 }.words

/-- DR-008's hashes for the refresh step at `ExecLane`'s sizes with `K = 4` children. -/
def rxof : LaneHash q nr 4 kap 2 1 3 3 1 :=
  laneRefreshHash Duplex.v1 words 4 kap 2 1 (mergedKh 2 cs.degree) 3 3 1 0 4

def pp : List UInt8 :=
  Duplex.bytesOfElems ([1, 2, 3, 4] : List (Fin q))

/-- The honest refresh of the accumulator after `ExecLane`'s two light steps, on the bits of
`99`. -/
def step (pp : List UInt8) :=
  laneRefreshHonestStep rxof cs 3 4 2 lay idx2 bits5 keyA pp run.2 (input 99).1 (input 99).2

def check (st : LaneStatement q nr 4 kap 2 1 3 3 1 cs.w) (bs : List UInt8) :=
  laneRefreshFsCheck rxof cs 3 4 2 64 idx2 bits5 st bs

def rejects (st : LaneStatement q nr 4 kap 2 1 3 3 1 cs.w) (reason : LaneRefreshReject)
    (bs : List UInt8) : Bool :=
  match check st bs with
  | .error e => e == reason
  | .ok _ => false

/-- The honest proof is accepted with the next fold index, and the verifier's output with the
folded witness passes the final check at `(K + 1) T = 40` and fails it with `e` plus one. -/
def accepted : Bool :=
  let (stmt, bs, next) := step pp
  match check stmt bs with
  | .ok (acc, index) =>
    index == 3 && laneDecide lay idx2 bits5 cs keyA (5 * 8) acc next.w &&
      laneDecide lay idx2 bits5 cs keyA (5 * 8) next.acc next.w &&
      !laneDecide lay idx2 bits5 cs keyA (5 * 8) { acc with e := acc.e + 1 } next.w
  | .error _ => false

/-- The proof has `laneRefreshProofLen` bytes; byte `0` of a child's commitment plus one is
rejected as `recombination`; and every `stride`-th byte of the values plus one is rejected as
`finalCheck`. The values start after the `4 κ` ring elements of the children's commitments and the
`3` rounds of `4` elements of `E`. -/
def tamperedBytes (stride : ℕ) : Bool :=
  let (stmt, bs, _) := step pp
  bs.length == laneRefreshProofLen 4 kap 2 1 (mergedKh 2 cs.degree) (3 + 2) 1 4 &&
    rejects stmt .recombination (bump bs 0) &&
    (List.range (5 * 5 * 16 / stride)).all fun i =>
      rejects stmt .finalCheck (bump bs (4 * kap * 32 + 192 + stride * i))

/-- The front end reads a claim's constant terms only: with coefficient `1` of the fresh claim
plus one the verifier still answers, and its output fails the final check on the folded
witness. The claims follow the `5 · 5` values. -/
def tamperedClaim : Bool :=
  let (stmt, bs, next) := step pp
  match check stmt (bump bs (4 * kap * 32 + 192 + 5 * 5 * 16 + 8)) with
  | .ok (acc, _) => !laneDecide lay idx2 bits5 cs keyA (5 * 8) acc next.w
  | .error _ => false

/-- A proof whose prover drew every challenge for another `pp` is rejected. -/
def otherTranscript : Bool :=
  rejects (step pp).1 .finalCheck (step (pp ++ pp)).2.1

/-- The output recomputed with coordinate `0` of `c` plus one fails the final check. -/
def tamperedChallenge : Bool :=
  let (stmt, bs, next) := step pp
  match decodeLaneRefreshProof (r := nr) 4 kap 2 1 (mergedKh 2 cs.degree) (3 + 2) 1 4 bs with
  | some π =>
    let ch := laneRefreshChallenges rxof stmt π
    let bad := { ch with c := fun i => if i.val = 0 then ch.c i + 1 else ch.c i }
    laneDecide lay idx2 bits5 cs keyA (5 * 8) (laneRefreshOut idx2 bits5 stmt ch π) next.w &&
      !laneDecide lay idx2 bits5 cs keyA (5 * 8) (laneRefreshOut idx2 bits5 stmt bad π) next.w
  | none => false

/-- The light verifier rejects the refresh proof, and the refresh verifier rejects each light
proof for its length. -/
def crossKind : Bool :=
  let (stmt, bs, _) := step pp
  (laneFsVerify xof cs 2 64 idx2 bits5 stmt bs).isNone && run.1.all fun p => rejects stmt .length p.2

#guard cs.satC (assign 99)
#guard laneDecide lay idx2 bits5 cs keyA (2 * 8) run.2.acc run.2.w
#guard accepted
#guard tamperedBytes 97
#guard tamperedClaim
#guard otherTranscript
#guard tamperedChallenge
#guard crossKind
#guard (Duplex.tag refreshDomainLabel words
    (laneRefreshStepPattern 4 kap 2 1 (mergedKh 2 cs.degree) (3 + 2) 3 1 0 4) : Fin q × Fin q) !=
  Duplex.tag domainLabel words
    (stackStepPattern 4 kap 2 1 (mergedKh 2 cs.degree) (mergedKh 2 cs.degree) (3 + 2) 3 1 0)

end ProtogaLattice.Tests.ExecLaneRefresh
