import ProtogaLattice.Implementation.FPrime.Key28Verifier
import ProtogaLattice.Implementation.Folding.Lane.Computation.StepSpec
import ProtogaLattice.Implementation.Folding.Lane.Computation.Decide
import ProtogaLattice.Spec.Parameters.Ring

/-! # Rank-16 prover and nonce search -/

namespace ProtogaLattice.Exec.IVC.Key28

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Relations Circuit Circuit.Key28
open scoped Matrix
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 20000
set_option maxHeartbeats 1000000

def nonce (bs : List UInt8) : Fin Q :=
  (((List.range 256).map (Fin.ofNat Q)).find? (pass bs)).getD 0

def adviceOf (ns : Vector (Fin Q) 4) : Advice := fun i _ => ns.get i

def chooseNoncesWith (offset : ℕ) (requests : Advice → List (List (Fin Q)))
    (select : Fin 4 → List UInt8 → Fin Q) : Vector (Fin Q) 4 :=
  (List.finRange 4).foldl (fun ns (i : Fin 4) =>
    let seed := drawBytes ((requests (adviceOf ns)).getD (offset + i.val) [])
    ns.set i.val (select i seed)) (Vector.replicate 4 0)

section
variable {m n : ℕ} (X : Circuit.Key28.Shape 16 m n)

def chooseNonces (x : Statement X) (π : X.types.Proof) : Vector (Fin Q) 4 :=
  chooseNoncesWith (4 + (6 + m)) (fun a => SamplerContract.requestsWith X a x π) (fun _ => nonce)

def stepTag : Fin Q × Fin Q :=
  let kh := mergedKh X.b X.dk.cs.degree
  Duplex.tag domainLabel X.params (boundedStackStepPattern 1 64 16 6 m kh kh 6 3 1 X.dk.cs.w)

def stepHash : LaneHash Q 2 64 16 6 m 4 3 1 where
  σ := Duplex.State Q × List (Fin Q)
  start := (Duplex.init (stepTag X), [])
  feed := Duplex.step Duplex.v1
  read st len := (Duplex.bytesOfElems st.2).take len
  digest a := Duplex.bytesOfElems (laneAccDigest 2 X.params a)

def proof (x : Statement X) (W w : X.types.RunningWitness) : X.types.Proof :=
  laneFsProof (stepHash X) X.b X.dk.cs.degree X.idx X.bits x
    (laneHonestClaimsCBase 7 X.b X.lay X.idx X.bits X.dk.cs x.state x.acc W w)

def challenges (x : Statement X) (π : X.types.Proof) (a : Advice) :=
  replay m a (SamplerContract.requestsWith X a x π)

end

open ProtogaLattice.Protocols.IVC

variable {n : ℕ}
section
variable (X : Key28Shape n)

def types : Types := { X.types with Proof := X.types.Proof × Circuit.Key28.Advice }

noncomputable def scheme : Scheme (types X) where
  key := X.ppElems
  verify k i U u π := v2Key28FsVerify X
    ⟨Duplex.bytesOfElems (List.ofFn k), i, U, u.1, u.2⟩ (Circuit.Key28.encode X π.1 π.2)
  default := laneInitAcc
  step := X.F
  valid := X.valid
  hash h := X.stateHash ⟨h.key, h.iteration, h.z0, h.current, h.running⟩
  out := X.scheme.out
  decEq := Classical.decEq _
end

section
local notation "A" => Circuit.Key28.Advice
variable {m : ℕ} (X : Circuit.Key28.Shape 16 m n)

abbrev Writer := A → Input X.types → Output X.types → Fin (2 ^ n) → Fin Q

structure Frame where
  prior : X.types.Running
  u : X.types.Fresh
  π : X.types.Proof
  a : A
  acc : X.types.Running
  W : X.types.RunningWitness

variable (z0 : X.types.State)

def input (i : ℕ) (z : X.types.State) (f : Frame X) (ω : X.types.Witness) : Input X.types :=
  ⟨X.ppElems, i, z0, z, f.prior, f.u, ω, f.π⟩

def output (i : ℕ) (z : X.types.State) (f : Frame X) (ω : X.types.Witness) : Output X.types :=
  ⟨X.F z ω, f.acc, X.stateHash ⟨X.ppElems, i + 1, z0, X.F z ω, f.acc⟩⟩

def statement (i : ℕ) (U : X.types.Running) (u : X.types.Fresh) : Circuit.Key28.Statement X :=
  ⟨Duplex.bytesOfElems (List.ofFn X.ppElems), i, U, u.1, u.2⟩

def start : Frame X :=
  let x := statement X (Q - 1) laneInitAcc (0, 0)
  ⟨laneInitAcc, (0, 0), X.zeroProof, adviceOf (chooseNonces X x X.zeroProof), laneInitAcc, 0⟩

def fold (i : ℕ) (U : X.types.Running) (W : X.types.RunningWitness)
    (u : X.types.Fresh) (w : X.types.FreshWitness) : Frame X :=
  let x := statement X i U u
  let π := proof X x W w
  let a := adviceOf (chooseNonces X x π)
  let ch := challenges X x π a
  ⟨U, u, π, a, laneOut X.idx X.bits x ch π, W + ch.c • w⟩

variable (write : Writer X)

def advance (i : ℕ) (z : X.types.State) (f : Frame X) (ω : X.types.Witness) : Frame X :=
  let assignment := write f.a (input X z0 i z f ω) (output X z0 i z f ω)
  let w := X.lay.encodeLaneCBase 7 assignment
  fold X i f.acc f.W (X.key *ᵥ w, X.dk.cs.pubOf assignment) w

def framePasses (index : ℕ) (f : Frame X) : Bool :=
  let x := statement X index f.prior f.u
  Circuit.Key28.passes (4 + (6 + m)) (SamplerContract.requestsWith X f.a x f.π) f.a

def foldsFound : List X.types.Witness → ℕ → X.types.State → Frame X → Bool
  | [], _, _, _ => true
  | ω :: ws, i, z, f =>
    let next := advance X z0 write i z f ω
    framePasses X i next && foldsFound ws (i + 1) (X.F z ω) next

def NoncesFound (ws : List X.types.Witness) : Bool :=
  let base := start X
  framePasses X (Q - 1) base && foldsFound X z0 write ws 0 z0 base

end

variable (X : Key28Shape n)
local notation "A" => Circuit.Key28.Advice
variable (z0 : X.types.State) (write : Writer X)

def run : List X.types.Witness → ℕ → X.types.State → Frame X → Frame X
  | [], _, _, f => f
  | ω :: ws, i, z, f => run ws (i+1) (X.F z ω) (advance X z0 write i z f ω)

def finalCheck (i : ℕ) (U : X.types.Running) (W : X.types.RunningWitness) : Prop :=
  i ≤ 64 ∧ laneDecideBase 7 X.lay X.idx X.bits X.dk.cs X.key (i * 384) U W = true

def prove (z : X.types.State) (ws : List X.types.Witness) :
    Option (FinalProof (types X) X.types.RunningWitness) :=
  if ws.length = 0 then none else
    let f := run X z write ws 0 z (start X)
    some ⟨f.prior, f.u, (f.π, f.a), f.W⟩

end ProtogaLattice.Exec.IVC.Key28
