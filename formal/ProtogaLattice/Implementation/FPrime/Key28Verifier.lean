import ProtogaLattice.Proofs.FPrime.V2Key28

/-! # Rank-16 step encoding and verification -/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Math ProtogaLattice.Exec.IVC ProtogaLattice.Relations
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

def q15Passes (T : ℕ) (xs : Fin 5 → Fin Q) : Bool :=
  let c : RqC Q 64 := challengeOfDraw xs
  (List.finRange 32).all fun k =>
    decide (eval32SqQ15 (fun i => centre (c.coeff i)) k ≤ (q15ThresholdSq T : ℤ))

namespace Key28

abbrev Shape (κ m ℓz : ℕ) := LaneIVC Q 2 64 64 κ 6 m ℓz 4 3 1
abbrev Statement {κ m ℓz : ℕ} (X : Shape κ m ℓz) :=
  LaneStatement Q 2 64 κ 6 m 4 3 1 X.dk.cs.w

def profile (m : ℕ) := { Params.v2Key28 with m := 2 ^ m, ℓn := m }

def pass (bs : List UInt8) (n : Fin Q) : Bool :=
  decide (n.val < 256) && q15Passes 27 (boundedNonceDraw bs n)

def passes (offset : ℕ) (outs : List (List (Fin Q))) (a : Advice) : Bool :=
  (List.finRange 4).all fun i => pass (drawBytes (outs.getD (offset + i.val) [])) (a i 0)

def replay (m : ℕ) (a : Advice) (outs : List (List (Fin Q))) :
    StackChallenges Q 2 64 6 (6 + m) 3 :=
  let c := fun i : Fin 4 =>
    challengeOfDraw (N := 64) (boundedNonceDraw (drawBytes (outs.getD (4 + (6 + m) + i.val) [])) (a i 0))
  { stackChallengesOf (N := 64) 6 (6 + m) 3 outs with σ := c 0, δ := c 1, αF := c 2, c := c 3 }

variable {κ m ℓz : ℕ} (X : Shape κ m ℓz)

def encode (π : X.types.Proof) (a : Advice) : List UInt8 :=
  encodeStackProof π ++ (RqC.ofFn fun i => a i 0).encode

def decode (bs : List UInt8) : Option (X.types.Proof × Advice) :=
  let kh := mergedKh X.b X.dk.cs.degree
  (decodePair (stackProofLen 64 6 m kh kh 6 1) (decodeStackProof 64 6 m kh kh 6 1)
    (RqC.decode (q := Q) (N := 4)) bs).map fun p => (p.1, fun i _ => p.2.coeff i)

def ValidProfile : Prop :=
  κ = 16 ∧ X.params = (profile m).words ∧ X.b = 4 ∧ X.L = 64 ∧ X.dk.cs.degree = 7

instance : Decidable (ValidProfile X) := by unfold ValidProfile; infer_instance

def check (x : Statement X) (π : X.types.Proof) (a : Advice) : Option X.types.Running :=
  let outs := SamplerContract.requestsWith X a x π
  let ch := replay m a outs
  if passes (4 + (6 + m)) outs a ∧ x.index < X.L ∧ laneHolds X.idx X.bits X.b X.dk.cs
    x.state x.acc ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0 = true then
    some (laneOut X.idx X.bits x ch π)
  else none

end Key28

open Key28

variable {κ m ℓz : ℕ} (X : Shape κ m ℓz) (x : Statement X)

def v2Key28FsCheck (bs : List UInt8) : Option X.types.Running :=
  if ValidProfile X then (decode X bs).bind fun p => check X x p.1 p.2 else none

def v2Key28FsVerify (bs : List UInt8) := v2Key28FsCheck X x bs

namespace Key28

set_option maxRecDepth 20000
set_option maxHeartbeats 1200000
variable {n : ℕ} (Y : Key28Shape n)

def priorStatement (i : Protocols.IVC.Input Y.types) : Statement Y :=
  ⟨Duplex.bytesOfElems (List.ofFn i.key), i.iteration - 1, i.running, i.fresh.1, i.fresh.2⟩

def inputStatement (i : Protocols.IVC.Input Y.types) : Statement Y :=
  { priorStatement Y i with index := (Fin.ofNat Q i.iteration - 1).val }

def ValidAdvice (i : Protocols.IVC.Input Y.types) (a : Advice) :=
  v2SamplerT27B8.HonestRequests 28 (SamplerContract.requestsWith Y a (inputStatement Y i) i.proof) a

end Key28
end ProtogaLattice.Exec.Circuit
