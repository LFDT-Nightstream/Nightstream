import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.Verifier
import ProtogaLattice.Implementation.Compression.Transcript.Key28Replay
import ProtogaLattice.Proofs.Security.StateHash.Lane

/-!
# Lifecycle boundary of the one-slot lane IVC: zero steps, the cap `L` and the state hash

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, items 1 and 5.
The Rust lifecycle is `crates/protogalattice/src/lifecycle/`: `state_hash`, `LaneIvc::step` and
`verify_lane_ivc`. `vectors/lane_ivc_lifecycle/` replays the definitions of this file against it.

* `LaneIVC.stateHashOfDigest`: `h = H(pp, i, z_0, z_i, d)` on the 4 elements `d` of an accumulator
  digest, under DR-018's domain, the parameter words and `StackIVC.statePattern`.
  `stateHash_eq_ofDigest`: `LaneIVC.stateHash` is `stateHashOfDigest` at the elements of
  `xof.digest` of the running instance.
* `LaneIVC.absent_accepts_iff`, `absent_rejects_steps`: with no proof the final verifier accepts
  exactly `n = 0` and `z_n = z_0`, and otherwise rejects with `steps`.
* `LaneIVC.verify_zero_some`, `zero_step_accepts_iff`: after `0` steps a proof is rejected with
  `steps`, so the verifier accepts exactly no proof and `z_n = z_0`.
* `LaneIVC.steps_le_cap_of_verify`, `step_cap_rejects`, `step_cap_reason`: the verifier accepts at
  most `L` steps; past `L` a proof whose output state is `h_n` is rejected by the fold's index
  check (`RejectReason.indexAtCap`).
* `LaneIVC.presentReject`, `presentReject_sound`: the rejection of a proof that needs no fold
  check, as a function of `L` and `n`, and the verifier's result where it is defined.
* `Kind14Verifier.zero_step_accepts_iff`, `Kind14Verifier.step_cap_rejects`: the same boundary for
  the kind-14 file verifier, through `Kind14Verifier.noFile` and `Kind14Verifier.accepts`.
* `stateHash_v1_eq`, `stateHash_v1_ofDigest`, `v1_step_cap_rejects`: at v1 the state hash is
  `LaneCost.UpdateInput.Fresh.hash` and `stateHashOfDigest` under `Params.v1.words` on states of
  4, and no run of more than 64 steps is accepted.
* `stateHash_key28_eq`, `stateHash_key28_ofDigest`: at rank 16 the state hash is
  `Lane.Key28Transcript.key28StateHash` and `stateHashOfDigest` under `Params.v2Key28.words`.
-/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC

section Boundary

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

namespace LaneIVC

/-- `h = H(pp, i, z_0, z_i, d)` on the elements `d` of an accumulator digest: DR-008's sponge under
DR-018's domain and the parameter words `params`, absorbing the key's 4 elements, `i`, `z_0`, `z_i`
and `d` in this order, squeezing `w` elements. -/
def stateHashOfDigest [NeZero q] (sponge : Duplex.Sponge q) (params : List ℕ) (zw w : ℕ)
    (key : Fin 4 → Fin q) (n : ℕ) (z0 zn : Fin zw → Fin q) (digest : List (Fin q)) :
    Fin w → Fin q :=
  fun j => (Duplex.hash sponge
    (Duplex.tag (q := q) StackIVC.ivcDomainLabel params (StackIVC.statePattern zw w))
    (List.ofFn key ++ [Fin.ofNat q n] ++ List.ofFn z0 ++ List.ofFn zn ++ digest) w).getD j.val 0

/-- The rejection of a present proof that needs no fold check: `steps` after `0` steps, the fold's
index check past `L`, and none from `1` to `L`. -/
def presentReject (L n : ℕ) : Option StackIVC.IVCReject :=
  if n = 0 then some StackIVC.IVCReject.steps
  else if L < n then some (StackIVC.IVCReject.step RejectReason.indexAtCap)
  else none

/-- `LaneIVC.stateHash` is `stateHashOfDigest` at the elements of the running instance's digest. -/
theorem stateHash_eq_ofDigest [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (h : HashInput X.types) :
    X.stateHash h =
      stateHashOfDigest X.sponge X.params X.zw X.dk.cs.w h.key h.iteration h.z0 h.current
        (Duplex.elemsOfBytes (X.xof.digest h.running)) :=
  rfl

/-- With no proof the final verifier accepts exactly `n = 0` and `z_n = z_0`. -/
theorem absent_accepts_iff [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (n : ℕ) (z0 zn : Fin X.zw → Fin q) :
    X.verify n z0 zn none = Except.ok () ↔ n = 0 ∧ zn = z0 :=
  X.verifyAccepts n z0 zn none

/-- With no proof, `n ≥ 1` or `z_n ≠ z_0` is rejected with `steps`. -/
theorem absent_rejects_steps [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (n : ℕ) (z0 zn : Fin X.zw → Fin q)
    (h : ¬(n = 0 ∧ zn = z0)) :
    X.verify n z0 zn none = Except.error StackIVC.IVCReject.steps := by
  simp only [verify, h, ↓reduceIte]

/-- After `0` steps a proof is rejected with `steps`. -/
theorem verify_zero_some [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (z0 zn : Fin X.zw → Fin q)
    (p : FinalProof X.types X.types.RunningWitness) :
    X.verify 0 z0 zn (some p) = Except.error StackIVC.IVCReject.steps := by
  unfold LaneIVC.verify
  exact ite_eq_left rfl

/-- After `0` steps the final verifier accepts exactly no proof and `z_n = z_0`. -/
theorem zero_step_accepts_iff [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (z0 zn : Fin X.zw → Fin q)
    (p : Option (FinalProof X.types X.types.RunningWitness)) :
    X.verify 0 z0 zn p = Except.ok () ↔ p = none ∧ zn = z0 := by
  cases p with
  | none =>
    exact ⟨fun h => ⟨rfl, ((X.absent_accepts_iff 0 z0 zn).mp h).2⟩,
      fun h => (X.absent_accepts_iff 0 z0 zn).mpr ⟨rfl, h.2⟩⟩
  | some p =>
    constructor
    · intro h
      rewrite [X.verify_zero_some z0 zn p] at h
      exact nomatch h
    · intro h
      exact nomatch h.1

/-- The final verifier accepts at most `L` steps. -/
theorem steps_le_cap_of_verify [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (n : ℕ) (z0 zn : Fin X.zw → Fin q)
    (p : Option (FinalProof X.types X.types.RunningWitness))
    (h : X.verify n z0 zn p = Except.ok ()) : n ≤ X.L := by
  cases p with
  | none =>
    exact Nat.le_trans (Nat.le_of_eq ((X.absent_accepts_iff n z0 zn).mp h).1) (Nat.zero_le _)
  | some p =>
    obtain ⟨-, -, _, -, hfin⟩ := (X.verifyAccepts n z0 zn (some p)).mp h
    exact hfin.1

/-- Past `L` steps the final verifier rejects every proof and no proof. -/
theorem step_cap_rejects [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (n : ℕ) (z0 zn : Fin X.zw → Fin q)
    (p : Option (FinalProof X.types X.types.RunningWitness)) (hL : X.L < n) :
    X.verify n z0 zn p ≠ Except.ok () :=
  fun h => Nat.lt_irrefl _ (Nat.lt_of_lt_of_le hL (X.steps_le_cap_of_verify n z0 zn p h))

/-- Past `L` steps a proof whose output state is `h_n` is rejected by the fold's index check. -/
theorem step_cap_reason [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (n : ℕ) (z0 zn : Fin X.zw → Fin q)
    (p : FinalProof X.types X.types.RunningWitness) (hL : X.L < n)
    (hh : (fun j => p.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
      X.stateHash ⟨X.ppElems, n, z0, zn, p.running⟩) :
    X.verify n z0 zn (some p) =
      Except.error (StackIVC.IVCReject.step RejectReason.indexAtCap) := by
  have hn : ¬n = 0 := by omega
  have hle : X.L ≤ n - 1 := by omega
  have hc : laneFsCheck X.xof X.dk.cs X.b X.L X.idx X.bits
      ⟨X.pp, n - 1, p.running, p.fresh.1, p.fresh.2⟩ (encodeStackProof p.proof) =
        Except.error RejectReason.indexAtCap :=
    (laneFsCheck_eq_error_iff X.xof X.dk.cs X.b X.L X.idx X.bits
      ⟨X.pp, n - 1, p.running, p.fresh.1, p.fresh.2⟩ (encodeStackProof p.proof)
      RejectReason.indexAtCap).mpr hle
  simp only [verify, hn, hh, ne_eq, not_true_eq_false, ↓reduceIte, hc]

/-- Where `presentReject` is defined it is the final verifier's result on a proof whose output
state is `h_n`. -/
theorem presentReject_sound [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (n : ℕ) (z0 zn : Fin X.zw → Fin q)
    (p : FinalProof X.types X.types.RunningWitness) (e : StackIVC.IVCReject)
    (h : presentReject X.L n = some e)
    (hh : (fun j => p.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
      X.stateHash ⟨X.ppElems, n, z0, zn, p.running⟩) :
    X.verify n z0 zn (some p) = Except.error e := by
  unfold presentReject at h
  by_cases hn : n = 0
  · rewrite [ite_eq_left hn] at h
    obtain rfl := Option.some.inj h
    subst hn
    exact X.verify_zero_some z0 zn p
  · rewrite [ite_eq_right hn] at h
    by_cases hL : X.L < n
    · rewrite [ite_eq_left hL] at h
      obtain rfl := Option.some.inj h
      exact X.step_cap_reason n z0 zn p hL hh
    · rewrite [ite_eq_right hL] at h
      exact nomatch h

end LaneIVC

namespace Kind14Verifier

/-- After `0` steps the kind-14 verifier accepts exactly no file and equal endpoints of the state's
width (`noFile`). -/
theorem zero_step_accepts_iff [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2 ^ 64) (live : Fin (2 ^ ℓ₁ + 1))
    (start finish : List (Fin q)) (file : Option (List UInt8)) :
    verify X hq live 0 start finish file = some () ↔
      file = none ∧ noFile X.zw 0 start finish = some () := by
  cases file with
  | none =>
    rewrite [verify_absent]
    exact ⟨fun h => ⟨rfl, h⟩, fun h => h.2⟩
  | some _ =>
    rewrite [verify_zero_present]
    exact ⟨(fun h => nomatch h), (fun h => nomatch h.1)⟩

/-- Past `L` steps the kind-14 verifier rejects every file and no file. -/
theorem step_cap_rejects [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2 ^ 64) (live : Fin (2 ^ ℓ₁ + 1))
    (n : UInt32) (start finish : List (Fin q)) (file : Option (List UInt8))
    (hL : X.L < n.toNat) :
    verify X hq live n start finish file ≠ some () := by
  intro h
  obtain ⟨z0, zn, _, -, -, -, ok⟩ := (accepts X hq live n start finish file).mp h
  exact Nat.lt_irrefl _ (Nat.lt_of_lt_of_le hL
    (X.steps_le_cap_of_verify n.toNat z0 zn _ ((X.verifyAccepts n.toNat z0 zn _).mpr ok)))

end Kind14Verifier

end Boundary

/-! ## At v1 -/

section V1

open Circuit

attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] ProtogaLattice.Exec.Duplex.hash ProtogaLattice.Exec.IVC.LaneIVC.pp
  ProtogaLattice.Exec.deriveKey ProtogaLattice.Exec.LaneLayoutC.encodeLaneC
  ProtogaLattice.Exec.Circuit.laneFprimeLayout ProtogaLattice.Exec.FqCCS.pubOf

local notation "Q" => Params.v1Modulus

/-- `LaneCost.UpdateInput.Fresh.hash` is `stateHashOfDigest` under v1's parameter words on states
of 4, at the elements of `LaneCost.VerifierCompact.hash`'s digest. -/
theorem freshHash_eq_ofDigest (pp : Fin 4 → Fin Q) (n : ℕ) (z0 zn : Fin 4 → Fin Q)
    (U : LaneCost.VerifierCompact.Acc) :
    LaneCost.UpdateInput.Fresh.hash pp n z0 zn U =
      LaneIVC.stateHashOfDigest (q := Q) Duplex.v1 Params.v1.words 4 4 pp n z0 zn
        (Duplex.elemsOfBytes (LaneCost.VerifierCompact.hash.digest U)) :=
  rfl

/-- At v1, for every seed, block and spans, the state hash is `stateHashOfDigest` under v1's
parameter words on states of 4. -/
theorem stateHash_v1_ofDigest {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4)
    (spans : List Span) (pp : Fin 4 → Fin Q) (n : ℕ) (z0 zn : Fin 4 → Fin Q)
    (U : LaneCost.VerifierCompact.Acc) :
    (v1LaneIVC h8 seed B spans).stateHash ⟨pp, n, z0, zn, U⟩ =
      LaneIVC.stateHashOfDigest (q := Q) Duplex.v1 Params.v1.words 4 4 pp n z0 zn
        (Duplex.elemsOfBytes ((v1LaneIVC h8 seed B spans).xof.digest U)) :=
  rfl

/-- At v1 no run of more than 64 steps is accepted. -/
theorem v1_step_cap_rejects {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4)
    (spans : List Span) (n : ℕ) (z0 zn : Fin 4 → Fin Q)
    (p : Option (FinalProof (v1LaneIVC h8 seed B spans).types
      (v1LaneIVC h8 seed B spans).types.RunningWitness))
    (hL : 64 < n) : (v1LaneIVC h8 seed B spans).verify n z0 zn p ≠ Except.ok () :=
  (v1LaneIVC h8 seed B spans).step_cap_rejects n z0 zn p hL

/-- At v1, for every seed, block and spans, the state hash is `LaneCost.UpdateInput.Fresh.hash`. -/
theorem stateHash_v1_eq {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4)
    (spans : List Span) (pp : Fin 4 → Fin Q) (n : ℕ) (z0 zn : Fin 4 → Fin Q)
    (U : LaneCost.VerifierCompact.Acc) :
    (v1LaneIVC h8 seed B spans).stateHash ⟨pp, n, z0, zn, U⟩ =
      LaneCost.UpdateInput.Fresh.hash pp n z0 zn U := by
  unfold LaneIVC.stateHash LaneIVC.stateTag LaneIVC.stateElems LaneCost.UpdateInput.Fresh.hash
  rfl

end V1

/-! ## At rank 16 -/

section Key28

open Circuit

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- At rank 16, for every seed, block and spans, the state hash is `key28StateHash`. -/
theorem stateHash_key28_eq {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4)
    (spans : List Span) (pp : Lane.Key28File.State) (n : ℕ) (z0 zn : Lane.Key28File.State)
    (U : Lane.Key28File.Running) :
    (v2Key28LaneIVC h8 seed B spans).stateHash ⟨pp, n, z0, zn, U⟩ =
      Lane.Key28Transcript.key28StateHash pp n z0 zn U :=
  (Lane.Key28Transcript.key28StateHash_eq h8 seed B spans pp n z0 zn U).symm

/-- At rank 16, for every seed, block and spans, the state hash is `stateHashOfDigest` under the
rank-16 parameter words on states of 4. -/
theorem stateHash_key28_ofDigest {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (B : Block Q 4) (spans : List Span) (pp : Lane.Key28File.State) (n : ℕ)
    (z0 zn : Lane.Key28File.State) (U : Lane.Key28File.Running) :
    (v2Key28LaneIVC h8 seed B spans).stateHash ⟨pp, n, z0, zn, U⟩ =
      LaneIVC.stateHashOfDigest (q := Q) Duplex.v1 Params.v2Key28.words 4 4 pp n z0 zn
        (Duplex.elemsOfBytes ((v2Key28LaneIVC h8 seed B spans).xof.digest U)) :=
  rfl

end Key28

end ProtogaLattice.Exec.IVC
