import ProtogaLattice
import ProtogaLattice.Proofs.IVC.LifecycleBoundary
import tests.Meta.AxiomAudit

/-!
# The one-slot lane IVC's lifecycle boundary: zero steps, the cap `L = 64` and the state hash

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, items 1 and 5.
`Proofs.IVC.LifecycleBoundary` proves the boundary of DR-018's final verifier (`LaneIVC.verify`)
and of the kind-14 file verifier (`Kind14Verifier.verify`) that Rust's
`crates/protogalattice/src/lifecycle/` implements, and `vectors/lane_ivc_lifecycle/` replays it.

* `LaneIvcLifecycleBoundary`, for every one-slot lane IVC: after `0` steps the verifier accepts
  exactly no proof and `z_n = z_0`; with no proof it otherwise rejects with `steps`; a proof after
  `0` steps is rejected with `steps`; past `L` steps nothing is accepted, and a proof whose output
  state is `h_n` is rejected by the fold's index check; `LaneIVC.presentReject` is the verifier's
  result where it is defined; the kind-14 verifier has the same zero-step and cap boundary; and
  the state hash is `LaneIVC.stateHashOfDigest` at the elements of the running instance's digest.
  At v1, for every seed, block and spans: `L = 64`, no run of more than 64 steps is accepted, and
  the state hash is `LaneCost.UpdateInput.Fresh.hash` and `stateHashOfDigest` under v1's parameter
  words. At rank 16: `L = 64`, and the state hash is `Lane.Key28Transcript.key28StateHash` and
  `stateHashOfDigest` under the rank-16 parameter words.

The `#guard`s evaluate the executable definitions: `presentReject` at `n = 0, 1, 64, 65`,
`Kind14Verifier.noFile` on the zero-step cases, the reference chain's first step, and
`stateHashOfDigest` on `vectors/ivc/ivc_v1.json`'s run at `n = 0, 1, 64, 65`, with one word of
`pp`, `n`, `z_0`, `z_n` and the accumulator digest changed in turn. The digest of `U_64` is read
from Rust's pinned final proof (`vectors/ivc/ivc_v1.json`, `final_sha256`).
-/

namespace ProtogaLattice.Tests.ExecLaneIvcLifecycle

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

/-- The lifecycle boundary of the one-slot lane IVC: zero steps, the cap and the state hash, for
every IVC, at v1 and at rank 16. -/
def LaneIvcLifecycleBoundary : Prop :=
  (∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
      (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (n : ℕ) (z0 zn : Fin X.zw → Fin q),
    (∀ p : Option (FinalProof X.types X.types.RunningWitness),
      X.verify 0 z0 zn p = Except.ok () ↔ p = none ∧ zn = z0) ∧
    (¬(n = 0 ∧ zn = z0) → X.verify n z0 zn none = Except.error StackIVC.IVCReject.steps) ∧
    (∀ p : FinalProof X.types X.types.RunningWitness,
      X.verify 0 z0 zn (some p) = Except.error StackIVC.IVCReject.steps) ∧
    (X.L < n → ∀ p : Option (FinalProof X.types X.types.RunningWitness),
      X.verify n z0 zn p ≠ Except.ok ()) ∧
    (X.L < n → ∀ p : FinalProof X.types X.types.RunningWitness,
      (fun j => p.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
        X.stateHash ⟨X.ppElems, n, z0, zn, p.running⟩ →
      X.verify n z0 zn (some p) =
        Except.error (StackIVC.IVCReject.step RejectReason.indexAtCap)) ∧
    (∀ (e : StackIVC.IVCReject) (p : FinalProof X.types X.types.RunningWitness),
      LaneIVC.presentReject X.L n = some e →
      (fun j => p.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
        X.stateHash ⟨X.ppElems, n, z0, zn, p.running⟩ →
      X.verify n z0 zn (some p) = Except.error e) ∧
    (∀ (hq : q ≤ 2 ^ 64) (live : Fin (2 ^ ℓ₁ + 1)) (k : UInt32) (start finish : List (Fin q))
        (file : Option (List UInt8)),
      (Kind14Verifier.verify X hq live 0 start finish file = some () ↔
        file = none ∧ Kind14Verifier.noFile X.zw 0 start finish = some ()) ∧
      (X.L < k.toNat → Kind14Verifier.verify X hq live k start finish file ≠ some ())) ∧
    ∀ h : HashInput X.types,
      X.stateHash h =
        LaneIVC.stateHashOfDigest X.sponge X.params X.zw X.dk.cs.w h.key h.iteration h.z0
          h.current (Duplex.elemsOfBytes (X.xof.digest h.running))) ∧
  (∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
      (pp : Fin 4 → Fin Q) (n : ℕ) (z0 zn : Fin 4 → Fin Q),
    (v1LaneIVC h8 seed B spans).L = 64 ∧
    (64 < n → ∀ p : Option (FinalProof (v1LaneIVC h8 seed B spans).types
        (v1LaneIVC h8 seed B spans).types.RunningWitness),
      (v1LaneIVC h8 seed B spans).verify n z0 zn p ≠ Except.ok ()) ∧
    ∀ U : LaneCost.VerifierCompact.Acc,
      (v1LaneIVC h8 seed B spans).stateHash ⟨pp, n, z0, zn, U⟩ =
        LaneCost.UpdateInput.Fresh.hash pp n z0 zn U ∧
      (v1LaneIVC h8 seed B spans).stateHash ⟨pp, n, z0, zn, U⟩ =
        LaneIVC.stateHashOfDigest (q := Q) Duplex.v1 Params.v1.words 4 4 pp n z0 zn
          (Duplex.elemsOfBytes ((v1LaneIVC h8 seed B spans).xof.digest U))) ∧
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
      (pp : Lane.Key28File.State) (n : ℕ) (z0 zn : Lane.Key28File.State)
      (U : Lane.Key28File.Running),
    (v2Key28LaneIVC h8 seed B spans).L = 64 ∧
    (v2Key28LaneIVC h8 seed B spans).stateHash ⟨pp, n, z0, zn, U⟩ =
      Lane.Key28Transcript.key28StateHash pp n z0 zn U ∧
    (v2Key28LaneIVC h8 seed B spans).stateHash ⟨pp, n, z0, zn, U⟩ =
      LaneIVC.stateHashOfDigest (q := Q) Duplex.v1 Params.v2Key28.words 4 4 pp n z0 zn
        (Duplex.elemsOfBytes ((v2Key28LaneIVC h8 seed B spans).xof.digest U))

theorem laneIvcLifecycleBoundary : LaneIvcLifecycleBoundary :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ X n z0 zn =>
      ⟨fun p => X.zero_step_accepts_iff z0 zn p,
        fun h => X.absent_rejects_steps n z0 zn h,
        fun p => X.verify_zero_some z0 zn p,
        fun hL p => X.step_cap_rejects n z0 zn p hL,
        fun hL p hh => X.step_cap_reason n z0 zn p hL hh,
        fun e p h hh => X.presentReject_sound n z0 zn p e h hh,
        fun hq live k start finish file =>
          ⟨Kind14Verifier.zero_step_accepts_iff X hq live start finish file,
            fun hL => Kind14Verifier.step_cap_rejects X hq live k start finish file hL⟩,
        fun h => X.stateHash_eq_ofDigest h⟩,
    fun _ h8 seed B spans pp n z0 zn =>
      ⟨rfl, fun hL p => v1_step_cap_rejects h8 seed B spans n z0 zn p hL,
        fun U => ⟨stateHash_v1_eq h8 seed B spans pp n z0 zn U,
          stateHash_v1_ofDigest h8 seed B spans pp n z0 zn U⟩⟩,
    fun _ h8 seed B spans pp n z0 zn U =>
      ⟨rfl, stateHash_key28_eq h8 seed B spans pp n z0 zn U,
        stateHash_key28_ofDigest h8 seed B spans pp n z0 zn U⟩⟩

/-! ## The executable boundary -/

#guard LaneIVC.presentReject 64 0 == some StackIVC.IVCReject.steps
#guard LaneIVC.presentReject 64 1 == none
#guard LaneIVC.presentReject 64 64 == none
#guard LaneIVC.presentReject 64 65 == some (StackIVC.IVCReject.step RejectReason.indexAtCap)

/-- Four field elements from their values. -/
def fourWords (xs : List ℕ) : Fin 4 → Fin Q :=
  fun j => Fin.ofNat Q (xs.getD j.val 0)

/-- A function's values. -/
def values (f : Fin 4 → Fin Q) : List ℕ :=
  (List.ofFn f).map Fin.val

/-- `vectors/ivc/ivc_v1.json`'s `states[0]`. -/
def chain0 : List ℕ :=
  [3935774486848180498, 17937708578470471451, 12082950346204438460, 656024077693436708]

/-- `states[1]`. -/
def chain1 : List ℕ :=
  [2695627987635927761, 3973659890183979577, 11542275695545263440, 9214148760637692284]

/-- `states[64]`. -/
def chain64 : List ℕ :=
  [12830157463556807507, 15853546021334753458, 7672607357331375026, 13084372612023019952]

/-- `pgl/pp` of `vectors/lane_package/fprime_v1.json`'s key, as 4 elements. -/
def ppWords : List ℕ :=
  [1518094909159402805, 18380811130202392833, 8346863923312010164, 7375198031525594569]

/-- The elements of `u_⊥`'s digest at v1 (`vectors/lane_package/fprime_v1.json`, `golden.u0`). -/
def digest0 : List ℕ :=
  [144828763061422956, 10137378355182561592, 16822351215539679787, 5248752433004722153]

/-- The elements of `U_64`'s digest in Rust's pinned final proof of `vectors/ivc/ivc_v1.json`. -/
def digest64 : List ℕ :=
  [3051494671929591386, 171790877061959937, 11312605857691291418, 5990353251232221134]

/-- `stateHashOfDigest` at v1 on values. -/
def v1StateHashGuard (key : List ℕ) (n : ℕ) (start current digest : List ℕ) : List ℕ :=
  values (LaneIVC.stateHashOfDigest (q := Q) Duplex.v1 Params.v1.words 4 4 (fourWords key) n
    (fourWords start) (fourWords current) (digest.map (Fin.ofNat Q)))

/-- The list with `1` added to its entry `i`. -/
def bump (xs : List ℕ) (i : ℕ) : List ℕ :=
  xs.set i (xs.getD i 0 + 1)

/-- A list of field elements for `Kind14Verifier.noFile`. -/
def endpoint (xs : List ℕ) : List (Fin Q) :=
  xs.map (Fin.ofNat Q)

#guard Kind14Verifier.noFile 4 0 (endpoint chain0) (endpoint chain0) == some ()
#guard Kind14Verifier.noFile 4 0 (endpoint chain0) (endpoint chain1) == none
#guard Kind14Verifier.noFile 4 1 (endpoint chain0) (endpoint chain0) == none
#guard Kind14Verifier.noFile 4 0 (endpoint (chain0.take 3)) (endpoint (chain0.take 3)) == none

#guard values (chainF (fourWords chain0)) == chain1

#guard v1StateHashGuard ppWords 0 chain0 chain0 digest0 ==
  [5024335546331753405, 2565845888502041233, 16050295482684400828, 4943458254648826466]
#guard v1StateHashGuard ppWords 1 chain0 chain1 digest0 ==
  [5895204418671441960, 17985527058785234464, 13979710102202137071, 9704718914040999907]
#guard v1StateHashGuard ppWords 64 chain0 chain64 digest64 ==
  [12604797472133647709, 18437565469897250137, 7433502761562034822, 1553214544057418430]
#guard v1StateHashGuard ppWords 65 chain0 chain64 digest64 ==
  [3592163664107051103, 7967446631508679218, 15008973390600841098, 17891349595537847639]

/-- The state hash after 64 steps of the run. -/
def hash64 : List ℕ :=
  v1StateHashGuard ppWords 64 chain0 chain64 digest64

#guard v1StateHashGuard (bump ppWords 0) 64 chain0 chain64 digest64 != hash64
#guard v1StateHashGuard (bump ppWords 3) 64 chain0 chain64 digest64 != hash64
#guard v1StateHashGuard ppWords 63 chain0 chain64 digest64 != hash64
#guard v1StateHashGuard ppWords 64 (bump chain0 0) chain64 digest64 != hash64
#guard v1StateHashGuard ppWords 64 (bump chain0 3) chain64 digest64 != hash64
#guard v1StateHashGuard ppWords 64 chain0 (bump chain64 0) digest64 != hash64
#guard v1StateHashGuard ppWords 64 chain0 (bump chain64 3) digest64 != hash64
#guard v1StateHashGuard ppWords 64 chain0 chain64 (bump digest64 0) != hash64
#guard v1StateHashGuard ppWords 64 chain0 chain64 (bump digest64 3) != hash64
#guard hash64 !=
  values (LaneIVC.stateHashOfDigest (q := Q) Duplex.v1 Params.v2Key28.words 4 4
    (fourWords ppWords) 64 (fourWords chain0) (fourWords chain64) (digest64.map (Fin.ofNat Q)))

#audit_axioms ProtogaLattice.Tests.ExecLaneIvcLifecycle.laneIvcLifecycleBoundary
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.stateHash_eq_ofDigest
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.absent_accepts_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.absent_rejects_steps
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.verify_zero_some
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.zero_step_accepts_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.steps_le_cap_of_verify
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.step_cap_rejects
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.step_cap_reason
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.presentReject_sound
#audit_axioms ProtogaLattice.Exec.IVC.Kind14Verifier.zero_step_accepts_iff
#audit_axioms ProtogaLattice.Exec.IVC.Kind14Verifier.step_cap_rejects
#audit_axioms ProtogaLattice.Exec.IVC.freshHash_eq_ofDigest
#audit_axioms ProtogaLattice.Exec.IVC.stateHash_v1_ofDigest
#audit_axioms ProtogaLattice.Exec.IVC.v1_step_cap_rejects
#audit_axioms ProtogaLattice.Exec.IVC.stateHash_v1_eq
#audit_axioms ProtogaLattice.Exec.IVC.stateHash_key28_eq
#audit_axioms ProtogaLattice.Exec.IVC.stateHash_key28_ofDigest

end ProtogaLattice.Tests.ExecLaneIvcLifecycle
