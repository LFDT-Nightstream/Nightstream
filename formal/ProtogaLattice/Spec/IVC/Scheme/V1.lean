import ProtogaLattice.Spec.IVC.Scheme.Construction2
import ProtogaLattice.Implementation.Circuits.Assembly.Block
import ProtogaLattice.Implementation.IVC.Verifier.Key.DeciderKey
import ProtogaLattice.Spec.IVC.Scheme.StackV1
import ProtogaLattice.Implementation.Folding.Lane.Computation.Run
import ProtogaLattice.Implementation.Folding.Lane.Computation.StepSpec

/-!
# DR-018's IVC over the step on the lane cube in one slot

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4, and
`paper/decisions/DR-018-recursive-verifier.md`, items 1, 5 and 6, as DR-027's `Spec.IVC.Scheme.StackV1`.
HyperNova's Construction 2 (`IVC/Scheme/`) over the step on the lane cube (`Implementation.Folding.Lane.Computation.Step`), for
at most `L` steps, in one slot: the running instance is the accumulator in generator form, and a
run of `n` steps takes `n` folds, the last in the final proof. At v1 `L = 64`.

* `LaneIVC`: the sponge and parameter words, `F'`'s decider key on a CCS of `2^{ℓ₀+ℓ₁}` rows and
  `2^{ℓz}` columns, the lane layout `lay` of those columns on `2^{ℓ₁}` ring elements and its words
  `layWords` in `pp`, the digit base
  `b`, the cap `L`, the challenge set's `T`, the coefficient slots `idx`, the readings' points
  `bits`, and the application as a block of rows on states of `zw` field elements.
* `key`: DR-011's commitment key of `2^{ℓ₁}` ring elements from the key's seed. `pp`: DR-011's
  `pgl/pp` of the seed, `κ`, the key's `2^{ℓ₁}` elements, the CCS and the layout's words. `xof`: DR-008's hashes of the
  step on the lane cube on `F'`'s CCS (`laneHash`), every round of `max(2b, deg + 1)` elements.
* `stateHash`: `h_i = H(pp, i, z_0, z_i, acc/digest(U_i))`, as DR-027's on the lane accumulator's
  digest.
* `scheme`: Construction 2's scheme. `NIFS.V` is `laneFsVerify` on `(pp, k, U, cm, x)` with the fold
  index `k`. `u_⊥` is `laneInitAcc`, and a fresh instance `u = (cm, x)` carries its public state.
* `Layout`: how `F'`'s assignment reads as its input and output, from its private columns alone,
  and how an input and output are written as one.
* `relations`: the running relation after `k` folds is `laneDecide` at the bound `γ k`; fresh
  instances open their commitment with norm at most `βf`, and their witness's decoding with its
  public columns set to the instance's state (`pubZC`) satisfies `F'`; a fresh witness reads
  through its decoding; breaks are Module-SIS solutions at `β`.
* `finalCheck`, `verify`, `prove`: the final check after `n` folds, the executable final verifier
  and the honest prover from `laneHonestStep` and the layout's `write`.
* `FPrimeSound`, `FPrimeComplete`, `VerifyAccepts`, `Complete`, `NonVacuous`: the properties that
  the targets ask of the scheme. `FPrimeComplete` asks that the lane layout encodes `F'`'s
  assignments: every private column decodes from its lanes, a column of no lane holding `0`
  (`LaneEncodes`).

Proved here, for every oracle: `NIFS.V` accepts exactly when `laneFsVerify` does, with the next
fold index `k + 1` (`scheme_verify_eq_some_iff`), and exactly when the check holds at the
challenges derived from the proof (`scheme_verify_eq_some_iff_holds`); the base case
(`transition_base`); the honest fold's proof is the honest prover's (`fold_eq`); and the state
hash's elements determine its input up to the accumulator digest's elements (`stateElems_eq`).
-/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

/-- DR-018's IVC over the step on the lane cube in one slot: the sponge and parameter words, `F'`'s
decider key (its seed and CCS), the lane layout of its columns and its words in `pp`, the digit
base `b`, the cap `L`,
the challenge set's `T`, the coefficient slots `idx`, the readings' points `bits`, and the
application `app`, a block of rows on states of `zw` field elements. -/
structure LaneIVC (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) where
  sponge : Duplex.Sponge q
  params : List ℕ
  dk : DeciderKey q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s
  lay : LaneLayoutC ℓz (2 ^ ℓ₁) N
  layWords : List ℕ
  b : ℕ
  L : ℕ
  T : ℕ
  idx : (Fin ℓ₀ → Bool) ≃ Fin M
  bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)
  zw : ℕ
  app : Exec.Circuit.Block q zw

namespace LaneIVC

variable [NeZero q] (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- A witness's width: `z_{i+1}` and the block's own columns. -/
abbrev ww : ℕ :=
  X.zw + X.app.k

/-- The application's step: `z_{i+1}`, a witness's first `zw` elements. -/
def F : (Fin X.zw → Fin q) → (Fin X.ww → Fin q) → Fin X.zw → Fin q :=
  X.app.step

/-- `ω` is a witness of a step from `z`: the block's rows hold at the local assignment
`(1, z, ω)`. -/
def valid (z : Fin X.zw → Fin q) (ω : Fin X.ww → Fin q) : Prop :=
  X.app.valid z ω

/-- The types of Construction 2 over the step on the lane cube in one slot: `pp`'s 4 field
elements as the key, `F'`'s output state as the digest, the application's states and witnesses,
the accumulator in generator form as the running instance, a fresh commitment with its public state
as the fresh instance, a step's proof with every round of one length, and witnesses and Module-SIS
solutions of `2^ℓ₁` ring elements. -/
abbrev types : Types where
  Key := Fin 4 → Fin q
  Digest := Fin X.dk.cs.w → Fin q
  State := Fin X.zw → Fin q
  Witness := Fin X.ww → Fin q
  Running := LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N
  Fresh := (Fin κ → RqC q N) × (Fin (X.dk.cs.w + X.dk.cs.w) → Fin q)
  Proof := StackProof q r N ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree)
    (s + 2) t
  RunningWitness := Fin (2 ^ ℓ₁) → RqC q N
  FreshWitness := Fin (2 ^ ℓ₁) → RqC q N
  Break := Fin (2 ^ ℓ₁) → RqC q N

/-- How `F'`'s assignment reads as its input and output, and how an input and output are written
as one. The reading looks at the private columns alone: the link rows copy the public ones. -/
structure Layout where
  read : (Fin (2 ^ ℓz) → Fin q) → Input X.types × Output X.types
  write : Input X.types → Output X.types → Fin (2 ^ ℓz) → Fin q
  read_priv : ∀ z z' : Fin (2 ^ ℓz) → Fin q, (∀ c, X.dk.cs.isPub c = false → z c = z' c) →
    read z = read z'

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- DR-011's `pgl/pp` of `F'`'s decider key: the seed, `κ`, the key's `2^ℓ₁` ring elements, the
CCS and the layout's words. -/
def pp : List UInt8 :=
  ppDigest q X.sponge X.params X.dk.seed κ (2 ^ ℓ₁) X.dk.cs X.layWords

/-- `pp`'s 4 field elements: the scheme's key, which `F'` takes as advice. -/
def ppElems : Fin 4 → Fin q :=
  fun j => (Duplex.elemsOfBytes (q := q) X.pp).getD j.val 0

/-- DR-011's commitment key of `2^ℓ₁` ring elements from the decider key's seed. -/
def key : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N) :=
  deriveKey q N κ (2 ^ ℓ₁) X.dk.seed

/-- DR-008's hashes of the step on the lane cube on `F'`'s CCS: `ℓ₀ + ℓ₁` rounds of
`max(2b, deg + 1)` elements of `E`, at `F'`'s state width, and the accumulator digest. -/
def xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t :=
  laneHash X.sponge X.params N κ ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) s ℓ₂ t X.dk.cs.w

/-- The state hash's input: the key's 4 elements, `i`, `z_0`, `z_i` and the 4 elements of the
accumulator's digest in generator form. -/
def stateElems (h : HashInput X.types) : List (Fin q) :=
  List.ofFn h.key ++ [Fin.ofNat q h.iteration] ++ List.ofFn h.z0 ++ List.ofFn h.current ++
    Duplex.elemsOfBytes (X.xof.digest h.running)

/-- The state hash's tag. -/
def stateTag : Fin q × Fin q :=
  Duplex.tag (q := q) StackIVC.ivcDomainLabel X.params (StackIVC.statePattern X.zw X.dk.cs.w)

/-- `h = H(pp, i, z_0, z_i, acc/digest(U_i))`: DR-008's sponge under DR-018's domain on
`stateElems`, squeezing `w` elements. -/
def stateHash (h : HashInput X.types) : Fin X.dk.cs.w → Fin q :=
  fun j => (Duplex.hash X.sponge X.stateTag (X.stateElems h) X.dk.cs.w).getD j.val 0

/-- Construction 2's scheme over the step on the lane cube: `NIFS.V` is `laneFsVerify` on
`(pp, k, U, cm, x)` after `k` folds, with the key's elements as `pgl/pp`'s bytes, `u_⊥` is
`laneInitAcc`, and a fresh instance carries its public state. -/
def schemeWithEquality (equal : DecidableEq (HashInput X.types)) : Scheme X.types where
  key := X.ppElems
  verify key k U u π :=
    (laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits
      ⟨Duplex.bytesOfElems (List.ofFn key), k, U, u.1, u.2⟩ (encodeStackProof π)).map Prod.fst
  default := laneInitAcc
  step := X.F
  valid := X.valid
  hash := X.stateHash
  out u j := u.2 (Fin.natAdd X.dk.cs.w j)
  decEq := equal

noncomputable def scheme : Scheme X.types := X.schemeWithEquality (Classical.decEq _)

/-- `NIFS.V` accepts exactly when `laneFsVerify` accepts on `(pp, k, U, cm, x)` with the key's
elements as `pgl/pp`'s bytes, and gives its output accumulator; the fold index after it is
`k + 1`. -/
theorem scheme_verify_eq_some_iff (key : Fin 4 → Fin q) (k : ℕ) (U : X.types.Running)
    (u : X.types.Fresh) (π : X.types.Proof) (U' : X.types.Running) :
    X.scheme.verify key k U u π = some U' ↔
      laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits
        ⟨Duplex.bytesOfElems (List.ofFn key), k, U, u.1, u.2⟩ (encodeStackProof π) =
          some (U', k + 1) := by
  simp only [scheme, schemeWithEquality, Option.map_eq_some_iff]
  constructor
  · rintro ⟨o, ho, rfl⟩
    have h2 : o.2 = k + 1 := by
      obtain ⟨-, _, -, -, ho'⟩ := (laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ o).mp ho
      rw [ho']
    rw [← h2]
    exact ho
  · exact fun h => ⟨_, h, rfl⟩

/-- For `q ≤ 2^64` a proof decodes from its own encoding, so `NIFS.V` accepts exactly when the fold
index is below `L` and the check holds at the challenges derived from the proof, with the
statement's public state; its output is then `laneOut`. -/
theorem scheme_verify_eq_some_iff_holds (hq : q ≤ 2 ^ 64) (key : Fin 4 → Fin q) (k : ℕ)
    (U : X.types.Running) (u : X.types.Fresh) (π : X.types.Proof) (U' : X.types.Running) :
    let st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w :=
      ⟨Duplex.bytesOfElems (List.ofFn key), k, U, u.1, u.2⟩
    let ch := laneChallenges X.xof st π
    X.scheme.verify key k U u π = some U' ↔
      k < X.L ∧ laneHolds X.idx X.bits X.b X.dk.cs u.2 U ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs
          π.v1 π.v0 π.Y1 π.Y0 = true ∧ U' = laneOut X.idx X.bits st ch π := by
  intro st ch
  rw [scheme_verify_eq_some_iff, laneFsVerify_eq_some_iff_holds]
  constructor
  · rintro ⟨hk, π', hdec, hh, hout⟩
    obtain rfl : π' = π := by
      rw [decodeStackProof_encodeStackProof hq] at hdec
      exact (Option.some.inj hdec).symm
    exact ⟨hk, hh, congrArg Prod.fst hout⟩
  · rintro ⟨hk, hh, rfl⟩
    exact ⟨hk, π, decodeStackProof_encodeStackProof hq π, hh, rfl⟩

/-- The base case: from `z_0` with any running instance and a witness valid at `z_0`, step `0` goes
to `F(z_0, ω)` and `U_1 = u_⊥`. -/
theorem transition_base (key : Fin 4 → Fin q) (z0 : Fin X.zw → Fin q) (U : X.types.Running)
    (fresh : X.types.Fresh) (ω : Fin X.ww → Fin q) (π : X.types.Proof) (h : X.valid z0 ω) :
    X.scheme.Transition ⟨key, 0, z0, z0, U, fresh, ω, π⟩
      ⟨X.F z0 ω, laneInitAcc, X.stateHash ⟨key, 1, z0, X.F z0 ω, laneInitAcc⟩⟩ :=
  ⟨h, rfl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- The state hash's elements, for iterations below `q`, determine the key, `i`, `z_0` and `z_i`
and the elements of the accumulator's digest. -/
theorem stateElems_eq {a b : HashInput X.types} (ha : a.iteration < q) (hb : b.iteration < q)
    (h : X.stateElems a = X.stateElems b) :
    a.key = b.key ∧ a.iteration = b.iteration ∧ a.z0 = b.z0 ∧ a.current = b.current ∧
      Duplex.elemsOfBytes (q := q) (X.xof.digest a.running) =
        Duplex.elemsOfBytes (X.xof.digest b.running) := by
  simp only [stateElems] at h
  obtain ⟨h1, h5⟩ := List.append_inj h (by simp)
  obtain ⟨h1, h4⟩ := List.append_inj h1 (by simp)
  obtain ⟨h1, h3⟩ := List.append_inj h1 (by simp)
  obtain ⟨h1, h2⟩ := List.append_inj h1 (by simp)
  have hit : a.iteration = b.iteration := by
    have := congrArg Fin.val (List.singleton_inj.mp h2)
    rwa [Fin.val_ofNat, Fin.val_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at this
  exact ⟨List.ofFn_injective h1, hit, List.ofFn_injective h3, List.ofFn_injective h4, h5⟩

/-- The relations at the extraction's bounds: accumulators after `k` folds in DR-030's relation at
`γ k` (`laneDecide`); fresh instances whose witness opens the commitment with norm at most `βf`
and whose decoding, with its public columns set to the instance's state, satisfies `F'`; a fresh
witness's decoding read through the layout; and Module-SIS solutions at `β` for the key read over
`R_q`. -/
def relations (γ : ℕ → ℕ) (βf β : ℕ) (lay : Layout X) : Relations X.types where
  running k U W := laneDecide X.lay X.idx X.bits X.dk.cs X.key (γ k) U W = true
  fresh u w := X.key *ᵥ w = u.1 ∧ (∀ j, RqC.infNorm (w j) ≤ βf) ∧
    X.dk.cs.satC (pubZC X.lay X.dk.cs u.2 w) = true
  read w := lay.read (X.lay.decodeLaneC w)
  breaks v := IsMSISSolution (negaNorm q N) (X.key.map RqC.toRq) β fun j => RqC.toRq (v j)

/-- The final check after `n` folds: at most `L` of them, and `laneDecide` at `n T (b − 1)`. -/
def finalCheck (n : ℕ) (U : X.types.Running) (W : X.types.RunningWitness) : Prop :=
  n ≤ X.L ∧ laneDecide X.lay X.idx X.bits X.dk.cs X.key (n * X.T * (X.b - 1)) U W = true

/-- DR-018's final verifier for `n` steps from `z_0` to `z_n`: after `0` steps it accepts exactly
`z_n = z_0` and no proof; after `n ≥ 1` it checks that `u_n`'s output state is `h_n`, runs
`laneFsCheck` on `(pp, n − 1, U_n, u_n)` and `π_n`, and runs `laneDecide` on the result with the
proof's witness at `n T (b − 1)`. -/
def verify (n : ℕ) (z0 zn : Fin X.zw → Fin q) :
    Option (FinalProof X.types X.types.RunningWitness) → Except StackIVC.IVCReject Unit
  | none => if n = 0 ∧ zn = z0 then .ok () else .error .steps
  | some p =>
    if n = 0 then .error .steps else
    if (fun j => p.fresh.2 (Fin.natAdd X.dk.cs.w j)) ≠
        X.stateHash ⟨X.ppElems, n, z0, zn, p.running⟩ then
      .error .outputHash else
    match laneFsCheck X.xof X.dk.cs X.b X.L X.idx X.bits
        ⟨X.pp, n - 1, p.running, p.fresh.1, p.fresh.2⟩ (encodeStackProof p.proof) with
    | .error e => .error (.step e)
    | .ok (U, _) =>
      if laneDecide X.lay X.idx X.bits X.dk.cs X.key (n * X.T * (X.b - 1)) U p.decider then .ok ()
      else .error .finalCheck

/-! ## The honest prover -/

/-- The honest prover after `i` steps: `z_i`, the run's state (`U_i`, its witness and fold index
`i − 1`, or the start before the first fold), and `u_i` with its witness. -/
structure ProverState where
  zi : Fin X.zw → Fin q
  run : LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁)
  fresh : (Fin κ → RqC q N) × (Fin (X.dk.cs.w + X.dk.cs.w) → Fin q)
  w : Fin (2 ^ ℓ₁) → RqC q N

/-- The proof `F'` takes as advice when it folds nothing: every entry `0`. -/
def zeroProof : X.types.Proof :=
  ⟨0, 0, 0, 0, 0, 0, 0⟩

/-- The honest fold of `u_i` into `U_i`: the step's proof, decoded, and the next run state
(`laneHonestStep`). -/
def fold (ps : ProverState X) :
    X.types.Proof × LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁) :=
  let step := laneHonestStep X.xof X.dk.cs X.b X.lay X.idx X.bits X.key X.pp ps.run ps.fresh.2
    ps.w
  ((decodeStackProof (r := r) N ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree)
    (mergedKh X.b X.dk.cs.degree) (s + 2) t step.2.1).getD X.zeroProof, step.2.2)

/-- For `q ≤ 2^64` the honest fold's proof, decoded from its bytes, is the honest prover's proof
(`laneFsProof` of `laneHonestClaimsC`) on the statement `(pp, i − 1, U_i, A w, x)` of `u_i`. -/
theorem fold_eq (hq : q ≤ 2 ^ 64) (ps : ProverState X) :
    let stmt : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w :=
      ⟨X.pp, ps.run.index, ps.run.acc, X.key *ᵥ ps.w, ps.fresh.2⟩
    X.fold ps = (laneFsProof X.xof X.b X.dk.cs.degree X.idx X.bits stmt
        (laneHonestClaimsC X.b X.lay X.idx X.bits X.dk.cs ps.fresh.2 ps.run.acc ps.run.w ps.w),
      (laneHonestStep X.xof X.dk.cs X.b X.lay X.idx X.bits X.key X.pp ps.run ps.fresh.2
        ps.w).2.2) := by
  intro stmt
  show ((decodeStackProof N ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree)
      (s + 2) t (encodeStackProof (laneFsProof X.xof X.b X.dk.cs.degree X.idx X.bits stmt
        (laneHonestClaimsC X.b X.lay X.idx X.bits X.dk.cs ps.fresh.2 ps.run.acc ps.run.w
          ps.w)))).getD X.zeroProof, _) = _
  rw [decodeStackProof_encodeStackProof hq]
  rfl

/-- Step `i` with `ω_i`: at `i = 0` no fold and `U_1 = laneInitAcc`; after it the fold of `u_i`
into `U_i`. Then `F'`'s input and output, its assignment `z` through the layout, the lane encoding
of `z` as the witness of `u_{i+1}`, and its commitment with `z`'s public state. -/
def proveStep (lay : Layout X) (z0 : Fin X.zw → Fin q) (i : ℕ) (ps : ProverState X)
    (ω : Fin X.ww → Fin q) : ProverState X :=
  let fo := if i = 0 then (X.zeroProof, laneInitState) else X.fold ps
  let zNext := X.F ps.zi ω
  let inp : Input X.types := ⟨X.ppElems, i, z0, ps.zi, ps.run.acc, ps.fresh, ω, fo.1⟩
  let out : Output X.types :=
    ⟨zNext, fo.2.acc, X.stateHash ⟨X.ppElems, i + 1, z0, zNext, fo.2.acc⟩⟩
  let z := lay.write inp out
  let w : Fin (2 ^ ℓ₁) → RqC q N := X.lay.encodeLaneC z
  ⟨zNext, fo.2, (X.key *ᵥ w, X.dk.cs.pubOf z), w⟩

/-- The honest steps from step `i`. -/
def proveSteps (lay : Layout X) (z0 : Fin X.zw → Fin q) :
    ℕ → ProverState X → List (Fin X.ww → Fin q) → ProverState X
  | _, ps, [] => ps
  | i, ps, ω :: ωs => proveSteps lay z0 (i + 1) (X.proveStep lay z0 i ps ω) ωs

/-- The honest prover's start: `z_0`, the run at its start, and no fresh instance. -/
def startState (z0 : Fin X.zw → Fin q) : ProverState X :=
  ⟨z0, laneInitState, (0, 0), 0⟩

/-- The honest prover's final proof for `ω_0, …, ω_{n−1}`: none for `n = 0`; otherwise `U_n`,
`u_n`, the fold of `u_n` into `U_n` and the witness of the result. -/
def prove (lay : Layout X) (z0 : Fin X.zw → Fin q) :
    List (Fin X.ww → Fin q) → Option (FinalProof X.types X.types.RunningWitness)
  | [] => none
  | ω :: ωs =>
    let ps := X.proveSteps lay z0 0 (X.startState z0) (ω :: ωs)
    some ⟨ps.run.acc, ps.fresh, (X.fold ps).1, (X.fold ps).2.w⟩

/-! ## The properties the targets state -/

/-- `F'` is sound for its layout: every assignment with the constant `1` in column `0` that
satisfies `F'` reads as an input and output of the augmented transition, with the output's `x` as
its output state and `h_i` as its input state, and with an iteration `i` such that `i + 1 < q`. -/
def FPrimeSound (lay : Layout X) : Prop :=
  ∀ z : Fin (2 ^ ℓz) → Fin q, (∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) →
    X.dk.cs.satC z = true →
      X.scheme.Transition (lay.read z).1 (lay.read z).2 ∧ X.dk.cs.outOf z = (lay.read z).2.x ∧
        X.dk.cs.inOf z = X.stateHash (lay.read z).1.prior ∧
        (lay.read z).1.iteration + 1 < q

/-- The lane layout encodes `z`: every private column but the constant one has a positive width or
holds `0`, so the lane encoding decodes to `z` there, and every column of positive width fits its
span, so the encoding's digits are in `{−1, 0, 1}`. -/
def LaneEncodes (z : Fin (2 ^ ℓz) → Fin q) : Prop :=
  (∀ c : Fin ℓz → Bool, c ≠ (fun _ => false) → X.dk.cs.isPub (binEquiv ℓz c) = false →
    1 ≤ X.lay.span.width c ∨ z (binEquiv ℓz c) = 0) ∧
  ∀ c : Fin ℓz → Bool, 1 ≤ X.lay.span.width c →
    |centre (z (binEquiv ℓz c))| ≤ balReach 3 1 (X.lay.span.width c)

/-- `F'` is complete for its layout: every input and output of the augmented transition with an
iteration `i` such that `i + 1 < q` is written as an assignment with `1` in column `0` that
satisfies `F'`, reads back as them, holds `x` and `h_i` as its output and input states, and that
the lane layout encodes. -/
def FPrimeComplete (lay : Layout X) : Prop :=
  ∀ inp out, X.scheme.Transition inp out → inp.iteration + 1 < q →
    (∀ j : Fin (2 ^ ℓz), j.val = 0 → lay.write inp out j = 1) ∧
      X.dk.cs.satC (lay.write inp out) = true ∧ lay.read (lay.write inp out) = (inp, out) ∧
      X.dk.cs.outOf (lay.write inp out) = out.x ∧
      X.dk.cs.inOf (lay.write inp out) = X.stateHash inp.prior ∧
      X.LaneEncodes (lay.write inp out)

/-- The executable final verifier accepts exactly what the scheme's `Accepts` accepts with
`finalCheck`. -/
def VerifyAccepts : Prop :=
  ∀ (n : ℕ) (z0 zn : Fin X.zw → Fin q) (p : Option (FinalProof X.types X.types.RunningWitness)),
    X.verify n z0 zn p = .ok () ↔ X.scheme.Accepts X.finalCheck ⟨n, z0, zn, p⟩

/-- IVC completeness: the honest prover's final proof is accepted for every valid run of at most
`L` steps. -/
def Complete (lay : Layout X) : Prop :=
  X.scheme.Complete X.finalCheck (X.prove lay) X.L

/-- The honest final proof of one step with a witness valid at `z_0` is accepted, its fold is a
claim the first stage extracts from, and the final check implies the running relation at `γ`. -/
def NonVacuous (lay : Layout X) (γ : ℕ → ℕ) : Prop :=
  (∀ (z0 : Fin X.zw → Fin q) (ω : Fin X.ww → Fin q), X.valid z0 ω →
    X.scheme.Accepts X.finalCheck ⟨1, z0, X.F z0 ω, X.prove lay z0 [ω]⟩ ∧
      ∃ c, Pending.start X.scheme (fun _ _ W => W) ⟨1, z0, X.F z0 ω, X.prove lay z0 [ω]⟩ =
        .fold 1 z0 (X.F z0 ω) [] c) ∧
    ∀ k U W, X.finalCheck k U W →
      laneDecide X.lay X.idx X.bits X.dk.cs X.key (γ k) U W = true

end LaneIVC

end ProtogaLattice.Exec.IVC
