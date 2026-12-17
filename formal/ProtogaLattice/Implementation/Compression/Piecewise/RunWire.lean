import ProtogaLattice.Implementation.Compression.Piecewise.Wire
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Link

/-!
# The whole-run claim on the wire

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2. A whole-run
memory claim names the step run's steps and endpoints and the final application state, timestamp
and memory root. It carries no segment count and no final carry words: the close run's statement
binds the final timestamp and root through the claim digest, which the verifier recomputes. The
start carry is the 23 run carry words.

* `Claim`: the claim's fields.
* `Start`: the trusted inputs of one memory run: the step and close keys, the initial state and
  start carry, the width, `n`, `N`, `S_max` and the plan's `D_init`.
* `ClaimChecks`: the claim check's comparisons on the wire, with the trusted run state digest.
* `statements`: the step run's statement and the close's, whose output the verifier computes as
  the claim digest of the final state, timestamp, root and `D_init`.
* `linkedStatements`: the linked create's eight statements. The coordinator's and the UTXO's step
  runs each split into two one-step pieces at a midpoint, and each run's close follows its step
  pieces.
* `InnerProof`, `Context`, `Valid`, `Checked`, `checkFrame`: the nested proof's typed fields, the
  verifier's trusted inputs, and the linked create's checks on a decoded envelope: two Medium WASM
  headers of one Nebula step a block, step runs of two, two and one IVC steps, each claim's check,
  and the transaction predicate (`verify_pieces` in `crates/pgl-starstream/src/live/pieces.rs`).
* `VerifiedBytes`, `decodeChecked`: bytes that decode to a version 2 envelope, pass the checks and
  whose joint argument verifies at the eight statements.
-/

namespace ProtogaLattice.Exec.IVC.RunWire

open PieceWire

/-- A whole-run memory claim. -/
structure Claim (q : ℕ) where
  steps : UInt32
  z0 : Digest q
  zn : Digest q
  finalState : List (Fin q)
  finalTs : Fin q
  finalRoot : Digest q

/-- The trusted inputs of one memory run, from the program and the ledger. -/
structure Start (Key : Type) (q : ℕ) where
  key : Key
  closeKey : Key
  initial : List (Fin q)
  initialCarry : Fin 23 → Fin q
  width : ℕ
  blockSteps : ℕ
  segmentSteps : ℕ
  maxSegments : ℕ
  initRoot : Digest q

/-- The claim check on the wire: the states have the start's width, `1 ≤ K` and
`K · n ≤ S_max · N`, and the step run starts at the run state digest `digest` of the initial state
and the start carry. The close statement's checks are in `statements`. -/
def ClaimChecks {Key : Type} {q : ℕ} (digest : List (Fin q) → (Fin 23 → Fin q) → Digest q)
    (start : Start Key q) (c : Claim q) : Prop :=
  start.initial.length = start.width ∧ c.finalState.length = start.width ∧
    1 ≤ c.steps.toNat ∧ c.steps.toNat * start.blockSteps ≤ start.maxSegments * start.segmentSteps ∧
    c.z0 = digest start.initial start.initialCarry

/-- The two statements of a whole-run claim: the step run's `K` steps from `z0` to `zn` under the
step key, and the close's one step from `zn` to the claim digest `claimDigest` of the final state,
timestamp, root and `D_init` under the close key. -/
def statements {Key : Type} {q : ℕ}
    (claimDigest : List (Fin q) → Fin q → Digest q → Digest q → Digest q) (start : Start Key q)
    (c : Claim q) : Fin 2 → Statement Key q :=
  ![⟨start.key, c.steps.toNat, c.z0, c.zn⟩,
    ⟨start.closeKey, 1, c.zn, claimDigest c.finalState c.finalTs c.finalRoot start.initRoot⟩]

/-- The linked create's eight statements: the coordinator's two step pieces through `m0` and its
close, the UTXO's two step pieces through `m1` and its close, then the interleaving's step run and
its close. -/
def linkedStatements {Key : Type} {q : ℕ}
    (claimDigest : List (Fin q) → Fin q → Digest q → Digest q → Digest q)
    (a b inter : Start Key q) (x y z : Claim q) (m0 m1 : Digest q) : Fin 8 → Statement Key q :=
  ![⟨a.key, 1, x.z0, m0⟩, ⟨a.key, 1, m0, x.zn⟩, statements claimDigest a x 1,
    ⟨b.key, 1, y.z0, m1⟩, ⟨b.key, 1, m1, y.zn⟩, statements claimDigest b y 1,
    statements claimDigest inter z 0, statements claimDigest inter z 1]

/-- The nested proof's typed fields, from the dependency's decoder. -/
structure InnerProof (q : ℕ) where
  headers : List (Header q)
  methods : List (Fin 8 → UInt32)
  runs : List (Claim q)
  joint : Bytes
  standalone : List Bytes

/-- The verifier's trusted inputs: the program resolver, the interleaving's start, the run state
digest, the claim digest, the transaction predicate and the joint argument's verifier. -/
structure Context (Meta Key : Type) (q : ℕ) where
  resolve : Header q → Option (Start Key q)
  interleaving : Start Key q
  digest : List (Fin q) → (Fin 23 → Fin q) → Digest q
  claimDigest : List (Fin q) → Fin q → Digest q → Digest q → Digest q
  transaction : Meta → Header q → Header q → List (Fin 8 → UInt32) → Claim q → Claim q → Claim q → Bool
  verifyJoint : (Fin 8 → Statement Key q) → Bytes → Bool

/-- The linked create's checks: two Medium headers, a coordinator then a UTXO, each WASM run of one
Nebula step a block and two IVC steps, the interleaving of one, every claim's check against its
start, and the transaction predicate on the terminal states and the ledger commitment. -/
def Valid {Meta Key : Type} {q : ℕ} (ctx : Context Meta Key q) (metadata : Meta)
    (methods : List (Fin 8 → UInt32)) (h0 h1 : Header q) (a b : Start Key q) (x y z : Claim q) :
    Prop :=
  h0.profile = 2 ∧ h1.profile = 2 ∧ (h0.coroutine.toNat % 2 = 0 ∧ h1.coroutine.toNat % 2 = 1) ∧
    a.blockSteps = 1 ∧ b.blockSteps = 1 ∧ x.steps.toNat = 2 ∧ y.steps.toNat = 2 ∧
    z.steps.toNat = 1 ∧ ClaimChecks ctx.digest a x ∧ ClaimChecks ctx.digest b y ∧
    ClaimChecks ctx.digest ctx.interleaving z ∧ ctx.transaction metadata h0 h1 methods x y z = true

/-- A checked envelope: its headers and claims, the starts the resolver gives the headers, and the
linked create's checks. -/
structure Checked {Meta Key : Type} {q : ℕ} (codec : Interfaces Meta (InnerProof q))
    (ctx : Context Meta Key q) (e : Envelope Meta (InnerProof q) codec q) where
  h0 : Header q
  h1 : Header q
  x : Claim q
  y : Claim q
  z : Claim q
  a : Start Key q
  b : Start Key q
  headers : e.inner.headers = [h0, h1]
  runs : e.inner.runs = [x, y, z]
  firstResolved : ctx.resolve h0 = some a
  secondResolved : ctx.resolve h1 = some b
  valid : Valid ctx e.ledger e.inner.methods h0 h1 a b x y z

/-- The verifier's shape, resolution and claim checks on a decoded envelope. -/
noncomputable def checkFrame {Meta Key : Type} {q : ℕ} (codec : Interfaces Meta (InnerProof q))
    (ctx : Context Meta Key q) (e : Envelope Meta (InnerProof q) codec q) :
    Option (Checked codec ctx e) := by
  classical
  exact match hh : e.inner.headers, hr : e.inner.runs with
    | [h0, h1], [x, y, z] =>
      match ha : ctx.resolve h0, hb : ctx.resolve h1 with
      | some a, some b =>
        if valid : Valid ctx e.ledger e.inner.methods h0 h1 a b x y z then
          some ⟨h0, h1, x, y, z, a, b, hh, hr, ha, hb, valid⟩
        else none
      | _, _ => none
    | _, _ => none

/-- A checked envelope's eight statements, in `linkedStatements` order. -/
def Checked.statements {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {e : Envelope Meta (InnerProof q) codec q}
    (checked : Checked codec ctx e) : Fin 8 → Statement Key q :=
  linkedStatements ctx.claimDigest checked.a checked.b ctx.interleaving checked.x checked.y
    checked.z e.midpoint0 e.midpoint1

/-- A checked envelope's statements link each WASM run's two step pieces at its midpoint, and its
three claims pass their checks. -/
theorem Checked.links {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {e : Envelope Meta (InnerProof q) codec q}
    (checked : Checked codec ctx e) :
    checked.statements 0 = ⟨checked.a.key, 1, checked.x.z0, e.midpoint0⟩ ∧
    checked.statements 1 = ⟨checked.a.key, 1, e.midpoint0, checked.x.zn⟩ ∧
    checked.statements 3 = ⟨checked.b.key, 1, checked.y.z0, e.midpoint1⟩ ∧
    checked.statements 4 = ⟨checked.b.key, 1, e.midpoint1, checked.y.zn⟩ ∧
    ClaimChecks ctx.digest checked.a checked.x ∧ ClaimChecks ctx.digest checked.b checked.y ∧
    ClaimChecks ctx.digest ctx.interleaving checked.z := by
  obtain ⟨_, _, _, _, _, _, _, _, hx, hy, hz, _⟩ := checked.valid
  exact ⟨rfl, rfl, rfl, rfl, hx, hy, hz⟩

/-- The decoder interfaces with the nested proof's own standalone list for the emptiness check. -/
def proofInterfaces {Meta : Type} {q : ℕ} (ledgerFields : Bytes → Option (Meta × Bytes))
    (innerProof : Bytes → Option (InnerProof q × Bytes)) (skip : Skip) :
    Interfaces Meta (InnerProof q) where
  ledgerFields := ledgerFields
  innerProof := innerProof
  skip := skip
  standaloneEmpty := fun proof => proof.standalone.isEmpty

/-- An envelope these interfaces decode carries no standalone proofs. -/
theorem noStandaloneProofs {Meta : Type} {q : ℕ}
    {ledgerFields : Bytes → Option (Meta × Bytes)}
    {innerProof : Bytes → Option (InnerProof q × Bytes)} {skip : Skip}
    (e : Envelope Meta (InnerProof q) (proofInterfaces ledgerFields innerProof skip) q) :
    e.inner.standalone = [] := by
  simpa [proofInterfaces] using e.noStandalone

/-- Bytes that decode to an envelope, pass the checks, and whose joint argument verifies at the
checked statements, with the equations that tie each step to the bytes. -/
structure VerifiedBytes {Meta Key : Type} {q : ℕ} (codec : Interfaces Meta (InnerProof q))
    (ctx : Context Meta Key q) (bs : Bytes) where
  envelope : Envelope Meta (InnerProof q) codec q
  fromBytes : decodeEnvelope codec q bs = some envelope
  checked : Checked codec ctx envelope
  fromChecks : checkFrame codec ctx envelope = some checked
  jointAccepted : ctx.verifyJoint checked.statements envelope.inner.joint = true

/-- The verifier on bytes: decode, check, verify the joint argument. -/
noncomputable def decodeChecked {Meta Key : Type} {q : ℕ} (codec : Interfaces Meta (InnerProof q))
    (ctx : Context Meta Key q) (bs : Bytes) : Option (VerifiedBytes codec ctx bs) := by
  classical
  exact match he : decodeEnvelope codec q bs with
    | none => none
    | some e => match hc : checkFrame codec ctx e with
      | none => none
      | some c => if hj : ctx.verifyJoint c.statements e.inner.joint = true then
          some ⟨e, he, c, hc, hj⟩ else none

theorem VerifiedBytes.noStandalone {Meta Key : Type} {q : ℕ}
    {ledgerFields : Bytes → Option (Meta × Bytes)}
    {innerProof : Bytes → Option (InnerProof q × Bytes)} {skip : Skip}
    {ctx : Context Meta Key q} {bs : Bytes}
    (v : VerifiedBytes (proofInterfaces ledgerFields innerProof skip) ctx bs) :
    v.envelope.inner.standalone = [] := noStandaloneProofs v.envelope

/-- Verified bytes hold an explicit version 2 at the piece field. -/
theorem VerifiedBytes.version {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs) :
    ∃ outer b₀ ledger b₁ piece b₂ b₃,
      readArray bs = some (outer, b₀) ∧ codec.ledgerFields b₀ = some (ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (2, b₃) :=
  decodeEnvelope_version codec q bs v.envelope v.fromBytes

/-- Verified bytes decode to this nested proof and these two midpoints, with no trailing data. -/
theorem VerifiedBytes.consumes {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs) :
    ∃ outer b₀ b₁ piece b₂ b₃ b₄ b₅ b₆,
      readArray bs = some (outer, b₀) ∧ codec.ledgerFields b₀ = some (v.envelope.ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (2, b₃) ∧
      codec.innerProof b₃ = some (v.envelope.inner, b₄) ∧
      readMidpoints q b₄ = some ((v.envelope.midpoint0, v.envelope.midpoint1), b₅) ∧
      finishArray codec.skip piece 3 b₅ = some b₆ ∧ finishArray codec.skip outer 5 b₆ = some [] :=
  decodeEnvelope_consumes codec q bs v.envelope v.fromBytes

/-- Verified bytes name their claims in order, with the resolver's starts, and pass the checks. -/
theorem VerifiedBytes.validated {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs) :
    v.envelope.inner.headers = [v.checked.h0, v.checked.h1] ∧
    v.envelope.inner.runs = [v.checked.x, v.checked.y, v.checked.z] ∧
    ctx.resolve v.checked.h0 = some v.checked.a ∧ ctx.resolve v.checked.h1 = some v.checked.b ∧
    Valid ctx v.envelope.ledger v.envelope.inner.methods v.checked.h0 v.checked.h1
      v.checked.a v.checked.b v.checked.x v.checked.y v.checked.z ∧
    ctx.verifyJoint v.checked.statements v.envelope.inner.joint = true :=
  ⟨v.checked.headers, v.checked.runs, v.checked.firstResolved, v.checked.secondResolved,
    v.checked.valid, v.jointAccepted⟩

/-- At each midpoint, the words a piece ends on and the words the next piece starts on are equal
or collide in the run state digest. -/
theorem VerifiedBytes.carryLinks {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs)
    {E₀ D₀ σ₀ W₀ E₁ D₁ σ₁ W₁ : Type}
    (b₀ : Protocols.Memory.WholeRun.Binding E₀ D₀ σ₀ W₀ (Digest q))
    (b₁ : Protocols.Memory.WholeRun.Binding E₁ D₁ σ₁ W₁ (Digest q))
    (out₀ in₀ : σ₀ × W₀) (out₁ in₁ : σ₁ × W₁)
    (h₀ : b₀.digest out₀.1 out₀.2 = v.envelope.midpoint0)
    (h₀' : b₀.digest in₀.1 in₀.2 = v.envelope.midpoint0)
    (h₁ : b₁.digest out₁.1 out₁.2 = v.envelope.midpoint1)
    (h₁' : b₁.digest in₁.1 in₁.2 = v.envelope.midpoint1) :
    (out₀ = in₀ ∨ b₀.Collision out₀ in₀) ∧ (out₁ = in₁ ∨ b₁.Collision out₁ in₁) :=
  ⟨b₀.eq_or_collision (h₀.trans h₀'.symm), b₁.eq_or_collision (h₁.trans h₁'.symm)⟩

/-- Every midpoint word the parser accepts is a canonical field element. -/
theorem VerifiedBytes.midpointsCanonical {Meta Key : Type} {q : ℕ}
    {codec : Interfaces Meta (InnerProof q)} {ctx : Context Meta Key q} {bs : Bytes}
    (v : VerifiedBytes codec ctx bs) :
    ∀ i, (v.envelope.midpoint0 i).val < q ∧ (v.envelope.midpoint1 i).val < q :=
  fun i => ⟨(v.envelope.midpoint0 i).isLt, (v.envelope.midpoint1 i).isLt⟩

end ProtogaLattice.Exec.IVC.RunWire
