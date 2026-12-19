import ProtogaLattice.Implementation.Compression.Piecewise.Wire

/-! # Encoding the 42-word terminal memory claim -/

namespace ProtogaLattice.Exec.IVC.PieceWire

/-- A version 1 claim carries all 42 words used by the final state digest. -/
structure Claim (q : ℕ) where
  steps : UInt32
  segments : UInt64
  z0 : Digest q
  zn : Digest q
  finalState : List (Fin q)
  finalWords : Fin 42 → Fin q

structure InnerProof (q : ℕ) where
  headers : List (Header q)
  methods : List (Fin 8 → UInt32)
  runs : List (Claim q)
  joint : Bytes
  standalone : List Bytes

/-- The verifier obtains each key, state and carry from a trusted program and ledger. -/
structure Start (Key : Type) (q : ℕ) where
  key : Key
  initial : List (Fin q)
  initialCarry : Fin 42 → Fin q
  width : ℕ
  blockSteps : ℕ
  segmentSteps : ℕ
  maxSegments : ℕ

/-- The caller supplies the trusted digest function and start carry. The version 1 wrapper
checks the timestamp and root separately. -/
def ClaimChecks {Key : Type} {q : ℕ}
    (digest : List (Fin q) → (Fin 42 → Fin q) → Digest q) (start : Start Key q) (c : Claim q) : Prop :=
  start.initial.length = start.width ∧ c.finalState.length = start.width ∧
  c.z0 = digest start.initial start.initialCarry ∧ c.zn = digest c.finalState c.finalWords ∧
  (c.finalWords 1).val = start.segmentSteps ∧
  1 ≤ c.segments.toNat ∧ c.segments.toNat ≤ start.maxSegments ∧
  c.steps.toNat * start.blockSteps = c.segments.toNat * start.segmentSteps ∧
  (c.finalWords 0).val = c.segments.toNat

/-- Each pair of version 1 WASM statements shares one trusted key and midpoint. -/
def statements {Key : Type} {q : ℕ}
    (a b inter : Start Key q) (x y z : Claim q) (m0 m1 : Digest q) : Fin 5 → Statement Key q :=
  ![⟨a.key, 1, x.z0, m0⟩, ⟨a.key, 1, m0, x.zn⟩,
    ⟨b.key, 1, y.z0, m1⟩, ⟨b.key, 1, m1, y.zn⟩,
    ⟨inter.key, z.steps.toNat, z.z0, z.zn⟩]

theorem statementOrder {Key : Type} {q : ℕ}
    (a b inter : Start Key q) (x y z : Claim q) (m0 m1 : Digest q) :
    let st := statements a b inter x y z m0 m1
    st 0 = ⟨a.key, 1, x.z0, m0⟩ ∧ st 1 = ⟨a.key, 1, m0, x.zn⟩ ∧
    st 2 = ⟨b.key, 1, y.z0, m1⟩ ∧ st 3 = ⟨b.key, 1, m1, y.zn⟩ ∧
    st 4 = ⟨inter.key, z.steps.toNat, z.z0, z.zn⟩ := by
  simp [statements]

/-- Trusted inputs for the program resolver, original transaction checks and state digest. -/
structure Context (Meta Key : Type) (q : ℕ) where
  resolve : Header q → Option (Start Key q)
  interleaving : Start Key q
  digest : List (Fin q) → (Fin 42 → Fin q) → Digest q
  transaction : Meta → Header q → Header q → List (Fin 8 → UInt32) → Claim q → Claim q → Claim q → Bool
  verifyJoint : (Fin 5 → Statement Key q) → Bytes → Bool

/-- The caller's transaction predicate must check the terminal states and ledger commitment. -/
def Valid {Meta Key : Type} {q : ℕ} (ctx : Context Meta Key q) (metadata : Meta)
    (methods : List (Fin 8 → UInt32)) (h0 h1 : Header q)
    (a b : Start Key q) (x y z : Claim q) : Prop :=
  h0.profile = 2 ∧ h1.profile = 2 ∧ (h0.coroutine.toNat % 2 = 0 ∧ h1.coroutine.toNat % 2 = 1) ∧
  a.blockSteps = 1 ∧ b.blockSteps = 1 ∧ a.segmentSteps = 2 ∧ b.segmentSteps = 2 ∧
  x.steps.toNat = 2 ∧ y.steps.toNat = 2 ∧ x.segments.toNat = 1 ∧ y.segments.toNat = 1 ∧
  ClaimChecks ctx.digest a x ∧ ClaimChecks ctx.digest b y ∧
  ClaimChecks ctx.digest ctx.interleaving z ∧
  (z.steps.toNat = 1 ∧ z.segments.toNat = 1 ∧ 0 < ctx.interleaving.blockSteps ∧
    ctx.interleaving.blockSteps = ctx.interleaving.segmentSteps) ∧
  ctx.transaction metadata h0 h1 methods x y z = true

/-- A checked five-run frame retains its decoder output, resolver bindings and all whole-run checks. -/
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

theorem Checked.interleavingShape {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {e : Envelope Meta (InnerProof q) codec q} (c : Checked codec ctx e) :
    c.z.steps.toNat = 1 ∧ c.z.segments.toNat = 1 ∧ 0 < ctx.interleaving.blockSteps ∧
      ctx.interleaving.blockSteps = ctx.interleaving.segmentSteps := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, shape, _⟩ := c.valid
  exact shape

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

def Checked.statements {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {e : Envelope Meta (InnerProof q) codec q}
    (checked : Checked codec ctx e) : Fin 5 → Statement Key q :=
  PieceWire.statements checked.a checked.b ctx.interleaving checked.x checked.y checked.z e.midpoint0 e.midpoint1

/-- Checked statements carry the original whole-run checks and both ordered midpoint links. -/
theorem Checked.links {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {e : Envelope Meta (InnerProof q) codec q}
    (checked : Checked codec ctx e) :
    let st := checked.statements
    st 0 = ⟨checked.a.key, 1, checked.x.z0, e.midpoint0⟩ ∧
    st 1 = ⟨checked.a.key, 1, e.midpoint0, checked.x.zn⟩ ∧
    st 2 = ⟨checked.b.key, 1, checked.y.z0, e.midpoint1⟩ ∧
    st 3 = ⟨checked.b.key, 1, e.midpoint1, checked.y.zn⟩ ∧
    st 4 = ⟨ctx.interleaving.key, checked.z.steps.toNat, checked.z.z0, checked.z.zn⟩ ∧
    ClaimChecks ctx.digest checked.a checked.x ∧ ClaimChecks ctx.digest checked.b checked.y ∧
    ClaimChecks ctx.digest ctx.interleaving checked.z := by
  have h := checked.valid
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hx, hy, hz, _⟩ := h
  exact ⟨(statementOrder _ _ _ _ _ _ _ _).1,
    (statementOrder _ _ _ _ _ _ _ _).2.1,
    (statementOrder _ _ _ _ _ _ _ _).2.2.1,
    (statementOrder _ _ _ _ _ _ _ _).2.2.2.1,
    (statementOrder _ _ _ _ _ _ _ _).2.2.2.2, hx, hy, hz⟩

def proofInterfaces {Meta : Type} {q : ℕ}
    (ledgerFields : Bytes → Option (Meta × Bytes))
    (innerProof : Bytes → Option (InnerProof q × Bytes)) (skip : Skip) : Interfaces Meta (InnerProof q) where
  ledgerFields := ledgerFields
  innerProof := innerProof
  skip := skip
  standaloneEmpty := fun proof => proof.standalone.isEmpty

theorem Envelope.noStandaloneProofs {Meta : Type} {q : ℕ}
    {ledgerFields : Bytes → Option (Meta × Bytes)}
    {innerProof : Bytes → Option (InnerProof q × Bytes)} {skip : Skip}
    (e : Envelope Meta (InnerProof q) (proofInterfaces ledgerFields innerProof skip) q) :
    e.inner.standalone = [] := by
  simpa [proofInterfaces] using e.noStandalone

/-- Decoding and checking retain their equations to the supplied bytes and verifier context. -/
structure VerifiedBytes {Meta Key : Type} {q : ℕ} (codec : Interfaces Meta (InnerProof q))
    (ctx : Context Meta Key q) (bs : Bytes) where
  envelope : Envelope Meta (InnerProof q) codec q
  fromBytes : decodeEnvelopeFor 1 codec q bs = some envelope
  checked : Checked codec ctx envelope
  fromChecks : checkFrame codec ctx envelope = some checked
  jointAccepted : ctx.verifyJoint checked.statements envelope.inner.joint = true

/-- Byte-level entry point for the five-run specialization. -/
noncomputable def decodeChecked {Meta Key : Type} {q : ℕ} (codec : Interfaces Meta (InnerProof q))
    (ctx : Context Meta Key q) (bs : Bytes) : Option (VerifiedBytes codec ctx bs) := by
  classical
  exact match he : decodeEnvelopeFor 1 codec q bs with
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
    v.envelope.inner.standalone = [] := v.envelope.noStandaloneProofs

/-- A byte-decoded checked frame has the required five verifier statements and whole-run checks. -/
theorem VerifiedBytes.links {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs) :
    let st := v.checked.statements
    st 0 = ⟨v.checked.a.key, 1, v.checked.x.z0, v.envelope.midpoint0⟩ ∧
    st 1 = ⟨v.checked.a.key, 1, v.envelope.midpoint0, v.checked.x.zn⟩ ∧
    st 2 = ⟨v.checked.b.key, 1, v.checked.y.z0, v.envelope.midpoint1⟩ ∧
    st 3 = ⟨v.checked.b.key, 1, v.envelope.midpoint1, v.checked.y.zn⟩ ∧
    st 4 = ⟨ctx.interleaving.key, v.checked.z.steps.toNat, v.checked.z.z0, v.checked.z.zn⟩ ∧
    ClaimChecks ctx.digest v.checked.a v.checked.x ∧ ClaimChecks ctx.digest v.checked.b v.checked.y ∧
    ClaimChecks ctx.digest ctx.interleaving v.checked.z := v.checked.links

/-- The bytes decode to this exact nested proof and these exact two midpoints, with no trailing data. -/
theorem VerifiedBytes.consumes {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs) :
    ∃ outer b₀ b₁ piece b₂ b₃ b₄ b₅ b₆,
      readArray bs = some (outer, b₀) ∧ codec.ledgerFields b₀ = some (v.envelope.ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (1, b₃) ∧
      codec.innerProof b₃ = some (v.envelope.inner, b₄) ∧
      readMidpoints q b₄ = some ((v.envelope.midpoint0, v.envelope.midpoint1), b₅) ∧
      finishArray codec.skip piece 3 b₅ = some b₆ ∧ finishArray codec.skip outer 5 b₆ = some [] :=
  decodeEnvelopeFor_consumes 1 codec q bs v.envelope v.fromBytes

/-- The nested claims have the verifier's exact order and keys from the trusted resolver. -/
theorem VerifiedBytes.validated {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs) :
    v.envelope.inner.headers = [v.checked.h0, v.checked.h1] ∧
    v.envelope.inner.runs = [v.checked.x, v.checked.y, v.checked.z] ∧
    ctx.resolve v.checked.h0 = some v.checked.a ∧ ctx.resolve v.checked.h1 = some v.checked.b ∧
    Valid ctx v.envelope.ledger v.envelope.inner.methods v.checked.h0 v.checked.h1
      v.checked.a v.checked.b v.checked.x v.checked.y v.checked.z ∧
    ctx.verifyJoint v.checked.statements v.envelope.inner.joint = true :=
  ⟨v.checked.headers, v.checked.runs, v.checked.firstResolved, v.checked.secondResolved, v.checked.valid, v.jointAccepted⟩

end ProtogaLattice.Exec.IVC.PieceWire
