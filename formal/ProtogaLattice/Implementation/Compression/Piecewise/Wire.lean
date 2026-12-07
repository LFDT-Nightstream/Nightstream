import ProtogaLattice.Spec.Nebula.Memory.Pieces

/-!
# The experimental piecewise proof envelope

This models the outer CBOR array headers, version, two four-word canonical midpoints, extra fields,
and complete-input check in the five-run specialization. The first four `SubmittedProof` fields,
the nested `EncodedPglProof`, and generic CBOR value skipping are decoder interfaces: their
correctness, type checking, and consumption behavior are assumptions about the Rust dependency.
This model accepts definite and indefinite arrays and non-minimal unsigned encodings, as minicbor
does. It does not model proof bytes, the nested CBOR object, or the ledger's statement semantics.
-/

namespace ProtogaLattice.Exec.IVC.PieceWire

abbrev Bytes := List UInt8

inductive ArrayLength where
  | definite (n : ℕ)
  | indefinite
  deriving DecidableEq, Repr

/-- Big-endian CBOR integer argument of exactly `n` bytes. -/
def readBE : ℕ → Bytes → Option (ℕ × Bytes)
  | 0, bs => some (0, bs)
  | _ + 1, [] => none
  | n + 1, b :: bs => do
      let (tail, rest) ← readBE n bs
      pure (b.toNat * 256 ^ n + tail, rest)

/-- The five valid CBOR additional-information encodings. Non-minimal widths are accepted. -/
def readArg (ai : ℕ) (bs : Bytes) : Option (ℕ × Bytes) :=
  if ai < 24 then some (ai, bs)
  else if ai = 24 then readBE 1 bs
  else if ai = 25 then readBE 2 bs
  else if ai = 26 then readBE 4 bs
  else if ai = 27 then readBE 8 bs
  else none

def readUInt : Bytes → Option (ℕ × Bytes)
  | [] => none
  | b :: bs => if b.toNat < 32 then readArg b.toNat bs else none

def readArray : Bytes → Option (ArrayLength × Bytes)
  | [] => none
  | b :: bs =>
    if b.toNat = 159 then some (.indefinite, bs)
    else if 128 ≤ b.toNat ∧ b.toNat < 156 then do
      let (n, rest) ← readArg (b.toNat - 128) bs
      pure (.definite n, rest)
    else none

/-- A definite fixed array needs the given size; an indefinite one ends at a break. -/
def fixedArrayStart (n : ℕ) (bs : Bytes) : Option (Bool × Bytes) := do
  let (len, rest) ← readArray bs
  match len with
  | .definite m => if m = n then some (false, rest) else none
  | .indefinite => some (true, rest)

def fixedArrayEnd (indef : Bool) (bs : Bytes) : Option Bytes :=
  if indef then match bs with
    | b :: rest => if b.toNat = 255 then some rest else none
    | [] => none
  else some bs

def readFq (q : ℕ) (bs : Bytes) : Option (Fin q × Bytes) := do
  let (v, rest) ← readUInt bs
  if h : v < q then some (⟨v, h⟩, rest) else none

abbrev Digest (q : ℕ) := Fin 4 → Fin q

/-- A CBOR `[u64; 4]` with each value below the field modulus. -/
def readDigest (q : ℕ) (bs : Bytes) : Option (Digest q × Bytes) := do
  let (indef, bs) ← fixedArrayStart 4 bs
  let (a, bs) ← readFq q bs
  let (b, bs) ← readFq q bs
  let (c, bs) ← readFq q bs
  let (d, bs) ← readFq q bs
  let bs ← fixedArrayEnd indef bs
  pure (![a, b, c, d], bs)

/-- Exactly two midpoint digests: the five-fresh specialization of the Rust vector. -/
def readMidpoints (q : ℕ) (bs : Bytes) : Option ((Digest q × Digest q) × Bytes) := do
  let (indef, bs) ← fixedArrayStart 2 bs
  let (a, bs) ← readDigest q bs
  let (b, bs) ← readDigest q bs
  let bs ← fixedArrayEnd indef bs
  pure ((a, b), bs)

/-- The dependency's decoder for one arbitrary additional CBOR value. -/
abbrev Skip := Bytes → Option Bytes

def skipN (skip : Skip) : ℕ → Bytes → Option Bytes
  | 0, bs => some bs
  | n + 1, bs => do
    let rest ← skip bs
    skipN skip n rest

/-- Fuel is input length. A correct CBOR skip consumes at least one byte. -/
def skipIndef (skip : Skip) : ℕ → Bytes → Option Bytes
  | 0, _ => none
  | _ + 1, [] => none
  | fuel + 1, b :: bs =>
    if b.toNat = 255 then some bs
    else do
      let rest ← skip (b :: bs)
      skipIndef skip fuel rest

def finishArray (skip : Skip) (len : ArrayLength) (known : ℕ) (bs : Bytes) : Option Bytes :=
  match len with
  | .definite n => if known ≤ n then skipN skip (n - known) bs else none
  | .indefinite => skipIndef skip (bs.length + 1) bs

/-- Trusted interfaces for the first four ledger fields, the inner proof, and unknown values. -/
structure Interfaces (Meta Inner : Type) where
  ledgerFields : Bytes → Option (Meta × Bytes)
  innerProof : Bytes → Option (Inner × Bytes)
  skip : Skip
  standaloneEmpty : Inner → Bool

/-- A successfully decoded envelope carries the standalone-proof check. -/
structure Envelope (Meta Inner : Type) (codec : Interfaces Meta Inner) (q : ℕ) where
  ledger : Meta
  inner : Inner
  midpoint0 : Digest q
  midpoint1 : Digest q
  noStandalone : codec.standaloneEmpty inner = true

/-- The Rust decoder's outer framing, specialized to exactly two WASM midpoints. -/
def decodeEnvelope {Meta Inner : Type} (codec : Interfaces Meta Inner) (q : ℕ)
    (bs : Bytes) : Option (Envelope Meta Inner codec q) := do
  let (outer, bs) ← readArray bs
  let (ledger, bs) ← codec.ledgerFields bs
  let (piece, bs) ← readArray bs
  let (version, bs) ← readUInt bs
  if version ≠ 1 then none else do
    let (inner, bs) ← codec.innerProof bs
    if h : codec.standaloneEmpty inner = true then do
      let ((mid0, mid1), bs) ← readMidpoints q bs
      let bs ← finishArray codec.skip piece 3 bs
      let bs ← finishArray codec.skip outer 5 bs
      if bs = [] then some ⟨ledger, inner, mid0, mid1, h⟩ else none
    else none

/-- Every accepted envelope contains an explicitly decoded version 1 at the piece field. -/
theorem decodeEnvelope_version {Meta Inner : Type} (codec : Interfaces Meta Inner) (q : ℕ)
    (bs : Bytes) (e : Envelope Meta Inner codec q) (h : decodeEnvelope codec q bs = some e) :
    ∃ outer b₀ ledger b₁ piece b₂ b₃,
      readArray bs = some (outer, b₀) ∧ codec.ledgerFields b₀ = some (ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (1, b₃) := by
  unfold decodeEnvelope at h
  cases h₀ : readArray bs with
  | none => simp [h₀] at h
  | some p₀ =>
    rcases p₀ with ⟨outer, b₀⟩
    cases h₁ : codec.ledgerFields b₀ with
    | none => simp [h₀, h₁] at h
    | some p₁ =>
      rcases p₁ with ⟨ledger, b₁⟩
      cases h₂ : readArray b₁ with
      | none => simp [h₀, h₁, h₂] at h
      | some p₂ =>
        rcases p₂ with ⟨piece, b₂⟩
        cases h₃ : readUInt b₂ with
        | none => simp [h₀, h₁, h₂, h₃] at h
        | some p₃ =>
          rcases p₃ with ⟨version, b₃⟩
          by_cases hv : version = 1
          · subst version
            refine ⟨outer, b₀, ledger, b₁, piece, b₂, b₃, ?_, ?_, ?_, ?_⟩
            all_goals first | rfl | assumption
          · simp [h₀, h₁, h₂, h₃, hv] at h

set_option maxHeartbeats 1000000 in
/-- An accepted envelope contains the two returned midpoints and consumes the full input after
both arrays' extra fields. The callbacks are the explicitly trusted CBOR interfaces. -/
theorem decodeEnvelope_consumes {Meta Inner : Type} (codec : Interfaces Meta Inner) (q : ℕ)
    (bs : Bytes) (e : Envelope Meta Inner codec q) (h : decodeEnvelope codec q bs = some e) :
    ∃ outer b₀ b₁ piece b₂ b₃ b₄ b₅ b₆,
      readArray bs = some (outer, b₀) ∧ codec.ledgerFields b₀ = some (e.ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (1, b₃) ∧
      codec.innerProof b₃ = some (e.inner, b₄) ∧
      readMidpoints q b₄ = some ((e.midpoint0, e.midpoint1), b₅) ∧
      finishArray codec.skip piece 3 b₅ = some b₆ ∧ finishArray codec.skip outer 5 b₆ = some [] := by
  unfold decodeEnvelope at h
  cases h₀ : readArray bs with
  | none => simp [h₀] at h
  | some p₀ =>
    rcases p₀ with ⟨outer, b₀⟩
    cases h₁ : codec.ledgerFields b₀ with
    | none => simp [h₀, h₁] at h
    | some p₁ =>
      rcases p₁ with ⟨ledger, b₁⟩
      cases h₂ : readArray b₁ with
      | none => simp [h₀, h₁, h₂] at h
      | some p₂ =>
        rcases p₂ with ⟨piece, b₂⟩
        cases h₃ : readUInt b₂ with
        | none => simp [h₀, h₁, h₂, h₃] at h
        | some p₃ =>
          rcases p₃ with ⟨version, b₃⟩
          by_cases hv : version = 1
          · subst version
            cases h₄ : codec.innerProof b₃ with
            | none => simp [h₀, h₁, h₂, h₃, h₄] at h
            | some p₄ =>
              rcases p₄ with ⟨inner, b₄⟩
              by_cases hs : codec.standaloneEmpty inner = true
              · cases h₅ : readMidpoints q b₄ with
                | none => simp [h₀, h₁, h₂, h₃, h₄, hs, h₅] at h
                | some p₅ =>
                  rcases p₅ with ⟨⟨m₀, m₁⟩, b₅⟩
                  cases h₆ : finishArray codec.skip piece 3 b₅ with
                  | none => simp [h₀, h₁, h₂, h₃, h₄, hs, h₅, h₆] at h
                  | some b₆ =>
                    cases h₇ : finishArray codec.skip outer 5 b₆ with
                    | none => simp [h₀, h₁, h₂, h₃, h₄, hs, h₅, h₆, h₇] at h
                    | some b₇ =>
                      by_cases he : b₇ = []
                      · subst b₇
                        simp [h₀, h₁, h₂, h₃, h₄, hs, h₅, h₆, h₇] at h
                        cases h
                        refine ⟨outer, b₀, b₁, piece, b₂, b₃, b₄, b₅, b₆,
                          ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
                        all_goals first | rfl | assumption
                      · simp [h₀, h₁, h₂, h₃, h₄, hs, h₅, h₆, h₇, he] at h
              · simp [h₀, h₁, h₂, h₃, h₄, hs] at h
          · simp [h₀, h₁, h₂, h₃, hv] at h

/-- The nested decoder supplies these typed fields; its byte-level correctness is not assumed here. -/
structure Header (q : ℕ) where
  coroutine : UInt32
  program : Fin 4 → UInt64
  entry : UInt32
  profile : UInt8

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

structure Statement (Key : Type) (q : ℕ) where
  key : Key
  steps : ℕ
  z0 : Digest q
  zn : Digest q

/-- Rust's `claim_checks` except timestamp and root comparisons, which the wrapper derives from
these same carry words. The caller supplies the trusted digest function and start carry. -/
def ClaimChecks {Key : Type} {q : ℕ}
    (digest : List (Fin q) → (Fin 42 → Fin q) → Digest q) (start : Start Key q) (c : Claim q) : Prop :=
  start.initial.length = start.width ∧ c.finalState.length = start.width ∧
  c.z0 = digest start.initial start.initialCarry ∧ c.zn = digest c.finalState c.finalWords ∧
  (c.finalWords 1).val = start.segmentSteps ∧
  1 ≤ c.segments.toNat ∧ c.segments.toNat ≤ start.maxSegments ∧
  c.steps.toNat * start.blockSteps = c.segments.toNat * start.segmentSteps ∧
  (c.finalWords 0).val = c.segments.toNat

/-- The exact order built by `verify_pieces`; each pair shares one trusted key and midpoint. -/
def statements {Key : Type} {q : ℕ}
    (a b inter : Start Key q) (x y z : Claim q) (m0 m1 : Digest q) : Fin 5 → Statement Key q :=
  ![⟨a.key, 1, x.z0, m0⟩, ⟨a.key, 1, m0, x.zn⟩,
    ⟨b.key, 1, y.z0, m1⟩, ⟨b.key, 1, m1, y.zn⟩,
    ⟨inter.key, z.steps.toNat, z.z0, z.zn⟩]

/-- What the five ordered statements bind, independently of inner proof soundness. -/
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

/-- The original whole-run checks and the additional Medium-piece conditions. The transaction
predicate checks the terminal states and ledger/interleaving commitment. -/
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

/-- The native linked-create verifier's interleaving is one whole segment in one block. -/
theorem Checked.interleavingShape {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {e : Envelope Meta (InnerProof q) codec q} (c : Checked codec ctx e) :
    c.z.steps.toNat = 1 ∧ c.z.segments.toNat = 1 ∧ 0 < ctx.interleaving.blockSteps ∧
      ctx.interleaving.blockSteps = ctx.interleaving.segmentSteps := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, shape, _⟩ := c.valid
  exact shape

/-- Reproduce the shape/count checks and statement order of the five-run verifier. -/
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

/-- The ordered verifier statements for a checked envelope. -/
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

/-- Use the nested proof's actual standalone list for the Rust emptiness check. -/
def proofInterfaces {Meta : Type} {q : ℕ}
    (ledgerFields : Bytes → Option (Meta × Bytes))
    (innerProof : Bytes → Option (InnerProof q × Bytes)) (skip : Skip) : Interfaces Meta (InnerProof q) where
  ledgerFields := ledgerFields
  innerProof := innerProof
  skip := skip
  standaloneEmpty := fun proof => proof.standalone.isEmpty

/-- A proof-shaped inner value returned by these interfaces has no standalone proofs. -/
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
  fromBytes : decodeEnvelope codec q bs = some envelope
  checked : Checked codec ctx envelope
  fromChecks : checkFrame codec ctx envelope = some checked
  jointAccepted : ctx.verifyJoint checked.statements envelope.inner.joint = true

/-- Byte-level entry point for the five-run specialization. -/
noncomputable def decodeChecked {Meta Key : Type} {q : ℕ} (codec : Interfaces Meta (InnerProof q))
    (ctx : Context Meta Key q) (bs : Bytes) : Option (VerifiedBytes codec ctx bs) := by
  classical
  exact match he : decodeEnvelope codec q bs with
    | none => none
    | some e => match hc : checkFrame codec ctx e with
      | none => none
      | some c => if hj : ctx.verifyJoint c.statements e.inner.joint = true then
          some ⟨e, he, c, hc, hj⟩ else none

/-- The checked byte-level proof has no standalone proof payloads. -/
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

/-- Decoded bytes retain the concrete version-1 byte position and decoder interfaces. -/
theorem VerifiedBytes.version {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs) :
    ∃ outer b₀ ledger b₁ piece b₂ b₃,
      readArray bs = some (outer, b₀) ∧ codec.ledgerFields b₀ = some (ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (1, b₃) :=
  decodeEnvelope_version codec q bs v.envelope v.fromBytes

/-- The bytes decode to this exact nested proof and these exact two midpoints, with no trailing data. -/
theorem VerifiedBytes.consumes {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs) :
    ∃ outer b₀ b₁ piece b₂ b₃ b₄ b₅ b₆,
      readArray bs = some (outer, b₀) ∧ codec.ledgerFields b₀ = some (v.envelope.ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (1, b₃) ∧
      codec.innerProof b₃ = some (v.envelope.inner, b₄) ∧
      readMidpoints q b₄ = some ((v.envelope.midpoint0, v.envelope.midpoint1), b₅) ∧
      finishArray codec.skip piece 3 b₅ = some b₆ ∧ finishArray codec.skip outer 5 b₆ = some [] :=
  decodeEnvelope_consumes codec q bs v.envelope v.fromBytes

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

/-- Equal boundary digests bind both application state and all carry words, or exhibit a digest
collision. This does not assert digest injectivity. -/
theorem midpoint_carry_or_collision {E DigestType σ W State : Type} [CommRing E]
    (binding : Protocols.Memory.StateBinding E DigestType σ W State)
    (out in_ : σ × W) (mid : State)
    (hout : binding.digest out.1 out.2 = mid) (hin : binding.digest in_.1 in_.2 = mid) :
    out = in_ ∨ binding.Collision out in_ :=
  binding.eq_or_collision (hout.trans hin.symm)

/-- For both linked pairs, extracted boundary words agree in application and carry or collide. -/
theorem VerifiedBytes.carryLinks {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs)
    {E₀ D₀ σ₀ W₀ E₁ D₁ σ₁ W₁ : Type} [CommRing E₀] [CommRing E₁]
    (b₀ : Protocols.Memory.StateBinding E₀ D₀ σ₀ W₀ (Digest q))
    (b₁ : Protocols.Memory.StateBinding E₁ D₁ σ₁ W₁ (Digest q))
    (out₀ in₀ : σ₀ × W₀) (out₁ in₁ : σ₁ × W₁)
    (h₀ : b₀.digest out₀.1 out₀.2 = v.envelope.midpoint0)
    (h₀' : b₀.digest in₀.1 in₀.2 = v.envelope.midpoint0)
    (h₁ : b₁.digest out₁.1 out₁.2 = v.envelope.midpoint1)
    (h₁' : b₁.digest in₁.1 in₁.2 = v.envelope.midpoint1) :
    (out₀ = in₀ ∨ b₀.Collision out₀ in₀) ∧ (out₁ = in₁ ∨ b₁.Collision out₁ in₁) :=
  ⟨midpoint_carry_or_collision b₀ out₀ in₀ v.envelope.midpoint0 h₀ h₀',
    midpoint_carry_or_collision b₁ out₁ in₁ v.envelope.midpoint1 h₁ h₁'⟩

/-- Every midpoint word accepted by the parser is a canonical field element. -/
theorem VerifiedBytes.midpointsCanonical {Meta Key : Type} {q : ℕ} {codec : Interfaces Meta (InnerProof q)}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes codec ctx bs) :
    ∀ i, (v.envelope.midpoint0 i).val < q ∧ (v.envelope.midpoint1 i).val < q :=
  fun i => ⟨(v.envelope.midpoint0 i).isLt, (v.envelope.midpoint1 i).isLt⟩

end ProtogaLattice.Exec.IVC.PieceWire
