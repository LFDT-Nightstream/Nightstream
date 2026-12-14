import Mathlib.Data.Fin.VecNotation

/-!
# The linked create's proof envelope

This models the outer CBOR array headers, the version, two four-word canonical midpoints, extra
fields and the complete-input check of the linked create's proof. Its nested proof, the ledger
fields and generic CBOR value skipping are decoder interfaces: their correctness, type checking and
consumption behavior are assumptions about the Rust dependency. This model accepts definite and
indefinite arrays and non-minimal unsigned encodings, as minicbor does. It does not model proof
bytes, the nested CBOR object, or the ledger's statement semantics. The envelope is version 2, the
whole-run format (`PiecewiseProof::VERSION` in `crates/pgl-starstream/src/live/pieces.rs`); the
checked whole-run frame is `RunWire.VerifiedBytes`.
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

/-- Exactly two midpoint digests, as the linked create carries. -/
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

/-- The Rust decoder's outer framing, with exactly two WASM midpoints. -/
def decodeEnvelopeFor (expected : ℕ) {Meta Inner : Type} (codec : Interfaces Meta Inner) (q : ℕ)
    (bs : Bytes) : Option (Envelope Meta Inner codec q) := do
  let (outer, bs) ← readArray bs
  let (ledger, bs) ← codec.ledgerFields bs
  let (piece, bs) ← readArray bs
  let (version, bs) ← readUInt bs
  if version ≠ expected then none else do
    let (inner, bs) ← codec.innerProof bs
    if h : codec.standaloneEmpty inner = true then do
      let ((mid0, mid1), bs) ← readMidpoints q bs
      let bs ← finishArray codec.skip piece 3 bs
      let bs ← finishArray codec.skip outer 5 bs
      if bs = [] then some ⟨ledger, inner, mid0, mid1, h⟩ else none
    else none

set_option maxHeartbeats 1000000 in
/-- An accepted envelope contains the two returned midpoints and consumes the full input after
both arrays' extra fields. The callbacks are the explicitly trusted CBOR interfaces. -/
theorem decodeEnvelopeFor_consumes (expected : ℕ) {Meta Inner : Type} (codec : Interfaces Meta Inner) (q : ℕ)
    (bs : Bytes) (e : Envelope Meta Inner codec q) (h : decodeEnvelopeFor expected codec q bs = some e) :
    ∃ outer b₀ b₁ piece b₂ b₃ b₄ b₅ b₆,
      readArray bs = some (outer, b₀) ∧ codec.ledgerFields b₀ = some (e.ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (expected, b₃) ∧
      codec.innerProof b₃ = some (e.inner, b₄) ∧
      readMidpoints q b₄ = some ((e.midpoint0, e.midpoint1), b₅) ∧
      finishArray codec.skip piece 3 b₅ = some b₆ ∧ finishArray codec.skip outer 5 b₆ = some [] := by
  unfold decodeEnvelopeFor at h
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
          by_cases hv : version = expected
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

/-- The version 2 decoder for the whole-run frame. -/
def decodeEnvelope {Meta Inner : Type} (codec : Interfaces Meta Inner) (q : ℕ)
    (bs : Bytes) : Option (Envelope Meta Inner codec q) :=
  decodeEnvelopeFor 2 codec q bs

/-- An accepted envelope contains the two returned midpoints and consumes the full input after
both arrays' extra fields. The callbacks are the explicitly trusted CBOR interfaces. -/
theorem decodeEnvelope_consumes {Meta Inner : Type} (codec : Interfaces Meta Inner) (q : ℕ)
    (bs : Bytes) (e : Envelope Meta Inner codec q) (h : decodeEnvelope codec q bs = some e) :
    ∃ outer b₀ b₁ piece b₂ b₃ b₄ b₅ b₆,
      readArray bs = some (outer, b₀) ∧ codec.ledgerFields b₀ = some (e.ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (2, b₃) ∧
      codec.innerProof b₃ = some (e.inner, b₄) ∧
      readMidpoints q b₄ = some ((e.midpoint0, e.midpoint1), b₅) ∧
      finishArray codec.skip piece 3 b₅ = some b₆ ∧ finishArray codec.skip outer 5 b₆ = some [] :=
  decodeEnvelopeFor_consumes 2 codec q bs e h

/-- Every accepted envelope contains an explicitly decoded version 2 at the piece field. -/
theorem decodeEnvelope_version {Meta Inner : Type} (codec : Interfaces Meta Inner) (q : ℕ)
    (bs : Bytes) (e : Envelope Meta Inner codec q) (h : decodeEnvelope codec q bs = some e) :
    ∃ outer b₀ ledger b₁ piece b₂ b₃,
      readArray bs = some (outer, b₀) ∧ codec.ledgerFields b₀ = some (ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (2, b₃) := by
  obtain ⟨outer, b₀, b₁, piece, b₂, b₃, _, _, _, h₀, h₁, h₂, h₃, _⟩ :=
    decodeEnvelope_consumes codec q bs e h
  exact ⟨outer, b₀, e.ledger, b₁, piece, b₂, b₃, h₀, h₁, h₂, h₃⟩

/-- The nested decoder supplies these typed fields; its byte-level correctness is not assumed here. -/
structure Header (q : ℕ) where
  coroutine : UInt32
  program : Fin 4 → UInt64
  entry : UInt32
  profile : UInt8

/-- One IVC statement of a compressed create: a key, a step count and the two endpoints. -/
structure Statement (Key : Type) (q : ℕ) where
  key : Key
  steps : ℕ
  z0 : Digest q
  zn : Digest q

end ProtogaLattice.Exec.IVC.PieceWire
