import ProtogaLattice.Implementation.Compression.Argument.Codec
import ProtogaLattice.Implementation.Folding.Lane.KeyCodec

/-!
# Process-boundary wire envelopes: header framing and kinds 3 and 13

`crates/protogalattice/src/support/wire.rs` frames each value that crosses a process boundary as
`b"PGL" ‖ kind ‖ version ‖ body`.
`Kind` lists the active kinds `3, 11, 12, 13, 14, 15, 17`.
`Kind.retired` lists `1, 2, 4, …, 10, 16`, which no decoder reads.

`decodeEnvelope` reads the header of any active kind at a version some decoder of that kind takes.
`openEnvelope` is `Reader::versioned`, `readCanonical` is `Reader::take` followed by a canonical
decode, and `finish` is `Reader::end`.
`parseCommitment` is `Commitment::from_bytes` (kind 3, version 1, `κ` ring elements as
`RqC.encodeVec`).
`parseLaneBundle` is `LaneBundle::from_bytes` (kind 13 at the key's protocol version): the output
state's `w` canonical words, `κ` ring elements, then exactly `proofLen` proof bytes, which the step
verifier checks.
Each parser returns the `FormatError` Rust returns, in Rust's order of checks.

`decodeCommitment_exact` and `decodeLaneBundle_exact` state that a decoder accepts exactly the
encodings.
The rejection theorems name truncation, trailing bytes, a wrong kind or version, and a word `≥ q`.
`laneKey_header` states that the kind 11 codec `Exec.LaneKey.encode` opens with this header.

Not modeled: `FormatError::Invalid`, which neither decoder returns, and the `usize` overflow checks
on `n * 8`, which a key's sizes never reach.
-/

namespace ProtogaLattice.Exec.WireEnvelope

open LaneAccCodec (Fixed ringWord)
open IVC.Lane.CompressedArgument (Bytes word)

/-- `Kind` in `support/wire.rs`. -/
inductive Kind where
  | commitment
  | laneKey
  | laneAccumulator
  | laneBundle
  | laneFinalProof
  | compressedFinalProof
  | factoredFreshProof
  deriving DecidableEq, Repr

namespace Kind

def byte : Kind → UInt8
  | .commitment => 3
  | .laneKey => 11
  | .laneAccumulator => 12
  | .laneBundle => 13
  | .laneFinalProof => 14
  | .compressedFinalProof => 15
  | .factoredFreshProof => 17

def active : List Kind :=
  [.commitment, .laneKey, .laneAccumulator, .laneBundle, .laneFinalProof, .compressedFinalProof,
    .factoredFreshProof]

def ofByte (b : UInt8) : Option Kind :=
  active.find? fun kind => decide (kind.byte = b)

def retired : List UInt8 := [1, 2, 4, 5, 6, 7, 8, 9, 10, 16]

/-- The versions some decoder of the kind reads: `1` for `Commitment`, `1` to `4` for `LaneKey`,
and the protocol's `1` or `2` for the others. -/
def takes : Kind → UInt8 → Bool
  | .commitment, v => v == 1
  | .laneKey, v => v == 1 || v == 2 || v == 3 || v == 4
  | _, v => v == 1 || v == 2

theorem ofByte_byte (kind : Kind) : ofByte kind.byte = some kind := by
  cases kind <;> rfl

theorem byte_of_ofByte {b : UInt8} {kind : Kind} (found : ofByte b = some kind) : kind.byte = b := by
  unfold ofByte at found
  have h := List.find?_some found
  exact of_decide_eq_true h

theorem byte_injective {a b : Kind} (same : a.byte = b.byte) : a = b :=
  Option.some.inj ((ofByte_byte a).symm.trans ((congrArg ofByte same).trans (ofByte_byte b)))

theorem ofByte_retired : ∀ b ∈ retired, ofByte b = none := by
  decide

end Kind

/-! ## The header -/

def magic : Bytes := [80, 71, 76]

/-- `Writer::versioned`, then the body. -/
def encodeEnvelope (kind : Kind) (version : UInt8) (body : Bytes) : Bytes :=
  80 :: 71 :: 76 :: kind.byte :: version :: body

def decodeEnvelope : Bytes → Option (Kind × UInt8 × Bytes)
  | m₀ :: m₁ :: m₂ :: k :: v :: body =>
    if [m₀, m₁, m₂] = magic then
      (Kind.ofByte k).bind fun kind => if kind.takes v then some (kind, v, body) else none
    else none
  | _ => none

theorem decodeEnvelope_cons (m₀ m₁ m₂ k v : UInt8) (body : Bytes) :
    decodeEnvelope (m₀ :: m₁ :: m₂ :: k :: v :: body) =
      if [m₀, m₁, m₂] = magic then
        (Kind.ofByte k).bind fun kind => if kind.takes v then some (kind, v, body) else none
      else none :=
  rfl

theorem decodeEnvelope_short {bs : Bytes} (short : bs.length < 5) : decodeEnvelope bs = none := by
  rcases bs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, rest⟩⟩⟩⟩⟩
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · have long : (a :: b :: c :: d :: e :: rest).length = rest.length + 5 := rfl
    omega

theorem decodeEnvelope_bad_magic {bs : Bytes} (bad : bs.take 3 ≠ magic) :
    decodeEnvelope bs = none := by
  rcases bs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, rest⟩⟩⟩⟩⟩
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · exact (decodeEnvelope_cons a b c d e rest).trans (ite_eq_right bad)

theorem decodeEnvelope_unknown_kind {k : UInt8} (unknown : Kind.ofByte k = none)
    (m₀ m₁ m₂ v : UInt8) (body : Bytes) :
    decodeEnvelope (m₀ :: m₁ :: m₂ :: k :: v :: body) = none := by
  rw [decodeEnvelope_cons, unknown]
  split <;> rfl

theorem decodeEnvelope_eq_some_iff (bs : Bytes) (kind : Kind) (version : UInt8) (body : Bytes) :
    decodeEnvelope bs = some (kind, version, body) ↔
      bs = encodeEnvelope kind version body ∧ kind.takes version = true := by
  constructor
  · intro h
    rcases bs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, rest⟩⟩⟩⟩⟩
    · cases h
    · cases h
    · cases h
    · cases h
    · cases h
    · rw [decodeEnvelope_cons] at h
      by_cases hm : [a, b, c] = magic
      · rw [ite_eq_left hm] at h
        obtain ⟨found, hk, hv⟩ := Option.bind_eq_some_iff.mp h
        by_cases ht : found.takes e = true
        · have same : (found, e, rest) = (kind, version, body) :=
            Option.some.inj ((ite_eq_left ht).symm.trans hv)
          obtain ⟨h₁, h₂⟩ := Prod.mk.inj same
          obtain ⟨h₃, h₄⟩ := Prod.mk.inj h₂
          rw [h₁] at hk ht
          rw [h₃] at ht
          refine ⟨?_, ht⟩
          rw [← h₃, ← h₄, ← Kind.byte_of_ofByte hk]
          exact congrArg (fun l => l ++ kind.byte :: e :: rest) hm
        · cases (ite_eq_right ht).symm.trans hv
      · rw [ite_eq_right hm] at h
        cases h
  · rintro ⟨rfl, ht⟩
    have hm : [(80 : UInt8), 71, 76] = magic := rfl
    rw [encodeEnvelope, decodeEnvelope_cons, ite_eq_left hm, Kind.ofByte_byte]
    show (if kind.takes version = true then some (kind, version, body) else none) =
      some (kind, version, body)
    exact ite_eq_left ht

theorem decodeEnvelope_encodeEnvelope (kind : Kind) (version : UInt8) (body : Bytes)
    (valid : kind.takes version = true) :
    decodeEnvelope (encodeEnvelope kind version body) = some (kind, version, body) :=
  (decodeEnvelope_eq_some_iff _ kind version body).mpr ⟨rfl, valid⟩

theorem envelope_disjoint_kinds {k₁ k₂ : Kind} {v₁ v₂ : UInt8} {b₁ b₂ : Bytes}
    (same : encodeEnvelope k₁ v₁ b₁ = encodeEnvelope k₂ v₂ b₂) : k₁ = k₂ ∧ v₁ = v₂ ∧ b₁ = b₂ := by
  have bytes : (80 : UInt8) :: 71 :: 76 :: k₁.byte :: v₁ :: b₁ =
      80 :: 71 :: 76 :: k₂.byte :: v₂ :: b₂ := same
  have t₁ := (List.cons.inj bytes).2
  have t₂ := (List.cons.inj t₁).2
  have t₃ := (List.cons.inj t₂).2
  obtain ⟨hk, t₄⟩ := List.cons.inj t₃
  obtain ⟨hv, hb⟩ := List.cons.inj t₄
  exact ⟨Kind.byte_injective hk, hv, hb⟩

theorem decodeEnvelope_rejects_retired :
    (∀ k ∈ Kind.retired, ∀ (m₀ m₁ m₂ v : UInt8) (body : Bytes),
      decodeEnvelope (m₀ :: m₁ :: m₂ :: k :: v :: body) = none) ∧
    (∀ bs : Bytes, bs.take 3 ≠ magic → decodeEnvelope bs = none) ∧
    ∀ bs : Bytes, bs.length < 5 → decodeEnvelope bs = none :=
  ⟨fun k old m₀ m₁ m₂ v body =>
      decodeEnvelope_unknown_kind (Kind.ofByte_retired k old) m₀ m₁ m₂ v body,
    fun _ bad => decodeEnvelope_bad_magic bad, fun _ short => decodeEnvelope_short short⟩

theorem length_encodeEnvelope (kind : Kind) (version : UInt8) (body : Bytes) :
    (encodeEnvelope kind version body).length = body.length + 5 :=
  rfl

/-! ## Decode errors -/

/-- `FormatError` in `support/wire.rs`, without `Invalid`. -/
inductive FormatError where
  | header
  | version (found : UInt8)
  | length
  | nonCanonical
  deriving DecidableEq, Repr

theorem bind_eq_ok_iff {α β : Type} (x : Except FormatError α) (f : α → Except FormatError β)
    (b : β) : x.bind f = Except.ok b ↔ ∃ a, x = Except.ok a ∧ f a = Except.ok b := by
  cases x with
  | error _ =>
    constructor
    · intro h
      cases h
    · rintro ⟨_, h, _⟩
      cases h
  | ok a =>
    constructor
    · intro h
      exact ⟨a, rfl, h⟩
    · rintro ⟨_, h₁, h₂⟩
      cases h₁
      exact h₂

theorem toOption_eq_some_iff {α : Type} (x : Except FormatError α) (a : α) :
    x.toOption = some a ↔ x = Except.ok a := by
  cases x with
  | error _ =>
    constructor
    · intro h
      cases h
    · intro h
      cases h
  | ok b =>
    constructor
    · intro h
      exact congrArg Except.ok (Option.some.inj h)
    · intro h
      exact congrArg some (Except.ok.inj h)

/-- `Reader::versioned`: the body of a `kind` envelope at `version`. -/
def openEnvelope (kind : Kind) (version : UInt8) : Bytes → Except FormatError Bytes
  | m₀ :: m₁ :: m₂ :: k :: v :: body =>
    if [m₀, m₁, m₂] = magic ∧ k = kind.byte then
      if v = version then Except.ok body else Except.error (FormatError.version v)
    else Except.error FormatError.header
  | _ => Except.error FormatError.header

theorem openEnvelope_cons (kind : Kind) (version m₀ m₁ m₂ k v : UInt8) (body : Bytes) :
    openEnvelope kind version (m₀ :: m₁ :: m₂ :: k :: v :: body) =
      if [m₀, m₁, m₂] = magic ∧ k = kind.byte then
        if v = version then Except.ok body else Except.error (FormatError.version v)
      else Except.error FormatError.header :=
  rfl

theorem openEnvelope_eq_ok_iff (kind : Kind) (version : UInt8) (bs body : Bytes) :
    openEnvelope kind version bs = Except.ok body ↔ bs = encodeEnvelope kind version body := by
  constructor
  · intro h
    rcases bs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, rest⟩⟩⟩⟩⟩
    · cases h
    · cases h
    · cases h
    · cases h
    · cases h
    · rw [openEnvelope_cons] at h
      by_cases hm : [a, b, c] = magic ∧ d = kind.byte
      · rw [ite_eq_left hm] at h
        by_cases hv : e = version
        · rw [ite_eq_left hv] at h
          rw [← Except.ok.inj h, ← hv, hm.2]
          exact congrArg (fun l => l ++ kind.byte :: e :: rest) hm.1
        · rw [ite_eq_right hv] at h
          cases h
      · rw [ite_eq_right hm] at h
        cases h
  · rintro rfl
    have hm : [(80 : UInt8), 71, 76] = magic ∧ kind.byte = kind.byte := ⟨rfl, rfl⟩
    have hv : version = version := rfl
    rw [encodeEnvelope, openEnvelope_cons, ite_eq_left hm, ite_eq_left hv]

theorem openEnvelope_iff_decodeEnvelope (kind : Kind) (version : UInt8) (bs body : Bytes)
    (valid : kind.takes version = true) :
    openEnvelope kind version bs = Except.ok body ↔
      decodeEnvelope bs = some (kind, version, body) :=
  ⟨fun h => (decodeEnvelope_eq_some_iff bs kind version body).mpr
      ⟨(openEnvelope_eq_ok_iff kind version bs body).mp h, valid⟩,
    fun h => (openEnvelope_eq_ok_iff kind version bs body).mpr
      ((decodeEnvelope_eq_some_iff bs kind version body).mp h).1⟩

/-! ## Canonical fields -/

def canonicalOr {α : Type} (tail : Bytes) : Option α → Except FormatError (α × Bytes)
  | some a => Except.ok (a, tail)
  | none => Except.error FormatError.nonCanonical

/-- `Reader::take` of the field's width, then its canonical decode (`Reader::words`,
`Reader::rings`). -/
def readCanonical {α : Type} (f : Fixed α) (bs : Bytes) : Except FormatError (α × Bytes) :=
  if bs.length < f.width then Except.error FormatError.length
  else canonicalOr (bs.drop f.width) (f.decode (bs.take f.width))

/-- `Reader::end`. -/
def finish {α : Type} : α × Bytes → Except FormatError α
  | (a, []) => Except.ok a
  | (_, _ :: _) => Except.error FormatError.length

theorem canonicalOr_eq_ok_iff {α : Type} (tail : Bytes) (o : Option α) (p : α × Bytes) :
    canonicalOr tail o = Except.ok p ↔ o = some p.1 ∧ tail = p.2 := by
  rcases p with ⟨a, rest⟩
  cases o with
  | none =>
    constructor
    · intro h
      cases h
    · rintro ⟨h, _⟩
      cases h
  | some x =>
    constructor
    · intro h
      have same : (x, tail) = (a, rest) := Except.ok.inj h
      exact ⟨congrArg (fun r => some r.1) same, congrArg Prod.snd same⟩
    · rintro ⟨h₁, h₂⟩
      have first : x = a := Option.some.inj h₁
      have second : tail = rest := h₂
      subst first second
      rfl

theorem canonicalOr_eq_error_iff {α : Type} (tail : Bytes) (o : Option α) (e : FormatError) :
    canonicalOr tail o = Except.error e ↔ o = none ∧ e = FormatError.nonCanonical := by
  cases o with
  | none =>
    constructor
    · intro h
      exact ⟨rfl, (Except.error.inj h).symm⟩
    · rintro ⟨_, h⟩
      exact congrArg Except.error h.symm
  | some _ =>
    constructor
    · intro h
      cases h
    · rintro ⟨h, _⟩
      cases h

theorem readCanonical_eq_ok_iff {α : Type} (f : Fixed α) (bs : Bytes) (p : α × Bytes) :
    readCanonical f bs = Except.ok p ↔ bs = f.encode p.1 ++ p.2 := by
  constructor
  · intro h
    unfold readCanonical at h
    by_cases short : bs.length < f.width
    · rw [ite_eq_left short] at h
      cases h
    · rw [ite_eq_right short] at h
      obtain ⟨hd, ht⟩ := (canonicalOr_eq_ok_iff _ _ _).mp h
      rw [← ht, (f.canonical _ _).mp hd]
      exact (List.take_append_drop f.width bs).symm
  · rintro rfl
    have long : ¬ (f.encode p.1 ++ p.2).length < f.width := by
      rw [List.length_append, f.size]
      omega
    unfold readCanonical
    rw [ite_eq_right long, List.take_left' (l₁ := f.encode p.1) (l₂ := p.2) (f.size p.1),
      List.drop_left' (l₁ := f.encode p.1) (l₂ := p.2) (f.size p.1)]
    exact (canonicalOr_eq_ok_iff _ _ _).mpr ⟨(f.canonical _ _).mpr rfl, rfl⟩

theorem readCanonical_eq_error_iff {α : Type} (f : Fixed α) (bs : Bytes) (e : FormatError) :
    readCanonical f bs = Except.error e ↔
      (bs.length < f.width ∧ e = FormatError.length) ∨
      (f.width ≤ bs.length ∧ f.decode (bs.take f.width) = none ∧
        e = FormatError.nonCanonical) := by
  unfold readCanonical
  by_cases short : bs.length < f.width
  · rw [ite_eq_left short]
    constructor
    · intro h
      exact Or.inl ⟨short, (Except.error.inj h).symm⟩
    · rintro (⟨_, rfl⟩ | ⟨long, _⟩)
      · rfl
      · exact absurd short (Nat.not_lt.mpr long)
  · rw [ite_eq_right short, canonicalOr_eq_error_iff]
    constructor
    · intro h
      exact Or.inr ⟨Nat.le_of_not_lt short, h⟩
    · rintro (⟨s, _⟩ | ⟨_, h⟩)
      · exact absurd s short
      · exact h

theorem finish_eq_ok_iff {α : Type} (p : α × Bytes) (a : α) :
    finish p = Except.ok a ↔ p = (a, []) := by
  rcases p with ⟨x, _ | ⟨b, rest⟩⟩
  · constructor
    · intro h
      exact congrArg (fun y => (y, ([] : Bytes))) (Except.ok.inj h)
    · intro h
      exact congrArg Except.ok (congrArg Prod.fst h)
  · constructor
    · intro h
      cases h
    · intro h
      have tail : b :: rest = [] := congrArg Prod.snd h
      cases tail

/-- A run of fields read front to back: its bytes, its reader and the reader's exactness. -/
structure Segment (α : Type) where
  width : ℕ
  encode : α → Bytes
  read : Bytes → Except FormatError (α × Bytes)
  size : ∀ a : α, (encode a).length = width
  spec : ∀ (bs : Bytes) (p : α × Bytes), read bs = Except.ok p ↔ bs = encode p.1 ++ p.2

def Segment.ofFixed {α : Type} (f : Fixed α) : Segment α where
  width := f.width
  encode := f.encode
  read := readCanonical f
  size := f.size
  spec := readCanonical_eq_ok_iff f

def Segment.seq {α β : Type} (a : Segment α) (b : Segment β) : Segment (α × β) where
  width := a.width + b.width
  encode p := a.encode p.1 ++ b.encode p.2
  read bs := (a.read bs).bind fun x => (b.read x.2).bind fun y => Except.ok ((x.1, y.1), y.2)
  size p := by
    show (a.encode p.1 ++ b.encode p.2).length = a.width + b.width
    rw [List.length_append, a.size, b.size]
  spec bs p := by
    constructor
    · intro h
      obtain ⟨x, hx, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain ⟨y, hy, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      have e₁ : bs = a.encode x.1 ++ x.2 := (a.spec bs x).mp hx
      have e₂ : x.2 = b.encode y.1 ++ y.2 := (b.spec x.2 y).mp hy
      have hp := Except.ok.inj h
      subst hp
      exact (e₁.trans (congrArg (fun t => a.encode x.1 ++ t) e₂)).trans
        (List.append_assoc ..).symm
    · intro h
      refine (bind_eq_ok_iff _ _ _).mpr
        ⟨(p.1.1, b.encode p.1.2 ++ p.2), (a.spec _ _).mpr ?_, ?_⟩
      · exact h.trans (List.append_assoc ..)
      · exact (bind_eq_ok_iff _ _ _).mpr ⟨(p.1.2, p.2), (b.spec _ _).mpr rfl, rfl⟩

/-! ## Enveloped values -/

def encodeWith {α : Type} (kind : Kind) (version : UInt8) (s : Segment α) (a : α) : Bytes :=
  encodeEnvelope kind version (s.encode a)

def parseWith {α : Type} (kind : Kind) (version : UInt8) (s : Segment α) (bs : Bytes) :
    Except FormatError α :=
  (openEnvelope kind version bs).bind fun body => (s.read body).bind finish

def decodeWith {α : Type} (kind : Kind) (version : UInt8) (s : Segment α) (bs : Bytes) : Option α :=
  (parseWith kind version s bs).toOption

theorem parseWith_eq_ok_iff {α : Type} (kind : Kind) (version : UInt8) (s : Segment α)
    (bs : Bytes) (a : α) :
    parseWith kind version s bs = Except.ok a ↔ bs = encodeWith kind version s a := by
  unfold parseWith
  constructor
  · intro h
    obtain ⟨body, hOpen, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨p, hRead, hEnd⟩ := (bind_eq_ok_iff _ _ _).mp h
    rw [(finish_eq_ok_iff p a).mp hEnd] at hRead
    have whole : body = s.encode a := ((s.spec body (a, [])).mp hRead).trans (List.append_nil ..)
    exact ((openEnvelope_eq_ok_iff kind version bs body).mp hOpen).trans
      (congrArg (encodeEnvelope kind version) whole)
  · intro h
    exact (bind_eq_ok_iff _ _ _).mpr
      ⟨s.encode a, (openEnvelope_eq_ok_iff kind version bs _).mpr h,
        (bind_eq_ok_iff _ _ _).mpr
          ⟨(a, []), (s.spec _ _).mpr (List.append_nil ..).symm, rfl⟩⟩

theorem decodeWith_eq_some_iff {α : Type} (kind : Kind) (version : UInt8) (s : Segment α)
    (bs : Bytes) (a : α) :
    decodeWith kind version s bs = some a ↔ bs = encodeWith kind version s a :=
  (toOption_eq_some_iff (parseWith kind version s bs) a).trans
    (parseWith_eq_ok_iff kind version s bs a)

theorem length_encodeWith {α : Type} (kind : Kind) (version : UInt8) (s : Segment α) (a : α) :
    (encodeWith kind version s a).length = s.width + 5 :=
  (length_encodeEnvelope kind version (s.encode a)).trans (congrArg (fun n => n + 5) (s.size a))

theorem decodeWith_wrong_length {α : Type} (kind : Kind) (version : UInt8) (s : Segment α)
    {bs : Bytes} (wrong : bs.length ≠ s.width + 5) : decodeWith kind version s bs = none :=
  Option.eq_none_iff_forall_ne_some.mpr fun a h =>
    wrong ((congrArg List.length ((decodeWith_eq_some_iff kind version s bs a).mp h)).trans
      (length_encodeWith kind version s a))

theorem decodeWith_wrong_header {α : Type} (kind : Kind) (version : UInt8) (s : Segment α)
    {found : Kind} {v : UInt8} (body : Bytes) (wrong : found ≠ kind ∨ v ≠ version) :
    decodeWith kind version s (encodeEnvelope found v body) = none :=
  Option.eq_none_iff_forall_ne_some.mpr fun a h =>
    have same := envelope_disjoint_kinds ((decodeWith_eq_some_iff kind version s _ a).mp h)
    wrong.elim (fun hk => hk same.1) (fun hv => hv same.2.1)

/-! ## Words at or above `q` -/

theorem decodeCoeff_eq_none {q : ℕ} {chunk : Bytes} (big : q ≤ wordValue chunk) :
    decodeCoeff q chunk = none := by
  unfold decodeCoeff
  exact dite_eq_right fun h => Nat.not_lt.mpr big h.2

theorem decodeFn_eq_none {α : Type} (dec : Bytes → Option α) (width : ℕ)
    (sized : ∀ (bs : Bytes) (a : α), dec bs = some a → bs.length = width) (n : ℕ) (bs : Bytes)
    (i : Fin n) (bad : dec ((bs.drop (i.val * width)).take width) = none) :
    decodeFn width dec n bs = none :=
  Option.eq_none_iff_forall_ne_some.mpr fun v h => by
    obtain ⟨x, hx⟩ := ((decodeFn_isSome_iff dec width sized n bs).mp ⟨v, h⟩).2 i
    cases bad.symm.trans hx

/-! ## Kind 3 and kind 13 -/

abbrev Word := Fin Params.v1Modulus
abbrev RingElement := RqC Params.v1Modulus 64
abbrev Commitment (κ : ℕ) := Fin κ → RingElement
abbrev Opaque (n : ℕ) := {bs : Bytes // bs.length = n}

/-- `Body` in `folding/transcript/bundle.rs`: the output state, the fresh commitment and the
proof's bytes. -/
abbrev Bundle (w κ proofLen : ℕ) := (Fin w → Word) × Commitment κ × Opaque proofLen

def stateWords (w : ℕ) : Fixed (Fin w → Word) := word.vector w

def commitmentBody (κ : ℕ) : Fixed (Commitment κ) :=
  (ringWord (N := 64) (by decide : Params.v1Modulus ≤ 2 ^ 64)).vector κ

def decodeOpaque (n : ℕ) (bs : Bytes) : Option (Opaque n) :=
  if h : bs.length = n then some ⟨bs, h⟩ else none

theorem decodeOpaque_eq_some_iff (n : ℕ) (bs : Bytes) (p : Opaque n) :
    decodeOpaque n bs = some p ↔ p.val = bs := by
  unfold decodeOpaque
  by_cases len : bs.length = n
  · rw [dite_eq_left len]
    constructor
    · intro h
      exact (congrArg Subtype.val (Option.some.inj h)).symm
    · intro h
      subst h
      exact Eq.refl (some p)
  · rw [dite_eq_right len]
    constructor
    · intro h
      cases h
    · intro h
      exact absurd ((congrArg List.length h).symm.trans p.property) len

def opaqueBytes (n : ℕ) : Fixed (Opaque n) :=
  ⟨n, Subtype.val, decodeOpaque n, fun p => p.property, decodeOpaque_eq_some_iff n⟩

theorem commitmentBody_encode {κ : ℕ} (cm : Commitment κ) :
    (commitmentBody κ).encode cm = RqC.encodeVec cm :=
  rfl

theorem stateWords_decode_eq_none {w : ℕ} {region : Bytes} (i : Fin w)
    (big : Params.v1Modulus ≤ wordValue ((region.drop (i.val * 8)).take 8)) :
    (stateWords w).decode region = none :=
  decodeFn_eq_none (decodeCoeff Params.v1Modulus) 8 (fun _ _ => length_of_decodeCoeff) w region i
    (decodeCoeff_eq_none big)

theorem commitmentBody_decode_eq_none {κ : ℕ} {region : Bytes} (j : Fin κ) (i : Fin 64)
    (big : Params.v1Modulus ≤
      wordValue ((((region.drop (j.val * (8 * 64))).take (8 * 64)).drop (i.val * 8)).take 8)) :
    (commitmentBody κ).decode region = none := by
  have words : decodeFn 8 (decodeCoeff Params.v1Modulus) 64
      ((region.drop (j.val * (8 * 64))).take (8 * 64)) = none :=
    decodeFn_eq_none (decodeCoeff Params.v1Modulus) 8 (fun _ _ => length_of_decodeCoeff) 64 _ i
      (decodeCoeff_eq_none big)
  have element : RqC.decode (q := Params.v1Modulus) (N := 64)
      ((region.drop (j.val * (8 * 64))).take (8 * 64)) = none :=
    Option.map_eq_none_iff.mpr words
  exact decodeFn_eq_none (RqC.decode (q := Params.v1Modulus) (N := 64)) (8 * 64)
    (fun bs x h => ((RqC.decode_isSome_iff bs).mp ⟨x, h⟩).1) κ region j element

def commitmentSegment (κ : ℕ) : Segment (Commitment κ) :=
  Segment.ofFixed (commitmentBody κ)

def bundleSegment (w κ proofLen : ℕ) : Segment (Bundle w κ proofLen) :=
  (Segment.ofFixed (stateWords w)).seq
    ((Segment.ofFixed (commitmentBody κ)).seq (Segment.ofFixed (opaqueBytes proofLen)))

/-- `Commitment::to_bytes`. -/
def encodeCommitment {κ : ℕ} (cm : Commitment κ) : Bytes :=
  encodeWith Kind.commitment 1 (commitmentSegment κ) cm

/-- `Commitment::from_bytes` under a key of rank `κ`. -/
def parseCommitment (κ : ℕ) (bs : Bytes) : Except FormatError (Commitment κ) :=
  parseWith Kind.commitment 1 (commitmentSegment κ) bs

def decodeCommitment (κ : ℕ) (bs : Bytes) : Option (Commitment κ) :=
  decodeWith Kind.commitment 1 (commitmentSegment κ) bs

/-- `LaneBundle::to_bytes` at the protocol's `version`. -/
def encodeLaneBundle {w κ proofLen : ℕ} (version : UInt8) (bundle : Bundle w κ proofLen) : Bytes :=
  encodeWith Kind.laneBundle version (bundleSegment w κ proofLen) bundle

/-- `LaneBundle::from_bytes` under a key of state width `w`, rank `κ`, proof length `proofLen` and
protocol `version`. -/
def parseLaneBundle (w κ proofLen : ℕ) (version : UInt8) (bs : Bytes) :
    Except FormatError (Bundle w κ proofLen) :=
  parseWith Kind.laneBundle version (bundleSegment w κ proofLen) bs

def decodeLaneBundle (w κ proofLen : ℕ) (version : UInt8) (bs : Bytes) :
    Option (Bundle w κ proofLen) :=
  decodeWith Kind.laneBundle version (bundleSegment w κ proofLen) bs

theorem encodeCommitment_eq {κ : ℕ} (cm : Commitment κ) :
    encodeCommitment cm = encodeEnvelope Kind.commitment 1 (RqC.encodeVec cm) :=
  rfl

theorem encodeLaneBundle_eq {w κ proofLen : ℕ} (version : UInt8) (bundle : Bundle w κ proofLen) :
    encodeLaneBundle version bundle = encodeEnvelope Kind.laneBundle version
      (encodeFn (fun x : Word => wordBytes 8 x.val) w bundle.1 ++
        (RqC.encodeVec bundle.2.1 ++ bundle.2.2.val)) :=
  rfl

theorem parseCommitment_eq_ok_iff (κ : ℕ) (bs : Bytes) (cm : Commitment κ) :
    parseCommitment κ bs = Except.ok cm ↔ bs = encodeCommitment cm :=
  parseWith_eq_ok_iff Kind.commitment 1 (commitmentSegment κ) bs cm

theorem decodeCommitment_exact (κ : ℕ) (bs : Bytes) (cm : Commitment κ) :
    decodeCommitment κ bs = some cm ↔ bs = encodeCommitment cm :=
  decodeWith_eq_some_iff Kind.commitment 1 (commitmentSegment κ) bs cm

theorem decodeCommitment_encodeCommitment {κ : ℕ} (cm : Commitment κ) :
    decodeCommitment κ (encodeCommitment cm) = some cm :=
  (decodeCommitment_exact κ _ cm).mpr rfl

theorem decodeCommitment_wrong_length (κ : ℕ) {bs : Bytes}
    (wrong : bs.length ≠ κ * (8 * 64) + 5) : decodeCommitment κ bs = none :=
  decodeWith_wrong_length Kind.commitment 1 (commitmentSegment κ) wrong

theorem decodeCommitment_wrong_header (κ : ℕ) {found : Kind} {v : UInt8} (body : Bytes)
    (wrong : found ≠ Kind.commitment ∨ v ≠ 1) :
    decodeCommitment κ (encodeEnvelope found v body) = none :=
  decodeWith_wrong_header Kind.commitment 1 (commitmentSegment κ) body wrong

theorem decodeCommitment_noncanonical (κ : ℕ) {body : Bytes}
    (bad : (commitmentBody κ).decode body = none) :
    decodeCommitment κ (encodeEnvelope Kind.commitment 1 body) = none :=
  Option.eq_none_iff_forall_ne_some.mpr fun cm h => by
    have whole : body = (commitmentBody κ).encode cm :=
      (envelope_disjoint_kinds ((decodeCommitment_exact κ _ cm).mp h)).2.2
    cases bad.symm.trans (((commitmentBody κ).canonical body cm).mpr whole.symm)

theorem parseLaneBundle_eq_ok_iff (w κ proofLen : ℕ) (version : UInt8) (bs : Bytes)
    (bundle : Bundle w κ proofLen) :
    parseLaneBundle w κ proofLen version bs = Except.ok bundle ↔
      bs = encodeLaneBundle version bundle :=
  parseWith_eq_ok_iff Kind.laneBundle version (bundleSegment w κ proofLen) bs bundle

theorem decodeLaneBundle_exact (w κ proofLen : ℕ) (version : UInt8) (bs : Bytes)
    (bundle : Bundle w κ proofLen) :
    decodeLaneBundle w κ proofLen version bs = some bundle ↔
      bs = encodeLaneBundle version bundle :=
  decodeWith_eq_some_iff Kind.laneBundle version (bundleSegment w κ proofLen) bs bundle

theorem decodeLaneBundle_encodeLaneBundle {w κ proofLen : ℕ} (version : UInt8)
    (bundle : Bundle w κ proofLen) :
    decodeLaneBundle w κ proofLen version (encodeLaneBundle version bundle) = some bundle :=
  (decodeLaneBundle_exact w κ proofLen version _ bundle).mpr rfl

theorem decodeLaneBundle_wrong_length (w κ proofLen : ℕ) (version : UInt8) {bs : Bytes}
    (wrong : bs.length ≠ w * 8 + (κ * (8 * 64) + proofLen) + 5) :
    decodeLaneBundle w κ proofLen version bs = none :=
  decodeWith_wrong_length Kind.laneBundle version (bundleSegment w κ proofLen) wrong

theorem decodeLaneBundle_wrong_header (w κ proofLen : ℕ) (version : UInt8) {found : Kind}
    {v : UInt8} (body : Bytes) (wrong : found ≠ Kind.laneBundle ∨ v ≠ version) :
    decodeLaneBundle w κ proofLen version (encodeEnvelope found v body) = none :=
  decodeWith_wrong_header Kind.laneBundle version (bundleSegment w κ proofLen) body wrong

theorem laneBundle_body {w κ proofLen : ℕ} {version : UInt8} {body : Bytes}
    {bundle : Bundle w κ proofLen}
    (h : decodeLaneBundle w κ proofLen version (encodeEnvelope Kind.laneBundle version body) =
      some bundle) :
    body = (stateWords w).encode bundle.1 ++
      ((commitmentBody κ).encode bundle.2.1 ++ bundle.2.2.val) :=
  (envelope_disjoint_kinds ((decodeLaneBundle_exact w κ proofLen version _ bundle).mp h)).2.2

theorem decodeLaneBundle_noncanonical_state (w κ proofLen : ℕ) (version : UInt8) {body : Bytes}
    (bad : (stateWords w).decode (body.take (w * 8)) = none) :
    decodeLaneBundle w κ proofLen version (encodeEnvelope Kind.laneBundle version body) = none :=
  Option.eq_none_iff_forall_ne_some.mpr fun bundle h => by
    have stateLen : ((stateWords w).encode bundle.1).length = w * 8 := (stateWords w).size bundle.1
    have region : body.take (w * 8) = (stateWords w).encode bundle.1 := by
      rw [laneBundle_body h]
      exact List.take_left' stateLen
    cases bad.symm.trans
      (((stateWords w).canonical (body.take (w * 8)) bundle.1).mpr region.symm)

theorem decodeLaneBundle_noncanonical_fresh (w κ proofLen : ℕ) (version : UInt8) {body : Bytes}
    (bad : (commitmentBody κ).decode ((body.drop (w * 8)).take (κ * (8 * 64))) = none) :
    decodeLaneBundle w κ proofLen version (encodeEnvelope Kind.laneBundle version body) = none :=
  Option.eq_none_iff_forall_ne_some.mpr fun bundle h => by
    have stateLen : ((stateWords w).encode bundle.1).length = w * 8 := (stateWords w).size bundle.1
    have freshLen : ((commitmentBody κ).encode bundle.2.1).length = κ * (8 * 64) :=
      (commitmentBody κ).size bundle.2.1
    have region : (body.drop (w * 8)).take (κ * (8 * 64)) =
        (commitmentBody κ).encode bundle.2.1 := by
      rw [laneBundle_body h, List.drop_left' stateLen]
      exact List.take_left' freshLen
    cases bad.symm.trans
      (((commitmentBody κ).canonical ((body.drop (w * 8)).take (κ * (8 * 64))) bundle.2.1).mpr
        region.symm)

/-! ## Kind 11 -/

/-- `Exec.LaneKey.encode` opens with the kind 11 header at one of the four `LaneKey` versions. -/
theorem laneKey_header (protocol : LaneKey.Protocol) (bounded : Bool) :
    LaneKey.header protocol bounded =
      encodeEnvelope Kind.laneKey (LaneKey.version protocol bounded) [] :=
  rfl

theorem laneKey_version_taken (protocol : LaneKey.Protocol) (bounded : Bool) :
    Kind.laneKey.takes (LaneKey.version protocol bounded) = true := by
  cases protocol <;> cases bounded <;> rfl

end ProtogaLattice.Exec.WireEnvelope
