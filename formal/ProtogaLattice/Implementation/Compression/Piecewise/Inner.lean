import ProtogaLattice.Implementation.Compression.Piecewise.RunWire

/-!
# Concrete inner fields of the experimental piecewise envelope

The linked create decodes two headers, three whole-run claims, method hashes, the joint byte
string, and an empty standalone array. It validates the field words of each claim's endpoints,
final state, timestamp and root ([archived `EncodedRun`](https://github.com/LFDT-Nightstream/Nightstream/blob/af26032e918a824850c716736cb7b416a3b6a1cb2c0537a0b556bb0164fccc0b/crates/pgl-starstream/live/starstream-live.patch#L3133-L3146)).
The ledger decoder, unknown CBOR value skipping, trusted-program resolution and proof verification
remain external interfaces. This parser models acceptance, not minicbor's allocation or errors.
-/

namespace ProtogaLattice.Exec.IVC.PieceInner

open PieceWire RunWire

abbrev Decoder (α : Type) := Bytes → Option (α × Bytes)

def readBounded (n : ℕ) : Decoder ℕ := fun bs => do
  let (v, rest) ← readUInt bs
  if v < n then some (v, rest) else none

def readU32 : Decoder UInt32 := fun bs => do
  let (v, rest) ← readBounded (2^32) bs
  pure (v.toUInt32, rest)

def readU8 : Decoder UInt8 := fun bs => do
  let (v, rest) ← readBounded (2^8) bs
  pure (v.toUInt8, rest)

def readU64 : Decoder UInt64 := fun bs => do
  let (v, rest) ← readBounded (2^64) bs
  pure (v.toUInt64, rest)

def readN {α : Type} (read : Decoder α) : ℕ → Decoder (List α)
  | 0, bs => some ([], bs)
  | n + 1, bs => do
    let (a, bs) ← read bs
    let (as, bs) ← readN read n bs
    pure (a :: as, bs)

def readIndef {α : Type} (read : Decoder α) : ℕ → Decoder (List α)
  | 0, _ => none
  | _ + 1, [] => none
  | fuel + 1, b :: bs =>
    if b.toNat = 255 then some ([], bs)
    else do
      let (a, rest) ← read (b :: bs)
      let (as, rest) ← readIndef read fuel rest
      pure (a :: as, rest)

def readVec {α : Type} (read : Decoder α) : Decoder (List α) := fun bs => do
  let (size, rest) ← readArray bs
  match size with
  | .definite n => if n ≤ rest.length then readN read n rest else none
  | .indefinite => readIndef read (rest.length + 1) rest

def readFixed {α : Type} (n : ℕ) (read : Decoder α) : Decoder (Fin n → α) := fun bs => do
  let (indef, bs) ← fixedArrayStart n bs
  let (as, bs) ← readN read n bs
  let bs ← fixedArrayEnd indef bs
  if h : as.length = n then
    pure (fun i => as[i.val]'(by omega), bs)
  else none

def readByteString : Decoder Bytes
  | [] => none
  | b :: bs => do
    if 64 ≤ b.toNat ∧ b.toNat < 92 then
      let (len, rest) ← readArg (b.toNat - 64) bs
      if len ≤ rest.length then some (rest.take len, rest.drop len) else none
    else none

def readHeader (q : ℕ) (skip : Skip) : Decoder (Header q) := fun bs => do
  let (len, bs) ← readArray bs
  let (coroutine, bs) ← readU32 bs
  let (program, bs) ← readFixed 4 readU64 bs
  let (entry, bs) ← readU32 bs
  let (profile, bs) ← readU8 bs
  let bs ← finishArray skip len 4 bs
  pure (⟨coroutine, program, entry, profile⟩, bs)

def readClaim (q : ℕ) (skip : Skip) : Decoder (Claim q) := fun bs => do
  let (len, bs) ← readArray bs
  let (steps, bs) ← readU32 bs
  let (z0, bs) ← readDigest q bs
  let (zn, bs) ← readDigest q bs
  let (finalState, bs) ← readVec (readFq q) bs
  let (finalTs, bs) ← readFq q bs
  let (finalRoot, bs) ← readDigest q bs
  let bs ← finishArray skip len 6 bs
  pure (⟨steps, z0, zn, finalState, finalTs, finalRoot⟩, bs)

def readInnerRaw (q : ℕ) (skip : Skip) : Decoder (InnerProof q) := fun bs => do
  let (len, bs) ← readArray bs
  let (headers, bs) ← readVec (readHeader q skip) bs
  let (methods, bs) ← readVec (readFixed 8 readU32) bs
  let (runs, bs) ← readVec (readClaim q skip) bs
  let (joint, bs) ← readByteString bs
  let (standalone, bs) ← readVec readByteString bs
  let bs ← finishArray skip len 5 bs
  pure (⟨headers, methods, runs, joint, standalone⟩, bs)




/-- Ordered element decoding between two byte positions. -/
inductive Reads {α : Type} (read : Decoder α) : List α → Bytes → Bytes → Prop where
  | nil (bs) : Reads read [] bs bs
  | cons {a as b0 b1 b2} : read b0 = some (a, b1) → Reads read as b1 b2 → Reads read (a :: as) b0 b2

theorem readN_reads {α : Type} (read : Decoder α) (n : ℕ) (bs rest : Bytes) (as : List α)
    (h : readN read n bs = some (as, rest)) : Reads read as bs rest := by
  induction n generalizing bs as with
  | zero =>
    simp only [readN, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact .nil _
  | succ n ih =>
    simp only [readN] at h
    cases h0 : read bs with
    | none => simp [h0] at h
    | some pair =>
      rcases pair with ⟨a, b1⟩
      cases h1 : readN read n b1 with
      | none => simp [h0, h1] at h
      | some pair =>
        rcases pair with ⟨tail, b2⟩
        simp [h0, h1] at h
        obtain ⟨rfl, rfl⟩ := h
        exact .cons h0 (ih b1 tail h1)

theorem readIndef_reads {α : Type} (read : Decoder α) (fuel : ℕ) (bs rest : Bytes) (as : List α)
    (h : readIndef read fuel bs = some (as, rest)) : Reads read as bs (255 :: rest) := by
  induction fuel generalizing bs as with
  | zero => simp [readIndef] at h
  | succ fuel ih =>
    cases bs with
    | nil => simp [readIndef] at h
    | cons b bs =>
      by_cases hb : b.toNat = 255
      · simp [readIndef, hb] at h
        obtain ⟨rfl, rfl⟩ := h
        have : b = 255 := by apply UInt8.toNat_inj.mp; simpa using hb
        subst b
        exact .nil _
      · cases h0 : read (b :: bs) with
        | none => simp [readIndef, hb, h0] at h
        | some pair =>
          rcases pair with ⟨a, b1⟩
          cases h1 : readIndef read fuel b1 with
          | none => simp [readIndef, hb, h0, h1] at h
          | some pair =>
            rcases pair with ⟨tail, b2⟩
            simp [readIndef, hb, h0, h1] at h
            obtain ⟨rfl, rfl⟩ := h
            exact .cons h0 (ih b1 tail h1)

theorem readVec_reads {α : Type} (read : Decoder α) (bs rest : Bytes) (as : List α)
    (h : readVec read bs = some (as, rest)) :
    ∃ len start stop, readArray bs = some (len, start) ∧ Reads read as start stop ∧
      (stop = rest ∨ stop = 255 :: rest) := by
  unfold readVec at h
  cases h0 : readArray bs with
  | none => simp [h0] at h
  | some pair =>
    rcases pair with ⟨len, start⟩
    cases len with
    | definite n =>
      by_cases hn : n ≤ start.length
      · have hr : readN read n start = some (as, rest) := by simpa [h0, hn] using h
        exact ⟨.definite n, start, rest, rfl, readN_reads read n start rest as hr, Or.inl rfl⟩
      · simp [h0, hn] at h
    | indefinite =>
      have hr : readIndef read (start.length + 1) start = some (as, rest) := by simpa [h0] using h
      exact ⟨.indefinite, start, 255 :: rest, rfl, readIndef_reads read _ start rest as hr, Or.inr rfl⟩


set_option maxHeartbeats 1000000 in
/-- A decoded header exposes the exact coroutine, program, entry and profile fields. -/
theorem readHeader_fields (q : ℕ) (skip : Skip) (bs rest : Bytes) (header : Header q)
    (h : readHeader q skip bs = some (header, rest)) :
    ∃ len b0 b1 b2 b3 b4,
      readArray bs = some (len, b0) ∧ readU32 b0 = some (header.coroutine, b1) ∧
      readFixed 4 readU64 b1 = some (header.program, b2) ∧ readU32 b2 = some (header.entry, b3) ∧
      readU8 b3 = some (header.profile, b4) ∧ finishArray skip len 4 b4 = some rest := by
  unfold readHeader at h
  cases h0 : readArray bs with
  | none => simp [h0] at h
  | some r0 =>
    rcases r0 with ⟨len, b0⟩
    cases h1 : readU32 b0 with
    | none => simp [h0, h1] at h
    | some r1 =>
      rcases r1 with ⟨coroutine, b1⟩
      cases h2 : readFixed 4 readU64 b1 with
      | none => simp [h0, h1, h2] at h
      | some r2 =>
        rcases r2 with ⟨program, b2⟩
        cases h3 : readU32 b2 with
        | none => simp [h0, h1, h2, h3] at h
        | some r3 =>
          rcases r3 with ⟨entry, b3⟩
          cases h4 : readU8 b3 with
          | none => simp [h0, h1, h2, h3, h4] at h
          | some r4 =>
            rcases r4 with ⟨profile, b4⟩
            cases h5 : finishArray skip len 4 b4 with
            | none => simp [h0, h1, h2, h3, h4, h5] at h
            | some b5 =>
              simp [h0, h1, h2, h3, h4, h5] at h
              rcases h with ⟨rfl, rfl⟩
              refine ⟨len, b0, b1, b2, b3, b4, ?_, ?_, ?_, ?_, ?_, ?_⟩
              all_goals first | rfl | assumption

set_option maxHeartbeats 1000000 in
/-- The run count and public boundary values are read from the corresponding wire fields. -/
theorem readClaim_fields (q : ℕ) (skip : Skip) (bs rest : Bytes) (c : Claim q)
    (h : readClaim q skip bs = some (c, rest)) :
    ∃ len b0 b1 b2 b3 b4 b5 b6,
      readArray bs = some (len, b0) ∧ readU32 b0 = some (c.steps, b1) ∧
      readDigest q b1 = some (c.z0, b2) ∧ readDigest q b2 = some (c.zn, b3) ∧
      readVec (readFq q) b3 = some (c.finalState, b4) ∧ readFq q b4 = some (c.finalTs, b5) ∧
      readDigest q b5 = some (c.finalRoot, b6) ∧ finishArray skip len 6 b6 = some rest := by
  unfold readClaim at h
  cases h0 : readArray bs with
  | none => simp [h0] at h
  | some r0 =>
    rcases r0 with ⟨len, b0⟩
    cases h1 : readU32 b0 with
    | none => simp [h0, h1] at h
    | some r1 =>
      rcases r1 with ⟨steps, b1⟩
      cases h2 : readDigest q b1 with
      | none => simp [h0, h1, h2] at h
      | some r2 =>
        rcases r2 with ⟨z0, b2⟩
        cases h3 : readDigest q b2 with
        | none => simp [h0, h1, h2, h3] at h
        | some r3 =>
          rcases r3 with ⟨zn, b3⟩
          cases h4 : readVec (readFq q) b3 with
          | none => simp [h0, h1, h2, h3, h4] at h
          | some r4 =>
            rcases r4 with ⟨finalState, b4⟩
            cases h5 : readFq q b4 with
            | none => simp [h0, h1, h2, h3, h4, h5] at h
            | some r5 =>
              rcases r5 with ⟨finalTs, b5⟩
              cases h6 : readDigest q b5 with
              | none => simp [h0, h1, h2, h3, h4, h5, h6] at h
              | some r6 =>
                rcases r6 with ⟨finalRoot, b6⟩
                cases h7 : finishArray skip len 6 b6 with
                | none => simp [h0, h1, h2, h3, h4, h5, h6, h7] at h
                | some b7 =>
                  simp [h0, h1, h2, h3, h4, h5, h6, h7] at h
                  rcases h with ⟨rfl, rfl⟩
                  refine ⟨len, b0, b1, b2, b3, b4, b5, b6, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
                  all_goals first | rfl | assumption

set_option maxHeartbeats 1000000 in
/-- The returned proof fields are the fields consumed in their Rust wire order. -/
theorem readInnerRaw_fields (q : ℕ) (skip : Skip) (bs rest : Bytes) (p : InnerProof q)
    (h : readInnerRaw q skip bs = some (p, rest)) :
    ∃ len b0 b1 b2 b3 b4 b5,
      readArray bs = some (len, b0) ∧
      readVec (readHeader q skip) b0 = some (p.headers, b1) ∧
      readVec (readFixed 8 readU32) b1 = some (p.methods, b2) ∧
      readVec (readClaim q skip) b2 = some (p.runs, b3) ∧
      readByteString b3 = some (p.joint, b4) ∧
      readVec readByteString b4 = some (p.standalone, b5) ∧
      finishArray skip len 5 b5 = some rest := by
  unfold readInnerRaw at h
  cases h0 : readArray bs with
  | none => simp [h0] at h
  | some r0 =>
    rcases r0 with ⟨len, b0⟩
    cases h1 : readVec (readHeader q skip) b0 with
    | none => simp [h0, h1] at h
    | some r1 =>
      rcases r1 with ⟨headers, b1⟩
      cases h2 : readVec (readFixed 8 readU32) b1 with
      | none => simp [h0, h1, h2] at h
      | some r2 =>
        rcases r2 with ⟨methods, b2⟩
        cases h3 : readVec (readClaim q skip) b2 with
        | none => simp [h0, h1, h2, h3] at h
        | some r3 =>
          rcases r3 with ⟨runs, b3⟩
          cases h4 : readByteString b3 with
          | none => simp [h0, h1, h2, h3, h4] at h
          | some r4 =>
            rcases r4 with ⟨joint, b4⟩
            cases h5 : readVec readByteString b4 with
            | none => simp [h0, h1, h2, h3, h4, h5] at h
            | some r5 =>
              rcases r5 with ⟨standalone, b5⟩
              cases h6 : finishArray skip len 5 b5 with
              | none => simp [h0, h1, h2, h3, h4, h5, h6] at h
              | some b6 =>
                simp [h0, h1, h2, h3, h4, h5, h6] at h
                rcases h with ⟨rfl, rfl⟩
                refine ⟨len, b0, b1, b2, b3, b4, b5, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
                all_goals first | rfl | assumption

/-- The linked decoder accepts exactly two WASM headers and three logical run claims. -/
def readInner (q : ℕ) (skip : Skip) : Decoder (InnerProof q) := fun bs => do
  let (p, rest) ← readInnerRaw q skip bs
  if p.headers.length = 2 ∧ p.runs.length = 3 then some (p, rest) else none

theorem readInner_fields (q : ℕ) (skip : Skip) (bs rest : Bytes) (p : InnerProof q)
    (h : readInner q skip bs = some (p, rest)) :
    p.headers.length = 2 ∧ p.runs.length = 3 ∧ readInnerRaw q skip bs = some (p, rest) := by
  unfold readInner at h
  cases h0 : readInnerRaw q skip bs with
  | none => simp [h0] at h
  | some pair =>
    rcases pair with ⟨p', rest'⟩
    by_cases hc : p'.headers.length = 2 ∧ p'.runs.length = 3
    · simp [h0, hc] at h
      rcases h with ⟨rfl, rfl⟩
      exact ⟨hc.1, hc.2, rfl⟩
    · simp [h0, hc] at h

def codec {Meta : Type} (q : ℕ) (ledger : Decoder Meta) (skip : Skip) : Interfaces Meta (InnerProof q) :=
  proofInterfaces ledger (readInner q skip) skip

/-- The exact byte slice consumed by the inner decoder feeds the checked verifier statements. -/
theorem accepted_inner_and_statements {Meta Key : Type} {q : ℕ} {ledger : Decoder Meta} {skip : Skip}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes (codec q ledger skip) ctx bs) :
    (∃ outer b₀ b₁ piece b₂ b₃ b₄ b₅ b₆,
      readArray bs = some (outer, b₀) ∧ ledger b₀ = some (v.envelope.ledger, b₁) ∧
      readArray b₁ = some (piece, b₂) ∧ readUInt b₂ = some (2, b₃) ∧
      readInner q skip b₃ = some (v.envelope.inner, b₄) ∧
      readMidpoints q b₄ = some ((v.envelope.midpoint0, v.envelope.midpoint1), b₅) ∧
      finishArray skip piece 3 b₅ = some b₆ ∧ finishArray skip outer 5 b₆ = some []) ∧
    v.envelope.inner.headers = [v.checked.h0, v.checked.h1] ∧
    v.envelope.inner.runs = [v.checked.x, v.checked.y, v.checked.z] ∧
    ctx.verifyJoint v.checked.statements v.envelope.inner.joint = true := by
  refine ⟨?_, v.checked.headers, v.checked.runs, v.jointAccepted⟩
  simpa [codec, proofInterfaces] using v.consumes


/-- A checked frame's ordered headers, claims and proof bytes are decoded from the inner array. -/
theorem accepted_public_fields {Meta Key : Type} {q : ℕ} {ledger : Decoder Meta} {skip : Skip}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes (codec q ledger skip) ctx bs) :
    ∃ len b0 b1 b2 b3 b4 b5,
      readVec (readHeader q skip) b0 = some ([v.checked.h0, v.checked.h1], b1) ∧
      readVec (readFixed 8 readU32) b1 = some (v.envelope.inner.methods, b2) ∧
      readVec (readClaim q skip) b2 = some ([v.checked.x, v.checked.y, v.checked.z], b3) ∧
      readByteString b3 = some (v.envelope.inner.joint, b4) ∧
      readVec readByteString b4 = some ([], b5) ∧ finishArray skip len 5 b5 ≠ none := by
  obtain ⟨_, _, _, _, _, b3, b4, _, _, _, _, _, _, hi, _, _, _⟩ := accepted_inner_and_statements v |>.1
  have raw := (readInner_fields q skip b3 b4 v.envelope.inner hi).2.2
  obtain ⟨len, b0, b1, b2, b3', b4', b5, _, hh, hm, hr, hj, hs, hf⟩ :=
    readInnerRaw_fields q skip b3 b4 v.envelope.inner raw
  have hempty : v.envelope.inner.standalone = [] := by
    exact v.noStandalone
  rw [v.checked.headers] at hh
  rw [v.checked.runs] at hr
  rw [hempty] at hs
  exact ⟨len, b0, b1, b2, b3', b4', b5, hh, hm, hr, hj, hs, by rw [hf]; simp⟩


/-- The checked logical runs come from three consecutive decoded claim objects. -/
theorem accepted_claim_bytes {Meta Key : Type} {q : ℕ} {ledger : Decoder Meta} {skip : Skip}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes (codec q ledger skip) ctx bs) :
    ∃ b0 b1 b2 b3,
      readClaim q skip b0 = some (v.checked.x, b1) ∧
      readClaim q skip b1 = some (v.checked.y, b2) ∧
      readClaim q skip b2 = some (v.checked.z, b3) := by
  obtain ⟨_, _, _, runsStart, runsEnd, _, _, _, _, hr, _, _, _⟩ := accepted_public_fields v
  obtain ⟨_, start, stop, _, hreads, _⟩ := readVec_reads (readClaim q skip) runsStart runsEnd _ hr
  cases hreads with
  | cons h0 rest =>
    cases rest with
    | cons h1 rest =>
      cases rest with
      | cons h2 rest =>
        cases rest with
        | nil => exact ⟨start, _, _, stop, h0, h1, h2⟩


/-- The trusted resolver's two headers come from consecutive decoded header objects. -/
theorem accepted_header_bytes {Meta Key : Type} {q : ℕ} {ledger : Decoder Meta} {skip : Skip}
    {ctx : Context Meta Key q} {bs : Bytes} (v : VerifiedBytes (codec q ledger skip) ctx bs) :
    ∃ b0 b1 b2,
      readHeader q skip b0 = some (v.checked.h0, b1) ∧
      readHeader q skip b1 = some (v.checked.h1, b2) := by
  obtain ⟨_, headerStart, headerEnd, _, _, _, _, hh, _, _, _, _, _⟩ := accepted_public_fields v
  obtain ⟨_, start, stop, _, hreads, _⟩ := readVec_reads (readHeader q skip) headerStart headerEnd _ hh
  cases hreads with
  | cons h0 rest =>
    cases rest with
    | cons h1 rest =>
      cases rest with
      | nil => exact ⟨start, _, stop, h0, h1⟩

end ProtogaLattice.Exec.IVC.PieceInner
