import RegisteredGroups

namespace W24.NativeWire.Pinned
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24

structure GroupReader where
  reserveOk : Bool
  readerOk : Bool
  atomAlive : Nat → Bool
  allocationFailed : Nat → Bool

private structure ReadState where
  messages : Array Message
  cursor : Nat
  remaining : Nat

private def afterWire (s : ReadState) : Option Message → ReadState
  | none => s
  | some m => ⟨s.messages.push m, s.cursor + m.size, s.remaining - m.size⟩

private def afterGroup (s : ReadState) (data : Data) (cursor remaining : Nat) :
    Option ByteArray → ReadState
  | none => ⟨s.messages, cursor, remaining⟩
  | some bytes => ⟨s.messages.push ⟨s.cursor, bytes.size, data⟩, cursor, remaining⟩

private def readStep (p : ByteArray) (flags : Nat → GroupReader) (s : ReadState)
    (site : Op × Nat) : Option ReadState :=
  let f := flags site.2
  match site.1 with
  | .fields _ count => do
    let (g, bytes) ← receiveFieldGroup p s.cursor count f.reserveOk f.readerOk f.atomAlive f.allocationFailed
    return afterGroup s (.fields g.values) g.cursor g.remaining bytes
  | .exts _ count => do
    let (g, bytes) ← exchangeExtensionGroup p s.cursor count f.reserveOk f.readerOk f.atomAlive f.allocationFailed
    return afterGroup s (.exts g.values) g.cursor g.remaining bytes
  | op => (Wire.read p s.cursor op).map (afterWire s)

def readStream (ops : Array Op) (proof : ByteArray) (flags : Nat → GroupReader) :
    Option (Array Message × Nat) := do
  let s ← ops.zipIdx.toList.foldlM (readStep proof flags) ⟨#[], 0, proof.size⟩
  return (s.messages, s.remaining)

private theorem leb_bound (p : ByteArray) (offset most i value : Nat) {v n : Nat} {c : Bool}
    (ok : Wire.leb.go p offset most i value = some (v,n,c)) : offset + n ≤ p.size := by
  fun_induction Wire.leb.go p offset most i value <;> simp_all
  omega

private theorem wire_bound {p : ByteArray} {offset : Nat} {op : Op} {m : Message}
    (ok : Wire.read p offset op = some (some m)) : offset + m.size ≤ p.size := by
  cases op <;> simp only [Wire.read] at ok
  case fields k count =>
    cases h : Wire.fields p offset count with
    | none => simp [h] at ok
    | some v =>
      simp [h] at ok
      subst m
      by_contra! short
      simp [Wire.fields, short] at h
  case exts k count =>
    cases h : Wire.exts p offset count with
    | none => simp [h] at ok
    | some v =>
      simp [h] at ok
      subst m
      by_contra! short
      have : p.size < offset + 8 * (2 * count) := by dsimp at short; omega
      simp [Wire.exts, Wire.fields, this] at h
  case integer => split at ok <;> simp_all; subst m; assumption
  case digest => split at ok <;> simp_all; subst m; assumption
  case bounded =>
    split at ok <;> try contradiction
    split at ok <;> simp_all
    subst m
    dsimp; omega
  case work =>
    split at ok <;> try solve | cases ok
    simp only [Option.map_eq_some_iff] at ok
    obtain ⟨⟨v,n,c⟩,h,eq⟩ := ok
    cases eq
    exact leb_bound _ _ _ _ _ h
  case foldNonce =>
    simp only [Option.bind_eq_some_iff] at ok
    obtain ⟨⟨v,n,c⟩,h,ok⟩ := ok
    split at ok <;> try contradiction
    cases ok
    exact leb_bound _ _ _ _ _ h
  all_goals cases ok

private def replayStep (p : ByteArray) (state : Array Message × Nat) (site : Op × Nat) :
    Except Malformed (Array Message × Nat) :=
  match Wire.read p state.2 site.1 with
  | none => .error ⟨site.2, state.2⟩
  | some none => .ok state
  | some (some m) => .ok (state.1.push m, state.2 + m.size)

private def ReadState.Valid (s : ReadState) (p : ByteArray) : Prop :=
  s.cursor ≤ p.size ∧ s.remaining = p.size - s.cursor

private theorem afterWire_correct {p : ByteArray} {s : ReadState} {site : Op × Nat} {out : ReadState}
    (valid : s.Valid p) (ok : (Wire.read p s.cursor site.1).map (afterWire s) = some out) :
    replayStep p (s.messages, s.cursor) site = .ok (out.messages, out.cursor) ∧ out.Valid p := by
  obtain ⟨msg, read, rfl⟩ := Option.map_eq_some_iff.mp ok
  cases msg with
  | none => exact ⟨by simp [replayStep, read, afterWire], valid⟩
  | some m =>
    have fits := wire_bound read
    refine ⟨by simp [replayStep, read, afterWire], fits, ?_⟩
    simp [afterWire, valid.2, Nat.sub_sub]

private theorem readStep_correct {z rice : Nat} {plan : Array Run} {ops : Array Op}
    (registered : script (layout24 z rice) plan = .ok ops) {p : ByteArray}
    {flags : Nat → GroupReader} {s out : ReadState} (valid : s.Valid p)
    {site : Op × Nat} (mem : site.1 ∈ ops.toList) (ok : readStep p flags s site = some out) :
    replayStep p (s.messages, s.cursor) site = .ok (out.messages, out.cursor) ∧ out.Valid p := by
  obtain ⟨op,i⟩ := site
  cases op
  case fields key n =>
    simp only [readStep, Option.bind_eq_bind, Option.bind_eq_some_iff] at ok
    obtain ⟨⟨g,bytes⟩,success,done⟩ := ok
    cases done
    obtain ⟨vals,pos,left,payload⟩ := fieldGroup_messages registered mem p valid.1 success
    have read : Wire.read p s.cursor (.fields key n) =
        some (some ⟨s.cursor, 8 * n, .fields g.values⟩) := by simp [Wire.read, vals]
    have fits : s.cursor + 8 * n ≤ p.size := wire_bound read
    simp [replayStep, read, afterGroup, ReadState.Valid, payload, left, pos,
      ByteArray.size_extract, fits]
  case exts key n =>
    simp only [readStep, Option.bind_eq_bind, Option.bind_eq_some_iff] at ok
    obtain ⟨⟨g,bytes⟩,success,done⟩ := ok
    cases done
    obtain ⟨vals,pos,left,payload⟩ := extGroup_messages registered mem p valid.1 success
    have read : Wire.read p s.cursor (.exts key n) =
        some (some ⟨s.cursor, 16 * n, .exts g.values⟩) := by simp [Wire.read, vals]
    have fits : s.cursor + 16 * n ≤ p.size := wire_bound read
    simp [replayStep, read, afterGroup, ReadState.Valid, payload, left, pos,
      ByteArray.size_extract, fits]
  all_goals exact afterWire_correct valid ok

private theorem fold_correct {z rice : Nat} {plan : Array Run} {ops : Array Op}
    (registered : script (layout24 z rice) plan = .ok ops) {p : ByteArray}
    {flags : Nat → GroupReader} {sites : List (Op × Nat)}
    (listed : ∀ site ∈ sites, site.1 ∈ ops.toList) {s out : ReadState}
    (valid : s.Valid p) (ok : sites.foldlM (readStep p flags) s = some out) :
    sites.foldlM (replayStep p) (s.messages,s.cursor) = .ok (out.messages,out.cursor) ∧
      out.Valid p := by
  induction sites generalizing s with
  | nil => cases ok; exact ⟨rfl,valid⟩
  | cons x xs ih =>
    simp only [List.foldlM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff] at ok
    obtain ⟨next,step,tail⟩ := ok
    obtain ⟨same,validNext⟩ := readStep_correct registered valid (listed x (by simp)) step
    rw [List.foldlM_cons, same]
    exact ih (fun site h => listed site (List.mem_cons_of_mem _ h)) validNext tail

theorem readStream_decode {z rice : Nat} {plan : Array Run} {ops : Array Op}
    (registered : script (layout24 z rice) plan = .ok ops) {proof : ByteArray}
    {flags : Nat → GroupReader} {messages : Array Message} {remaining : Nat}
    (accepted : readStream ops proof flags = some (messages, remaining)) :
    decode ops proof = .ok (messages, remaining) := by
  simp only [readStream, Option.bind_eq_bind, Option.bind_eq_some_iff] at accepted
  obtain ⟨s, run, done⟩ := accepted
  cases done
  have listed (site : Op × Nat) (h : site ∈ ops.zipIdx.toList) : site.1 ∈ ops.toList :=
    List.fst_mem_of_mem_zipIdx (by simpa only [Array.toList_zipIdx] using h)
  obtain ⟨same, valid⟩ := fold_correct registered listed ⟨Nat.zero_le _, by simp⟩ run
  unfold decode
  rw [← Array.foldlM_toList]
  change (do
    let (ms,cursor) ← ops.zipIdx.toList.foldlM (replayStep proof) (#[],0)
    pure (ms, proof.size - cursor)) = _
  rw [same]
  simp [valid.2]

#audit_axioms W24.NativeWire.Pinned.readStream_decode
end W24.NativeWire.Pinned
