import NightstreamFPrime.Export.BoundedDepth.FinalKey30InterleavedJoin

/-! The pointwise step of the joint recording prover of the interleaved adversary of the join of the
byte verifier with the final verifier over `crates/ns-compress/artifacts/key30.aks` (`SPEC.md`
Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47, the paragraphs
"Simulation" and "Acceptance", and Section 10.3; `SECURITY_MODEL.md`, `[SPONGE]` under
`[P2-PERM]`, and `[KECCAK]`).

- `toNative` is a run of the two joint oracles as a run of the byte verifier: a sponge query and a
  digest query keep their first parts, and the table and the session oracle answer from the joint
  tables. `trace_toNative`, `answered_toNative`, `eval_toNative`, `toNative_closed`.
- `pubAt_view`, `jointKey_view`, `viewAt_view`, `viewAt_jointKey`, `sessionValues_of_resolved`: the
  public input and the joined keys of the view of a stage input are those of the stage input, and
  a key that the byte verifier resolves for a public input has the session value of its session. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

attribute [local instance low] Classical.propDecidable

section Native

variable {Fs Point Y R Msg In Dig Sess X : Type}

/-- A run of the two joint oracles as a run of the sponge and the digest function: a sponge query
asks the sponge part and takes the table part of `fsJ`, a digest query asks the digest part and
takes the session part of `hashJ`, and a query to the table or to the session oracle takes the
answer of `fsJ` or `hashJ`. -/
def toNative (fsJ : Fs ⊕ Point → Y × R) (hashJ : Msg ⊕ In → Dig × Sess) :
    Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X → Digest.Run Fs Y Msg Dig X
  | .done x => .done x
  | .challenge (.inl key) next =>
      .challenge key fun y => toNative fsJ hashJ (next (y, (fsJ (.inl key)).2))
  | .challenge (.inr point) next => toNative fsJ hashJ (next (fsJ (.inr point)))
  | .digest (.inl message) next =>
      .digest message fun d => toNative fsJ hashJ (next (d, (hashJ (.inl message)).2))
  | .digest (.inr input) next => toNative fsJ hashJ (next (hashJ (.inr input)))

/-- The query of the byte verifier for a query of a joint run. -/
def nativeQuery : (Fs ⊕ Point) ⊕ (Msg ⊕ In) → Option (Fs ⊕ Msg)
  | .inl (.inl key) => some (.inl key)
  | .inl (.inr _) => none
  | .inr (.inl message) => some (.inr message)
  | .inr (.inr _) => none

/-- The answered query of the byte verifier for an answered query of a joint run. -/
def nativeAnswer (entry : ((Fs ⊕ Point) × (Y × R)) ⊕ ((Msg ⊕ In) × (Dig × Sess))) :
    Option ((Fs × Y) ⊕ (Msg × Dig)) :=
  Sum.elim (fun e => Sum.elim (fun key => some (.inl (key, e.2.1))) (fun _ => none) e.1)
    (fun e => Sum.elim (fun message => some (.inr (message, e.2.1))) (fun _ => none) e.1) entry

variable (fsJ : Fs ⊕ Point → Y × R) (hashJ : Msg ⊕ In → Dig × Sess)

theorem eval_toNative (run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X) :
    (toNative fsJ hashJ run).eval (fun key => (fsJ (.inl key)).1)
        (fun message => (hashJ (.inl message)).1) = run.eval fsJ hashJ := by
  induction run with
  | done x => rfl
  | challenge point next induction =>
      cases point with
      | inl key => exact induction (fsJ (.inl key))
      | inr point => exact induction (fsJ (.inr point))
  | digest message next induction =>
      cases message with
      | inl message => exact induction (hashJ (.inl message))
      | inr input => exact induction (hashJ (.inr input))

theorem trace_toNative (run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X) :
    (toNative fsJ hashJ run).trace (fun key => (fsJ (.inl key)).1)
        (fun message => (hashJ (.inl message)).1) =
      (run.trace fsJ hashJ).filterMap nativeQuery := by
  induction run with
  | done x => rfl
  | challenge point next induction =>
      cases point with
      | inl key => exact congrArg (Sum.inl key :: ·) (induction (fsJ (.inl key)))
      | inr point => exact induction (fsJ (.inr point))
  | digest message next induction =>
      cases message with
      | inl message => exact congrArg (Sum.inr message :: ·) (induction (hashJ (.inl message)))
      | inr input => exact induction (hashJ (.inr input))

theorem answered_toNative (run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X) :
    (toNative fsJ hashJ run).answered (fun key => (fsJ (.inl key)).1)
        (fun message => (hashJ (.inl message)).1) =
      (run.answered fsJ hashJ).filterMap nativeAnswer := by
  induction run with
  | done x => rfl
  | challenge point next induction =>
      cases point with
      | inl key => exact congrArg (_ :: ·) (induction (fsJ (.inl key)))
      | inr point => exact induction (fsJ (.inr point))
  | digest message next induction =>
      cases message with
      | inl message => exact congrArg (_ :: ·) (induction (hashJ (.inl message)))
      | inr input => exact induction (hashJ (.inr input))

theorem toNative_asking :
    ∀ (keys : List Fs) (run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X),
      toNative fsJ hashJ (Digest.Run.asking (keys.map Sum.inl) run) =
        Digest.Run.asking keys (toNative fsJ hashJ run)
  | [], _ => rfl
  | key :: keys, run => by
      show Digest.Run.challenge key
          (fun _ => toNative fsJ hashJ (Digest.Run.asking (keys.map Sum.inl) run)) =
        Digest.Run.challenge key fun _ => Digest.Run.asking keys (toNative fsJ hashJ run)
      rw [toNative_asking keys run]

/-- `toNative` of a closed joint run is the closed run of `toNative`, when a sponge key names
sponge keys and a key of the table names no key. -/
theorem toNative_closed (deps : Fs → List Fs)
    (run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X) :
    toNative fsJ hashJ (run.closed (Sum.elim (fun key => (deps key).map Sum.inl) fun _ => [])) =
      (toNative fsJ hashJ run).closed deps := by
  induction run with
  | done x => rfl
  | challenge point next induction =>
      cases point with
      | inl key =>
          show toNative fsJ hashJ (Digest.Run.asking ((deps key).map Sum.inl)
              (Digest.Run.challenge (Sum.inl key) fun answer =>
                (next answer).closed (Sum.elim (fun key => (deps key).map Sum.inl) fun _ => []))) =
            Digest.Run.asking (deps key) (Digest.Run.challenge key fun y =>
              (toNative fsJ hashJ (next (y, (fsJ (.inl key)).2))).closed deps)
          rw [toNative_asking]
          exact congrArg (Digest.Run.asking (deps key))
            (congrArg (Digest.Run.challenge key) (funext fun y => induction _))
      | inr point => exact induction (fsJ (.inr point))
  | digest message next induction =>
      cases message with
      | inl message => exact congrArg (Digest.Run.digest message) (funext fun d => induction _)
      | inr input => exact induction (hashJ (.inr input))

theorem trace_liftRun (run : Digest.Run Fs Y Msg Dig X) :
    (liftRun (Point' := Point) (Reply := R) (In := In) (Sess := Sess) run).trace fsJ hashJ =
      (run.trace (fun key => (fsJ (.inl key)).1) (fun message => (hashJ (.inl message)).1)).map
        (Sum.map Sum.inl Sum.inl) := by
  induction run with
  | done x => rfl
  | challenge key next induction => exact congrArg (_ :: ·) (induction _)
  | digest message next induction => exact congrArg (_ :: ·) (induction _)

theorem trace_ofComp {Z : Type} (computation : OracleComp Point R Z) :
    (ofComp (Fs := Fs) (Y := Y) (Msg := Msg) (Dig := Dig) (In := In) (Sess := Sess)
        computation).trace fsJ hashJ =
      (computation.queries fun point => (fsJ (.inr point)).2).map
        fun point => Sum.inl (Sum.inr point) := by
  induction computation with
  | done z => rfl
  | query point next induction => exact congrArg (_ :: ·) (induction _)

/-- The record of the digest queries of the byte verifier in a list of joint queries is the record
of the digest function in the record of the joint queries. -/
theorem recorded_native (pre : List ((Fs ⊕ Point) ⊕ (Msg ⊕ In))) :
    Replay.Simulate.recorded (fun message => (hashJ (.inl message)).1) (pre.filterMap nativeQuery) =
      digestsOf (Replay.Simulate.recorded hashJ pre) := by
  unfold Replay.Simulate.recorded digestsOf
  rw [List.filterMap_reverse, List.filterMap_filterMap, List.filterMap_filterMap]
  congr 1
  refine List.filterMap_congr fun query _ => ?_
  rcases query with (key | point) | (message | input) <;> rfl

theorem mem_native {query : (Fs ⊕ Point) ⊕ (Msg ⊕ In)} {native : Fs ⊕ Msg}
    (mapped : nativeQuery query = some native) :
    (∃ key, query = .inl (.inl key) ∧ native = .inl key) ∨
      ∃ message, query = .inr (.inl message) ∧ native = .inr message := by
  rcases query with (key | point) | (message | input)
  · exact Or.inl ⟨key, rfl, (Option.some.inj mapped).symm⟩
  · cases mapped
  · exact Or.inr ⟨message, rfl, (Option.some.inj mapped).symm⟩
  · cases mapped

end Native

section View

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public pubOf30 model30 Blocks30
  layout30)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.FieldExtensionRing NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open FinalCommon (laidSetup)

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

/-- A message after the first of a stage input is a message of its key. -/
theorem wire_succ {Wire Reply : Type} {total : ℕ} (q : Prefix Wire Reply total) (n : ℕ) :
    q.wire (n + 1) = (q.address.rest[n]?).getD q.first := by
  show (q.rest[n]?.map Prod.snd).getD q.first = ((q.rest.map Prod.snd)[n]?).getD q.first
  rw [List.getElem?_map]

theorem wire_pos {Wire Reply : Type} {total : ℕ} (q : Prefix Wire Reply total) {n : ℕ}
    (one : 1 ≤ n) : q.wire n = (q.address.rest[n - 1]?).getD q.first := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  rw [wire_succ, Nat.add_sub_cancel]

/-- The wire messages of a stage input are a function of its key. -/
theorem wire_congr {Wire Reply Reply' : Type} {total : ℕ} {q : Prefix Wire Reply total}
    {q' : Prefix Wire Reply' total} (same : q.address = q'.address) (n : ℕ) :
    q.wire n = q'.wire n := by
  have first : q.first = q'.first := congrArg Address.first same
  rcases n with _ | n
  · exact first
  · rw [wire_succ, wire_succ, same, first]

theorem normalWire_idem {r : Key30.Row} {E : Type} [CommRing E] [Algebra Zq E]
    (w : Key30.Wire r E) : normalWire (normalWire w) = normalWire w := by
  show (⟨normalNote (normalNote w.data), w.cells, w.nonce⟩ : Key30.Wire r E) =
    ⟨normalNote w.data, w.cells, w.nonce⟩
  rw [normalNote_eq (n := normalNote w.data) (n' := w.data) rfl rfl rfl]

variable {r : Key30.Row} {E : Type} [CommRing E] [Algebra Zq E] {s t : ℕ}

/-- The message `s` of the view of a key with the stage `s - 1` is `normalWire` of its message
`s`, and the earlier messages are its messages. -/
theorem viewAt_rest (one : 1 ≤ s) (a : Address (Key30.Wire r E) (s + t))
    (long : s - 1 ≤ a.rest.length) :
    (viewAt one a).rest.take (s - 1) = a.rest.take (s - 1) ∧
      (viewAt one a).rest[s - 1]? = some (normalWire ((a.rest[s - 1]?).getD a.first)) := by
  have size : (a.rest.take (s - 1)).length = s - 1 := by
    rw [List.length_take]
    omega
  refine ⟨?_, ?_⟩
  · show (a.rest.take (s - 1) ++ _).take (s - 1) = _
    rw [List.take_left' size]
  · show (a.rest.take (s - 1) ++ [_])[s - 1]? = _
    rw [List.getElem?_append_right (le_of_eq size), size, Nat.sub_self]
    rfl

/-- The view of a view is the view. -/
theorem viewAt_view (one : 1 ≤ s) (a : Address (Key30.Wire r E) (s + t))
    (long : s - 1 ≤ a.rest.length) : viewAt one (viewAt one a) = viewAt one a := by
  obtain ⟨front, last⟩ := viewAt_rest one a long
  refine Address.ext rfl ?_
  show (viewAt one a).rest.take (s - 1) ++
      [normalWire (((viewAt one a).rest[s - 1]?).getD (viewAt one a).first)] =
    a.rest.take (s - 1) ++ [normalWire ((a.rest[s - 1]?).getD a.first)]
  rw [front, last, Option.getD_some, normalWire_idem]

end View

section Joint

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public pubOf30 model30 Blocks30
  layout30)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.FieldExtensionRing NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open FinalCommon (laidSetup)

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

attribute [local instance] jointTables

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t L B C S D : ℕ}

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "one₀" => finalRoot_pos (laidSetup setup shape) shape

/-- The message `s₀` of the stage input of the messages of the view of a stage input is
`normalWire` of the message `s₀` of the stage input. -/
theorem prefixOf_view_wire {Rp Rq : Type} [Nonempty Rq]
    (p : Prefix (Key30.Wire r K) Rp (s₀ + t)) (long : s₀ - 1 ≤ p.rest.length) :
    (prefixOf (Reply := Rq) (viewAt one₀ p.address)).wire s₀ = normalWire (p.wire s₀) := by
  have longA : s₀ - 1 ≤ p.address.rest.length := by
    rw [Prefix.length_address]
    exact long
  obtain ⟨-, last⟩ := viewAt_rest one₀ p.address longA
  have first : (prefixOf (Reply := Rq) (viewAt one₀ p.address)).first = p.first :=
    congrArg Address.first (address_prefixOf (Reply := Rq) (viewAt one₀ p.address))
  rw [wire_pos _ one₀, wire_pos _ one₀, address_prefixOf, first, last, Option.getD_some]
  rfl

/-- The public input of the byte verifier at the view of a stage input is `pubOf30` at the stage
input: the root statement of the view is the root statement of the stage input. -/
theorem pubAt_view {Rp : Type} (p : Prefix (Key30.Wire r K) Rp (s₀ + t))
    (long : s₀ - 1 ≤ p.rest.length) (h : Fin 4 → F) :
    pubAt setup shape base (viewAt one₀ p.address) h =
      pubOf30 r base (fun _ => sessionArray h) s₀ p := by
  unfold pubAt pubOf30
  rw [prefixOf_view_wire setup shape p long]
  rfl

omit [Fintype Coord] [DecidableEq Coord] in
/-- The joined key of a key of the byte verifier after the messages of the view of a stage input is
its joined key after the messages of the stage input. -/
theorem jointKey_view (p : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t))
    (long : s₀ - 1 ≤ p.rest.length) (a : Address (Key30.Wire r K) t) :
    jointKey setup shape (viewAt one₀ p.address) a =
      joinAddress one₀ (rootMessage s₀ p) p a := by
  have longA : s₀ - 1 ≤ p.address.rest.length := by
    rw [Prefix.length_address]
    exact long
  obtain ⟨front, -⟩ := viewAt_rest one₀ p.address longA
  have first : (prefixOf (Reply := Unit) (viewAt one₀ p.address)).first = p.first :=
    congrArg Address.first (address_prefixOf (Reply := Unit) (viewAt one₀ p.address))
  have wire := prefixOf_view_wire setup shape (Rq := Unit) p long
  refine Address.ext first ?_
  show ((prefixOf (Reply := Unit) (viewAt one₀ p.address)).rest.take (s₀ - 1)).map Prod.snd ++
      rootMessage s₀ (prefixOf (Reply := Unit) (viewAt one₀ p.address)) a.first :: a.rest =
    (p.rest.take (s₀ - 1)).map Prod.snd ++ rootMessage s₀ p a.first :: a.rest
  have messages : ((prefixOf (Reply := Unit) (viewAt one₀ p.address)).rest.take (s₀ - 1)).map
      Prod.snd = (p.rest.take (s₀ - 1)).map Prod.snd := by
    rw [List.map_take, List.map_take]
    have rests := congrArg Address.rest (address_prefixOf (Reply := Unit) (viewAt one₀ p.address))
    change (prefixOf (Reply := Unit) (viewAt one₀ p.address)).rest.map Prod.snd =
      (viewAt one₀ p.address).rest at rests
    rw [rests, front]
    rfl
  have root : rootMessage s₀ (prefixOf (Reply := Unit) (viewAt one₀ p.address)) a.first =
      rootMessage s₀ p a.first := by
    unfold rootMessage
    rw [wire]
    rfl
  rw [messages, root]

/-- A key that the byte verifier resolves for a public input with the session of the lanes `h` has
the session value `h`. -/
theorem sessionValues_of_resolved {pub : Public} {h : Fin 4 → F}
    (session : pub.session = sessionArray h) {fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C}
    {record : List (Replay.Sponge.Str D × Replay.Bytes 32)} {point : Replay.Sponge.Base L B C}
    {a : Address (Key30.Wire r K) t}
    (resolved : (model30 (E := K) (Coord := Coord) member).resolveAt t
      (pub.withSponge Replay.Duplex.empty) fs record point = some a) :
    sessionValues point.events = [h] := by
  unfold Replay.Paged.resolveAt Replay.Paged.resolveWith Replay.Paged.resolve at resolved
  split at resolved
  · rename_i found
    obtain ⟨⟨k, proof, messages⟩, stage⟩ := found
    have read := (model30 (E := K) (Coord := Coord) member).sessionEvent_eventsAt
      (pub := (pub.withSponge Replay.Duplex.empty).reideal
        (some (Replay.Sponge.answerOf fs))) proof messages k rfl
    rw [stage.2.2.2] at read
    have same : ((pub.withSponge Replay.Duplex.empty).reideal
        (some (Replay.Sponge.answerOf fs))).session = sessionArray h := session
    rw [same] at read
    exact sessionValues_eq read
  · cases resolved

/-- The view of a joined key of a key that the byte verifier resolves for the public input `pubAt m
h` of a view `m` is `m`. -/
theorem viewAt_jointKey {m : Address (Key30.Wire r K) (s₀ + t)} {h : Fin 4 → F}
    (view : viewAt one₀ m = m) {fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C}
    {record : List (Replay.Sponge.Str D × Replay.Bytes 32)} {point : Replay.Sponge.Base L B C}
    {a : Address (Key30.Wire r K) t}
    (resolved : (model30 (E := K) (Coord := Coord) member).resolveAt t
      ((pubAt setup shape base m h).withSponge Replay.Duplex.empty) fs record point = some a) :
    viewAt one₀ (jointKey setup shape m a) = m := by
  have lengths := congrArg (fun x : Address (Key30.Wire r K) (s₀ + t) => x.rest.length) view
  simp only [viewAt, List.length_append, List.length_take, List.length_singleton] at lengths
  have long : s₀ - 1 ≤ (prefixOf (Reply := Unit) m).rest.length := by
    rw [← Prefix.length_address, address_prefixOf]
    omega
  obtain ⟨proof, messages, tLast, eLast, first⟩ :=
    (model30 (E := K) (Coord := Coord) member).resolveAt_first resolved
  have statement : normalNote a.first.data =
      normalNote ((prefixOf (Reply := Unit) m).wire s₀).data := by
    rw [first]
    exact normalNote_stagePage30_of (pub := (((pubAt setup shape base m h).withSponge
        Replay.Duplex.empty).reideal (some (Replay.Sponge.answerOf fs))))
      (session := sessionArray h) (note := ((prefixOf (Reply := Unit) m).wire s₀).data) base rfl
      proof messages (fun _ => 0) 0 0
  unfold jointKey
  rw [viewAt_joinAddress one₀ _ long a statement, address_prefixOf, view]

variable (A : Interleaved
    {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) //
      a.rest.length < finalRoot (laidSetup setup shape) shape}
    (Option Coord → CodeSlot K)
    (Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)) (Fin 4 → F)
    (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
    ((ℕ → Key30.Wire r K) × ByteArray))

/-- The output of the interleaved adversary for the four tables that the joint tables hold. -/
noncomputable abbrev jointOut
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) : (ℕ → Key30.Wire r K) × ByteArray :=
  A.eval (fun point => (fsJ (.inr point.val)).2) (fun m => (hashJ (.inr m)).2)
    (fun key => (fsJ (.inl key)).1) (fun x => (hashJ (.inl x)).1)

/-- The stage input of the batching root of the wires of the adversary, with the answers of the
table that the joint table holds. -/
noncomputable abbrev jointPoint
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) :=
  pointOf s₀ (jointOut setup shape A fsJ hashJ).1 fun a => (fsJ (.inr a)).2

/-- The public input of the byte verifier in the joint game: `pubOf30` with the session of `H` at
the view of `jointPoint`. -/
noncomputable abbrev jointPub
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) : Public :=
  pubOf30 r base (sessionOf one₀ fun m => (hashJ (.inr m)).2) s₀
    (jointPoint setup shape A fsJ hashJ)

omit [Fintype Coord] [DecidableEq Coord] in
/-- The stage input of the batching root has the stages before the root. -/
theorem jointPoint_length
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    (jointPoint setup shape A fsJ hashJ).rest.length = s₀ :=
  (transcript (s₀ + t) fun _ => True).stage_path _ _ (Nat.le_add_right _ _)

omit [Fintype Coord] [DecidableEq Coord] in
/-- The trace of the joint game: the queries of `A`, the queries of the walk of the final verifier
to the batching root, the query to `H` at the view of the stage input of the root, and the queries
of the verifier. -/
theorem jointGame_trace
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    (jointGame setup shape base A).trace fsJ hashJ =
      (A.toRun Subtype.val).trace fsJ hashJ ++
        ((((transcript (s₀ + t) fun _ => True).walk (jointOut setup shape A fsJ hashJ).1 s₀
            ((transcript (s₀ + t) fun _ => True).root (jointOut setup shape A fsJ hashJ).1)).queries
              fun a => (fsJ (.inr a)).2).map fun a => Sum.inl (Sum.inr a)) ++
          Sum.inr (Sum.inr (viewAt one₀ (jointPoint setup shape A fsJ hashJ).address)) ::
            ((Replay.verifierRun (jointPub setup shape base A fsJ hashJ)
              (jointOut setup shape A fsJ hashJ).2).trace (fun key => (fsJ (.inl key)).1)
                (fun x => (hashJ (.inl x)).1)).map (Sum.map Sum.inl Sum.inl) := by
  unfold jointGame
  rw [Digest.Run.trace_bind, Interleaved.eval_toRun, Digest.Run.trace_bind, eval_ofComp,
    trace_ofComp]
  have walked : ((transcript (s₀ + t) fun _ => True).walk (jointOut setup shape A fsJ hashJ).1 s₀
      ((transcript (s₀ + t) fun _ => True).root (jointOut setup shape A fsJ hashJ).1)).run
        (fun a => (fsJ (.inr a)).2) = jointPoint setup shape A fsJ hashJ := by
    have run := (transcript (s₀ + t) fun _ => True).run_walk (jointOut setup shape A fsJ hashJ).1
      (fun a => (fsJ (.inr a)).2) s₀ 0
    rw [Nat.zero_add] at run
    exact run
  rw [walked, List.append_assoc]
  congr 2
  show Sum.inr _ :: ((liftRun _).map _).trace fsJ hashJ = _
  rw [Digest.Run.trace_map, trace_liftRun]
  rfl

omit [Fintype Coord] [DecidableEq Coord] in
/-- The closed joint run asks `H` at the view of the stage input of the batching root. -/
theorem jointClosed_view
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    Sum.inr (Sum.inr (viewAt one₀ (jointPoint setup shape A fsJ hashJ).address)) ∈
      (jointClosed setup shape base A).trace fsJ hashJ := by
  refine Digest.Run.mem_trace_closed _ fsJ hashJ _ _ ?_
  rw [jointGame_trace]
  exact List.mem_append_right _ (List.mem_cons_self ..)

omit [Fintype Coord] [DecidableEq Coord] in
/-- Each query of the verifier is a query of the closed joint run, as a query of the byte
verifier. -/
theorem jointClosed_queried
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    ∀ query ∈ (Replay.verifierRun (jointPub setup shape base A fsJ hashJ)
        (jointOut setup shape A fsJ hashJ).2).trace (fun key => (fsJ (.inl key)).1)
          (fun x => (hashJ (.inl x)).1),
      query ∈ (toNative fsJ hashJ (jointClosed setup shape base A)).trace
        (fun key => (fsJ (.inl key)).1) (fun x => (hashJ (.inl x)).1) := by
  intro query member
  rw [trace_toNative]
  refine List.mem_filterMap.mpr ⟨Sum.map Sum.inl Sum.inl query, ?_, by cases query <;> rfl⟩
  refine Digest.Run.mem_trace_closed _ fsJ hashJ _ _ ?_
  rw [jointGame_trace]
  exact List.mem_append_right _ (List.mem_cons_of_mem _ (List.mem_map_of_mem member))

omit [Fintype Coord] [DecidableEq Coord] in
/-- The closed joint run asks the table at the key of each stage of the walk to the batching
root. -/
theorem jointClosed_walk
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) {level : ℕ} (below : level < s₀) :
    Sum.inl (Sum.inr ((transcript (s₀ + t) fun _ => True).path
        (jointOut setup shape A fsJ hashJ).1 (fun a => (fsJ (.inr a)).2) level).address) ∈
      (jointClosed setup shape base A).trace fsJ hashJ := by
  refine Digest.Run.mem_trace_closed _ fsJ hashJ _ _ ?_
  rw [jointGame_trace]
  refine List.mem_append_left _ (List.mem_append_right _ (List.mem_map_of_mem ?_))
  rw [show ((transcript (s₀ + t) fun _ => True).root (jointOut setup shape A fsJ hashJ).1) =
      (transcript (s₀ + t) fun _ => True).path (jointOut setup shape A fsJ hashJ).1
        (fun a => (fsJ (.inr a)).2) 0 from rfl,
    (transcript (s₀ + t) fun _ => True).queries_walk]
  exact List.mem_map.mpr ⟨level, List.mem_range.mpr below, by rw [Nat.zero_add]; rfl⟩

/-- The joint table that the algorithm sees in the joint recording prover. -/
noncomputable abbrev jointSeen (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K) :=
  Replay.Simulate.oracleDeps (jointResolve setup shape member base)
    (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux hashJ
    (jointClosed setup shape base A) []

/-- The final cache of the joint recording prover. -/
noncomputable abbrev jointCache (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    Replay.Simulate.Cache (Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t))
      (Address (Key30.Wire r K) (s₀ + t)) :=
  (Replay.Simulate.simulateDeps (jointResolve setup shape member base)
    (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux hashJ
    (jointClosed setup shape base A) (fun _ => none) []).2.1

/-- Each key of the closed joint run has the entry `jointResolve` in the final cache, for the
digest queries before its first query, and the joint table that the algorithm sees answers it with
this entry. -/
theorem jointSeen_entry {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    {query : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t)}
    (asked : Sum.inl query ∈ (jointClosed setup shape base A).trace
      (jointSeen setup shape member base blocks A table aux hashJ) hashJ) :
    ∃ pre post, (jointClosed setup shape base A).trace
        (jointSeen setup shape member base blocks A table aux hashJ) hashJ =
          pre ++ Sum.inl query :: post ∧
      jointCache setup shape member base blocks A table aux hashJ query =
        some (jointResolve setup shape member base
          (jointSeen setup shape member base blocks A table aux hashJ)
          (Replay.Simulate.recorded hashJ pre) query) ∧
      jointSeen setup shape member base blocks A table aux hashJ query =
        Replay.Simulate.answer (jointPhi setup shape member blocks) table aux query
          (jointResolve setup shape member base
            (jointSeen setup shape member base blocks A table aux hashJ)
            (Replay.Simulate.recorded hashJ pre) query) := by
  obtain ⟨slot, found⟩ := Option.isSome_iff_exists.mp
    (Replay.Simulate.simulateDeps_closed_asked (jointResolve setup shape member base)
      (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux hashJ
      (jointGame setup shape base A) query asked)
  obtain ⟨pre, post, split, -, value⟩ := Replay.Simulate.simulateDeps_closed_entry
    (jointResolve setup shape member base) (jointDeps setup shape (S := S))
    (jointPhi setup shape member blocks) table aux hashJ
    (jointResolve_local setup shape member base layout scripted) (jointDeps_closed setup shape)
    (jointGame setup shape base A) query slot found
  refine ⟨pre, post, split, found.trans (congrArg some value), ?_⟩
  show Replay.Simulate.reads (jointPhi setup shape member blocks)
    (jointCache setup shape member base blocks A table aux hashJ) table aux query = _
  unfold Replay.Simulate.reads
  rw [show jointCache setup shape member base blocks A table aux hashJ query = some slot from found,
    Option.getD_some, value]
  rfl

/-- The joint table that the algorithm sees answers a key of the table before the batching root
with the answer of the table. -/
theorem jointSeen_table {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    {a : Address (Key30.Wire r K) (s₀ + t)} (below : a.rest.length < s₀)
    (asked : Sum.inl (Sum.inr a) ∈ (jointClosed setup shape base A).trace
      (jointSeen setup shape member base blocks A table aux hashJ) hashJ) :
    (jointSeen setup shape member base blocks A table aux hashJ (.inr a)).2 = table a := by
  obtain ⟨pre, post, -, -, value⟩ := jointSeen_entry setup shape member base blocks A layout
    scripted table aux hashJ asked
  rw [value]
  change (Replay.Simulate.answer (jointPhi setup shape member blocks) table aux (.inr a)
    (if a.rest.length < s₀ then some a else none)).2 = table a
  rw [ite_eq_left below]
  rfl

/-- The stage input of the batching root with the answers of the joint table that the algorithm
sees is the stage input with the answers of the table: the walk asks the table at each key of the
stages before the root. -/
theorem jointPoint_seen {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    jointPoint setup shape A (jointSeen setup shape member base blocks A table aux hashJ) hashJ =
      pointOf s₀ (jointOut setup shape A
        (jointSeen setup shape member base blocks A table aux hashJ) hashJ).1 table := by
  refine ((transcript (s₀ + t) fun _ => True).path_congr _ _ table s₀ fun earlier below => ?_).symm
  have stage := (transcript (s₀ + t) fun _ => True).stage_path (jointOut setup shape A
    (jointSeen setup shape member base blocks A table aux hashJ) hashJ).1
    (fun a => (jointSeen setup shape member base blocks A table aux hashJ (.inr a)).2)
    (show earlier ≤ s₀ + t by omega)
  exact jointSeen_table setup shape member base blocks A layout scripted table aux hashJ
    (by show (Prefix.address _).rest.length < s₀; rw [Prefix.length_address]
        exact stage.trans_lt below)
    (jointClosed_walk setup shape base A _ hashJ below)

/-- The sponge part of the joint table that the algorithm sees. -/
noncomputable abbrev jointFs
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) : Replay.Sponge.Base L B C → Replay.Sponge.Y S C :=
  fun key => (jointSeen setup shape member base blocks A table aux hashJ (.inl key)).1

/-- The stage input of the batching root in the joint recording prover. -/
noncomputable abbrev simPoint
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) :=
  jointPoint setup shape A (jointSeen setup shape member base blocks A table aux hashJ) hashJ

/-- The table of the byte verifier in the joint recording prover: the answers of the table at the
joined keys of `simPoint`. -/
noncomputable abbrev simTable
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) : Address (Key30.Wire r K) t → Option Coord → CodeSlot K :=
  fun a => table (joinAddress one₀
    (rootMessage s₀ (simPoint setup shape member base blocks A table aux hashJ))
    (simPoint setup shape member base blocks A table aux hashJ) a)

/-- The public input of the byte verifier in the joint recording prover. -/
noncomputable abbrev simPub
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) : Public :=
  jointPub setup shape base A (jointSeen setup shape member base blocks A table aux hashJ) hashJ

/-- The closed joint run as a run of the byte verifier in the joint recording prover. -/
noncomputable abbrev jointNative
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D)
      (Replay.Bytes 32) (((ℕ → Key30.Wire r K) × ByteArray) ×
        Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) × Replay.Outcome) :=
  toNative (jointSeen setup shape member base blocks A table aux hashJ) hashJ
    (jointClosed setup shape base A)

/-- The table `aux` of the byte verifier in the joint recording prover: the sponge part of `aux` at
a key that the final cache resolves to a joined key of the view of `simPoint`, and the sponge part
of the joint table that the algorithm sees at each other key. -/
noncomputable def auxStar
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) (key : Replay.Sponge.Base L B C) : Replay.Sponge.Y S C :=
  if ∃ J, jointCache setup shape member base blocks A table aux hashJ (.inl key) = some (some J) ∧
      viewAt one₀ J =
        viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address then
    (aux (.inl key)).1
  else jointFs setup shape member base blocks A table aux hashJ key

/-- The hypothesis `entries` of `Replay.Model.entry_of_fresh` for the closed joint run as a run of
the byte verifier: with no bad event of the session oracle, the sponge part of the joint table that
the algorithm sees at each sponge key of the run is the answer of the byte verifier for the public
input `simPub`, the table `simTable` and `auxStar`, at the address `resolveAt` of the digest
queries before a query of the key. -/
theorem joint_entries {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (good : ¬ jointSessionBad setup shape base A
      (jointSeen setup shape member base blocks A table aux hashJ) hashJ) :
    ∀ point, Sum.inl point ∈ (jointNative setup shape member base blocks A table aux hashJ).trace
        (jointFs setup shape member base blocks A table aux hashJ) (fun x => (hashJ (.inl x)).1) →
      ∃ pre post, (jointNative setup shape member base blocks A table aux hashJ).trace
          (jointFs setup shape member base blocks A table aux hashJ)
          (fun x => (hashJ (.inl x)).1) = pre ++ Sum.inl point :: post ∧
        jointFs setup shape member base blocks A table aux hashJ point =
          Replay.Simulate.answer ((model30 (E := K) (Coord := Coord) member).phiAt blocks)
            (simTable setup shape member base blocks A table aux hashJ)
            (auxStar setup shape member base blocks A table aux hashJ) point
            ((model30 (E := K) (Coord := Coord) member).resolveAt t
              ((simPub setup shape member base blocks A table aux hashJ).withSponge
                Replay.Duplex.empty)
              (jointFs setup shape member base blocks A table aux hashJ)
              (Replay.Simulate.recorded (fun x => (hashJ (.inl x)).1) pre) point) := by
  intro point asked
  have long : s₀ - 1 ≤ (simPoint setup shape member base blocks A table aux hashJ).rest.length := by
    rw [jointPoint_length]
    omega
  have longA : s₀ - 1 ≤
      (simPoint setup shape member base blocks A table aux hashJ).address.rest.length := by
    rw [Prefix.length_address]
    exact long
  have viewed := viewAt_view one₀ (simPoint setup shape member base blocks A table aux hashJ).address
    longA
  have queriedM := jointClosed_view setup shape base A
    (jointSeen setup shape member base blocks A table aux hashJ) hashJ
  rw [trace_toNative] at asked
  obtain ⟨query, inTrace, mapped⟩ := List.mem_filterMap.mp asked
  obtain rfl : query = Sum.inl (Sum.inl point) := by
    rcases mem_native mapped with ⟨key, rfl, same⟩ | ⟨message, rfl, same⟩
    · rw [Sum.inl.inj same]
    · cases same
  obtain ⟨pre, post, split, cached, value⟩ := jointSeen_entry setup shape member base blocks A
    layout scripted table aux hashJ inTrace
  refine ⟨pre.filterMap nativeQuery, post.filterMap nativeQuery, ?_, ?_⟩
  · rw [trace_toNative, split, List.filterMap_append, List.filterMap_cons_some (f := nativeQuery)
      (a := Sum.inl (Sum.inl point)) (b := Sum.inl point) rfl]
  rw [recorded_native]
  have inTraceOf : ∀ m, Sum.inr (Sum.inr m) ∈ pre → Sum.inr (Sum.inr m) ∈
      (jointClosed setup shape base A).trace
        (jointSeen setup shape member base blocks A table aux hashJ) hashJ := fun m inPre => by
    rw [split]
    exact List.mem_append_left _ inPre
  rcases hN : (model30 (E := K) (Coord := Coord) member).resolveAt t
      ((simPub setup shape member base blocks A table aux hashJ).withSponge Replay.Duplex.empty)
      (jointFs setup shape member base blocks A table aux hashJ)
      (digestsOf (Replay.Simulate.recorded hashJ pre)) point with _ | a
  · have notCond : ¬ ∃ J, jointCache setup shape member base blocks A table aux hashJ
        (.inl point) = some (some J) ∧ viewAt one₀ J =
          viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address := by
      rintro ⟨J, hJ, vJ⟩
      rw [cached] at hJ
      obtain ⟨⟨m, h⟩, entry, mapped⟩ := Option.bind_eq_some_iff.mp (Option.some.inj hJ)
      obtain ⟨a', res', rfl⟩ := Option.map_eq_some_iff.mp mapped
      obtain ⟨⟨d, mem⟩, view, -⟩ := sessionEntry_mem setup shape entry
      have vm := viewAt_jointKey setup shape member base view res'
      have mm : m = viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address :=
        vm.symm.trans vJ
      have hh : h = (hashJ (.inr m)).2 :=
        congrArg Prod.snd (Replay.Simulate.mem_recorded.mp mem).2
      subst mm hh
      rw [pubAt_view setup shape base _ long] at res'
      have clash : (some a' : Option (Address (Key30.Wire r K) t)) = none := res'.symm.trans hN
      cases clash
    show jointFs setup shape member base blocks A table aux hashJ point =
      auxStar setup shape member base blocks A table aux hashJ point
    unfold auxStar
    rw [ite_eq_right notCond]
  · have sv : sessionValues point.events = [(hashJ (.inr
        (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address))).2] :=
      sessionValues_of_resolved member (h := (hashJ (.inr
        (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address))).2) rfl
        hN
    have inPre : Sum.inr (Sum.inr
        (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address)) ∈ pre := by
      by_contra absent
      exact jointSession_fresh setup shape base A good queriedM split absent
        (by rw [sv]; exact List.mem_singleton_self _)
    have recM : (Sum.inr (viewAt one₀ (simPoint setup shape member base blocks A table aux
        hashJ).address), hashJ (.inr (viewAt one₀ (simPoint setup shape member base blocks A table
          aux hashJ).address))) ∈ Replay.Simulate.recorded hashJ pre :=
      Replay.Simulate.mem_recorded.mpr ⟨inPre, rfl⟩
    have found : (sessionEntry setup shape point.events (Replay.Simulate.recorded hashJ pre)).isSome := by
      unfold sessionEntry
      rw [List.findSome?_isSome_iff]
      refine ⟨_, recM, ?_⟩
      dsimp only
      rw [Sum.elim_inr, ite_eq_left ⟨viewed, sv⟩]
      rfl
    obtain ⟨⟨m, h⟩, entry⟩ := Option.isSome_iff_exists.mp found
    obtain ⟨⟨d, mem⟩, view, values⟩ := sessionEntry_mem setup shape entry
    have hh : h = (hashJ (.inr m)).2 := congrArg Prod.snd (Replay.Simulate.mem_recorded.mp mem).2
    have sameH : (hashJ (.inr m)).2 = (hashJ (.inr
        (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address))).2 := by
      rw [sv] at values
      exact hh.symm.trans (List.singleton_inj.mp values).symm
    have mm := jointSession_unique setup shape base A good
      (inTraceOf m (Replay.Simulate.mem_recorded.mp mem).1) queriedM sameH
    subst mm hh
    have resolvedV : (model30 (E := K) (Coord := Coord) member).resolveAt t
        ((pubAt setup shape base
          (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address)
          (hashJ (.inr (viewAt one₀
            (simPoint setup shape member base blocks A table aux hashJ).address))).2).withSponge
          Replay.Duplex.empty)
        (jointFs setup shape member base blocks A table aux hashJ)
        (digestsOf (Replay.Simulate.recorded hashJ pre)) point = some a := by
      rw [pubAt_view setup shape base _ long]
      exact hN
    have jrEq : jointResolve setup shape member base
        (jointSeen setup shape member base blocks A table aux hashJ)
        (Replay.Simulate.recorded hashJ pre) (.inl point) =
          some (jointKey setup shape
            (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address) a) := by
      show (sessionEntry setup shape point.events (Replay.Simulate.recorded hashJ pre)).bind _ = _
      rw [entry]
      show Option.map _ ((model30 (E := K) (Coord := Coord) member).resolveAt t _ _ _ point) = _
      rw [resolvedV]
      rfl
    have vJ := viewAt_jointKey setup shape member base viewed resolvedV
    have condTrue : ∃ J, jointCache setup shape member base blocks A table aux hashJ
        (.inl point) = some (some J) ∧ viewAt one₀ J =
          viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address :=
      ⟨_, by rw [cached, jrEq], vJ⟩
    show (jointSeen setup shape member base blocks A table aux hashJ (.inl point)).1 =
      (model30 (E := K) (Coord := Coord) member).phiAt blocks point
        (simTable setup shape member base blocks A table aux hashJ a,
          auxStar setup shape member base blocks A table aux hashJ point)
    rw [value, jrEq]
    unfold auxStar
    rw [ite_eq_left condTrue]
    show (model30 (E := K) (Coord := Coord) member).phiAt blocks point
        (table (jointKey setup shape
          (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address) a),
          (aux (.inl point)).1) = _
    rw [jointKey_view setup shape _ long a]

/-- The reads of the byte verifier in the joint recording prover (Akita Lemma 10.47, the paragraph
"Acceptance", for the interleaved adversary): when the verifier accepts the bytes of the adversary
for the public input `simPub` with the sponge part of the joint table that the algorithm sees, and
the closed joint run has no bad event of the session oracle and no bad event of the digest function
for the digest positions of `simPub`, the wire messages `wires` of the answered queries of the run
are the pages of the bytes, and the transcript of these messages on `simTable` has the readings of
the code. -/
theorem joint_reads (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : base.layout = layout30 r zMax rice) {full : Array Replay.Fq}
    (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (Replay.fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Replay.Registered30 r base)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) (inside : 586 < t)
    (sizes : Replay.drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (accepted : Replay.verifyOpen ((simPub setup shape member base blocks A table aux hashJ).withOracles
        (jointFs setup shape member base blocks A table aux hashJ) (fun x => (hashJ (.inl x)).1))
      (jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
        hashJ).2 = .verdict .accept)
    (good : ¬ jointSessionBad setup shape base A
      (jointSeen setup shape member base blocks A table aux hashJ) hashJ)
    (unique : ¬ Digest.Run.Collided (jointFs setup shape member base blocks A table aux hashJ)
      (fun x => (hashJ (.inl x)).1) (jointNative setup shape member base blocks A table aux hashJ))
    (fresh : ¬ Digest.Run.Guessed (jointFs setup shape member base blocks A table aux hashJ)
      ((model30 (E := K) (Coord := Coord) member).positions
        ((simPub setup shape member base blocks A table aux hashJ).withSponge Replay.Duplex.empty)
        (jointFs setup shape member base blocks A table aux hashJ))
      (fun x => (hashJ (.inl x)).1) (jointNative setup shape member base blocks A table aux hashJ))
    {Result Store : Type} (result : Result) (store : Store) :
    ∃ messages rest tLast eLast answer,
      Replay.decode (simPub setup shape member base blocks A table aux hashJ).ops
          (jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
            hashJ).2 = .ok (messages, rest) ∧
      (Replay.Sponge.spongeOf (jointFs setup shape member base blocks A table aux hashJ)).ideal =
        some answer ∧
      (model30 (E := K) (Coord := Coord) member).Last
        ((simPub setup shape member base blocks A table aux hashJ).withOracles
          (jointFs setup shape member base blocks A table aux hashJ) (fun x => (hashJ (.inl x)).1))
        (jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
          hashJ).2 messages tLast eLast ∧
      (model30 (E := K) (Coord := Coord) member).n ≤
        (FinalCommon.played (OracleComp.done ((model30 (E := K) (Coord := Coord) member).wires
          ((simPub setup shape member base blocks A table aux hashJ).withSponge Replay.Duplex.empty)
          ((((jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
            hashJ).2, result), (jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)), store,
            (((jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)).filterMap Sum.getRight?).reverse)))
          (simTable setup shape member base blocks A table aux hashJ)).rest.length ∧
      (∀ k ≤ (model30 (E := K) (Coord := Coord) member).n,
        (FinalCommon.played (OracleComp.done ((model30 (E := K) (Coord := Coord) member).wires
          ((simPub setup shape member base blocks A table aux hashJ).withSponge Replay.Duplex.empty)
          ((((jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
            hashJ).2, result), (jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)), store,
            (((jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)).filterMap Sum.getRight?).reverse)))
          (simTable setup shape member base blocks A table aux hashJ)).wire k =
        (model30 (E := K) (Coord := Coord) member).page
          ((simPub setup shape member base blocks A table aux hashJ).withOracles
            (jointFs setup shape member base blocks A table aux hashJ) (fun x => (hashJ (.inl x)).1))
          (jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
            hashJ).2 messages tLast eLast k) ∧
      (model30 (E := K) (Coord := Coord) member).Readings
        ((simPub setup shape member base blocks A table aux hashJ).withOracles
          (jointFs setup shape member base blocks A table aux hashJ) (fun x => (hashJ (.inl x)).1))
        (jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
          hashJ).2 messages answer blocks
        (FinalCommon.played (OracleComp.done ((model30 (E := K) (Coord := Coord) member).wires
          ((simPub setup shape member base blocks A table aux hashJ).withSponge Replay.Duplex.empty)
          ((((jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
            hashJ).2, result), (jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)), store,
            (((jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)).filterMap Sum.getRight?).reverse)))
          (simTable setup shape member base blocks A table aux hashJ)) := by
  have entries := joint_entries setup shape member base blocks A layout scripted table aux hashJ good
  have queried := jointClosed_queried setup shape base A
    (jointSeen setup shape member base blocks A table aux hashJ) hashJ
  have hyp : Replay.Hyp30 r (simPub setup shape member base blocks A table aux hashJ) blocks t :=
    Replay.Hyp30.restated ⟨⟨full, terminalSetup⟩, expanded, rootShape, apart, registered, inside⟩
      ⟨_, _, rfl⟩
  have long : (model30 (E := K) (Coord := Coord) member).n ≤ t :=
    (model30 (E := K) (Coord := Coord) member).inside hyp
  obtain ⟨messages, rest, decoded⟩ := Replay.decoded_of_accepted accepted
  obtain ⟨tLast, eLast, last⟩ := (model30 (E := K) (Coord := Coord) member).last_of_accepted hyp
    ⟨zMax, rice, layout⟩ (Replay.Sponge.spongeOf (jointFs setup shape member base blocks A table aux
      hashJ)) (Replay.digestOf fun x => (hashJ (.inl x)).1) accepted decoded
  have ranV := ((Replay.verifyOpen_accept_iff _ _).mp accepted).2
  have wires := fun k => (model30 (E := K) (Coord := Coord) member).wires_of_fresh
    (pubV := simPub setup shape member base blocks A table aux hashJ)
    ⟨zMax, rice, layout⟩ accepted decoded fits last unique queried
    (fun _ _ => Digest.Run.mem_digests) result store k
  refine ⟨messages, rest, tLast, eLast, Replay.Sponge.answerOf (jointFs setup shape member base
    blocks A table aux hashJ), decoded, rfl, last, ?_, ?_, ?_⟩
  · exact long.trans_eq (final_length (accept := fun _ => True) _ _).symm
  · intro k le
    exact (final_wire (accept := fun _ => True) _ _ (le.trans long)).trans (wires k)
  · refine (model30 (E := K) (Coord := Coord) member).readings_of_coupled hyp ⟨zMax, rice, layout⟩
      _ _ ranV decoded sizes three ?_
    intro k below reply at_ point events
    have replied := at_.symm.trans ((model30 (E := K) (Coord := Coord) member).final_reply
      (accept := fun _ => True) _ _ (Nat.lt_of_lt_of_le below long) (fun j _ => wires j))
    refine ⟨auxStar setup shape member base blocks A table aux hashJ point, ?_⟩
    rw [Option.some.inj replied]
    exact (model30 (E := K) (Coord := Coord) member).entry_of_fresh blocks
      (pubV := simPub setup shape member base blocks A table aux hashJ) ⟨zMax, rice, layout⟩
      accepted decoded fits last unique fresh queried _ _ entries below events

/-- The wire messages of an output of the joint recording prover: the messages of the stage input of
the batching root before the root, the root message with the data of the first page, and the pages
`wires` of the byte verifier for the public input of the root with the session of `H` at its view,
from the bytes, the verdict and the answered queries of the byte verifier in the answered queries of
the closed joint run. -/
noncomputable def jointWires
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (o : ((((ℕ → Key30.Wire r K) × ByteArray) ×
        Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) × Replay.Outcome) ×
        List (((Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
            (Replay.Sponge.Y S C × (Option Coord → CodeSlot K))) ⊕
          ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
            (Replay.Bytes 32 × (Fin 4 → F))))) ×
      Replay.Simulate.Cache (Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t))
        (Address (Key30.Wire r K) (s₀ + t)) ×
      List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
        (Replay.Bytes 32 × (Fin 4 → F)))) : ℕ → Key30.Wire r K :=
  joinWires s₀ (rootMessage s₀ o.1.1.2.1) o.1.1.2.1
    ((model30 (E := K) (Coord := Coord) member).wires
      ((pubOf30 r base (sessionOf one₀ fun m => (hashJ (.inr m)).2) s₀ o.1.1.2.1).withSponge
        Replay.Duplex.empty)
      (((o.1.1.1.2, o.1.1.2.2), o.1.2.filterMap nativeAnswer), (),
        ((o.1.2.filterMap nativeAnswer).filterMap Sum.getRight?).reverse))

/-- The joint recording prover of the interleaved adversary: the recording prover with no named key
on the closed joint run with its answered queries, as an algorithm with the oracle of the table of
the final verifier, with the wire messages `jointWires` as the output. -/
noncomputable def jointProver
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    OracleComp (Address (Key30.Wire r K) (s₀ + t)) (Option Coord → CodeSlot K)
      (ℕ → Key30.Wire r K) :=
  (Replay.Simulate.compDeps (jointResolve setup shape member base) (fun _ => [])
    (jointPhi setup shape member blocks) aux hashJ (jointClosed setup shape base A).logged
    (fun _ => none) [] aux).map (jointWires setup shape member base hashJ)

/-- The proof of the joint recording prover for the table `table` is `jointWires` of the output and
the answered queries of the joint game with the joint table that the algorithm sees. -/
theorem jointProver_run
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    (jointProver setup shape member base blocks A aux hashJ).run table =
      jointWires setup shape member base hashJ
        ((((jointGame setup shape base A).eval
            (jointSeen setup shape member base blocks A table aux hashJ) hashJ,
          (jointClosed setup shape base A).answered
            (jointSeen setup shape member base blocks A table aux hashJ) hashJ),
          (Replay.Simulate.simulateDeps (jointResolve setup shape member base)
            (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux hashJ
            (jointClosed setup shape base A) (fun _ => none) []).2)) := by
  unfold jointProver
  rw [OracleComp.run_map, Replay.Simulate.compDeps_closed_run_empty _ _ _
    (jointDeps_closed setup shape), Replay.Simulate.simulateDeps_logged_eq, Digest.Run.eval_closed]
  rfl

/-- The transcript of the joint recording prover is the joined transcript of the stage input
`simPoint` of the batching root and of the transcript, on `simTable`, of the pages `wires` of the
byte verifier for the public input `simPub` and the answered queries of the closed joint run. -/
theorem jointProver_played {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    FinalCommon.played (jointProver setup shape member base blocks A aux hashJ) table =
      joinPrefix one₀ (rootMessage s₀ (simPoint setup shape member base blocks A table aux hashJ))
        (simPoint setup shape member base blocks A table aux hashJ)
        (FinalCommon.played (OracleComp.done ((model30 (E := K) (Coord := Coord) member).wires
          ((simPub setup shape member base blocks A table aux hashJ).withSponge Replay.Duplex.empty)
          ((((jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
            hashJ).2, ((jointGame setup shape base A).eval
              (jointSeen setup shape member base blocks A table aux hashJ) hashJ).2.2),
            (jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)), (),
            (((jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)).filterMap Sum.getRight?).reverse)))
          (simTable setup shape member base blocks A table aux hashJ)) := by
  have seen := jointPoint_seen setup shape member base blocks A layout scripted table aux hashJ
  have seen' : joinPoint s₀ (OracleComp.done (jointOut setup shape A
      (jointSeen setup shape member base blocks A table aux hashJ) hashJ).1) table =
      simPoint setup shape member base blocks A table aux hashJ := seen.symm
  have runs : (jointProver setup shape member base blocks A aux hashJ).run table =
      (joinProver one₀ (rootMessage s₀) (OracleComp.done (jointOut setup shape A
        (jointSeen setup shape member base blocks A table aux hashJ) hashJ).1)
        (fun _ => OracleComp.done ((model30 (E := K) (Coord := Coord) member).wires
          ((simPub setup shape member base blocks A table aux hashJ).withSponge Replay.Duplex.empty)
          ((((jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
            hashJ).2, ((jointGame setup shape base A).eval
              (jointSeen setup shape member base blocks A table aux hashJ) hashJ).2.2),
            (jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)), (),
            (((jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)).filterMap Sum.getRight?).reverse)))).run table := by
    rw [jointProver_run, joinProver_run, seen']
    unfold jointWires
    dsimp only
    rw [jointGame_eval, ← answered_toNative]
    rfl
  have playedEq : FinalCommon.played (jointProver setup shape member base blocks A aux hashJ) table =
      FinalCommon.played (joinProver one₀ (rootMessage s₀) (OracleComp.done (jointOut setup shape A
        (jointSeen setup shape member base blocks A table aux hashJ) hashJ).1)
        (fun _ => OracleComp.done ((model30 (E := K) (Coord := Coord) member).wires
          ((simPub setup shape member base blocks A table aux hashJ).withSponge Replay.Duplex.empty)
          ((((jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
            hashJ).2, ((jointGame setup shape base A).eval
              (jointSeen setup shape member base blocks A table aux hashJ) hashJ).2.2),
            (jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)), (),
            (((jointNative setup shape member base blocks A table aux hashJ).answered
              (jointFs setup shape member base blocks A table aux hashJ)
              (fun x => (hashJ (.inl x)).1)).filterMap Sum.getRight?).reverse)))) table := by
    show (transcript (s₀ + t) fun _ => True).path
        ((jointProver setup shape member base blocks A aux hashJ).run table) table (s₀ + t) =
      (transcript (s₀ + t) fun _ => True).path ((joinProver _ _ _ _).run table) table (s₀ + t)
    rw [runs]
  rw [playedEq, played_joinProver, seen']

end Joint


section Accepts

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public Blocks30 tower30
  Registered30 layout30 fold30 pubOf30 Fq model30 drawBytes30 Readings30 Message)
open NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open NightstreamFPrime.Export.BoundedDepth.FinalAkita
open FinalCommon (laidSetup played played_eq)

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

attribute [local instance] jointTables

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t L B C S D : ℕ}
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "one₀" => finalRoot_pos (laidSetup setup shape) shape

local notation "S₀" => laidSetup setup shape

local notation "O₀" =>
  joinOpening shape member base blocks commitments (finalRoot (laidSetup setup shape) shape + 586)

local notation "C₀" =>
  compose (laidSetup setup shape) packageWidths step control shape Extract.Page.read head
    (Opening.bound setup (O₀))

/-- The acceptance step of the join (the body of `final_bytes_join` for a stage input `P` and a
transcript `Q` of the byte verifier): when the final verifier checks the stages before the batching
root on `P`, the byte verifier accepts the bytes `proof` for `pubOf30 r base session s₀ P` with the
tables `fs` and `hash`, and `Q` has the pages of the proof and the readings of the code, the final
verifier `Opening.accepts` of `joinOpening` accepts the joined transcript of `P` and `Q`. -/
theorem accepts_of_reads {zMax rice : ℕ}
    (layout : base.layout = layout30 r zMax rice) {full : Array Fq}
    (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (session : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) → ByteArray)
    (P : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t)) (pLen : P.rest.length = s₀)
    (ranP : Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (O₀).tower.commit
      (O₀).tower.value (O₀).tower.place P)
    (fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
    (hash : Replay.Sponge.Str D → Replay.Bytes 32) (proof : ByteArray)
    (verified : Replay.verifyOpen ((pubOf30 r base session s₀ P).withOracles fs hash) proof =
      .verdict .accept)
    (messages : Array Message) (rest : ℕ) (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree) (answer : List Replay.Duplex.Event → ℕ → ByteArray)
    (decoded : Replay.decode (pubOf30 r base session s₀ P).ops proof = .ok (messages, rest))
    (ideal : (Replay.Sponge.spongeOf fs).ideal = some answer)
    (last : (model30 (E := K) (Coord := Coord) member).Last
      ((pubOf30 r base session s₀ P).withOracles fs hash) proof messages tLast eLast)
    (Q : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) t)
    (longQ : 587 ≤ Q.rest.length)
    (wiresQ : ∀ k ≤ 587, Q.wire k = Replay.stagePage30 r
      ((pubOf30 r base session s₀ P).withOracles fs hash) proof messages tLast eLast k)
    (readingsQ : Readings30 r ((pubOf30 r base session s₀ P).withOracles fs hash) proof
      messages answer blocks Q) :
    (O₀).accepts setup packageWidths step control Extract.Page.read head
      (joinTower_shared member base blocks (s₀ + t) _) (joinPrefix one₀ (rootMessage s₀ P) P Q) := by
  obtain ⟨points, values, -⟩ := Replay.shaped30
    (pub := (pubOf30 r base session s₀ P).withSponge (Replay.Sponge.spongeOf fs)) member
    rootShape ((Replay.verifyOpen_accept_iff _ _).mp verified).1
  have runs := ((Replay.verifyOpen_accept_iff _ _).mp verified).2
  have presents := Replay.presents30_of_reads_staged member
    ((pubOf30 r base session s₀ P).withOracles fs hash) proof messages tLast eLast layout runs
    terminalSetup expanded decoded points values ideal (point := Prefix.lift s₀ Q) longQ wiresQ
    (readings30_replies (point := Q) (point' := Prefix.lift s₀ Q) (fun _ => rfl) readingsQ)
  have wire0 : ((joinPrefix one₀ (rootMessage s₀ P) P Q).drop s₀).wire 0 =
      rootMessage s₀ P Q.first :=
    joinPrefix_wire one₀ _ (le_of_eq pLen.symm) Q
  have dropRest := joinPrefix_drop one₀ (rootMessage s₀ P) (le_of_eq pLen.symm) Q
  have reads := Replay.PresentsAt30.reads presents
  have restarted := Replay.presentsAt30_restart _ _ _ proof messages tLast eLast presents
    (point' := (joinPrefix one₀ (rootMessage s₀ P) P Q).drop s₀)
    (by rw [dropRest]; rfl) (by rw [dropRest]; exact longQ)
    (by rw [wire0]; exact reads.commit) (by rw [wire0]; exact reads.value)
    (by rw [wire0]; exact reads.place) (Nat.lt_succ_self 586)
  have accepts : (tower30 member base blocks.root blocks.level₁ blocks.level₂ blocks.level₃
      blocks.level₄ blocks.level₅ blocks.level₆ blocks.terminal (s₀ + t) 586).accepts
      (Replay.tower30_shared member base) Extract.Page.read
      ((joinPrefix one₀ (rootMessage s₀ P) P Q).drop s₀) :=
    Replay.presents30_accepts ((pubOf30 r base session s₀ P).withOracles fs hash) proof
      messages tLast eLast layout runs terminalSetup decoded expanded points values registered
      last restarted
  have shifted := Key30.noteTower_links_shift _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    _ _ _ _ accepts
  have root := root_eq S₀ packageWidths step control shape Extract.Page.read head
    (Opening.bound setup (O₀))
  have links : (O₀).tower.preprocessed.links
      ((O₀).tower.preprocessed_shared (joinTower_shared member base blocks (s₀ + t) _))
      (Compose.read C₀) (Compose.root C₀ (FinalVerifier.Setup.verifier S₀ shape))
      (joinPrefix one₀ (rootMessage s₀ P) P Q) := by
    rw [root]
    exact shifted
  obtain ⟨answer', replied, restEq⟩ := joinPrefix_rest one₀ (merge' := rootMessage s₀ P)
    (le_of_eq pLen.symm) Q
  have size : (P.rest.take (s₀ - 1)).length = s₀ - 1 := by
    rw [List.length_take, pLen]
    omega
  have commits := (Replay.note30_ofNote30 (E := K) (r := r) (base := base)
    (session := session P) (note := (P.wire s₀).data) proof messages tLast eLast)
  have ranJ : Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (O₀).tower.commit
      (O₀).tower.value (O₀).tower.place (joinPrefix one₀ (rootMessage s₀ P) P Q) := by
    refine ran_of_root ranP ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> rw [root]
    · rw [restEq, List.length_append, List.length_cons, size]
      omega
    · rw [pLen]
    · exact Prefix.ext rfl (by
        show (joinPrefix one₀ (rootMessage s₀ P) P Q).rest.take (s₀ - 1) = P.rest.take (s₀ - 1)
        rw [restEq, List.take_append_of_le_length (by omega), List.take_take, Nat.min_self])
    · rw [replied]
      unfold Prefix.reply
      rw [restEq, List.getElem?_append_right (by omega), size, Nat.sub_self]
      rfl
    · rw [joinPrefix_wire one₀ _ (le_of_eq pLen.symm) Q]
      exact fun _ _ _ => rfl
    · rw [joinPrefix_wire one₀ _ (le_of_eq pLen.symm) Q]
      exact reads.commit.trans commits.1
    · rw [joinPrefix_wire one₀ _ (le_of_eq pLen.symm) Q]
      exact reads.value.trans commits.2.1
    · rw [joinPrefix_wire one₀ _ (le_of_eq pLen.symm) Q]
      have points : Q.first.data.point = (P.wire s₀).data.point := reads.place.trans commits.2.2
      show (fun g => List.ofFn (Q.first.data.point g)) = fun g => List.ofFn ((P.wire s₀).data.point g)
      rw [points]
  exact ⟨ranJ, links⟩

variable (A : Interleaved
    {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) //
      a.rest.length < finalRoot (laidSetup setup shape) shape}
    (Option Coord → CodeSlot K)
    (Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)) (Fin 4 → F)
    (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
    ((ℕ → Key30.Wire r K) × ByteArray))

/-- The pointwise step of the join for the interleaved adversary (`SPEC.md` Algorithm 10; Akita,
ePrint 2026/1983, revision of 2026-11-23, Section 10.3 and Lemma 10.47): for a table `table` of the
final verifier, a table `aux` and a pair `hashJ` of digest oracles, when in the joint recording
prover the final verifier checks the stages before the batching root on the stage input `simPoint`
(`ran`), the byte verifier accepts the bytes of the adversary for `simPub` (`accepted`), and the
closed joint run has no bad event of the session oracle (`good`) and no bad event of the digest
function for the digest positions of `simPub` (`unique`, `fresh`), the final verifier
`Opening.accepts` of `joinOpening` accepts the transcript of the joint recording prover
`jointProver`. The other hypotheses are those of `final_bytes_join`. -/
theorem joint_accepts (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : base.layout = layout30 r zMax rice) {full : Array Fq}
    (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) (inside : 586 < t)
    (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (ran : Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (O₀).tower.commit
      (O₀).tower.value (O₀).tower.place (simPoint setup shape member base blocks A table aux hashJ))
    (accepted : Replay.verifyOpen ((simPub setup shape member base blocks A table aux hashJ).withOracles
        (jointFs setup shape member base blocks A table aux hashJ) (fun x => (hashJ (.inl x)).1))
      (jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
        hashJ).2 = .verdict .accept)
    (good : ¬ jointSessionBad setup shape base A
      (jointSeen setup shape member base blocks A table aux hashJ) hashJ)
    (unique : ¬ Digest.Run.Collided (jointFs setup shape member base blocks A table aux hashJ)
      (fun x => (hashJ (.inl x)).1) (jointNative setup shape member base blocks A table aux hashJ))
    (fresh : ¬ Digest.Run.Guessed (jointFs setup shape member base blocks A table aux hashJ)
      ((model30 (E := K) (Coord := Coord) member).positions
        ((simPub setup shape member base blocks A table aux hashJ).withSponge Replay.Duplex.empty)
        (jointFs setup shape member base blocks A table aux hashJ))
      (fun x => (hashJ (.inl x)).1) (jointNative setup shape member base blocks A table aux hashJ)) :
    (O₀).accepts setup packageWidths step control Extract.Page.read head
      (joinTower_shared member base blocks (s₀ + t) _)
      (played (jointProver setup shape member base blocks A aux hashJ) table) := by
  obtain ⟨messages, rest, tLast, eLast, answer, decoded, ideal, last, long, wires, readings⟩ :=
    joint_reads setup shape member base blocks A apart layout terminalSetup expanded rootShape
      registered scripted inside sizes three fits table aux hashJ accepted good unique fresh
      ((jointGame setup shape base A).eval
        (jointSeen setup shape member base blocks A table aux hashJ) hashJ).2.2 ()
  rw [jointProver_played setup shape member base blocks A layout scripted table aux hashJ]
  exact accepts_of_reads setup packageWidths step control shape member base blocks commitments
    head layout terminalSetup expanded rootShape registered
    (sessionOf one₀ fun m => (hashJ (.inr m)).2)
    (simPoint setup shape member base blocks A table aux hashJ)
    (jointPoint_length setup shape A _ hashJ) ran _ _ _ accepted messages rest tLast eLast answer
    decoded ideal last _ long wires readings

end Accepts

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
