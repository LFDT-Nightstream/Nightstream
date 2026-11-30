import NightstreamFPrime.Export.BoundedDepth.FinalKey30InterleavedLaw

/-! The session term of the joint recording prover of the interleaved adversary of the join of the
byte verifier with the final verifier over `crates/ns-compress/artifacts/key30.aks` (`SPEC.md`
Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47 with (212), the
paragraph "Simulation"; `SECURITY_MODEL.md`, `[SPONGE]` under `[P2-PERM]`, and `[KECCAK]`).

- `cutAt`, `upTo_eq_cutAt`, `guessed_iff_cutAt`: the queries to the first digest query of a
  message are a function of the trace, so `Digest.Run.Guessed` is a function of the trace.
- `guessed_closed`: the second bad event of a closed run is a bad event of the run, when the
  digest positions of each named key are positions of its key.
- `toSession` is a run of the two joint oracles as a run with the session oracle `H` as the
  digest oracle: the sponge part of a sponge answer is kept, and the table and the digest function
  answer from the joint tables. `trace_toSession`, `toSession_closed`, `toSession_jointGame`.
- `jointSessionBad` is the pair of bad events of the session oracle on the closed joint run.
  `jointSessionBad_session`: it is a bad event `SessionBad` of the session game for the four
  tables that the joint tables hold. `session_bad_sim_le`: in the joint recording prover, its
  probability is at most `(C(Q_P + 1, 2) + (Q_P + 1)·(Q + 587))/q^4`.
- `jointSession_unique`, `jointSession_fresh`: with no such bad event, two queries to `H` with one
  answer have one input, and a sponge key whose session value is the answer of `H` at an input has
  no query before the first query of this input. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

attribute [local instance low] Classical.propDecidable

section Cut

variable {Fs Challenge Msg Dgst Output : Type} [DecidableEq Msg]

/-- The queries of a list to the first digest query of `target`, with this query. -/
def cutAt (target : Msg) : List (Fs ⊕ Msg) → List (Fs ⊕ Msg)
  | [] => []
  | .inl point :: rest => .inl point :: cutAt target rest
  | .inr message :: rest =>
      if message = target then [.inr message] else .inr message :: cutAt target rest

theorem upTo_eq_cutAt (fs : Fs → Challenge) (hash : Msg → Dgst) (target : Msg)
    (run : Digest.Run Fs Challenge Msg Dgst Output) :
    run.upTo fs hash target = cutAt target (run.trace fs hash) := by
  induction run with
  | done output => rfl
  | challenge point next induction => exact congrArg (Sum.inl point :: ·) (induction (fs point))
  | digest message next induction =>
      by_cases same : message = target
      · simp only [Digest.Run.upTo, Digest.Run.trace, cutAt, ite_eq_left same]
      · simp only [Digest.Run.upTo, Digest.Run.trace, cutAt, ite_eq_right same, induction]

/-- The second bad event reads the run only through its trace. -/
theorem guessed_iff_cutAt (fs : Fs → Challenge) (positions : Fs ⊕ Msg → List Dgst)
    (hash : Msg → Dgst) (run : Digest.Run Fs Challenge Msg Dgst Output) :
    Digest.Run.Guessed fs positions hash run ↔
      ∃ message, Sum.inr message ∈ run.trace fs hash ∧
        hash message ∈ (cutAt message (run.trace fs hash)).flatMap positions := by
  unfold Digest.Run.Guessed
  simp only [upTo_eq_cutAt]

theorem cutAt_append {target : Msg} :
    ∀ {front : List (Fs ⊕ Msg)} (rest : List (Fs ⊕ Msg)), Sum.inr target ∉ front →
      cutAt target (front ++ rest) = front ++ cutAt target rest
  | [], _, _ => rfl
  | .inl point :: front, rest, absent => by
      show Sum.inl point :: cutAt target (front ++ rest) = _
      rw [cutAt_append rest fun inside => absent (List.mem_cons_of_mem _ inside)]
      rfl
  | .inr message :: front, rest, absent => by
      have other : message ≠ target := fun same => absent (by rw [same]; exact List.mem_cons_self ..)
      show (if message = target then [Sum.inr message] else
        Sum.inr message :: cutAt target (front ++ rest)) = _
      rw [ite_eq_right other]
      exact congrArg (Sum.inr message :: ·)
        (cutAt_append rest fun inside => absent (List.mem_cons_of_mem _ inside))

/-- A query before the first digest query of `target` is in the cut at `target`. -/
theorem mem_cutAt {target : Msg} {pre post : List (Fs ⊕ Msg)} {query : Fs ⊕ Msg}
    (absent : Sum.inr target ∉ pre) (other : query ≠ Sum.inr target) :
    query ∈ cutAt target (pre ++ query :: post) := by
  rw [cutAt_append _ absent]
  refine List.mem_append_right _ ?_
  rcases query with point | message
  · exact List.mem_cons_self ..
  · have apart : message ≠ target := fun same => other (by rw [same])
    show Sum.inr message ∈ (if message = target then [Sum.inr message] else
      Sum.inr message :: cutAt target post)
    rw [ite_eq_right apart]
    exact List.mem_cons_self ..

theorem upTo_asking (fs : Fs → Challenge) (hash : Msg → Dgst) (target : Msg) :
    ∀ (keys : List Fs) (run : Digest.Run Fs Challenge Msg Dgst Output),
      (Digest.Run.asking keys run).upTo fs hash target =
        keys.map Sum.inl ++ run.upTo fs hash target
  | [], _ => rfl
  | _ :: keys, run => congrArg (Sum.inl _ :: ·) (upTo_asking fs hash target keys run)

/-- The digest positions of the queries of a closed run to the first query of `target` are
positions of the queries of the run, when the positions of each named key are positions of its
key. -/
theorem positions_upTo_closed (deps : Fs → List Fs) (fs : Fs → Challenge)
    (positions : Fs ⊕ Msg → List Dgst) (hash : Msg → Dgst) (target : Msg)
    (sub : ∀ point, ∀ key ∈ deps point, ∀ d ∈ positions (.inl key), d ∈ positions (.inl point))
    (run : Digest.Run Fs Challenge Msg Dgst Output) :
    ∀ d ∈ ((run.closed deps).upTo fs hash target).flatMap positions,
      d ∈ (run.upTo fs hash target).flatMap positions := by
  induction run with
  | done output => exact fun d member => member
  | challenge point next induction =>
      intro d member
      have expand : ((Digest.Run.challenge point next).closed deps).upTo fs hash target =
          (deps point).map Sum.inl ++
            Sum.inl point :: ((next (fs point)).closed deps).upTo fs hash target :=
        upTo_asking fs hash target (deps point) _
      rw [expand, List.flatMap_append, List.flatMap_cons] at member
      show d ∈ (Sum.inl point :: (next (fs point)).upTo fs hash target).flatMap positions
      rw [List.flatMap_cons]
      rcases List.mem_append.mp member with early | late
      · obtain ⟨query, inside, hit⟩ := List.mem_flatMap.mp early
        obtain ⟨key, keyIn, rfl⟩ := List.mem_map.mp inside
        exact List.mem_append_left _ (sub point key keyIn d hit)
      · rcases List.mem_append.mp late with here | rest
        · exact List.mem_append_left _ here
        · exact List.mem_append_right _ (induction (fs point) d rest)
  | digest message next induction =>
      intro d member
      change d ∈ (if message = target then [Sum.inr message] else
        Sum.inr message :: ((next (hash message)).closed deps).upTo fs hash target).flatMap
          positions at member
      change d ∈ (if message = target then [Sum.inr message] else
        Sum.inr message :: (next (hash message)).upTo fs hash target).flatMap positions
      by_cases same : message = target
      · rw [ite_eq_left same] at member ⊢
        exact member
      · rw [ite_eq_right same, List.flatMap_cons] at member ⊢
        rcases List.mem_append.mp member with here | rest
        · exact List.mem_append_left _ here
        · exact List.mem_append_right _ (induction (hash message) d rest)

/-- The second bad event of a closed run is a bad event of the run, when the digest positions of
each named key are positions of its key. -/
theorem guessed_closed (deps : Fs → List Fs) (fs : Fs → Challenge)
    (positions : Fs ⊕ Msg → List Dgst) (hash : Msg → Dgst)
    (sub : ∀ point, ∀ key ∈ deps point, ∀ d ∈ positions (.inl key), d ∈ positions (.inl point))
    (run : Digest.Run Fs Challenge Msg Dgst Output)
    (guessed : Digest.Run.Guessed fs positions hash (run.closed deps)) :
    Digest.Run.Guessed fs positions hash run := by
  obtain ⟨message, queried, hit⟩ := guessed
  refine ⟨message, ?_, positions_upTo_closed deps fs positions hash message sub run _ hit⟩
  rw [← Digest.Run.mem_queries_iff, ← Digest.Run.toComp_closed deps fs run,
    Digest.Run.mem_queries_iff]
  exact queried

end Cut

section Session

variable {Fs Point Y R Msg In Dig Sess X : Type}

/-- A run of the two joint oracles as a run with the session oracle `H` as its digest oracle: a
sponge query asks the sponge part and takes the table part of `fsJ`, a query to the table and a
query to the digest function take the answers of `fsJ` and `hashJ`, and a query to `H` asks the
session part and takes the digest part of `hashJ`. -/
def toSession (fsJ : Fs ⊕ Point → Y × R) (hashJ : Msg ⊕ In → Dig × Sess) :
    Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X → Digest.Run Fs Y In Sess X
  | .done x => .done x
  | .challenge (.inl key) next =>
      .challenge key fun y => toSession fsJ hashJ (next (y, (fsJ (.inl key)).2))
  | .challenge (.inr point) next => toSession fsJ hashJ (next (fsJ (.inr point)))
  | .digest (.inl message) next => toSession fsJ hashJ (next (hashJ (.inl message)))
  | .digest (.inr input) next =>
      .digest input fun s => toSession fsJ hashJ (next ((hashJ (.inr input)).1, s))

/-- The query of a run with the session oracle as its digest oracle for a query of a joint
run. -/
def sessionQuery : (Fs ⊕ Point) ⊕ (Msg ⊕ In) → Option (Fs ⊕ In)
  | .inl (.inl key) => some (.inl key)
  | .inl (.inr _) => none
  | .inr (.inl _) => none
  | .inr (.inr input) => some (.inr input)

variable (fsJ : Fs ⊕ Point → Y × R) (hashJ : Msg ⊕ In → Dig × Sess)

theorem trace_toSession (run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X) :
    (toSession fsJ hashJ run).trace (fun key => (fsJ (.inl key)).1)
        (fun input => (hashJ (.inr input)).2) =
      (run.trace fsJ hashJ).filterMap sessionQuery := by
  induction run with
  | done x => rfl
  | challenge point next induction =>
      cases point with
      | inl key => exact congrArg (Sum.inl key :: ·) (induction (fsJ (.inl key)))
      | inr point => exact induction (fsJ (.inr point))
  | digest message next induction =>
      cases message with
      | inl message => exact induction (hashJ (.inl message))
      | inr input => exact congrArg (Sum.inr input :: ·) (induction (hashJ (.inr input)))

theorem toSession_asking :
    ∀ (keys : List Fs) (run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X),
      toSession fsJ hashJ (Digest.Run.asking (keys.map Sum.inl) run) =
        Digest.Run.asking keys (toSession fsJ hashJ run)
  | [], _ => rfl
  | key :: keys, run => by
      show Digest.Run.challenge key
          (fun _ => toSession fsJ hashJ (Digest.Run.asking (keys.map Sum.inl) run)) =
        Digest.Run.challenge key fun _ => Digest.Run.asking keys (toSession fsJ hashJ run)
      rw [toSession_asking keys run]

/-- `toSession` of a closed joint run is the closed run of `toSession`, when a sponge key names
sponge keys and a key of the table names no key. -/
theorem toSession_closed (deps : Fs → List Fs)
    (run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X) :
    toSession fsJ hashJ (run.closed (Sum.elim (fun key => (deps key).map Sum.inl) fun _ => [])) =
      (toSession fsJ hashJ run).closed deps := by
  induction run with
  | done x => rfl
  | challenge point next induction =>
      cases point with
      | inl key =>
          show toSession fsJ hashJ (Digest.Run.asking ((deps key).map Sum.inl)
              (Digest.Run.challenge (Sum.inl key) fun answer =>
                (next answer).closed (Sum.elim (fun key => (deps key).map Sum.inl) fun _ => []))) =
            Digest.Run.asking (deps key) (Digest.Run.challenge key fun y =>
              (toSession fsJ hashJ (next (y, (fsJ (.inl key)).2))).closed deps)
          rw [toSession_asking]
          exact congrArg (Digest.Run.asking (deps key))
            (congrArg (Digest.Run.challenge key) (funext fun y => induction _))
      | inr point => exact induction (fsJ (.inr point))
  | digest message next induction =>
      cases message with
      | inl message => exact induction (hashJ (.inl message))
      | inr input => exact congrArg (Digest.Run.digest input) (funext fun s => induction _)

theorem toSession_bind {X' : Type}
    (f : X → Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X')
    (run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X) :
    toSession fsJ hashJ (run.bind f) =
      (toSession fsJ hashJ run).bind fun x => toSession fsJ hashJ (f x) := by
  induction run with
  | done x => rfl
  | challenge point next induction =>
      cases point with
      | inl key => exact congrArg (Digest.Run.challenge key) (funext fun y => induction _)
      | inr point => exact induction (fsJ (.inr point))
  | digest message next induction =>
      cases message with
      | inl message => exact induction (hashJ (.inl message))
      | inr input => exact congrArg (Digest.Run.digest input) (funext fun s => induction _)

theorem toSession_map {X' : Type} (f : X → X')
    (run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X) :
    toSession fsJ hashJ (run.map f) = (toSession fsJ hashJ run).map f := by
  induction run with
  | done x => rfl
  | challenge point next induction =>
      cases point with
      | inl key => exact congrArg (Digest.Run.challenge key) (funext fun y => induction _)
      | inr point => exact induction (fsJ (.inr point))
  | digest message next induction =>
      cases message with
      | inl message => exact induction (hashJ (.inl message))
      | inr input => exact congrArg (Digest.Run.digest input) (funext fun s => induction _)

theorem toSession_liftRun (run : Digest.Run Fs Y Msg Dig X) :
    toSession fsJ hashJ (liftRun (Point' := Point) (Reply := R) (In := In) (Sess := Sess) run) =
      withDigests (fun message => (hashJ (.inl message)).1) run := by
  induction run with
  | done x => rfl
  | challenge key next induction =>
      exact congrArg (Digest.Run.challenge key) (funext fun y => induction y)
  | digest message next induction => exact induction _

theorem toSession_toRun {Q Out : Type} (g : Q → Point)
    (A : Interleaved Q R In Sess Fs Y Msg Dig Out) :
    toSession fsJ hashJ (A.toRun g) =
      A.sessionRun ((fun point => (fsJ (.inr point)).2) ∘ g)
        (fun message => (hashJ (.inl message)).1) := by
  induction A with
  | done out => rfl
  | table point next induction => exact induction _
  | session input next induction =>
      exact congrArg (Digest.Run.digest input) (funext fun s => induction s)
  | challenge point next induction =>
      exact congrArg (Digest.Run.challenge point) (funext fun y => induction y)
  | digest message next induction => exact induction _

theorem toSession_ofComp_bind {Z : Type} (computation : OracleComp Point R Z)
    (f : Z → Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X) :
    toSession fsJ hashJ ((ofComp (Fs := Fs) (Y := Y) (Msg := Msg) (Dig := Dig) (In := In)
        (Sess := Sess) computation).bind f) =
      toSession fsJ hashJ (f (computation.run fun point => (fsJ (.inr point)).2)) := by
  induction computation with
  | done z => rfl
  | query point next induction => exact induction _

variable {fsJ hashJ}

/-- The first bad event of `toSession` reads the joint run only through its trace. -/
theorem collided_toSession_congr {other : Fs ⊕ Point → Y × R}
    {run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X}
    (same : run.trace fsJ hashJ = run.trace other hashJ) :
    Digest.Run.Collided (fun key => (fsJ (.inl key)).1) (fun input => (hashJ (.inr input)).2)
        (toSession fsJ hashJ run) ↔
      Digest.Run.Collided (fun key => (other (.inl key)).1) (fun input => (hashJ (.inr input)).2)
        (toSession other hashJ run) := by
  unfold Digest.Run.Collided
  rw [trace_toSession, trace_toSession, same]

/-- The second bad event of `toSession` reads the joint run only through its trace. -/
theorem guessed_toSession_congr [DecidableEq In] (positions : Fs ⊕ In → List Sess)
    {other : Fs ⊕ Point → Y × R}
    {run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X}
    (same : run.trace fsJ hashJ = run.trace other hashJ) :
    Digest.Run.Guessed (fun key => (fsJ (.inl key)).1) positions
        (fun input => (hashJ (.inr input)).2) (toSession fsJ hashJ run) ↔
      Digest.Run.Guessed (fun key => (other (.inl key)).1) positions
        (fun input => (hashJ (.inr input)).2) (toSession other hashJ run) := by
  rw [guessed_iff_cutAt, guessed_iff_cutAt, trace_toSession, trace_toSession, same]

/-- With no first bad event of `toSession`, two queries to the session oracle of the joint run
with one answer have one input. -/
theorem unique_of_toSession {run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X}
    (unique : ¬ Digest.Run.Collided (fun key => (fsJ (.inl key)).1)
      (fun input => (hashJ (.inr input)).2) (toSession fsJ hashJ run))
    {input input' : In} (queried : Sum.inr (Sum.inr input) ∈ run.trace fsJ hashJ)
    (queried' : Sum.inr (Sum.inr input') ∈ run.trace fsJ hashJ)
    (same : (hashJ (.inr input)).2 = (hashJ (.inr input')).2) : input = input' := by
  by_contra apart
  refine unique ⟨input, ?_, input', ?_, apart, same⟩
  · rw [trace_toSession]
    exact List.mem_filterMap.mpr ⟨_, queried, rfl⟩
  · rw [trace_toSession]
    exact List.mem_filterMap.mpr ⟨_, queried', rfl⟩

/-- With no second bad event of `toSession`, a sponge key with a query before the first query of
an input to the session oracle has no digest position at the answer of this input. -/
theorem fresh_of_toSession [DecidableEq In] (positions : Fs ⊕ In → List Sess)
    {run : Digest.Run (Fs ⊕ Point) (Y × R) (Msg ⊕ In) (Dig × Sess) X}
    (fresh : ¬ Digest.Run.Guessed (fun key => (fsJ (.inl key)).1) positions
      (fun input => (hashJ (.inr input)).2) (toSession fsJ hashJ run))
    {input : In} (queried : Sum.inr (Sum.inr input) ∈ run.trace fsJ hashJ)
    {pre post : List ((Fs ⊕ Point) ⊕ (Msg ⊕ In))} {key : Fs}
    (split : run.trace fsJ hashJ = pre ++ Sum.inl (Sum.inl key) :: post)
    (before : Sum.inr (Sum.inr input) ∉ pre) :
    (hashJ (.inr input)).2 ∉ positions (.inl key) := by
  intro hit
  rw [guessed_iff_cutAt, trace_toSession, split] at fresh
  refine fresh ⟨input, ?_, ?_⟩
  · rw [← split]
    exact List.mem_filterMap.mpr ⟨_, queried, rfl⟩
  · have absent : Sum.inr input ∉ pre.filterMap sessionQuery := by
      intro inside
      obtain ⟨query, member, mapped⟩ := List.mem_filterMap.mp inside
      rcases query with (k | a) | (m | i)
      · cases mapped
      · cases mapped
      · cases mapped
      · obtain rfl : i = input := Sum.inr.inj (Option.some.inj mapped)
        exact before member
    rw [List.filterMap_append, List.filterMap_cons_some (f := sessionQuery)
      (a := Sum.inl (Sum.inl key)) (b := Sum.inl key) rfl]
    exact List.mem_flatMap.mpr ⟨Sum.inl key, mem_cutAt absent (by simp), hit⟩

end Session

section Deps

/-- The session value of a key named by a sponge key is the session value of the sponge key: the
events of a named key are older events of the key. -/
theorem sessionValues_dep {L B C S : ℕ} {point key : Replay.Sponge.Base L B C}
    (dep : key ∈ Replay.deps S point) {h : Fin 4 → F} (has : h ∈ sessionValues key.events) :
    h ∈ sessionValues point.events := by
  obtain ⟨before, count, sub, inside, found⟩ := Replay.depsOf_mem S dep
  obtain ⟨parts, -⟩ := Replay.Sponge.split_eq_some.mp found
  have below : before <:+ point.events := (List.suffix_cons _ _).trans inside
  have suffix : key.events <:+ point.events := by
    rw [parts] at below
    exact (List.suffix_append sub.events key.events).trans below
  unfold sessionValues at has
  split at has
  · rename_i known
    obtain rfl := List.mem_singleton.mp has
    have event := Classical.choose_spec known
    obtain ⟨front, joined⟩ := suffix
    have long : 1 < key.events.reverse.length := by
      by_contra short
      have none : Replay.sessionEvent key.events = none :=
        List.getElem?_eq_none (by omega)
      exact absurd (none.symm.trans event) (by simp)
    have older : Replay.sessionEvent point.events = Replay.sessionEvent key.events := by
      show point.events.reverse[1]? = key.events.reverse[1]?
      rw [← joined, List.reverse_append, List.getElem?_append_left long]
    rw [sessionValues_eq (older.trans event)]
    exact List.mem_singleton_self _
  · cases has

end Deps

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

variable (A : Interleaved
    {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) //
      a.rest.length < finalRoot (laidSetup setup shape) shape}
    (Option Coord → CodeSlot K)
    (Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)) (Fin 4 → F)
    (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
    ((ℕ → Key30.Wire r K) × ByteArray))

/-- The closed joint run: the joint game with the named keys `jointDeps` before each sponge
query. -/
noncomputable abbrev jointClosed :
    Digest.Run (Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t))
      (Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
      (Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) (Replay.Bytes 32 × (Fin 4 → F))
      (((ℕ → Key30.Wire r K) × ByteArray) ×
        Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) × Replay.Outcome) :=
  (jointGame setup shape base A).closed (jointDeps setup shape (S := S))

/-- The bad events of the session oracle on the closed joint run, for the joint tables `fsJ` and
`hashJ` (Akita Lemma 10.47 for the digest type of the session, with `H` as the digest oracle): two
different inputs of `H` with one answer, or the answer of a first query of an input to `H` that is
the session value of an earlier sponge query, a named key included. -/
def jointSessionBad
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) : Prop :=
  Digest.Run.Collided (fun key => (fsJ (.inl key)).1) (fun m => (hashJ (.inr m)).2)
      (toSession fsJ hashJ (jointClosed setup shape base A)) ∨
    Digest.Run.Guessed (fun key => (fsJ (.inl key)).1) sessionPositions
      (fun m => (hashJ (.inr m)).2) (toSession fsJ hashJ (jointClosed setup shape base A))

omit [Fintype Coord] [DecidableEq Coord] in
/-- The trace of `toSession` of the joint game is the trace of the session game for the tables
that the joint tables hold. -/
theorem toSession_jointGame
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    (toSession fsJ hashJ (jointGame setup shape base A)).trace (fun key => (fsJ (.inl key)).1)
        (fun m => (hashJ (.inr m)).2) =
      (sessionGame setup shape base A (fun a => (fsJ (.inr a)).2)
        (fun x => (hashJ (.inl x)).1)).trace (fun key => (fsJ (.inl key)).1)
        (fun m => (hashJ (.inr m)).2) := by
  unfold jointGame sessionGame
  rw [toSession_bind, toSession_toRun, Digest.Run.trace_bind, Digest.Run.trace_bind]
  refine congrArg (_ ++ ·) ?_
  generalize (A.sessionRun ((fun point => (fsJ (.inr point)).2) ∘ Subtype.val) fun message =>
    (hashJ (.inl message)).1).eval (fun key => (fsJ (.inl key)).1)
      (fun m => (hashJ (.inr m)).2) = out
  rw [toSession_ofComp_bind]
  have walked : ((transcript (s₀ + t) fun _ => True).walk out.1 s₀
      ((transcript (s₀ + t) fun _ => True).root out.1)).run (fun a => (fsJ (.inr a)).2) =
      pointOf s₀ out.1 (fun a => (fsJ (.inr a)).2) := by
    have run := (transcript (s₀ + t) fun _ => True).run_walk out.1 (fun a => (fsJ (.inr a)).2) s₀ 0
    rw [Nat.zero_add] at run
    exact run
  rw [walked]
  show Sum.inr _ :: (toSession fsJ hashJ ((liftRun _).map _)).trace _ _ =
    Sum.inr _ :: (withDigests _ _).trace _ _
  rw [toSession_map, toSession_liftRun, Digest.Run.trace_map]

omit [Fintype Coord] [DecidableEq Coord] in
/-- A bad event of the session oracle on the closed joint run is a bad event `SessionBad` of the
session game for the table `T`, the session oracle `H`, the sponge and the digest function that
the joint tables hold. -/
theorem jointSessionBad_session
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (bad : jointSessionBad setup shape base A fsJ hashJ) :
    SessionBad setup shape base A (fun a => (fsJ (.inr a)).2) (fun m => (hashJ (.inr m)).2)
      (fun key => (fsJ (.inl key)).1) (fun x => (hashJ (.inl x)).1) := by
  have closed : toSession fsJ hashJ (jointClosed setup shape base A) =
      (toSession fsJ hashJ (jointGame setup shape base A)).closed (Replay.deps S) :=
    toSession_closed fsJ hashJ (Replay.deps S) _
  have same := toSession_jointGame setup shape base A fsJ hashJ
  unfold jointSessionBad at bad
  rw [closed] at bad
  unfold SessionBad
  rcases bad with collided | guessed
  · left
    have open_ := (Digest.Run.collided_closed (Replay.deps S) _ _ _).mp collided
    unfold Digest.Run.Collided at open_ ⊢
    rw [← same]
    exact open_
  · right
    have open_ := guessed_closed (Replay.deps S) _ sessionPositions _
      (fun point key dep d hit => by
        rw [sessionPositions_inl] at hit ⊢
        exact sessionValues_dep dep hit) _ guessed
    rw [guessed_iff_cutAt] at open_ ⊢
    rw [← same]
    exact open_

/-- Four expectations in the order `z`, `h`, `x`, `t` are the four expectations in the order
`t`, `h`, `x`, `z`. -/
theorem expect_order {T H X Z : Type} [Fintype T] [Fintype H] [Fintype X] [Fintype Z]
    (f : T → H → X → Z → ℝ) :
    𝔼 z, 𝔼 h, 𝔼 x, 𝔼 t, f t h x z = 𝔼 t, 𝔼 h, 𝔼 x, 𝔼 z, f t h x z := by
  calc 𝔼 z, 𝔼 h, 𝔼 x, 𝔼 t, f t h x z = 𝔼 z, 𝔼 h, 𝔼 t, 𝔼 x, f t h x z :=
        Finset.expect_congr rfl fun z _ => Finset.expect_congr rfl fun h _ =>
          Finset.expect_comm _ _ _
    _ = 𝔼 z, 𝔼 t, 𝔼 h, 𝔼 x, f t h x z :=
        Finset.expect_congr rfl fun z _ => Finset.expect_comm _ _ _
    _ = 𝔼 t, 𝔼 z, 𝔼 h, 𝔼 x, f t h x z := Finset.expect_comm _ _ _
    _ = 𝔼 t, 𝔼 h, 𝔼 z, 𝔼 x, f t h x z :=
        Finset.expect_congr rfl fun t _ => Finset.expect_comm _ _ _
    _ = 𝔼 t, 𝔼 h, 𝔼 x, 𝔼 z, f t h x z :=
        Finset.expect_congr rfl fun t _ => Finset.expect_congr rfl fun h _ =>
          Finset.expect_comm _ _ _

/-- The session term in the joint recording prover (Akita Lemma 10.47 with (212) for the digest
type of the session, the paragraph "Simulation"): for an interleaved adversary with at most `Q_P`
queries to `H` and at most `Q` sponge queries, with a uniform table of the final verifier, a
uniform `aux` and a uniform pair of digest oracles, the probability of a bad event of the session
oracle on the closed joint run with the joint table that the algorithm sees is at most
`(C(Q_P + 1, 2) + (Q_P + 1)·(Q + 587))/q^4`. The joint table has the law of a uniform table
(`Replay.Simulate.oracleDeps_law`), and the event is a bad event of the session game
(`jointSessionBad_session`, `session_bad_le`). -/
theorem session_bad_sim_le {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) (inside : 586 < t)
    {tables sessions queries digests : ℕ} (bounded : A.Bound tables sessions queries digests) :
    𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
      𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
        𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
            Replay.Bytes 32 × (Fin 4 → F),
          (if jointSessionBad setup shape base A
              (Replay.Simulate.oracleDeps (jointResolve setup shape member base)
                (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux
                hashJ (jointClosed setup shape base A) []) hashJ
            then (1 : ℝ) else 0) ≤
      (((sessions + 1).choose 2 + (sessions + 1) * (queries + 587) : ℕ) : ℝ) /
        (fieldModulus : ℝ) ^ 4 := by
  have law : ∀ hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F),
      𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
        𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
            Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
          (if jointSessionBad setup shape base A
              (Replay.Simulate.oracleDeps (jointResolve setup shape member base)
                (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux
                hashJ (jointClosed setup shape base A) []) hashJ
            then (1 : ℝ) else 0) =
        𝔼 fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
            Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
          (if jointSessionBad setup shape base A fsJ hashJ then (1 : ℝ) else 0) := fun hashJ =>
    Replay.Simulate.oracleDeps_law (jointResolve setup shape member base)
      (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks)
      (back := jointBack setup shape member base fun m => (hashJ (.inr m)).2) hashJ
      (jointResolve_local setup shape member base layout scripted) (jointDeps_closed setup shape)
      (fun fs record honest point address resolved =>
        jointResolve_back setup shape member base layout scripted inside hashJ fs record honest
          point address resolved)
      (jointPhi_fibres setup shape member blocks) (jointClosed setup shape base A) [] (by simp)
      (fun fsJ => if jointSessionBad setup shape base A fsJ hashJ then (1 : ℝ) else 0)
      fun fsJ other same => by
        have traces : (jointClosed setup shape base A).trace fsJ hashJ =
            (jointClosed setup shape base A).trace other hashJ := by
          rw [← Digest.Run.map_answered, same, Digest.Run.map_answered]
        exact Replay.indicator_congr (or_congr (collided_toSession_congr traces)
          (guessed_toSession_congr sessionPositions traces))
  have bound := session_bad_le setup shape base A member layout bounded
  calc _ = 𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Bytes 32 × (Fin 4 → F),
        𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
          𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
              Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
            (if jointSessionBad setup shape base A
                (Replay.Simulate.oracleDeps (jointResolve setup shape member base)
                  (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux
                  hashJ (jointClosed setup shape base A) []) hashJ
              then (1 : ℝ) else 0) :=
        (Finset.expect_congr rfl fun _ _ => Finset.expect_comm _ _ _).trans
          (Finset.expect_comm _ _ _)
    _ = 𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Bytes 32 × (Fin 4 → F),
        𝔼 fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
            Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
          (if jointSessionBad setup shape base A fsJ hashJ then (1 : ℝ) else 0) :=
        Finset.expect_congr rfl fun hashJ _ => law hashJ
    _ ≤ 𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Bytes 32 × (Fin 4 → F),
        𝔼 fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
            Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
          (if SessionBad setup shape base A (fun a => (fsJ (.inr a)).2)
              (fun m => (hashJ (.inr m)).2) (fun key => (fsJ (.inl key)).1)
              (fun x => (hashJ (.inl x)).1) then (1 : ℝ) else 0) :=
        Finset.expect_le_expect fun hashJ _ => Finset.expect_le_expect fun fsJ _ => by
          by_cases bad : jointSessionBad setup shape base A fsJ hashJ
          · rw [ite_eq_left bad, ite_eq_left (jointSessionBad_session setup shape base A fsJ hashJ bad)]
          · rw [ite_eq_right bad]
            split <;> norm_num
    _ = 𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 H : Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F,
          𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
            𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
              (if SessionBad setup shape base A table H fs hash then (1 : ℝ) else 0) := by
        refine (expect_sum_prod (fun hash H => 𝔼 fsJ : Replay.Sponge.Base L B C ⊕
            Address (Key30.Wire r K) (s₀ + t) → Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
          (if SessionBad setup shape base A (fun a => (fsJ (.inr a)).2) H
              (fun key => (fsJ (.inl key)).1) hash then (1 : ℝ) else 0))).trans ?_
        exact Finset.expect_congr rfl fun hash _ => Finset.expect_congr rfl fun H _ =>
          expect_sum_prod (fun fs table =>
            if SessionBad setup shape base A table H fs hash then (1 : ℝ) else 0)
    _ = 𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
        𝔼 H : Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F,
          𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
            𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
              (if SessionBad setup shape base A table H fs hash then (1 : ℝ) else 0) :=
        expect_order fun table H fs hash =>
          if SessionBad setup shape base A table H fs hash then (1 : ℝ) else 0
    _ ≤ _ := bound

omit [Fintype Coord] [DecidableEq Coord] in
/-- With no bad event of the session oracle, two queries to `H` of the closed joint run with one
answer have one input. -/
theorem jointSession_unique
    {fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K)}
    {hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)}
    (good : ¬ jointSessionBad setup shape base A fsJ hashJ)
    {m m' : Address (Key30.Wire r K) (s₀ + t)}
    (queried : Sum.inr (Sum.inr m) ∈ (jointClosed setup shape base A).trace fsJ hashJ)
    (queried' : Sum.inr (Sum.inr m') ∈ (jointClosed setup shape base A).trace fsJ hashJ)
    (same : (hashJ (.inr m)).2 = (hashJ (.inr m')).2) : m = m' :=
  unique_of_toSession (fsJ := fsJ) (hashJ := hashJ) (run := jointClosed setup shape base A)
    (fun collided => good (Or.inl collided)) queried queried' same

omit [Fintype Coord] [DecidableEq Coord] in
/-- With no bad event of the session oracle, a sponge key with a query of the closed joint run
before the first query of an input `m` to `H` does not have the answer of `H` at `m` as its session
value. -/
theorem jointSession_fresh
    {fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K)}
    {hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)}
    (good : ¬ jointSessionBad setup shape base A fsJ hashJ)
    {m : Address (Key30.Wire r K) (s₀ + t)}
    (queried : Sum.inr (Sum.inr m) ∈ (jointClosed setup shape base A).trace fsJ hashJ)
    {pre post : List ((Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t)) ⊕
      (Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)))} {key : Replay.Sponge.Base L B C}
    (split : (jointClosed setup shape base A).trace fsJ hashJ =
      pre ++ Sum.inl (Sum.inl key) :: post)
    (before : Sum.inr (Sum.inr m) ∉ pre) :
    (hashJ (.inr m)).2 ∉ sessionValues key.events := by
  have fresh := fresh_of_toSession (fsJ := fsJ) (hashJ := hashJ)
    (run := jointClosed setup shape base A) sessionPositions
    (fun guessed => good (Or.inr guessed)) queried split before
  rw [sessionPositions_inl] at fresh
  exact fresh

end Joint

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
