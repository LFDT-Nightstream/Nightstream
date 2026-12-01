import NightstreamFPrime.Export.BoundedDepth.FinalKey30Sound

/-! The byte verifier of the Akita opening and the final verifier over
`crates/ns-compress/artifacts/key30.aks` for a sequential adversary (SPEC.md Algorithm 10;
Akita, ePrint 2026/1983, revision of 2026-11-23, Section 10.3 and Lemma 10.47, the paragraph
"Simulation"; `SECURITY_MODEL.md`, `[KECCAK]`).

- `byteProver` is the recording prover `Replay.Model.closedProver` of `Replay.model30` for the
  public input `Replay.pubOf30` of a prefix of the final transcript and the bytes of the duplex
  adversary. `finalProver` is
  `joinProver` of a prefix adversary, whose keys have stages before the batching root `finalRoot`,
  and of `byteProver`.
- `final_bytes_join`: the pointwise step. When the final verifier checks the stages before the
  batching root on the transcript of the prefix adversary (`Compose.Ran`), and the byte verifier
  accepts the bytes in the recording prover on the joined keys with no bad event of Akita Lemma
  10.47, the final verifier `Opening.accepts` of `joinOpening` accepts the transcript of
  `finalProver`.
- `oracleDeps_agree`, `seen_agree`, `bad_agree`: the recording prover reads the table of the
  model only at the keys of the stages. `bytes_bad_le`: the digest term of (213) on the table of
  the joined keys (`expect_graft`).
- `Opening.extraction_spread`: the extraction form of `Opening.knowledge_spread`.
- `key30_final_bytes_sound`: the bound for the sequential adversary. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public Blocks30 tower30 flat30
  Registered30 layout30 fold30 pubOf30 Fq model30 openGame drawBytes30 Hyp30 Readings30 Message)

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open NightstreamFPrime.Export.BoundedDepth.FinalAkita
open FinalCommon (laidSetup played played_eq)

attribute [local instance low] Classical.propDecidable

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

section Lift

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] {Coord : Type}
  [Fintype Coord] [DecidableEq Coord] {r : Key30.Row}

/-- `Readings30` reads a transcript only through its answers. -/
theorem readings30_replies {pub : Public} {proof : ByteArray} {messages : Array Message}
    {answer : List Replay.Duplex.Event → ℕ → ByteArray} {blocks : Blocks30 r Coord} {total total' : ℕ}
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    {point' : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total'}
    (same : ∀ k, point'.reply k = point.reply k)
    (reads : Readings30 r pub proof messages answer blocks point) :
    Readings30 r pub proof messages answer blocks point' :=
  ⟨fun k below reply at_ => reads.work k below reply ((same k).symm.trans at_),
    fun k below d drawn reply at_ => reads.field k below d drawn reply ((same k).symm.trans at_),
    fun k here reply at_ => reads.root k here reply ((same k).symm.trans at_),
    fun k here reply at_ => reads.level₁ k here reply ((same k).symm.trans at_),
    fun k here reply at_ => reads.level₂ k here reply ((same k).symm.trans at_),
    fun k here reply at_ => reads.level₃ k here reply ((same k).symm.trans at_),
    fun k here reply at_ => reads.level₄ k here reply ((same k).symm.trans at_),
    fun k here reply at_ => reads.level₅ k here reply ((same k).symm.trans at_),
    fun k here reply at_ => reads.level₆ k here reply ((same k).symm.trans at_),
    fun k here reply at_ => reads.terminal k here reply ((same k).symm.trans at_)⟩

end Lift

section Generic

variable {Wire Reply : Type} {s t : ℕ}

/-- A transcript of `t` stages as a transcript of `s + t` stages. -/
def Prefix.lift (s : ℕ) (q : Prefix Wire Reply t) : Prefix Wire Reply (s + t) :=
  ⟨q.first, q.rest, q.short.trans (Nat.le_add_left t s)⟩

/-- The message at the stage `s` of the joined transcript is `merge q.first`. -/
theorem joinPrefix_wire (one : 1 ≤ s) (merge : Wire → Wire) {p : Prefix Wire Reply (s + t)}
    (long : s ≤ p.rest.length) (q : Prefix Wire Reply t) :
    (joinPrefix one merge p q).wire s = merge q.first := by
  obtain ⟨answer, -, restEq⟩ := joinPrefix_rest one (merge' := merge) long q
  obtain ⟨k, rfl⟩ : ∃ k, s = k + 1 := ⟨s - 1, by omega⟩
  have size : (p.rest.take (k + 1 - 1)).length = k := by
    rw [List.length_take]
    omega
  show (((joinPrefix one merge p q).rest[k]?).map Prod.snd).getD _ = _
  rw [restEq, List.getElem?_append_right (by omega), size, Nat.sub_self]
  rfl

/-- From the stage `s`, the joined transcript has the stages of `q`. -/
theorem joinPrefix_drop (one : 1 ≤ s) (merge : Wire → Wire) {p : Prefix Wire Reply (s + t)}
    (long : s ≤ p.rest.length) (q : Prefix Wire Reply t) :
    ((joinPrefix one merge p q).drop s).rest = q.rest := by
  obtain ⟨answer, -, restEq⟩ := joinPrefix_rest one (merge' := merge) long q
  have size : (p.rest.take (s - 1)).length = s - 1 := by
    rw [List.length_take]
    omega
  show (joinPrefix one merge p q).rest.drop s = q.rest
  rw [restEq, List.drop_append, List.drop_eq_nil_of_le (by omega), List.nil_append, size,
    show s - (s - 1) = 1 by omega]
  rfl

end Generic

section Tables

open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate (Cache reads settle settleAll
  simulateDeps oracleDeps)

variable {Fs Y Msg Dig Addr Reply Output : Type} [DecidableEq Fs]
  (resolve : (Fs → Y) → List (Msg × Dig) → Fs → Option Addr) (deps : Fs → List Fs)
  (φ : Fs → Reply × Y → Y) {keys : Set Addr}
  (resolved : ∀ fs record point address, resolve fs record point = some address → address ∈ keys)
  {table table' : Addr → Reply} (agree : ∀ address ∈ keys, table address = table' address)
  (aux : Fs → Y)

omit [DecidableEq Fs] in
include agree in
/-- The table that a cache gives reads the table of the oracle only at the addresses of the
cache. -/
theorem reads_agree (cache : Cache Fs Addr)
    (named : ∀ point address, cache point = some (some address) → address ∈ keys) :
    reads φ cache table aux = reads φ cache table' aux := by
  funext point
  unfold Replay.Simulate.reads
  rcases found : cache point with _ | slot
  · rfl
  · rcases slot with _ | address
    · rfl
    · show φ point (table address, aux point) = φ point (table' address, aux point)
      rw [agree address (named point address found)]

include resolved agree in
/-- The recording prover reads the table of the oracle only at the addresses that `resolve`
gives: two tables that agree on these addresses give the same simulation, and its cache names
only these addresses. -/
theorem simulateDeps_agree (hash : Msg → Dig) (run : Digest.Run Fs Y Msg Dig Output) :
    ∀ (cache : Cache Fs Addr) (record : List (Msg × Dig)),
      (∀ point address, cache point = some (some address) → address ∈ keys) →
      simulateDeps resolve deps φ table aux hash run cache record =
          simulateDeps resolve deps φ table' aux hash run cache record ∧
        ∀ point address, (simulateDeps resolve deps φ table aux hash run cache record).2.1 point =
          some (some address) → address ∈ keys := by
  have settled : ∀ (record : List (Msg × Dig)) (pending : List Fs) (cache : Cache Fs Addr),
      (∀ point address, cache point = some (some address) → address ∈ keys) →
      settleAll resolve φ table aux record cache pending =
          settleAll resolve φ table' aux record cache pending ∧
        ∀ point address, settleAll resolve φ table aux record cache pending point =
          some (some address) → address ∈ keys := by
    intro record pending
    induction pending with
    | nil => exact fun cache named => ⟨rfl, named⟩
    | cons first pending induction =>
        intro cache named
        have same : settle resolve φ table aux record cache first =
            settle resolve φ table' aux record cache first := by
          unfold Replay.Simulate.settle
          rw [reads_agree φ agree aux cache named]
        have named' : ∀ point address, settle resolve φ table aux record cache first point =
            some (some address) → address ∈ keys := by
          intro point address found
          by_cases here : point = first
          · subst here
            unfold Replay.Simulate.settle at found
            rw [Function.update_self, Option.some.injEq] at found
            rcases cached : cache point with _ | slot
            · rw [cached, Option.getD_none] at found
              exact resolved _ _ _ _ found
            · rw [cached, Option.getD_some] at found
              exact named point address (by rw [cached, found])
          · unfold Replay.Simulate.settle at found
            rw [Function.update_of_ne here] at found
            exact named point address found
        obtain ⟨equal, kept⟩ := induction _ named'
        rw [Replay.Simulate.settleAll_cons, Replay.Simulate.settleAll_cons, ← same]
        exact ⟨equal, kept⟩
  induction run with
  | done output => exact fun cache record named => ⟨rfl, named⟩
  | challenge point next induction =>
      intro cache record named
      obtain ⟨equal, named'⟩ := settled record (deps point ++ [point]) cache named
      rw [Replay.Simulate.simulateDeps_challenge, Replay.Simulate.simulateDeps_challenge, ← equal,
        ← reads_agree φ agree aux _ named']
      exact induction _ _ record named'
  | digest message next induction =>
      intro cache record named
      rw [Replay.Simulate.simulateDeps_digest, Replay.Simulate.simulateDeps_digest]
      exact induction _ cache _ named

include resolved agree in
/-- The table that the algorithm sees in the recording prover reads the table of the oracle
only at the addresses that `resolve` gives. -/
theorem oracleDeps_agree (hash : Msg → Dig) (run : Digest.Run Fs Y Msg Dig Output)
    (record : List (Msg × Dig)) :
    oracleDeps resolve deps φ table aux hash run record =
      oracleDeps resolve deps φ table' aux hash run record := by
  obtain ⟨equal, named⟩ := simulateDeps_agree resolve deps φ resolved agree aux hash run
    (fun _ => none) record fun _ _ found => by cases found
  unfold Replay.Simulate.oracleDeps
  rw [← equal]
  exact reads_agree φ agree aux _ named

end Tables

section Seen

variable {E : Type} [Fintype E] [Nonempty E] {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (M : Replay.Model E Coord) {L B C S D t : ℕ} (blocks : M.Blocks) (pubV : Public)
  (adversary : Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C)
    (Replay.Sponge.Str D) (Replay.Bytes 32) ByteArray)
  {table table' : Address M.Wire t → Option Coord → CodeSlot E}
  (agree : ∀ a ∈ stageKeys M.toPaged (pubV.withSponge Replay.Duplex.empty) t, table a = table' a)
  (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
  (hash : Replay.Sponge.Str D → Replay.Bytes 32)

include agree in
/-- The table of the sponge that the algorithm sees in the recording prover reads the table of the
model only at the keys of the stages. -/
theorem seen_agree :
    M.seen blocks pubV adversary table aux hash = M.seen blocks pubV adversary table' aux hash := by
  unfold Replay.Model.seen
  exact oracleDeps_agree _ _ _ (fun _ _ _ _ found => resolveAt_stageKeys M.toPaged found) agree
    aux hash _ []

include agree in
/-- The bad event of the recording prover reads the table of the model only at the keys of the
stages. -/
theorem bad_agree :
    M.bad blocks pubV adversary table aux hash ↔ M.bad blocks pubV adversary table' aux hash := by
  unfold Replay.Model.bad
  rw [seen_agree M blocks pubV adversary agree aux hash]

end Seen

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

/-- The batching root is a stage after the stage 0. -/
theorem finalRoot_pos (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (shape : Claims logicalWidth publicFits) : 1 ≤ finalRoot setup shape := by
  unfold finalRoot
  rw [List.length_append, List.length_singleton]
  omega

section Extraction

open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Premises)

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  {Wire Coord : Type} {total : ℕ} (read : Reader Wire)
  (head : Wire → First logicalWidth publicFits)
  [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] [Finite Wire]
  {o : Opening logicalWidth publicFits Wire Coord total} {shared : o.tower.Shared}
  (prover : OracleComp (Address Wire total) (Option Coord → CodeSlot K) (ℕ → Wire))

/-- The extraction form of `Opening.knowledge_spread` (Akita Theorem 10.17 in the form (161)):
for each prover with at most `Q` different queried keys of each stage of the transcript of the
verifier `Opening.accepts`, the probability that the verifier accepts and the extractor of the
final verifier returns no output is at most `(Q + 1)·(runCost + 1622923/(4096·|K|) +
(1179 + B_1 + B_2 + B_3)/q²) + (Q + 1)·(2 + 1188 + B_1 + B_2 + B_3)/budget`. -/
theorem Opening.extraction_spread (premises : Premises setup packageWidths)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : o.Drawn setup packageWidths step control read head shared) {queries : ℕ}
    (spread : (transcript total (o.accepts setup packageWidths step control read head
      shared)).Spread prover queries) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) (CodeSlot K) budget total,
        (if o.accepts setup packageWidths step control read head shared (played prover table) ∧
            Checkpoint.extract (Compose.chain (compose (laidSetup setup o.shape) packageWidths step
              control o.shape read head (o.bound setup))
              (FinalVerifier.Setup.verifier (laidSetup setup o.shape) o.shape)
              (o.accepts setup packageWidths step control read head shared)
              (o.body setup packageWidths step control read head shared) o.tower.key
              o.tower.openKey Key30.mass Sum.inl) prover budget table tape = none
          then (1 : ℝ) else 0) ≤
      (queries + 1) * (FinalVerifier.Setup.runCost (laidSetup setup o.shape) o.shape +
          (1622923 / (4096 * Fintype.card K) +
            ((1179 + o.row.blocks₁ + o.row.blocks₂ + o.row.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2))) +
        (queries + 1) * (2 + (1188 + o.row.blocks₁ + o.row.blocks₂ + o.row.blocks₃) : ℕ) /
          budget := by
  have use : Use (laidSetup setup o.shape) o.shape o.row := ⟨drawn.laid, blocks, rfl, drawn.row⟩
  have slots : 28 ≤ Fintype.card Coord := (by decide : 28 ≤ 40).trans coords
  have lookupsFit : (FinalVerifier.Setup.params (laidSetup setup o.shape) o.shape).lookups ≤
      Fintype.card Coord :=
    (by decide : 4 ≤ 40).trans coords
  have cube : CompressionFresh.oneShape.cubeVariables ≤ Fintype.card Coord := slots
  have challengesFit : 4 + ((FinalVerifier.Setup.params (laidSetup setup o.shape) o.shape).lookups +
      ((FinalVerifier.Setup.params (laidSetup setup o.shape) o.shape).claims +
        (FinalVerifier.Setup.params (laidSetup setup o.shape) o.shape).claims +
        (FinalVerifier.Setup.params (laidSetup setup o.shape) o.shape).spanVars)) ≤
      Fintype.card Coord := by
    obtain ⟨-, -, span, -⟩ := key30_points (laidSetup setup o.shape) o.shape use
    have claims : (FinalVerifier.Setup.params (laidSetup setup o.shape) o.shape).claims ≤ 3 :=
      Nat.succ_le_succ mode.slots_le
    have lookups : (FinalVerifier.Setup.params (laidSetup setup o.shape) o.shape).lookups = 4 :=
      rfl
    omega
  have early : ∀ anchor g, g ≠ 2 → o.bound setup anchor g = o.bound setup (anchor.take 0) g := by
    intro anchor g other
    fin_cases g
    · rfl
    · exact drawn.early anchor
    · exact absurd rfl other
  have opening := drawn.opening.drawn
  have composed := compose_sized (laidSetup setup o.shape) packageWidths step control o.shape read
    head (o.bound setup) ⟨premises.represents, premises.support⟩ use.laid lookupsFit
    challengesFit cube early opening.fits
  obtain ⟨error, later, small⟩ := Key30.Tower.suffix opening slots
    (accept := o.accepts setup packageWidths step control read head shared)
    fun _ accepted => accepted.2
  have missed := final_extraction_spread_le (laidSetup setup o.shape) packageWidths step control
    o.shape read head (o.bound setup) (body := o.body setup packageWidths step control read head
      shared) (key := o.tower.key) (openKey := o.tower.openKey) Sum.inl prover composed
    (fun _ accepted => accepted.1) (fun _ found => found) later spread positive
  refine le_trans (le_of_eq (Finset.expect_congr rfl fun table _ =>
    Finset.expect_congr rfl fun tape _ => ?_)) (missed.trans (add_le_add
      (mul_le_mul_of_nonneg_left (add_le_add le_rfl small) (by positivity)) le_rfl))
  exact Replay.indicator_congr (and_congr (Iff.of_eq (congrArg
    (o.accepts setup packageWidths step control read head shared)
    (played_eq (o.accepts setup packageWidths step control read head shared) prover table).symm))
    Iff.rfl)

end Extraction

section Join

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t : ℕ}

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "Wire₀" => Key30.Wire r K

local notation "Reply₀" => Option Coord → CodeSlot K

variable (session : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → ByteArray) {L B C S D : ℕ}
  (bytes : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) →
    Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D)
      (Replay.Bytes 32) ByteArray)

/-- The recording prover of the byte verifier for the prefix `p`: `Replay.Model.closedProver` of
`Replay.model30` for `bytePublic p` and the bytes `bytes p` of the duplex adversary. -/
noncomputable def byteProver (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
    (hash : Replay.Sponge.Str D → Replay.Bytes 32) (p : Prefix Wire₀ Reply₀ (s₀ + t)) :
    OracleComp (Address Wire₀ t) Reply₀ (ℕ → Wire₀) :=
  (model30 (E := K) (Coord := Coord) member).closedProver (total := t) blocks
    ((pubOf30 r base session s₀ p).withSponge Replay.Duplex.empty) aux hash
    (openGame (pubOf30 r base session s₀ p) (bytes p))

/-- The prover of the final verifier for the sequential adversary: `joinProver` of the prefix
adversary `prefixer`, whose keys have stages before the batching root, and of `byteProver`. -/
noncomputable def finalProver
    (prefixer : OracleComp {a : Address Wire₀ (s₀ + t) // a.rest.length < s₀} Reply₀
      (ℕ → Wire₀))
    (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
    (hash : Replay.Sponge.Str D → Replay.Bytes 32) :
    OracleComp (Address Wire₀ (s₀ + t)) Reply₀ (ℕ → Wire₀) :=
  joinProver (finalRoot_pos _ _) (rootMessage s₀) (relabel Subtype.val prefixer)
    (byteProver setup shape member base blocks session bytes aux hash)

/-- The prefix of a sequential adversary for a table: the stage input of the batching root of
the transcript of the prefix adversary `prefixer`. -/
noncomputable abbrev bytePoint
    (prefixer : OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
      // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
        (ℕ → Key30.Wire r K))
    (table : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) →
      Option Coord → CodeSlot K) :
    Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (finalRoot (laidSetup setup shape) shape + t) :=
  joinPoint s₀ (relabel Subtype.val prefixer) table

/-- The table of the byte verifier for a table of the final verifier: the answers at the joined
keys of the prefix `bytePoint`. -/
noncomputable abbrev byteTable
    (prefixer : OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
      // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
        (ℕ → Key30.Wire r K))
    (table : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) →
      Option Coord → CodeSlot K) :
    Address (Key30.Wire r K) t → Option Coord → CodeSlot K :=
  fun a => table (joinAddress (finalRoot_pos _ _)
    (rootMessage s₀ (bytePoint setup shape prefixer table)) (bytePoint setup shape prefixer table) a)

/-- The digest term of the byte verifier on the joined table (Akita (213)): for a uniform table of
the final verifier, a uniform `aux` and a uniform digest function, a bad event of the recording
prover of the byte verifier for the prefix of the sequential adversary, on the table of the joined
keys of the prefix, has probability at most `(C(Q_dig + 2, 2) + 2·(Q + 587)·(Q_dig + 2))/|Bytes 32|`.
The prefix reads the table only at the keys of the stages before the batching root, and the joined
keys of the stages of the byte verifier are other keys, injective on these stages
(`expect_graft`): the table of the joined keys is a uniform table. -/
theorem bytes_bad_le {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) (inside : 586 < t)
    (prefixer : OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
      // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
        (ℕ → Key30.Wire r K))
    {queries digests : ℕ} (bounded : ∀ p, (bytes p).Bound queries digests) :
    𝔼 table : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) →
        Option Coord → CodeSlot K,
      𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if (model30 (E := K) (Coord := Coord) member).bad blocks
            (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
            (bytes (bytePoint setup shape prefixer table)) (byteTable setup shape prefixer table) aux
            hash then (1 : ℝ) else 0) ≤
      (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
        Fintype.card (Replay.Bytes 32) := by
  have pLen : ∀ table, (bytePoint setup shape prefixer table).rest.length = s₀ := fun table =>
    (transcript (s₀ + t) fun _ => True).stage_path _ table (Nat.le_add_right _ _)
  have erased : base.ops.toList.map Replay.Op.erase = Replay.skeleton (layout30 r 0 0) :=
    (Replay.table30 r member).erased (L := base.layout) ⟨zMax, rice, layout⟩ scripted
  have injective : ∀ c : {c : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) //
      c.rest.length = s₀}, Set.InjOn (joinAddress (finalRoot_pos _ _) (rootMessage s₀ c.1) c.1)
      (stageKeys (Replay.pages30 K member)
        ((pubOf30 r base session s₀ c.1).withSponge Replay.Duplex.empty) t) := fun c =>
    joinAddress_injOn30 member (pub := (pubOf30 r base session s₀ c.1).withSponge
      Replay.Duplex.empty) erased (Replay.fresh _) (finalRoot_pos _ _) c.1
  have graft := expect_graft
    (Point := Address (Key30.Wire r K) (s₀ + t)) (Answer := Option Coord → CodeSlot K)
    (Value := {c : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) //
      c.rest.length = s₀})
    (Part := Address (Key30.Wire r K) t)
    (fun table => ⟨bytePoint setup shape prefixer table, pLen table⟩) {x | x.rest.length < s₀}
    (fun table table' same => Subtype.ext (by
      show (transcript (s₀ + t) fun _ => True).path ((relabel Subtype.val prefixer).run table)
          table s₀ =
        (transcript (s₀ + t) fun _ => True).path ((relabel Subtype.val prefixer).run table')
          table' s₀
      have run : (relabel Subtype.val prefixer).run table =
          (relabel Subtype.val prefixer).run table' := by
        rw [run_relabel, run_relabel]
        exact congrArg (fun oracle => prefixer.run oracle) (funext fun a => same a.1 a.2)
      rw [run]
      refine ((transcript (s₀ + t) fun _ => True).path_congr _ table table' s₀
        fun earlier below => same _ ?_).symm
      show (Prefix.address _).rest.length < s₀
      have stage : ((transcript (s₀ + t) fun _ => True).path
          ((relabel Subtype.val prefixer).run table') table earlier).rest.length = earlier :=
        (transcript (s₀ + t) fun _ => True).stage_path _ table
          (show earlier ≤ s₀ + t by omega)
      rw [Prefix.length_address, stage]
      exact below))
    (fun c => joinAddress (finalRoot_pos _ _) (rootMessage s₀ c.1) c.1)
    (fun c => stageKeys (Replay.pages30 K member)
      ((pubOf30 r base session s₀ c.1).withSponge Replay.Duplex.empty) t)
    injective
    (fun c d _ => joinAddress_outside (finalRoot_pos _ _) _ (by rw [c.2]; omega) d)
    (fun c U => 𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        if (model30 (E := K) (Coord := Coord) member).bad blocks (pubOf30 r base session s₀ c.1)
          (bytes c.1) U aux hash then (1 : ℝ) else 0)
    (fun c U U' same => Finset.expect_congr rfl fun aux _ => Finset.expect_congr rfl
      fun hash _ => Replay.indicator_congr
        (bad_agree (model30 (E := K) (Coord := Coord) member) blocks _ (bytes c.1) same aux hash))
  refine le_trans (le_of_eq graft) ?_
  refine Replay.Simulate.expect_le_const _ _ fun table => ?_
  exact (model30 (E := K) (Coord := Coord) member).bad_closed_le blocks
    (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
    (bytes (bytePoint setup shape prefixer table)) ⟨zMax, rice, layout⟩ scripted
    (show 587 - 1 ≤ t by omega) (bounded _)

variable (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)
  (prefixer : OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
    // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
      (ℕ → Key30.Wire r K))
  (table : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) →
    Option Coord → CodeSlot K)
  (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
  (hash : Replay.Sponge.Str D → Replay.Bytes 32)

local notation "S₀" => laidSetup setup shape

local notation "O₀" =>
  joinOpening shape member base blocks commitments (finalRoot (laidSetup setup shape) shape + 586)

local notation "C₀" =>
  compose (laidSetup setup shape) packageWidths step control shape Extract.Page.read head
    (Opening.bound setup (O₀))

local notation "P₀" => joinPoint s₀ (relabel Subtype.val prefixer) table

local notation "U₀" => fun a => table (joinAddress (finalRoot_pos _ _) (rootMessage s₀ (P₀)) (P₀) a)

local notation "M₀" => model30 (E := K) (Coord := Coord) member

/-- The pointwise step of the join of the byte verifier with the final verifier over
`key30.aks`, for the sequential adversary of a prefix adversary `prefixer` and a duplex adversary
`bytes` (SPEC.md Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Section 10.3 and
Lemma 10.47). For a table `table` of the final verifier, let `P` be the stage input of the batching
root of the transcript of `prefixer`. When the final verifier checks the stages before the
batching root on this transcript (`ran`, `Compose.Ran`), and in the recording prover of the byte
verifier for `Replay.pubOf30 … P` on the table of the joined keys of `P` the verifier accepts the
bytes of `bytes P` (`accepted`) with no bad event of Akita Lemma 10.47 (`clean`), the final
verifier `Opening.accepts` of `joinOpening` accepts the transcript of `finalProver`. The other
hypotheses are the setup facts of `base`, the premise `Registered30` of Akita Lemma 9.1, the
block maps (`apart`), the count `t ≥ 587` of the stages of the byte verifier and the sizes of the
oracles. -/
theorem final_bytes_join (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : base.layout = layout30 r zMax rice) {full : Array Fq}
    (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    (ran : Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (O₀).tower.commit
      (O₀).tower.value (O₀).tower.place (played (relabel Subtype.val prefixer) table))
    (accepted : (M₀).openAccepted blocks (pubOf30 r base session s₀ (P₀)) (bytes (P₀)) (U₀) aux
      hash)
    (clean : ¬ (M₀).bad blocks (pubOf30 r base session s₀ (P₀)) (bytes (P₀)) (U₀) aux hash) :
    (O₀).accepts setup packageWidths step control Extract.Page.read head
      (joinTower_shared member base blocks (s₀ + t) _)
      (played (finalProver setup shape member base blocks session bytes prefixer aux hash)
        table) := by
  have pLen : (P₀).rest.length = s₀ :=
    (transcript (s₀ + t) fun _ => True).stage_path _ table (Nat.le_add_right _ _)
  have hyp : Hyp30 r (pubOf30 r base session s₀ (P₀)) blocks t :=
    Replay.Hyp30.restated ⟨⟨full, terminalSetup⟩, expanded, rootShape, apart, registered, inside⟩
      ⟨_, _, rfl⟩
  obtain ⟨messages, rest, tLast, eLast, answer, decoded, ideal, last, long, wires, readings⟩ :=
    (M₀).reads_of_good blocks (pubOf30 r base session s₀ (P₀)) (bytes (P₀)) ⟨zMax, rice, layout⟩
      hyp sizes three fits (U₀) aux hash accepted (not_or.mp clean).1 (not_or.mp clean).2
  rw [played_eq] at long wires readings
  have verified : Replay.verifyOpen ((pubOf30 r base session s₀ (P₀)).withOracles
      ((M₀).seen blocks (pubOf30 r base session s₀ (P₀)) (bytes (P₀)) (U₀) aux hash) hash)
      ((bytes (P₀)).eval ((M₀).seen blocks (pubOf30 r base session s₀ (P₀)) (bytes (P₀)) (U₀) aux
        hash) hash) = .verdict .accept := accepted
  generalize (M₀).seen blocks (pubOf30 r base session s₀ (P₀)) (bytes (P₀)) (U₀) aux hash = fs
    at verified decoded ideal last wires readings
  generalize (bytes (P₀)).eval fs hash = proof at verified decoded last wires readings
  obtain ⟨Q, hQ⟩ : ∃ Q : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) t,
      played ((M₀).closedProver (total := t) blocks
        ((pubOf30 r base session s₀ (P₀)).withSponge Replay.Duplex.empty) aux hash
        (openGame (pubOf30 r base session s₀ (P₀)) (bytes (P₀)))) (U₀) = Q := ⟨_, rfl⟩
  have longQ : 587 ≤ Q.rest.length := by
    rw [← hQ]
    exact long
  have wiresQ : ∀ k ≤ 587, Q.wire k = Replay.stagePage30 r
      ((pubOf30 r base session s₀ (P₀)).withOracles fs hash) proof messages tLast eLast k := by
    rw [← hQ]
    exact wires
  have readingsQ : Readings30 r ((pubOf30 r base session s₀ (P₀)).withOracles fs hash) proof
      messages answer blocks Q := by
    rw [← hQ]
    exact readings
  have final : played (finalProver setup shape member base blocks session bytes prefixer aux hash)
      table = joinPrefix (finalRoot_pos S₀ shape) (rootMessage s₀ (P₀)) (P₀) Q := by
    rw [← hQ]
    exact played_joinProver (finalRoot_pos S₀ shape) (rootMessage s₀) (relabel Subtype.val prefixer)
      (byteProver setup shape member base blocks session bytes aux hash) table
  obtain ⟨points, values, -⟩ := Replay.shaped30
    (pub := (pubOf30 r base session s₀ (P₀)).withSponge (Replay.Sponge.spongeOf fs)) member
    rootShape ((Replay.verifyOpen_accept_iff _ _).mp verified).1
  have runs := ((Replay.verifyOpen_accept_iff _ _).mp verified).2
  have presents := Replay.presents30_of_reads_staged member
    ((pubOf30 r base session s₀ (P₀)).withOracles fs hash) proof messages tLast eLast layout runs
    terminalSetup expanded decoded points values ideal (point := Prefix.lift s₀ Q) longQ wiresQ
    (readings30_replies (point := Q) (point' := Prefix.lift s₀ Q) (fun _ => rfl) readingsQ)
  have wire0 : ((joinPrefix (finalRoot_pos S₀ shape) (rootMessage s₀ (P₀)) (P₀) Q).drop s₀).wire 0 =
      rootMessage s₀ (P₀) Q.first :=
    joinPrefix_wire (finalRoot_pos S₀ shape) _ (le_of_eq pLen.symm) Q
  have dropRest := joinPrefix_drop (finalRoot_pos S₀ shape) (rootMessage s₀ (P₀)) (le_of_eq pLen.symm) Q
  have reads := Replay.PresentsAt30.reads presents
  have restarted := Replay.presentsAt30_restart _ _ _ proof messages tLast eLast presents
    (point' := (joinPrefix (finalRoot_pos S₀ shape) (rootMessage s₀ (P₀)) (P₀) Q).drop s₀)
    (by rw [dropRest]; rfl) (by rw [dropRest]; exact longQ)
    (by rw [wire0]; exact reads.commit) (by rw [wire0]; exact reads.value)
    (by rw [wire0]; exact reads.place) (Nat.lt_succ_self 586)
  have accepts : (tower30 member base blocks.root blocks.level₁ blocks.level₂ blocks.level₃
      blocks.level₄ blocks.level₅ blocks.level₆ blocks.terminal (s₀ + t) 586).accepts
      (Replay.tower30_shared member base) Extract.Page.read
      ((joinPrefix (finalRoot_pos S₀ shape) (rootMessage s₀ (P₀)) (P₀) Q).drop s₀) :=
    Replay.presents30_accepts ((pubOf30 r base session s₀ (P₀)).withOracles fs hash) proof
      messages tLast eLast layout runs terminalSetup decoded expanded points values registered
      last restarted
  have shifted := Key30.noteTower_links_shift _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    _ _ _ _ accepts
  have root := root_eq S₀ packageWidths step control shape Extract.Page.read head
    (Opening.bound setup (O₀))
  have links : (O₀).tower.preprocessed.links
      ((O₀).tower.preprocessed_shared (joinTower_shared member base blocks (s₀ + t) _))
      (Compose.read C₀) (Compose.root C₀ (FinalVerifier.Setup.verifier S₀ shape))
      (joinPrefix (finalRoot_pos S₀ shape) (rootMessage s₀ (P₀)) (P₀) Q) := by
    rw [root]
    exact shifted
  obtain ⟨answer', replied, restEq⟩ := joinPrefix_rest (finalRoot_pos S₀ shape) (merge' := rootMessage s₀ (P₀))
    (le_of_eq pLen.symm) Q
  have size : ((P₀).rest.take (s₀ - 1)).length = s₀ - 1 := by
    rw [List.length_take, pLen]
    omega
  have prefixTake : (P₀).take s₀ = (played (relabel Subtype.val prefixer) table).take s₀ := by
    have full : (P₀).take s₀ = P₀ :=
      Prefix.ext rfl (show (P₀).rest.take s₀ = (P₀).rest from
        List.take_of_length_le (le_of_eq pLen))
    have cut : (played (relabel Subtype.val prefixer) table).take s₀ = P₀ :=
      path_take (fun _ => True) _ table (Nat.le_add_right s₀ t) le_rfl
    rw [full, cut]
  have ranP : Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (O₀).tower.commit
      (O₀).tower.value (O₀).tower.place (P₀) :=
    ran_of_take ran (by rw [root]; exact prefixTake)
  have commits := (Replay.note30_ofNote30 (E := K) (r := r) (base := base)
    (session := session (P₀)) (note := ((P₀).wire s₀).data) proof messages tLast eLast)
  have ranJ : Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (O₀).tower.commit
      (O₀).tower.value (O₀).tower.place (joinPrefix (finalRoot_pos S₀ shape) (rootMessage s₀ (P₀)) (P₀) Q) := by
    refine ran_of_root ranP ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> rw [root]
    · rw [restEq, List.length_append, List.length_cons, size]
      omega
    · rw [pLen]
    · exact Prefix.ext rfl (by
        show (joinPrefix (finalRoot_pos S₀ shape) (rootMessage s₀ (P₀)) (P₀) Q).rest.take (s₀ - 1) =
          (P₀).rest.take (s₀ - 1)
        rw [restEq, List.take_append_of_le_length (by omega), List.take_take, Nat.min_self])
    · rw [replied]
      unfold Prefix.reply
      rw [restEq, List.getElem?_append_right (by omega), size, Nat.sub_self]
      rfl
    · rw [joinPrefix_wire (finalRoot_pos S₀ shape) _ (le_of_eq pLen.symm) Q]
      exact fun _ _ _ => rfl
    · rw [joinPrefix_wire (finalRoot_pos S₀ shape) _ (le_of_eq pLen.symm) Q]
      exact reads.commit.trans commits.1
    · rw [joinPrefix_wire (finalRoot_pos S₀ shape) _ (le_of_eq pLen.symm) Q]
      exact reads.value.trans commits.2.1
    · rw [joinPrefix_wire (finalRoot_pos S₀ shape) _ (le_of_eq pLen.symm) Q]
      have points : Q.first.data.point = ((P₀).wire s₀).data.point := reads.place.trans commits.2.2
      show (fun g => List.ofFn (Q.first.data.point g)) =
        fun g => List.ofFn (((P₀).wire s₀).data.point g)
      rw [points]
  rw [final]
  exact ⟨ranJ, links⟩

/-- Soundness of the final verifier over `key30.aks` with the byte verifier of its Akita opening,
for a SEQUENTIAL adversary (SPEC.md Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23,
Theorem 10.17 in the form (161), Lemma 9.1, Lemma 10.47 with (213), and Section 10.3;
`SECURITY_MODEL.md`, `[KECCAK]`). The adversary has two parts, in this order, and its type fixes
the order:
- `prefixer`, an oracle algorithm with at most `Q_T` queries (`boundedT`) on the table of the
  final verifier, whose keys are keys of the stages before the batching root `finalRoot` (the
  subtype of its query points). It gives the messages of the compression argument; its transcript
  with the table to the batching root is the prefix `p` (`bytePoint`).
- `bytes p`, a duplex adversary on the Keccak sponge and the digest function for the public input
  `Replay.pubOf30 r base session finalRoot p` with at most `Q` sponge queries and `Q_dig` digest
  queries (`boundedB`). It gives the bytes of the Akita proof. It makes no query before `p`.
In the recording prover of the byte verifier on the table of the joined keys of `p`
(`byteTable`), with a uniform table of the final verifier, a uniform `aux`, a uniform digest
function and a uniform tape of the extractor: the probability that the final verifier checks the
stages before the batching root on the transcript of `prefixer` (`Compose.Ran`), the byte
verifier `verifyOpen` accepts the bytes, and the extractor of the final verifier returns no output
from the joined prover `finalProver` is at most
`(max (Q_T + 1) (Q + 587) + 1)·(runCost + 1622923/(4096·|K|) + (1179 + B_1 + B_2 + B_3)/q²) +
(max (Q_T + 1) (Q + 587) + 1)·(2 + 1188 + B_1 + B_2 + B_3)/budget +
(C(Q_dig + 2, 2) + 2·(Q + 587)·(Q_dig + 2))/|Bytes 32|`. The bound has no term for the session:
the sequential class does not cover an adversary that queries the sponge before it fixes the
prefix. The hypotheses are those of `Opening.knowledge_spread` on the final verifier
(`premises`, `keyBlocks`, `coords`, `early`), those of `Replay.verifyOpen_sound30` on the setup of
`base`, and `586 < t`. The checks before the batching root give the conditions `laid` and `row` of
`Opening.Drawn` (`laid_of_ran`, `row_of_ran`). -/
theorem key30_final_bytes_sound (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    {full : Array Fq} (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : prefixer.QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ p, (bytes p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
      𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
        (if Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (O₀).tower.commit
              (O₀).tower.value (O₀).tower.place (played (relabel Subtype.val prefixer) table) ∧
            (M₀).openAccepted blocks (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
              (bytes (bytePoint setup shape prefixer table)) (byteTable setup shape prefixer table)
              aux hash ∧
            Checkpoint.extract (Compose.chain C₀ (FinalVerifier.Setup.verifier S₀ shape)
              ((O₀).accepts setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _))
              ((O₀).body setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _))
              (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
              (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
              table tape = none
          then (1 : ℝ) else 0) ≤
      ((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
          (1622923 / (4096 * Fintype.card K) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) * (1 / (fieldModulus : ℝ) ^ 2))) +
        ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
          (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Replay.Bytes 32) := by
  have inhabited : Nonempty Coord := blocks.inhabited
  by_cases possible : Replay.script base.layout base.plan = .ok base.ops ∧ setup.Laid shape ∧
      (FinalVerifier.Setup.params S₀ shape).witnessVars = r.vars
  · obtain ⟨scripted, laid, row⟩ := possible
    have drawn := joinOpening_drawn setup packageWidths step control shape member base blocks
      commitments Extract.Page.read head laid row early apart
      (show finalRoot S₀ shape + 586 < s₀ + t by omega)
    have early' : ∀ table, ∀ key ∈ (relabel Subtype.val prefixer).queries table,
        key.rest.length < s₀ := fun table key queried => by
      rw [queries_relabel] at queried
      obtain ⟨a, -, rfl⟩ := List.mem_map.mp queried
      exact a.2
    have model : ∀ (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
        (hash : Replay.Sponge.Str D → Replay.Bytes 32),
        𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
          𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if (O₀).accepts setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _)
                (played (finalProver setup shape member base blocks session bytes prefixer aux hash)
                  table) ∧
              Checkpoint.extract (Compose.chain C₀ (FinalVerifier.Setup.verifier S₀ shape)
                ((O₀).accepts setup packageWidths step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _))
                ((O₀).body setup packageWidths step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _))
                (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
                (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
                table tape = none
            then (1 : ℝ) else 0) ≤
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
              (1622923 / (4096 * Fintype.card K) +
                ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                  (1 / (fieldModulus : ℝ) ^ 2))) +
            ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
              (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget := by
      intro aux hash
      have spreadB : ∀ p, (transcript t ((M₀).accepts base blocks t)).Spread
          (byteProver setup shape member base blocks session bytes aux hash p) (queries + 587) :=
        fun p => by
          obtain ⟨erased, bits⟩ := (M₀).assembly (pubV := pubOf30 r base session s₀ p)
            ⟨zMax, rice, layout⟩ scripted
          exact (M₀).closedProver_spread blocks base erased bits (Replay.fresh _) aux hash
            ((M₀).game_bound (pub := pubOf30 r base session s₀ p) ⟨zMax, rice, layout⟩
              (boundedB p))
      have spread := joinProver_spread (finalRoot_pos S₀ shape) (rootMessage s₀)
        (relabel Subtype.val prefixer) (byteProver setup shape member base blocks session bytes aux
          hash)
        ((O₀).accepts setup packageWidths step control Extract.Page.read head
          (joinTower_shared member base blocks (s₀ + t) _)) ((M₀).accepts base blocks t) early'
        ((QueryBound.relabel Subtype.val boundedT).spread _) spreadB
      exact Opening.extraction_spread setup packageWidths step control Extract.Page.read head
        (finalProver setup shape member base blocks session bytes prefixer aux hash) premises
        keyBlocks coords drawn spread positive
    have rare := bytes_bad_le setup shape member base blocks session bytes layout scripted inside
      prefixer boundedB
    have split : ∀ (table : Address Wire₀ (s₀ + t) → Reply₀)
        (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
        (hash : Replay.Sponge.Str D → Replay.Bytes 32)
        (tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t)),
        (Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (O₀).tower.commit
              (O₀).tower.value (O₀).tower.place (played (relabel Subtype.val prefixer) table) ∧
            (M₀).openAccepted blocks (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
              (bytes (bytePoint setup shape prefixer table)) (byteTable setup shape prefixer table)
              aux hash ∧
            Checkpoint.extract (Compose.chain C₀ (FinalVerifier.Setup.verifier S₀ shape)
              ((O₀).accepts setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _))
              ((O₀).body setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _))
              (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
              (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
              table tape = none) →
        ¬ (M₀).bad blocks (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
          (bytes (bytePoint setup shape prefixer table)) (byteTable setup shape prefixer table) aux
          hash →
        ((O₀).accepts setup packageWidths step control Extract.Page.read head
            (joinTower_shared member base blocks (s₀ + t) _)
            (played (finalProver setup shape member base blocks session bytes prefixer aux hash)
              table) ∧
          Checkpoint.extract (Compose.chain C₀ (FinalVerifier.Setup.verifier S₀ shape)
            ((O₀).accepts setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _))
            ((O₀).body setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _))
            (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
            (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
            table tape = none) :=
      fun table aux hash _ event clean => ⟨final_bytes_join setup packageWidths step control shape
        member base blocks session bytes commitments head prefixer table aux hash apart layout
        terminalSetup expanded rootShape registered inside sizes three fits event.1 event.2.1
        clean, event.2.2⟩
    refine le_trans (Finset.expect_le_expect fun table _ => Finset.expect_le_expect fun aux _ =>
      Finset.expect_le_expect fun hash _ => Finset.expect_le_expect fun tape _ =>
        (show _ ≤ (if (O₀).accepts setup packageWidths step control Extract.Page.read head
            (joinTower_shared member base blocks (s₀ + t) _)
            (played (finalProver setup shape member base blocks session bytes prefixer aux hash)
              table) ∧
          Checkpoint.extract (Compose.chain C₀ (FinalVerifier.Setup.verifier S₀ shape)
            ((O₀).accepts setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _))
            ((O₀).body setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _))
            (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
            (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
            table tape = none then (1 : ℝ) else 0) + (if (M₀).bad blocks
            (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
            (bytes (bytePoint setup shape prefixer table)) (byteTable setup shape prefixer table)
            aux hash then (1 : ℝ) else 0) by
          split_ifs with e g <;> first
            | exact absurd (split table aux hash tape e (by assumption)) g
            | norm_num)) ?_
    simp only [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]
    refine add_le_add ?_ rare
    rw [Finset.expect_comm]
    refine Replay.Simulate.expect_le_const _ _ fun aux => ?_
    rw [Finset.expect_comm]
    exact Replay.Simulate.expect_le_const _ _ fun hash => model aux hash
  · refine le_trans (Replay.Simulate.expect_le_const _ 0 fun table =>
      Replay.Simulate.expect_le_const _ 0 fun aux => Replay.Simulate.expect_le_const _ 0
        fun hash => Replay.Simulate.expect_le_const _ 0 fun tape =>
          le_of_eq (ite_eq_right fun both => possible ⟨by
            have found := Replay.scripted_of_accepted both.2.1
            exact found, laid_of_ran setup packageWidths step control shape Extract.Page.read head _
              both.1, row_of_ran setup packageWidths step control shape member base blocks
              commitments head _ both.1⟩)) ?_
    have costs : 0 ≤ FinalVerifier.Setup.runCost S₀ shape := by
      rw [← FinalVerifier.Setup.costs_sum]
      refine add_nonneg (List.sum_nonneg fun cost member => ?_)
        (List.sum_nonneg (Compression.Verifier.backCosts_nonnegative _))
      rcases List.mem_append.mp member with early | last
      · exact Compression.Fresh.costs_nonnegative _ _ cost early
      · rw [List.mem_singleton.mp last]
        exact Compression.Verifier.tauError_nonneg
    exact add_nonneg (add_nonneg (mul_nonneg (by positivity) (add_nonneg costs (by positivity)))
      (by positivity)) (by positivity)

end Join

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
