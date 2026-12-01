import NightstreamFPrime.Export.BoundedDepth.FinalKey30InterleavedBound

/-! The joined bounds of the final verifier over `crates/ns-compress/artifacts/key30.aks` with the
byte verifier of its Akita opening for the page expansion of the code, for an adversary that reads
the page streams (`SPEC.md` Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem
10.17 in the form (161), Lemma 9.1, Lemma 10.20 (i) with (168), Theorem 10.46 with (210), the
paragraph "Setup" of the proof of Theorem 10.45, Lemma 10.47 with (212) and (213), and Section
10.3; `SECURITY_MODEL.md`, `[KECCAK]`, `[MSIS]`).

- `finalStreamsFinder30`, `key30_final_bytes_paged_real`: the bound of
  `key30_final_bytes_knowledge_real` for 2048 independent uniform page streams that the sequential
  adversary reads, with the term of Module-SIS as the sum over the 54 views of the row and with the
  term `Δ_setup`.
- `JointCoins30`, `JointBroken30`, `jointBroken30_solved`, `jointFinder30`,
  `key30_final_interleaved_paged`: the same for the interleaved adversary and the bound of
  `key30_final_bytes_knowledge_interleaved`.

`FinalKey30Seed.lean` has the event of these bounds at the SHAKE256 page streams of a seed. The
streams are uniform, Lean has no statement on the hardness of an instance and no bound on the
running time of an algorithm. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public Blocks30 layout30 pubOf30
  model30 drawBytes30)

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.AjtaiSetupV1.Rejection
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.RunCompleteness
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open NightstreamFPrime.Export.BoundedDepth.FinalAkita
open FinalCommon (laidSetup played)

attribute [local instance low] Classical.propDecidable

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

attribute [local instance] jointTables

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

section Sequential

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord) {t count : ℕ}
  (pub : (Fin 2048 → Fin count → Word) → Public)
  (session : (Fin 2048 → Fin count → Word) → Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → ByteArray) {L B C S D : ℕ}
  (bytes : (Fin 2048 → Fin count → Word) → Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) →
    Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D)
      (Replay.Bytes 32) ByteArray)
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)
  (prefixer : (Fin 2048 → Fin count → Word) →
    OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
      // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
      (ℕ → Key30.Wire r K))

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "S₀" => laidSetup setup shape

local notation "Wire₀" => Key30.Wire r K

local notation "Reply₀" => Option Coord → CodeSlot K

local notation "Pub" streams:max =>
  Replay.Public.withSetup (pub streams) r (Replay.paged streams)

local notation "Os" streams:max =>
  joinOpening shape member (Pub streams) blocks commitments
    (finalRoot (laidSetup setup shape) shape + 586)

local notation "Rans" streams:max point:max =>
  Compose.Ran (compose (laidSetup setup shape) packageWidths step control shape Extract.Page.read
      head (Opening.bound setup (Os streams))) (FinalVerifier.Setup.verifier S₀ shape)
    (Key30.Tower.commit (Opening.tower (Os streams)))
    (Key30.Tower.value (Opening.tower (Os streams)))
    (Key30.Tower.place (Opening.tower (Os streams))) point

/-- `finalFinder30` for a statement and a sequential adversary that read the page streams: the
algorithm `B` of Akita Lemma 10.20 for the final verifier with the byte verifier. Its coins are an
index of the streams of the vector and the coins of the experiment. It is a function with no
running time. -/
noncomputable def finalStreamsFinder30 {zMax rice : ℕ}
    (layout : ∀ streams, (pub streams).layout = layout30 r zMax rice) (budget : ℕ) :
    Compression.Akita.Setup.Finder (Key30.views r).get (2048 * Replay.Setup.pageSize)
      (Replay.StreamIndex count 2048 × Replay.Coins30 K Coord L B C S D (s₀ + t) r budget) :=
  Replay.streamsFinder (Key30.views r)
    (fun streams coins => FinalBroken30 setup packageWidths step control shape member blocks
      (fun _ => pub streams) (fun _ => session streams) (fun _ => bytes streams) commitments head
      (fun _ => prefixer streams) budget (Replay.paged streams) coins)
    fun streams coins broken => finalBroken30_solved setup packageWidths step control shape member
      blocks (fun _ => pub streams) (fun _ => session streams) (fun _ => bytes streams) commitments
      head (fun _ => prefixer streams) (fun _ => layout streams) Replay.pages30_large budget
      (Replay.paged streams) coins broken

/-- `key30_final_bytes_knowledge_real` for the page expansion of the code, for a SEQUENTIAL
adversary that reads the page streams (Akita Theorem 10.17 in the form (161), Lemma 9.1, Lemma
10.20 (i) with (168), Theorem 10.46 with (210), the paragraph "Setup" of the proof of Theorem
10.45, Lemma 10.47 with (213), and Section 10.3). The experiment: `streams` are 2048 independent
uniform streams of `count ≥ 4096` words of 64 bits, one for each page, and the flat setup vector is
`Replay.paged streams`, with the exact rejection of the code. The public input of the byte verifier
is `(pub streams).withSetup r (Replay.paged streams)`: its setup array is this vector, and its
setup rows are the Lean commitment of the setup prefix. The statement, the session function and the
adversary are functions of the streams. The table of the final verifier, the table of the Keccak
sponge, the digest function, `aux` and the tape are uniform and independent of the streams. The
probability that the final verifier passes the checks before the batching root and `verifyOpen`
accepts is at most the probability, in the recording prover, that these checks pass, the byte
verifier accepts and the proof of the extractor satisfies `Verifies`, plus the bound of
`key30_final_bytes_knowledge_real` with the sum over the 54 views `I` of the row of `Adv_I(B_I)`
for `finalStreamsFinder30` in place of `breakChance`, plus `2048·C(count, u)·(59/2^64)^u`,
`u = count − 4096 + 1`. -/
theorem key30_final_bytes_paged_real (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : ∀ streams, (pub streams).layout = layout30 r zMax rice)
    (rootShape : ∀ streams, (pub streams).root = Replay.root30 r)
    (inside : 586 < t) (enough : Replay.Setup.pageSize ≤ count) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : ∀ streams, (prefixer streams).QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ streams p, (bytes streams p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 streams : Fin 2048 → Fin count → Word,
      𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Rans streams (played (relabel Subtype.val (prefixer streams)) table) ∧
            Replay.verifyOpen
              ((pubOf30 r (Pub streams) (session streams) s₀
                (bytePoint setup shape (prefixer streams) table)).withOracles fs hash)
              ((bytes streams (bytePoint setup shape (prefixer streams) table)).eval fs hash) =
                .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 streams : Fin 2048 → Fin count → Word,
        𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if Rans streams (played (relabel Subtype.val (prefixer streams)) table) ∧
              (model30 (E := K) (Coord := Coord) member).openAccepted blocks
                (pubOf30 r (Pub streams) (session streams) s₀
                  (bytePoint setup shape (prefixer streams) table))
                (bytes streams (bytePoint setup shape (prefixer streams) table))
                (byteTable setup shape (prefixer streams) table) aux hash ∧
              Verifies setup.ajtai setup.circuitKeys step packageWidths control
                (head (played (relabel Subtype.val (prefixer streams)) table).first).statement
                ((Os streams).proof setup packageWidths step control Extract.Page.read head
                  (joinTower_shared member (Pub streams) blocks (s₀ + t) _)
                  (finalProver setup shape member (Pub streams) blocks (session streams)
                    (bytes streams) (prefixer streams) aux hash) budget table tape)
            then (1 : ℝ) else 0)) +
        (((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          (∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
              (Rq ((Key30.views r).get i).degree),
            𝔼 coins : (Fin (2048 * Replay.Setup.pageSize) → Zq) ×
                (Replay.StreamIndex count 2048 ×
                  Replay.Coins30 K Coord L B C S D (s₀ + t) r budget),
              (if (Compression.Akita.Setup.embedded (Key30.views_fits member Replay.pages30_large)
                (finalStreamsFinder30 setup packageWidths step control shape member blocks pub
                  session bytes commitments head prefixer layout budget) i M coins).isSome
                then (1 : ℝ) else 0)) +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Replay.Bytes 32)) +
        (2048 : ℕ) * ((count.choose (count - Replay.Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Replay.Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Replay.Setup.pageSize + 1)) := by
  have facts := fun streams : Fin 2048 → Fin count → Word => Replay.withSetup_facts member
    (pub streams) (layout streams) Replay.pages30_large (Replay.paged streams)
  have layoutOf := fun streams : Fin 2048 → Fin count → Word =>
    (Replay.withSetup_kept (r := r) (pub streams) (Replay.paged streams)).1.trans (layout streams)
  have rootOf := fun streams : Fin 2048 → Fin count → Word =>
    (Replay.withSetup_kept (r := r) (pub streams) (Replay.paged streams)).2.trans
      (rootShape streams)
  have each := fun streams : Fin 2048 → Fin count → Word =>
    key30_final_bytes_knowledge_real setup packageWidths step control shape member (Pub streams)
      blocks (session streams) (bytes streams) commitments head (prefixer streams) premises
      keyBlocks coords early apart (layoutOf streams) (facts streams).1.choose_spec
      (facts streams).2.1 (rootOf streams) (facts streams).2.2.1 inside sizes three fits
      (boundedT streams) (boundedB streams) positive
  have bounded := Replay.streams_of_each_add (pages := 2048) (Key30.views r) enough
    (Key30.views_fits member Replay.pages30_large)
    (fun streams coins => FinalBroken30 setup packageWidths step control shape member blocks
      (fun _ => pub streams) (fun _ => session streams) (fun _ => bytes streams) commitments head
      (fun _ => prefixer streams) budget (Replay.paged streams) coins)
    (fun streams coins broken => finalBroken30_solved setup packageWidths step control shape member
      blocks (fun _ => pub streams) (fun _ => session streams) (fun _ => bytes streams) commitments
      head (fun _ => prefixer streams) (fun _ => layout streams) Replay.pages30_large budget
      (Replay.paged streams) coins broken) each
    fun streams => breakChance_coins setup packageWidths step control shape member blocks
      (fun _ => pub streams) (fun _ => session streams) (fun _ => bytes streams) commitments head
      (fun _ => prefixer streams) budget (Replay.paged streams)
  exact bounded

end Sequential

section Joint

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t L B C S D : ℕ}
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)
  (A : Interleaved
    {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) //
      a.rest.length < finalRoot (laidSetup setup shape) shape}
    (Option Coord → CodeSlot K)
    (Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)) (Fin 4 → F)
    (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
    ((ℕ → Key30.Wire r K) × ByteArray))

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "S₀" => laidSetup setup shape

local notation "O₀" =>
  joinOpening shape member base blocks commitments (finalRoot (laidSetup setup shape) shape + 586)

local notation "Sh₀" =>
  joinTower_shared member base blocks (finalRoot (laidSetup setup shape) shape + t)
    (finalRoot (laidSetup setup shape) shape + 586)

variable (Coord L B C S D t r) in
/-- The coins of the joint recording prover that are independent of the setup: the table, the
function `aux`, the two digest oracles and the tape of the extractor. -/
def JointCoins30 (s budget : ℕ) : Type :=
  (Address (Key30.Wire r K) (s + t) → Option Coord → CodeSlot K) ×
    (Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K)) ×
    (Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s + t) → Replay.Bytes 32 × (Fin 4 → F)) ×
    Tape (Address (Key30.Wire r K) (s + t)) (Option Coord) (CodeSlot K) budget (s + t)

noncomputable instance jointCoins (s budget : ℕ) :
    Fintype (JointCoins30 r Coord t L B C S D s budget) :=
  @instFintypeProd _ _ inferInstance
    (@instFintypeProd _ _ (jointTables _ _) (@instFintypeProd _ _ inferInstance inferInstance))

/-- The event of the term of Module-SIS of the joint recording prover for the public input `base`:
the extractor of the final verifier returns from `jointProver` a solution of Module-SIS (`Solved`,
the event of `Opening.breakChance`). -/
def JointBroken30 (budget : ℕ) (coins : JointCoins30 r Coord t L B C S D s₀ budget) : Prop :=
  ∃ out, Checkpoint.extract (Compose.chain (compose S₀ packageWidths step control shape
        Extract.Page.read head (Opening.bound setup (O₀))) (FinalVerifier.Setup.verifier S₀ shape)
      ((O₀).accepts setup packageWidths step control Extract.Page.read head (Sh₀))
      ((O₀).body setup packageWidths step control Extract.Page.read head (Sh₀))
      (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
      (jointProver setup shape member base blocks A coins.2.1 coins.2.2.1) budget coins.1
      coins.2.2.2 = some out ∧
    Solved ((O₀).body setup packageWidths step control Extract.Page.read head (Sh₀))
      (O₀).tower.key ((O₀).honest setup)
      (((Key30.root r).fold 0).innerBound ((Key30.root r).shape 0)) out

/-- The term of Module-SIS of the interleaved bound is the probability of `JointBroken30` on the
coins. -/
theorem jointBreak_coins (budget : ℕ) :
    𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
        Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
      𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Bytes 32 × (Fin 4 → F),
        (O₀).breakChance setup packageWidths step control Extract.Page.read head (Sh₀)
          (jointProver setup shape member base blocks A aux hashJ) budget =
      𝔼 coins : JointCoins30 r Coord t L B C S D s₀ budget,
        if JointBroken30 setup packageWidths step control shape member base blocks commitments head
          A budget coins then (1 : ℝ) else 0 := by
  unfold Opening.breakChance FinalAkita.breakChance
  refine (expect_rotate _).trans (Eq.trans ?_ (Replay.expect_four fun table aux hash tape =>
    if JointBroken30 setup packageWidths step control shape member base blocks commitments head A
      budget (table, aux, hash, tape) then (1 : ℝ) else 0))
  exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
    Finset.expect_congr rfl fun hash _ => Finset.expect_congr rfl fun tape _ =>
      Replay.indicator_congr Iff.rfl

/-- `JointBroken30` for the public input `pub.withSetup r flat` gives a solution of Module-SIS for
the view `M_I(flat)` of the flat setup vector itself of one of the 54 instances of `Key30.views r`
(Akita Lemma 10.20 with (35)). -/
theorem jointBroken30_solved {N zMax rice : ℕ} (pub : Public)
    (layout : pub.layout = layout30 r zMax rice) (large : 2 ^ Key30.setupVars ≤ N)
    (flat : Fin N → Zq) {budget : ℕ} (coins : JointCoins30 r Coord t L B C S D s₀ budget)
    (broken : JointBroken30 setup packageWidths step control shape member (pub.withSetup r flat)
      blocks commitments head A budget coins) :
    Compression.Akita.Setup.Solved (Key30.views r) flat := by
  have inhabited : Nonempty Coord := blocks.inhabited
  obtain ⟨out, -, solved⟩ := broken
  have coherent := (Replay.withSetup_facts member pub layout large flat).2.2.2
  have keys := Replay.tower30_keys (E := K) member (pub.withSetup r flat) coherent
    (block := blocks.root) (block₁ := blocks.level₁) (block₂ := blocks.level₂)
    (block₃ := blocks.level₃) (block₄ := blocks.level₄) (block₅ := blocks.level₅)
    (block₆ := blocks.level₆) (blockL := blocks.terminal) (total := s₀ + t) (stage := s₀ + 586)
  have reduced := Opening.reduced_shared (o := joinOpening shape member (pub.withSetup r flat)
    blocks commitments (s₀ + 586)) setup packageWidths step control Extract.Page.read head keys
    solved
  exact Compression.Akita.Setup.Solved.congr _
    (fun I listed => Compression.Akita.Setup.view_congr I fun _ small =>
      Replay.cell_withVector member pub large flat
        (lt_of_lt_of_le small ((Key30.views_fit r member).1 I listed))) reduced

end Joint

section Interleaved

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t count L B C S D : ℕ} (pub : (Fin 2048 → Fin count → Word) → Public)
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)
  (A : (Fin 2048 → Fin count → Word) → Interleaved
    {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) //
      a.rest.length < finalRoot (laidSetup setup shape) shape}
    (Option Coord → CodeSlot K)
    (Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)) (Fin 4 → F)
    (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
    ((ℕ → Key30.Wire r K) × ByteArray))

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "one₀" => finalRoot_pos (laidSetup setup shape) shape

local notation "S₀" => laidSetup setup shape

local notation "Pub" streams:max =>
  Replay.Public.withSetup (pub streams) r (Replay.paged streams)

local notation "Os" streams:max =>
  joinOpening shape member (Pub streams) blocks commitments
    (finalRoot (laidSetup setup shape) shape + 586)

local notation "Rans" streams:max point:max =>
  Compose.Ran (compose (laidSetup setup shape) packageWidths step control shape Extract.Page.read
      head (Opening.bound setup (Os streams))) (FinalVerifier.Setup.verifier S₀ shape)
    (Key30.Tower.commit (Opening.tower (Os streams)))
    (Key30.Tower.value (Opening.tower (Os streams)))
    (Key30.Tower.place (Opening.tower (Os streams))) point

/-- The algorithm `B` of Akita Lemma 10.20 for the joint recording prover of a statement and an
interleaved adversary that read the page streams. Its coins are an index of the streams of the
vector and the coins of the experiment. It is a function with no running time. -/
noncomputable def jointFinder30 {zMax rice : ℕ}
    (layout : ∀ streams, (pub streams).layout = layout30 r zMax rice) (budget : ℕ) :
    Compression.Akita.Setup.Finder (Key30.views r).get (2048 * Replay.Setup.pageSize)
      (Replay.StreamIndex count 2048 × JointCoins30 r Coord t L B C S D s₀ budget) :=
  Replay.streamsFinder (Key30.views r)
    (fun streams coins => JointBroken30 setup packageWidths step control shape member (Pub streams)
      blocks commitments head (A streams) budget coins)
    fun streams coins broken => jointBroken30_solved setup packageWidths step control shape member
      blocks commitments head (A streams) (pub streams) (layout streams) Replay.pages30_large
      (Replay.paged streams) coins broken

/-- `key30_final_bytes_knowledge_interleaved` for the page expansion of the code, for an INTERLEAVED
adversary that reads the page streams (Akita Theorem 10.17 in the form (161), Lemma 9.1, Lemma 10.20
(i) with (168), Theorem 10.46 with (210), the paragraph "Setup" of the proof of Theorem 10.45, Lemma
10.47 with (212) and (213), and Section 10.3). The experiment: `streams` are 2048 independent
uniform streams of `count ≥ 4096` words of 64 bits, one for each page, and the public input of the
byte verifier is `(pub streams).withSetup r (Replay.paged streams)`. The statement and the
adversary `A streams` are functions of the streams. The four tables are uniform and independent of
the streams. The probability that the final verifier passes the checks before the batching root and
`verifyOpen` accepts is at most the probability, in the joint recording prover, that these checks
pass, the byte verifier accepts and the proof of the extractor satisfies `Verifies`, plus the bound
of `key30_final_bytes_knowledge_interleaved` with the sum over the 54 views `I` of the row of
`Adv_I(B_I)` for `jointFinder30` in place of `breakChance`, plus `2048·C(count, u)·(59/2^64)^u`,
`u = count − 4096 + 1`. -/
theorem key30_final_interleaved_paged (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : ∀ streams, (pub streams).layout = layout30 r zMax rice)
    (rootShape : ∀ streams, (pub streams).root = Replay.root30 r) (inside : 586 < t)
    (enough : Replay.Setup.pageSize ≤ count) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S)
    (fits : 4128 ≤ D) {tables sessions queries digests : ℕ}
    (bounded : ∀ streams, (A streams).Bound tables sessions queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 streams : Fin 2048 → Fin count → Word,
      𝔼 T : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
      𝔼 H : Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F,
        𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
          𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
            (if Rans streams (pointOf s₀ ((A streams).eval (fun point => T point.val) H fs hash).1
                  T) ∧
                Replay.verifyOpen ((pubOf30 r (Pub streams) (sessionOf one₀ H) s₀
                  (pointOf s₀ ((A streams).eval (fun point => T point.val) H fs hash).1
                    T)).withOracles fs hash)
                  ((A streams).eval (fun point => T point.val) H fs hash).2 = .verdict .accept
              then (1 : ℝ) else 0) ≤
      (𝔼 streams : Fin 2048 → Fin count → Word,
        𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
        𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
            Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
          𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
              Replay.Bytes 32 × (Fin 4 → F),
            𝔼 tape : Tape (Address (Key30.Wire r K) (s₀ + t)) (Option Coord) (CodeSlot K) budget
                (s₀ + t),
              (if Rans streams (simPoint setup shape member (Pub streams) blocks (A streams) table
                    aux hashJ) ∧
                  Replay.verifyOpen ((simPub setup shape member (Pub streams) blocks (A streams)
                      table aux hashJ).withOracles
                      (jointFs setup shape member (Pub streams) blocks (A streams) table aux hashJ)
                      (fun x => (hashJ (.inl x)).1))
                    (jointOut setup shape (A streams) (jointSeen setup shape member (Pub streams)
                      blocks (A streams) table aux hashJ) hashJ).2 = .verdict .accept ∧
                  Verifies setup.ajtai setup.circuitKeys step packageWidths control
                    (head (played (jointProver setup shape member (Pub streams) blocks (A streams)
                      aux hashJ) table).first).statement
                    ((Os streams).proof setup packageWidths step control Extract.Page.read head
                      (joinTower_shared member (Pub streams) blocks (s₀ + t) _)
                      (jointProver setup shape member (Pub streams) blocks (A streams) aux hashJ)
                      budget table tape)
                then (1 : ℝ) else 0)) +
        (((tables + queries + s₀ + 587 : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((tables + queries + s₀ + 587 : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          (∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
              (Rq ((Key30.views r).get i).degree),
            𝔼 coins : (Fin (2048 * Replay.Setup.pageSize) → Zq) ×
                (Replay.StreamIndex count 2048 × JointCoins30 r Coord t L B C S D s₀ budget),
              (if (Compression.Akita.Setup.embedded (Key30.views_fits member Replay.pages30_large)
                (jointFinder30 setup packageWidths step control shape member blocks pub commitments
                  head A layout budget) i M coins).isSome
                then (1 : ℝ) else 0)) +
          (((sessions + digests + 3 : ℕ) : ℝ) *
              ((((sessions + digests + 3) + 2 * (tables + queries + s₀ + 587) : ℕ) : ℝ) /
                Fintype.card (Replay.Bytes 32)) +
            (((sessions + 1).choose 2 + (sessions + 1) * (queries + 587) : ℕ) : ℝ) /
              (fieldModulus : ℝ) ^ 4)) +
        (2048 : ℕ) * ((count.choose (count - Replay.Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Replay.Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Replay.Setup.pageSize + 1)) := by
  have facts := fun streams : Fin 2048 → Fin count → Word => Replay.withSetup_facts member
    (pub streams) (layout streams) Replay.pages30_large (Replay.paged streams)
  have layoutOf := fun streams : Fin 2048 → Fin count → Word =>
    (Replay.withSetup_kept (r := r) (pub streams) (Replay.paged streams)).1.trans (layout streams)
  have rootOf := fun streams : Fin 2048 → Fin count → Word =>
    (Replay.withSetup_kept (r := r) (pub streams) (Replay.paged streams)).2.trans
      (rootShape streams)
  have each := fun streams : Fin 2048 → Fin count → Word =>
    (key30_final_bytes_knowledge_interleaved setup packageWidths step control shape member
      (Pub streams) blocks commitments head (A streams) premises keyBlocks coords early apart
      (layoutOf streams) (facts streams).1.choose_spec (facts streams).2.1 (rootOf streams)
      (facts streams).2.2.1 inside sizes three fits (bounded streams) positive).trans
      (le_of_eq (congrArg _ (add_assoc _ _ _)))
  have paged := Replay.streams_of_each_add (pages := 2048) (Key30.views r) enough
    (Key30.views_fits member Replay.pages30_large)
    (fun streams coins => JointBroken30 setup packageWidths step control shape member (Pub streams)
      blocks commitments head (A streams) budget coins)
    (fun streams coins broken => jointBroken30_solved setup packageWidths step control shape member
      blocks commitments head (A streams) (pub streams) (layout streams) Replay.pages30_large
      (Replay.paged streams) coins broken) each
    fun streams => jointBreak_coins setup packageWidths step control shape member (Pub streams)
      blocks commitments head (A streams) budget
  exact paged

end Interleaved

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
