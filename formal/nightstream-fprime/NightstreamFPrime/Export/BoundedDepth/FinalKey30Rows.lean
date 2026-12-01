import NightstreamFPrime.Export.BoundedDepth.FinalKey30Real

/-! The forms of the bounds of `FinalKey30Real.lean` for a setup whose rows are the rows of the
packages (`FinalRows.premises_of_rows`): the hypotheses on the setup are those of the claims of
`Claims.AkitaKey30` (SPEC.md Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem
10.17 in the form (161), and Section 10.3). -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public Blocks30 Registered30
  layout30 fold30 pubOf30 Fq model30 drawBytes30)

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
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

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

section Rows

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
  {cubeFits : RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
  (exports : TerminalBridge.Exports relation setup.ajtai setup.circuitKeys step cubeFits)
  (complete : StepExtend.Complete exports)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t N : ℕ} (pubF : (Fin N → Zq) → Public)

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "Wire₀" => Key30.Wire r K

local notation "Reply₀" => Option Coord → CodeSlot K

variable (session : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → ByteArray)
  (sessionF : (Fin N → Zq) → Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → ByteArray) {L B C S D : ℕ}
  (bytes : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) →
    Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D)
      (Replay.Bytes 32) ByteArray)
  (bytesF : (Fin N → Zq) → Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) →
    Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D)
      (Replay.Bytes 32) ByteArray)
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)
  (prefixer : OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
    // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
      (ℕ → Key30.Wire r K))
  (prefixerF : (Fin N → Zq) →
    OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
      // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
      (ℕ → Key30.Wire r K))

local notation "S₀" => laidSetup setup shape

local notation "O₀" =>
  joinOpening shape member base blocks commitments (finalRoot (laidSetup setup shape) shape + 586)

local notation "Of" flat:max =>
  joinOpening shape member (Replay.Public.withSetup (pubF flat) r flat) blocks commitments
    (finalRoot (laidSetup setup shape) shape + 586)

local notation "Ran₀" point:max =>
  Compose.Ran (compose (laidSetup setup shape) complete.packageWidth step control shape
      Extract.Page.read head (Opening.bound setup (O₀)))
    (FinalVerifier.Setup.verifier S₀ shape) (Key30.Tower.commit (Opening.tower (O₀)))
    (Key30.Tower.value (Opening.tower (O₀))) (Key30.Tower.place (Opening.tower (O₀))) point

local notation "Ranf" flat:max point:max =>
  Compose.Ran (compose (laidSetup setup shape) complete.packageWidth step control shape
      Extract.Page.read head (Opening.bound setup (Of flat)))
    (FinalVerifier.Setup.verifier S₀ shape) (Key30.Tower.commit (Opening.tower (Of flat)))
    (Key30.Tower.value (Opening.tower (Of flat))) (Key30.Tower.place (Opening.tower (Of flat)))
    point

local notation "M₀" => model30 (E := K) (Coord := Coord) member

/-- `key30_final_bytes_sound_real` for a setup whose rows are the rows of the packages
(`FinalRows.premises_of_rows`): the hypothesis `premises` is `rows`, and the package widths are
`complete.packageWidth`. -/
theorem key30_final_bytes_sound_real_rows
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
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
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            Replay.verifyOpen
              ((pubOf30 r base session s₀ (bytePoint setup shape prefixer table)).withOracles fs
                hash)
              ((bytes (bytePoint setup shape prefixer table)).eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
              (M₀).openAccepted blocks
                (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
                (bytes (bytePoint setup shape prefixer table))
                (byteTable setup shape prefixer table) aux hash ∧
              Checkpoint.extract (Compose.chain (compose (laidSetup setup shape)
                  complete.packageWidth step control shape Extract.Page.read head
                  (Opening.bound setup (O₀))) (FinalVerifier.Setup.verifier S₀ shape)
                ((O₀).accepts setup complete.packageWidth step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _))
                ((O₀).body setup complete.packageWidth step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _))
                (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
                (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
                table tape ≠ none
            then (1 : ℝ) else 0)) +
        (((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Replay.Bytes 32)) :=
  key30_final_bytes_sound_real setup complete.packageWidth step control shape member base blocks
    session bytes commitments head prefixer (FinalRows.premises_of_rows setup exports complete rows)
    keyBlocks coords early apart layout terminalSetup expanded rootShape registered inside
    sizes three fits boundedT boundedB positive

/-- `key30_final_bytes_knowledge_real` for a setup whose rows are the rows of the packages
(`FinalRows.premises_of_rows`). -/
theorem key30_final_bytes_knowledge_real_rows
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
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
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            Replay.verifyOpen
              ((pubOf30 r base session s₀ (bytePoint setup shape prefixer table)).withOracles fs
                hash)
              ((bytes (bytePoint setup shape prefixer table)).eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
              (M₀).openAccepted blocks
                (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
                (bytes (bytePoint setup shape prefixer table))
                (byteTable setup shape prefixer table) aux hash ∧
              Verifies setup.ajtai setup.circuitKeys step complete.packageWidth control
                (head (played (relabel Subtype.val prefixer) table).first).statement
                ((O₀).proof setup complete.packageWidth step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _)
                  (finalProver setup shape member base blocks session bytes prefixer aux hash)
                  budget table tape)
            then (1 : ℝ) else 0)) +
        (((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
            𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
            (O₀).breakChance setup complete.packageWidth step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _)
              (finalProver setup shape member base blocks session bytes prefixer aux hash) budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Replay.Bytes 32)) :=
  key30_final_bytes_knowledge_real setup complete.packageWidth step control shape member base
    blocks session bytes commitments head prefixer
    (FinalRows.premises_of_rows setup exports complete rows) keyBlocks coords early apart
    layout terminalSetup expanded rootShape registered inside sizes three fits boundedT boundedB
    positive

/-- `key30_final_bytes_uniform_real` for a setup whose rows are the rows of the packages
(`FinalRows.premises_of_rows`). -/
theorem key30_final_bytes_uniform_real_rows
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : ∀ flat, (pubF flat).layout = layout30 r zMax rice)
    (rootShape : ∀ flat, (pubF flat).root = Replay.root30 r) (large : 2 ^ Key30.setupVars ≤ N)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : ∀ flat, (prefixerF flat).QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ flat p, (bytesF flat p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 flat : Fin N → Zq,
      𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ranf flat (played (relabel Subtype.val (prefixerF flat)) table) ∧
            Replay.verifyOpen
              ((pubOf30 r ((pubF flat).withSetup r flat) (sessionF flat) s₀
                (bytePoint setup shape (prefixerF flat) table)).withOracles fs hash)
              ((bytesF flat (bytePoint setup shape (prefixerF flat) table)).eval fs hash) =
                .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 flat : Fin N → Zq,
        𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if Ranf flat (played (relabel Subtype.val (prefixerF flat)) table) ∧
              (M₀).openAccepted blocks
                (pubOf30 r ((pubF flat).withSetup r flat) (sessionF flat) s₀
                  (bytePoint setup shape (prefixerF flat) table))
                (bytesF flat (bytePoint setup shape (prefixerF flat) table))
                (byteTable setup shape (prefixerF flat) table) aux hash ∧
              Verifies setup.ajtai setup.circuitKeys step complete.packageWidth control
                (head (played (relabel Subtype.val (prefixerF flat)) table).first).statement
                ((Of flat).proof setup complete.packageWidth step control Extract.Page.read head
                  (joinTower_shared member ((pubF flat).withSetup r flat) blocks (s₀ + t) _)
                  (finalProver setup shape member ((pubF flat).withSetup r flat) blocks
                    (sessionF flat) (bytesF flat) (prefixerF flat) aux hash) budget table tape)
            then (1 : ℝ) else 0)) +
        (((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
              (Rq ((Key30.views r).get i).degree),
            𝔼 coins : (Fin N → Zq) × Replay.Coins30 K Coord L B C S D (s₀ + t) r budget,
              (if (Compression.Akita.Setup.embedded (Key30.views_fits member large)
                (finalFinder30 setup complete.packageWidth step control shape member blocks pubF
                  sessionF bytesF commitments head prefixerF layout large budget) i M coins).isSome
                then (1 : ℝ) else 0) +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Replay.Bytes 32)) :=
  key30_final_bytes_uniform_real setup complete.packageWidth step control shape member blocks pubF
    sessionF bytesF commitments head prefixerF
    (FinalRows.premises_of_rows setup exports complete rows) keyBlocks coords early apart
    layout rootShape large inside sizes three fits boundedT boundedB positive

end Rows

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
