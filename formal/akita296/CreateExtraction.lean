import Extraction
import PrefixCheckpoint
import PrefixTranscript

/-! The direct-assignment create checkpoint over the exact W24 setup, trace tiers and terminal.
The input oracle table and transcript reader are shared by the fresh and Akita checks. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open scoped BigOperators
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

variable {Wire Coord Inner BreakT CandT KeyT : Type} {total : ℕ}
  [Fintype Coord] [DecidableEq Coord]

structure CertifiedCreate
    (accept : Prefix Wire (Option Coord → Slot) total → Prop)
    (registered : Wire → Early.ProtocolRows) (key : (g : Fin 1) → Key (root.shape g))
    (initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload) (error : ℝ) where
  checkpoint : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total)
    (Option Coord) Slot (ℕ → Wire) Inner BreakT CandT KeyT (Option root.Weak)
  checked : Tier.Suffix accept 0 (Early.RegisteredWitness registered key initialCommit) checkpoint
    (75 * (32 / (Fintype.card E : ℝ)) + error) 268 452985716736

attribute [local instance low] Classical.propDecidable

/-- The first certificate opens the original W commitment, or the extractor produces a
tower binding break. The accepted-miss bound includes both the direct verifier and the Akita
opening, plus 268 bounded retry loops. -/
theorem CertifiedCreate.extraction [Finite Wire]
    {accept : Prefix Wire (Option Coord → Slot) total → Prop} {registered : Wire → Early.ProtocolRows}
    {key : (g : Fin 1) → Key (root.shape g)} {initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {error : ℝ} (row : CertifiedCreate (Inner := Inner) (BreakT := BreakT) (CandT := CandT) (KeyT := KeyT)
      accept registered key initialCommit error)
    (prover : NightstreamFPrime.Spec.RandomOracle.OracleComp (Address Wire total)
      (Option Coord → Slot) (ℕ → Wire))
    {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (∀ table tape, ∀ out ∈ NightstreamFPrime.Spec.Checkpoint.extract row.checkpoint prover budget table tape,
      accept (row.checkpoint.protocol.final prover table) ∧
        Sum.elim (fun cert => Early.RegisteredWitness registered key initialCommit
          (row.checkpoint.protocol.input prover table 0) (row.checkpoint.witness cert))
          row.checkpoint.breaks out) ∧
    (𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget row.checkpoint.protocol.stages,
      if accept (row.checkpoint.protocol.final prover table) ∧
        NightstreamFPrime.Spec.Checkpoint.extract row.checkpoint prover budget table tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (75 * (32 / (Fintype.card E : ℝ)) + error) + (queries + 1) * 268 / budget := by
  constructor
  · intro table tape out result
    have got := row.checked.extract_sound rfl prover budget table tape out result
    exact ⟨(congrFun (congrArg Protocol.accept row.checked.protocol) _).mp got.1, got.2⟩
  · have bound := row.checked.extraction_le rfl prover bounded positive
    rw [congrArg Protocol.accept row.checked.protocol] at bound
    exact bound

theorem CertifiedCreate.indexedMiss [Finite Wire]
    {accept : Prefix Wire (Option Coord → Slot) total → Prop} {registered : Wire → Early.ProtocolRows}
    {key : (g : Fin 1) → Key (root.shape g)} {initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {error : ℝ} (row : CertifiedCreate (Inner := Inner) (BreakT := BreakT) (CandT := CandT) (KeyT := KeyT)
      accept registered key initialCommit error)
    (prover : NightstreamFPrime.Spec.RandomOracle.OracleComp (Address Wire total × Option Coord)
      Slot (ℕ → Wire)) {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (𝔼 table : Address Wire total × Option Coord → Slot,
      𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget row.checkpoint.protocol.stages,
      if accept (row.checkpoint.protocol.path (prover.run table) (Function.curry table)
          row.checkpoint.protocol.stages) ∧
        NightstreamFPrime.Spec.Checkpoint.extract row.checkpoint (IndexedQueries.grouped prover) budget
          (Function.curry table) tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (75 * (32 / (Fintype.card E : ℝ)) + error) + (queries + 1) * 268 / budget :=
  IndexedQueries.acceptedMiss row.checked rfl prover bounded positive

/-- Instance of the registered create extractor for the W24 tower. The root binding break
is the left summand of the tower's binding relation. All six tier links and the terminal
are the public verifier checks required by `tower_suffix`. -/
noncomputable def createExtractor {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord]
    [Nonempty Coord] {total : ℕ} :=
  fun {read : Reader Wire} {accept : Prefix Wire (Option Coord → Slot) total → Prop}
    {β key openKey claim block flat scan β₁ key₁ openKey₁ claim₁ block₁ registry reference
      β₂ key₂ openKey₂ claim₂ block₂ key₃ openKey₃ claim₃ block₃ key₄ openKey₄ claim₄ block₄
      key₅ openKey₅ claim₅ block₅ L commit value place commits values places commit₁ commit₂
      commit₃ commit₄ commit₅ stateOf}
    (slots : 24 ≤ Fintype.card Coord) injective injective₁ injective₂ injective₃ injective₄
    injective₅ pinned next inside injectiveL terminalDecoder linked
    (registered : Wire → Early.ProtocolRows) initialCommit (fits : 75 ≤ total) bound
    (prefixRun : ∀ p, accept p → Early.PublicRun read registered value place p) =>
  let after := tower_suffix («E» := E) (start := 75) (read := read) (accept := accept) (β := β)
    (key := key) (openKey := openKey) (claim := claim) (block := block) (flat := flat) (scan := scan)
    (β₁ := β₁) (key₁ := key₁) (openKey₁ := openKey₁) (claim₁ := claim₁) (block₁ := block₁)
    (registry := registry) (reference := reference) (β₂ := β₂) (key₂ := key₂) (openKey₂ := openKey₂)
    (claim₂ := claim₂) (block₂ := block₂) (key₃ := key₃) (openKey₃ := openKey₃) (claim₃ := claim₃)
    (block₃ := block₃) (key₄ := key₄) (openKey₄ := openKey₄) (claim₄ := claim₄) (block₄ := block₄)
    (key₅ := key₅) (openKey₅ := openKey₅) (claim₅ := claim₅) (block₅ := block₅)
    (L := L) (commit := commit) (value := value) (place := place) (commits := commits)
    (values := values) (places := places) (commit₁ := commit₁) (commit₂ := commit₂)
    (commit₃ := commit₃) (commit₄ := commit₄) (commit₅ := commit₅) (stateOf := stateOf)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ pinned next inside
    injectiveL terminalDecoder linked
  let row := CertifiedCreate.mk _ (Early.suffix read registered openKey (initialCommit := initialCommit)
    Sum.inl slots fits bound prefixRun
    (fun _ isSome => isSome) after)
  Subtype.mk row (p := fun r => Early.CarriesOpening r.checkpoint
    (OpensAt 75 commit value place key (fun _ => 31)))
    (Early.carries read registered openKey Sum.inl after)

#audit_axioms ProtogaLattice.Akita.Fresh24.CertifiedCreate.indexedMiss
#audit_axioms ProtogaLattice.Akita.Fresh24.CertifiedCreate.extraction
#audit_axioms ProtogaLattice.Akita.Fresh24.createExtractor
end ProtogaLattice.Akita.Fresh24

namespace ProtogaLattice.Akita.Fresh24.SixLane

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open scoped BigOperators
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.WholeRun

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

variable {Wire Coord Inner BreakT CandT KeyT : Type} {total : ℕ}
  [Fintype Coord] [DecidableEq Coord]

/-- `draws` is the direct verifier's draw count, which Rust's six-lane layout fixes
(`Early.SixLane.drawCount`). -/
structure CertifiedCreate (draws : ℕ)
    (accept : Prefix Wire (Option Coord → Slot) total → Prop)
    (registered : Wire → Registered) (key : (g : Fin 1) → Key (root.shape g))
    (initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload) (error : ℝ) where
  checkpoint : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total)
    (Option Coord) Slot (ℕ → Wire) Inner BreakT CandT KeyT (Option root.Weak)
  checked : Tier.Suffix accept 0 (Early.SixLane.RegisteredWitness registered key initialCommit) checkpoint
    (draws * (32 / (Fintype.card E : ℝ)) + error) 268 452985716736

attribute [local instance low] Classical.propDecidable

/-- The first certificate opens the original W commitment, or the extractor produces a
tower binding break. The accepted-miss bound includes both the direct verifier and the Akita
opening, plus 268 bounded retry loops. -/
theorem CertifiedCreate.extraction [Finite Wire] {draws : ℕ}
    {accept : Prefix Wire (Option Coord → Slot) total → Prop} {registered : Wire → Registered}
    {key : (g : Fin 1) → Key (root.shape g)} {initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {error : ℝ} (row : CertifiedCreate (Inner := Inner) (BreakT := BreakT) (CandT := CandT) (KeyT := KeyT)
      draws accept registered key initialCommit error)
    (prover : NightstreamFPrime.Spec.RandomOracle.OracleComp (Address Wire total)
      (Option Coord → Slot) (ℕ → Wire))
    {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (∀ table tape, ∀ out ∈ NightstreamFPrime.Spec.Checkpoint.extract row.checkpoint prover budget table tape,
      accept (row.checkpoint.protocol.final prover table) ∧
        Sum.elim (fun cert => Early.SixLane.RegisteredWitness registered key initialCommit
          (row.checkpoint.protocol.input prover table 0) (row.checkpoint.witness cert))
          row.checkpoint.breaks out) ∧
    (𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget row.checkpoint.protocol.stages,
      if accept (row.checkpoint.protocol.final prover table) ∧
        NightstreamFPrime.Spec.Checkpoint.extract row.checkpoint prover budget table tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (draws * (32 / (Fintype.card E : ℝ)) + error) + (queries + 1) * 268 / budget := by
  constructor
  · intro table tape out result
    have got := row.checked.extract_sound rfl prover budget table tape out result
    exact ⟨(congrFun (congrArg Protocol.accept row.checked.protocol) _).mp got.1, got.2⟩
  · have bound := row.checked.extraction_le rfl prover bounded positive
    rw [congrArg Protocol.accept row.checked.protocol] at bound
    exact bound

theorem CertifiedCreate.indexedMiss [Finite Wire] {draws : ℕ}
    {accept : Prefix Wire (Option Coord → Slot) total → Prop} {registered : Wire → Registered}
    {key : (g : Fin 1) → Key (root.shape g)} {initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {error : ℝ} (row : CertifiedCreate (Inner := Inner) (BreakT := BreakT) (CandT := CandT) (KeyT := KeyT)
      draws accept registered key initialCommit error)
    (prover : NightstreamFPrime.Spec.RandomOracle.OracleComp (Address Wire total × Option Coord)
      Slot (ℕ → Wire)) {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (𝔼 table : Address Wire total × Option Coord → Slot,
      𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget row.checkpoint.protocol.stages,
      if accept (row.checkpoint.protocol.path (prover.run table) (Function.curry table)
          row.checkpoint.protocol.stages) ∧
        NightstreamFPrime.Spec.Checkpoint.extract row.checkpoint (IndexedQueries.grouped prover) budget
          (Function.curry table) tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (draws * (32 / (Fintype.card E : ℝ)) + error) + (queries + 1) * 268 / budget :=
  IndexedQueries.acceptedMiss row.checked rfl prover bounded positive

/-- Instance of the registered create extractor for the W24 tower. The root binding break
is the left summand of the tower's binding relation. All six tier links and the terminal
are the public verifier checks required by `tower_suffix`. -/
noncomputable def createExtractor {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord]
    [Nonempty Coord] {total : ℕ} :=
  fun {read : Reader Wire} {accept : Prefix Wire (Option Coord → Slot) total → Prop}
    {β key openKey claim block flat scan β₁ key₁ openKey₁ claim₁ block₁ registry reference
      β₂ key₂ openKey₂ claim₂ block₂ key₃ openKey₃ claim₃ block₃ key₄ openKey₄ claim₄ block₄
      key₅ openKey₅ claim₅ block₅ L commit value place commits values places commit₁ commit₂
      commit₃ commit₄ commit₅ stateOf}
    {draws : ℕ}
    (slots : 24 ≤ Fintype.card Coord) injective injective₁ injective₂ injective₃ injective₄
    injective₅ pinned next inside injectiveL terminalDecoder linked
    (registered : Wire → Registered) initialCommit (nonzero : 0 < draws)
    (enough : ∀ w g, (registered w).small.split.n g ≤ Fintype.card Coord)
    (count : ∀ w, Early.SixLane.drawCount (registered w) ≤ draws) (fits : draws ≤ total) bound
    (presented : ∀ p, accept p →
      Early.SixLane.Transcript.PresentedPrefix draws read registered value place p) =>
  let after := tower_suffix («E» := E) (start := draws) (read := read) (accept := accept) (β := β)
    (key := key) (openKey := openKey) (claim := claim) (block := block) (flat := flat) (scan := scan)
    (β₁ := β₁) (key₁ := key₁) (openKey₁ := openKey₁) (claim₁ := claim₁) (block₁ := block₁)
    (registry := registry) (reference := reference) (β₂ := β₂) (key₂ := key₂) (openKey₂ := openKey₂)
    (claim₂ := claim₂) (block₂ := block₂) (key₃ := key₃) (openKey₃ := openKey₃) (claim₃ := claim₃)
    (block₃ := block₃) (key₄ := key₄) (openKey₄ := openKey₄) (claim₄ := claim₄) (block₄ := block₄)
    (key₅ := key₅) (openKey₅ := openKey₅) (claim₅ := claim₅) (block₅ := block₅)
    (L := L) (commit := commit) (value := value) (place := place) (commits := commits)
    (values := values) (places := places) (commit₁ := commit₁) (commit₂ := commit₂)
    (commit₃ := commit₃) (commit₄ := commit₄) (commit₅ := commit₅) (stateOf := stateOf)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ pinned next inside
    injectiveL terminalDecoder linked
  CertifiedCreate.mk _ (Early.SixLane.suffix read registered openKey (initialCommit := initialCommit)
    Sum.inl nonzero enough count fits bound (fun p accepted => (presented p accepted).publicRun)
    (fun _ isSome => isSome) after)

#audit_axioms ProtogaLattice.Akita.Fresh24.SixLane.CertifiedCreate.indexedMiss
#audit_axioms ProtogaLattice.Akita.Fresh24.SixLane.CertifiedCreate.extraction
#audit_axioms ProtogaLattice.Akita.Fresh24.SixLane.createExtractor

end ProtogaLattice.Akita.Fresh24.SixLane
