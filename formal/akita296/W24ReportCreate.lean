import W24ReportReduction
import CreateExtraction
import W24ReportLocal

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.W24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

variable {Wire Coord Inner CandT KeyT : Type} {total : ℕ}
  [Fintype Coord] [DecidableEq Coord]

def rootKey (S : SetupVector) (g : Fin 1) := Key.ofSetup S (root.shape g)

structure BoundCreate
    (S : SetupVector) (accept : Prefix Wire (Option Coord → Slot) total → Prop)
    (registered : Wire → Early.ProtocolRows)
    (initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload) (error : ℝ) where
  row : CertifiedCreate (Inner := Inner) (BreakT := Break S) (CandT := CandT) (KeyT := KeyT)
    accept registered (rootKey S) initialCommit error
  holds : row.checkpoint.breaks = Held S
  locality : Meter.Local row.checkpoint

/-- Specialize all seven matrix families of the create extractor to one setup.
The terminal reader supplies the non-matrix fields of the terminal. -/
def boundCreate {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord]
    [Nonempty Coord] {total : ℕ} (S : SetupVector) :=
  fun {read : Reader Wire} {accept : Prefix Wire (Option Coord → Slot) total → Prop}
    {β claim block flat scan β₁ claim₁ block₁ registry reference
      β₂ claim₂ block₂ claim₃ block₃ claim₄ block₄ claim₅ block₅}
    {L : Terminal terminal E Wire Coord Slot total (.euclidean normTerminal.operator normTerminal.limit)}
    {commit value place commits values places commit₁ commit₂ commit₃ commit₄ commit₅ stateOf}
    (slots : 24 ≤ Fintype.card Coord) injective injective₁ injective₂ injective₃ injective₄
    injective₅ pinned next inside injectiveL terminalDecoder linked
    (registered : Wire → Early.ProtocolRows) initialCommit (fits : 75 ≤ total) bound
    (prefixRun : ∀ p, accept p → Early.PublicRun read registered value place p) =>
  let row := createExtractor (read := read) (accept := accept) (β := β)
    (key := rootKey S) (openKey := Batch.OpenKey.ofSetup S root)
    (claim := claim) (block := block) (flat := flat) (scan := scan)
    (β₁ := β₁) (key₁ := fun g => Key.ofSetup S (offload.shape g))
    (openKey₁ := Batch.OpenKey.ofSetup S offload) (claim₁ := claim₁) (block₁ := block₁)
    (registry := registry) (reference := reference)
    (β₂ := β₂) (key₂ := Key.ofSetup S packing.shape) (openKey₂ := OpeningKey.ofSetup S packing.opening)
    (claim₂ := claim₂) (block₂ := block₂)
    (key₃ := Key.ofSetup S trace₃.shape) (openKey₃ := OpeningKey.ofSetup S trace₃.opening)
    (claim₃ := claim₃) (block₃ := block₃)
    (key₄ := Key.ofSetup S trace₄.shape) (openKey₄ := OpeningKey.ofSetup S trace₄.opening)
    (claim₄ := claim₄) (block₄ := block₄)
    (key₅ := Key.ofSetup S trace₅.shape) (openKey₅ := OpeningKey.ofSetup S trace₅.opening)
    (claim₅ := claim₅) (block₅ := block₅)
    (L := { L with matrix := (Key.ofSetup S terminal).inner })
    (commit := commit) (value := value) (place := place) (commits := commits)
    (values := values) (places := places) (commit₁ := commit₁) (commit₂ := commit₂)
    (commit₃ := commit₃) (commit₄ := commit₄) (commit₅ := commit₅) (stateOf := stateOf)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ pinned next inside
    injectiveL terminalDecoder linked registered initialCommit fits bound prefixRun
  let result := BoundCreate.mk row.val rfl (by
    dsimp only [row, createExtractor]
    apply Meter.segment_local
    unfold FreshTower.directRoot
    apply Meter.tier_local
    apply Meter.segment_local
    apply Meter.tier_local
    apply Meter.tier_local
    apply Meter.tier_local
    apply Meter.tier_local
    apply Meter.tier_local
    exact Meter.terminal_local)
  Subtype.mk result (p := fun r => Early.CarriesOpening r.row.checkpoint
    (OpensAt 75 commit value place (rootKey S) (fun _ => 31))) row.property

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.boundCreate

end
end ProtogaLattice.Akita.Fresh24.W24
