import W24ReportView
import K30Schedule
import OffTower

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec (fieldModulus)
open Key20 (maps)

abbrev Coord := Fin 128
abbrev Supply := Fin (2 ^ 24) → Zq
abbrev Path (E Wire : Type) := Prefix Wire (Option Coord → Replay.CodeSlot E) 507

def root : Batch (Fin 1) where
  shape _ := { Key20.level₁.shape with
    blocks := 128, blockLength := 32,
    sourceBase := 256, sourceDigits := 8 }
  carrierDegree _ := 64
  carrierPositive _ := ⟨by decide⟩
  planes _ := 2
  packing _ := 8
  tower _ := rfl
  fold _ := ⟨51, 8, 6⟩
  openDegree := 128
  openDivides _ := ⟨1, rfl⟩
  openRank := 1
  chain := some (maps 128)

noncomputable def keys (s : Supply) (g : Fin 1) := Key.ofSetup s (root.shape g)

def level₁ : Key20.Level where
  shape := {
    innerDegree := 256, outerDegree := 128, divides := ⟨2, rfl⟩, blocks := 38
    blockLength := 512, sourceBase := 8, sourceDigits := 1, innerRank := 3, openingBase := 8
    openingDigits := 22, certifiedBase := 8, outerRank := 1, slices := 2
    chain := some (maps 256) }
  opening := {
    carrierDegree := 128, planes := 2, packing := 1, tower := rfl, openDegree := 128
    openDivides := ⟨2, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨31, 8, 4⟩
  vars := 21
  batch := 4

def level₂ : Key20.Level where
  shape := { Key20.level₂.shape with
    blocks := 23, innerRank := 5, openingBase := 8,
    openingDigits := 22, certifiedBase := 8 }
  opening := {
    carrierDegree := 64, planes := 2, packing := 1, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨51, 8, 4⟩
  vars := 20
  batch := 4

def trace₃ : Key20.Level where
  shape := { Key20.level₄.shape with
    blocks := 11, blockLength := 1024, sourceBase := 8,
    innerRank := 7, openingBase := 32, openingDigits := 13, certifiedBase := 32,
    outerRank := 2, chain := some (maps 128) }
  opening := {
    carrierDegree := 64, planes := 1, packing := 1, tower := rfl, openDegree := 64
    openDivides := ⟨1, rfl⟩, openRank := 2, chain := some (maps 128) }
  fold := ⟨53, 32, 2⟩
  vars := 18
  batch := 5

def trace₄ := Key20.level₄
def trace₅ := Key20.level₅
def terminal := Key20.terminal
def norm₃ : Key20.Squared := ⟨18, 370774647, 16⟩
def norm₄ : Key20.Squared := ⟨18, 1424196530, 15⟩
def norm₅ := Key20.norm₅
def normTerminal := Key20.normTerminal

theorem rootSized : root.cells ≤ 2 ^ 23 ∧ root.quotientRoom 22 ≤ 2 ^ 23 ∧
    root.rowCount + 1 ≤ 2 ^ 4 ∧ (∀ g, 2 ≤ (root.fold g).responseBase) ∧
    (∀ g, (root.shape g).certifiedBase = 8) ∧ 8 < fieldModulus := by decide

theorem packingFits : ∀ L ∈ [level₁, level₂],
    L.opening.cells L.fold ≤ 2 ^ L.vars ∧ L.opening.quotientRoom L.fold 22 ≤ 2 ^ L.vars ∧
    L.opening.rowCount + 1 ≤ 2 ^ L.batch ∧ 2 ≤ L.fold.responseBase ∧
    L.shape.certifiedBase < fieldModulus := by decide

theorem tracesFit : ∀ L ∈ [trace₃, trace₄, trace₅],
    L.opening.cells L.fold ≤ 2 ^ L.vars ∧
    L.opening.traceRowCount + 1 ≤ 2 ^ L.batch ∧ 2 ≤ L.fold.responseBase ∧
    L.shape.certifiedBase < fieldModulus := by decide

theorem normsFit : ∀ entry ∈ [(trace₃, norm₃), (trace₄, norm₄), (trace₅, norm₅)],
    entry.1.shape.blockLength * entry.1.shape.sourceDigits * entry.1.shape.innerDegree =
      2 ^ entry.2.vars ∧
    max (entry.1.shape.directLimit entry.1.fold) entry.2.limit < fieldModulus := by
  simp only [Shape.directLimit_eq]
  decide

def schedule : Row :=
  let pack : Group := ⟨false, .packing, .coefficient⟩
  let sq : Group := ⟨false, .trace, .euclidean⟩
  ⟨[⟨[pack], true, .quotientLift, 1, 2 ^ 22, 4953728⟩,
    ⟨[pack], true, .quotientLift, 1, 4953728, 1448320⟩,
    ⟨[pack], true, .quotientLift, 1, 1448320, 702080⟩,
    ⟨[sq], true, .quotientFree, 1, 702080, 228864⟩,
    ⟨[sq], false, .quotientFree, 1, 228864, 109888⟩,
    ⟨[sq], false, .quotientFree, 1, 109888, 77120⟩], 77120⟩

theorem scheduleConditions :
    schedule.Compressed ∧ schedule.RingChecks ∧ schedule.Interface ∧
    schedule.Chained ∧ ¬schedule.Methods := by decide

open AkitaSchedules K30Schedule in
def expectedTower : List Numbers :=
  [([entry (31, 10) (root.shape 0) (root.opening 0) (root.fold 0) none],
    [columns (root.shape 0) (root.opening 0), aligned (root.quotientRoom 22)
      (block (root.opening 0)), 23, root.rowCount, 4]),
   K30Schedule.packing level₁ (31, 0) 22,
   K30Schedule.packing level₂ (31, 10) 22,
   traceLevel trace₃ (31, 11) norm₃,
   traceLevel trace₄ (31, 11) norm₄,
   traceLevel trace₅ (31, 11) norm₅]

#eval K30Schedule.check (include_str "../../crates/protogalattice/artifacts/key30_fresh.aks")
  3 15 24 schedule expectedTower (AkitaSchedules.terminalNumbers (31, 11) terminal normTerminal)

end ProtogaLattice.Akita.W22

#audit_axioms ProtogaLattice.Akita.W22.rootSized
#audit_axioms ProtogaLattice.Akita.W22.packingFits
#audit_axioms ProtogaLattice.Akita.W22.tracesFit
#audit_axioms ProtogaLattice.Akita.W22.normsFit
#audit_axioms ProtogaLattice.Akita.W22.scheduleConditions
