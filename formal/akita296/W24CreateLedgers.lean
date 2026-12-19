import W24CreateEntry
import W24MediumEntry
import ProtogaLattice.Spec.Parameters.Memory

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

open Exec.Memory (F fieldModulus)
open Exec.IVC.PieceWire (Start)
open Protocols.Memory (Geometry)

def create : Create where
  script := ![232969942, 1867966912, 3115024662, 1688922761,
    1618571645, 1709835087, 3173660886, 4025008839]
  arguments := fun _ => 0
  storage := ![9834599271461472555, 11864532622794892760, 6962507657913954120, 2623935863228592085]
  methods := [
    ![1557739727, 2635951004, 1304438097, 4115506497, 1290741623, 374423547, 738067110, 324800805],
    ![4281551606, 293716872, 2995166582, 4150825319, 2815077325, 3138175689, 973777489, 394750544]]

def contract : Fin 32 → UInt8 :=
  (#v[45, 177, 225, 63, 69, 223, 29, 177, 107, 224, 31, 83, 198, 190, 32, 218,
    47, 225, 66, 203, 40, 69, 57, 150, 19, 240, 75, 96, 115, 97, 166, 156] : Vector UInt8 32).get

def smallProgram : Fin 4 → UInt64 :=
  ![10790900446047506127, 12355204981384624509, 15169313720526496775, 7498621538293050330]

def mediumProgram : Fin 4 → UInt64 :=
  ![3450659881796079633, 1911399133127780618, 10339737861457262849, 17521508216330842079]

private def coordinator : List F :=
  [0, 0, 0, 0, 125, 0, 0, 0, 0, 0, 0, 1, 65536, 0, 0, 0, 0, 0, 0, 0,
    30, 30, 0, 0, 0, 0, 2, 53] ++ List.replicate 19 0

private def utxo : List F :=
  [0, 0, 0, 0, 12, 4, 4, 0, 0, 0, 0, 1, 65536, 0, 0, 0, 0, 0, 0, 0,
    23, 23, 0, 0, 0, 0, 3, 29] ++ List.replicate 19 0

private def initialCarry (n : ℕ) (digest : Root) (i : Fin 42) : F :=
  if i.val < 6 then if i.val = 1 then Fin.ofNat fieldModulus n else 0
  else if i.val < 18 then 1
  else digest ⟨(i.val - 18) % 4, Nat.mod_lt _ (by decide)⟩

private def interleaving : Start Root fieldModulus where
  key := ![9741000744144529165, 4834111953581743029, 10354578173827644211, 5314952502389834490]
  initial := [0, 0, 0, 0, 0, 1, 0, 1] ++ List.replicate 22 0 ++ [1, 0]
  initialCarry := initialCarry Params.interleaving.n
    ![4186490371297090006, 6969606483049529352, 8212707112972228557, 15722500370263608922]
  width := 32
  blockSteps := Params.interleaving.n
  segmentSteps := Params.interleaving.n
  maxSegments := Params.interleaving.sMax

private def ledger (program : Fin 4 → UInt64) (profile : UInt8) (g : Geometry)
    (key digest : Root) : Ledger :=
  let wasm := fun initial => (⟨key, initial, initialCarry g.n digest, 47, 1, g.n, g.sMax⟩ :
    Start Root fieldModulus)
  { tx := create
    contract := contract
    headers := ![⟨2, program, 30, profile⟩, ⟨1, program, 23, profile⟩]
    methods := create.script :: create.methods
    start := ![wasm coordinator, wasm utxo, interleaving] }

def small : Ledger :=
  ledger smallProgram 1 Params.WasmSize.small.geometry
    ![16511563567826742019, 1100859452448115126, 6556377466517983966, 6728369512608584962]
    ![12925593853775880293, 7259783992253650196, 6611232890455880657, 17696974480908584777]

def medium : Ledger :=
  ledger mediumProgram 2 Params.WasmSize.medium.geometry
    ![18228783681070212513, 1069510129823601104, 9911091411460633209, 5304637311159028454]
    ![2659717378958642518, 10422727005513264965, 6037473982809884964, 17060155906967985666]

theorem small_ready : Ready small := by unfold Ready; decide +kernel
theorem medium_ready : Medium.Ready medium := by unfold Medium.Ready; decide +kernel

theorem small_methods : small.methods = small.tx.script :: small.tx.methods := rfl
theorem medium_methods : medium.methods = medium.tx.script :: medium.tx.methods := rfl

theorem same_create : small.tx = medium.tx ∧ small.contract = medium.contract ∧
    small.methods = medium.methods ∧ (∀ i, (small.start i).initial = (medium.start i).initial) ∧
    small.start 2 = medium.start 2 :=
  ⟨rfl, rfl, rfl, by intro i; fin_cases i <;> rfl, rfl⟩

theorem small_headers : small.headers 0 = ⟨2, smallProgram, 30, 1⟩ ∧
    small.headers 1 = ⟨1, smallProgram, 23, 1⟩ := ⟨rfl, rfl⟩

theorem medium_headers : medium.headers 0 = ⟨2, mediumProgram, 30, 2⟩ ∧
    medium.headers 1 = ⟨1, mediumProgram, 23, 2⟩ := ⟨rfl, rfl⟩

def GeometryMatches (l : Ledger) (size : Params.WasmSize) : Prop :=
  ∀ i, let r := l.start i
       let g := if i = 2 then Params.interleaving else size.geometry
       r.width = (if i = 2 then 32 else 47) ∧ r.blockSteps = (if i = 2 then g.n else 1) ∧
         r.segmentSteps = g.n ∧ r.maxSegments = g.sMax

theorem small_geometry : GeometryMatches small .small := by unfold GeometryMatches; decide +kernel
theorem medium_geometry : GeometryMatches medium .medium := by unfold GeometryMatches; decide +kernel

theorem small_positive : ∀ i, 0 < (small.start i).segmentSteps := by decide +kernel
theorem medium_positive : ∀ i, 0 < (medium.start i).segmentSteps := by decide +kernel

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.small_ready
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.medium_ready
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.small_methods
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.medium_methods
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.same_create
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.small_headers
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.medium_headers
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.small_geometry
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.medium_geometry
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.small_positive
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.medium_positive

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed
