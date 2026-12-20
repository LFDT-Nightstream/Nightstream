import ProtogaLattice.Proofs.Nebula.Memory.SetupCheck
import ProtogaLattice.Implementation.Nebula.Circuit.MachineApp

/-!
# The first test geometry and its program

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/FirstPlan.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. `valid` is
`Geometry.FieldValid`, `secure` is the setup check at the 120-bit target with three copies over `F`
(`Geometry.Secure fieldModulus`), and `fits` puts its tuple words below `q`.

Owns the geometry of the first memory-application package (SuperNeo's SPEC.md section 7.1) and
its default program: ROM and RAM of four words each, two ports, segments of two steps with four scan
slots each, at most four segments, and 5-bit timestamps. The default ROM holds the machine program
`loadi 5; store 0; load 0; halt`, and the RAM starts at zero. This is a test geometry for the first
end-to-end run; a production plan selects its own. -/

namespace ProtogaLattice.Exec.Memory.FirstPlan

open ProtogaLattice.Protocols.Memory

/-- The ROM words `op + 4 · arg` of `Machine`: `loadi 5`, `store 0`, `load 0`,
`halt`. -/
def romImage : List ℕ := [23, 2, 1, 0]

/-- The geometry of the first package. -/
def geometry : Geometry where
  r := 2
  μ := 2
  wTs := 5
  bOps := 2
  bScan := 4
  n := 2
  sMax := 4

/-- The default program of the first package. -/
def plan : Plan := { geometry with rom := fun a => romImage.getD a 0, ram := fun _ => 0 }

/-- A second program of the geometry with distinct nonzero words in every
cell, for the Rust `D_init` check (`emitBoundedDepth --application-start nebula-v1-other`). -/
def otherPlan : Plan :=
  { geometry with
    rom := fun a => [4294967295, 2147483649, 305419896, 1].getD a 0
    ram := fun a => [2, 3735928559, 2147483647, 3405691582].getD a 0 }

theorem two : geometry.bOps = 2 := rfl

theorem valid : geometry.FieldValid where
  exactCover := by decide
  timestampRange := by decide
  fieldEncoding := by decide
  laneBits := by decide
  belowModulus := by decide
  positive := by decide

/-- The first test plan keeps rules 1 to 5, and its images are 32-bit words. -/
theorem plan_valid : plan.Valid where
  toValid := valid.toValid
  romWords := by decide
  ramWords := by decide

theorem secure : geometry.Secure fieldModulus := by
  unfold Geometry.Secure
  decide +kernel

theorem fits : geometry.FitsWord fieldModulus := by decide +kernel

/-- The machine as the geometry's application. -/
def app : PortApp geometry := Machine.portApp geometry two

end ProtogaLattice.Exec.Memory.FirstPlan
