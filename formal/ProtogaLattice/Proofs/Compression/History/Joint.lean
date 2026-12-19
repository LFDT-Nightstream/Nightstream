import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Loss
import ProtogaLattice.Proofs.Nebula.Memory.JointStatement

/-! # Registered joint statements for kind-15 proof files -/

namespace ProtogaLattice.Exec.IVC.Lane.JointHistory

open Circuit Protocols.IVC Protocols.Memory CompressedArgument CompressedVerifiedFile
  CompressedOneStepLoss CompressedFileHistory Compression.Game

attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable {e k a : ℕ} (K : Registry e k) (c : Fin k) (J : Unified.Statement a)
local notation "Y" => v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)
local notation "R" => v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ K.statements)
local notation "state" => Exec.Memory.Joint.boundary J.geometry J.aux
local notation "Q" => Params.v1Modulus
local notation "Witness" => Types.Witness (LaneIVC.types Y)

variable (project : (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)).types.Witness → Unified.Step (Fin a → Fin Q))

/-- The caller registers the joint application block, its statement and the compression layout. -/
structure RegistrationData : Prop where
  fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)
  packing : J.geometry.FitsWord Q
  steps : (K.statements c).steps = J.steps
  start : (K.statements c).z0 = J.start
  finish : (K.statements c).zn = J.finish
  wf : Compression.Verifier.WellFormed (K.setup.argParams ns)
  small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Q
  size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars

structure Registration : Prop extends RegistrationData K c J where
  refines : Unified.RefinesStep (LaneIVC.scheme Y) state project (ZMod Q) J.app

noncomputable def verify :=
  checked K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.key K.verifyOpening

/-- The certified extraction must replay from this file and these openings. -/
def Path (f : File K.statements) (W : Table) (result : Extraction (LaneIVC.types Y)) : Prop :=
  let claim := claimOf c (some (some (K.outcome f W)))
  let split := Pending.startSplit (LaneIVC.scheme Y) R (K.setup.extractOf c) claim
  ∃ responses, responses.length ≤ 63 ∧ Certified (LaneIVC.scheme Y) R claim split responses result

variable {K c J project}

theorem history (reg : Registration K c J project) {ws : List Witness}
    (valid : ws.length = (K.statements c).steps ∧
      (LaneIVC.scheme Y).ValidRun (K.statements c).z0 ws ∧
      ws.foldl (LaneIVC.scheme Y).step (K.statements c).z0 = (K.statements c).zn) :
    J.Executes (ws.map fun w => (project w).ports) ∨ J.Collision project ws := by
  rw [reg.steps, reg.start, reg.finish] at valid
  exact J.sound (LaneIVC.scheme Y) state (fun _ _ h => h) project ws reg.packing reg.refines
    valid.1 valid.2.1 valid.2.2

/-- One verifier and statement vector. The lanes may have different application widths,
    memory geometries, blocks, step counts and endpoints. -/
structure Frame (e k : ℕ) where
  registry : Registry e k
  width : Fin k → ℕ
  statement : ∀ c, Unified.Statement (width c)
  project : ∀ c, (v1Runs registry.h8 registry.seed registry.blocks registry.spans c).types.Witness →
    Unified.Step (Fin (width c) → Fin Q)

namespace Frame

variable (F : Frame e k)

def Registered : Prop := ∀ c, Registration F.registry c (F.statement c) (F.project c)

theorem accepted_steps {bs : List UInt8} {f : File F.registry.statements}
    (reg : F.Registered) (ok : verify F.registry bs = some f) (i : Fin k) :
    0 < (F.statement i).steps ∧ (F.statement i).steps ≤ 64 := by
  obtain ⟨decoded, _⟩ := Option.filter_eq_some_iff.mp ok
  have pre := read_pre _ F.registry.h8 F.registry.seed F.registry.blocks F.registry.spans _ _ _ _ decoded i
  rw [← (reg i).steps]
  exact ⟨pre.1, pre.2.1⟩

variable {Ω : Type} [Fintype Ω] (submit : Ω → List UInt8)
  (tables : Ω → File F.registry.statements → Table × Table)

/-- Each loss is measured on the submitted bytes and the same pair of tables. -/
noncomputable def risk (event : File F.registry.statements → Table → Table → Prop) : ℝ :=
  chance fun t => ∃ f, verify F.registry (submit t) = some f ∧ event f (tables t f).1 (tables t f).2

end Frame

end ProtogaLattice.Exec.IVC.Lane.JointHistory
