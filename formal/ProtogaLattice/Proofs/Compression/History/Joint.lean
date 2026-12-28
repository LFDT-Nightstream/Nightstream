import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Loss
import ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane

/-! # Registered joint statements for kind-15 proof files -/

namespace ProtogaLattice.Exec.IVC.Lane.JointHistory

open Circuit Protocols.IVC Protocols.Memory CompressedArgument CompressedVerifiedFile
  CompressedOneStepLoss CompressedFileHistory Compression.Game Memory.Joint

attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

local notation "Q" => Params.v1Modulus

structure Instance where
  geometry : Geometry
  program : Memory.Joint.Program
  rom : Rom geometry
  executions : List (Ordered.Execution program)
  ready : ∀ x ∈ executions, Ordered.Ready program rom x

namespace Instance

variable (j : Instance)

def steps := (j.executions.map Ordered.Execution.steps).sum
def finish := Ordered.history j.program j.rom j.executions 0
def publicInputs : CompressedPrefix.Statement := ⟨j.steps, 0, j.finish⟩
def circuit := Ordered.block j.program j.rom
abbrev Witness := Ordered.Witness j.program j.rom

def Executes (traces : List Ordered.Trace) : Prop :=
  List.Forall₂ (Ordered.Executes (p := j.geometry) j.program) j.executions traces

def Recovered (ws : List j.Witness) : Prop :=
  ∃ parts : List (List j.Witness), parts.flatten = ws ∧
    j.Executes (parts.map (List.map (Ordered.ports j.program j.rom)))

private def boundaryCollision (x : Ordered.Execution j.program) (part : List j.Witness) : Prop :=
  Committed.Collision j.program j.rom (Committed.read j.program j.rom) x.state x.memory
    (part.map (Ordered.unpack j.program j.rom)) x.terminal x.ram

def Collision (ws : List j.Witness) : Prop :=
  Ordered.LinkCollision (Ordered.Message j.program j.rom j.executions ws) ∨
  ∃ parts : List (List j.Witness), parts.flatten = ws ∧
    List.Forall₂ (Ordered.Result j.program j.rom) j.executions parts ∧
    ∃ x part, (x, part) ∈ j.executions.zip parts ∧ j.boundaryCollision x part

private theorem resolve {xs : List (Ordered.Execution j.program)} {parts : List (List j.Witness)}
    (runs : List.Forall₂ (Ordered.Result j.program j.rom) xs parts) :
    List.Forall₂ (Ordered.Executes (p := j.geometry) j.program) xs
      (parts.map (List.map (Ordered.ports j.program j.rom))) ∨
    ∃ x part, (x, part) ∈ xs.zip parts ∧ j.boundaryCollision x part := by
  induction runs with
  | nil => exact .inl .nil
  | @cons x part xs parts first _ ih =>
    rcases first.2 with head | collision
    · rcases ih with tail | ⟨y, p, mem, hit⟩
      · exact .inl (.cons head tail)
      · exact .inr ⟨y, p, List.mem_cons_of_mem _ mem, hit⟩
    · exact .inr ⟨x, part, List.mem_cons_self, collision⟩

def project {B : Block Q 4} (eq : B = j.circuit) (w : Fin (4 + B.k) → Memory.F) :
    Fin (4 + j.circuit.k) → Memory.F := eq ▸ w

theorem sound {e : ℕ} (h8 : 4 + 4 < 2 ^ e) (seed : List UInt8)
    {B : Block Q 4} (eq : B = j.circuit) (spans : List Span)
    (bounds : Unified.GeometryBounds j.geometry) (packing : j.geometry.FitsWord Q) :
    let X := v1LaneIVC h8 seed B spans
    ∀ ws : List X.types.Witness, ws.length = j.steps → X.scheme.ValidRun 0 ws →
      ws.foldl X.scheme.step 0 = j.finish →
      j.Recovered (ws.map (j.project eq)) ∨ j.Collision (ws.map (j.project eq)) := by
  subst B
  intro X ws count valid last
  have same : ws.map (j.project rfl) = ws := List.map_id _
  erw [same]
  rcases Ordered.sound h8 seed j.program j.rom spans bounds packing j.ready ws valid count last with
    ⟨parts, eq, runs⟩ | collision
  · rcases j.resolve runs with exec | hit
    · exact .inl ⟨parts, eq, exec⟩
    · exact .inr (.inr ⟨parts, eq, runs, hit⟩)
  · exact .inr (.inl collision)

end Instance

variable {e k : ℕ} (K : Registry e k) (c : Fin k) (J : Instance)
local notation "Y" => v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)
local notation "R" => v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ K.statements)
local notation "Witness" => Types.Witness (LaneIVC.types Y)

structure Registration : Prop where
  fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)
  spans : (K.blocks c).FitsSpans (K.spans c)
  bounds : Unified.GeometryBounds J.geometry
  packing : J.geometry.FitsWord Q
  steps : (K.statements c).steps = J.steps
  start : (K.statements c).z0 = 0
  finish : (K.statements c).zn = J.finish
  wf : Compression.Verifier.WellFormed (K.setup.argParams ns)
  small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Q
  size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars

noncomputable def verify :=
  checked K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.key K.verifyOpening

/-- The certified extraction must replay from this file and these openings. -/
def Path (f : File K.statements) (W : Table) (result : Extraction (LaneIVC.types Y)) : Prop :=
  let claim := claimOf c (some (some (K.outcome f W)))
  let split := Pending.startSplit (LaneIVC.scheme Y) R (K.setup.extractOf c) claim
  ∃ responses, responses.length ≤ 63 ∧ Certified (LaneIVC.scheme Y) R claim split responses result

variable {K c J}

theorem history (compiled : K.blocks c = J.circuit) (reg : Registration K c J) {ws : List Witness}
    (valid : ws.length = (K.statements c).steps ∧
      (LaneIVC.scheme Y).ValidRun (K.statements c).z0 ws ∧
      ws.foldl (LaneIVC.scheme Y).step (K.statements c).z0 = (K.statements c).zn) :
    J.Recovered (ws.map (J.project compiled)) ∨ J.Collision (ws.map (J.project compiled)) := by
  rw [reg.steps, reg.start, reg.finish] at valid
  exact J.sound K.h8 K.seed compiled (K.spans c) reg.bounds reg.packing ws
    valid.1 valid.2.1 valid.2.2

structure Frame (e k : ℕ) where
  registry : Registry e k
  statement : Fin k → Instance
  compiled : ∀ c, registry.blocks c = (statement c).circuit

namespace Frame

variable (F : Frame e k)

def Registered : Prop := ∀ c, Registration F.registry c (F.statement c)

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
