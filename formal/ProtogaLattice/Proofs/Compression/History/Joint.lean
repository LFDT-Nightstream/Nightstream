import ProtogaLattice.Proofs.Compression.Files.History
import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Loss
import ProtogaLattice.Proofs.Nebula.Memory.JointStatement

namespace ProtogaLattice.Exec.IVC.Lane.JointHistory

open Circuit Protocols.IVC Protocols.Memory CompressedArgument CompressedVerifiedFile
  CompressedOneStepLoss AdaptiveFoldGame CompressedFileHistory Compression.Game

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
structure Registration : Prop where
  fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)
  spans : (K.blocks c).FitsSpans (K.spans c)
  packing : J.geometry.FitsWord Q
  refines : Unified.RefinesStep (LaneIVC.scheme Y) state project (ZMod Q) J.app
  steps : (K.statements c).steps = J.steps
  start : (K.statements c).z0 = J.start
  finish : (K.statements c).zn = J.finish
  wf : Compression.Verifier.WellFormed (K.setup.argParams ns)
  small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Q
  size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars

/-- DR-018. Only accepted singleton claims strictly below the split need to fit the machine. -/
structure FoldBudget (stage : StageWire (LaneIVC.types Y)) (foldCost extractCost : MachineProfile)
    (ε : ℝ) : Prop where
  a1 : Assumption1 (LaneIVC.scheme Y) R (foldAdmitted foldCost stage)
    (extractorEfficient extractCost stage) ε
  loss : ε < 1
  space : ∀ f : FoldClaim (LaneIVC.types Y), f.folds < min ((K.statements c).steps - 1) 63 →
    f.Accepted (LaneIVC.scheme Y) R → (stage.fold.encode (some f)).length + 14 ≤ foldCost.control
  time : ∀ n, n + 2 ≤ foldCost.time.eval n

noncomputable def verify :=
  checked K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.key K.verifyOpening

/-- The certified extraction must replay from this file and these openings. -/
def Path (f : File K.statements) (W : Table) (result : Extraction (LaneIVC.types Y)) : Prop :=
  let claim := claimOf c (some (some (K.outcome f W)))
  let split := Pending.startSplit (LaneIVC.scheme Y) R (K.setup.extractOf c) claim
  ∃ responses, responses.length ≤ 63 ∧ Certified (LaneIVC.scheme Y) R claim split responses result

def Recovery (f : File K.statements) (W : Table) : Prop :=
  ∃ ws : List Witness, Path K c f W (.history ws) ∧ J.Executes (ws.map fun w => (project w).ports)

def FoldEvidence (f : File K.statements) (W : Table) : Prop :=
  (∃ x y, Path K c f W (.collision x y) ∧ x ≠ y ∧ (LaneIVC.scheme Y).hash x = (LaneIVC.scheme Y).hash y ∧
    x.iteration < Q ∧ y.iteration < Q) ∨
  ∃ b, Path K c f W (.broken b) ∧ (R).breaks b

def BoundaryEvidence (f : File K.statements) (W : Table) : Prop :=
  ∃ ws : List Witness, Path K c f W (.history ws) ∧ J.Collision project ws

variable {K c J project}
  {stage : StageWire (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)).types} {foldCost extractCost : MachineProfile} {ε : ℝ}

theorem history (reg : Registration K c J project)
    {f : File K.statements} {W : Table} {ws : List Witness}
    (path : Path K c f W (.history ws)) :
    J.Executes (ws.map fun w => (project w).ports) ∨ J.Collision project ws := by
  obtain ⟨_, _, cert⟩ := path
  have valid : ws.length = (K.statements c).steps ∧
      (LaneIVC.scheme Y).ValidRun (K.statements c).z0 ws ∧
      ws.foldl (LaneIVC.scheme Y).step (K.statements c).z0 = (K.statements c).zn := cert.terminal
  rw [reg.steps, reg.start, reg.finish] at valid
  exact J.sound (LaneIVC.scheme Y) state (fun _ _ h => h) project ws reg.packing reg.refines
    valid.1 valid.2.1 valid.2.2

theorem extract (reg : Registration K c J project)
    (budget : FoldBudget K c stage foldCost extractCost ε)
    {bs : List UInt8} {f : File K.statements} (ok : verify K bs = some f)
    (W V : Table) (opens : K.OpeningsAgree f W V) (outside : K.ReplayOutside f W V) :
    0 < J.steps ∧ J.steps ≤ 64 ∧
      (Recovery K c J project f W ∨ FoldEvidence K c f W ∨ BoundaryEvidence K c J project f W) := by
  let o := K.outcome f W
  have clear : K.setup.Clear o :=
    witnesses K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.two K.key K.verifyOpening
      bs f ok reg.wf reg.small reg.size W V (fun _ => opens) outside
  have positive : 0 < (K.statements c).steps := (clear c).1.1
  have cap : (K.statements c).steps ≤ 64 := (clear c).1.2.1
  have eqSteps : (o.1 c).steps = (K.statements c).steps := rfl
  refine ⟨reg.steps ▸ positive, reg.steps ▸ cap, ?_⟩
  obtain ⟨responses, result, cert⟩ := from_clear K.h8 K.seed K.blocks K.spans K.setup c reg.fits
    reg.spans o clear stage foldCost extractCost budget.a1 budget.loss
    (fun fold lt accepted => budget.space fold (by omega) accepted) budget.time
  have len : responses.length ≤ (o.1 c).steps - 1 := cert.length
  have path : Path K c f W result := ⟨responses, by omega, cert⟩
  cases result with
  | history ws =>
    rcases history reg path with execution | collision
    · exact .inl ⟨ws, path, execution⟩
    · exact .inr (.inr ⟨ws, path, collision⟩)
  | collision x y =>
    exact .inr (.inl (.inl ⟨x, y, path, cert.terminal.1, cert.terminal.2, cert.counters⟩))
  | broken b => exact .inr (.inl (.inr ⟨b, path, cert.terminal⟩))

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

def Admitted : Prop := ∀ c, ∃ stage foldCost extractCost ε,
  FoldBudget F.registry c stage foldCost extractCost ε

def Recovered (f : File F.registry.statements) (W : Table) : Prop :=
  ∀ c, Recovery F.registry c (F.statement c) (F.project c) f W

def FoldBreak (f : File F.registry.statements) (W : Table) : Prop :=
  ∃ c, FoldEvidence F.registry c f W

def BoundaryCollision (f : File F.registry.statements) (W : Table) : Prop :=
  ∃ c, BoundaryEvidence F.registry c (F.statement c) (F.project c) f W

variable {F}

theorem recover (reg : F.Registered) (admitted : F.Admitted)
    {bs : List UInt8} {f : File F.registry.statements} (ok : verify F.registry bs = some f)
    (W V : Table) :
    F.Recovered f W ∨ ¬ F.registry.OpeningsAgree f W V ∨ ¬ F.registry.ReplayOutside f W V ∨
      F.FoldBreak f W ∨ F.BoundaryCollision f W := by
  by_cases opens : F.registry.OpeningsAgree f W V
  · by_cases outside : F.registry.ReplayOutside f W V
    · by_cases recovered : F.Recovered f W
      · exact .inl recovered
      · obtain ⟨c, miss⟩ := not_forall.mp recovered
        obtain ⟨stage, foldCost, extractCost, ε, budget⟩ := admitted c
        rcases (extract (reg c) budget ok W V opens outside).2.2 with success | fold | collision
        · exact (miss success).elim
        · exact .inr (.inr (.inr (.inl ⟨c, fold⟩)))
        · exact .inr (.inr (.inr (.inr ⟨c, collision⟩)))
    · exact .inr (.inr (.inl outside))
  · exact .inr (.inl opens)

variable {Ω : Type} [Fintype Ω] (F : Frame e k) (submit : Ω → List UInt8)
  (tables : Ω → File F.registry.statements → Table × Table)

/-- Each loss is measured on the submitted bytes and the same pair of tables. -/
noncomputable def risk (event : File F.registry.statements → Table → Table → Prop) : ℝ :=
  chance fun t => ∃ f, verify F.registry (submit t) = some f ∧ event f (tables t f).1 (tables t f).2

theorem chance_le_four (p a b c d : Ω → Prop)
    (covers : ∀ t, p t → a t ∨ b t ∨ c t ∨ d t) :
    chance p ≤ chance a + chance b + chance c + chance d := by
  classical
  unfold chance
  rw [← Finset.expect_add_distrib, ← Finset.expect_add_distrib, ← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro t _
  have cover := covers t
  split_ifs <;> norm_num
  tauto

theorem bound (reg : F.Registered) (admitted : F.Admitted) :
    F.risk submit tables (fun f W _ => ¬ F.Recovered f W) ≤
      F.risk submit tables (fun f W V => ¬ F.registry.OpeningsAgree f W V) +
      F.risk submit tables (fun f W V => ¬ F.registry.ReplayOutside f W V) +
      F.risk submit tables (fun f W _ => F.FoldBreak f W) +
      F.risk submit tables (fun f W _ => F.BoundaryCollision f W) := by
  apply chance_le_four
  rintro t ⟨f, ok, miss⟩
  rcases recover reg admitted ok (tables t f).1 (tables t f).2 with success | opens | replay | fold | collision
  · exact (miss success).elim
  · exact .inl ⟨f, ok, opens⟩
  · exact .inr (.inl ⟨f, ok, replay⟩)
  · exact .inr (.inr (.inl ⟨f, ok, fold⟩))
  · exact .inr (.inr (.inr ⟨f, ok, collision⟩))

end Frame

end ProtogaLattice.Exec.IVC.Lane.JointHistory
