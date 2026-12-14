import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game
import ProtogaLattice.Proofs.Nebula.Circuit.JointLane
import ProtogaLattice.Proofs.Nebula.Memory.JointStatement

/-! # Joint application and memory traces from lane histories -/

namespace ProtogaLattice.Exec.IVC.Lane.JointHistory

open Circuit Protocols.IVC Protocols.Memory Memory.Joint

attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

def initialRom (p : Geometry) (m : Machine) (h : Unified.Bounded p m) : Rom p :=
  fun i => ⟨(m.memory i.val).value, h i.val (Nat.lt_add_right _ i.isLt)⟩

structure RunSpec (e : ℕ) where
  geometry : Geometry
  program : Memory.Joint.Program
  initial : Fin program.width → Fin Q
  memory : Machine
  bounded : Unified.Bounded geometry memory
  bounds : Unified.GeometryBounds geometry
  packing : geometry.FitsWord Q
  spans : List Span
  room : 4 + 4 < 2 ^ e
  fits : V1LaneFits room (Memory.Joint.block geometry program (initialRom geometry memory bounded)) spans
  sized : (Memory.Joint.block geometry program (initialRom geometry memory bounded)).FitsSpans spans

namespace RunSpec

variable {e : ℕ} (r : RunSpec e)

def rom := initialRom r.geometry r.memory r.bounded

def block := Memory.Joint.block r.geometry r.program r.rom

def app : AdaptiveFoldGame.Application := ⟨e, r.room, r.block, r.spans, r.fits⟩

structure Output where
  final : Fin r.program.width → Fin Q
  ram : Fin r.geometry.ramSize → Fin (2^32)

instance : Finite r.Output :=
  Finite.of_injective (fun o : r.Output => (o.final, o.ram)) (by
    rintro ⟨s, m⟩ ⟨t, n⟩ h
    exact congrArg₂ Output.mk (Prod.mk.inj h).1 (Prod.mk.inj h).2)

instance : Nonempty r.Output := ⟨⟨r.initial, fun _ => 0⟩⟩

def values (o : r.Output) : Fin r.geometry.cells → Fin (2^32) :=
  Fin.append r.rom o.ram

def statement (n : ℕ) (o : r.Output) : Unified.Statement r.program.width :=
  ⟨r.geometry, r.program.inputWidth, r.program.step r.geometry, n, r.initial, r.memory,
    r.bounded, o.final, fun i => (r.values o i).val, fun i => (r.values o i).isLt⟩

abbrev Witness := Fin (4 + r.block.k) → Fin Q

def project := Memory.Joint.read r.geometry r.program r.rom

def trace (ws : List r.Witness) := ws.map fun w => (r.project w).ports

abbrev Opening := (Fin r.program.width → Fin Q) × Unified.Image r.geometry

structure Report where
  left : r.Opening
  right : r.Opening

def Report.Valid {r : RunSpec e} (c : r.Report) : Prop :=
  (∀ i, c.left.2 i < 2^32) ∧ (∀ i, c.right.2 i < 2^32) ∧ c.left ≠ c.right ∧
    boundary r.geometry r.program.inputWidth c.left = boundary r.geometry r.program.inputWidth c.right

def scan (o : r.Output) : r.Opening → List r.Witness → Option r.Report
  | x, [] =>
    let y : r.Opening := (o.final, fun i => (r.values o i).val)
    if x = y then none else some ⟨x, y⟩
  | x, w :: ws =>
    let step := r.project w
    let y : r.Opening := (step.input, Unified.image r.geometry step.before)
    if x = y then scan o (step.output, Unified.image r.geometry step.after) ws
    else some ⟨x, y⟩

def report (o : r.Output) (ws : List r.Witness) : Option r.Report :=
  r.scan o (r.initial, Unified.image r.geometry r.memory) ws

def Collision (o : r.Output) (ws : List r.Witness) : Prop :=
  ∃ c, r.report o ws = some c ∧ c.Valid

theorem scan_sound (seed : List UInt8) (o : r.Output) (s : Fin r.program.width → Fin Q)
    (m : Machine) (ws : List r.Witness) (bounded : Unified.Bounded r.geometry m)
    (valid : (r.app.scheme seed).ValidRun
      (boundary r.geometry r.program.inputWidth (s, Unified.image r.geometry m)) ws)
    (last : ws.foldl (r.app.scheme seed).step
      (boundary r.geometry r.program.inputWidth (s, Unified.image r.geometry m)) =
      boundary r.geometry r.program.inputWidth (o.final, fun i => (r.values o i).val)) :
    (∃ t, Unified.Run r.geometry (r.program.step r.geometry) s m (r.trace ws) o.final t ∧
      Unified.image r.geometry t = fun i => (r.values o i).val) ∨
      ∃ c, r.scan o (s, Unified.image r.geometry m) ws = some c ∧ c.Valid := by
  induction ws generalizing s m with
  | nil =>
    rw [scan]
    split
    next same =>
      obtain ⟨rfl, eq⟩ := Prod.mk.inj same
      exact .inl ⟨m, .nil _ _, eq⟩
    next ne =>
      exact .inr ⟨_, rfl, fun i => bounded _ i.isLt, fun i => (r.values o i).isLt, ne, last⟩
  | cons w ws ih =>
    obtain ⟨ok, tail⟩ := valid
    have refined : Unified.RefinesStep (r.app.scheme seed)
        (boundary r.geometry r.program.inputWidth) r.project (ZMod Q) (r.program.step r.geometry) :=
      refines r.room seed r.geometry r.program r.rom r.spans r.bounds
    have covered := refined.holds _ _ ok
    have closes := refined.closes _ _ ok
    rw [scan]
    split
    next same =>
      obtain ⟨rfl, eq⟩ := Prod.mk.inj same
      obtain ⟨mid, access, values⟩ := Unified.covered_step_sound r.packing covered eq.symm
      have nextBound := (Unified.Run.step covered.application access (.nil _ _)).bounded bounded
      rw [← values] at closes
      erw [List.foldl_cons] at last
      erw [closes] at tail last
      erw [← values]
      rcases ih _ mid nextBound tail last with ⟨t, run, finish⟩ | report
      · exact .inl ⟨t, .step covered.application access run, finish⟩
      · exact .inr report
    next ne =>
      exact .inr ⟨_, rfl, fun i => bounded _ i.isLt,
        fun i => covered.toStepFacts.bounded _ i.isLt, ne, refined.opens _ _ ok⟩

theorem sound (seed : List UInt8) (n : ℕ) (o : r.Output) (ws : List r.Witness)
    (length : ws.length = n)
    (valid : (r.app.scheme seed).ValidRun (r.statement n o).start ws)
    (last : ws.foldl (r.app.scheme seed).step (r.statement n o).start = (r.statement n o).finish) :
    (r.statement n o).Executes (r.trace ws) ∨ r.Collision o ws := by
  exact (r.scan_sound seed o r.initial r.memory ws r.bounded valid last).imp_left
    (fun run => ⟨(List.length_map ..).trans length, run⟩)

theorem complete (seed : List UInt8) (n : ℕ) (o : r.Output)
    (trace : List (List (Option PortAccess))) (exec : (r.statement n o).Executes trace) :
    ∃ ws : List r.Witness, r.trace ws = trace ∧ ws.length = n ∧
      (r.app.scheme seed).ValidRun (r.statement n o).start ws ∧
      ws.foldl (r.app.scheme seed).step (r.statement n o).start = (r.statement n o).finish := by
  obtain ⟨length, m, run, values⟩ := exec
  obtain ⟨ws, valid, last, ports⟩ := Unified.run_complete (r.app.scheme seed)
    (boundary r.geometry r.program.inputWidth) r.project r.bounds.room
    (realizes r.room seed r.geometry r.program r.rom r.spans r.bounds r.packing)
    (matches_preserved r.geometry r.rom) r.bounded (fun _ => rfl)
    (trace_width r.geometry r.program run) run
  have len := congrArg List.length ports
  rw [List.length_map] at len
  refine ⟨ws, ports, len.trans length, valid, ?_⟩
  change Unified.image r.geometry m = _ at values
  rw [values] at last
  exact last

end RunSpec

end ProtogaLattice.Exec.IVC.Lane.JointHistory
