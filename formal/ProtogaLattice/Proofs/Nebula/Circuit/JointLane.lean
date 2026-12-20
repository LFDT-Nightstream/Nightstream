import ProtogaLattice.Implementation.Nebula.Circuit.JointBlock
import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-!
# A joint application and memory block on one v1 lane

DR-038. The block realizes steps from memory matching its compiled ROM.
A valid witness run gives execution or a concrete boundary collision.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC

attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
  (p : Geometry) (prog : Program) (rom : Rom p) (spans : List Span)

namespace Presentation

variable {p prog rom} (P : Presentation p prog rom)

theorem refines (bounds : Unified.GeometryBounds p) :
    Unified.RefinesStep (v1LaneIVC h8 seed P.block spans).scheme
      (boundary p prog.inputWidth) P.read (ZMod Q) (prog.step p) where
  holds _ _ valid := (P.block_sound bounds valid).1
  opens _ _ valid := (P.block_sound bounds valid).2.1
  closes _ _ valid := (P.block_sound bounds valid).2.2

theorem realizes (complete : P.Complete) (bounds : Unified.GeometryBounds p) (fits : p.FitsWord Q) :
    Unified.RealizesStep (v1LaneIVC h8 seed P.block spans).scheme
      (boundary p prog.inputWidth) P.read (ZMod Q) (prog.step p) (Matches rom) :=
  fun _ valid same => P.block_complete complete bounds fits valid same

end Presentation

theorem refines (bounds : Unified.GeometryBounds p) :
    Unified.RefinesStep (v1LaneIVC h8 seed (block p prog rom) spans).scheme
      (boundary p prog.inputWidth) (read p prog rom) (ZMod Q) (prog.step p) :=
  (Presentation.reference p prog rom).refines h8 seed spans bounds

theorem realizes (bounds : Unified.GeometryBounds p) (fits : p.FitsWord Q) :
    Unified.RealizesStep (v1LaneIVC h8 seed (block p prog rom) spans).scheme
      (boundary p prog.inputWidth) (read p prog rom) (ZMod Q) (prog.step p) (Matches rom) :=
  (Presentation.reference p prog rom).realizes h8 seed spans
    (Presentation.reference_complete p prog rom) bounds fits

theorem matches_preserved : Unified.Preserved p (Matches rom) :=
  fun run same i => (Unified.rom_unchanged run i.isLt).trans (same i)

theorem trace_width {s t : Fin prog.width → F} {m n : Machine}
    {trace : List (List (Option PortAccess))} (run : Unified.Run p (prog.step p) s m trace t n) :
    ∀ row ∈ trace, row.length = p.bOps := by
  induction run with
  | nil => simp
  | step app _ _ ih => exact List.forall_mem_cons.mpr ⟨app.1,ih⟩

theorem complete (bounds : Unified.GeometryBounds p) (fits : p.FitsWord Q)
    (layout : V1LaneFits h8 (block p prog rom) spans) (sized : (block p prog rom).FitsSpans spans)
    {s t : Fin prog.width → F} {m n : Machine} {trace : List (List (Option PortAccess))}
    (initial : ∀ i < p.cells, (m.memory i).value < 2^32)
    (same : Matches rom m) (run : Unified.Run p (prog.step p) s m trace t n) (cap : trace.length ≤ 64) :
    let X := v1LaneIVC h8 seed (block p prog rom) spans
    let commit : (Fin prog.width → F) × Unified.Image p → X.types.State := boundary p prog.inputWidth
    ∃ ws : List X.types.Witness, ws.map (fun a => (read p prog rom a).ports) = trace ∧
      X.scheme.Accepts X.finalCheck ⟨trace.length, commit (s, Unified.image p m),
        commit (t, Unified.image p n),
        X.prove (v1LaneLayout h8 seed (block p prog rom) spans) (commit (s, Unified.image p m)) ws⟩ := by
  exact Unified.accepted_prefix _ _ _ (v1Lane_complete h8 seed (block p prog rom) spans layout sized).1
    bounds.room (realizes h8 seed p prog rom spans bounds fits) (matches_preserved p rom)
    initial same (trace_width p prog run) run cap

theorem sound (bounds : Unified.GeometryBounds p) (fits : p.FitsWord Q) :
    let X := v1LaneIVC h8 seed (block p prog rom) spans
    let commit : (Fin prog.width → F) × Unified.Image p → X.types.State := boundary p prog.inputWidth
    ∀ (s : Fin prog.width → F) (m : Machine) (ws : List X.types.Witness),
      X.scheme.ValidRun (commit (s, Unified.image p m)) ws →
      (∃ t n, Unified.Run p (prog.step p) s m (ws.map fun a => (read p prog rom a).ports) t n ∧
        ws.foldl X.scheme.step (commit (s, Unified.image p m)) = commit (t, Unified.image p n)) ∨
      Unified.LinkCollision commit (read p prog rom) (prog.step p) s m ws := by
  intro X commit s m ws run
  exact Unified.run_sound X.scheme commit (read p prog rom) fits (refines h8 seed p prog rom spans bounds) run

end ProtogaLattice.Exec.Memory.Joint
