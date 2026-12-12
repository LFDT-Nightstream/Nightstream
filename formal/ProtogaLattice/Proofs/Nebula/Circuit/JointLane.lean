import ProtogaLattice.Implementation.Nebula.Circuit.JointBlock
import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-!
# A joint application and memory block on one v1 lane

DR-038. The compiled block discharges both step obligations of the bounded run
theorems. A valid witness run gives execution or a concrete boundary collision.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC

attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
  (p : Geometry) (prog : Program) (spans : List Span)

theorem refines (bounds : Unified.GeometryBounds p) :
    Unified.RefinesStep (v1LaneIVC h8 seed (block p prog) spans).scheme
      (boundary p prog.inputWidth) (read p prog) (ZMod Q) (prog.step p) where
  holds _ _ valid := (block_sound (prog := prog) bounds valid).1
  opens _ _ valid := (block_sound (prog := prog) bounds valid).2.1
  closes _ _ valid := (block_sound (prog := prog) bounds valid).2.2

theorem realizes (bounds : Unified.GeometryBounds p) (fits : p.FitsWord Q) :
    Unified.RealizesStep (v1LaneIVC h8 seed (block p prog) spans).scheme
      (boundary p prog.inputWidth) (read p prog) (ZMod Q) (prog.step p) :=
  fun _ valid => block_complete (prog := prog) bounds fits valid

theorem trace_width {s t : Fin prog.width → F} {m n : Machine}
    {trace : List (List (Option PortAccess))} (run : Unified.Run p (prog.step p) s m trace t n) :
    ∀ row ∈ trace, row.length = p.bOps := by
  induction run with
  | nil => simp
  | step app _ _ ih => exact List.forall_mem_cons.mpr ⟨app.1,ih⟩

theorem complete (bounds : Unified.GeometryBounds p) (fits : p.FitsWord Q)
    (layout : V1LaneFits h8 (block p prog) spans) (sized : (block p prog).FitsSpans spans)
    {s t : Fin prog.width → F} {m n : Machine} {trace : List (List (Option PortAccess))}
    (initial : ∀ i < p.cells, (m.memory i).value < 2^32)
    (run : Unified.Run p (prog.step p) s m trace t n) (cap : trace.length ≤ 64) :
    let X := v1LaneIVC h8 seed (block p prog) spans
    let commit : (Fin prog.width → F) × Unified.Image p → X.types.State := boundary p prog.inputWidth
    ∃ ws : List X.types.Witness, ws.map (fun a => (read p prog a).ports) = trace ∧
      X.scheme.Accepts X.finalCheck ⟨trace.length, commit (s, Unified.image p m),
        commit (t, Unified.image p n),
        X.prove (v1LaneLayout h8 seed (block p prog) spans) (commit (s, Unified.image p m)) ws⟩ := by
  exact Unified.accepted_prefix _ _ _ (v1Lane_complete h8 seed (block p prog) spans layout sized).1
    bounds.room (realizes h8 seed p prog spans bounds fits) initial (trace_width p prog run) run cap

theorem sound (bounds : Unified.GeometryBounds p) (fits : p.FitsWord Q) :
    let X := v1LaneIVC h8 seed (block p prog) spans
    let commit : (Fin prog.width → F) × Unified.Image p → X.types.State := boundary p prog.inputWidth
    ∀ (s : Fin prog.width → F) (m : Machine) (ws : List X.types.Witness),
      X.scheme.ValidRun (commit (s, Unified.image p m)) ws →
      (∃ t n, Unified.Run p (prog.step p) s m (ws.map fun a => (read p prog a).ports) t n ∧
        ws.foldl X.scheme.step (commit (s, Unified.image p m)) = commit (t, Unified.image p n)) ∨
      Unified.LinkCollision commit (read p prog) (prog.step p) s m ws := by
  intro X commit s m ws run
  exact Unified.run_sound X.scheme commit (read p prog) fits (refines h8 seed p prog spans bounds) run

end ProtogaLattice.Exec.Memory.Joint
