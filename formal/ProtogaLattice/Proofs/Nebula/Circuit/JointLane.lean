import ProtogaLattice.Implementation.Nebula.Circuit.JointBlock

/-! # DR-041. ROM preservation and port counts in a joint lane -/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory

variable (p : Geometry) (prog : Program) (rom : Rom p)

theorem matches_preserved : Unified.Preserved p (Matches rom) :=
  fun run same i => (Unified.rom_unchanged run i.isLt).trans (same i)

theorem trace_width {s t : Fin prog.width → F} {m n : Machine}
    {trace : List (List (Option PortAccess))} (run : Unified.Run p (prog.step p) s m trace t n) :
    ∀ row ∈ trace, row.length = p.bOps := by
  induction run with
  | nil => simp
  | step app _ _ ih => exact List.forall_mem_cons.mpr ⟨app.1,ih⟩

end ProtogaLattice.Exec.Memory.Joint
