import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Snapshot

/-!
# The fixed F′ operation sequence across accepted v1 setups
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Fresh

open CompilerModel Circuit
attribute [local instance] fact_nonSquare_v1

abbrev base (c : Configuration) := v1LaneBase c.h8 c.seed c.block c.spans
abbrev fixed := v1LaneBase (ℓz:=17) (by decide) [] ⟨0,[]⟩ []

def ops (c : Configuration) : List (Circuit.Op Params.v1Modulus) :=
  (laneFprimeOn (base c) c.h8 6 v1_hk).main.ops 3843

def fixedOps : List (Circuit.Op Params.v1Modulus) := (laneFprimeOn fixed (by decide) 6 v1_hk).main.ops 3843

attribute [local irreducible] Circuit.Program.ops laneFPrimeFC

set_option maxRecDepth 10000 in
theorem fixed_ops (u : Configuration) : ops u = fixedOps := by
  have large := v1_lane17_le ((v1LaneFits_iff_first u.h8 _ _).mp u.fits).2.1
  have link : linkedCCS (2^(6+19)) 4 [] (2^u.ℓz) =
      (linkedCCS (q:=Params.v1Modulus) (2^(6+19)) 4 [] (2^17)).padCols large := by
    simp only [linkedCCS,List.map_nil,List.append_nil,compile_eq]
    exact compileCells_padCols large (by decide) 4 _ fun r hr =>
      (linkRows_dependsBelow 4 r hr).mono (by decide)
  unfold ops base
  rw [laneFprimeOn_v1_seed]
  have run (c : FqCCS Params.v1Modulus (2^(6+19)) (2^u.ℓz) 4) (hc : c.w+c.w < 2^u.ℓz)
      (h : c=(linkedCCS (q:=Params.v1Modulus) (2^(6+19)) 4 [] (2^17)).padCols large) :
      (laneFPrimeFC ((v1LaneBase u.h8 [] ⟨0,[]⟩ []).withCCS [] c hc) fprime_hN 6 v1_hk
        (laneInputForms ((v1LaneBase u.h8 [] ⟨0,[]⟩ []).withCCS [] c hc))).main.ops 3843 = fixedOps := by
    subst c
    let small := linkedCCS (q:=Params.v1Modulus) (2^(6+19)) 4 [] (2^17)
    have eq := laneFPrimeFC_v1_padCols (by decide : 4+4<2^17) u.h8 [] ⟨0,[]⟩ [] small large (by decide) hc
    exact congrArg (fun fc : FormalCircuit Params.v1Modulus (LaneFOutput fixed) => fc.main.ops 3843) eq
  exact run _ u.h8 link

theorem end_column (c : Configuration) : laneFprimeEnd (base c) c.h8 6 v1_hk = 97626 := by
  have h := v1_laneFirstColumn c.h8 c.seed c.block c.spans
  change 9+laneFprimeEnd (base c) c.h8 6 v1_hk = 97635 at h
  omega

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Fresh
