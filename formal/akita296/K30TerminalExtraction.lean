import K30Terminal

set_option autoImplicit false
set_option maxRecDepth 512
set_option maxHeartbeats 450000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Terminal

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

open Exec.Compress Exec.Compress.Lane
open AdaptiveFoldGame (V1Lane)
open Bundle (project)

def runningSlice {e k : ℕ} {X : Fin k → V1Lane e} {r : K30Schedule.Registered}
    (m : Manifest X r) (runs : Runs (ℓ₀ := 6) X) (table : Table) (j : Fin k) :
    (X j).types.RunningWitness :=
  if h : 2 ≤ (runs j).steps then
    sliceWitnessC (q := Params.v1Modulus) (lv := 6) (ℓ₁ := 19) table
      ((m.setup.layout (stepsOf runs)).witness
        (claimIndex (stepsOf runs) (j, true) (mem_running h)))
  else 0

variable (d : Deployment) {Msg : Type} (parse : Parsing Msg) (s : Supply)
  (p : Prover d Msg) (t : Coins d Msg)

noncomputable def recovered (c : Fin 3) := (packet d parse s c).recover s (project p c t) (t c)

noncomputable def W (c : Fin 3) : ((d.program.lane c).lane 0).types.RunningWitness :=
  runningSlice ((d.program.admitted c).plan none)
    ((decoder d parse c).names (original d p t c 0)) (recovered d parse s p t c) (0 : Fin 1)

noncomputable def w (c : Fin 3) : ((d.program.lane c).lane 0).types.FreshWitness :=
  Format.slice ((d.program.admitted c).plan none)
    ((decoder d parse c).names (original d p t c 0)) (recovered d parse s p t c) (0 : Fin 1)

def Relations (c : Fin 3) : Prop :=
  let h := header d p t c
  let rel := ((d.program.lane c).app 0).relation d.seed
  (h.statement (d.prior c + 1)).Pre ∧
    rel.running (d.prior c) h.running (W d parse s p t c) ∧
    rel.fresh h.fresh (w d parse s p t c)

def Openings : Prop :=
  ∀ c, ((decoder d parse c).format s).Issued ((d.program.admitted c).plan none) s
    (project p c t) (t c) (original d p t c 0)

def Success : Prop := Openings d parse s p t ∧ ∀ c, Relations d parse s p t c

def Miss : Prop := Accepted d parse s p t ∧ ¬ Success d parse s p t

def Skipped : Prop := ∃ c, (packet d parse s c).Skipped s (project p c t) (t c)

def MSIS : Prop := ∃ c, (packet d parse s c).Hit s (project p c t) (t c)

noncomputable def solve : Option (Mixed.Kernel s) :=
  (List.finRange 3).findSome? fun c =>
    ((packet d parse s c).solve s (project p c t) (t c)).map
      fun hit => ⟨(d.program.admitted c).row none, hit⟩

theorem solve_iff : (solve d parse s p t).isSome ↔ MSIS d parse s p t := by
  simp only [solve, List.isSome_findSome?, List.any_eq_true, List.mem_finRange, true_and,
    Option.isSome_map, MSIS, Packet.Hit]

theorem original_packet (c : Fin 3) :
    (project p c t).run (t c).1 = original d p t c :=
  Bundle.run_project p c t

theorem relations (c : Fin 3) (good : (packet d parse s c).Good s (project p c t) (t c)) :
    Relations d parse s p t c := by
  unfold Packet.Good at good
  rw [original_packet] at good
  change PrefixGame.clear ((d.program.admitted c).plan none).setup
    ((decoder d parse c).names (original d p t c 0)) (recovered d parse s p t c)
    (fun _ => RunProof.stateLink) at good
  obtain ⟨fresh, st, clear⟩ := good
  let a := (d.program.lane c).app 0
  have split := CompressSetup.accepts_extract (S := ((d.program.admitted c).plan none).setup)
    (c := (0 : Fin 1)) (v1LaneLayout a.room d.seed a.block a.spans)
    v1LaneGamma (v1LaneGamma_ge a.room d.seed a.block a.spans) 1 Params.v1.chainMSIS le_rfl clear
  exact ⟨(clear (0 : Fin 1)).1, split.2.2⟩

theorem extract (accepted : Accepted d parse s p t) (clean : ¬ Skipped d parse s p t)
    (safe : ¬ MSIS d parse s p t) : Success d parse s p t := by
  have passed (c : Fin 3) : (packet d parse s c).Accepted s ((project p c t).run (t c).1) (t c).1 := by
    rw [original_packet]
    exact accepted.2 c
  constructor
  · intro c
    rw [← original_packet]
    exact ((decoder d parse c).format s).issued _ _ _ _ (passed c)
      (fun miss => clean ⟨c, miss⟩) (fun hit => safe ⟨c, hit⟩)
  · intro c
    apply relations
    cases got : (packet d parse s c).output s (project p c t) (t c) with
    | none => exact (clean ⟨c, passed c, got⟩).elim
    | some out =>
      exact ((packet d parse s c).result s _ _ out got).2.resolve_right fun hit => safe ⟨c, hit⟩

theorem classify (miss : Miss d parse s p t) : Skipped d parse s p t ∨ MSIS d parse s p t :=
  or_iff_not_imp_left.mpr fun clean => by
    by_contra safe
    exact miss.2 (extract d parse s p t miss.1 clean safe)

end
end ProtogaLattice.Akita.K30.Terminal

#audit_axioms ProtogaLattice.Akita.K30.Terminal.solve_iff
#audit_axioms ProtogaLattice.Akita.K30.Terminal.original_packet
#audit_axioms ProtogaLattice.Akita.K30.Terminal.relations
#audit_axioms ProtogaLattice.Akita.K30.Terminal.extract
#audit_axioms ProtogaLattice.Akita.K30.Terminal.classify
