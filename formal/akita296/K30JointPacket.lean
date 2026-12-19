import K30JointDeployment

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint

open Exec Exec.IVC Exec.IVC.Lane Exec.Compress Exec.Compress.Lane
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (d : Deployment) {Msg : Type} (parse : Reader Msg) (s : Supply)
  (p : Prover d Msg) (t : Coins d Msg)

def Accepted : Prop :=
  (original d p t).state.Pre ∧
    (∀ c, ((original d p t).state.names c).stateLink) ∧
    (packet d parse s).Accepted s (stream d (original d p t)) t.1

noncomputable def recovered : Table := (packet d parse s).recover s (toPacket d p) t

noncomputable def W (c : Fin 3) : (d.lane c).types.RunningWitness :=
  Terminal.runningSlice d.plan (original d p t).state.names (recovered d parse s p t) c

noncomputable def w (c : Fin 3) : (d.lane c).types.FreshWitness :=
  Format.slice d.plan (original d p t).state.names (recovered d parse s p t) c

def Relations (c : Fin 3) : Prop :=
  let claim := (original d p t).state.names c
  let rel := (d.run c).app.relation d.seed
  claim.Pre ∧ rel.running (d.prior c) claim.running (W d parse s p t c) ∧
    rel.fresh claim.fresh (w d parse s p t c)

def Openings : Prop :=
  ((decoder d parse).format s).Issued d.plan s (toPacket d p) t (stream d (original d p t) 0)

def Success : Prop := Openings d parse s p t ∧ ∀ c, Relations d parse s p t c

def Miss : Prop := Accepted d parse s p t ∧ ¬ Success d parse s p t

def Skipped : Prop := (packet d parse s).Skipped s (toPacket d p) t

def MSIS : Prop := (packet d parse s).Hit s (toPacket d p) t

noncomputable def solve : Option (Mixed.Kernel s) :=
  ((packet d parse s).solve s (toPacket d p) t).map (Sigma.mk d.row)

theorem solve_iff : (solve d parse s p t).isSome ↔ MSIS d parse s p t := by
  rw [solve, Option.isSome_map]
  rfl

theorem restore (a : PublicState d) (U : Table)
    (linked : ∀ c, (a.names c).stateLink)
    (reduced : PrefixGame.clear d.plan.setup (deciderRuns d (signals d a)) U (fun _ _ => True)) :
    PrefixGame.clear d.plan.setup a.names U (fun _ => RunProof.stateLink) := by
  obtain ⟨f, st, clear⟩ := reduced
  refine ⟨f, st, ?_⟩
  intro c
  obtain ⟨pre, rest⟩ := clear c
  exact ⟨⟨pre.1, pre.2.1, linked c, pre.2.2.2⟩, rest⟩

theorem relations (linked : ∀ c, ((original d p t).state.names c).stateLink)
    (good : (packet d parse s).Good s (toPacket d p) t) (c : Fin 3) :
    Relations d parse s p t c := by
  unfold Packet.Good at good
  rw [packet_run] at good
  obtain ⟨_, _, clear⟩ := restore d (original d p t).state (recovered d parse s p t) linked good
  let a := (d.run c).app
  have split := CompressSetup.accepts_extract (S := d.plan.setup) (c := c)
    (v1LaneLayout a.room d.seed a.block a.spans)
    v1LaneGamma (v1LaneGamma_ge a.room d.seed a.block a.spans) 1 Params.v1.chainMSIS le_rfl clear
  exact ⟨(clear c).1, split.2.2⟩

theorem extract (accepted : Accepted d parse s p t) (clean : ¬ Skipped d parse s p t)
    (safe : ¬ MSIS d parse s p t) : Success d parse s p t := by
  have acc : (packet d parse s).Accepted s ((toPacket d p).run t.1) t.1 := by
    rw [packet_run]
    exact accepted.2.2
  have issued := ((decoder d parse).format s).issued d.plan s (toPacket d p) t acc clean safe
  rw [packet_run] at issued
  refine ⟨issued, relations d parse s p t accepted.2.1 ?_⟩
  cases got : (packet d parse s).output s (toPacket d p) t with
  | none => exact (clean ⟨acc, got⟩).elim
  | some out => exact ((packet d parse s).result s (toPacket d p) t out got).2.resolve_right safe

theorem classify (miss : Miss d parse s p t) : Skipped d parse s p t ∨ MSIS d parse s p t :=
  or_iff_not_imp_left.mpr fun clean => by
    by_contra safe
    exact miss.2 (extract d parse s p t miss.1 clean safe)

end
end ProtogaLattice.Akita.K30.Joint

#audit_axioms ProtogaLattice.Akita.K30.Joint.solve_iff
#audit_axioms ProtogaLattice.Akita.K30.Joint.restore
#audit_axioms ProtogaLattice.Akita.K30.Joint.relations
#audit_axioms ProtogaLattice.Akita.K30.Joint.extract
#audit_axioms ProtogaLattice.Akita.K30.Joint.classify
