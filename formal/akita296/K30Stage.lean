import K30TerminalGame
import K30Raw

set_option autoImplicit false
set_option maxRecDepth 1024
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.K30.Stage

open Exec
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

noncomputable section

variable (d : Deployment) (Msg Tape : Type)

abbrev Trace := List ((Fin 3 × Address (Terminal.Word d Msg) maxStages) ×
  Packet.Word (Fq2 Memory.fieldModulus 2))

abbrev App (c : Fin 3) := (d.program.lane c).app 0
abbrev Tool (c : Fin 3) := Supply → Tape → Trace d Msg → Raw.Project (App d c) d.seed
abbrev Plan := ∀ c, Fin (d.prior c) → Tool d Msg Tape c
abbrev Allowed := ∀ c, Tool d Msg Tape c → Prop

variable {Msg Tape} (p : Terminal.Prover d Msg) (t t' : Terminal.Coins d Msg)

noncomputable def trace : Trace d Msg :=
  (p.queries (Bundle.table t)).map fun x => (x, Bundle.table t x)

theorem trace_length {q : ℕ} (h : p.QueryBound q) : (trace d p t).length ≤ q := by
  rw [trace, List.length_map]
  exact h.queries_length_le _

theorem trace_eq (same : Bundle.table t = Bundle.table t') :
    trace d p t = trace d p t' := by
  unfold trace
  rw [same]

theorem original_eq (same : trace d p t = trace d p t') :
    Terminal.original d p t = Terminal.original d p t' := by
  apply Eq.symm
  apply OracleComp.run_congr
  intro x hx
  have mem : (x, Bundle.table t x) ∈ trace d p t := List.mem_map.mpr ⟨x, hx, rfl⟩
  rw [same] at mem
  obtain ⟨y, _, eq⟩ := List.mem_map.mp mem
  exact (congrArg Prod.snd eq).symm.trans (congrArg (Bundle.table t') (congrArg Prod.fst eq))

variable {d}

def Admitted (allow : Allowed d Msg Tape) (plan : Plan d Msg Tape) : Prop :=
  ∀ c k, allow c (plan c k)

def Deep (x y : Plan d Msg Tape) (c : Fin 3) (k : Fin (d.prior c)) : Prop :=
  ∀ j, k < j → x c j = y c j

abbrev PlanBy (d : Deployment) (Code : Fin 3 → Type) := ∀ c, Fin (d.prior c) → Code c

theorem assembleFor {ι : Type} (prior : ι → ℕ) (depth : ∀ c, prior c + 1 ≤ 64)
    (Code : ι → Type) (idle : ∀ c, Code c)
    (meets : (∀ c, Fin (prior c) → Code c) → ∀ c, Fin (prior c) → Code c → Prop)
    (causal : ∀ x y c k u, (∀ j, k < j → x c j = y c j) → (meets x c k u ↔ meets y c k u))
    (step : ∀ x c k, ∃ u, meets x c k u) :
    ∃ x, ∀ c k, meets x c k (x c k) := by
  have suffix (n : ℕ) (hn : n ≤ 64) :
      ∃ x, ∀ c k, n ≤ k.val → meets x c k (x c k) := by
    induction hn using Nat.decreasingInduction with
    | self =>
      refine ⟨fun c _ => idle c, fun c k hk => ?_⟩
      have := depth c
      omega
    | of_succ n _ ih =>
      obtain ⟨x, solved⟩ := ih
      choose u good using step x
      let y : (∀ c, Fin (prior c) → Code c) := fun c k => if k.val = n then u c k else x c k
      refine ⟨y, fun c k hk => ?_⟩
      have deep : ∀ j, k < j → x c j = y c j := by
        intro j hj
        exact (ite_eq_right (show j.val ≠ n by omega)).symm
      apply (causal x y c k _ deep).mp
      by_cases eq : k.val = n
      · simpa only [y, ite_eq_left eq] using good c k
      · simpa only [y, ite_eq_right eq] using solved c k (by omega)
  obtain ⟨x, solved⟩ := suffix 0 (Nat.zero_le _)
  exact ⟨x, fun c k => solved c k (Nat.zero_le _)⟩

theorem assembleBy (d : Deployment) (Code : Fin 3 → Type) (idle : ∀ c, Code c)
    (meets : PlanBy d Code → ∀ c, Fin (d.prior c) → Code c → Prop)
    (causal : ∀ x y c k u, (∀ j, k < j → x c j = y c j) → (meets x c k u ↔ meets y c k u))
    (step : ∀ x c k, ∃ u, meets x c k u) :
    ∃ x, ∀ c k, meets x c k (x c k) :=
  assembleFor d.prior d.depth Code idle meets causal step

theorem assemble (allow : Allowed d Msg Tape) (safe : ∀ c, ∃ u, allow c u)
    (meets : Plan d Msg Tape → ∀ c, Fin (d.prior c) → Tool d Msg Tape c → Prop)
    (causal : ∀ x y c k u, Deep x y c k → (meets x c k u ↔ meets y c k u))
    (step : ∀ x, Admitted allow x → ∀ c k, ∃ u, allow c u ∧ meets x c k u) :
    ∃ x, Admitted allow x ∧ ∀ c k, meets x c k (x c k) := by
  let Code := fun c => {u // allow c u}
  let plan : PlanBy d Code → Plan d Msg Tape := fun x c k => (x c k).val
  choose idle ok using safe
  suffices ∃ x : PlanBy d Code, ∀ c k, meets (plan x) c k (plan x c k) by
    obtain ⟨x, solved⟩ := this
    exact ⟨plan x, fun c k => (x c k).property, solved⟩
  refine assembleBy d Code (fun c => ⟨idle c, ok c⟩)
    (fun x c k u => meets (plan x) c k u.val) ?_ ?_
  · intro x y c k u deep
    exact causal _ _ c k _ fun j hj => congrArg Subtype.val (deep j hj)
  · intro x c k
    obtain ⟨u, hu, good⟩ := step (plan x) (fun i j => (x i j).property) c k
    exact ⟨⟨u, hu⟩, good⟩

end
end ProtogaLattice.Akita.K30.Stage

#audit_axioms ProtogaLattice.Akita.K30.Stage.Trace
#audit_axioms ProtogaLattice.Akita.K30.Stage.App
#audit_axioms ProtogaLattice.Akita.K30.Stage.Tool
#audit_axioms ProtogaLattice.Akita.K30.Stage.Plan
#audit_axioms ProtogaLattice.Akita.K30.Stage.Allowed
#audit_axioms ProtogaLattice.Akita.K30.Stage.trace
#audit_axioms ProtogaLattice.Akita.K30.Stage.trace_length
#audit_axioms ProtogaLattice.Akita.K30.Stage.trace_eq
#audit_axioms ProtogaLattice.Akita.K30.Stage.original_eq
#audit_axioms ProtogaLattice.Akita.K30.Stage.Admitted
#audit_axioms ProtogaLattice.Akita.K30.Stage.Deep
#audit_axioms ProtogaLattice.Akita.K30.Stage.PlanBy
#audit_axioms ProtogaLattice.Akita.K30.Stage.assembleFor
#audit_axioms ProtogaLattice.Akita.K30.Stage.assembleBy
#audit_axioms ProtogaLattice.Akita.K30.Stage.assemble
