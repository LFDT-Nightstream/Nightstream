import W22History

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 450000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Application

open NightstreamFPrime.Spec.Compression.Akita (Table)
open Exec Exec.IVC.AdaptiveFoldGame Exec.IVC.Lane.JointHistory
open Protocols.Memory

variable (r : Early.Registered) (W : Table)

abbrev Report := Σ c, K30.Joint.Walk.Collision (run r c)

def Wins (x : Report r) := x.2.Wins

noncomputable local instance : DecidablePred (Wins r) := by
  rintro ⟨c, pair | boundary⟩
  · change Decidable (pair.AtDomainWidth ∧ pair.Wins)
    unfold SpongePair.AtDomainWidth SpongePair.Wins
    infer_instance
  · change Decidable boundary.Valid
    unfold RunSpec.Report.Valid
    infer_instance

noncomputable def hashReport : Option (Report r) :=
  ((List.finRange r.k).filterMap fun c => (report r W c).map (Sigma.mk c)).find?
    fun x => decide (Wins r x)

def Collision : Prop := ∃ x, hashReport r W = some x ∧ x.2.Wins

theorem hashReport_spec {x : Report r} (found : hashReport r W = some x) :
    report r W x.1 = some x.2 ∧ x.2.Wins := by
  unfold hashReport at found
  have win : Wins r x := of_decide_eq_true (List.find?_some (p := fun v => decide (Wins r v)) found)
  refine ⟨?_, win⟩
  obtain ⟨_, _, eq⟩ := List.mem_filterMap.mp (List.mem_of_find?_eq_some found)
  obtain ⟨_, hit, rfl⟩ := Option.map_eq_some_iff.mp eq
  exact hit

theorem collision_iff : Collision r W ↔ ∃ c p, report r W c = some p ∧ p.Wins := by
  constructor
  · rintro ⟨x, found, win⟩
    exact ⟨x.1, x.2, (hashReport_spec r W found).1, win⟩
  · rintro ⟨c, p, hit, win⟩
    have found : (hashReport r W).isSome := by
      rw [hashReport, List.find?_isSome]
      refine ⟨⟨c, p⟩, List.mem_filterMap.mpr ⟨c, List.mem_finRange c, ?_⟩, decide_eq_true win⟩
      rw [hit]
      rfl
    obtain ⟨x, eq⟩ := Option.isSome_iff_exists.mp found
    exact ⟨x, eq, (hashReport_spec r W eq).2⟩

theorem classify (fixed : FixedROM r) (clear : Early.ClearedRows (Early.describe r) W) :
    Recovered r W ∨ Collision r W := by
  apply or_iff_not_imp_right.mpr
  intro noHit c
  exact (classify_lane r W fixed clear c).resolve_right fun hit =>
    noHit ((collision_iff r W).mpr ⟨c, hit⟩)

variable {r W}

theorem Recovered.three (ran : Recovered r W) (shape : Early.Shape (Early.describe r)) (i : Fin 3) :
    let c := Fin.cast shape.arity.symm i
    (history r W c).length = 1 ∧ (r.batch.jobs c).statement.Executes (trace r W c) :=
  ran _

theorem Recovered.witness (ran : Recovered r W) (c : Fin r.k) :
    ∃ w, evidence r W c = .inl w ∧ history r W c = [w] ∧
      (r.batch.jobs c).statement.Executes [((run r c).project w).ports] := by
  obtain ⟨length, executed⟩ := ran c
  unfold trace at executed
  unfold history at length executed ⊢
  cases eq : evidence r W c with
  | inl w =>
    rw [eq] at executed
    exact ⟨w, rfl, rfl, executed⟩
  | inr pair =>
    rw [eq] at length
    cases length

theorem Recovered.ram (ran : Recovered r W) (c : Fin r.k) :
    let j := r.batch.jobs c
    ∃ last, Unified.Run j.geometry (j.program.step j.geometry) j.initial j.memory (trace r W c)
        j.final last ∧
      ∀ i : Fin j.geometry.ramSize,
        (last.memory (j.geometry.romSize + i.val)).value =
          j.values (Fin.natAdd j.geometry.romSize i) := by
  obtain ⟨_, last, steps, values⟩ := (ran c).2
  exact ⟨last, steps, fun i => congrFun values (Fin.natAdd _ i)⟩

end ProtogaLattice.Akita.W22.Application

#audit_axioms ProtogaLattice.Akita.W22.Application.Report
#audit_axioms ProtogaLattice.Akita.W22.Application.Wins
#audit_axioms ProtogaLattice.Akita.W22.Application.hashReport
#audit_axioms ProtogaLattice.Akita.W22.Application.Collision
#audit_axioms ProtogaLattice.Akita.W22.Application.hashReport_spec
#audit_axioms ProtogaLattice.Akita.W22.Application.collision_iff
#audit_axioms ProtogaLattice.Akita.W22.Application.classify
#audit_axioms ProtogaLattice.Akita.W22.Application.Recovered.three
#audit_axioms ProtogaLattice.Akita.W22.Application.Recovered.witness
#audit_axioms ProtogaLattice.Akita.W22.Application.Recovered.ram
