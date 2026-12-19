import W24MediumSegments
import W24MemoryTarget

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 480000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open Exec.Memory
open Starstream (Packet)
open Protocols.Memory (Plan RoundBad)
open Fin.CommRing
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

def measuredGeometry (c : Fin 3) : Protocols.Memory.Geometry :=
  if c = 2 then Params.interleaving else Params.WasmSize.medium.geometry

noncomputable section

variable {l : Ledger}

def Registration.plan (r : Registration l) : Fin 3 → Plan :=
  ![r.C.coord.plan, r.C.utxo.plan, r.C.interleaving.plan]

def Registration.Measured (r : Registration l) : Prop :=
  ∀ c, (r.plan c).toGeometry = measuredGeometry c

theorem Registration.plan_valid (r : Registration l) (c : Fin 3) : (r.plan c).Valid := by
  fin_cases c
  · exact r.C.coord.planValid
  · exact r.C.utxo.planValid
  · exact r.C.interleaving.planValid

namespace Primitive

open Round.Target (Input RelationAt challenge)

abbrev Requests := Fin 3 → Option Input

def Hit (xs : Requests) : Prop :=
  ∃ c x, xs c = some x ∧ RelationAt 148 x (challenge x)

variable (r : Registration l)

def requests (z : Packet r.protocol.registry) : Requests := fun c =>
  (targets z.2 c).head?.map fun v =>
    ⟨(r.plan c).toGeometry, v.openTs, v.records⟩

private theorem head_of_mem {α : Type} {x : α} {xs : List α} (h : x ∈ xs)
    (le : xs.length ≤ 1) : xs.head? = some x := by
  cases xs with
  | nil => contradiction
  | cons y ys =>
    have empty : ys = [] := List.length_eq_zero_iff.mp (by simpa using le)
    subst ys
    simp only [List.mem_singleton] at h
    rw [h, List.head?_cons]

private theorem gate (measured : r.Measured) (c : Fin 3) :
    (r.plan c).FitsWord fieldModulus ∧
      (r.plan c).maxTuples ^ 3 * 2 ^ 148 ≤ fieldModulus ^ 3 := by
  rw [measured c, measuredGeometry]
  split <;> decide +kernel

private theorem eta_hit (z : Packet r.protocol.registry) (h : Pieces.V2.eta r.protocol.registry z) :
    ∃ c, ∃ v ∈ targets z.2 c, RoundBad (context (r.plan c)) v (v.eta (context (r.plan c))) := by
  rcases h with coord | utxo | interleaving
  · exact ⟨0, coord⟩
  · exact ⟨1, utxo⟩
  · exact ⟨2, interleaving⟩

theorem requests_hit (measured : r.Measured) (z : Packet r.protocol.registry)
    (limit : ∀ c, (targets z.2 c).length ≤ 1) (h : Pieces.V2.eta r.protocol.registry z) :
    Hit (requests r z) := by
  obtain ⟨c, v, inside, closes, unbalanced⟩ := eta_hit r z h
  refine ⟨c, ⟨(r.plan c).toGeometry, v.openTs, v.records⟩, ?_, ?_⟩
  · exact Option.map_eq_some_iff.mpr ⟨v, head_of_mem inside (limit c), rfl⟩
  · exact Round.Target.reduceAt 148 (r.plan c) v
      ⟨unbalanced, closes.length, closes.rows, closes.opsRoot, closes.initialRoot, closes.finalRoot⟩
      ⟨closes, unbalanced⟩ (r.plan_valid c) (gate r measured c)

end Primitive
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Registration.plan_valid
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.requests_hit
