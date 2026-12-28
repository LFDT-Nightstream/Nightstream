import NightstreamFPrime.Spec.Compression.Akita.Extract.BatchLevel
import NightstreamFPrime.Spec.Compression.Akita.Extract.PackingFold
import NightstreamFPrime.Spec.Compression.Akita.Extract.Uniform

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib (mle)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

variable {E : Type} [Field E] [Fintype E]
  {Slot : Type} [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E] [DecidableEq E] [Algebra Zq E]
section Opening

variable {count : ℕ} {B : Batch (Fin count)} {Wire Coord : Type} {total : ℕ}

/-- Certified decommitments of the commitments `payload` of the groups in `groups`, with
`κ̄_{1,g} = 2ω_g` and `β̄_{∞,g} = Δ^cert_{f,g}`, to the tables that the source blocks decode
to. -/
def Decommits (key : (g : Fin count) → Key (B.shape g)) (mass : Fin count → ℕ)
    (groups : Fin count → Prop) (payload : (g : Fin count) → (B.shape g).Payload)
    (opening : Option B.Weak) : Prop :=
  ∃ ω, opening = some ω ∧ ∀ g, groups g → (ω.certified g).Opens (2 * mass g)
    ((B.fold g).sourceBound (B.shape g)) (key g) (payload g) (Batch.tablesOf opening g)

/-- `Coll_ℓ` of a checkpoint (Akita Definition 10.16 (vi), Corollary 10.25): two weak openings
with certified decommitments of one commitment of a group to different tables give a solution of
Module-SIS for a matrix of this group. -/
theorem Decommits.collide_isSome {key : (g : Fin count) → Key (B.shape g)} (openKey : B.OpenKey)
    {mass : Fin count → ℕ} {groups : Fin count → Prop}
    {payload : (g : Fin count) → (B.shape g).Payload} {opening other : Option B.Weak}
    (left : Decommits key mass groups payload opening)
    (right : Decommits key mass groups payload other) {g : Fin count} (member : groups g)
    (different : Batch.tablesOf opening g ≠ Batch.tablesOf other g) :
    (Batch.collide key openKey (fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
      opening other).isSome := by
  obtain ⟨ω, rfl, opens⟩ := left
  obtain ⟨ω', rfl, opens'⟩ := right
  show (Finset.univ.toList.findSome? _).isSome
  refine List.findSome?_isSome_iff.mpr ⟨g, Finset.mem_toList.mpr (Finset.mem_univ g), ?_⟩
  rw [Option.isSome_map]
  exact tableCollision_isSome (opens g member) (opens' g member) (le_of_eq (by ring)) different

/-- The relation of a first certificate of an Akita opening with groups whose batching root is
at the stage `start` (Akita (173) with `φ = 1`; `RootOpens` is the case `start = 0`). The message
before the stage `start` has the commitment `commit g`, the point `place g` and the value
`value g` of each group. The opening has a certified decommitment of each commitment, and each
claim holds for the table of its group. -/
def OpensAt (start : ℕ) (commit : Wire → (g : Fin count) → (B.shape g).Payload)
    (value : Wire → Fin count → E) (place : Wire → Fin count → List E)
    (key : (g : Fin count) → Key (B.shape g)) (mass : Fin count → ℕ)
    (point : Prefix Wire (Option Coord → Slot) total) (opening : Option B.Weak) : Prop :=
  (∃ ω, opening = some ω ∧ ∀ g, (ω.certified g).Opens (2 * mass g)
    ((B.fold g).sourceBound (B.shape g)) (key g) (commit (point.wire start) g)
    ((B.shape g).decode (ω.certified g).source)) ∧
  (fun g => mle (place ((point.take start).wire start) g)
    (lifted E (Batch.tablesOf opening g))) = value ((point.take start).wire start)

end Opening

namespace Compose

variable {Wire Coord : Type} {total : ℕ}


omit [Nonempty Slot] in
theorem worked_none {Result Cand : Type} {G : Segment Wire Coord Slot Result Cand total}
    (none : G.bits = List.replicate G.costs.length 0)
    (point : Prefix Wire (Option Coord → Slot) total) : G.Worked point := fun index _ _ _ => by
  have zero : G.bits.getD index 0 = 0 := by
    rw [none, List.getD_eq_getElem?_getD]
    rcases found : (List.replicate G.costs.length 0)[index]? with _ | g
    · rfl
    · exact List.eq_of_mem_replicate (List.mem_of_getElem? found)
  rw [zero, workZeros_zero]
  exact Finset.mem_univ _

end Compose
end NightstreamFPrime.Spec.Compression.Akita.Extract
