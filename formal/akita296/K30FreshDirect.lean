import K30FreshFixedView
import K30FreshPCS

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Classical
open NightstreamFPrime.Spec.RandomOracle

namespace Direct

variable {Root Proof Out : Type} (C : Test Root Proof) (A : Key)

def decode (s : Finset (Point Root Proof)) : Unmix.Vector :=
  reconstruct (PCS.first Width (indices s)) (answers s)

def read (xs : List (Point Root Proof)) (V : Image) (r : Receipt Root Proof) : Unmix.Vector :=
  decode (record C A xs V r).2

theorem decode_eq (s : Finset (Point Root Proof)) (v : Unmix.Vector)
    (genuine : ∀ p ∈ s, ∃ i j, p = trial C A v i j)
    (many : Width ≤ s.card) : decode s = v := by
  have inj : Set.InjOn point (s : Set (Point Root Proof)) := by
    intro p hp q hq eq
    obtain ⟨i, j, rfl⟩ := genuine p hp
    obtain ⟨k, l, rfl⟩ := genuine q hq
    have same : (i, j) = (k, l) := location.injective eq
    cases same
    rfl
  have large : Width ≤ (PCS.first Width (indices s)).card := by
    rw [PCS.first_card, indices, Finset.card_image_of_injOn inj, min_eq_left many]
  have agree : ∀ x ∈ PCS.first Width (indices s), sample (encode v) x = answers s x := by
    intro x hx
    obtain ⟨p, hp, rfl⟩ := Finset.mem_image.mp (PCS.first_subset _ _ hx)
    rw [answers_at s inj p hp]
    obtain ⟨i, j, rfl⟩ := genuine p hp
    rfl
  rw [decode, reconstruct, recover_eq _ _ large (encode v) agree, columns_encode, pack_grid]

theorem chosen (v : Unmix.Vector)
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (p : Program Root Proof Out) (select : Out → Option (Request Root Proof))
    (h : Oracle Root Proof)
    (output : select (p.run h) = some (A *ᵥ v, honest C A v h))
    (probes : ∀ x ∈ p.queries h, ∃ i j, x = trial C A v i j)
    (paidAll : ¬ Search.Failure (trial C A v) h)
    (enough : ¬ rare C A p select h) :
    read C A (p.queries h) (A *ᵥ v) (honest C A v h) = v := by
  let V := A *ᵥ v
  let r := honest C A v h
  let log := p.queries h ++ keys V r
  let g := (V, r.root)
  let s := collect C A log g
  refine decode_eq C A s v ?_ ?_
  · intro x hx
    have mem := ((mem_collect _ _ _ _ x).mp hx).1
    rcases List.mem_append.mp mem with direct | submitted
    · exact probes x direct
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp submitted
      exact ⟨i, Search.selected (trial C A v) h i, rfl⟩
  · have eq : Ticket.queried (eligible C A) Prod.fst
        (p.thenQueries (submitted ∘ select)) h g = s := by
      rw [Ticket.queried, OracleComp.queries_thenQueries, Function.comp_apply, output]
      ext x
      simp only [s, Finset.mem_filter, List.mem_toFinset, mem_collect, log, V, r, submitted]
    by_contra small
    apply enough
    refine ⟨g, ?_, ?_⟩
    · rw [eq]
      exact lt_of_lt_of_le (Nat.lt_of_not_ge small) (show Width ≤ 3 * 2 ^ 16 by decide)
    · rw [eq]
      exact paid_count C A log h V r (honest_admissible C A v short h)
        (honest_paid C A v h paidAll) fun i => List.mem_append_right _ (point_mem V r i)

end Direct

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Direct.decode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Direct.read
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Direct.decode_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Direct.chosen
