import K30FreshDirect
import K30FreshLocalCompleteness

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace

attribute [local irreducible] Fresh.honest Fresh.encode Tree.gather

namespace Local

open Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] (D : Setup Root Proof Link K m)

open NightstreamFPrime.Spec.RandomOracle

variable (P : Pcs Root Proof Link) (id : Scope) (A : Key) (v : Unmix.Vector)

def candidate : Extractor Root Proof Link K m :=
  fun xs => Fresh.opener (scopedTest (PCS.test P) id) A (xs.filterMap Sum.getLeft?)

def recover [DecidableEq K] : Extractor Root Proof Link K m :=
  fun xs V r =>
    let u := candidate P id A xs V r
    if solves A V u then u else extract D P id A xs V r

theorem preserves [DecidableEq K] (xs : Transcript Root Proof Link K m) (V : Image) (r)
    (ok : solves A V (extract D P id A xs V r)) :
    solves A V (recover D P id A xs V r) := by
  unfold recover
  dsimp only
  split
  · assumption
  · exact ok

theorem use_candidate [DecidableEq K] (xs : Transcript Root Proof Link K m)
    (V : Image) (r) (ok : solves A V v) (same : candidate P id A xs V r = v) :
    recover D P id A xs V r = v := by
  unfold recover
  dsimp only
  rw [same, ite_eq_left ok]

def ticketRun := (prove D P id A v none).fixedView 0

variable (h : H Root Proof Link)

theorem ticket_output :
    request D ((ticketRun D P id A v).run h) = some (A *ᵥ v, receipt P id A v h) := by
  rw [ticketRun, Tree.fixedView_run, prove, Tree.gather_run]
  simp only [request, Option.map_some, assemble, receipt]

theorem ticket_entries (x : PCS.Input Root Proof Link)
    (hx : x ∈ (ticketRun D P id A v).queries h) :
    ∃ i j, x = Fresh.trial (scopedTest (PCS.test P) id) A v i j := by
  rw [ticketRun, Tree.fixedView_queries, prove, Tree.gather_direct] at hx
  obtain ⟨l, hl, hx⟩ := List.mem_flatten.mp hx
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hl
  exact ⟨i, Search.scan_mem _ _ hx⟩

theorem ticket_log (prior : Curve.State K m) (M : Randomness K m) :
    (packetLog D (prove D P id A v prior) h M).filterMap Sum.getLeft? =
    (ticketRun D P id A v).queries h := by
  rw [ticketRun, Tree.fixedView_queries, packetLog, prove, prove, Tree.gather_direct,
    Tree.gather_direct]

def enough : Prop :=
  let C := scopedTest (PCS.test P) id
  ¬ Search.Failure (Fresh.trial C A v) h ∧
    ¬ Fresh.rare C A (ticketRun D P id A v) (request D) h

theorem enough_le [Finite Root] [Finite Proof] [Finite Link] (small : m ≤ 3 * 2 ^ 16) :
    chance (fun a => ¬ enough D P id A v a) ≤ 5 / 2 ^ 28 := by
  let C := scopedTest (PCS.test P) id
  let unpaid := Search.Failure (Fresh.trial C A v)
  let few := Fresh.rare C A (ticketRun D P id A v) (request D)
  have sub : ∀ a, ¬ enough D P id A v a → unpaid a ∨ few a := by
    intro a miss
    by_contra! no
    exact miss no
  have first : chance unpaid ≤ 1 / 2 ^ 28 := by
    refine le_trans (le_of_eq ?_) (Search.failure_le _ (trial_injective C A v))
    exact Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun _ _ => rfl
  have second : chance few ≤ 1 / 2 ^ 26 :=
    Fresh.rare_le C A (ticketRun D P id A v) (request D)
      (Tree.fixedView_bound _ (bounded D P id A v none)) (fits small)
  exact (chance_mono sub).trans ((chance_union _ _).trans
    ((add_le_add first second).trans (by norm_num)))

def sameTickets (xs : Transcript Root Proof Link K m) : Prop :=
  ∀ p : PCS.Input Root Proof Link, p.1.1 = A *ᵥ v →
    (p ∈ xs.filterMap Sum.getLeft? ↔ p ∈ (ticketRun D P id A v).queries h)

theorem shared_read [DecidableEq K] (xs : Transcript Root Proof Link K m)
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (many : enough D P id A v h) (same : sameTickets D P id A v h xs) :
    recover D P id A xs (A *ᵥ v) (receipt P id A v h) = v := by
  let C := scopedTest (PCS.test P) id
  let V := A *ᵥ v
  let r := receipt P id A v h
  have eq : (Fresh.record C A (xs.filterMap Sum.getLeft?) V r).2 =
      (Fresh.record C A ((ticketRun D P id A v).queries h) V r).2 := by
    ext p
    simp only [Fresh.record, mem_collect, List.mem_append]
    by_cases key : p.1 = (V, r.root)
    · have head : p.1.1 = V := by rw [key]
      rw [same p head]
    · simp only [key, and_false]
  apply use_candidate D P id A v _ _ _ ⟨short, rfl⟩
  rw [candidate, Fresh.opener, eq]
  exact Direct.chosen C A v short _ _ h (ticket_output D P id A v h)
    (ticket_entries D P id A v h) many.1 many.2

theorem recover_honest [DecidableEq K] (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (hits : ¬ Search.Failure (Fresh.trial (scopedTest (PCS.test P) id) A v) h)
    (enough : ¬ Fresh.rare (scopedTest (PCS.test P) id) A (ticketRun D P id A v) (request D) h)
    (prior : Curve.State K m) (M : Randomness K m) :
    let t := prove D P id A v prior
    recover D P id A (packetLog D t h M) (A *ᵥ v) (receipt P id A v h) = v := by
  apply shared_read D P id A v h _ short ⟨hits, enough⟩
  intro p _
  rw [ticket_log]

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.candidate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.recover
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.preserves
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.ticketRun
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.ticket_output
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.ticket_entries
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.ticket_log
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.recover_honest
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.use_candidate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.enough
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.enough_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.sameTickets
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.shared_read
