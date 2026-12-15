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
  fun xs => Direct.read (scopedTest (PCS.test P) id) A (xs.filterMap Sum.getLeft?)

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

theorem recover_honest [DecidableEq K] (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (hits : ¬ Search.Failure (Fresh.trial (scopedTest (PCS.test P) id) A v) h)
    (enough : ¬ Fresh.rare (scopedTest (PCS.test P) id) A (ticketRun D P id A v) (request D) h)
    (prior : Curve.State K m) (M : Randomness K m) :
    let t := prove D P id A v prior
    recover D P id A (packetLog D t h M) (A *ᵥ v) (receipt P id A v h) = v := by
  have eq := Direct.chosen _ A v short _ _ h (ticket_output D P id A v h)
    (ticket_entries D P id A v h) hits enough
  refine use_candidate D P id A v _ _ _ ⟨short, rfl⟩ ?_
  rw [candidate, ticket_log]
  exact eq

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
