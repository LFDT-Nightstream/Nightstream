import K30FreshRoundTrip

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

namespace Local

open Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] (D : Setup Root Proof Link K m)

attribute [local irreducible] Fresh.honest Fresh.encode Tree.gather

variable (P : Pcs Root Proof Link) (id : Scope) (A : Key)
    (v w : Unmix.Vector) (h : H Root Proof Link)

theorem shared_log (compatible : A *ᵥ v = A *ᵥ w → v = w)
    (a b : Curve.State K m) (M : Randomness K m) :
    let log := packetLog D (prove D P id A v a) h M ++ packetLog D (prove D P id A w b) h M
    sameTickets D P id A v h log ∧ sameTickets D P id A w h log := by
  let X := (ticketRun D P id A v).queries h
  let Y := (ticketRun D P id A w).queries h
  have left : ∀ x ∈ X, x.1.1 = A *ᵥ v := by
    intro x hx
    obtain ⟨i, j, rfl⟩ := ticket_entries D P id A v h x hx
    simp only [Fresh.trial]
  have right : ∀ x ∈ Y, x.1.1 = A *ᵥ w := by
    intro x hx
    obtain ⟨i, j, rfl⟩ := ticket_entries D P id A w h x hx
    simp only [Fresh.trial]
  constructor
  · intro x hx
    rw [List.filterMap_append, ticket_log, ticket_log, List.mem_append]
    refine or_iff_left_of_imp ?_
    intro mem
    have eq := compatible (hx.symm.trans (right x mem))
    rw [eq]
    exact mem
  · intro x hx
    rw [List.filterMap_append, ticket_log, ticket_log, List.mem_append]
    refine or_iff_right_of_imp ?_
    intro mem
    have eq := compatible ((left x mem).symm.trans hx)
    rw [← eq]
    exact mem

variable [DecidableEq K]

def joint (M : Randomness K m) : Prop :=
  let first := prove D P id A v none
  ∃ a b, output D first h M = some a ∧
    let second := prove D P id A w a.next
    let log := packetLog D first h M ++ packetLog D second h M
    output D second h M = some b ∧ a.image = A *ᵥ v ∧ b.image = A *ᵥ w ∧
    a.prior = none ∧ b.prior = a.next ∧ a.next ≠ none ∧ b.next ≠ none ∧
    accepts D P id A a (D.oracle M h) ∧ accepts D P id A b (D.oracle M h) ∧
    recover D P id A log a.image a.receipt = v ∧ recover D P id A log b.image b.receipt = w

theorem combined (sv : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (sw : (negaNorm Params.v1Modulus 64).vecNorm w ≤ 1)
    (left : enough D P id A v h) (right : enough D P id A w h)
    (compatible : A *ᵥ v = A *ᵥ w → v = w) (M : Randomness K m) :
    joint D P id A v w h M := by
  let p := proof D P id A v none h M
  let q := proof D P id A w p.next h M
  have a := accepts_proof D P id A v none h M sv trivial left.1
  have b := accepts_proof D P id A w p.next h M sw a.2 right.1
  obtain ⟨xs, ys⟩ := shared_log D P id A v w h compatible none p.next M
  have x := shared_read D P id A v h _ sv left xs
  have y := shared_read D P id A w h _ sw right ys
  refine ⟨p, q, run .., run .., ?_, ?_, ?_, ?_, ?_, ?_, a, b, ?_, ?_⟩ <;>
    simp only [p, q, proof, assemble, Compact.output, ne_eq, reduceCtorEq, not_false_eq_true]
  · exact x
  · exact y

theorem both_read [Finite Root] [Finite Proof] [Finite Link]
    (small : m ≤ 3 * 2 ^ 16) (sv : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (sw : (negaNorm Params.v1Modulus 64).vecNorm w ≤ 1) :
    IsMSISSolution (negaNorm Params.v1Modulus 64) A 2 (v - w) ∨
    chance (fun a => ¬ ∀ N, joint D P id A v w a N) ≤ 5 / 2 ^ 27 := by
  by_cases same : A *ᵥ v = A *ᵥ w → v = w
  · right
    have sub : ∀ a, (¬ ∀ N, joint D P id A v w a N) →
        (¬ enough D P id A v a) ∨ (¬ enough D P id A w a) := by
      intro a fail
      by_contra! ok
      exact fail (combined D P id A v w a sv sw ok.1 ok.2 same)
    refine (chance_mono sub).trans ((chance_union _ _).trans ?_)
    exact (add_le_add (enough_le D P id A v small)
      (enough_le D P id A w small)).trans (by norm_num)
  · push Not at same
    exact .inl (binding_collision same.1 rfl sv sw same.2)

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.shared_log
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.joint
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.combined
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.both_read
