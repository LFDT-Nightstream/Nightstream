import K30FreshNonceAdaptive

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 1024

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace
attribute [local irreducible] Fresh.encode Fresh.honest Tree.gather

namespace Nonce

open Lane NightstreamFPrime.Spec.RandomOracle

variable {Root Proof Link K : Type} {m : ℕ} [Field K]
    (D : Setup Root Proof (Value × Link) K m)
    (P : Local.Pcs Root Proof Link) (id : Scope) (A : Key)

abbrev Choice (D : Setup Root Proof (Value × Link) K m) :=
  Log Root Proof Link K m → Local.Packet D → Unmix.Vector

variable (v : Unmix.Vector) (choose : Choice D)

def first := Local.prove D (wrap P 0) id A v none

def selected := Tree.observe (fun xs a => .done (choose xs a)) (first D P id A v) []

theorem selected_bound :
    (selected D P id A v choose).Bounded (2 ^ 29 + (32 * m + 1)) :=
  Tree.observe_bound _ _ (Local.bounded ..) (n := 0) (fun _ _ => .done _ _) []

variable (h : H Root Proof (Value × Link)) (M : Randomness K m) (n : Value)

theorem selection :
    let t := first D P id A v
    let u := selected D P id A v choose
    let V := D.oracle M h
    u.run h V = choose (Local.packetLog D t h M) (Local.output D t h M) ∧
    u.queries h V = Local.packetLog D t h M := by
  simp only [selected, Tree.observe_run, Tree.observe_log, Tree.run, Tree.queries,
    Local.packetLog, Local.output, List.reverse_nil, List.nil_append, List.append_nil, and_self]

variable [DecidableEq K]

def together : Prop :=
  let t := first D P id A v
  let xs := Local.packetLog D t h M
  let w := choose xs (Local.output D t h M)
  ∃ a b, Local.output D t h M = some a ∧
    let u := Local.prove D (wrap P n) id A w a.next
    let log := xs ++ Local.packetLog D u h M
    Local.output D u h M = some b ∧ a.image = A *ᵥ v ∧ b.image = A *ᵥ w ∧
    a.prior = none ∧ b.prior = a.next ∧ a.next ≠ none ∧ b.next ≠ none ∧
    Local.accepts D (wrap P 0) id A a (D.oracle M h) ∧
    Local.accepts D (wrap P 0) id A b (D.oracle M h) ∧
    Local.recover D (wrap P 0) id A log a.image a.receipt = v ∧
    Local.recover D (wrap P 0) id A log b.image b.receipt = w

theorem combined (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (follows : ∀ xs u, (negaNorm Params.v1Modulus 64).vecNorm (choose xs u) ≤ 1)
    (old : Local.enough D (wrap P 0) id A v h)
    (new : keeps D P id A (selected D P id A v choose) (fun w => w) h M n)
    (diff : n ≠ 0) : together D P id A v choose h M n := by
  let xs := Local.packetLog D (first D P id A v) h M
  let w := choose xs (Local.output D (first D P id A v) h M)
  let a := Local.proof D (wrap P 0) id A v none h M
  have accept : Local.accepts D (wrap P 0) id A a (D.oracle M h) :=
    Local.accepts_proof D (wrap P 0) id A v none h M short trivial old.1
  have ready : retained D P id A w n h xs := by
    obtain ⟨output, log⟩ := selection D P id A v choose h M
    dsimp only [keeps] at new
    rw [output, log] at new
    exact new (follows _ _)
  obtain ⟨b, out, image, start, active, check, readB⟩ :=
    ready a.next M [] accept.2 (by simp [clean])
  have readA := read_on D P id A v 0 h none M short old []
    _ (by simp [clean]) (other D P id A w n h a.next M 0 diff)
  simp only [List.nil_append] at readA
  simp only [List.append_nil] at readB
  refine ⟨a, b, Local.run .., out, ?_, image, ?_, start, ?_, active, accept, check, ?_, readB⟩
  · simp only [a, Local.proof, Local.assemble]
  · simp only [a, Local.proof, Local.assemble]
  · simp only [a, Local.proof, Local.assemble, Compact.output, ne_eq, reduceCtorEq, not_false_eq_true]
  · change Local.recover D (wrap P 0) id A
      (xs ++ Local.packetLog D (Local.prove D (wrap P n) id A w a.next) h M)
      a.image a.receipt = v
    simp only [xs, first, a, Local.proof, Local.assemble] at readA ⊢
    exact readA

end Nonce

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.Choice
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.first
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.selected
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.selected_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.selection
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.together
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.combined
