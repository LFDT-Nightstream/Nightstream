import W22OracleBlock

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Fresh24.Factored.Small.Ideal.Pages (request rank)
open Native
open Native.Timeline (Stage stage)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {r : Early.Registered} {A : Type} (hash : Hash) (table : Key r → TypedReply)
  (aux : Point r → Block) (run : Experiment r Block A) (p : ℕ → Wire r)

theorem lookup_prefix (i : Fin 71) (e : Atom) (t : Stripe) :
    let fs := oracle resolve (fun point => project point.base) table aux hash run []
    let addr := request 507 p i.val
    let key := masked addr (hash (.inl e)) (hash (.inr t))
    Clean run fs hash →
    Sum.inr (.inl e) ∈ run.trace fs hash →
    Sum.inr (.inr t) ∈ run.trace fs hash →
    Sum.inl key ∈ run.trace fs hash → (fs key).1 i = PrefixLaw.read i (table addr) := by
  intro fs addr key clean askedE askedT asked
  have hi : i.val < 507 := by omega
  have answer := masked_lookup_key hash project project_length table aux run p i.val hi e t
    (by intros; omega) (by intros; omega) clean askedE askedT asked
  exact (congrArg (fun block : Block => block.1 i) answer).trans
    (project_prefix addr (table addr, aux key) i (rank p hi.le))

theorem lookup_opening (i : Stage) (e : Atom) (t : Stripe)
    (he : ∀ j ≤ stage i, 506 ≤ j → eOf (p j) = e)
    (ht : ∀ j ≤ stage i, 413 ≤ j → tOf (p j) = t) :
    let fs := oracle resolve (fun point => project point.base) table aux hash run []
    let addr := request 507 p (stage i)
    let key := masked addr (hash (.inl e)) (hash (.inr t))
    Clean run fs hash →
    Sum.inr (.inl e) ∈ run.trace fs hash →
    Sum.inr (.inr t) ∈ run.trace fs hash →
    Sum.inl key ∈ run.trace fs hash → Coupling.Reads i (table addr) ((fs key).2 i) := by
  intro fs addr key clean askedE askedT asked
  have hi : stage i < 507 := Nat.add_lt_add_left i.isLt 71
  have answer : fs key = project addr (table addr, aux key) :=
    masked_lookup_key hash project project_length table aux run p (stage i) hi e t he ht
      clean askedE askedT asked
  rw [answer]
  exact project_opening addr (table addr, aux key) i (rank p hi.le)

end
end ProtogaLattice.Akita.W22.Short

#audit_axioms ProtogaLattice.Akita.W22.Short.lookup_prefix
#audit_axioms ProtogaLattice.Akita.W22.Short.lookup_opening
