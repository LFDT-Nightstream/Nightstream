import K30ChangeCompactLaw

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Compact

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Fresh24.Factored.Small.Ideal.Pages (request rank)
attribute [local instance low] Classical.propDecidable

attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

noncomputable section

variable {D : Deployment} {M : Type} {A B R : Type}

theorem masked_length (key : Key D M) (de dt : DigestValue) :
    (masked key de dt).base.rest.length = key.rest.length := mapKey_length erase key

theorem masked_first (key : Key D M) (de dt : DigestValue) :
    (masked key de dt).base.first = key.first := rfl

variable (hash : Hash)

private theorem recorded {alg : Digest.Run (Point D M) B Input DigestValue A} {fs : Point D M → B}
    (clean : Clean alg fs hash) (point : Point D M) (record : List (Input × DigestValue))
    (honest : ∀ e ∈ record, e.2 = hash e.1 ∧ Sum.inr e.1 ∈ alg.trace fs hash)
    (logged : ∀ m, Sum.inr m ∈ alg.trace fs hash → hash m ∈ positions (.inl point) →
      (m, hash m) ∈ record)
    (m : Input) (d : DigestValue) (asked : Sum.inr m ∈ alg.trace fs hash)
    (eq : d = hash m) (visible : d ∈ positions (.inl point)) : Unique record m d := by
  subst d
  refine ⟨logged m asked visible, fun y member => ?_⟩
  have other := honest (y, hash m) member
  exact (Digest.Run.preimage fs positions clean.1 clean.2 asked).1 y other.2 other.1.symm

theorem masked_lookup (φ : Point D M → R × B → B) (table : Key D M → R) (aux : Point D M → B)
    (run : Experiment D M B A) (pages : ℕ → Word D M) (k : ℕ) (hk : k < maxStages) (e : Atom) (t : Stripe)
    (he : ∀ j ≤ k, 734 ≤ j → eOf (pages j) = e)
    (ht : ∀ j ≤ k, 641 ≤ j → tOf (pages j) = t) :
    let fs := oracle resolve φ table aux hash run []
    let addr := request maxStages pages k
    let key := masked addr (hash (.inl e)) (hash (.inr t))
    Clean run fs hash →
    Sum.inr (.inl e) ∈ run.trace fs hash →
    Sum.inr (.inr t) ∈ run.trace fs hash →
    Sum.inl key ∈ run.trace fs hash → fs key = φ key (table addr, aux key) := by
  intro fs addr key clean askedE askedT asked
  refine oracle_lookup resolve φ table aux hash run positions key addr asked clean.2 ?_
  intro record honest logged
  apply complete hash record pages k hk e t he ht
  · intro late
    refine recorded hash clean key record honest logged _ _ askedE rfl ?_
    simp only [positions, key, masked, addr, rank _ hk.le]
    exact List.mem_append_left _ (by simp [late])
  · intro late
    refine recorded hash clean key record honest logged _ _ askedT rfl ?_
    simp only [positions, key, masked, addr, rank _ hk.le]
    exact List.mem_append_right _ (by simp [late])

end
end ProtogaLattice.Akita.K30.Change.Compact

#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.masked_length
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.masked_first
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.masked_lookup
