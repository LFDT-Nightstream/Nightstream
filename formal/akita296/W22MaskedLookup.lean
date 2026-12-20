import W22MaskedRecordedLaw

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Fresh24.Factored.Small.Ideal.Pages (request rank)
attribute [local instance low] Classical.propDecidable

attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

noncomputable section

variable {r : Early.Registered} {A B R : Type}

theorem masked_length (key : Key r) (de dt : DigestValue) :
    (masked key de dt).base.rest.length = key.rest.length := mapKey_length erase key

theorem masked_first (key : Key r) (de dt : DigestValue) :
    (masked key de dt).base.first = key.first := rfl

theorem masked_binding {a b : Public.Output r} {u v : Public.Input r} {key other : Key r}
    {de dt de' dt' : DigestValue}
    (first : key.first.1 = Public.words r a u) (second : other.first.1 = Public.words r b v)
    (same : masked key de dt = masked other de' dt') (changed : a ≠ b) :
    ∃ i, (Public.boundaryReport r a b i).Valid ∨
      ((Public.statePair r a b i).AtDomainWidth ∧ (Public.statePair r a b i).Wins) := by
  obtain ⟨i, ne⟩ := Function.ne_iff.mp changed
  refine ⟨i, Public.collision_of_equal_state r a b i ne ?_⟩
  have equal := congrArg (fun p => p.base.first.1) same
  rw [masked_first, masked_first, first, second] at equal
  exact (Public.state_link r a u i).symm.trans
    ((congrArg (fun w => fun j => w (Fin.natAdd (r.circuits.lane i).dk.cs.w j)) (congrFun equal i)).trans
      (Public.state_link r b v i))

variable (hash : Hash)

private theorem recorded {alg : Digest.Run (Point r) B Input DigestValue A} {fs : Point r → B}
    (clean : Clean alg fs hash) (point : Point r) (record : List (Input × DigestValue))
    (honest : ∀ e ∈ record, e.2 = hash e.1 ∧ Sum.inr e.1 ∈ alg.trace fs hash)
    (logged : ∀ m, Sum.inr m ∈ alg.trace fs hash → hash m ∈ positions (.inl point) →
      (m, hash m) ∈ record)
    (m : Input) (d : DigestValue) (asked : Sum.inr m ∈ alg.trace fs hash)
    (eq : d = hash m) (visible : d ∈ positions (.inl point)) : Unique record m d := by
  subst d
  refine ⟨logged m asked visible, fun y member => ?_⟩
  have other := honest (y, hash m) member
  exact (Digest.Run.preimage fs positions clean.1 clean.2 asked).1 y other.2 other.1.symm

theorem masked_lookup (φ : Point r → R × B → B) (table : Key r → R) (aux : Point r → B)
    (run : Experiment r B A) (pages : ℕ → Wire r) (k : ℕ) (hk : k < 507) (e : Atom) (t : Stripe)
    (he : ∀ j ≤ k, 506 ≤ j → eOf (pages j) = e)
    (ht : ∀ j ≤ k, 413 ≤ j → tOf (pages j) = t) :
    let fs := oracle resolve φ table aux hash run []
    let addr := request 507 pages k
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

theorem masked_lookup_key (φ : Key r → TypedReply × B → B)
    (byLength : ∀ a b : Key r, a.rest.length = b.rest.length → φ a = φ b)
    (table : Key r → TypedReply) (aux : Point r → B)
    (run : Experiment r B A) (pages : ℕ → Wire r) (k : ℕ) (hk : k < 507) (e : Atom) (t : Stripe)
    (he : ∀ j ≤ k, 506 ≤ j → eOf (pages j) = e)
    (ht : ∀ j ≤ k, 413 ≤ j → tOf (pages j) = t) :
    let fs := oracle resolve (fun p => φ p.base) table aux hash run []
    let addr := request 507 pages k
    let key := masked addr (hash (.inl e)) (hash (.inr t))
    Clean run fs hash →
    Sum.inr (.inl e) ∈ run.trace fs hash →
    Sum.inr (.inr t) ∈ run.trace fs hash →
    Sum.inl key ∈ run.trace fs hash → fs key = φ addr (table addr, aux key) := by
  intro fs addr key clean askedE askedT asked
  have answer := masked_lookup hash (fun p => φ p.base) table aux run pages k hk e t he ht
    clean askedE askedT asked
  exact answer.trans (congrFun (byLength key.base addr (masked_length _ _ _)) _)

end
end ProtogaLattice.Akita.W22.Short

#audit_axioms ProtogaLattice.Akita.W22.Short.masked_length
#audit_axioms ProtogaLattice.Akita.W22.Short.masked_first
#audit_axioms ProtogaLattice.Akita.W22.Short.masked_binding
#audit_axioms ProtogaLattice.Akita.W22.Short.masked_lookup
#audit_axioms ProtogaLattice.Akita.W22.Short.masked_lookup_key
