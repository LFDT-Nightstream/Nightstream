import K30FreshStep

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
open scoped BigOperators
attribute [local instance] pointSpace

variable {Root Proof : Type} (B : Accumulator Root Proof) (C : Test Root Proof)
  (a : Application) (seed : List UInt8) (digest : Digest B C a seed)
  (parse : Decoder B C a seed) (old : FoldClaim (a.lane seed).types)

def attach (prev : B.State) (r : Receipt Root Proof) (h : Oracle Root Proof) :
    Claim B C a seed :=
  let next := B.advance h prev (keys (target a seed old.fresh) r)
  ⟨old.folds, (old.running, prev), old.fresh, (old.proof, r, next.1),
    (old.folded, next.2), old.witness⟩

theorem original_attach (prev : B.State) (r : Receipt Root Proof) (h : Oracle Root Proof) :
    original B C a seed (attach B C a seed old prev r h) = old := rfl

theorem attach_accepted (prev : B.State) (r : Receipt Root Proof) (h : Oracle Root Proof)
    (ok : old.Accepted (a.scheme seed) (a.relation seed))
    (prior : B.accepts h prev)
    (adm : admissible C (key a seed) (target a seed old.fresh) r)
    (hit : paid h (target a seed old.fresh) r) :
    accepted B C a seed digest parse (attach B C a seed old prev r h) h := by
  apply (accepted_iff ..).mpr
  exact ⟨ok, adm, B.complete h prev _ (keys_length _ _) prior ((paid_iff ..).mp hit)⟩

theorem reject_wrong_key (h : Oracle Root Proof)
    (k : (a.lane seed).types.Key) (ne : k ≠ (a.scheme seed).key) (i : ℕ)
    (u : (augmented B C a seed).Running) (v : (a.lane seed).types.Fresh)
    (p : (augmented B C a seed).Proof) :
    (scheme B C a seed digest h).verify k i u v p = none := by
  cases eq : (scheme B C a seed digest h).verify k i u v p with
  | none => rfl
  | some b =>
    obtain ⟨_, qs, checked, _⟩ := (Deferred.verify_iff (gate B C a seed h)
      (a.scheme seed) digest k i u v p b).mp eq
    exact (ne ((replay_iff C a seed k v p.2.1 qs).mp checked).1).elim

theorem direct_iff (C : Test Root Proof) (a : Application) (seed : List UInt8)
    (digest : Digest (direct Root Proof) C a seed) (parse : Decoder (direct Root Proof) C a seed)
    (f : Claim (direct Root Proof) C a seed) (h : Oracle Root Proof) :
    accepted (direct Root Proof) C a seed digest parse f h ↔
      (original (direct Root Proof) C a seed f).Accepted (a.scheme seed) (a.relation seed) ∧
      admissible C (key a seed) (target a seed f.fresh) f.proof.2.1 ∧
      paid h (target a seed f.fresh) f.proof.2.1 := by
  constructor
  · intro ok
    obtain ⟨old, adm, step⟩ := accepted_split _ _ _ _ _ _ _ h ok
    exact ⟨old, adm, (step.resolve_left (direct_valid _ _)).2⟩
  · rintro ⟨ok, adm, hit⟩
    apply (accepted_iff ..).mpr
    refine ⟨ok, adm, ?_, trivial⟩
    have eq := (paid_iff h _ _).mp hit
    simp only [direct, ite_eq_left eq]
    rfl

def rejected (prev : Oracle Root Proof → B.State) (v : Unmix.Vector) (h : Oracle Root Proof) :
    Prop :=
  B.accepts h (prev h) ∧ ¬ accepted B C a seed digest parse (attach B C a seed old (prev h)
    (honest C (key a seed) v h) h) h

theorem complete_le [Finite Root] [Finite Proof] (prev : Oracle Root Proof → B.State)
    (ok : old.Accepted (a.scheme seed) (a.relation seed))
    (v : Unmix.Vector) (short : Raw.ShortFresh a seed (Raw.input a seed old).pre v) :
    chance (rejected B C a seed digest parse old prev v) ≤ 1 / 2 ^ 28 := by
  have image : key a seed *ᵥ v = target a seed old.fresh := short.2
  refine (chance_mono ?_).trans (show chance (Search.Failure (trial C (key a seed) v))
    ≤ 1 / 2 ^ 28 from Search.failure_le _ (trial_injective C (key a seed) v))
  intro h fail
  by_contra hit
  apply fail.2
  apply attach_accepted B C a seed digest parse old _ _ h ok fail.1
  · rw [← image]
    exact honest_admissible _ _ _ short.1 h
  · rw [← image]
    exact honest_paid _ _ _ h hit

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.attach
#audit_axioms ProtogaLattice.Akita.K30.Fresh.original_attach
#audit_axioms ProtogaLattice.Akita.K30.Fresh.attach_accepted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reject_wrong_key
#audit_axioms ProtogaLattice.Akita.K30.Fresh.direct_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.rejected
#audit_axioms ProtogaLattice.Akita.K30.Fresh.complete_le
