import K30FreshRisk
import K30FreshDeferred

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

structure Accumulator (Root Proof : Type) where
  State : Type
  Hint : Type
  empty : State
  update : Oracle Root Proof → State → List (Point Root Proof) → Hint → Option State
  accepts : Oracle Root Proof → State → Prop
  init : ∀ h, accepts h empty
  advance : Oracle Root Proof → State → List (Point Root Proof) → Hint × State
  complete : ∀ h a qs, qs.length = 16 → accepts h a → (∀ p ∈ qs, h p = 0) →
    update h a qs (advance h a qs).1 = some (advance h a qs).2 ∧
    accepts h (advance h a qs).2

variable {Root Proof : Type}

def direct (Root Proof : Type) : Accumulator Root Proof where
  State := Unit
  Hint := Unit
  empty := ()
  update h _ qs _ := if ∀ p ∈ qs, h p = 0 then some () else none
  accepts _ _ := True
  init _ := trivial
  advance _ _ _ := ((), ())
  complete _ _ _ _ _ ok := ⟨ite_eq_left ok, trivial⟩

variable (B : Accumulator Root Proof)

def DeferredUpdate : Prop :=
  ∀ h h', B.update h = B.update h'

structure Update where
  prior : B.State
  queries : List (Point Root Proof)
  hint : B.Hint
  next : B.State

def invalid (h : Oracle Root Proof) (u : Update B) : Prop :=
  B.update h u.prior u.queries u.hint = some u.next ∧ B.accepts h u.next ∧
    ¬ (B.accepts h u.prior ∧ ∀ p ∈ u.queries, h p = 0)

theorem direct_valid (h : Oracle Root Proof) (u : Update (direct Root Proof)) :
    ¬ invalid (direct Root Proof) h u := by
  rintro ⟨step, _, fail⟩
  apply fail
  refine ⟨trivial, ?_⟩
  by_contra no
  simp only [direct, ite_eq_right no, reduceCtorEq] at step

variable (C : Test Root Proof) (a : Application) (seed : List UInt8)

def replay (k : (a.lane seed).types.Key) (v : (a.lane seed).types.Fresh) (r : Receipt Root Proof) :
    Option (List (Point Root Proof)) :=
  if k = (a.scheme seed).key ∧ admissible C (key a seed) (target a seed v) r then
    some (keys (target a seed v) r)
  else none

theorem replay_iff (k : (a.lane seed).types.Key) (v : (a.lane seed).types.Fresh)
    (r : Receipt Root Proof) (qs : List (Point Root Proof)) :
    replay C a seed k v r = some qs ↔
      k = (a.scheme seed).key ∧ admissible C (key a seed) (target a seed v) r ∧
        keys (target a seed v) r = qs := by
  rw [← and_assoc]
  unfold replay
  split <;> simp_all

def gate (h : Oracle Root Proof) : Deferred.Gate (a.lane seed).types where
  Acc := B.State
  Certificate := Receipt Root Proof
  Evidence := B.Hint
  Query := Point Root Proof
  empty := B.empty
  replay := replay C a seed
  reduce := B.update h

abbrev augmented := Deferred.types (gate B C a seed (fun _ => 0))
abbrev Claim := FoldClaim (augmented B C a seed)
abbrev Digest := HashInput (augmented B C a seed) → (a.lane seed).types.Digest
abbrev Decoder := (a.lane seed).types.FreshWitness →
  Input (augmented B C a seed) × Output (augmented B C a seed)

variable (digest : Digest B C a seed) (parse : Decoder B C a seed)

def scheme (h : Oracle Root Proof) : Scheme (augmented B C a seed) :=
  Deferred.scheme (gate B C a seed h) (a.scheme seed) digest

def relation (h : Oracle Root Proof) : Relations (augmented B C a seed) :=
  Deferred.relations (gate B C a seed h) (a.scheme seed) digest (a.relation seed)
    (B.accepts h) parse

theorem deferred_scheme (static : DeferredUpdate B) (h h' : Oracle Root Proof) :
    scheme B C a seed digest h = scheme B C a seed digest h' := by
  unfold scheme Deferred.scheme
  simp only [gate, static h h']
  rfl

variable (f : Claim B C a seed)

def original : FoldClaim (a.lane seed).types :=
  Deferred.project (gate B C a seed (fun _ => 0)) f

def request : Request Root Proof := (target a seed f.fresh, f.proof.2.1)

def updateOf : Update B :=
  ⟨f.running.2, keys (target a seed f.fresh) f.proof.2.1, f.proof.2.2, f.folded.2⟩

def accepted (h : Oracle Root Proof) : Prop :=
  f.Accepted (scheme B C a seed digest h) (relation B C a seed digest parse h)

theorem accepted_iff (h : Oracle Root Proof) :
    accepted B C a seed digest parse f h ↔
      (original B C a seed f).Accepted (a.scheme seed) (a.relation seed) ∧
      admissible C (key a seed) (target a seed f.fresh) f.proof.2.1 ∧
      B.update h f.running.2 (keys (target a seed f.fresh) f.proof.2.1) f.proof.2.2 =
        some f.folded.2 ∧ B.accepts h f.folded.2 := by
  constructor
  · rintro ⟨hv, hw, hd⟩
    obtain ⟨old, qs, hr, reduce⟩ := (Deferred.verify_iff (gate B C a seed h)
      (a.scheme seed) digest (a.scheme seed).key f.folds f.running f.fresh f.proof f.folded).mp hv
    obtain ⟨_, adm, eq⟩ := (replay_iff C a seed _ _ _ _).mp hr
    subst qs
    exact ⟨⟨old, hw⟩, adm, reduce, hd⟩
  · rintro ⟨old, adm, reduce, hd⟩
    exact Deferred.complete (gate B C a seed h) (a.scheme seed) digest (a.relation seed)
      (B.accepts h) parse f old _ ((replay_iff C a seed _ _ _ _).mpr ⟨rfl, adm, rfl⟩)
      reduce hd

theorem accepted_split (h : Oracle Root Proof)
    (ok : accepted B C a seed digest parse f h) :
    (original B C a seed f).Accepted (a.scheme seed) (a.relation seed) ∧
    admissible C (key a seed) (target a seed f.fresh) f.proof.2.1 ∧
    (invalid B h (updateOf B C a seed f) ∨ B.accepts h f.running.2 ∧
      paid h (target a seed f.fresh) f.proof.2.1) := by
  obtain ⟨old, adm, step, hd⟩ := (accepted_iff B C a seed digest parse f h).mp ok
  refine ⟨old, adm, or_iff_not_imp_right.mpr fun bad => ⟨step, hd, ?_⟩⟩
  exact fun good => bad ⟨good.1, (paid_iff h _ _).mpr good.2⟩

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Accumulator
#audit_axioms ProtogaLattice.Akita.K30.Fresh.direct
#audit_axioms ProtogaLattice.Akita.K30.Fresh.DeferredUpdate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Update
#audit_axioms ProtogaLattice.Akita.K30.Fresh.invalid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.direct_valid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.replay
#audit_axioms ProtogaLattice.Akita.K30.Fresh.replay_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.gate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.scheme
#audit_axioms ProtogaLattice.Akita.K30.Fresh.relation
#audit_axioms ProtogaLattice.Akita.K30.Fresh.deferred_scheme
#audit_axioms ProtogaLattice.Akita.K30.Fresh.original
#audit_axioms ProtogaLattice.Akita.K30.Fresh.request
#audit_axioms ProtogaLattice.Akita.K30.Fresh.updateOf
#audit_axioms ProtogaLattice.Akita.K30.Fresh.accepted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.accepted_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.accepted_split
