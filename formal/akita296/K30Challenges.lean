import ProtogaLattice.Spec.Compression.Accumulator
import ProtogaLattice.Spec.Compression.Verifier.Model
import ProtogaLattice.Implementation.Nebula.Circuit.Basic
import NightstreamFPrime.Spec.Compression.Akita.Replay.CodeSlot
import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30Challenges

open ProtogaLattice.Exec
open ProtogaLattice.Compression.Verifier (Challenges RingDraw)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Fair fair_slot fair_slots)

local notation "E" => Fq2 Memory.fieldModulus 2
abbrev Reply := Fin 2048 → Replay.CodeSlot E

theorem fair_first {R A B : Type} [Fintype R] [Fintype A] [Fintype B]
    {draw : R → A × B} (h : Fair draw) : Fair fun r => (draw r).1 :=
  h.map Prod.fst (size := Nat.card B) fun a =>
    Nat.card_congr
      { toFun := fun p => p.1.2
        invFun := fun b => ⟨(a, b), rfl⟩
        left_inv := fun ⟨⟨_, _⟩, eq⟩ => by subst eq; rfl
        right_inv := fun _ => rfl }

theorem fair_heads {R A B : Type} [Fintype R] [Fintype A] [Fintype B]
    {n : ℕ} {draw : R → Fin n → A × B} (h : Fair draw) :
    Fair fun r i => (draw r i).1 :=
  fair_first (h.equiv (Equiv.arrowProdEquivProdArrow (Fin n) (fun _ => A) (fun _ => B)))

theorem fair_pair {R A B C : Type} [Fintype R] [Fintype A] [Fintype B] [Fintype C]
    {n : ℕ} {draw : R → Fin n → C} (h : Fair draw) (e : C ≃ A × B) :
    Fair fun r i => (e (draw r i)).1 :=
  fair_heads (h.equiv (Equiv.arrowCongr (Equiv.refl _) e))

def fields {n : ℕ} (fit : n ≤ 2048) (reply : Reply) (i : Fin n) : E :=
  (reply (Fin.castLE fit i)).1

theorem fair_fields {n : ℕ} (fit : n ≤ 2048) : Fair (fields fit) :=
  fair_heads (fair_slots (Fin.castLE fit) (Fin.castLE_injective fit))

theorem fair_scalar : Fair fun r : Reply => (r 0).1 :=
  fair_first (fair_slot 0)

def pair : E ≃ Zq × Zq where
  toFun z := (z.re, z.im)
  invFun p := ⟨p.1, p.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

def ring : (Fin 4 → E) ≃ RingDraw E where
  toFun x := (x 0, x 1, x 2, x 3)
  invFun r := ![r.1, r.2.1, r.2.2.1, r.2.2.2]
  left_inv _ := by funext i; fin_cases i <;> rfl
  right_inv _ := rfl

variable (P : ProtogaLattice.Compression.Verifier.Params Zq E)

def width : ℕ := 4 + (P.lookups + (P.claims + P.claims + P.spanVars))

def unpack : (Fin (width P) → E) ≃ Challenges P :=
  (Fin.appendEquiv 4 _).symm.trans <| Equiv.prodCongr ring <|
    (Fin.appendEquiv P.lookups _).symm.trans <| Equiv.prodCongr (Equiv.refl _) <|
      (Fin.appendEquiv (P.claims + P.claims) P.spanVars).symm.trans <|
        Equiv.prodCongr (Fin.appendEquiv P.claims P.claims).symm (Equiv.refl _)

def challenges (fit : width P ≤ 2048) (reply : Reply) : Challenges P :=
  unpack P (fields fit reply)

theorem fair_challenges (fit : width P ≤ 2048) : Fair (challenges P fit) :=
  (fair_fields fit).equiv (unpack P)

def base (fit : P.lookups ≤ 2048) (reply : Reply) (i : Fin P.lookups) : Zq :=
  (fields fit reply i).re

theorem fair_base (fit : P.lookups ≤ 2048) : Fair (base P fit) :=
  fair_pair (fair_fields fit) pair

theorem exists_fair_challenges (lookups : P.lookups = 4) (claims : P.claims ≤ 32)
    (span : P.spanVars ≤ 30) : ∃ f : Reply → Challenges P, Fair f :=
  ⟨_, fair_challenges P (by unfold width; omega)⟩

theorem exists_fair_base (lookups : P.lookups = 4) :
    ∃ f : Reply → Fin P.lookups → Zq, Fair f :=
  ⟨_, fair_base P (by omega)⟩

#audit_axioms ProtogaLattice.Akita.K30Challenges.fair_first
#audit_axioms ProtogaLattice.Akita.K30Challenges.fair_heads
#audit_axioms ProtogaLattice.Akita.K30Challenges.fair_pair
#audit_axioms ProtogaLattice.Akita.K30Challenges.fair_fields
#audit_axioms ProtogaLattice.Akita.K30Challenges.fair_scalar
#audit_axioms ProtogaLattice.Akita.K30Challenges.fair_challenges
#audit_axioms ProtogaLattice.Akita.K30Challenges.fair_base
#audit_axioms ProtogaLattice.Akita.K30Challenges.exists_fair_challenges
#audit_axioms ProtogaLattice.Akita.K30Challenges.exists_fair_base

end ProtogaLattice.Akita.K30Challenges
