import K30FreshCapacity
import K30FreshDomain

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

namespace Domain

variable {Root Proof K : Type} {m : ℕ} [Field K]
  (D : Domain Root Proof K m) (C : Test Root Proof) (a : Application) (seed : List UInt8)

structure Space where
  field : K ↪ Cube 128
  root : D.curve.Root ↪ Cube (2 ^ 16)
  link : D.curve.Link ↪ Cube (2 ^ 16)
  small : m ≤ 3 * 2 ^ 16

abbrev TypesAt := augmented (D.acc 0) C a seed

def strip (i : Input (D.TypesAt C a seed)) : Input (a.lane seed).types :=
  ⟨i.key, i.iteration, i.z0, i.zi, i.running.1, i.fresh, i.witness, i.proof.1⟩

abbrev Extra := Curve.State K m × Receipt Root Proof × D.curve.Certificate

def extra (i : Input (D.TypesAt C a seed)) : D.Extra :=
  (i.running.2, i.proof.2)

theorem strip_extra {i j : Input (D.TypesAt C a seed)}
    (base : D.strip C a seed i = D.strip C a seed j)
    (more : D.extra C a seed i = D.extra C a seed j) : i = j := by
  rcases i with ⟨_, _, _, _, ⟨_, _⟩, _, _, ⟨_, _⟩⟩
  rcases j with ⟨_, _, _, _, ⟨_, _⟩, _, _, ⟨_, _⟩⟩
  simp only [strip] at base
  simp only [extra] at more
  obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ := base
  obtain ⟨rfl, rfl⟩ := more
  rfl

abbrev Digits := Fin 12000000 → Fin 3

variable (space : D.Space) (digest : Digest (D.acc 0) C a seed)

def store (i : Input (D.TypesAt C a seed)) (digits : Digits) : Capacity.W :=
  Capacity.pack D.curve ⟨D.encode, D.injective⟩ space.field space.root space.link space.small
    (D.extra C a seed i, digits)

theorem store_injective {i j : Input (D.TypesAt C a seed)} {u v : Digits}
    (eq : D.store C a seed space i u = D.store C a seed space j v) :
    D.extra C a seed i = D.extra C a seed j ∧ u = v :=
  Prod.mk.inj ((Capacity.pack D.curve ⟨D.encode, D.injective⟩ space.field space.root
    space.link space.small).injective eq)

def staticScheme : Scheme (D.TypesAt C a seed) :=
  scheme (D.acc 0) C a seed digest 0

def step (io : Input (D.TypesAt C a seed) × Output (D.TypesAt C a seed)) : Prop :=
  io.1.iteration + 1 < Params.v1Modulus ∧ (D.staticScheme C a seed digest).Transition io.1 io.2

theorem independent (M : Mask (Cube m) K) (h : Oracle Root Proof) :
    scheme (D.acc M) C a seed digest h = D.staticScheme C a seed digest := rfl

theorem readback_of_injective (someStep : ∃ x, D.step C a seed digest x)
    (write : Input (D.TypesAt C a seed) → Capacity.W)
    (inj : ∀ x y, D.step C a seed digest x → D.step C a seed digest y →
      write x.1 = write y.1 → x.1 = y.1) :
    ∃ read : Decoder (D.acc 0) C a seed, ∀ x, D.step C a seed digest x →
      read (write x.1).val = x := by
  let W := {x // D.step C a seed digest x}
  let toWitness : W → (D.TypesAt C a seed).FreshWitness := fun x => (write x.val.1).val
  have mono : Function.Injective toWitness := by
    rintro ⟨⟨i, o⟩, hi⟩ ⟨⟨j, q⟩, hj⟩ eq
    have same : i = j := inj _ _ hi hj (Subtype.ext eq)
    subst j
    exact Subtype.ext (Prod.ext rfl
      ((D.staticScheme C a seed digest).transition_unique hi.2 hj.2))
  let : Nonempty W := ⟨⟨_, someStep.choose_spec⟩⟩
  refine ⟨fun w => (Function.invFun toWitness w).val, fun x hx => ?_⟩
  exact congrArg Subtype.val (Function.leftInverse_invFun mono (⟨x, hx⟩ : W))

end Domain

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.Space
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.TypesAt
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.strip
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.Extra
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.extra
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.strip_extra
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.Digits
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.store
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.store_injective
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.staticScheme
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.step
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.independent
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.readback_of_injective
