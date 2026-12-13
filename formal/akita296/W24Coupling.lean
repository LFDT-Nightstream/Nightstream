import W24FieldCouplingWeight
import W24SparseCouplingScript

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Coupling

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Work.Law (Stage stage)
open scoped BigOperators

noncomputable section

inductive Kind where
  | sparse (level : Fin 7)
  | field (k : ℕ) (lo : 75 ≤ k) (hi : k < 568) (only : FieldCoupling.IsField k)

def Kind.position : Kind → ℕ
  | .sparse j => Work.start j
  | .field k .. => k

theorem Kind.position_injective : Function.Injective Kind.position := by
  have unique : ∀ i j, Work.start i = Work.start j → i = j := by decide
  rintro (i | ⟨k, _, _, h⟩) (j | ⟨l, _, _, g⟩) eq
  · exact congrArg Kind.sparse (unique i j eq)
  · exact (g i eq.symm).elim
  · exact (h j eq).elim
  · change k = l at eq
    subst l
    rfl

theorem classified (i : Stage) : ∃ c : Kind, c.position = stage i := by
  by_cases h : FieldCoupling.IsField (stage i)
  · exact ⟨.field (stage i) (Nat.le_add_right _ _) (Nat.add_lt_add_left i.isLt 75) h, rfl⟩
  · unfold FieldCoupling.IsField at h
    push Not at h
    obtain ⟨j, eq⟩ := h
    exact ⟨.sparse j, eq.symm⟩

def route (i : Stage) := (classified i).choose

theorem position (i : Stage) : (route i).position = stage i := (classified i).choose_spec

theorem sparse {i : Stage} {j : Fin 7} (at_ : stage i = Work.start j) :
    route i = .sparse j :=
  Kind.position_injective ((position i).trans at_)

theorem field (i : Stage) (only : FieldCoupling.IsField (stage i)) :
    route i = .field (stage i) (Nat.le_add_right _ _) (Nat.add_lt_add_left i.isLt 75) only :=
  Kind.position_injective (position i)

def Kind.Bytes : Kind → Type
  | .sparse j => SparseCoupling.BytesFor j
  | .field k .. => FieldCoupling.BytesFor k

instance (c : Kind) : Fintype c.Bytes := by cases c <;> unfold Kind.Bytes <;> infer_instance
instance (c : Kind) : Nonempty c.Bytes := by cases c <;> unfold Kind.Bytes <;> infer_instance

abbrev BytesFor (i : Stage) := (route i).Bytes
abbrev Y := (i : Stage) → BytesFor i
abbrev Answer (E : Type) := Option Coord → CodeSlot E

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] [Fintype E]

def Kind.emit : (c : Kind) → Answer E × c.Bytes → c.Bytes
  | .sparse j => SparseCoupling.emit E j
  | .field k lo hi only => FieldCoupling.emit E k lo hi only

def Kind.Reads {E : Type} [Field E] [Algebra Zq E] [Degree2 E] [Fintype E] :
    (c : Kind) → Answer E → c.Bytes → Prop
  | .sparse j => SparseCoupling.Reads j
  | .field k .. => FieldCoupling.Reads k

theorem Kind.fibres (c : Kind) (y : c.Bytes) :
    Nat.card {x // c.emit E x = y} = Fintype.card (Answer E) := by
  cases c with
  | sparse j => exact SparseCoupling.fibres E j y
  | field k lo hi only => exact FieldCoupling.fibres E k lo hi only y

theorem Kind.reads (c : Kind) (reply : Answer E) (u : c.Bytes) :
    c.Reads reply (c.emit E (reply, u)) := by
  cases c with
  | sparse j => exact SparseCoupling.reads E j reply u
  | field k lo hi only => exact FieldCoupling.reads E k lo hi only reply u

def emit (i : Stage) := (route i).emit E

def Reads {E : Type} [Field E] [Algebra Zq E] [Degree2 E] [Fintype E] (i : Stage)
    (reply : Answer E) (u : BytesFor i) : Prop := (route i).Reads reply u

theorem fibres (i : Stage) (y : BytesFor i) :
    Nat.card {x // emit E i x = y} = Fintype.card (Answer E) :=
  Kind.fibres E (route i) y

theorem reads (i : Stage) (reply : Answer E) (u : BytesFor i) :
    Reads i reply (emit E i (reply, u)) := Kind.reads E (route i) reply u

theorem uniform (i : Stage) (f : BytesFor i → ℝ) :
    (𝔼 x, f (emit E i x)) = 𝔼 y, f y := expect_fibres _ (fibres E i) f

theorem uniformAll (f : Y → ℝ) :
    (𝔼 x : (i : Stage) → Answer E × BytesFor i, f (fun i => emit E i (x i))) = 𝔼 y, f y :=
  expect_coupled (emit E) (fibres E) f

/-- Fixed response space for Replay.simulate_law_hash. Only the selected stage is replaced. -/
def update (i : Stage) (x : Answer E × Y) : Y :=
  Function.update x.2 i (emit E i (x.1, x.2 i))

theorem update_reads (i : Stage) (reply : Answer E) (u : Y) :
    Reads i reply (update E i (reply, u) i) := by
  rw [update, Function.update_self]
  exact reads E i reply (u i)

theorem update_fibres (i : Stage) (y : Y) :
    Nat.card {x // update E i x = y} = Fintype.card (Answer E) := by
  refine (Nat.card_congr ?_).trans (fibres E i (y i))
  refine {
    toFun := fun x => ⟨(x.val.1, x.val.2 i), (Function.update_eq_iff.mp x.property).1⟩
    invFun := fun x => ⟨(x.val.1, Function.update y i x.val.2), ?_⟩
    left_inv := fun x => ?_
    right_inv := fun x => ?_ }
  · simp only [update, Function.update_self, Function.update_idem, x.property, Function.update_eq_self]
  · refine Subtype.ext (Prod.ext rfl ?_)
    change Function.update y i (x.val.2 i) = x.val.2
    exact Function.update_eq_iff.mpr ⟨rfl, fun j ne => (Function.update_eq_iff.mp x.property).2 j ne |>.symm⟩
  · exact Subtype.ext (Prod.ext rfl (Function.update_self _ _ _))

theorem update_uniform (i : Stage) (f : Y → ℝ) :
    (𝔼 x, f (update E i x)) = 𝔼 y, f y := expect_fibres _ (update_fibres E i) f

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.position
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.sparse
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.field
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.fibres
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.uniform
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.uniformAll
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.update_reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.update_fibres
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.update_uniform

end
end ProtogaLattice.Akita.Fresh24.W24Link.Coupling
