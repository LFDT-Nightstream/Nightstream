import W24Coupling
import W24FactoredRunGame

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open scoped BigOperators

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

abbrev K := Fq2 Memory.fieldModulus 2
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

abbrev R := Coupling.Answer K

def width (k : Fin 75) := if k.val = 0 then 22 else if k.val = 25 then 21 else 1

abbrev Words (k : Fin 75) := Fin (width k) → Zq × Zq

def coords : K ≃ Zq × Zq :=
  challengeDegreeTwo.coords.toEquiv.trans (QuadraticAlgebra.equivProd 2 0)

def scalar (r : R) := sample (Coord → CodeSlot K) K (view r)
def vector (n : ℕ) (r : R) := sample (Coord → CodeSlot K) (Fin n → K) (view r)

def read (k : Fin 75) (r : R) : Words k :=
  if width k = 1 then fun _ => coords (scalar r)
  else fun i => coords (vector (width k) r i)

theorem agrees (k : Fin 75) (r s : R) :
    read k r = read k s ↔
      if width k = 1 then scalar r = scalar s else vector (width k) r = vector (width k) s := by
  unfold read
  split
  next one =>
    exact ⟨fun eq => coords.injective (congrFun eq ⟨0, by omega⟩), fun eq => by rw [eq]⟩
  next =>
    exact ⟨fun eq => funext fun i => coords.injective (congrFun eq i), fun eq => by rw [eq]⟩

private theorem sampled {C : Type} [Fintype C] [Nonempty C]
    (ok : ∃ f : (Coord → CodeSlot K) → C, Fair f) :
    Fair fun r : R => sample (Coord → CodeSlot K) C (view r) := by
  apply (sample_fair ok).comp view (size := Nat.card (CodeSlot K))
  intro v
  exact Nat.card_congr {
    toFun := fun r => r.val none
    invFun := fun a => ⟨fun i => i.elim a v, rfl⟩
    left_inv := fun r => Subtype.ext (funext fun i => by
      cases i with
      | none => rfl
      | some j => exact congrFun r.property.symm j)
    right_inv := fun _ => rfl }

theorem fair (k : Fin 75) : Fair (read k) := by
  change Fair (fun r => read k r)
  unfold read Words
  by_cases h : width k = 1
  · simp only [ite_eq_left h]
    let zero : Fin (width k) := ⟨0, by omega⟩
    let single : K ≃ Words k := {
      toFun := fun x _ => coords x
      invFun := fun f => coords.symm (f zero)
      left_inv := coords.symm_apply_apply
      right_inv := fun f => funext fun i => by
        change coords (coords.symm (f zero)) = _
        rw [coords.apply_symm_apply, show zero = i by omega] }
    exact (sampled (C := K) exists_fair_field).equiv single
  · simp only [ite_eq_right h]
    have room : width k ≤ Fintype.card Coord := by
      rw [Fintype.card_fin]
      unfold width
      split_ifs <;> decide
    exact (sampled (C := Fin (width k) → K) (exists_fair_fields room)).equiv
      (Equiv.piCongrRight fun _ => coords)

theorem count (k : Fin 75) (a : Words k) :
    Nat.card {r // read k r = a} * Fintype.card (Words k) = Fintype.card R :=
  card_of_mass _ Fintype.card_pos ((fair k).mass_eq a)

theorem equal (k : Fin 75) (a b : Words k) :
    Nat.card {r // read k r = a} = Nat.card {r // read k r = b} :=
  Nat.eq_of_mul_eq_mul_right Fintype.card_pos ((count k a).trans (count k b).symm)

def emit (k : Fin 75) (x : R × Words k) := read k x.1

theorem fibres (k : Fin 75) (y : Words k) :
    Nat.card {x // emit k x = y} = Fintype.card R := by
  refine (Nat.card_congr (Equiv.prodSubtypeFstEquivSubtypeProd
    (p := fun r => read k r = y) (β := Words k))).trans ?_
  rw [Nat.card_prod, Nat.card_eq_fintype_card (α := Words k)]
  exact count k y

abbrev Y := (k : Fin 75) → Words k

theorem uniform (k : Fin 75) (f : Words k → ℝ) :
    (𝔼 x, f (emit k x)) = 𝔼 y, f y := expect_fibres _ (fibres k) f

theorem uniformAll (f : Y → ℝ) :
    (𝔼 x : (k : Fin 75) → R × Words k, f (fun k => emit k (x k))) = 𝔼 y, f y :=
  expect_coupled emit fibres f

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.agrees
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.fair
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.count
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.equal
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.fibres
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.uniform
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.uniformAll

end
end ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw
