import W22DirectPath
import W22Coupling

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.W22.PrefixLaw

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Fresh24.W24Link.PrefixLaw (K R scalar vector)
open private Fresh24.W24Link.PrefixLaw.sampled from W24PrefixLaw
open Automatic.Authorized.DirectReplay (ofAnswers ofReplies answer Replies Draws File)
open private Automatic.Authorized.DirectReplay.stage_causal from W22DirectPath
open Exec
open scoped BigOperators

attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic

noncomputable section

def width (i : Fin 71) := if i = 0 then 21 else if i = 24 then 20 else 1

theorem bounds (i : Fin 71) : 0 < width i ∧ width i ≤ Fintype.card Coord := by
  rw [Fintype.card_fin]
  unfold width
  split_ifs <;> decide

abbrev Words (i : Fin 71) := Fin (width i) → K
abbrev Y := (i : Fin 71) → Words i

def read (i : Fin 71) (r : R) : Words i :=
  if width i = 1 then fun _ => scalar r else vector (width i) r

def elem (i : Fin 71) (xs : Words i) (n : ℕ) := xs ⟨n % width i, Nat.mod_lt _ (bounds i).1⟩

theorem read_elem (i : Fin 71) (r : R) : elem i (read i r) = answer i r := by
  by_cases a : i = 0
  · subst i
    rfl
  by_cases b : i = 24
  · subst i
    rfl
  funext n
  simp [elem, read, Automatic.Authorized.DirectReplay.answer, width, a, b]

theorem fair (i : Fin 71) : Fair (read i) := by
  change Fair (fun r => read i r)
  unfold read Words
  by_cases h : width i = 1
  · simp only [ite_eq_left h]
    let z : Fin (width i) := ⟨0, by omega⟩
    let single : K ≃ Words i := {
      toFun := fun x _ => x
      invFun := fun f => f z
      left_inv := fun _ => rfl
      right_inv := fun f => funext fun j => congrArg f (by omega : z = j) }
    exact (Fresh24.W24Link.PrefixLaw.sampled (C := K) exists_fair_field).equiv single
  · simp only [ite_eq_right h]
    exact Fresh24.W24Link.PrefixLaw.sampled (C := Fin (width i) → K) (exists_fair_fields (bounds i).2)

def update (i : Fin 71) (x : R × Y) : Y := Function.update x.2 i (read i x.1)

theorem update_fibres (i : Fin 71) (y : Y) :
    Nat.card {x // update i x = y} = Fintype.card R := by
  have size : Nat.card {x : R × Words i // read i x.1 = y i} = Fintype.card R := by
    refine (Nat.card_congr (Equiv.prodSubtypeFstEquivSubtypeProd
      (p := fun r => read i r = y i) (β := Words i))).trans ?_
    rw [Nat.card_prod, Nat.card_eq_fintype_card (α := Words i)]
    exact card_of_mass _ Fintype.card_pos ((fair i).mass_eq _)
  refine (Nat.card_congr ?_).trans size
  refine {
    toFun := fun x => ⟨(x.val.1, x.val.2 i), (Function.update_eq_iff.mp x.property).1⟩
    invFun := fun x => ⟨(x.val.1, Function.update y i x.val.2), ?_⟩
    left_inv := fun x => ?_
    right_inv := fun x => Subtype.ext (Prod.ext rfl (Function.update_self _ _ _)) }
  · simp only [update, Function.update_idem, x.property, Function.update_eq_self]
  · refine Subtype.ext (Prod.ext rfl ?_)
    change Function.update y i (x.val.2 i) = x.val.2
    exact Function.update_eq_iff.mpr ⟨rfl, fun j ne => (Function.update_eq_iff.mp x.property).2 j ne |>.symm⟩

theorem uniform (i : Fin 71) (f : Y → ℝ) :
    (𝔼 x, f (update i x)) = 𝔼 y, f y := expect_fibres _ (update_fibres i) f

def decode (y : Y) := ofAnswers fun i => elem i (y i)

theorem decoded (y : Y) (r : Replies) (same : ∀ i, y i = read i (r i)) :
    decode y = ofReplies r :=
  congrArg ofAnswers (funext fun i => by rw [same, read_elem])

def cells (f : File) (h : f.main.1.val = 22) (y : Y) (i : Fin 71) : Fin 4 → BodyCodec.StageCell :=
  cellsFrom (Automatic.Authorized.DirectReplay.stage f (decode y) h i) 0

theorem causal (f : File) (h : f.main.1.val = 22) (y u : Y) (i : Fin 71)
    (same : ∀ j, j < i → y j = u j) : cells f h y i = cells f h u i :=
  Automatic.Authorized.DirectReplay.stage_causal f h i fun j lt => congrArg (elem j) (same j lt)

end
end ProtogaLattice.Akita.W22.PrefixLaw

#audit_axioms ProtogaLattice.Akita.W22.PrefixLaw.uniform
#audit_axioms ProtogaLattice.Akita.W22.PrefixLaw.decoded
#audit_axioms ProtogaLattice.Akita.W22.PrefixLaw.causal
