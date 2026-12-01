import tests.PremiseAudit

/-! The premise lines of one theorem with a binder for each kind of type that can hold a proof,
and of binders that hold none. -/

set_option autoImplicit false

namespace PremiseCases

structure Held where
  size : Nat
  positive : 0 < size

structure Deep₁ where
  held : Held

structure Deep₂ where
  deep : Deep₁

structure Deep₃ where
  deep : Deep₂

structure Deep₄ where
  deep : Deep₃

structure Deep₅ where
  deep : Deep₄

inductive Choice
  | none
  | some (held : Held)

inductive Tree
  | leaf
  | node (children : List Tree) (value : Nat)

def Selected : Bool → Type
  | true => Held
  | false => Unit

def Hidden : Type := Held × Nat

class Shaped (α : Type) where
  positive : ∀ _ : α, 0 < 1

theorem kinds {α : Type} [Shaped α] [DecidableEq α] (_pair : Held × Nat)
    (_family : Nat → Nat × Held) (_hidden : Hidden) (_deep : Deep₅) (_list : List Held)
    (_lists : Option (List Held)) (_array : Array Held) (_below : {n : Nat // n < 3})
    (_choice : Choice) (_selected : (b : Bool) → Selected b) (_domain : Array (Fin 3) → Quot
      fun _ _ : {n : Nat // n < 3} => True) (_abstract : α → List α)
    (_data : Nat × List (Option (Fin 3 × String))) (_tree : Tree) (_input : Held → Nat)
    (_predicate : Held → Prop) : True := trivial

def expected : List (String × String) := [
  ("inst.positive", "LT.lt"), ("_pair.fst.positive", "LT.lt"), ("_family.snd.positive", "LT.lt"),
  ("_hidden.fst.positive", "LT.lt"), ("_deep.deep.deep.deep.deep.held.positive", "LT.lt"),
  ("_list.*", "PremiseCases.Held"), ("_lists.*", "List"), ("_array.*", "PremiseCases.Held"),
  ("_below.property", "LT.lt"), ("_choice.*", "PremiseCases.Choice"),
  ("_selected.*", "PremiseCases.Selected"), ("_domain.*", "Quot")]

open Lean Elab Command in
run_cmd do
  let lines ← liftTermElabM <| PremiseCensus.premiseLines .anonymous ``kinds
  let wanted := expected.map fun (label, head) => s!"PremiseCases.kinds\t{label}\t{head}"
  unless lines.toList == wanted do throwError "{lines.toList} is not {wanted}"

end PremiseCases
