import W24OraclePages
import W24PrefixLawPath

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal

open ProtogaLattice.Exec
open NightstreamFPrime.Spec.Compression.Akita
open W24Link
open Work.Law (Stage stage)
open Starstream (Oracle)
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

local notation "K" => PrefixLaw.K
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

inductive Draw
  | early (k : Fin 75)
  | opening (i : Stage)
  | endOfProof

def Draw.Values : Draw → Type
  | .early k => PrefixLaw.Words k
  | .opening i => Coupling.BytesFor i
  | .endOfProof => Unit

instance (d : Draw) : Fintype d.Values := by cases d <;> unfold Draw.Values <;> infer_instance
instance (d : Draw) : Nonempty d.Values := by cases d <;> unfold Draw.Values <;> infer_instance

def Draw.emit : (d : Draw) → Ideal.Reply × d.Values → d.Values
  | .early k => PrefixLaw.emit k
  | .opening i => Coupling.emit K i
  | .endOfProof => Prod.snd

theorem Draw.fibres (d : Draw) (y : d.Values) :
    Nat.card {x // d.emit x = y} = Fintype.card Ideal.Reply := by
  cases d with
  | early k => exact PrefixLaw.fibres k y
  | opening i => exact Coupling.fibres K i y
  | endOfProof => exact Replay.Simulate.card_snd_fibre Ideal.Reply y

def Draw.initial : (d : Draw) → d.Values → Ideal.Reply
  | .early k => PrefixLaw.representative k
  | _ => fun _ => Classical.arbitrary Ideal.Reply

variable {Id : Type}

def draw (a : Key Id) : Draw :=
  if h : a.rest.length < 75 then .early ⟨a.rest.length, h⟩
  else if last : a.rest.length < 568 then .opening ⟨a.rest.length - 75, by omega⟩
  else .endOfProof

theorem early (sub : Submission Id) (k : Fin 75) : draw (request sub k.val) = .early k := by
  have h := k.isLt
  simp [draw, rank sub (show k.val ≤ 568 by omega), h]

theorem suffix_tag (sub : Submission Id) (i : Stage) : draw (request sub (stage i)) = .opening i := by
  have h : stage i < 568 := Nat.add_lt_add_left i.isLt 75
  simp [draw, rank sub h.le, h, show ¬ stage i < 75 from Nat.not_lt.mpr (Nat.le_add_right _ _)]
  exact Fin.ext (Nat.add_sub_cancel_left _ _)

abbrev Values (a : Key Id) := (draw a).Values
abbrev Source (Id : Type) := Adaptive.Table (Values (Id := Id))
def emit (a : Key Id) := (draw a).emit

def initial (fs : Source Id) : Oracle Id := fun a => (draw a).initial (fs a)

def stream (fs : Source Id) (sub : Submission Id) (i : Stage) : Coupling.BytesFor i :=
  cast (congrArg Draw.Values (suffix_tag sub i)) (fs (request sub (stage i)))

def feed (aux : Source Id) (table : Oracle Id) := Adaptive.Run.feed emit aux table

private theorem early_read {d : Draw} {k : Fin 75} (eq : d = .early k) (r : Ideal.Reply) (u : d.Values) :
    PrefixLaw.read k (d.initial (d.emit (r, u))) = PrefixLaw.read k r := by
  subst d
  exact PrefixLaw.read_representative k _

private theorem reads_of_opening {d : Draw} {i : Stage} (eq : d = .opening i)
    (r : Ideal.Reply) (u : d.Values) :
    Coupling.Reads i r (cast (congrArg Draw.Values eq) (d.emit (r, u))) := by
  subst d
  exact Coupling.reads K i r u

theorem read_stream (sub : Submission Id) (aux : Source Id) (table : Oracle Id) (i : Stage) :
    Coupling.Reads i (table (request sub (stage i))) (stream (feed aux table) sub i) :=
  reads_of_opening (suffix_tag sub i) _ (aux (request sub (stage i)))

theorem same (sub : Submission Id) (aux : Source Id) (table : Oracle Id) :
    PrefixLaw.Same (frame sub (initial (feed aux table))) (frame sub table) := by
  constructor
  · intro k le
    exact (wire sub _ (by omega : k ≤ 568)).trans (wire sub _ (by omega : k ≤ 568)).symm
  · intro k
    have h := k.isLt
    exact ⟨_, _, reply sub _ (by omega : k.val < 568), reply sub _ (by omega : k.val < 568),
      early_read (early sub k) _ _⟩

theorem same_wires (sub : Submission Id) (a b : Oracle Id) :
    (frame sub a).wire = (frame sub b).wire := by
  funext k
  by_cases le : k ≤ 568
  · exact (wire sub a le).trans (wire sub b le).symm
  · cases k with
    | zero => omega
    | succ k =>
      have empty (t : Oracle Id) : (frame sub t).rest[k]? = none :=
        List.getElem?_eq_none (by rw [complete]; omega)
      rw [Extract.Prefix.wire, Extract.Prefix.wire, empty, empty]
      rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Draw.fibres
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.early
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.suffix_tag
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.read_stream
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.same
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.same_wires

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal
