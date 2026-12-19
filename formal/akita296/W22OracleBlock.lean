import W22MaskedCompiler
import W22MaskedLookup
import W22PrefixLaw

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Fresh24.W24Link.PrefixLaw (K)
open Native
open Native.Timeline (Stage stage)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic

noncomputable section

abbrev Block := PrefixLaw.Y × Coupling.Y

private def projectAt (n : ℕ) (x : TypedReply × Block) : Block :=
  if h : n < 71 then (PrefixLaw.update ⟨n, h⟩ (x.1, x.2.1), x.2.2)
  else if hi : n < 507 then (x.2.1, Coupling.update K ⟨n - 71, by omega⟩ (x.1, x.2.2))
  else x.2

variable {r : Early.Registered}

def project (key : Key r) (x : TypedReply × Block) : Block := projectAt key.rest.length x

theorem project_length (a b : Key r) (same : a.rest.length = b.rest.length) :
    project a = project b := congrArg projectAt same

theorem project_prefix (key : Key r) (x : TypedReply × Block) (i : Fin 71)
    (len : key.rest.length = i.val) : (project key x).1 i = PrefixLaw.read i x.1 := by
  rw [project, len, projectAt, dite_eq_left i.isLt]
  exact Function.update_self _ _ _

theorem project_opening (key : Key r) (x : TypedReply × Block) (i : Stage)
    (len : key.rest.length = stage i) : Coupling.Reads i x.1 ((project key x).2 i) := by
  have lo : 71 ≤ stage i := Nat.le_add_right _ _
  have hi : stage i < 507 := Nat.add_lt_add_left i.isLt 71
  rw [project, len, projectAt, dite_eq_right lo.not_gt, dite_eq_left hi]
  simp only [stage, Nat.add_sub_cancel_left, Fin.eta]
  exact Coupling.update_reads K i x.1 x.2.2

theorem project_fibres (key : Key r) (value : Block) :
    Nat.card {x // project key x = value} = Fintype.card TypedReply := by
  unfold project projectAt
  split_ifs with lo hi
  · refine (Nat.card_congr ?_).trans (PrefixLaw.update_fibres ⟨key.rest.length, lo⟩ value.1)
    exact {
      toFun := fun x => ⟨(x.1.1, x.1.2.1), congrArg Prod.fst x.2⟩
      invFun := fun x => ⟨(x.1.1, x.1.2, value.2), Prod.ext x.2 rfl⟩
      left_inv := fun x => Subtype.ext (Prod.ext rfl (Prod.ext rfl (congrArg Prod.snd x.2).symm))
      right_inv := fun _ => rfl }
  · refine (Nat.card_congr ?_).trans (Coupling.update_fibres K ⟨key.rest.length - 71, by omega⟩ value.2)
    exact {
      toFun := fun x => ⟨(x.1.1, x.1.2.2), congrArg Prod.snd x.2⟩
      invFun := fun x => ⟨(x.1.1, value.1, x.1.2), Prod.ext rfl x.2⟩
      left_inv := fun x => Subtype.ext (Prod.ext rfl (Prod.ext (congrArg Prod.fst x.2).symm rfl))
      right_inv := fun _ => rfl }
  · exact card_snd_fibre TypedReply value

end
end ProtogaLattice.Akita.W22.Short

#audit_axioms ProtogaLattice.Akita.W22.Short.project_length
#audit_axioms ProtogaLattice.Akita.W22.Short.project_prefix
#audit_axioms ProtogaLattice.Akita.W22.Short.project_opening
#audit_axioms ProtogaLattice.Akita.W22.Short.project_fibres
