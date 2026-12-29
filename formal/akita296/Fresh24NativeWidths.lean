import Fresh24Framing

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.NativeWidths
open ProtogaLattice.Compression.Akita.Replay

def returns : Array Nat := #[0,32,48,64,80,96,112,128,152,168,184,200,216,232,248,264,280,296,312,328,344,360,376,392,408]

private def agrees : Op → Bool
  | .challenge _ count => returns[count]? == some (poolBytes (2 * count))
  | _ => true

private theorem skeleton_checked : (skeleton (layout24 0 0)).all agrees = true := by decide +kernel

theorem all_field_widths {zMax rice : Nat} {plan : Array Run} {ops : Array Op}
    (generated : script (layout24 zMax rice) plan = .ok ops) {key : Key} {count : Nat}
    (present : Op.challenge key count ∈ ops.toList) :
    returns[count]? = some (poolBytes (2 * count)) := by
  have checked := List.all_eq_true.mp skeleton_checked
  have erased : ops.toList.map Op.erase = skeleton (layout24 0 0) := by rw [script_erase generated]; rfl
  have member := List.mem_map_of_mem (f := Op.erase) present
  rw [erased] at member
  simpa [Op.erase, agrees] using checked _ member

def candidate (word : UInt64) : UInt64 :=
  if word < 18446744073709551557 then word else 18446744073709551615

theorem candidate_eq (word : UInt64) :
    candidate word = ((Fq.ofWord? word).map Fq.word).getD 18446744073709551615 := by
  unfold candidate Fq.ofWord?
  have eq : word < 18446744073709551557 ↔ word.toNat < ProtogaLattice.Compression.Akita.fieldModulus := by
    change word.toNat < UInt64.toNat 18446744073709551557 ↔ _
    rfl
  by_cases h : word < 18446744073709551557
  · simp [h, eq.mp h]
  · have hn : ¬word.toNat < ProtogaLattice.Compression.Akita.fieldModulus := fun hlt => h (eq.mpr hlt)
    simp [h, hn]

#audit_axioms ProtogaLattice.Akita.Fresh24.NativeWidths.candidate_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.NativeWidths.all_field_widths
end ProtogaLattice.Akita.Fresh24.NativeWidths
