import BindingPlan
import scripts.Create.StarstreamSource

open ProtogaLattice.Exec Memory
open ProtogaLattice.Protocols.Memory (Geometry OpSlot PortAccess)
open CreateHistory.JointCircuit Lowering Starstream

namespace JointBridge.Ports

open private dataFits encodes from BindingModel
open private Encoded from BindingPlan
open private opStart access_length from scripts.Create.JointRefinement
open private Plan Plan.bases shape view restore portsOf port_at from scripts.Create.Starstream

variable {l : Layout} {n : Nat}

private def checkPorts (_p : Plan l n) (ρ : Nat → Nat) (slots : List (List Nat)) : Bool :=
  l.geometry.addrWidth == 13 && l.slots == slots.length &&
    (List.range l.slots).all fun j => (List.range 80).all fun k =>
      ρ (112*j + k) == AppView.slotStart (shape l n) + j * Words.opWords l.geometry + k

private theorem encodes_of_words {g : Geometry} {v : Memory.Env} {op : Option PortAccess}
    {j : Nat} (width : g.addrWidth = 13)
    (words : ∀ k < 80, v (112*j + k) = (encodeOp g (Joint.publicSlot op) 0).word k)
    (fits : ∀ x ∈ op, dataFits x) : encodes v j op := by
  refine ⟨words 0 (by decide), words 1 (by decide), words 2 (by decide), ?_, ?_, ?_, fits⟩
  all_goals
    intro k
    rw [Nat.add_assoc, words _ (by omega)]
    simp only [OpSlotBits.word, encodeOp, natBits]
    split_ifs <;> first | omega | (congr 2; omega)

private theorem ports_encoded (p : Plan l n) (ρ : Nat → Nat) (slots : List (List Nat))
    (z : Memory.Env) (ok : checkPorts p ρ slots = true) :
    Encoded ((view l n z (restore (Plan.bases p) z)).env ∘ ρ) slots (portsOf l z) := by
  simp only [checkPorts, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at ok
  obtain ⟨⟨width, count⟩, mapped⟩ := ok
  refine ⟨by rw [portsOf, List.length_map, Joint.slots, List.length_map, access_length, count], ?_⟩
  intro j hj
  have lt : j < l.slots := count.symm ▸ hj
  apply encodes_of_words width
  · intro k hk
    have word : k < Words.opWords l.geometry := by
      unfold Words.opWords Geometry.opWidth
      omega
    rw [Function.comp_apply, mapped j lt k hk]
    exact AppView.env_op _ ⟨j, lt⟩ word
  · rw [portsOf, port_at _ _ _ _ _ _ lt]
    have fits := ((Slot.columns l.geometry (opStart l + j*l.slotWidth)).values z).decode_fits
    unfold OpSlot.Fits at fits
    rw [width] at fits
    intro x hx
    rw [OpSlot.port, Option.mem_def] at hx
    split at hx
    · contradiction
    · cases Option.some.inj hx
      exact ⟨fits.1, fits.2.1, fits.2.2.1⟩

#print axioms ports_encoded

end JointBridge.Ports
