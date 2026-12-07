import ProtogaLattice.Implementation.Folding.Lane.Verifier.PrefixTable
import ProtogaLattice.Implementation.Folding.Lane.Verifier.WireSize

/-!
# Charging the finite verifier table and all excess proof bytes
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.VerifierTableCost

open Protocols.IVC VerifierPrefixTable

def wire (c : Check) := c.bytes c.1.lane.pp

noncomputable def lookup (p : Prefix 31048) : List UInt8 := by
  classical
  exact if h : ∃ c : Check, takePrefix 31048 (wire c) = p then h.choose.output else [0]

theorem lookup_eq (agree : ∀ a b : Check, (wire a).take 31048 = (wire b).take 31048 → a.output = b.output)
    (c : Check) : lookup (takePrefix 31048 (wire c)) = c.output := by
  classical
  have atKey : ∃ a : Check, takePrefix 31048 (wire a) = takePrefix 31048 (wire c) := ⟨c,rfl⟩
  rw [lookup,dite_eq_left atKey]
  exact agree _ c (congrArg Subtype.val atKey.choose_spec)

noncomputable def control := controlSize (program lookup).tm

theorem excess {steps size message : ℕ} (cost : steps ≤ size+1) (header : size ≤ 25095+message) :
    steps ≤ 31048 + (message-5952) := by omega

theorem on_input {α β : Type} {control : ℕ} {input output : α → List UInt8} {steps : α → ℕ}
    (run : computesWithin control input output steps) (f : β → α) (limit : β → ℕ)
    (budget : ∀ b, steps (f b) ≤ limit b) :
    computesWithin control (fun b => input (f b)) (fun b => output (f b)) limit := by
  obtain ⟨m,finite,size,runs⟩ := run
  refine ⟨m,finite,size,fun b => ?_⟩
  obtain ⟨r⟩ := runs (f b)
  exact ⟨{r with steps_le_m := r.steps_le_m.trans (budget b)}⟩

theorem online (agree : ∀ a b : Check, (wire a).take 31048 = (wire b).take 31048 → a.output = b.output) :
    computesWithin control wire Check.output (fun c => 31048 + (c.2.message.length - 5952)) := by
  have run := on_input (time lookup) wire (fun c => 31048 + (c.2.message.length - 5952))
    (fun c => excess le_rfl (VerifierWireSize.length_le c))
  simpa only [control,id_eq,lookup_eq agree] using run

end ProtogaLattice.Exec.IVC.LaneCost.VerifierTableCost
