import ProtogaLattice.Implementation.Machines.Tapes.PhysicalTapeFanout
import ProtogaLattice.Implementation.Machines.Tapes.FanoutCost
import ProtogaLattice.Proofs.History.Extraction.Physical.ExtractorReplay

/-!
# Computing the parent record and extractor answer on one child tape
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalChildFanout

open Protocols.IVC PhysicalRecursiveStage Turing

def pairEncoding {α β : Type} (left : Encoding α) (right : Encoding β) :
    Encoding (α × β) where
  encode x := FoldProjectionMachine.frame (left.encode x.1) (right.encode x.2)
  decode bs := ((StageProduct.product right left).decode bs).map Prod.swap
  canonical bs x := by
    rcases x with ⟨a,b⟩
    constructor
    · intro h
      obtain ⟨⟨c,d⟩,dec,eq⟩ := Option.map_eq_some_iff.mp h
      cases eq
      exact (StageProduct.product right left).canonical bs (c,d) |>.mp dec
    · intro h
      have dec := (StageProduct.product right left).canonical bs (b,a) |>.mpr h
      simp [dec]

noncomputable def profile (p q : MachineProfile) : MachineProfile :=
  PhysicalTapeFanoutCost.profile p q (p.control + q.control + 62)
    (1+2*p.control) (1+2*q.control) 6 13

theorem pair {τ α β : Type} [Fintype τ] {p q : MachineProfile}
    {input : Encoding τ} {left : Encoding α} {right : Encoding β}
    {f : τ → α} {g : τ → β} (L : TapeMachine p input left f) (R : TapeMachine q input right g) :
    Nonempty (TapeMachine (profile p q) input (pairEncoding left right) (fun t => (f t,g t))) := by
  let tm := PhysicalTapeFanout.machine L.machine R.machine
  let steps (t : τ) := L.steps t + R.steps t + 2*(input.encode t).length +
    2*(left.encode (f t)).length + 2*(right.encode (g t)).length + 9
  refine ⟨PhysicalTapeFanoutCost.certify (combine := Prod.mk) L R tm ?_ _ _ _ _ _ ?_ steps ?_ ?_⟩
  · intro k
    rcases k with k | (k | k)
    · exact L.finiteAlphabet k
    · exact R.finiteAlphabet k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · dsimp only [tm]
    rw [PhysicalTapeFanout.control]
    exact Nat.add_le_add_right (Nat.add_le_add L.control R.control) _
  · intro t
    obtain ⟨l⟩ := L.computes t
    obtain ⟨r⟩ := R.computes t
    have h := PhysicalTapeFanout.outputs L.machine R.machine l r
    change Nonempty (TM2OutputsInTime tm.tm ((machineInput (input.encode t) []).map id)
      (some ((FoldProjectionMachine.frame (left.encode (f t)) (right.encode (g t))).map id)) (steps t))
    rw [List.map_id,List.map_id]
    have len : (machineInput (input.encode t) []).length = (input.encode t).length+1 := by
      simp [machineInput]
    have time : steps t = L.steps t + R.steps t + 2*(machineInput (input.encode t) []).length +
        2*(left.encode (f t)).length + 2*(right.encode (g t)).length + 7 := by
      dsimp [steps]
      omega
    rw [time]
    exact h
  · exact PhysicalTapeFanoutCost.linear_scan_cost L R steps 2 2 2 9 (fun _ => le_rfl)

noncomputable def childProfile (p ext : MachineProfile) : MachineProfile :=
  profile (StageProduct.parentProfile p) (PhysicalExtractorReplay.profile ext)

theorem child_pair {T : Types} {p ext : MachineProfile} (wire : StageWire T) (st : State T)
    (tape : Encoding st.Tape) (k : ℕ) (M : PhysicalRecursiveStage.Machine ext wire st tape k)
    (ready : StageAt p wire st tape) :
    Nonempty (TapeMachine (childProfile p ext) (childTape tape k) (pairEncoding wire.stage wire.opening)
      (fun u => ((st.claim u.1,st.pending u.1),M.answer u.1 u.2))) := by
  obtain ⟨l⟩ := parent wire st tape k ready
  obtain ⟨r⟩ := PhysicalExtractorReplay.child_answer M
  exact pair l r

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalChildFanout
