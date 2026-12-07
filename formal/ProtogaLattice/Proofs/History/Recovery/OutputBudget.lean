import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Work
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-! # Minimum output required for false acceptance by the kind-14 verifier -/

namespace ProtogaLattice.Exec.IVC.Kind14OutputBudget
open Protocols.IVC AdaptiveFoldGame Kind14History LaneCost Kind14Verifier
attribute [local instance] Circuit.fact_nonSquare_v1

set_option maxRecDepth 100000 in
theorem encoded_length (key : KeyInput) (p : Kind14File.Proof key.lane) :
    (Kind14File.encode key.lane (by decide) (liveWidth key) p).length = 30549 + 512 * (liveWidth key).val := by
  rw [Kind14File.encode, List.length_append, (Kind14File.body ..).size]
  change 5 + (15824 + (32 + (32 + (8704 + (5952 + (liveWidth key).val * 512))))) = _
  rw [Nat.mul_comm (liveWidth key).val]
  omega

theorem accepted_length (key : KeyInput) (steps : UInt32) (start finish : List (Fin Params.v1Modulus))
    (file : List UInt8) (accepted : verifyV1 key steps start finish (some file) = some ()) :
    file.length = 30549 + 512 * (liveWidth key).val := by
  obtain ⟨_,_,p,_,_,wire,_⟩ := (acceptsV1 ..).mp accepted
  cases p with
  | none => exact wire.elim
  | some proof => exact wire.1 ▸ encoded_length key proof

private theorem argument_length (v : Kind14Arguments.Arguments) (file : List UInt8) (present : v.file = some file) :
    32 * (file.length * 8 + 1) + 31 ≤ (Kind14Arguments.encoding.encode v).length := by
  let opt := (CanonicalStageWire.optional Kind14Arguments.bytes).encode v.file
  have width : opt.length = file.length * 8 + 1 := by
    dsimp only [opt]
    rw [present]
    change (true :: seedBits file).length = _
    rw [List.length_cons,seedBits_length]
  change _ ≤ (FoldProjectionMachine.frame (FoldProjectionMachine.frame (FoldProjectionMachine.frame
    (FoldProjectionMachine.frame (FoldProjectionMachine.frame opt _) _) _) _) _).length
  simp only [FramedMSIS.frame_length,width]
  omega

theorem false_file_length (seed : List UInt8) (out : List Bool) (bad : Kind14Work.falseFile seed out) :
    8205980991 ≤ out.length := by
  obtain ⟨z,s,rfl,read,accepted,absent⟩ := bad
  have present := Kind14Work.file_present s z accepted absent
  obtain ⟨file,hasFile⟩ := Option.isSome_iff_exists.mp present
  rw [hasFile] at accepted
  have size := accepted_length _ _ _ _ file accepted
  obtain ⟨v,rfl,hv⟩ := (Kind14Arguments.decode_iff ..).mp read
  have eqFile := (Kind14Arguments.check_iff ..).mp hv
  have written := argument_length v file (eqFile.2.2.2.2.2.2.2.2.symm.trans hasFile)
  have minimum : 62547 ≤ (liveWidth (s.key z)).val := by
    change 62547 ≤ (41*(97635-1) + spanLanes 41 s.app.spans + 64 - 1)/64
    omega
  omega

theorem work_floor (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    (⨅ w : {w : ℕ // ∃ p, fits w p ∧ target * 8205980991 ≤ (meanOutputBudget p 256 : ℚ)}, (w.val : ℕ∞)) ≤
      Kind14Work.workFactor fits target :=
  output_work_floor _ 8205980991 (by decide) false_file_length fits target

end ProtogaLattice.Exec.IVC.Kind14OutputBudget
