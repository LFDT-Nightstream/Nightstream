import ProtogaLattice.Proofs.History.Recovery.OutputBudget

/-! # Size of a framed kind-14 submission with both endpoints and all application fields -/

namespace ProtogaLattice.Exec.IVC.Kind14OutputBudget
open Protocols.IVC AdaptiveFoldGame Kind14History LaneCost Kind14Verifier Kind14Arguments
open FoldProjectionMachine (frame)
open CanonicalStageWire (list listBody nat)
attribute [local instance] Circuit.fact_nonSquare_v1

private theorem list_size {α : Type} (a : Encoding α) (xs : List α) :
    ((list a).encode xs).length = 2 * xs.length + 1 + (listBody a xs).length := by
  change (frame (List.replicate xs.length true) _).length = _
  rw [FramedMSIS.frame_length,List.length_replicate]

private theorem endpoint (xs : List (Fin Params.v1Modulus)) :
    ((list field).encode xs).length = 131 * xs.length + 1 := by
  have body : (listBody field xs).length = 129 * xs.length := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      have size : (field.encode x).length = 64 := by
        let c := ClearProofCodec.coefficient (q := Params.v1Modulus) (by decide)
        change (seedBits (c.encode x)).length = _
        rw [seedBits_length,c.size]
        rfl
      rw [listBody,FramedMSIS.frame_length,size,ih,List.length_cons]
      omega
  rw [list_size,body]
  omega

private theorem cells_size (v : Arguments) : 91 ≤ (cells.encode v.block).length := by
  have m (i : Fin 4) : 1 ≤ (matrix.encode (v.block.mats i)).length := by
    unfold matrix
    rw [list_size]
    omega
  change _ ≤ (frame (frame (frame (frame (frame (matrix.encode (v.block.mats 3))
    (matrix.encode (v.block.mats 2))) (matrix.encode (v.block.mats 1)))
    (matrix.encode (v.block.mats 0))) (nat.encode v.block.used)) (nat.encode v.block.k)).length
  simp only [FramedMSIS.frame_length]
  have := m 0
  have := m 1
  have := m 2
  have := m 3
  omega

theorem submission_size (v : Arguments) (file : List UInt8) (present : v.file = some file)
    (h₀ : v.start.length = 4) (h₁ : v.finish.length = 4) :
    (encoding.encode v).length = 256 * file.length + 12663 + (cells.encode v.block).length +
      2 * ((list span).encode v.spans).length + 4 * (count.encode v.steps).length := by
  let opt := (CanonicalStageWire.optional bytes).encode v.file
  have width : opt.length = file.length * 8 + 1 := by
    dsimp only [opt]
    rw [present]
    change (true :: seedBits file).length = _
    rw [List.length_cons,seedBits_length]
  change (frame (frame (frame (frame (frame opt ((list field).encode v.finish))
    ((list field).encode v.start)) (count.encode v.steps)) ((list span).encode v.spans))
    (cells.encode v.block)).length = _
  simp only [FramedMSIS.frame_length,width,endpoint,h₀,h₁]
  omega

theorem present_file_length (z : Seed) (s : Submission) (out : List Bool) (file : List UInt8)
    (read : decode out = some s) (hasFile : s.file = some file)
    (accepted : verifyV1 (s.key z) s.steps s.start s.finish (some file) = some ()) :
    256 * (30549 + 512 * (liveWidth (s.key z)).val) + 12760 + 4 * s.app.spans.length ≤ out.length := by
  have size := accepted_length _ _ _ _ file accepted
  obtain ⟨v,rfl,hv⟩ := (decode_iff ..).mp read
  obtain ⟨_,_,_,_,hs,hn,h₀,h₁,hf⟩ := (check_iff ..).mp hv
  obtain ⟨z0,zn,_,start,finish,_,_⟩ := (acceptsV1 ..).mp accepted
  have written := submission_size v file (hf.symm.trans hasFile)
    (by rw [← h₀,← start,List.length_ofFn]; rfl) (by rw [← h₁,← finish,List.length_ofFn]; rfl)
  have positive : v.steps.toNat ≠ 0 := by
    intro h
    have zero : s.steps = 0 := by rw [hn]; exact UInt32.toNat_inj.mp h
    rw [zero,verifyV1_direct] at accepted
    contradiction
  have step : 1 ≤ (count.encode v.steps).length := by
    change 1 ≤ ((Nat.digits 2 v.steps.toNat).map (· == 1)).length
    rw [List.length_map]
    exact List.length_pos_iff.mpr (Nat.digits_ne_nil_iff_ne_zero.mpr positive)
  rw [list_size] at written
  rw [hs]
  have := cells_size v
  omega

theorem false_file_length_full (seed : List UInt8) (out : List Bool) (bad : Kind14Work.falseFile seed out) :
    8205993688 ≤ out.length := by
  obtain ⟨z,s,rfl,read,accepted,absent⟩ := bad
  have present := Kind14Work.file_present s z accepted absent
  obtain ⟨file,hasFile⟩ := Option.isSome_iff_exists.mp present
  rw [hasFile] at accepted
  have written := present_file_length z s out file read hasFile accepted
  have minimum : 62547 ≤ (liveWidth (s.key z)).val := by
    change 62547 ≤ (41*(97635-1) + spanLanes 41 s.app.spans + 64 - 1)/64
    omega
  omega

end ProtogaLattice.Exec.IVC.Kind14OutputBudget
