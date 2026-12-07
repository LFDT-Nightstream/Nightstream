import ProtogaLattice.Spec.Compression.Run.Statement
import ProtogaLattice.Proofs.Security.StateHash.Lane

/-!
# Registered run words in the kind-15 transcript

`compress/claim.rs::run_words` and `lane/mod.rs::LaneAccInstance::words`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscriptStatement

open Circuit CompressedPrefix
attribute [local instance] fact_nonSquare_v1

def prefixWords (pp : State) (steps : ℕ) : List Field :=
  List.ofFn pp ++ [Fin.ofNat Params.v1Modulus steps, 2^19, 4]

def words (pp : State) (steps : ℕ) (running : Running) (commitment : Commitment)
    (state : Fin 8 → Field) : List Field :=
  prefixWords pp steps ++ (if 2 ≤ steps then laneAccElems 2 running else []) ++
    vecElems commitment ++ List.ofFn state

theorem word_count (pp : State) (steps : ℕ) (running : Running) (commitment : Commitment)
    (state : Fin 8 → Field) :
    (words pp steps running commitment state).length = if 2 ≤ steps then 3081 else 1103 := by
  have accSize : (laneAccBytes running).length = 15824 := by rw [LaneCost.accumulator_size]
  rw [laneAccBytes_eq,length_bytesOfElems] at accSize
  have cmSize : (vecElems commitment).length = 1088 := by
    have cmBytes : (RqC.encodeVec commitment).length = 8704 := by rw [RqC.length_encodeVec]
    rw [encodeVec_eq,length_bytesOfElems] at cmBytes
    omega
  simp only [words,prefixWords,List.length_append,List.length_ofFn,List.length_cons,List.length_nil,cmSize]
  split <;> simp_all; omega

/-- The last four words hash the registered parameter digest, step count, endpoints and accumulator digest. -/
def registeredParts (pp : State) (s : Statement) (p : Part) : List Field :=
  words pp s.steps p.running p.commitment
    (Fin.append p.input (LaneCost.UpdateInput.Fresh.hash pp s.steps s.z0 s.zn p.running))

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (c : Fin k)

noncomputable def registeredWords (r : RunProof (v1Runs h8 seed B spans c)) : List Field :=
  words (v1Runs h8 seed B spans c).ppElems r.steps r.running r.fresh.1 r.fresh.2

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

theorem reconstructed (s : Statement) (p : Part) :
    registeredWords h8 seed B spans c (run h8 seed B spans c s p) =
      registeredParts (v1Runs h8 seed B spans c).ppElems s p := rfl

/-- Between the transcript header and the recomputed state digest, a legal run absorbs
its canonical file prefix in order: optional accumulator, fresh commitment and input. -/
theorem registered_bytes (pp : State) (s : Statement) (p : Part) (positive : 0 < s.steps) :
    Duplex.bytesOfElems (registeredParts pp s p) =
      Duplex.bytesOfElems (prefixWords pp s.steps) ++ partBytes s.steps p ++
        Duplex.bytesOfElems (List.ofFn (LaneCost.UpdateInput.Fresh.hash pp s.steps s.z0 s.zn p.running)) := by
  have fieldsEq : fields.encode (p.commitment,p.input) =
      Duplex.bytesOfElems (vecElems p.commitment) ++ Duplex.bytesOfElems (List.ofFn p.input) := by
    change RqC.encodeVec p.commitment ++ _ = _
    rw [encodeVec_eq]
    rfl
  simp only [registeredParts,words,List.ofFn_fin_append,bytesOfElems_append]
  by_cases one : s.steps = 1
  · simp [partBytes,one,fieldsEq]
    rfl
  · have long : 2 ≤ s.steps := by omega
    change _ = _ ++ (if s.steps = 1 then _ else laneAccBytes p.running ++ fields.encode (p.commitment,p.input)) ++ _
    rw [ite_eq_right one,ite_eq_left long,laneAccBytes_eq,fieldsEq]
    simp only [List.append_assoc]

/-- The run prefix reader recovers the proof fields from the absorbed words. For a
one-step run, the omitted accumulator has the required initial value. -/
theorem recover_part (pp : State) (s : Statement) (p : Part) (lo : 0 < s.steps)
    (hi : s.steps ≤ 64) (base : s.steps = 1 → p.running = laneInitAcc) :
    readPart s.steps ((Duplex.bytesOfElems (registeredParts pp s p)).drop 56) =
      some (p, Duplex.bytesOfElems (List.ofFn (LaneCost.UpdateInput.Fresh.hash pp s.steps s.z0 s.zn p.running))) := by
  apply (readPart_iff ..).2
  refine ⟨lo,hi,base,?_⟩
  have headerSize : (Duplex.bytesOfElems (prefixWords pp s.steps)).length = 56 := by
    rw [length_bytesOfElems,prefixWords,List.length_append,List.length_ofFn]
    rfl
  rw [registered_bytes pp s p lo,List.append_assoc,List.drop_left' headerSize]

end ProtogaLattice.Exec.IVC.Lane.CompressedTranscriptStatement
