import ProtogaLattice.Implementation.Machines.Cost.Lane
import ProtogaLattice.Implementation.Machines.Bytecode.MachineOutput

/-!
# Output cost of extending a clear v1 prefix (HyperNova Definition 11)
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel

open Circuit Protocols.IVC
attribute [local instance] fact_nonSquare_v1

theorem clear_size_formula {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (p : FinalProof X.types X.types.RunningWitness) :
    (X.clearProofBytes p).length =
      κ * (8*N) + (ℓ₀+ℓ₁)*16 + ℓ₂*16 + 16 + s*(N*16) + 2*(8*N) + t*(8*N) + 8*N + 8*N +
      κ*(8*N) + (X.dk.cs.w + X.dk.cs.w)*8 +
      stackProofLen N ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree) (s+2) t +
      2^ℓ₁*(8*N) := by
  simp only [LaneIVC.clearProofBytes, laneAccBytes, List.length_append, RqC.length_encode,
    RqC.length_encodeVec, length_encodeStackProof, length_encodeFq2,
    length_encodeFn _ _ length_encodeFq2,
    length_encodeFn _ _ (fun x => length_encodeFn _ _ length_encodeFq2 _ x),
    length_encodeFn _ 8 (fun x : Fin q => length_wordBytes 8 x.val)]

set_option maxRecDepth 100000 in
theorem clear_size_v1 {e : ℕ} (room : 4 + 4 < 2^e) (seed : List UInt8) (block : Block Params.v1Modulus 4)
    (spans : List Span) (p : FinalProof (v1LaneIVC room seed block spans).types
      (v1LaneIVC room seed block spans).types.RunningWitness) :
    ((v1LaneIVC room seed block spans).clearProofBytes p).length = 268466000 := by
  rw [clear_size_formula]
  change 17*512 + 25*16 + 3*16 + 16 + 4*1024 + 2*512 + 512 + 512 + 512 + 17*512 +
    (4+4)*8 + 5952 + 524288*512 = 268466000
  decide

theorem clear_size (c : Configuration) (p : FinalProof c.lane.types c.lane.types.RunningWitness) :
    (c.lane.clearProofBytes p).length = 268466000 :=
  clear_size_v1 c.h8 c.seed c.block c.spans p

set_option maxRecDepth 100000 in
/-- Every accepted update writes a positive clear proof, including its success tag. -/
theorem update_size (u : Update) (accepted : u.Accepted) : u.nextBytes.length = 268466001 := by
  obtain ⟨c, args⟩ := u
  obtain ⟨_, cap, previous, valid⟩ := accepted
  have next := v1Prefix_accepts c.h8 c.seed c.block c.spans c.fits c.span
    args.i cap args.z0 args.zi args.prior previous args.advice valid
  let out := c.lane.extendPrefix (v1LaneLayout c.h8 c.seed c.block c.spans)
    args.i args.z0 args.zi args.prior args.advice
  change (optionalBytes c.lane.clearProofBytes out).length = _
  cases h : out with
  | none =>
    change c.lane.verify (args.i + 1) args.z0 (c.lane.F args.zi args.advice) out = .ok () at next
    rw [h] at next
    simp [LaneIVC.verify] at next
  | some p =>
    change (c.lane.clearProofBytes p).length + 1 = _
    rw [clear_size]

theorem update_output_budget (u : Update) (accepted : u.Accepted)
    (m : Turing.TM2ComputableAux UInt8 UInt8) (steps : ℕ)
    (run : Turing.TM2OutputsInTime m.tm (u.inputBytes.map m.inputAlphabet.symm)
      (some (u.nextBytes.map m.outputAlphabet.symm)) steps) :
    268466001 ≤ u.inputBytes.length + steps * controlSize m.tm := by
  have h := outputs_length_le m.tm run
  simpa only [List.length_map, update_size u accepted] using h

end ProtogaLattice.Exec.IVC.CompilerModel

namespace ProtogaLattice.Exec.IVC.LaneCost

open CompilerModel Circuit
attribute [local instance] fact_nonSquare_v1

theorem accumulator_size {q r D κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}
    (acc : LaneAccC (RqC q D) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t D) :
    (laneAccBytes acc).length = κ * (8 * D) + (ℓ₀ + ℓ₁) * 16 + ℓ₂ * 16 + 16 +
      s * (D * 16) + 2 * (8 * D) + t * (8 * D) + 8 * D + 8 * D := by
  simp only [laneAccBytes, List.length_append, RqC.length_encode, RqC.length_encodeVec,
    length_encodeFq2, length_encodeFn _ _ length_encodeFq2,
    length_encodeFn _ _ (fun x => length_encodeFn _ _ length_encodeFq2 _ x)]

theorem binary_successor (i : ℕ) :
    (Nat.toDigits 2 (i + 1)).length ≤ (Nat.toDigits 2 i).length + 1 := by
  let n := (Nat.toDigits 2 i).length
  have lower : i < 2 ^ n := (Nat.length_toDigits_le_iff (by decide : 1 < 2) Nat.length_toDigits_pos).mp le_rfl
  apply (Nat.length_toDigits_le_iff (by decide : 1 < 2) (Nat.zero_lt_succ _)).mpr
  dsimp only [n] at lower
  rw [pow_succ]
  omega

theorem folded_index {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
    [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (p : X.ProverState) : (X.fold p).2.index = p.run.index + 1 := rfl

theorem fold_record_size (s : KeyInput)
    (out : s.lane.types.Proof × LaneRunState Params.v1Modulus 2 64 17 6 19 4 3 1 (2 ^ 19)) :
    (let (π, run) := out
     encodeStackProof π ++ laneAccBytes run.acc ++ RqC.encodeVec run.w ++ bits [run.index]).length =
       268457232 + (Nat.toDigits 2 out.2.index).length + 1 := by
  obtain ⟨π, run⟩ := out
  simp only [List.length_append, message_length, accumulator_size, RqC.length_encodeVec, bits,
    List.flatMap_cons, List.flatMap_nil, List.length_map, List.length_singleton, List.length_nil]
  omega

/-- The prover writes one fold message, accumulator, opening and the delimited successor index. -/
theorem fold_output_size (p : ProverInput) :
    p.output.length = 268457232 + (Nat.toDigits 2 (p.state.run.index + 1)).length + 1 := by
  unfold ProverInput.output
  rw [fold_record_size, folded_index]

/-- Every typed prover input already carries two openings, so even with the larger index
the serialized fold output fits within the original request length. -/
theorem fold_output_le_input (p : ProverInput) : p.output.length ≤ p.bytes.length := by
  rw [fold_output_size]
  have inc := binary_successor p.state.run.index
  unfold ProverInput.bytes
  simp only [bits, List.cons_append, List.flatMap_cons, List.length_append, List.length_map,
    List.length_singleton, RqC.length_encodeVec]
  omega

end ProtogaLattice.Exec.IVC.LaneCost
