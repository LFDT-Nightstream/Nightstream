import ProtogaLattice.Implementation.Machines.Cost.Lane

/-!
# Preprocessing, proof size and online work for HyperNova Definition 8
-/

namespace ProtogaLattice.Exec.IVC.LaneCost

/-- A polynomial-time preprocessor and a single online verifier for all fitting applications.
On messages up to the specified polylogarithmic budget the verifier has a polylogarithmic time
bound. Oversized messages also pay for their excess bytes. Agreement includes rejection at the
v1 cap for the modeled indices from zero through 64. -/
def succinct_fold (prepControl verifyControl : ℕ) (prep online communication : Polynomial ℕ) : Prop :=
  ∃ vk : KeyInput → List UInt8,
    computesWithin prepControl KeyInput.bytes vk (fun s => prep.eval s.bytes.length) ∧
    (∀ (s : KeyInput) (π : s.lane.types.Proof),
      (encodeStackProof π).length ≤ communication.eval s.logSize) ∧
    computesWithin verifyControl (fun c : Check => c.bytes (vk c.1)) Check.output
      (fun c => online.eval c.1.logSize + (c.2.message.length - communication.eval c.1.logSize))

end ProtogaLattice.Exec.IVC.LaneCost
