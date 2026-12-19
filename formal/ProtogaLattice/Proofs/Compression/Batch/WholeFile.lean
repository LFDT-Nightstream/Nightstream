import ProtogaLattice.Proofs.Compression.Batch.File
import ProtogaLattice.Proofs.Compression.Batch.Separate

/-! # Reducing complete files to the charged body and its validated header -/

namespace ProtogaLattice.RoK.Batch

open Gates Profile Finset
open scoped Classical BigOperators
attribute [local irreducible] Packet.body Packet.pack Packet.read Packet.header verifyFile Verify
set_option maxRecDepth 4096

def Packet.checked (k : ℕ) (file : List UInt8) : List UInt8 :=
  if file.drop (k*72) = Packet.pack (Packet.body k file) then Packet.header k file else []

variable {e k : ℕ} (P : Profile e k)

theorem Profile.validated (M : Key) (O : Oracle k) (file : List UInt8) (s : Request k) :
    P.verifyFile M O file = some s ↔ P.Posted M O (Packet.checked k file) (Packet.body k file) s := by
  rw [P.file_posted,Packet.checked]
  split
  · rename_i h
    exact ⟨And.left,fun ok => ⟨ok,h⟩⟩
  · rename_i h
    refine ⟨fun ok => False.elim (h ok.2),fun ok => ?_⟩
    have length := (P.posted_exact ok).2.1
    have := P.lanes.1
    simp only [List.length_nil] at length
    omega

theorem Profile.validated_rate (file : SampleSpace (Row k) → List UInt8) :
    (𝔼 M, 𝔼 O, if ∃ s, P.verifyFile M O (file (M,O)) = some s ∧ P.Invalid s
      then (1:ℝ) else 0) =
      P.falsePosted (fun ω => Packet.body k (file ω)) (fun ω => Packet.checked k (file ω)) := by
  unfold falsePosted
  refine expect_congr rfl fun M _ => expect_congr rfl fun O _ => ?_
  refine ite_congr ?_ (fun _ => rfl) (fun _ => rfl)
  apply propext
  exact exists_congr fun s => and_congr_left' (P.validated M O (file (M,O)) s)

namespace Profile

noncomputable section

variable (file : SampleSpace (Row k) → List UInt8) (n : ℕ)

def fileLoss : ℝ :=
  if n ≤ 2^76 then
    𝔼 M, 𝔼 O, 𝔼 T : Fin (planFor n).attempts → Coins,
      if ∃ s, P.verifyFile M O (file (M,O)) = some s ∧
        ¬P.Recovered P.encoding s M O (Packet.body k (file (M,O)))
          (readTables (fun ω => Packet.body k (file ω)) (M,O) T)
        then (1:ℝ) else 0
  else 1

theorem loss_eq :
    P.fileLoss file n =
      P.deliveryLoss (fun ω => Packet.body k (file ω)) (fun ω => Packet.checked k (file ω)) n := by
  by_cases within : n ≤ 2^76
  · rw [fileLoss,deliveryLoss,ite_eq_left within,ite_eq_left within]
    refine expect_congr rfl fun M _ => expect_congr rfl fun O _ => expect_congr rfl fun T _ => ?_
    refine ite_congr ?_ (fun _ => rfl) (fun _ => rfl)
    apply propext
    exact exists_congr fun s => and_congr_left' (P.validated M O (file (M,O)) s)
  · rw [fileLoss,deliveryLoss,ite_eq_right within,ite_eq_right within]

end
end Profile

theorem affine_file {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (file : Tape → SampleSpace (Row k) → List UInt8) (gates calls : Tape → ℕ)
    (adm : ∀ r, Meter (Query k) ∅ (fun ω => Packet.body k (file r ω)) (gates r) (calls r))
    (hard : MatrixMSIS (2^116) (1/2^12)) :
    let n := fun r => gates r + calls r * 2^53
    let p := 𝔼 r, 𝔼 M, 𝔼 O, if ∃ s, P.verifyFile M O (file r (M,O)) = some s ∧ P.Invalid s
      then (1:ℝ) else 0
    let loss := 𝔼 r, P.fileLoss (file r) (n r)
    (∀ r, n r ≤ 2^76 → ∀ T : Fin (planFor (n r)).attempts → Coins,
      Build id ∅ (P.extract (fun ω => Packet.body k (file r ω)) T) (2^116)) ∧
    p ≤ loss ∧ loss ≤ replayError + 1/2^12 + (meanSize gates + meanSize calls * 2^53) / 2^76 ∧
    (meanSize gates ≤ 2^63 → meanSize calls ≤ 2^10 → loss < 1/2^10) ∧
    (1/2 ≤ p → 2^10 ≤ meanSize gates + meanSize calls) := by
  intro n p loss
  let A := fun r ω => Packet.body k (file r ω)
  let header := fun r ω => Packet.checked k (file r ω)
  have same : p = 𝔼 r, P.falsePosted (A r) (header r) :=
    expect_congr rfl fun r _ => P.validated_rate (file r)
  have eq : loss = 𝔼 r, P.deliveryLoss (A r) (header r) (n r) :=
    expect_congr rfl fun r _ => P.loss_eq (file r) (n r)
  rw [same,eq]
  exact affine_queries P A header gates calls adm hard

end ProtogaLattice.RoK.Batch
