import ProtogaLattice.Implementation.Compression.Files.Key28VerifiedFile
import ProtogaLattice.Proofs.Compression.Key.Binding

/-! # Exact rank-16 file acceptance and VK2 binding -/

namespace ProtogaLattice.Exec.IVC.Lane.Key28File

open CompressionKey CompressedArgument

variable {k : ℕ} (st : Fin k → Statement) (key : Key) (vkBytes : Bytes) (ranks : Fin k → ℕ) (pp : Fin k → State)

theorem canonical (bs : Bytes) (f : File st) :
    read st key vkBytes ranks pp bs = some f ↔ bs = encode f ∧ f.WellFormed key vkBytes ranks pp := by
  simp only [read, Option.bind_eq_bind, Option.bind_eq_some_iff, List.dropPrefix?_eq_some_iff, beq_iff_eq,
    Option.filter_eq_some_iff, Codec.exact_iff, decide_eq_true_eq]
  constructor
  · rintro ⟨tail, ⟨_, rfl, rfl⟩, rfl, wf⟩
    exact ⟨rfl, wf⟩
  · rintro ⟨rfl, wf⟩
    exact ⟨_, ⟨header, rfl, rfl⟩, rfl, wf⟩

theorem read_encode (f : File st) (wf : f.WellFormed key vkBytes ranks pp) :
    read st key vkBytes ranks pp (encode f) = some f :=
  (canonical st key vkBytes ranks pp _ f).mpr ⟨rfl,wf⟩

theorem read_gate {bs : Bytes} {f : File st} (ok : read st key vkBytes ranks pp bs = some f) :
    decodeVK2 vkBytes = some key.record ∧ checkKappa 16 (List.ofFn ranks) = true ∧
    f.witness.2.val.length = key.commitmentBytes ∧ f.inverse.2.val.length = key.commitmentBytes ∧
    bs[3]? = some 15 := by
  obtain ⟨rfl, _, _, _, fits, vk, rankOk, w, v, _⟩ := (canonical st key vkBytes ranks pp bs f).mp ok
  exact ⟨vk.symm ▸ decodeVK2_encodeVK2 fits, rankOk, w, v, rfl⟩

end ProtogaLattice.Exec.IVC.Lane.Key28File
