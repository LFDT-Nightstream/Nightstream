import ProtogaLattice.Spec.Compression.Profile

/-!
# The first proof message in Akita's standard v1 root fold

In d50f700, `akita-verifier/src/fold/root.rs::verify_root` absorbs the three commitment
digests, points and scalar openings as public inputs. Its first proof read consumes the
shared D image. Each standard key30 row compresses 256 logical coefficients to 32 transmitted
coefficients. `akita-transcript/src/proof_stream.rs::receive_field_group` reads these as
canonical little-endian field words. The evaluation-batch challenge follows this payload.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRootPayload

open CompressedArgument CompressedPrefix

abbrev Payload := Fin 32 → Field

def read (bs : Bytes) : Option (Payload × Bytes) := readFixed CompressedProfile.coefficients bs

theorem read_iff (bs tail : Bytes) (payload : Payload) :
    read bs = some (payload, tail) ↔ bs = CompressedProfile.coefficients.encode payload ++ tail :=
  readFixed_iff _ bs tail payload

theorem bounds (bs tail : Bytes) (payload : Payload) (accepted : read bs = some (payload, tail)) :
    bs.length = 256 + tail.length ∧ bs.drop 256 = tail := by
  rw [(read_iff ..).mp accepted]
  have width : (CompressedProfile.coefficients.encode payload).length = 256 :=
    CompressedProfile.coefficients.size payload
  exact ⟨by rw [List.length_append, width], List.drop_left' width⟩

theorem coefficient_byte (bs tail : Bytes) (payload : Payload) (accepted : read bs = some (payload, tail))
    (i : Fin 32) (j : Fin 8) :
    bs[i.val * 8 + j.val]? = (wordBytes 8 (payload i).val)[j.val]? := by
  rw [(read_iff ..).mp accepted, List.getElem?_append_left]
  · exact getElem?_encodeFn word.encode 8 word.size 32 payload i j.isLt
  · have size : (CompressedProfile.coefficients.encode payload).length = 256 :=
      CompressedProfile.coefficients.size payload
    rw [size]
    have := i.isLt
    have := j.isLt
    omega

end ProtogaLattice.Exec.IVC.Lane.AkitaRootPayload
