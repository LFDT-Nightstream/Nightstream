import K30ChangeSetup
import ProtogaLattice.Implementation.Compression.Akita.StageThree.Slot
import ProtogaLattice.Implementation.Compression.Akita.Root.Verifier

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.SetupRows

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

noncomputable section

open AkitaStageThree

abbrev Ring := Fin 1 → Rq 32

def words (a : Ring) : AkitaStageThree.Payload := fun i => ⟨(coeff (a 0) i.val).val, ZMod.val_lt _⟩

def unpack (p : AkitaStageThree.Payload) : Ring :=
  fun i => ofCoeffs fun j => if h : i.val * 32 + j < 32 then (p ⟨_,h⟩).val else 0

theorem unpack_words (a : Ring) : unpack (words a) = a := by
  funext i
  have e : i = 0 := Subsingleton.elim _ _
  subst i
  apply ext_coeff
  intro j lt
  rw [unpack, coeff_ofCoeffs _ lt, dite_eq_left (by simp [lt])]
  simp only [words, Fin.val_zero, Nat.zero_mul, Nat.zero_add]
  exact ZMod.natCast_zmod_val (coeff (a 0) j)

variable (d : Deployment) (s : Supply)

def registry : AkitaStageThree.Registry :=
  ((words (offload s), words (V28.registry (supply .v28 s)).1),
    (words (V27.registry (supply .v27 s)).1, words (V30W30.registry (supply .v30w30 s)).1))

def replayKey : CompressedTranscript.Key where
  commitment :=
    ⟨⟨471, by decide⟩, ⟨CompressedProfile.encode CompressedProfile.key30 (words (key d s)),
      CompressedProfile.encoded_size ..⟩⟩
  setupPrefixes :=
    ⟨⟨registryCodec.width, by decide +kernel⟩, ⟨registryCodec.encode (registry s), registryCodec.size _⟩⟩

theorem selected :
    select (replayKey d s) (29,29) = some ⟨.v29,128,words (offload s)⟩ := by
  apply (select_iff ..).mpr
  exact ⟨rfl, registry s, rfl, rfl⟩

theorem registeredKey :
    CompressedProfile.read CompressedProfile.key30 (replayKey d s).commitment.2.val =
      some (words (key d s)) := (CompressedProfile.read_iff ..).mpr rfl

theorem group {ends : Ends} (f : File ends) {proof : Bytes} {root : AkitaRootVerifier.Root}
    (read : AkitaRootVerifier.read (29,29) (requests d (replayKey d s) f) proof = some root) :
    unpack root.statement.key.rows = key d s := by
  have same := congrArg (fun req : Fin 3 → OpeningRequest => (req 0).commitment)
    ((AkitaRootVerifier.read_iff ..).mp read).2.1
  have parsed : CompressedProfile.read CompressedProfile.key30 (replayKey d s).commitment.2.val =
      some root.statement.key.rows := (CompressedProfile.read_iff ..).mpr same
  rw [Option.some.inj (parsed.symm.trans (registeredKey d s))]
  exact unpack_words (key d s)

end
end ProtogaLattice.Akita.K30.Change.Wire.SetupRows

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.unpack_words
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.selected
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.registeredKey
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.group
