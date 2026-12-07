import ProtogaLattice.Implementation.Compression.Akita.Packing.PackedOpening
import ProtogaLattice.Implementation.Compression.Akita.Root.Sponge
import ProtogaLattice.Implementation.Compression.Akita.Root.Descriptor

/-!
# Replay through Akita's root evaluation batch for a standard kind-15 file

Akita d50f700 `fold/root.rs::verify_root` fixes all three public claims and the shared
payload before `opening_claims::finalize_claims` draws the three row coefficients.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaReplayedRoot

open CompressedArgument AkitaRootVerifier CompressedTranscript AkitaRootSponge CompressedVerifiedFile

def draw (row : ℕ × ℕ) (session : Bytes) (r : Root) : Option Draw := do
  let desc ← AkitaRootDescriptor.descriptor row
  replay session desc r.absorbed r.tail

abbrev RemainingVerifier := Key → (ℕ × ℕ) → Bytes → Root → Draw → Bool

def checkDraw (remaining : RemainingVerifier) : AkitaRootVerifier.RemainingVerifier := fun key row session r =>
  (draw row session r).any (remaining key row session r)

theorem checkDraw_iff (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (r : Root) : checkDraw remaining key row session r = true ↔
    ∃ d, draw row session r = some d ∧ remaining key row session r d = true := by
  cases eq : draw row session r <;> simp [checkDraw,eq]

theorem accepted (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    verify (checkDraw remaining) key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ r : Root, ∃ d : Draw,
      read row req proof = some r ∧ draw row session r = some d ∧
      r.tail = nonceBytes d.nonce ++ d.remaining ∧ remaining key row session r d = true := by
  rw [verify_iff]
  apply and_congr_right
  intro _
  constructor
  · rintro ⟨r,profiles,groups,wire,pass⟩
    obtain ⟨d,fixed,passes⟩ := (checkDraw_iff ..).mp pass
    obtain ⟨desc,_,replayed⟩ := Option.bind_eq_some_iff.mp fixed
    exact ⟨r,d,(read_iff ..).mpr ⟨profiles,groups,wire⟩,fixed,replay_nonce _ desc _ _ d replayed,passes⟩
  · rintro ⟨r,d,parsed,fixed,_,passes⟩
    obtain ⟨profiles,groups,wire⟩ := (read_iff ..).mp parsed
    exact ⟨r,profiles,groups,wire,(checkDraw_iff ..).mpr ⟨d,fixed,passes⟩⟩

theorem evaluations (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes)
    (ok : verify (checkDraw remaining) key row session req proof = true) (table : Fin 3 → ℕ → E)
    (extract : ∀ r d, read row req proof = some r → draw row session r = some d →
      remaining key row session r d = true → ∃ words, AkitaPackedOpening.Partials r words table ∧
        AkitaPackedOpening.Equation r d.weights words ∧ AkitaPackedOpening.Outside r d.weights table) :
    ∀ i, (req i).value = Compression.Lib.mle (req i).point (table i) := by
  obtain ⟨_,r,d,parsed,fixed,_,passes⟩ := (accepted ..).mp ok
  obtain ⟨profiles,same,_⟩ := (read_iff ..).mp parsed
  obtain ⟨words,bound,eq,outside⟩ := extract r d parsed fixed passes
  rw [same]
  exact AkitaCoefficientPacking.openings_of_packing r.statement.requests
    (AkitaPackingShapes.shapes r.profiles.1 r.profiles.2) table words d.weights
    (fun i => (AkitaPackingShapes.point_length row _ _ profiles r.statement i).le) bound eq outside

end ProtogaLattice.Exec.IVC.Lane.AkitaReplayedRoot
