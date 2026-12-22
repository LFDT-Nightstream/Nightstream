import ProtogaLattice.Proofs.Compression.Key.Binding
import tests.Meta.AxiomAudit

/-!
# Verification key binding, run profiles and fresh-only transcript separation
-/

namespace ProtogaLattice.Tests.ExecCompressionBinding

open Exec Exec.IVC.Lane CompressionKey CompressedArgument CompressedTranscript DirectFile Finset

local notation "Q" => Params.v1Modulus

/-- For u64 counts, VK2 round-trips, is injective and disjoint from VK1, and changing κ or mode
with fixed payloads preserves the fresh-only tag while separating duplex states after the key
and every common continuation. -/
def CompressionKeyV2Binding : Prop :=
  (∀ k : KeyRecord, k.Fits → decodeVK2 (encodeVK2 k) = some k) ∧
  (∀ a b : KeyRecord, a.Fits → b.Fits → encodeVK2 a = encodeVK2 b → a = b) ∧
  (∀ a b : KeyRecord, encodeVK1 a ≠ encodeVK2 b) ∧
  ∀ (a b : KeyRecord), a.Fits → b.Fits → a.commitment = b.commitment →
    a.setupPrefixes = b.setupPrefixes → (a.kappa ≠ b.kappa ∨ a.mode ≠ b.mode) →
    ∀ (p : Profile) (runs : List (List Word)) (kind : Word) (w : Bytes) (ops : List Operation),
      let tagA := freshOnlyKeyTag p runs.length (freshOnlyOps a runs kind w)
      let tagB := freshOnlyKeyTag p runs.length (freshOnlyOps b runs kind w)
      tagA = tagB ∧ Diverged (keyState tagA .vk2 a) (keyState tagB .vk2 b) ∧
      Diverged (runFrom (keyState tagA .vk2 a) ops).2 (runFrom (keyState tagB .vk2 b) ops).2

theorem compressionKeyV2Binding : CompressionKeyV2Binding := by
  refine ⟨fun _ => decodeVK2_encodeVK2, fun _ _ => encodeVK2_injective, encodeVK1_ne_encodeVK2, ?_⟩
  intro a b ha hb hc hs diff p runs kind w ops
  dsimp only
  have tag := vk2_tag_eq p runs kind w hc hs
  refine ⟨tag, ?_⟩
  rw [tag]
  exact vk2_transcript_diverged _ ha hb hc hs diff ops

/-- A list of run ranks passes precisely when each equals the key rank, including a single run. -/
def CompressionKappaCheck : Prop :=
  ∀ (k : ℕ) (runs : List ℕ), checkKappa k runs = true ↔ ∀ x ∈ runs, x = k

theorem compressionKappaCheck : CompressionKappaCheck := checkKappa_eq_true_iff

/-- For a fixed key, runs and witness commitment, VK1 ignores kinds 16 and 17 while VK2 separates
their operations and full states through every common continuation, with a ROM swap bound of
b divided by the field size at distinct finite oracle points for answer sets of size at most b. -/
def FreshOnlyWireKindSeparation : Prop :=
  (∀ (p : Profile) (k : KeyRecord) (runs : List (List Word)) (w : Bytes) (ops : List Operation),
    let a := Fin.ofNat Q 16
    let b := Fin.ofNat Q 17
    let s := freshOnlyStart p k runs a w
    let t := freshOnlyStart p k runs b w
    startVersion .vk1 p k runs a w = startVersion .vk1 p k runs b w ∧
    (freshOnlyOps k runs a w).map Operation.sponge ≠ (freshOnlyOps k runs b w).map Operation.sponge ∧
    Diverged s t ∧ Diverged (runFrom s ops).2 (runFrom t ops).2) ∧
  ∀ (T F : Type) [Fintype T] [DecidableEq T] [Fintype F] [DecidableEq F]
    (t t' : T), t ≠ t' → ∀ (acc : F → Finset F) (b : ℕ), (∀ u, (acc u).card ≤ b) →
      #{O : T → F | O t' ∈ acc (O t)} * Fintype.card F ≤ b * Fintype.card (T → F)

theorem freshOnlyWireKindSeparation : FreshOnlyWireKindSeparation := by
  constructor
  · intro p k runs w ops
    exact ⟨vk1_start_eq p k runs _ _ w,
      fun h => wire_kind_16_ne_17 (freshOnlyOps_sponge_injective k runs w h),
      freshOnlyStart_diverged p k runs wire_kind_16_ne_17 w,
      freshOnly_never_merges p k runs wire_kind_16_ne_17 w ops⟩
  · intro T F _ _ _ _ t t' h
    exact rom_swap_le h

end ProtogaLattice.Tests.ExecCompressionBinding

#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.part_append private_in ProtogaLattice.Proofs.Compression.Key.Binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.count_append private_in ProtogaLattice.Proofs.Compression.Key.Binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.sized_append private_in ProtogaLattice.Proofs.Compression.Key.Binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.mode_append private_in ProtogaLattice.Proofs.Compression.Key.Binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.decodeVK2_encodeVK2
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.encodeVK2_injective
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.encodeVK1_ne_encodeVK2
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.checkKappa_eq_true_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.packed_injective private_in ProtogaLattice.Proofs.Compression.Key.Binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.packed_tail private_in ProtogaLattice.Proofs.Compression.Key.Binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.within_rate private_in ProtogaLattice.Proofs.Compression.Key.Binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.initial_rate private_in ProtogaLattice.Proofs.Compression.Key.Binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.key_absorption private_in ProtogaLattice.Proofs.Compression.Key.Binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.vk2_transcript_diverged
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressionKey.vk2_tag_eq

#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Diverged.ne
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.diverged_mk private_in ProtogaLattice.Proofs.Compression.Files.WireKind
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.diverged_cases private_in ProtogaLattice.Proofs.Compression.Files.WireKind
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.permute_ne private_in ProtogaLattice.Proofs.Compression.Files.WireKind
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.addAt_of_lt private_in ProtogaLattice.Proofs.Compression.Files.WireKind
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.addAt_of_not_lt private_in ProtogaLattice.Proofs.Compression.Files.WireKind
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.addAt_mk_diverged private_in ProtogaLattice.Proofs.Compression.Files.WireKind
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.addAt_mk_ne private_in ProtogaLattice.Proofs.Compression.Files.WireKind
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.absorbV_mk private_in ProtogaLattice.Proofs.Compression.Files.WireKind
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.absorbV_diverged
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.absorbV_ne
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.foldl_absorbV_diverged
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.absorbS_diverged
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.readAt_mk_diverged private_in ProtogaLattice.Proofs.Compression.Files.WireKind
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.squeezeV_mk private_in ProtogaLattice.Proofs.Compression.Files.WireKind
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.squeezeV_diverged
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.absorbS_singleton_ne
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.squeezeVs_diverged
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.opsV_diverged
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.vk1_start_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.freshOnlyOps_pattern
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.freshOnlyOps_sponge_injective
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.freshOnlyStart_diverged
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.freshOnly_never_merges
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.wire_kind_16_ne_17
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.rom_swap_le

#audit_axioms ProtogaLattice.Tests.ExecCompressionBinding.compressionKeyV2Binding
#audit_axioms ProtogaLattice.Tests.ExecCompressionBinding.compressionKappaCheck
#audit_axioms ProtogaLattice.Tests.ExecCompressionBinding.freshOnlyWireKindSeparation
