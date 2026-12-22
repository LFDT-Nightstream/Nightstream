import ProtogaLattice.Proofs.IVC.Scheme.Key28Compression

/-! # VK2 serialization, run rank and transcript separation -/

namespace ProtogaLattice.Claims.KeyBinding

open Exec Exec.IVC.Lane CompressionKey CompressedArgument CompressedTranscript DirectFile Finset

theorem decodeVK2_encodeVK2 {k : KeyRecord} (fits : k.Fits) :
    decodeVK2 (encodeVK2 k) = some k :=
  CompressionKey.decodeVK2_encodeVK2 fits

theorem encodeVK2_injective {a b : KeyRecord} (ha : a.Fits) (hb : b.Fits)
    (eqn : encodeVK2 a = encodeVK2 b) : a = b :=
  CompressionKey.encodeVK2_injective ha hb eqn

theorem encodeVK1_ne_encodeVK2 (a b : KeyRecord) : encodeVK1 a ≠ encodeVK2 b :=
  CompressionKey.encodeVK1_ne_encodeVK2 a b

theorem checkKappa_eq_true_iff (keyKappa : ℕ) (runs : List ℕ) :
    checkKappa keyKappa runs = true ↔ ∀ k ∈ runs, k = keyKappa :=
  CompressionKey.checkKappa_eq_true_iff keyKappa runs

theorem vk2_tag_eq (p : Profile) (runs : List (List Word)) (kind : Word) (w : Bytes)
    {a b : KeyRecord} (hc : a.commitment = b.commitment) (hs : a.setupPrefixes = b.setupPrefixes) :
    freshOnlyKeyTag p runs.length (freshOnlyOps a runs kind w) =
    freshOnlyKeyTag p runs.length (freshOnlyOps b runs kind w) :=
  CompressionKey.vk2_tag_eq p runs kind w hc hs

/-- With equal payloads, changing rank or mode gives sponge-state divergence through any common continuation.
This does not establish challenge separation. -/
theorem vk2_transcript_diverged (root : Word × Word) {a b : KeyRecord}
    (ha : a.Fits) (hb : b.Fits) (hc : a.commitment = b.commitment)
    (hs : a.setupPrefixes = b.setupPrefixes) (diff : a.kappa ≠ b.kappa ∨ a.mode ≠ b.mode)
    (ops : List Operation) :
    Diverged (keyState root .vk2 a) (keyState root .vk2 b) ∧
    Diverged (runFrom (keyState root .vk2 a) ops).2 (runFrom (keyState root .vk2 b) ops).2 :=
  CompressionKey.vk2_transcript_diverged root ha hb hc hs diff ops

/-- For fixed key, runs and commitment, different wire kinds give sponge-state divergence at startup.
This does not establish challenge separation. -/
theorem freshOnlyStart_diverged (p : Profile) (key : KeyRecord) (runs : List (List Word))
    {kind kind' : Word} (hk : kind ≠ kind') (commitment : Bytes) :
    Diverged (freshOnlyStart p key runs kind commitment)
      (freshOnlyStart p key runs kind' commitment) :=
  DirectFile.freshOnlyStart_diverged p key runs hk commitment

/-- For distinct wire kinds, every common continuation preserves sponge-state divergence.
This does not establish challenge separation. -/
theorem freshOnly_never_merges (p : Profile) (key : KeyRecord) (runs : List (List Word))
    {kind kind' : Word} (hk : kind ≠ kind') (commitment : Bytes) (ops : List Operation) :
    Diverged (runFrom (freshOnlyStart p key runs kind commitment) ops).2
      (runFrom (freshOnlyStart p key runs kind' commitment) ops).2 :=
  DirectFile.freshOnly_never_merges p key runs hk commitment ops

theorem rom_swap_le {T F : Type*} [Fintype T] [DecidableEq T] [Fintype F] [DecidableEq F]
    {t t' : T} (hne : t ≠ t') (acc : F → Finset F) (b : ℕ) (hb : ∀ u, (acc u).card ≤ b) :
    #{O : T → F | O t' ∈ acc (O t)} * Fintype.card F ≤ b * Fintype.card (T → F) :=
  DirectFile.rom_swap_le hne acc b hb

open Exec.IVC.Key28 in
theorem v2Key28_gate_bound {k n : ℕ} (X : Shape n) (cfg : Config k) (wire : Bytes)
    {runs : Runs (lanes X k)} (gate : Gate X cfg wire runs) :
    ∃ f, Key28File.read cfg.st cfg.key cfg.vkBytes cfg.ranks cfg.pp wire = some f ∧
      (∀ i, cfg.pp i = X.ppElems) ∧
      decodeVK2 cfg.vkBytes = some cfg.key.record ∧ checkKappa 16 (List.ofFn cfg.ranks) = true ∧
      f.witness.2.val.length = cfg.commitmentBytes ∧ f.inverse.2.val.length = cfg.commitmentBytes ∧
      wire[3]? = some 15 :=
  gate_bound X cfg wire gate

end ProtogaLattice.Claims.KeyBinding
