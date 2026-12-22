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

theorem vk2_transcript_diverged (root : Word × Word) {a b : KeyRecord}
    (ha : a.Fits) (hb : b.Fits) (hc : a.commitment = b.commitment)
    (hs : a.setupPrefixes = b.setupPrefixes) (diff : a.kappa ≠ b.kappa ∨ a.mode ≠ b.mode)
    (ops : List Operation) :
    Diverged (keyState root .vk2 a) (keyState root .vk2 b) ∧
    Diverged (runFrom (keyState root .vk2 a) ops).2 (runFrom (keyState root .vk2 b) ops).2 :=
  CompressionKey.vk2_transcript_diverged root ha hb hc hs diff ops

theorem freshOnlyStart_diverged (p : Profile) (key : KeyRecord) (runs : List (List Word))
    {kind kind' : Word} (hk : kind ≠ kind') (commitment : Bytes) :
    Diverged (freshOnlyStart p key runs kind commitment)
      (freshOnlyStart p key runs kind' commitment) :=
  DirectFile.freshOnlyStart_diverged p key runs hk commitment

theorem freshOnly_never_merges (p : Profile) (key : KeyRecord) (runs : List (List Word))
    {kind kind' : Word} (hk : kind ≠ kind') (commitment : Bytes) (ops : List Operation) :
    Diverged (runFrom (freshOnlyStart p key runs kind commitment) ops).2
      (runFrom (freshOnlyStart p key runs kind' commitment) ops).2 :=
  DirectFile.freshOnly_never_merges p key runs hk commitment ops

theorem rom_swap_le {T F : Type*} [Fintype T] [DecidableEq T] [Fintype F] [DecidableEq F]
    {t t' : T} (hne : t ≠ t') (acc : F → Finset F) (b : ℕ) (hb : ∀ u, (acc u).card ≤ b) :
    #{O : T → F | O t' ∈ acc (O t)} * Fintype.card F ≤ b * Fintype.card (T → F) :=
  DirectFile.rom_swap_le hne acc b hb

theorem v2Key28_gate_bound (cfg : Exec.IVC.Key28.Config) (wire : Exec.IVC.Key28.Wire)
    (gate : cfg.key.Fits ∧ wire.key.Fits ∧ encodeVK2 wire.key = encodeVK2 cfg.key ∧
      checkKappa wire.key.kappa [wire.rank] = true ∧ wire.commitment.length = cfg.commitmentBytes ∧
      wire.kind = 15) :
    wire.key = cfg.key ∧ wire.rank = 16 ∧ wire.kind = 15 :=
  Exec.IVC.Key28.gate_bound cfg wire gate

open Math Protocols Compression.Verifier in
theorem v2Key28_compress_error {ℓz n : ℕ}
    (A : Matrix (Fin 16) (Fin (2 ^ 18)) (NegaQ Params.v1Modulus (2 ^ 6)))
    (L : Fin n → SpanLayout ℓz (2 ^ 18) (2 ^ 6))
    (cs : Fin n → FieldCCS (ZMod Params.v1Modulus) (6 + 18) ℓz 4)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (layout : Compress.Layout n)
    (vf : VerifierData (Exec.IVC.Key28.compression A L cs bound table layout))
    (fit : vf.columnVars = 2 ∧ (∀ c, (layout.witness c).vars ≤ 24) ∧
      (∀ c, bound c ≤ 24576) ∧ n ≤ 128 ∧ layout.spanVars ≤ 31) :
    error vf ≤ 1 / 2 ^ 120 :=
  Exec.IVC.Key28.error_le A L cs bound table layout vf fit

end ProtogaLattice.Claims.KeyBinding
