import ProtogaLattice.Spec.IVC.Scheme.TwoSlotR

/-!
# Variant R: the honest certifier and the number of refresh folds

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
Specification only. The honest prover of `Spec.IVC.Scheme.TwoSlotR` takes a `Certifier`, the
prover of one certificate. This module names the one that completeness is stated for.

The certifier is not an algorithm. The library proves that the compiled step's prover wins the
step's game and never gives that prover as a function of its inputs, so the certificate here is
chosen among the certificates that the compiled verifier accepts.

* `CompiledStep.blankProof`: the proof with zero messages and empty paths.
* `CompiledStep.certify`: for public inputs, witnesses and an accumulator with its witness, a
  certificate on those inputs and that accumulator which the compiled verifier accepts on the
  permutation, with the witness of its new accumulator, when there is one.
* `VariantR.certifier`: **the honest certifier of variant R**, `certify` for each kind.
* `refreshCount`: the number of refresh folds that refresh a kind among the first `n` folds.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- The proof with zero messages, zero opened rows and empty paths. -/
def blankProof : Z.Proof :=
  ⟨fun _ => 0, fun _ _ => 0, 0, fun _ _ => 0, fun _ => (fun _ => 0, []),
    fun _ _ => (fun _ => 0, [])⟩

open Classical in
/-- **The honest certificate of one compiled step** on the permutation `O` with the base code
`C₀`, for the public inputs `xs`, the witnesses `ws` and the accumulator `a` with its witness
`W`. Its statement holds `xs`, the commitment to the base codewords of `ws`, and `a` in every
old place. Its new accumulator, its proof and the witness of the new accumulator are chosen
such that the compiled verifier accepts on `O` and the new accumulator is in the tree relation
with the witness. When no such choice exists the certificate is `a` with the blank proof and
`W`. -/
noncomputable def certify (O : Block F r c → Block F r c) (C₀ : Code.LinearCode F k (2 ^ ν))
    (xs : Fin Z.fresh.width → Fin κ → F) (ws : Fin Z.fresh.width → Fin k → F)
    (a : AccInstance Z.acc.Digest K m κ ν) (W : AccWitness K k ν) :
    Z.Entry × AccWitness K k ν :=
  if h : ∃ (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) (W' : AccWitness K k ν),
      Z.AcceptsOn O ⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, fun _ => a⟩ new π ∧
        treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system new W' then
    ((⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, fun _ => a⟩, h.choose,
      h.choose_spec.choose), h.choose_spec.choose_spec.choose)
  else ((⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, fun _ => a⟩, a, Z.blankProof), W)

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Protocols.TwoSlot

/-- **The number of refresh folds that refresh `kind` among the first `n` folds** from the base
step: the folds `j < n` at which the schedule selects a refresh of the slot of `kind`. A run of
`n ≥ 1` steps has `n − 1` folds before its last fresh instance, and each refresh fold among them
exports one certificate of the kind it refreshes. -/
def refreshCount (cap : ℕ) (kind : CircuitKind) (n : ℕ) : ℕ :=
  (List.range n).countP fun j =>
    decide ((afterFolds cap j).kind cap = .refresh ∧ (afterFolds cap j).previous = kind)

end ProtogaLattice.Protocols.TwoSlot

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Protocols ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-- **The honest certifier of variant R** on the permutation `O` with the base code `C₀`: for
each kind, `CompiledStep.certify` of that kind's compiled step. -/
noncomputable def certifier (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)) : R.Certifier where
  certify kind xs ws a W := (R.steps kind).certify O C₀ xs ws a W

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
