import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFoldCalls

/-!
# Variant R: the key digest inside the final verifier's count

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).

`verifierM` (`Proofs.IVC.Scheme.TwoSlotRFoldCalls`) takes the scheme's key `ppElems` as a
constant. The key is two Poseidon2 digests on the fixed sponge, one a kind, of the seed's 8
words, `κ`, the key's length, that kind's constraint system as words (`ccsWords`) and its layout
words (`ppDigest`). This module computes both digests in counted calls and runs the final
verifier under the computed key.

* `keyTag`, `keyInput`, `keyLen`, `length_keyInput`: what a kind's digest absorbs, `keyLen`
  elements.
* `keyElemsM`, `run_keyElemsM`, `queryBound_keyElemsM`: **a kind's key in at most
  `hashCalls 12 keyLen 4` calls**, the kind's `ppElems` on the fixed sponge.
* `keyM`, `run_keyM`, `keyCalls`, `queryBound_keyM`: both kinds' keys.
* `VariantR.keyedVerifierM`, `VariantR.run_keyedVerifierM`,
  `VariantR.rAccepts_iff_keyedVerifierM`, `VariantR.queryBound_keyedVerifierM`: **the deployed
  final verifier that computes its key, in at most `keyCalls + spongeCalls + finalCalls`
  permutation calls**, and it agrees with `RAccepts` on every claim.

`keyCalls` grows with the constraint systems: a kind's digest absorbs 12 elements a call, so
its calls are about a twelfth of `keyLen`. The other terms do not depend on the constraint
systems' cells.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]

section Key

variable (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- The tag of a kind's key digest: `ppDigest`'s, of the parameter words and the digest's
pattern. -/
def keyTag (kind : CircuitKind) : Fin q × Fin q :=
  Duplex.tag (q := q) ppDomainLabel X.params
    (ppPattern (X.cs kind) (X.circuits.get kind).layWords)

/-- What a kind's key digest absorbs, as `ppDigest` does: the seed's words, `κ`, the key's
length, the kind's constraint system and its layout words. -/
def keyInput (kind : CircuitKind) : List (Fin q) :=
  (seedWords X.seed ++ [κ, 2 ^ ℓ₁] ++ ccsWords (X.cs kind) ++
    (X.circuits.get kind).layWords).map (Fin.ofNat q)

/-- The number of elements that a kind's key digest absorbs: 8 for the seed, 2 for `κ` and the
key's length, the constraint system's words and the layout's words. -/
def keyLen (kind : CircuitKind) : ℕ :=
  8 + 2 + (ccsWords (X.cs kind)).length + (X.circuits.get kind).layWords.length

theorem length_keyInput (kind : CircuitKind) : (X.keyInput kind).length = X.keyLen kind := by
  simp only [keyInput, seedWords, keyLen, List.length_map, List.length_append,
    List.length_range, List.length_cons, List.length_nil]

/-- **A kind's key as a computation**: the sponge on `keyInput` at `keyTag`, with the 4
squeezed elements as `ppElems` reads them. -/
def keyElemsM (kind : CircuitKind) : SpongeComp q (Fin 4 → Fin q) :=
  (fun out (j : Fin 4) =>
      (Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems out)).getD j.val 0) <$>
    RoK.Duplex.hash (Duplex.rootOf (X.keyTag kind)) (X.keyInput kind) 4

/-- On the fixed sponge the computation returns the kind's `ppElems`. -/
theorem run_keyElemsM (kind : CircuitKind) :
    (X.keyElemsM kind).run X.sponge.permute = X.ppElems.get kind := by
  rw [keyElemsM, OracleComp.run_map]
  cases kind <;> rfl

/-- A kind's key calls the sponge's permutation at most `hashCalls 12 keyLen 4` times. -/
theorem queryBound_keyElemsM (kind : CircuitKind) :
    (X.keyElemsM kind).QueryBound (RoK.Duplex.hashCalls 12 (X.keyLen kind) 4) := by
  have h := (RoK.Duplex.queryBound_hash (r := Duplex.rate) (Duplex.rootOf (X.keyTag kind))
    (X.keyInput kind) 4).map
    (f := fun out (j : Fin 4) =>
      (Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems out)).getD j.val 0)
  rwa [X.length_keyInput] at h

/-- **The scheme's key as a computation**: each kind's key. -/
def keyM : SpongeComp q (Slots (Fin 4 → Fin q)) :=
  (X.keyElemsM .light).bind fun kl => (X.keyElemsM .refresh).bind fun kr => .pure ⟨kl, kr⟩

/-- On the fixed sponge the computation returns `ppElems`. -/
theorem run_keyM : X.keyM.run X.sponge.permute = X.ppElems := by
  rw [keyM, OracleComp.run_bind, OracleComp.run_bind, X.run_keyElemsM, X.run_keyElemsM]
  rfl

/-- **The fixed-sponge calls of the key**: each kind's digest of `keyLen` elements. -/
def keyCalls : ℕ :=
  RoK.Duplex.hashCalls 12 (X.keyLen .light) 4 + RoK.Duplex.hashCalls 12 (X.keyLen .refresh) 4

/-- **The key takes at most `keyCalls` calls of the fixed sponge's permutation.** -/
theorem queryBound_keyM : X.keyM.QueryBound X.keyCalls :=
  (X.queryBound_keyElemsM .light).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    fun _ _ => Nat.add_zero (RoK.Duplex.hashCalls 12 (X.keyLen .refresh) 4) ▸
      (X.queryBound_keyElemsM .refresh).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
        fun _ _ => .pure _ 0

end Key

namespace VariantR

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-- **The deployed final verifier of variant R that computes its key.** It computes each kind's
key digest on the fixed sponge, then runs `verifierWithM` under that key. -/
noncomputable def keyedVerifierM (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    OracleComp (R.Query rt) (R.Query rt) Prop :=
  (X.keyM.embed Sum.inl (Sum.elim id fun _ => 0)).bind fun key => R.verifierWithM key claim

/-- With the fixed sponge answering its calls, the verifier that computes its key returns what
`verifierM` returns under the constant key. -/
theorem run_keyedVerifierM (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.keyedVerifierM claim).run (Sum.map X.sponge.permute O) =
      (R.verifierM claim).run (Sum.map X.sponge.permute O) := by
  rw [keyedVerifierM, OracleComp.run_bind, OracleComp.run_embed,
    show (fun t => Sum.elim id (fun _ => 0) (Sum.map X.sponge.permute O (Sum.inl t))) =
      X.sponge.permute from rfl, X.run_keyM]
  rfl

/-- **The deployed final verifier accepts a claim on `O` exactly when the verifier that computes
its key returns a true proposition.** -/
theorem rAccepts_iff_keyedVerifierM (hX : X.sponge = Duplex.v1) (hq : q ≤ 2 ^ 64)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : X.K + 1 < 2 ^ 32)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    R.RAccepts O claim ↔ (R.keyedVerifierM claim).run (Sum.map X.sponge.permute O) := by
  rw [R.run_keyedVerifierM O claim]
  exact R.rAccepts_iff_verifierM hX hq hℓ hℓ₂ hK O claim

/-- **One deployed final verification, its key computed, makes at most
`keyCalls + (spongeCalls + finalCalls)` permutation calls**, on every claim, of any number of
steps, and on every answer of either permutation. -/
theorem queryBound_keyedVerifierM (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.keyedVerifierM (rt := rt) claim).QueryBound
      (X.keyCalls + (R.spongeCalls + R.finalCalls rt)) :=
  (X.queryBound_keyM.embed _ _).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    fun key _ => R.queryBound_verifierWithM hr hw hmid key claim

end VariantR

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
