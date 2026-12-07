import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-!
# Extending an accepted clear-witness lane proof

HyperNova Definition 29 permits an adversary to choose the prefix proof. DR-018's final
decider gives the updater the witness for the accumulator produced by verifying the prefix fold.
-/

namespace ProtogaLattice.Exec.IVC.LaneIVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (NonSquare q r)] [NeZero N] (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- Resume a positive-length prefix with the verified accumulator and its clear decider witness. -/
def resumeState (lay : X.Layout) (i : ℕ) (z0 zi : Fin X.zw → Fin q)
    (p : FinalProof X.types X.types.RunningWitness) (U : X.types.Running)
    (ω : Fin X.ww → Fin q) : ProverState X :=
  let inp : Input X.types := ⟨X.ppElems, i, z0, zi, p.running, p.fresh, ω, p.proof⟩
  let out : Output X.types :=
    ⟨X.F zi ω, U, X.stateHash ⟨X.ppElems, i + 1, z0, X.F zi ω, U⟩⟩
  let z := lay.write inp out
  let w := X.lay.encodeLaneC z
  ⟨X.F zi ω, ⟨U, p.decider, i⟩, (X.key *ᵥ w, X.dk.cs.pubOf z), w⟩

/-- The caller supplies an accepted prefix below the step cap and valid advice for its next step. -/
def extendPrefix (lay : X.Layout) (i : ℕ) (z0 zi : Fin X.zw → Fin q)
    (p : Option (FinalProof X.types X.types.RunningWitness)) (ω : Fin X.ww → Fin q) :
    Option (FinalProof X.types X.types.RunningWitness) := do
  let ps ← match p with
    | none => some (X.proveStep lay z0 0 (X.startState z0) ω)
    | some p => do
      let (U, _) ← laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits
        ⟨X.pp, i - 1, p.running, p.fresh.1, p.fresh.2⟩ (encodeStackProof p.proof)
      pure (X.resumeState lay i z0 zi p U ω)
  let (proof, updated) := X.fold ps
  return ⟨ps.run.acc, ps.fresh, proof, updated.w⟩

variable {X}

theorem resumeState_honest (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N)) (hT : Ch.T = X.T)
    (lay : X.Layout) (hlay : X.FPrimeComplete lay) {i : ℕ} {z0 zi : Fin X.zw → Fin q}
    {p : FinalProof X.types X.types.RunningWitness} {U : X.types.Running}
    (hi : 0 < i) (hq : i + 1 < q) (out : X.scheme.out p.fresh = X.scheme.hash ⟨X.ppElems, i, z0, zi, p.running⟩)
    (fold : X.scheme.verify X.ppElems (i - 1) p.running p.fresh p.proof = some U)
    (decide : X.finalCheck i U p.decider) (ω : Fin X.ww → Fin q) (valid : X.valid zi ω) :
    Honest Ch z0 (i + 1) (X.resumeState lay i z0 zi p U ω) := by
  let inp : Input X.types := ⟨X.ppElems, i, z0, zi, p.running, p.fresh, ω, p.proof⟩
  let next : Output X.types :=
    ⟨X.F zi ω, U, X.stateHash ⟨X.ppElems, i + 1, z0, X.F zi ω, U⟩⟩
  have tr : X.scheme.Transition inp next := ⟨valid, rfl, rfl, Or.inr ⟨hi, out, fold⟩⟩
  obtain ⟨norm, sat, hash⟩ := honest_write hb lay hlay inp next tr hq
  exact ⟨rfl, by simpa only [Nat.add_sub_cancel, hT, ← Nat.mul_assoc, resumeState] using decide.2,
    norm, sat, rfl, hash⟩

theorem extendPrefix_accepts (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T = X.T) (hLq : X.L < q) (lay : X.Layout) (hlay : X.FPrimeComplete lay)
    {i : ℕ} (cap : i < X.L) {z0 zi : Fin X.zw → Fin q}
    {p : Option (FinalProof X.types X.types.RunningWitness)} (accept : X.verify i z0 zi p = .ok ())
    (ω : Fin X.ww → Fin q) (valid : X.valid zi ω) :
    X.verify (i + 1) z0 (X.F zi ω) (X.extendPrefix lay i z0 zi p ω) = .ok () := by
  have hpre := (X.verifyAccepts i z0 zi p).mp accept
  obtain ⟨ps, honest, hz, hp⟩ : ∃ ps : ProverState X, Honest Ch z0 (i + 1) ps ∧
      ps.zi = X.F zi ω ∧ X.extendPrefix lay i z0 zi p ω =
        some ⟨ps.run.acc, ps.fresh, (X.fold ps).1, (X.fold ps).2.w⟩ := by
    cases p with
    | none =>
      change i = 0 ∧ zi = z0 at hpre
      obtain ⟨hi, hz⟩ := hpre
      subst i
      subst zi
      exact ⟨_, proveStep_zero_honest hb Ch lay hlay z0 ω valid, rfl, rfl⟩
    | some p =>
      obtain ⟨hi, hhash, U, hv, hd⟩ := hpre
      change 0 < i at hi
      change X.scheme.verify X.ppElems (i - 1) p.running p.fresh p.proof = some U at hv
      refine ⟨_, resumeState_honest hb Ch hT lay hlay hi (by omega) hhash hv hd ω valid, rfl, ?_⟩
      rw [scheme_verify] at hv
      cases hf : laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits
          ⟨X.pp, i - 1, p.running, p.fresh.1, p.fresh.2⟩ (encodeStackProof p.proof) with
      | none => simp [hf] at hv
      | some v =>
        simp only [hf, Option.map_some, Option.some.injEq] at hv
        subst U
        simp [extendPrefix, hf]
  obtain ⟨hv, hd, -⟩ := fold_honest hq h5 hM hb Ch hC z0 honest (by omega) (by omega)
  apply (X.verifyAccepts _ _ _ _).mpr
  rw [hp]
  exact ⟨Nat.zero_lt_succ i, hz ▸ honest.out, _, hv, cap, by simpa only [hT, Nat.mul_assoc] using hd⟩

end ProtogaLattice.Exec.IVC.LaneIVC

namespace ProtogaLattice.Exec.IVC
open Circuit
attribute [local instance] fact_nonSquare_v1

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

set_option maxRecDepth 100000 in
theorem v1Prefix_accepts (seed : List UInt8) (B : Block Params.v1Modulus 4) (spans : List Span)
    (fits : V1LaneFits h8 B spans) (span : B.FitsSpans spans) :
    let X := v1LaneIVC h8 seed B spans
    ∀ i < 64, ∀ z0 zi p, X.verify i z0 zi p = .ok () → ∀ ω, X.valid zi ω →
      X.verify (i + 1) z0 (X.F zi ω) (X.extendPrefix (v1LaneLayout h8 seed B spans) i z0 zi p ω)
        = .ok () := by
  intro X i cap z0 zi p ok ω valid
  have hC : ∀ x ∈ Math.negaChallenges Params.v1Modulus 64 2, x ∈ Params.nega64ChallengeSet.C :=
    fun x hx => by rwa [Params.nega64ChallengeSet_C]
  exact LaneIVC.extendPrefix_accepts (by norm_num [Params.v1Modulus]) (by norm_num [Params.v1Modulus])
    le_rfl (le_refl 2) Params.nega64ChallengeSet hC Params.nega64ChallengeSet_T
    (by change 64 < Params.v1Modulus; norm_num [Params.v1Modulus])
    (v1LaneLayout h8 seed B spans) (laneFprime_v1_encodes h8 seed B spans fits span).2.2
    cap ok ω valid

end ProtogaLattice.Exec.IVC
