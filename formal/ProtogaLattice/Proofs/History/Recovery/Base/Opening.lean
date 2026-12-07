import ProtogaLattice.Proofs.Compression.Akita.Terminal.Range.Power
import ProtogaLattice.Proofs.History.Extraction.Fold.Leaf
import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-! # Recovering the fresh opening from an honest singleton lane proof -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseOpening

open Math Protocols Protocols.IVC AdaptiveFoldGame
attribute [local instance] Circuit.fact_nonSquare_v1

open Matrix

section
variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (NonSquare q r)] [NeZero N] (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

def claim (ps : X.ProverState) : FoldClaim X.types :=
  ⟨ps.run.index, ps.run.acc, ps.fresh, (X.fold ps).1, (X.fold ps).2.acc, (X.fold ps).2.w⟩

theorem singleton_proof (layout : X.Layout) (z0 : Fin X.zw → Fin q) (ω : Fin X.ww → Fin q) :
    let f := claim X (X.proveStep layout z0 0 (X.startState z0) ω)
    X.prove layout z0 [ω] = some ⟨f.running, f.fresh, f.proof, f.witness⟩ := rfl

def challenge (f : FoldClaim X.types) :=
  (laneChallenges X.xof ⟨Duplex.bytesOfElems (List.ofFn X.ppElems), f.folds,
    f.running, f.fresh.1, f.fresh.2⟩ f.proof).c

theorem witness (hq : q ≤ 2^64) (ps : X.ProverState) (committed : ps.fresh.1 = X.key *ᵥ ps.w) :
    (claim X ps).witness = ps.run.w + X.foldChallenge (claim X ps) • ps.w := by
  change (X.fold ps).2.w = ps.run.w +
    (laneChallenges X.xof ⟨Duplex.bytesOfElems (List.ofFn X.ppElems), ps.run.index, ps.run.acc,
      ps.fresh.1, ps.fresh.2⟩ (X.fold ps).1).c • ps.w
  rw [X.bytesOfElems_ppElems, committed, X.fold_eq hq]
  rfl

end

set_option maxRecDepth 8000

variable (a : Application) (seed : List UInt8)
local notation "lay" => v1LaneLayout a.room seed a.block a.spans

def fromChallenge (c : RqC Params.v1Modulus 64) (w : Fin (2^19) → RqC Params.v1Modulus 64) :=
  let inv := Lane.AkitaTerminalPower.challengeInverse c
  fun j => inv * w j

def recover (f : FoldClaim (a.lane seed).types) : (a.lane seed).types.FreshWitness :=
  fromChallenge (challenge (a.lane seed) f) f.witness

def fromProof (p : FinalProof (a.lane seed).types (a.lane seed).types.RunningWitness) :=
  recover a seed ⟨0, p.running, p.fresh, p.proof, laneInitAcc, p.decider⟩

theorem inverse (f : FoldClaim (a.lane seed).types) (nz : RqC.toRq ((a.lane seed).foldChallenge f) ≠ 0) :
    let c := (a.lane seed).foldChallenge f
    c * Lane.AkitaTerminalPower.challengeInverse c = 1 := by
  have zeroMem : 0 ∈ Params.nega64ChallengeSet.C := by
    rw [Params.nega64ChallengeSet_C, mem_negaChallenges_iff (by decide)]
    intro j
    simp
  have unit := Params.nega64ChallengeSet.isUnit_sub _ (challenge_mem a seed f) 0 zeroMem nz
  rw [sub_zero] at unit
  exact Lane.AkitaTerminalPower.challengeInverse_correct _ unit

theorem recover_eq (ps : (a.lane seed).ProverState) (initial : ps.run.w = 0)
    (committed : ps.fresh.1 = (a.lane seed).key *ᵥ ps.w)
    (nz : RqC.toRq ((a.lane seed).foldChallenge (claim (a.lane seed) ps)) ≠ 0) :
    recover a seed (claim (a.lane seed) ps) = ps.w := by
  have w := witness (a.lane seed) (by decide) ps committed
  rw [initial, zero_add] at w
  let c := (a.lane seed).foldChallenge (claim (a.lane seed) ps)
  change Lane.AkitaTerminalPower.challengeInverse c • (claim (a.lane seed) ps).witness = _
  rw [w, smul_smul, mul_comm, inverse a seed _ nz, one_smul]

theorem singleton (spans : a.block.FitsSpans a.spans) (z0 : Fin (a.lane seed).zw → Fin Params.v1Modulus)
    (ω : Fin (a.lane seed).ww → Fin Params.v1Modulus) (valid : (a.lane seed).valid z0 ω) :
    let ps := (a.lane seed).proveStep lay z0 0 ((a.lane seed).startState z0) ω
    let f := claim (a.lane seed) ps
    (a.lane seed).prove lay z0 [ω] = some ⟨f.running, f.fresh, f.proof, f.witness⟩ ∧
      (RqC.toRq ((a.lane seed).foldChallenge f) ≠ 0 →
        recover a seed f = ps.w ∧ f.Extracted (a.relation seed) (.inl (0, recover a seed f))) := by
  intro ps f
  refine ⟨singleton_proof _ _ _ _, fun nz => ?_⟩
  have honest := LaneIVC.proveStep_zero_honest (X := a.lane seed) (le_refl 2) Params.nega64ChallengeSet
    lay (Circuit.laneFprime_v1_encodes a.room seed a.block a.spans a.fits spans).2.2 z0 ω valid
  have eqn := recover_eq a seed ps rfl honest.fresh nz
  refine ⟨eqn, ?_⟩
  change (a.relation seed).running f.folds f.running 0 ∧ (a.relation seed).fresh f.fresh (recover a seed f)
  rw [eqn]
  exact ⟨laneDecide_mono _ _ _ _ _ (Nat.zero_le _) (laneDecide_init _ _ _ _ _), honest.fresh.symm, honest.norm, honest.sat⟩

theorem fromProof_eq (f : FoldClaim (a.lane seed).types) (base : f.folds = 0) :
    fromProof a seed ⟨f.running, f.fresh, f.proof, f.witness⟩ = recover a seed f := by
  change fromChallenge ((laneChallenges _ ⟨_,0,_,_,_⟩ _).c) _ =
    fromChallenge ((laneChallenges _ ⟨_,f.folds,_,_,_⟩ _).c) _
  rw [base]

theorem read_emitted (f : FoldClaim (a.lane seed).types) (base : f.folds = 0)
    (p : Option (FinalProof (a.lane seed).types (a.lane seed).types.RunningWitness))
    (emitted : p = some ⟨f.running, f.fresh, f.proof, f.witness⟩) :
    p.map (fromProof a seed) = some (recover a seed f) := by
  rw [emitted, Option.map_some, fromProof_eq a seed f base]

theorem singleton_output (spans : a.block.FitsSpans a.spans)
    (z0 : Fin (a.lane seed).zw → Fin Params.v1Modulus)
    (ω : Fin (a.lane seed).ww → Fin Params.v1Modulus) (valid : (a.lane seed).valid z0 ω) :
    let X := a.lane seed
    let ps := X.proveStep lay z0 0 (X.startState z0) ω
    let f := claim X ps
    RqC.toRq (X.foldChallenge f) ≠ 0 →
      (X.prove lay z0 [ω]).map (fromProof a seed) = some ps.w := by
  intro X ps f nz
  have h := singleton a seed spans z0 ω valid
  exact (read_emitted a seed f rfl _ h.1).trans (congrArg some (h.2 nz).1)

theorem start_emitted {T : Types} (S : Scheme T) (z0 zn : T.State) (f : FoldClaim T)
    (p : Option (FinalProof T T.RunningWitness))
    (emitted : p = some ⟨f.running, f.fresh, f.proof, f.witness⟩) (base : f.folds = 0)
    (verified : S.verify S.key 0 f.running f.fresh f.proof = some f.folded) :
    Pending.start S (fun _ _ w => w) ⟨1,z0,zn,p⟩ = .fold 1 z0 zn [] f := by
  cases f
  subst p
  simp_all [Pending.start]

theorem singleton_pending_of_honest {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
    [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (h5 : 5 ≤ q)
    (hM : N ≤ M) (hb : 2 ≤ X.b) (hL : 1 ≤ X.L) (Ch : ChallengeSet (negaNorm q N))
    (mem : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (layout : X.Layout)
    (hl : X.FPrimeComplete layout) (z0 : Fin X.zw → Fin q) (ω : Fin X.ww → Fin q)
    (valid : X.valid z0 ω) :
    let ps := X.proveStep layout z0 0 (X.startState z0) ω
    Pending.start X.scheme (fun _ _ w => w) ⟨1,z0,X.F z0 ω,X.prove layout z0 [ω]⟩ =
      .fold 1 z0 (X.F z0 ω) [] (claim X ps) := by
  intro ps
  apply start_emitted _ _ _ _ _ (singleton_proof _ _ _ _) rfl
  have honest := LaneIVC.proveStep_zero_honest hb Ch layout hl z0 ω valid
  exact (LaneIVC.fold_honest hq h5 hM hb Ch mem z0 honest le_rfl hL).1

theorem singleton_pending (spans : a.block.FitsSpans a.spans)
    (z0 : Fin (a.lane seed).zw → Fin Params.v1Modulus)
    (ω : Fin (a.lane seed).ww → Fin Params.v1Modulus) (valid : (a.lane seed).valid z0 ω) :
    let X := a.lane seed
    let ps := X.proveStep lay z0 0 (X.startState z0) ω
    Pending.start X.scheme (fun _ _ w => w) ⟨1,z0,X.F z0 ω,X.prove lay z0 [ω]⟩ =
      .fold 1 z0 (X.F z0 ω) [] (claim X ps) := by
  apply singleton_pending_of_honest _ (by decide) (by decide) le_rfl (le_refl 2)
    (show 1 ≤ 64 by decide) Params.nega64ChallengeSet _ _
    (Circuit.laneFprime_v1_encodes a.room seed a.block a.spans a.fits spans).2.2 _ _ valid
  rw [Params.nega64ChallengeSet_C]
  exact fun _ h => h

end ProtogaLattice.Exec.IVC.CheckpointBaseOpening
