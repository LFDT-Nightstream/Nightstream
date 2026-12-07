import ProtogaLattice.Proofs.Compression.Akita.StageOne.Soundness
import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Replay

/-!
# The witness behind the replayed Stage 2 range-image claim

Akita d50f700 `stages/stage2.rs::{replay_stage2,validate_stage2_replay}`. The
input uses the public ring-switch scalar and the coefficient-packing opening. The
terminal equation consumes the two prepared weights and the witness sent after the rounds.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoSoundness

open CompressedArgument Compression.Lib AkitaStageTwoRelation
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] AkitaRootVerifier.read AkitaRingSwitch.shape AkitaStageTwoInput.opening
  AkitaRingSwitchVerifier.publicClaim AkitaStageTwoReplay.read AkitaStageTwoInput.read AkitaStageOne.read

variable {row : ℕ × ℕ} {root : AkitaRootVerifier.Root} {draw : AkitaRootSponge.Draw}
  {s : AkitaSuccessor.Checkpoint} {t : AkitaRingSwitch.Checkpoint} {one : AkitaStageOne.Checkpoint}
  {mix : AkitaStageTwoInput.Checkpoint} {two : AkitaStageTwoReplay.Checkpoint}

def BatchOrRound (table : Tables E) (one : AkitaStageOne.Checkpoint)
    (mix : AkitaStageTwoInput.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) (scalar opening : E) : Prop :=
  mix.batch.challenge ∈ batchRoots table one.point one.rangeImage scalar opening ∨
    AkitaStageTwoRounds.Collision (rounds table one.point mix.batch.challenge) two.steps [] mix.inputClaim

def Validated (one : AkitaStageOne.Checkpoint) (mix : AkitaStageTwoInput.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (linear binary : E) : Prop :=
  two.outputClaim = output mix.batch.challenge (eqEval one.point two.point) linear binary two.witness

theorem point_length (oneRead : AkitaStageOne.read row t = some one)
    (twoRead : AkitaStageTwoReplay.read row mix = some two) : two.point.length = one.point.length := by
  obtain ⟨g,shape,dims,_⟩ := (AkitaStageOne.read_iff ..).mp oneRead
  obtain ⟨g',shape',len,points,_,_⟩ := AkitaStageTwoReplay.verified _ _ _ twoRead
  cases Option.some.inj (shape.symm.trans shape')
  have first := (AkitaStageOne.verified _ _ _ oneRead).1
  rw [← points,List.length_map,len,← dims.1,← first,AkitaStageOne.Checkpoint.point,List.length_map]

theorem classify (oneRead : AkitaStageOne.read row t = some one)
    (inputRead : AkitaStageTwoInput.read root draw t (AkitaRingSwitchVerifier.publicClaim root s t) one = some mix)
    (twoRead : AkitaStageTwoReplay.read row mix = some two) (table : Tables E)
    (wrong : one.rangeImage ≠ mle one.point (fun i => AkitaDigitRange.image (table.witness i))) :
    BatchOrRound table one mix two (AkitaRingSwitchVerifier.publicClaim root s t) (AkitaStageTwoInput.opening root draw t) ∨
      two.witness ≠ mle two.point table.witness ∨
      ¬ Validated one mix two (mle two.point table.linear) (mle two.point table.binary) := by
  let scalar := AkitaRingSwitchVerifier.publicClaim root s t
  let opening := AkitaStageTwoInput.opening root draw t
  let beta := mix.batch.challenge
  obtain ⟨_,_,_,op,mixed,_⟩ := (AkitaStageTwoInput.read_iff ..).mp inputRead
  obtain ⟨_,_,_,points,_,endpoint⟩ := AkitaStageTwoReplay.verified _ _ _ twoRead
  have len := point_length oneRead twoRead
  by_cases agree : mix.inputClaim = truth table one.point beta []
  · left; left
    apply batch_root table one.point one.rangeImage scalar opening beta wrong
    rw [show opening = mix.openingClaim from op]
    exact mixed.trans agree
  have width : two.steps.length = one.point.length := by simpa only [← points,List.length_map] using len
  rcases AkitaStageTwoRounds.trajectory (model table one.point beta) two.steps [] mix.inputClaim
    (by simp [width]) agree with collision | mismatch
  · exact Or.inl (Or.inr collision)
  · right
    rw [endpoint,List.nil_append,points,final table one.point two.point beta len] at mismatch
    by_cases bound : two.witness = mle two.point table.witness
    · exact Or.inr (fun valid => mismatch (by simpa only [Validated,bound,beta] using valid))
    · exact Or.inl bound

theorem checked (oneRead : AkitaStageOne.read row t = some one)
    (inputRead : AkitaStageTwoInput.read root draw t (AkitaRingSwitchVerifier.publicClaim root s t) one = some mix)
    (twoRead : AkitaStageTwoReplay.read row mix = some two) (table : Tables E)
    (wrong : one.rangeImage ≠ mle one.point (fun i => AkitaDigitRange.image (table.witness i)))
    (linear binary : E) (pass : Validated one mix two linear binary) :
    BatchOrRound table one mix two (AkitaRingSwitchVerifier.publicClaim root s t) (AkitaStageTwoInput.opening root draw t) ∨
      two.witness ≠ mle two.point table.witness ∨ linear ≠ mle two.point table.linear ∨ binary ≠ mle two.point table.binary := by
  rcases classify oneRead inputRead twoRead table wrong with hit | witness | mismatch
  · exact Or.inl hit
  · exact Or.inr (Or.inl witness)
  · by_cases h : linear = mle two.point table.linear
    · exact Or.inr (Or.inr (Or.inr fun b => mismatch (h ▸ b ▸ pass)))
    · exact Or.inr (Or.inr (Or.inl h))

theorem two_stages (oneRead : AkitaStageOne.read row t = some one)
    (inputRead : AkitaStageTwoInput.read root draw t (AkitaRingSwitchVerifier.publicClaim root s t) one = some mix)
    (twoRead : AkitaStageTwoReplay.read row mix = some two) (table : Tables E)
    (linear binary : E) (pass : Validated one mix two linear binary) :
    let images := fun i => AkitaDigitRange.image (table.witness i)
    let taus := AkitaStageOne.equalityPoint t.tau0
    mle taus (fun i => AkitaDigitRange.leaf (images i)) = 0 ∨
      AkitaFactored.Repair (AkitaDigitRounds.terminal images) (AkitaDigitRounds.honest images taus)
        (AkitaStageOne.steps t.tau0 one.rounds) [] 0 ∨
      BatchOrRound table one mix two (AkitaRingSwitchVerifier.publicClaim root s t) (AkitaStageTwoInput.opening root draw t) ∨
      two.witness ≠ mle two.point table.witness ∨ linear ≠ mle two.point table.linear ∨ binary ≠ mle two.point table.binary := by
  rcases AkitaStageOneSoundness.classify row t one oneRead table.witness with zero | repaired | wrong
  · exact Or.inl zero
  · exact Or.inr (Or.inl repaired)
  · exact Or.inr (Or.inr (checked oneRead inputRead twoRead table wrong linear binary pass))

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoSoundness
