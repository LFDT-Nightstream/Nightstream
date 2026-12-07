import ProtogaLattice.Proofs.History.Checkpoint.Replay.Trials.ProfileTrial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Average

/-! # Conditional retries of the six-block initial squeeze from the selected checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointWalkTrial
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointInitialWalk
  CheckpointFullRetry CheckpointSampledWork CheckpointNestedBlock Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus
abbrev Coin (slack : ℕ) := Fin (InteractiveGame.sampleWidth ((Q^12)^6) slack) → Bool
abbrev World := Equiv.Perm Block
variable {V : Type} {h : History} {x : Block}
variable (read : World → Option V) (bad : World × V → Rates → Bool)

open scoped Classical in
noncomputable def onProfile {cs : Profile} (ok : FreshProfile h x cs)
    (n slack : ℕ) (bits : Retry.Tape (Coin slack) n) (p : CheckpointInitialResample.Completion h x cs) :=
  CheckpointProfileTrial.run (CheckpointInitialResample.separate ok) (fun q => read q.val)
    (fun v => bad (v.1.val,v.2)) (CheckpointInitialResample.sample slack) n p bits

open scoped Classical in
noncomputable def run (p : CheckpointFullOutput.Completion h) (x : Block)
    (n slack : ℕ) (bits : Retry.Tape (Coin slack) n) : Option (V × World × V) × ℕ :=
  if ok : FreshProfile h x (profile p.val x) then
    let result := onProfile read bad ok n slack bits ⟨p.val,p.property,rfl⟩
    (result.1.map (fun v => (v.1,v.2.1.val,v.2.2)),result.2)
  else (none,0)

theorem onProfile_result {cs : Profile} (ok : FreshProfile h x cs) (n slack : ℕ) (bits : Retry.Tape (Coin slack) n)
    (p q : CheckpointInitialResample.Completion h x cs) (v w : V)
    (hit : (onProfile read bad ok n slack bits p).1 = some (v,q,w)) :
    read p.val = some v ∧ read q.val = some w ∧ bad (q.val,w) (rates p.val x) = false :=
  CheckpointProfileTrial.result _ _ _ _ _ _ _ _ _ _ hit

theorem run_result (p : CheckpointFullOutput.Completion h) (x : Block) (n slack : ℕ) (bits : Retry.Tape (Coin slack) n)
    (v : V) (q : World) (w : V) (hit : (run read bad p x n slack bits).1 = some (v,q,w)) :
    read p.val = some v ∧ read q = some w ∧ RoK.Agrees q h ∧ bad (q,w) (rates p.val x) = false := by
  classical
  unfold run at hit
  split at hit
  next ok =>
    obtain ⟨⟨orig,alt,other⟩,yes,eq⟩ := Option.map_eq_some_iff.mp hit
    obtain ⟨rfl,rfl,rfl⟩ := Prod.mk.inj eq |>.imp_right Prod.mk.inj
    obtain ⟨first,second,good⟩ := onProfile_result read bad ok n slack bits _ alt orig other yes
    exact ⟨first,second,alt.property.1,good⟩
  next => contradiction

open scoped Classical in
theorem profile_rate {cs : Profile} (ok : FreshProfile h x cs) (p₀ : CheckpointInitialResample.Completion h x cs)
    (n slack : ℕ) (δ : ℝ) (δpos : 0 ≤ δ) (small : ∀ q w, read q = some w → (𝔼 r, flag (bad (q,w) r)) ≤ δ) :
    (𝔼 p : CheckpointInitialResample.Completion h x cs, win (read p.val)) -
      (𝔼 p, 𝔼 bits, win (onProfile read bad ok n slack bits p).1) ≤ 1/((n:ℝ)+1)+n*(1/2^slack)+δ := by
  classical
  let : Nonempty (CheckpointInitialResample.Reference h x cs) := ⟨((CheckpointInitialResample.separate ok) p₀).1⟩
  exact CheckpointProfileTrial.fixed_rate _ _ _ _ n slack (CheckpointInitialResample.sample_bias slack)
    δ δpos (fun q => small q.val)

open scoped Classical in
theorem profile_work {cs : Profile} (ok : FreshProfile h x cs) (p₀ : CheckpointInitialResample.Completion h x cs) (n slack : ℕ) :
    (𝔼 p, 𝔼 bits, ((onProfile read bad ok n slack bits p).2 : ℝ)) ≤ 1+workBias n slack := by
  classical
  let : Nonempty (CheckpointInitialResample.Reference h x cs) := ⟨((CheckpointInitialResample.separate ok) p₀).1⟩
  exact CheckpointProfileTrial.fixed_work _ _ _ _ n slack (CheckpointInitialResample.sample_bias slack)

theorem same_profile {cs : Profile} (ok : FreshProfile h x cs)
    (p : CheckpointInitialResample.Completion h x cs) (n slack : ℕ) (bits : Retry.Tape (Coin slack) n) :
    run read bad ⟨p.val,p.property.1⟩ x n slack bits =
      let out := onProfile read bad ok n slack bits p
      (out.1.map (fun v => (v.1,v.2.1.val,v.2.2)),out.2) := by
  obtain ⟨p,agree,rfl⟩ := p
  simp only [run,dite_eq_left ok]

open scoped Classical in
theorem fixed_rate (p₀ : CheckpointFullOutput.Completion h) (fresh : x ∉ h.map Prod.fst)
    (N n slack : ℕ) (size : h.length ≤ N) (room : N+6 ≤ Q^12)
    (δ : ℝ) (δpos : 0 ≤ δ) (small : ∀ q w, read q = some w → (𝔼 r, flag (bad (q,w) r)) ≤ δ) :
    (𝔼 p : CheckpointFullOutput.Completion h, win (read p.val)) -
      (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, win (run read bad p x n slack bits).1) ≤
        1/((n:ℝ)+1)+n*(1/2^slack)+δ+CheckpointInitialAverage.capLoss N := by
  classical
  let score (p : CheckpointFullOutput.Completion h) := win (read p.val) - 𝔼 bits, win (run read bad p x n slack bits).1
  rw [← expect_sub_distrib]
  change (𝔼 p, score p) ≤ _
  have bound := CheckpointInitialAverage.restrict_mean p₀ fresh score (1/((n:ℝ)+1)+n*(1/2^slack)+δ)
    (by positivity) 1 zero_le_one N size room
  rw [one_mul] at bound
  apply bound
  · intro cs ok live
    simp only [score,same_profile read bad ok,win,Option.isSome_map,expect_sub_distrib]
    exact profile_rate read bad ok live.some n slack δ δpos small
  · intro p off
    simp only [score,run,dite_eq_right off,win,Option.isSome_none,Bool.false_eq_true,ite_false,expect_const_zero,sub_zero]
    split <;> norm_num

open scoped Classical in
theorem fixed_work (p₀ : CheckpointFullOutput.Completion h) (fresh : x ∉ h.map Prod.fst)
    (N n slack : ℕ) (size : h.length ≤ N) (room : N+6 ≤ Q^12) :
    (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, ((run read bad p x n slack bits).2 : ℝ)) ≤ 1+workBias n slack := by
  classical
  let score (p : CheckpointFullOutput.Completion h) := 𝔼 bits, ((run read bad p x n slack bits).2 : ℝ)
  change (𝔼 p, score p) ≤ _
  have bound := CheckpointInitialAverage.restrict_mean p₀ fresh score (1+workBias n slack)
    (by linarith [workBias_nonneg n slack]) 0 le_rfl N size room
  rw [zero_mul,add_zero] at bound
  apply bound
  · intro cs ok live
    simp only [score,same_profile read bad ok]
    exact profile_work read bad ok live.some n slack
  · intro p off
    simp [score,run,off]

end ProtogaLattice.Exec.IVC.CheckpointWalkTrial
