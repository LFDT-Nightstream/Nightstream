import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Path
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Event

/-!
# A failure of the compiled step is a squeeze event of the run

Paper: ePrint 2025/753, Theorem 10.3, whose proof cites the Fiat-Shamir step and does not state
it. Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The deterministic part of the non-interactive proof. `fails_stepHits`
(`Proofs.Accumulation.Hash.Compiled.Path`) turns a failure into a draw of the transcript's own
path in its bad set, and `game_visits_of_stage_bad`
(`Proofs.Accumulation.Hash.Compiled.Event`) turns a stage's bad squeeze into the event that
`Duplex.card_squeezeEvent_le` counts. This module joins them.

* `Stage.bad_first`, `Stage.bad_second`: `Stage.Bad` of a stage whose last message is a round
  of a sum-check.
* `firstOps_take_prefix_transcript`, `secondOps_take_prefix_transcript`, `secondOps_nil`: the
  operations up to each squeeze start the transcript.
* `exists_stage_bad_of_stepHits`: a draw of the transcript's path in its bad set is the squeeze
  of a valid stage of the transcript that is `Stage.Bad`. The stage is the head for a `τ_i`,
  `τ` or `ω`, the first `j + 1` messages of the first sum-check for `γ_j`, the new root for the
  shift queries or `ξ`, and the first `j + 1` messages of the second sum-check for `α_j`.
* `treeEsc_fresh_subset_compiledEsc`, `treeEsc_acc_subset_compiledEsc`: `compiledEsc` holds the
  two events of `fails_hits`.
* `fails_visits`: where the compiled step fails on a run with no escape of `compiledEsc`, the
  run visits `squeezeEvent n (stageBad roots n)` for `n` one of the three squeeze sizes.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

section Ops

variable (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof)

/-- The operations up to a squeeze of the first sum-check start the transcript. -/
theorem firstOps_take_prefix_transcript (i : ℕ) :
    Z.firstOps x π.μs ((List.ofFn π.first).take i) <+: Z.transcriptOps x new π := by
  rw [transcriptOps, secondOps, midOps, ← Z.firstOps_append_drop x π.μs (List.ofFn π.first) i]
  simp only [List.append_assoc]
  exact List.prefix_append _ _

/-- The operations up to a squeeze of the second sum-check start the transcript. -/
theorem secondOps_take_prefix_transcript (i : ℕ) :
    Z.secondOps x π.μs π.first new.root π.ν₀ new.claim.η ((List.ofFn π.second).take i) <+:
      Z.transcriptOps x new π :=
  ⟨Z.roundOps (((List.ofFn π.second).drop i).map Z.encVec), Z.secondOps_append_drop ..⟩

theorem secondOps_nil (μs : Fin Z.fresh.width → K)
    (first : Fin lam → Fin (Z.step.roundDegree + 1) → K) (rt : Z.acc.Digest) (ν₀ η : K) :
    Z.secondOps x μs first rt ν₀ η [] = Z.midOps x μs first rt ν₀ η := by
  simp [secondOps, roundOps]

end Ops

namespace Stage

variable {Z} [DecidableEq F] [Fintype K] [DecidableEq K] (st : Z.Stage)
  (O : Block F r c → Block F r c) (w : List (PermQuery (Block F r c) × Block F r c))
  (l : List F)

/-- `Stage.Bad` of a stage whose last message is a round of the first sum-check: the challenge
of that round is in its bad set. -/
theorem bad_first (hm : st.mid = none) (hf : st.first ≠ []) :
    st.Bad O w l ↔
      FirstHitAt Z.step lam
        (Level.start ((Z.readInput w st.x).claims Z.step.system st.μs (st.head O).1)
          (Z.readInput w st.x).words (st.head O).2.1 (st.head O).2.2)
        (fun i => st.first.getD i 0)
        (fun i => if (i : ℕ) + 1 < st.first.length then st.γ O i else Z.decK l)
        (st.first.length - 1) := by
  obtain ⟨x, μs, first, mid, second⟩ := st
  dsimp only at hm hf
  subst hm
  cases first with
  | nil => exact absurd rfl hf
  | cons f fs => rfl

/-- `Stage.Bad` of a stage whose last message is a round of the second sum-check: the challenge
of that round is in its bad set. -/
theorem bad_second {a : Z.acc.Digest × K × K} (hm : st.mid = some a) (hs : st.second ≠ []) :
    st.Bad O w l ↔
      SumcheckHitAt 2
        (secondRound (st.midCh O a).2
          (stepPoints Z.step.points
            ((Z.readInput w st.x).claims Z.step.system st.μs (st.head O).1)
            (fun i : Fin lam => st.γ O i) (st.midCh O a).1)
          (Z.step.code.encode (nearest Z.step.code Z.step.radius (Z.readAcc w a.1))))
        ν [] (fun i => st.second.getD i 0)
        (fun i => if (i : ℕ) + 1 < st.second.length then st.α O a i else Z.decK l)
        (st.second.length - 1) := by
  obtain ⟨x, μs, first, mid, second⟩ := st
  dsimp only at hm hs
  subst hm
  cases second with
  | nil => exact absurd rfl hs
  | cons f fs => rfl

end Stage

section Bridge

variable [DecidableEq F] [Fintype K] [DecidableEq K]

theorem getD_take_ofFn {A : Type*} [Zero A] {n : ℕ} (v : Fin n → A) (j : ℕ) (i : Fin n)
    (hi : (i : ℕ) ≤ j) : ((List.ofFn v).take (j + 1)).getD i 0 = v i := by
  rw [List.getD_eq_getElem _ _ (by simp; omega)]
  simp

/-- **A bad draw of the transcript's path is a stage's bad squeeze.** If `StepHits` holds of the
input read from a trace, the messages of `(new, π)` with the word read under the new root, and
the challenges that `σ` gives the transcript, then some valid stage whose operations start the
transcript has its own squeeze on `σ` in `Stage.Bad` on `σ` and the trace. -/
theorem exists_stage_bad_of_stepHits (x : Z.Statement)
    (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) (σ : Perm (Block F r c))
    (tr : List (PermQuery (Block F r c) × Block F r c))
    (h : StepHits Z.step (Z.readInput tr x) π.μs (Z.challengesOn σ x new π).1
      ⟨π.first, Z.readAcc tr new.root, π.ν₀, new.claim.η, π.second, new.claim.μ⟩
      (Z.challengesOn σ x new π).2) :
    ∃ st : Z.Stage, st.Valid ∧ st.ops <+: Z.transcriptOps x new π ∧
      st.Bad σ tr (Z.squeezeOn σ st.ops) := by
  rcases h with h | h | h | h
  · refine ⟨⟨x, π.μs, [], none, []⟩, ⟨Nat.zero_le _, rfl⟩, ?_, h⟩
    show Z.firstOps x π.μs [] <+: _
    simpa using Z.firstOps_take_prefix_transcript x new π 0
  · obtain ⟨j, hj, hat⟩ := (firstHits_iff_exists Z.step lam _ _ _).mp h
    have hlen : ((List.ofFn π.first).take (j + 1)).length = j + 1 := by
      simp
      omega
    have hpos : 0 < ((List.ofFn π.first).take (j + 1)).length := by
      rw [hlen]
      exact Nat.succ_pos j
    refine ⟨⟨x, π.μs, (List.ofFn π.first).take (j + 1), none, []⟩,
      ⟨by simp, rfl⟩, Z.firstOps_take_prefix_transcript x new π (j + 1), ?_⟩
    refine (Stage.bad_first _ _ _ _ rfl (List.ne_nil_of_length_pos hpos)).mpr ?_
    dsimp only [Stage.head, Stage.γ, Stage.ops]
    rw [hlen, Nat.add_sub_cancel]
    refine (firstHitAt_congr Z.step lam _ _ _ _ _ j (fun i hi => ?_) (fun i hi => ?_)).mp hat
    · exact (getD_take_ofFn π.first j i hi).symm
    · show Z.decK (Z.squeezeOn σ (Z.firstOps x π.μs ((List.ofFn π.first).take (i + 1)))) = _
      split_ifs with hlt
      · rw [List.take_take, min_eq_left (by omega)]
      · rw [show (i : ℕ) = j by omega]
  · refine ⟨⟨x, π.μs, List.ofFn π.first, some (new.root, π.ν₀, new.claim.η), []⟩,
      ⟨List.length_ofFn, Nat.zero_le _⟩, ?_, h⟩
    show Z.secondOps x π.μs π.first new.root π.ν₀ new.claim.η [] <+: _
    simpa using Z.secondOps_take_prefix_transcript x new π 0
  · obtain ⟨j, hj, hat⟩ := (sumcheckHits_iff_exists 2 _ ν _ _ _).mp h
    have hlen : ((List.ofFn π.second).take (j + 1)).length = j + 1 := by
      simp
      omega
    have hpos : 0 < ((List.ofFn π.second).take (j + 1)).length := by
      rw [hlen]
      exact Nat.succ_pos j
    refine ⟨⟨x, π.μs, List.ofFn π.first, some (new.root, π.ν₀, new.claim.η),
        (List.ofFn π.second).take (j + 1)⟩,
      ⟨List.length_ofFn, by simp⟩, Z.secondOps_take_prefix_transcript x new π (j + 1), ?_⟩
    refine (Stage.bad_second _ _ _ _ rfl (List.ne_nil_of_length_pos hpos)).mpr ?_
    have hmid : Z.decodeMid (Z.squeezeOn σ
          (Z.midOps x π.μs π.first new.root π.ν₀ new.claim.η)) =
        ((Z.challengesOn σ x new π).2.shift, (Z.challengesOn σ x new π).2.ξ) := by
      rw [← Z.secondOps_nil]
      rfl
    dsimp only [Stage.head, Stage.γ, Stage.midCh, Stage.α, Stage.ops]
    rw [hlen, Nat.add_sub_cancel]
    change SumcheckHitAt 2
      (secondRound (Z.decodeMid (Z.squeezeOn σ
          (Z.midOps x π.μs π.first new.root π.ν₀ new.claim.η))).2
        (stepPoints Z.step.points _ _ (Z.decodeMid (Z.squeezeOn σ
          (Z.midOps x π.μs π.first new.root π.ν₀ new.claim.η))).1) _) ν [] _ _ j
    rw [hmid]
    refine (sumcheckHitAt_congr 2 _ ν _ _ _ _ _ j (fun i hi => ?_) (fun i hi => ?_)).mp hat
    · exact (getD_take_ofFn π.second j i hi).symm
    · show Z.decK (Z.squeezeOn σ (Z.secondOps x π.μs π.first new.root π.ν₀ new.claim.η
        ((List.ofFn π.second).take (i + 1)))) = _
      split_ifs with hlt
      · rw [List.take_take, min_eq_left (by omega)]
        rfl
      · rw [show (i : ℕ) = j by omega]
        rfl

end Bridge

section Visits

variable [DecidableEq F] [Fintype F] [Fintype K] [DecidableEq K] {σ : Perm (Block F r c)}
  {roots : Finset (Fin c → F)}

omit [Fintype K] [DecidableEq K] in
theorem treeEsc_fresh_subset_compiledEsc (h : List (Block F r c × Block F r c))
    (e : PermQuery (Block F r c)) :
    treeEsc roots (digestOf Z.fresh.digest) h e ⊆ Z.compiledEsc roots h e := by
  intro u hu
  simp only [compiledEsc, mem_union]
  tauto

omit [Fintype K] [DecidableEq K] in
theorem treeEsc_acc_subset_compiledEsc (h : List (Block F r c × Block F r c))
    (e : PermQuery (Block F r c)) :
    treeEsc roots (digestOf Z.acc.digest) h e ⊆ Z.compiledEsc roots h e := by
  intro u hu
  simp only [compiledEsc, mem_union]
  tauto

variable {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)}

/-- **A failure of the compiled step is a squeeze event of the run.** Let the step's code be the
extension of `C₀`, of distance `d` with `2 · radius < d`, and let `ec` correct its erasures. Let
the roots hold the transcript's tag and the trees' capacities, let a digest of each tree be
positive and within the rate, let each tree's children fit the rate, and let the mid squeeze
have at least one element. Where the compiled step fails against `A` on a permutation `σ` on
which the run of `A` followed by the verifier has no escape of `compiledEsc roots`, the run
visits `squeezeEvent n (stageBad roots n)` for `n` one of the three squeeze sizes: it makes a
forward query, not answered by the pairs before it, from which the sponge squeezes `n` elements
in the bad set that those pairs and the queried state fix. -/
theorem fails_visits {d : ℕ} (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdist : HasDist (Set.range Z.step.code.encode) d) (he : 2 * Z.step.radius < d)
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hec : IsErasureCorrector (Set.range Z.step.code.encode) d ec) (htag : Z.tag ∈ roots)
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (hfd : 0 < Z.fresh.digest)
    (hfr : Z.fresh.digest ≤ r) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    (hfa : Z.fresh.arity * Z.fresh.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r)
    (hmid : 0 < Z.midSize) (hE : ¬ PermEscapes (Z.compiledEsc roots) (Z.game A) [] σ)
    (hfail : Z.Fails C₀ ec A σ) :
    ∃ n ∈ ({Z.headSize, Z.acc.width, Z.midSize} : Finset ℕ),
      PermutationVisits.visits (Duplex.squeezeEvent n (Z.stageBad roots n)) (Z.game A) [] σ
        () := by
  have hT := (permEscapes_iff_traceEscapes _ _ _ _).not.mp hE
  obtain ⟨st, hv, hpre, hbad⟩ := Z.exists_stage_bad_of_stepHits _ _ _ σ _
    (Z.fails_stepHits C₀ hcode hdist he hec hfl hfn hal han hfd hfr had har
      (fun h => hT (traceEscapes_mono Z.treeEsc_fresh_subset_compiledEsc h))
      (fun h => hT (traceEscapes_mono Z.treeEsc_acc_subset_compiledEsc h)) hfail)
  exact Z.game_visits_of_stage_bad htag hfl hfn hal han hfa haa (lt_of_lt_of_le hfd hfr) hmid hv
    hpre hE hbad

end Visits

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
