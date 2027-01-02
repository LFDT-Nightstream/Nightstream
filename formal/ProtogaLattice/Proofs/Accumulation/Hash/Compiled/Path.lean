import ProtogaLattice.Spec.Accumulation.Hash.CompiledPath
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Target

/-!
# The path of the step's game that an accepting transcript follows

Paper: ePrint 2025/753, Theorem 10.3, whose proof cites the Fiat-Shamir step and does not state
it. Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`fails_hits` gives some path of `stepGame` with a draw in its bad set, and does not say which
draws the path makes. This module names the path: its messages are the transcript's and its
draws are the transcript's challenges, so "a draw is in its bad set" is the explicit predicate
`StepHits` of `Spec.Accumulation.Hash.CompiledPath`.

* `Game.PathTo g o H`: some path of `g` has the outcome `o` and has a draw in its bad set exactly
  when `H`. `PathTo.pure`, `PathTo.draw`, `PathTo.recv`, `PathTo.bind`, `PathTo.congr` build it
  along a game.
* `pathTo_drawPoint`, `pathTo_drawPoints`, `pathTo_firstRounds`, `pathTo_sumcheck`: the game's
  loops followed at given points, messages and challenges, with `PointHits`, `PointsHits`,
  `FirstHits`, `SumcheckHits`.
* `stepGame_pathTo`, `stepPos`, `outcome_stepPos`, `hits_stepPos`: the path of an accepting
  transcript ends in the transcript's outcome, and it has a draw in its bad set exactly when
  `StepHits`.
* `firstHits_iff_exists`, `firstHitAt_congr`, `sumcheckHits_iff_exists`, `sumcheckHitAt_congr`:
  a bad draw of a sum-check is a bad draw of some round, and round `j`'s reads the messages and
  challenges up to round `j`.
* `CompiledStep.stepAccepts_readInput`: where the compiled verifier accepts on a trace with no
  escape of `treeEsc`, the decision `StepAccepts` holds on the words read from the trace.
* `CompiledStep.fails_stepHits`: where the compiled step fails on such a trace, `StepHits` holds
  of the input read from the trace, the proof's messages and the challenges that the
  permutation gives the transcript.
-/

namespace ProtogaLattice.Compression.Game

variable {α β : Type}

/-- Some path of the game `g` has the outcome `o`, and has a draw in its bad set exactly when
`H`. -/
def PathTo (g : Game α) (o : Option α) (H : Prop) : Prop :=
  ∃ p : Pos g, Pos.outcome g p = o ∧ (Pos.Hits g p ↔ H)

namespace PathTo

variable {o : Option α} {H H' : Prop}

theorem pure (a : α) : PathTo (.pure a) (some a) False :=
  ⟨(), rfl, Iff.rfl⟩

theorem congr {g : Game α} (h : PathTo g o H) (e : H ↔ H') : PathTo g o H' := by
  obtain ⟨p, ho, hh⟩ := h
  exact ⟨p, ho, hh.trans e⟩

theorem draw {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game α} (c : C)
    (h : PathTo (next c) o H) : PathTo (.draw C bad next) o (c ∈ bad ∨ H) := by
  obtain ⟨p, ho, hh⟩ := h
  exact ⟨some ⟨c, p⟩, ho, or_congr Iff.rfl hh⟩

theorem recv {M : Type} [Nonempty M] {next : M → Game α} (v : M) (h : PathTo (next v) o H) :
    PathTo (.recv M next) o H := by
  obtain ⟨p, ho, hh⟩ := h
  exact ⟨some ⟨v, p⟩, ho, hh⟩

/-- A path of `g` to `a` followed by a path of `f a` is a path of `g.bind f`. -/
theorem bind {g : Game α} {f : α → Game β} {a : α} {o : Option β} {H₁ H₂ : Prop}
    (hg : PathTo g (some a) H₁) (hf : PathTo (f a) o H₂) : PathTo (g.bind f) o (H₁ ∨ H₂) := by
  induction g generalizing H₁ with
  | pure x =>
    obtain ⟨p, ho, hh⟩ := hg
    obtain rfl : x = a := Option.some.inj ho
    exact hf.congr ⟨Or.inr, fun h => h.elim (fun h₁ => (hh.mpr h₁).elim) id⟩
  | draw C bad next ih =>
    obtain ⟨p, ho, hh⟩ := hg
    match p, ho, hh with
    | none, ho, _ => simp [Pos.outcome] at ho
    | some ⟨c, p⟩, ho, hh =>
      exact ((ih c ⟨p, ho, Iff.rfl⟩).draw c).congr (by rw [← hh, ← or_assoc]; rfl)
  | recv M next ih =>
    obtain ⟨p, ho, hh⟩ := hg
    match p, ho, hh with
    | none, ho, _ => simp [Pos.outcome] at ho
    | some ⟨v, p⟩, ho, hh => exact ((ih v ⟨p, ho, Iff.rfl⟩).recv v).congr (by rw [← hh]; rfl)

end PathTo

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {F K : Type} [Field F] [Field K] {m κ k ν lam l₁ l₂ s t ρ r n : ℕ}

section Loops

variable [Fintype K] [DecidableEq K] {V : Type*} [AddCommGroup V] [Module K V] [DecidableEq V]
  {α : Type} {o : Option α} {H : Prop}

omit [DecidableEq K] in
/-- `drawPoint` followed at the point `γ`: its bad draws are `PointHits`. -/
theorem pathTo_drawPoint :
    ∀ (n : ℕ) (T : (Fin n → Bool) → V) (next : (Fin n → K) → Game α) (γ : Fin n → K),
      PathTo (next γ) o H → PathTo (drawPoint n T next) o (PointHits n T γ ∨ H)
  | 0, _, _, γ, h => by
    obtain rfl : γ = Fin.elim0 := Subsingleton.elim _ _
    exact h.congr (by simp [PointHits])
  | n + 1, T, next, γ, h => by
    have h' : PathTo ((fun γ' => next (Fin.cons (γ 0) γ')) (Fin.tail γ)) o H := by
      show PathTo (next (Fin.cons (γ 0) (Fin.tail γ))) o H
      rwa [Fin.cons_self_tail]
    exact ((pathTo_drawPoint n (foldHead (γ 0) T) _ (Fin.tail γ) h').draw (γ 0)).congr
      (or_assoc.symm)

omit [DecidableEq K] in
/-- `drawPoints` followed at the points `τs`: its bad draws are `PointsHits`. -/
theorem pathTo_drawPoints :
    ∀ (l : ℕ) (T : Fin l → (Fin n → Bool) → V) (next : (Fin l → Fin n → K) → Game α)
      (τs : Fin l → Fin n → K),
      PathTo (next τs) o H → PathTo (drawPoints l T next) o (PointsHits l T τs ∨ H)
  | 0, _, _, τs, h => by
    obtain rfl : τs = Fin.elim0 := Subsingleton.elim _ _
    exact h.congr (by simp [PointsHits])
  | l + 1, T, next, τs, h => by
    have h' : PathTo ((fun τs' => next (Fin.cons (τs 0) τs')) (Fin.tail τs)) o H := by
      show PathTo (next (Fin.cons (τs 0) (Fin.tail τs))) o H
      rwa [Fin.cons_self_tail]
    exact (pathTo_drawPoint n (T 0) _ (τs 0)
      (pathTo_drawPoints l (Fin.tail T) _ (Fin.tail τs) h')).congr or_assoc.symm

/-- Messages and challenges that pass `roundsAccept` are a path of `Compression.Game.sumcheck` to
the challenges and the last claim. Its bad draws are `SumcheckHits`. -/
theorem pathTo_sumcheck (D : ℕ) (round : List K → K[X]) :
    ∀ (n : ℕ) (point : List K) (claim : K) (msgs : Fin n → Fin (D + 1) → K) (cs : Fin n → K)
      (value : K), roundsAccept n msgs cs claim value →
        PathTo (sumcheck D round n point claim) (some (some (point ++ List.ofFn cs, value)))
          (SumcheckHits D round n point msgs cs)
  | 0, point, claim, _, cs, value, hacc => by
    change claim = value at hacc
    subst hacc
    have e : point ++ List.ofFn cs = point := by simp
    rw [e]
    exact (PathTo.pure (some (point, claim))).congr (by simp [SumcheckHits])
  | n + 1, point, claim, msgs, cs, value, hacc => by
    obtain ⟨h0, hrest⟩ := hacc
    refine PathTo.recv (msgs 0) ?_
    rw [ite_eq_left h0]
    have h := pathTo_sumcheck D round n (point ++ [cs 0]) _ (Fin.tail msgs) (Fin.tail cs)
      value hrest
    have e : point ++ [cs 0] ++ List.ofFn (Fin.tail cs) = point ++ List.ofFn cs := by
      simp [List.ofFn_succ]
      rfl
    rw [e] at h
    exact h.draw (cs 0)

variable [Algebra F K]

/-- Messages and challenges that pass `roundsAccept` are a path of `firstRounds`. Its bad draws
are `FirstHits`. -/
theorem pathTo_firstRounds {β : Type} {o : Option (Option β)}
    (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) :
    ∀ (r : ℕ) (L : Level K m κ ν r) (claim : K) (next : (Fin r → K) → K → Game (Option β))
      (msgs : Fin r → Fin (P.roundDegree + 1) → K) (γ : Fin r → K) (final : K),
      roundsAccept r msgs γ claim final → PathTo (next γ final) o H →
        PathTo (firstRounds P r L claim next) o (FirstHits P r L msgs γ ∨ H)
  | 0, _, claim, _, _, γ, final, hacc, h => by
    obtain rfl : γ = Fin.elim0 := Subsingleton.elim _ _
    change claim = final at hacc
    subst hacc
    exact h.congr (by simp [FirstHits])
  | r + 1, L, _, next, msgs, γ, final, hacc, h => by
    obtain ⟨h0, hrest⟩ := hacc
    refine PathTo.recv (msgs 0) ?_
    rw [ite_eq_left h0]
    have h' : PathTo ((fun γ' final => next (Fin.cons (γ 0) γ') final) (Fin.tail γ) final) o
        H := by
      show PathTo (next (Fin.cons (γ 0) (Fin.tail γ)) final) o H
      rwa [Fin.cons_self_tail]
    exact ((pathTo_firstRounds P r (L.fold (γ 0)) _ _ (Fin.tail msgs) (Fin.tail γ) final hrest
      h').draw (γ 0)).congr or_assoc.symm

end Loops

section Step

variable [Algebra F K] [Fintype K] [DecidableEq K]

/-- **An accepting transcript is a path of `stepGame` whose bad draws are `StepHits`.** -/
theorem stepGame_pathTo (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K)
    (M : StepMessages K P.roundDegree lam ν) (ch : StepChallenges K lam ν t ρ)
    (h : StepAccepts P (I.claims P.system μs τs) M ch fun j i => I.words i (ch.shift j)) :
    PathTo (stepGame P) (some (some ⟨I, μs, τs, ch, M.newWord, M.η, M.μ⟩))
      (StepHits P I μs τs M ch) := by
  obtain ⟨h1, h2⟩ := h
  apply PathTo.congr
  · apply PathTo.recv I
    apply PathTo.recv μs
    apply pathTo_drawPoints l₁ _ _ τs
    apply pathTo_drawPoint lam _ _ ch.τ
    apply PathTo.draw ch.ω
    apply pathTo_firstRounds P lam _ _ _ M.first ch.γ _ h1
    apply PathTo.recv (M.newWord, M.ν₀, M.η)
    rw [ite_eq_left rfl]
    apply PathTo.draw ch.shift
    apply pathTo_drawPoint ρ _ _ ch.ξ
    apply PathTo.bind (pathTo_sumcheck 2 _ ν [] _ M.second ch.α _ h2)
    apply PathTo.recv M.μ
    rw [List.nil_append, listPoint_ofFn, ite_eq_left rfl]
    exact PathTo.pure _
  · simp only [StepHits, HeadHits, MidHits, or_false, or_assoc]

/-- **The path of `stepGame` that an accepting transcript follows.** Its messages are the input
`I`, the targets `μs` and the messages `M`, and its draws are the `τs` and the challenges `ch`
(`outcome_stepPos`, `hits_stepPos`). -/
noncomputable def stepPos (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K)
    (M : StepMessages K P.roundDegree lam ν) (ch : StepChallenges K lam ν t ρ)
    (h : StepAccepts P (I.claims P.system μs τs) M ch fun j i => I.words i (ch.shift j)) :
    Game.Pos (stepGame P) :=
  (stepGame_pathTo P I μs τs M ch h).choose

variable (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) (I : StepInput F K m κ ν l₁ l₂)
  (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K) (M : StepMessages K P.roundDegree lam ν)
  (ch : StepChallenges K lam ν t ρ)
  (h : StepAccepts P (I.claims P.system μs τs) M ch fun j i => I.words i (ch.shift j))

/-- The path of an accepting transcript ends in the transcript's outcome. -/
theorem outcome_stepPos :
    Game.Pos.outcome (stepGame P) (stepPos P I μs τs M ch h) =
      some (some ⟨I, μs, τs, ch, M.newWord, M.η, M.μ⟩) :=
  (stepGame_pathTo P I μs τs M ch h).choose_spec.1

/-- **A draw of the path of an accepting transcript is in its bad set exactly when `StepHits`
holds.** -/
theorem hits_stepPos :
    Game.Pos.Hits (stepGame P) (stepPos P I μs τs M ch h) ↔ StepHits P I μs τs M ch :=
  (stepGame_pathTo P I μs τs M ch h).choose_spec.2

end Step

section Rounds

variable [Fintype K] [DecidableEq K]

/-- A bad challenge of `Compression.Game.sumcheck` is the bad challenge of some round. -/
theorem sumcheckHits_iff_exists (d : ℕ) (round : List K → K[X]) :
    ∀ (n : ℕ) (point : List K) (msgs : Fin n → Fin (d + 1) → K) (cs : Fin n → K),
      SumcheckHits d round n point msgs cs ↔
        ∃ j, j < n ∧ SumcheckHitAt d round n point msgs cs j
  | 0, _, _, _ => by simp [SumcheckHits]
  | n + 1, point, msgs, cs => by
    rw [SumcheckHits, sumcheckHits_iff_exists d round n]
    constructor
    · rintro (h | ⟨j, hj, h⟩)
      · exact ⟨0, Nat.succ_pos n, h⟩
      · exact ⟨j + 1, Nat.succ_lt_succ hj, h⟩
    · rintro ⟨j, hj, h⟩
      cases j with
      | zero => exact Or.inl h
      | succ j => exact Or.inr ⟨j, Nat.lt_of_succ_lt_succ hj, h⟩

/-- The bad set of round `j` of `Compression.Game.sumcheck` reads the messages and the challenges
of the rounds up to `j`. -/
theorem sumcheckHitAt_congr (d : ℕ) (round : List K → K[X]) :
    ∀ (n : ℕ) (point : List K) (msgs msgs' : Fin n → Fin (d + 1) → K) (cs cs' : Fin n → K)
      (j : ℕ), (∀ i : Fin n, (i : ℕ) ≤ j → msgs i = msgs' i) →
        (∀ i : Fin n, (i : ℕ) ≤ j → cs i = cs' i) →
        (SumcheckHitAt d round n point msgs cs j ↔ SumcheckHitAt d round n point msgs' cs' j)
  | 0, _, _, _, _, _, _, _, _ => Iff.rfl
  | n + 1, point, msgs, msgs', cs, cs', 0, hm, hc => by
    simp only [SumcheckHitAt]
    rw [hm 0 (Nat.le_refl 0), hc 0 (Nat.le_refl 0)]
  | n + 1, point, msgs, msgs', cs, cs', j + 1, hm, hc => by
    simp only [SumcheckHitAt]
    rw [hc 0 (Nat.zero_le _)]
    exact sumcheckHitAt_congr d round n _ _ _ _ _ j
      (fun i hi => hm i.succ (Nat.succ_le_succ hi)) (fun i hi => hc i.succ (Nat.succ_le_succ hi))

variable [Algebra F K] (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)

/-- A bad challenge of `firstRounds` is the bad challenge of some round. -/
theorem firstHits_iff_exists :
    ∀ (r : ℕ) (L : Level K m κ ν r) (msgs : Fin r → Fin (P.roundDegree + 1) → K) (γ : Fin r → K),
      FirstHits P r L msgs γ ↔ ∃ j, j < r ∧ FirstHitAt P r L msgs γ j
  | 0, _, _, _ => by simp [FirstHits]
  | r + 1, L, msgs, γ => by
    rw [FirstHits, firstHits_iff_exists r]
    constructor
    · rintro (h | ⟨j, hj, h⟩)
      · exact ⟨0, Nat.succ_pos r, h⟩
      · exact ⟨j + 1, Nat.succ_lt_succ hj, h⟩
    · rintro ⟨j, hj, h⟩
      cases j with
      | zero => exact Or.inl h
      | succ j => exact Or.inr ⟨j, Nat.lt_of_succ_lt_succ hj, h⟩

/-- The bad set of round `j` of `firstRounds` reads the messages and the challenges of the
rounds up to `j`. -/
theorem firstHitAt_congr :
    ∀ (r : ℕ) (L : Level K m κ ν r) (msgs msgs' : Fin r → Fin (P.roundDegree + 1) → K)
      (γ γ' : Fin r → K) (j : ℕ), (∀ i : Fin r, (i : ℕ) ≤ j → msgs i = msgs' i) →
        (∀ i : Fin r, (i : ℕ) ≤ j → γ i = γ' i) →
        (FirstHitAt P r L msgs γ j ↔ FirstHitAt P r L msgs' γ' j)
  | 0, _, _, _, _, _, _, _, _ => Iff.rfl
  | r + 1, L, msgs, msgs', γ, γ', 0, hm, hγ => by
    simp only [FirstHitAt]
    rw [hm 0 (Nat.le_refl 0), hγ 0 (Nat.le_refl 0)]
  | r + 1, L, msgs, msgs', γ, γ', j + 1, hm, hγ => by
    simp only [FirstHitAt]
    rw [hγ 0 (Nat.zero_le _)]
    exact firstHitAt_congr r _ _ _ _ _ j
      (fun i hi => hm i.succ (Nat.succ_le_succ hi)) (fun i hi => hγ i.succ (Nat.succ_le_succ hi))

end Rounds

namespace CompiledStep

open Equiv ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.PermQuery

variable [Algebra F K] [DecidableEq F] [Fintype F] [Fintype K] [DecidableEq K] {c : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ) {σ : Perm (Block F r c)}
  {roots : Finset (Fin c → F)}

omit [Fintype K] [DecidableEq K] in
/-- **The decision holds on the words read from the trace.** Under the hypotheses of
`compiled_reaches`, the decision `StepAccepts` of the interactive verifier holds on the claims
and the words of the input read from the trace, at the challenges that `σ` gives the
transcript. -/
theorem stepAccepts_readInput {tr : List (PermQuery (Block F r c) × Block F r c)}
    {x : Z.Statement} {new : AccInstance Z.acc.Digest K m κ ν} {π : Z.Proof}
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (hfd : 0 < Z.fresh.digest)
    (hfr : Z.fresh.digest ≤ r) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) [] tr)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr)
    (hin : ∀ p ∈ (Z.verify x new π).trace σ, p ∈ known [] tr)
    (hacc : (Z.verify x new π).run σ = true) :
    StepAccepts Z.step
      ((Z.readInput tr x).claims Z.step.system π.μs (Z.challengesOn σ x new π).1)
      ⟨π.first, Z.readAcc tr new.root, π.ν₀, new.claim.η, π.second, new.claim.μ⟩
      (Z.challengesOn σ x new π).2
      fun j i => (Z.readInput tr x).words i ((Z.challengesOn σ x new π).2.shift j) := by
  have hA := (Z.verify_run σ x new π).mp hacc
  have hopened : (fun j i => (Z.readInput tr x).words i ((Z.challengesOn σ x new π).2.shift j)) =
      Z.opened π :=
    funext fun j => funext fun i =>
      Z.words_readInput_eq_opened hfl hfn hal han hfd hfr had har htr hEf hEa hin hA j i
  rw [hopened]
  exact hA.2.2.2.2.2.2

variable {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)}

/-- **A failure is a bad draw of the transcript's own path.** Under the hypotheses of
`fails_hits`, where the compiled step fails on a trace with no escape of `treeEsc` for either
tree, `StepHits` holds of the input read from the trace of the run, the messages of the
adversary's output with the word read under the new root, and the challenges that `σ` gives the
transcript. -/
theorem fails_stepHits {d : ℕ} (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdist : HasDist (Set.range Z.step.code.encode) d) (he : 2 * Z.step.radius < d)
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hec : IsErasureCorrector (Set.range Z.step.code.encode) d ec)
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (hfd : 0 < Z.fresh.digest)
    (hfr : Z.fresh.digest ≤ r) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) []
      ((Z.game A).trace (answer σ)))
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) []
      ((Z.game A).trace (answer σ)))
    (hfails : Z.Fails C₀ ec A σ) :
    StepHits Z.step (Z.readInput ((Z.game A).trace (answer σ)) (A.run (answer σ)).1)
      (A.run (answer σ)).2.2.μs
      (Z.challengesOn σ (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2).1
      ⟨(A.run (answer σ)).2.2.first,
        Z.readAcc ((Z.game A).trace (answer σ)) (A.run (answer σ)).2.1.root,
        (A.run (answer σ)).2.2.ν₀, (A.run (answer σ)).2.1.claim.η, (A.run (answer σ)).2.2.second,
        (A.run (answer σ)).2.1.claim.μ⟩
      (Z.challengesOn σ (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2).2 := by
  have hσ : answer σ ∘ Sum.inl = (σ : Block F r c → Block F r c) := rfl
  have hacc := hfails.1
  rw [game, OracleComp.run_bind, OracleComp.run_mapQuery, hσ] at hacc
  have hstep := Z.stepAccepts_readInput hfl hfn hal han hfd hfr had har
    (fun e he => OracleComp.eq_of_mem_trace he) hEf hEa (fun p hp => by
      rw [mem_known]
      refine Or.inr ⟨(Sum.inl p.1, p.2), ?_, rfl⟩
      rw [game, OracleComp.trace_bind, OracleComp.trace_mapQuery, hσ]
      exact List.mem_append_right _ (List.mem_map_of_mem hp)) hacc
  by_contra clean
  exact hfails.2 (Game.Avoids.outcome_of_not_hits
    (stepGame_avoids Z.step C₀ Z.coords hcode hdist he hec) (stepPos _ _ _ _ _ _ hstep) _
    (fun hit => clean ((hits_stepPos _ _ _ _ _ _ hstep).mp hit))
    (outcome_stepPos _ _ _ _ _ _ hstep) _ rfl)

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
