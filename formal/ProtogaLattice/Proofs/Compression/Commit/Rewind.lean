import ProtogaLattice.Proofs.Compression.Game.RestorerMachine
import ProtogaLattice.Proofs.Compression.Game.ExtraDraws

/-!
# Rewinding access to a state-restoration prover

Decision record: `paper/decisions/DR-047-opening-argument-assumption.md`.

The extraction experiment of ePrint 2026/1983, Definition 10.15, in the tree's vocabulary. The
prover is a `Restorer` of a game. An extractor reruns it on challenge tables of its choice and
reads each run, and the experiment counts the reruns.

The oracle of the published experiment is a table: a position that the prover restores twice
has one answer. `Restorer.erase` draws new coins at the second restoration. `Restorer.replay`
is the experiment with the table: it keeps the coins answered at each position and draws no
coin at a position already answered. So it is defined for every prover and no class of provers
is restricted. It is the tree's experiment of the prover that skips its repeated restorations
(`Restorer.replay_memo`, `Restorer.prob_replay`), and of the prover itself when it restores
each position once (`Restorer.prob_replay_of_fresh`).

* `Interaction.share_nonneg`, `Interaction.share_le_one`, `Interaction.share_or_le`,
  `Interaction.share_done`, `Interaction.share_mono`, `Interaction.share_congr`,
  `Interaction.share_const`, `Interaction.share_eq_zero`: a share is a probability.
* `Interaction.seq`, `Interaction.All`, `Interaction.mean`, `Interaction.shareMean`: one
  experiment after another, a property of every end, and the mean of a function of the result.
* `Interaction.prob_le_of_all`: an event that implies another at every end is no more probable.
* `Interaction.prob_seq_fst`: **an event of the first of two experiments has the first one's
  probability.**
* `Step`, `logOf`, `answerAt`: an answered restoration, the log of a list of them, and the
  table's answer at a position.
* `follow`, `follow_walk`: **the result on a final path that the table answers**, position
  by position, and that the tree's `walk` accepts at least those paths.
* `Restorer.replay`: **one run of the prover on a challenge table.**
* `Restorer.Fresh`, `Restorer.memo`, `Restorer.fresh_memo`, `Restorer.atMost_memo`,
  `Restorer.replay_memo`: the prover that skips its repeated restorations restores each
  position once, has no more restorations, and has the same runs.
* `Restorer.prob_replay_of_fresh`, `Restorer.prob_replay`: **the run on the empty table is the
  tree's experiment.**
* `Rewinder`, `Rewinder.against`, `experiment`: **a rewinding strategy and the extraction
  experiment.** A `Rewinder` is any tree of Lean: nothing bounds what it computes.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset

variable {T F α β γ : Type}

namespace Interaction

section Shares

variable {Ω : Type} [Fintype Ω]

theorem share_nonneg (ans : Ω → T → F) (I : Interaction T F α)
    (E : Ω → List (T × F) → α → Prop) : 0 ≤ share ans I E :=
  div_nonneg (Finset.sum_nonneg fun _ _ => prob_nonneg _ _ _) (Nat.cast_nonneg _)

theorem share_le_one (ans : Ω → T → F) (I : Interaction T F α)
    (E : Ω → List (T × F) → α → Prop) : share ans I E ≤ 1 := by
  unfold share
  rcases Nat.eq_zero_or_pos (Fintype.card Ω) with h | h
  · rw [h]; simp
  · rw [div_le_one (by exact_mod_cast h)]
    calc ∑ ω, prob (ans ω) I (E ω) ≤ ∑ _ω : Ω, (1 : ℝ) :=
          Finset.sum_le_sum fun ω _ => prob_le_one _ _ _
      _ = Fintype.card Ω := by simp

theorem share_or_le (ans : Ω → T → F) (I : Interaction T F α)
    (E E' : Ω → List (T × F) → α → Prop) :
    share ans I (fun ω tr a => E ω tr a ∨ E' ω tr a) ≤ share ans I E + share ans I E' := by
  unfold share
  rw [← add_div, ← Finset.sum_add_distrib]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun ω _ => prob_or_le _ _ _ _)
    (Nat.cast_nonneg _)

/-- An experiment with no move has its event at every oracle or at none. -/
theorem share_done [Nonempty Ω] (ans : Ω → T → F) (a : α) {E : Ω → List (T × F) → α → Prop}
    (holds : ∀ ω, E ω [] a) : share ans (.done a) E = 1 := by
  classical
  have card : (Fintype.card Ω : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have one : ∀ ω, prob (ans ω) (.done a) (E ω) = 1 := fun ω => by
    simp only [prob]
    rw [ite_eq_left (holds ω)]
  unfold share
  simp only [one, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
  exact div_self card

theorem share_mono (ans : Ω → T → F) (I : Interaction T F α)
    {E E' : Ω → List (T × F) → α → Prop} (imp : ∀ ω tr a, E ω tr a → E' ω tr a) :
    share ans I E ≤ share ans I E' :=
  div_le_div_of_nonneg_right
    (Finset.sum_le_sum fun ω _ => prob_mono _ _ (imp ω)) (Nat.cast_nonneg _)

theorem share_congr (ans : Ω → T → F) {I : Interaction T F α} {I' : Interaction T F γ}
    {E : Ω → List (T × F) → α → Prop} {E' : Ω → List (T × F) → γ → Prop}
    (same : ∀ ω, prob (ans ω) I (E ω) = prob (ans ω) I' (E' ω)) :
    share ans I E = share ans I' E' := by
  unfold share
  rw [Finset.sum_congr rfl fun ω _ => same ω]

/-- A share whose event has probability `c` at every oracle is `c`. -/
theorem share_const [Nonempty Ω] (ans : Ω → T → F) (I : Interaction T F α)
    {E : Ω → List (T × F) → α → Prop} {c : ℝ} (each : ∀ ω, prob (ans ω) I (E ω) = c) :
    share ans I E = c := by
  have card : (Fintype.card Ω : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  unfold share
  rw [Finset.sum_congr rfl fun ω _ => each ω]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  exact mul_div_cancel_left₀ c card

theorem share_eq_zero (ans : Ω → T → F) (I : Interaction T F α)
    {E : Ω → List (T × F) → α → Prop} (each : ∀ ω, prob (ans ω) I (E ω) = 0) :
    share ans I E = 0 := by
  unfold share
  rw [Finset.sum_eq_zero fun ω _ => each ω, zero_div]

end Shares

/-- **One experiment after another**: the second reads the first one's result. -/
def seq : Interaction T F α → (α → Interaction T F γ) → Interaction T F γ
  | done a, f => f a
  | draw C next, f => draw C fun c => seq (next c) f
  | query t k, f => query t fun u => seq (k u) f

/-- Every end of the experiment has `P`. -/
def All : Interaction T F α → (α → Prop) → Prop
  | done a, P => P a
  | draw _ next, P => ∀ c, All (next c) P
  | query _ k, P => ∀ u, All (k u) P

theorem All.of_forall {P : α → Prop} (h : ∀ a, P a) (I : Interaction T F α) : All I P := by
  induction I with
  | done a => exact h a
  | draw C next ih => exact ih
  | query t k ih => exact ih

theorem All.mono {P Q : α → Prop} {I : Interaction T F α} (h : All I P)
    (imp : ∀ a, P a → Q a) : All I Q := by
  induction I with
  | done a => exact imp a h
  | draw C next ih => exact fun c => ih c (h c)
  | query t k ih => exact fun u => ih u (h u)

theorem All.seq {P : γ → Prop} (I : Interaction T F α) (f : α → Interaction T F γ)
    (h : All I fun a => All (f a) P) : All (seq I f) P := by
  induction I with
  | done a => exact h
  | draw C next ih => exact fun c => ih c (h c)
  | query t k ih => exact fun u => ih u (h u)

theorem prob_one_of_all (O : T → F) {E : α → Prop} (I : Interaction T F α) (h : All I E) :
    prob O I (fun _ a => E a) = 1 := by
  classical
  induction I with
  | done a => simp only [prob]; exact ite_eq_left h
  | draw C next ih =>
    simp only [prob, fun c => ih c (h c)]
    exact Finset.expect_const Finset.univ_nonempty (1 : ℝ)
  | query t k ih => exact ih (O t) (h (O t))

theorem prob_zero_of_all (O : T → F) {E : α → Prop} (I : Interaction T F α)
    (h : All I fun a => ¬ E a) : prob O I (fun _ a => E a) = 0 := by
  classical
  induction I with
  | done a => simp only [prob]; exact ite_eq_right h
  | draw C next ih =>
    simp only [prob, fun c => ih c (h c)]
    exact Finset.expect_const Finset.univ_nonempty (0 : ℝ)
  | query t k ih => exact ih (O t) (h (O t))

/-- An event that implies another at every end is no more probable. -/
theorem prob_le_of_all (O : T → F) {E E' : α → Prop} (I : Interaction T F α)
    (h : All I fun a => E a → E' a) :
    prob O I (fun _ a => E a) ≤ prob O I (fun _ a => E' a) := by
  classical
  induction I with
  | done a =>
    simp only [prob]
    by_cases e : E a
    · simp [e, h e]
    · simp only [e, ite_false]; split <;> norm_num
  | draw C next ih => exact Finset.expect_le_expect fun c _ => ih c (h c)
  | query t k ih => exact ih (O t) (h (O t))

/-- **The mean of a function of the result**, over the coins, on the oracle `O`. -/
noncomputable def mean (O : T → F) : Interaction T F α → (α → ℝ) → ℝ
  | done a, f => f a
  | draw C next, f => 𝔼 c : C, mean O (next c) f
  | query t k, f => mean O (k (O t)) f

theorem mean_of_all (O : T → F) {f : α → ℝ} {c : ℝ} (I : Interaction T F α)
    (h : All I fun a => f a = c) : mean O I f = c := by
  induction I with
  | done a => exact h
  | draw C next ih =>
    simp only [mean, fun c => ih c (h c)]
    exact Finset.expect_const Finset.univ_nonempty c
  | query t k ih => exact ih (O t) (h (O t))

/-- **The mean over the oracle and the coins** of a function of the result. -/
noncomputable def shareMean {Ω : Type} [Fintype Ω] (ans : Ω → T → F) (I : Interaction T F γ)
    (f : γ → ℝ) : ℝ :=
  (∑ ω, mean (ans ω) I f) / Fintype.card Ω

theorem shareMean_eq_zero {Ω : Type} [Fintype Ω] (ans : Ω → T → F) (I : Interaction T F γ)
    {f : γ → ℝ} (each : ∀ ω, mean (ans ω) I f = 0) : shareMean ans I f = 0 := by
  unfold shareMean
  rw [Finset.sum_eq_zero fun ω _ => each ω, zero_div]

/-- **An event of the first of two experiments has the first one's probability.** -/
theorem prob_seq_fst (O : T → F) (E : α → Prop) (J : α → Interaction T F γ)
    (I : Interaction T F α) :
    prob O (seq I fun r => seq (J r) fun y => .done (r, y)) (fun _ z => E z.1) =
      prob O I fun _ r => E r := by
  classical
  induction I with
  | done r =>
    show prob O (seq (J r) fun y => .done (r, y)) _ = if E r then 1 else 0
    by_cases h : E r
    · rw [ite_eq_left h]
      exact prob_one_of_all O _ (All.seq _ _ (All.of_forall (fun _ => h) _))
    · rw [ite_eq_right h]
      exact prob_zero_of_all O _ (All.seq _ _ (All.of_forall (fun _ => h) _))
  | draw C next ih => exact Finset.expect_congr rfl fun c _ => ih c
  | query t k ih => exact ih (O t)

end Interaction

/-! ## The prover on a challenge table -/

/-- **One answered restoration**: the position named and the coins of the node there. -/
abbrev Step (g : Game β) : Type := Σ p : Pos g, (Pos.node g p).Drawn

/-- The log of a list of answered restorations, newest first, as `Restorer.erase` builds it. -/
def logOf (g : Game β) : List (Step g) → Log β
  | [] => []
  | s :: rest => Drawn.log (Pos.node g s.1) s.2 (logOf g rest)

variable {g : Game β}

open Classical in
/-- **The table's answer at a position**: the coins of the newest answered restoration there. -/
noncomputable def answerAt (p : Pos g) : List (Step g) → Option (Pos.node g p).Drawn
  | [] => none
  | s :: rest => if h : s.1 = p then some (h ▸ s.2) else answerAt p rest

theorem answerAt_eq_none_iff {p : Pos g} {steps : List (Step g)} :
    answerAt p steps = none ↔ p ∉ steps.map Sigma.fst := by
  induction steps with
  | nil => simp [answerAt]
  | cons s rest ih =>
    by_cases h : s.1 = p
    · simp [answerAt, h]
    · simp only [answerAt, h, ↓reduceDIte, ih, List.map_cons, List.mem_cons, not_or]
      exact ⟨fun out => ⟨fun eq => h eq.symm, out⟩, fun out => out.2⟩

/-! ## The final path against the table

`walk` accepts a path when each draw on it is in the log as a pair of nodes, so it identifies
two positions whose nodes are equal. The table of the published experiment is by position.
`follow` accepts a path when each draw on it was answered at its own position with the coins
on the path. -/

section Follow

variable {C M : Type} [Fintype C] [Nonempty C] [Nonempty M]

open Classical in
/-- An answered restoration at a position below the child `c` of a draw, as one of the
child. -/
noncomputable def Step.belowDraw {bad : Finset C} {next : C → Game β} (c : C)
    (s : Σ p : Option (Σ c : C, Pos (next c)), (Pos.node (Game.draw C bad next) p).Drawn) :
    Option (Step (next c)) :=
  match s with
  | ⟨none, _⟩ => none
  | ⟨some ⟨c', q⟩, d⟩ => if h : c' = c then some (h ▸ (⟨q, d⟩ : Step (next c'))) else none

open Classical in
/-- An answered restoration at a position below the child `m` of a message, as one of the
child. -/
noncomputable def Step.belowRecv {next : M → Game β} (m : M)
    (s : Σ p : Option (Σ m : M, Pos (next m)), (Pos.node (Game.recv M next) p).Drawn) :
    Option (Step (next m)) :=
  match s with
  | ⟨none, _⟩ => none
  | ⟨some ⟨m', q⟩, d⟩ => if h : m' = m then some (h ▸ (⟨q, d⟩ : Step (next m'))) else none

end Follow

open Classical in
/-- **The result on a path that the table answers**: the game's result at the end of the path
if every draw on it was answered in `steps` at its position with the coins on the path, and
nothing otherwise. -/
noncomputable def follow : (g : Game β) → List (Step g) → Pos g → Option β
  | Game.pure a, _, _ => some a
  | Game.draw _ _ _, _, none => none
  | Game.draw C bad next, steps, some ⟨c, p⟩ =>
      if (⟨(none : Option (Σ c : C, Pos (next c))), c⟩ : Step (Game.draw C bad next)) ∈ steps
      then follow (next c) (steps.filterMap (Step.belowDraw c)) p else none
  | Game.recv _ _, _, none => none
  | Game.recv _ next, steps, some ⟨m, p⟩ =>
      follow (next m) (steps.filterMap (Step.belowRecv m)) p

theorem Drawn.mem_log {n : Game β} {c : n.Drawn} {log : Log β} {e : Game β × Game β} :
    e ∈ Drawn.log n c log ↔ e ∈ Drawn.log n c [] ∨ e ∈ log := by
  cases n with
  | pure a => simp [Drawn.log]
  | draw C bad next => simp [Drawn.log]
  | recv M next => simp [Drawn.log]

theorem mem_logOf {g : Game β} {steps : List (Step g)} {e : Game β × Game β} :
    e ∈ logOf g steps ↔ ∃ s ∈ steps, e ∈ Drawn.log (Pos.node g s.1) s.2 [] := by
  induction steps with
  | nil => simp [logOf]
  | cons s rest ih =>
    rw [logOf, Drawn.mem_log, ih]
    simp

/-- **A path that the table answers is one that the log counts**: `walk` on the log of the
answered restorations accepts at least what `follow` accepts. -/
theorem follow_walk : ∀ (g : Game β) (steps : List (Step g)) (p : Pos g) (b : β),
    follow g steps p = some b → walk (logOf g steps) g p = some b := by
  intro g
  induction g with
  | pure a => exact fun _ _ _ h => h
  | draw C bad next ih =>
    intro steps p b h
    match p with
    | none => exact absurd h (by simp [follow])
    | some ⟨c, q⟩ =>
      simp only [follow] at h
      split_ifs at h with root
      have sub : ∀ e ∈ logOf (next c) (steps.filterMap (Step.belowDraw c)),
          e ∈ logOf (Game.draw C bad next) steps := by
        intro e mem
        obtain ⟨s', mem', at'⟩ := mem_logOf.mp mem
        obtain ⟨s, mem'', below⟩ := List.mem_filterMap.mp mem'
        obtain ⟨_ | ⟨c', q'⟩, d⟩ := s
        · exact absurd below (by simp [Step.belowDraw])
        · by_cases eq : c' = c
          · subst eq
            simp only [Step.belowDraw, ↓reduceDIte, Option.some.injEq] at below
            subst below
            exact mem_logOf.mpr ⟨_, mem'', at'⟩
          · simp [Step.belowDraw, eq] at below
      have deep := walk_mono sub (next c) q b (ih c _ q b h)
      have top : (Game.draw C bad next, next c) ∈ logOf (Game.draw C bad next) steps :=
        mem_logOf.mpr ⟨_, root, List.mem_singleton.mpr rfl⟩
      simp only [walk, top, ↓reduceIte]
      exact deep
  | recv M next ih =>
    intro steps p b h
    match p with
    | none => exact absurd h (by simp [follow])
    | some ⟨m, q⟩ =>
      have sub : ∀ e ∈ logOf (next m) (steps.filterMap (Step.belowRecv m)),
          e ∈ logOf (Game.recv M next) steps := by
        intro e mem
        obtain ⟨s', mem', at'⟩ := mem_logOf.mp mem
        obtain ⟨s, mem'', below⟩ := List.mem_filterMap.mp mem'
        obtain ⟨_ | ⟨m', q'⟩, d⟩ := s
        · exact absurd below (by simp [Step.belowRecv])
        · by_cases eq : m' = m
          · subst eq
            simp only [Step.belowRecv, ↓reduceDIte, Option.some.injEq] at below
            subst below
            exact mem_logOf.mpr ⟨_, mem'', at'⟩
          · simp [Step.belowRecv, eq] at below
      exact walk_mono sub (next m) q b (ih m _ q b h)

namespace Restorer

open Classical in
/-- One restoration on a challenge table. The position `p` is answered from `acc`, the
restorations answered so far, if it is there. Otherwise it is answered by the next entry of
`pre` if that entry is at `p`, and by new coins if not, after which `pre` is dropped. -/
noncomputable def replayStep (p : Pos g) (pre acc : List (Step g))
    (k : (Pos.node g p).Drawn → List (Step g) → List (Step g) → Interaction T F γ) :
    Interaction T F γ :=
  match answerAt p acc with
  | some c => k c pre acc
  | none =>
    match pre with
    | [] => Drawn.into (Pos.node g p) fun c => k c [] (⟨p, c⟩ :: acc)
    | s :: rest =>
      if h : s.1 = p then k (h ▸ s.2) rest (⟨p, h ▸ s.2⟩ :: acc)
      else Drawn.into (Pos.node g p) fun c => k c [] (⟨p, c⟩ :: acc)

/-- **One run of the prover on a challenge table.** The table is `pre`, answers to the
prover's first restorations at new positions, oldest first: an entry is used when the prover
names its position, and from the first mismatch on, and after `pre`, the coins are new. A
position restored again has the answer it had: the oracle is a table, as in ePrint 2026/1983,
Definition 10.15. The oracle `T → F` is the experiment's, so every run reads the same
auxiliary environment. The result is the answered restorations, newest first, the final path
and the output. -/
noncomputable def replay : Restorer T F g α → List (Step g) → List (Step g) →
    Interaction T F (List (Step g) × Pos g × α)
  | .query t k, pre, acc => .query t fun u => replay (k u) pre acc
  | .restore p next, pre, acc =>
      replayStep p pre acc fun c pre acc => replay (next c) pre acc
  | .name p a, _, acc => .done (acc, p, a)

/-- **No position is restored twice**, on any path, and none of `seen` is restored. -/
def Fresh : Restorer T F g α → List (Pos g) → Prop
  | .query _ k, seen => ∀ u, (k u).Fresh seen
  | .restore p next, seen => p ∉ seen ∧ ∀ c, (next c).Fresh (p :: seen)
  | .name _ _, _ => True

/-- **The prover that skips its repeated restorations**: at a position that `acc` answers it
continues with that answer and restores nothing. -/
noncomputable def memo : Restorer T F g α → List (Step g) → Restorer T F g α
  | .query t k, acc => .query t fun u => (k u).memo acc
  | .restore p next, acc =>
      match answerAt p acc with
      | some c => (next c).memo acc
      | none => .restore p fun c => (next c).memo (⟨p, c⟩ :: acc)
  | .name p a, _ => .name p a

theorem fresh_memo (X : Restorer T F g α) :
    ∀ acc : List (Step g), (X.memo acc).Fresh (acc.map Sigma.fst) := by
  induction X with
  | query t k ih => exact fun acc u => ih u acc
  | restore p next ih =>
    intro acc
    unfold memo
    cases at' : answerAt p acc with
    | some c => exact ih c acc
    | none => exact ⟨answerAt_eq_none_iff.mp at', fun c => ih c (⟨p, c⟩ :: acc)⟩
  | name p a => exact fun _ => trivial

theorem AtMost.succ {X : Restorer T F g α} {n : ℕ} (atMost : X.AtMost n) :
    X.AtMost (n + 1) := by
  induction atMost with
  | query _ ih => exact .query ih
  | restore _ ih => exact .restore ih
  | name p a n => exact .name p a (n + 1)

theorem atMost_memo {X : Restorer T F g α} {n : ℕ} (atMost : X.AtMost n) :
    ∀ acc : List (Step g), (X.memo acc).AtMost n := by
  induction atMost with
  | query _ ih => exact fun acc => .query fun u => ih u acc
  | @restore p next n _ ih =>
    intro acc
    unfold memo
    cases answerAt p acc with
    | some c => exact (ih c acc).succ
    | none => exact .restore fun c => ih c (⟨p, c⟩ :: acc)
  | name p a n => exact fun _ => .name p a n

/-- **The prover that skips its repeated restorations has the same run on every table.** -/
theorem replay_memo (X : Restorer T F g α) :
    ∀ pre acc : List (Step g), (X.memo acc).replay pre acc = X.replay pre acc := by
  induction X with
  | query t k ih =>
    exact fun pre acc => congrArg (Interaction.query t) (funext fun u => ih u pre acc)
  | restore p next ih =>
    intro pre acc
    unfold memo
    cases at' : answerAt p acc with
    | some c =>
      show ((next c).memo acc).replay pre acc =
        replayStep p pre acc fun c pre acc => replay (next c) pre acc
      rw [ih c pre acc]
      unfold replayStep
      rw [at']
    | none =>
      show (replayStep p pre acc fun c pre acc' =>
          replay ((next c).memo (⟨p, c⟩ :: acc)) pre acc') =
        replayStep p pre acc fun c pre acc => replay (next c) pre acc
      unfold replayStep
      rw [at']
      cases pre with
      | nil =>
        show (Drawn.into (Pos.node g p) fun c =>
            replay ((next c).memo (⟨p, c⟩ :: acc)) [] (⟨p, c⟩ :: acc)) =
          Drawn.into (Pos.node g p) fun c => replay (next c) [] (⟨p, c⟩ :: acc)
        exact congrArg _ (funext fun c => ih c [] _)
      | cons s rest =>
        by_cases h : s.1 = p
        · simp only [h, ↓reduceDIte]
          exact ih _ rest _
        · simp only [h, ↓reduceDIte]
          exact congrArg (Drawn.into (Pos.node g p)) (funext fun c => ih c [] _)
  | name p a => exact fun _ _ => rfl

/-- **For a prover that restores each position once, the run on the empty table is the tree's
experiment** `Restorer.erase`, from the restorations `acc` answered so far. -/
theorem prob_replay_of_fresh (O : T → F) (E : α → Option β → Prop) (X : Restorer T F g α) :
    ∀ acc : List (Step g), X.Fresh (acc.map Sigma.fst) →
      Interaction.prob O (X.replay [] acc) (fun _ r => E r.2.2 (walk (logOf g r.1) g r.2.1)) =
        Interaction.prob O (X.erase (logOf g acc)) fun _ y => E y.1 y.2 := by
  induction X with
  | query t k ih => exact fun acc fresh => ih (O t) acc (fresh (O t))
  | restore p next ih =>
    intro acc fresh
    show Interaction.prob O (replayStep p [] acc fun c pre acc => replay (next c) pre acc) _ =
      Interaction.prob O (Drawn.into (Pos.node g p) fun c =>
        (next c).erase (Drawn.log (Pos.node g p) c (logOf g acc))) _
    unfold replayStep
    rw [answerAt_eq_none_iff.mpr fresh.1]
    exact Drawn.prob_into_eq O (Pos.node g p) fun c => ih c (⟨p, c⟩ :: acc) (fresh.2 c)
  | name p a => exact fun acc _ => rfl

/-- **The run of any prover on the empty table is the tree's experiment of the prover that
skips its repeated restorations.** -/
theorem prob_replay (O : T → F) (E : α → Option β → Prop) (X : Restorer T F g α) :
    Interaction.prob O (X.replay [] []) (fun _ r => E r.2.2 (walk (logOf g r.1) g r.2.1)) =
      Interaction.prob O ((X.memo []).erase []) fun _ y => E y.1 y.2 := by
  rw [← replay_memo X [] []]
  exact prob_replay_of_fresh O E (X.memo []) [] (fresh_memo X [])

end Restorer

/-! ## The extractor -/

/-- **A rewinding strategy** against a prover of the game `g` with outputs in `α`. It returns
a result in `W`, flips coins of its own, or reruns the prover on a challenge table of its
choice and reads that run.

The type bounds the access and nothing else. A `Rewinder` reads the prover only through its
runs, but each node is a function of Lean, so it may return what no algorithm finds
(`chooser_pair_iff_sound`). -/
inductive Rewinder {β : Type} (g : Game β) (α W : Type) : Type 1 where
  | out (w : W) : Rewinder g α W
  | flip (C : Type) [Fintype C] [Nonempty C] (k : C → Rewinder g α W) : Rewinder g α W
  | rerun (pre : List (Step g)) (k : List (Step g) × Pos g × α → Rewinder g α W) :
      Rewinder g α W

variable {W : Type}

/-- **The extractor against a prover**: its result with the number of reruns. -/
noncomputable def Rewinder.against (X : Restorer T F g α) :
    Rewinder g α W → Interaction T F (W × ℕ)
  | Rewinder.out w => .done (w, 0)
  | Rewinder.flip C k => .draw C fun c => against X (k c)
  | Rewinder.rerun pre k =>
      (X.replay pre []).seq fun r => (against X (k r)).seq fun y => .done (y.1, y.2 + 1)

/-- **The extraction experiment** (ePrint 2026/1983, Definition 10.15): the prover runs on a
uniform table, and the extractor, given that run, reruns the prover. The result is the first
run, the extractor's result and the number of reruns. -/
noncomputable def experiment (X : Restorer T F g α)
    (E : List (Step g) × Pos g × α → Rewinder g α W) :
    Interaction T F ((List (Step g) × Pos g × α) × W × ℕ) :=
  (X.replay [] []).seq fun r => ((E r).against X).seq fun y => .done (r, y)

end ProtogaLattice.Compression.Game
