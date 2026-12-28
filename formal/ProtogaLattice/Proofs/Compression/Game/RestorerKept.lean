import ProtogaLattice.Proofs.Compression.Commit.PublicGameEmb

/-!
# A prover that names only the positions that acceptance needs loses nothing

A class of provers of a game may be confined to a set `Q` of positions: codes read through a
map of the game's tree (`Restorer.Codes.pull`) read a move only at a position that the map
keeps (`Emb.Live`). This file shows what such a confinement costs when every path that ends
in the event has its end and its draws in `Q`: nothing, at the level of provers. For every
prover and every oracle there is a prover that restores and names positions of `Q` alone,
restores no more often, and reaches the event at least as often. A restoration outside `Q`
is replaced by its best coins, so the prover found depends on the oracle and is not printed
by a machine here.

* `follow_of_answered`: the result on a path depends only on the answers at its draws.
* `Emb.Kept`: **the map keeps the path and each draw on it.**
* `Restorer.exists_within`: **a prover within `Q` that reaches the event at least as often.**
* `Emb.exists_names_live`: the same at the positions that a map keeps.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset

variable {T F α β β' γ : Type}

theorem Pos.Answered.and : ∀ {g : Game β} {S S' : (p : Pos g) → (Pos.node g p).Drawn → Prop}
    {p : Pos g}, Pos.Answered g S p → Pos.Answered g S' p →
      Pos.Answered g (fun q d => S q d ∧ S' q d) p
  | Game.pure _, _, _, _, _, _ => trivial
  | Game.draw _ _ _, _, _, none, _, _ => trivial
  | Game.draw _ _ next, _, _, some ⟨c, _⟩, h, h' =>
      ⟨⟨h.1, h'.1⟩, Pos.Answered.and (g := next c) h.2 h'.2⟩
  | Game.recv _ _, _, _, none, _, _ => trivial
  | Game.recv _ next, _, _, some ⟨m, _⟩, h, h' => Pos.Answered.and (g := next m) h h'

/-- **The result on a path depends only on the answers at its draws**: a table that answers
each draw of the path with the coins on the path gives the result that any table gives. -/
theorem follow_of_answered : ∀ (g : Game β) (steps steps' : List (Step g)) (p : Pos g) (b : β),
    Pos.Answered g (fun q d => (⟨q, d⟩ : Step g) ∈ steps') p → follow g steps p = some b →
      follow g steps' p = some b := by
  intro g
  induction g with
  | pure a =>
    intro steps steps' p b _ h
    simpa [follow] using h
  | draw C bad next ih =>
    intro steps steps' p b answered h
    match p with
    | none => simp [follow] at h
    | some ⟨c, q⟩ =>
      simp only [follow] at h ⊢
      split_ifs at h
      rw [ite_eq_left answered.1]
      exact ih c _ _ q b (answered.2.mono fun q' d mem =>
        List.mem_filterMap.mpr ⟨_, mem, by simp [Step.belowDraw]⟩) h
  | recv M next ih =>
    intro steps steps' p b answered h
    match p with
    | none => simp [follow] at h
    | some ⟨m, q⟩ =>
      simp only [follow] at h ⊢
      exact ih m _ _ q b (Pos.Answered.mono (g := next m) (fun q' d mem =>
        List.mem_filterMap.mpr ⟨_, mem, by simp [Step.belowRecv]⟩) answered) h

variable {g : Game β} {g' : Game β'}

open Classical in
/-- The answered restorations at positions of `Q`. -/
noncomputable def keep (Q : Pos g → Prop) (steps : List (Step g)) : List (Step g) :=
  steps.filter fun s => Q s.1

theorem keep_cons_pos {Q : Pos g → Prop} {s : Step g} (rest : List (Step g)) (h : Q s.1) :
    keep Q (s :: rest) = s :: keep Q rest := by
  simp [keep, h]

theorem keep_cons_neg {Q : Pos g → Prop} {s : Step g} (rest : List (Step g)) (h : ¬ Q s.1) :
    keep Q (s :: rest) = keep Q rest := by
  simp [keep, h]

theorem mem_keep {Q : Pos g → Prop} {s : Step g} {steps : List (Step g)} :
    s ∈ keep Q steps ↔ s ∈ steps ∧ Q s.1 := by
  simp [keep]

theorem answerAt_keep {Q : Pos g → Prop} {p : Pos g} (h : Q p) (acc : List (Step g)) :
    answerAt p (keep Q acc) = answerAt p acc := by
  induction acc with
  | nil => rfl
  | cons s rest ih =>
    by_cases at' : s.1 = p
    · rw [keep_cons_pos rest (at' ▸ h)]
      simp [answerAt, at']
    · by_cases here : Q s.1
      · rw [keep_cons_pos rest here]
        simp [answerAt, at', ih]
      · rw [keep_cons_neg rest here]
        simp [answerAt, at', ih]

/-- **Some coins of a restoration are at least as good as the draw.** -/
theorem Drawn.exists_prob_into_le (O : T → F) (n : Game β) (k : n.Drawn → Interaction T F γ)
    (E : List (T × F) → γ → Prop) :
    ∃ c, Interaction.prob O (Drawn.into n k) E ≤ Interaction.prob O (k c) E := by
  cases n with
  | pure b => exact ⟨(), le_rfl⟩
  | recv M next => exact ⟨(), le_rfl⟩
  | draw C bad next =>
    obtain ⟨c, -, best⟩ := Finset.exists_max_image (Finset.univ : Finset C)
      (fun c => Interaction.prob O (k c) E) Finset.univ_nonempty
    exact ⟨c, (Finset.expect_le_expect fun c' _ => best c' (Finset.mem_univ c')).trans
      (Finset.expect_const Finset.univ_nonempty _).le⟩

namespace Restorer

/-- **A prover within `Q` that reaches the event at least as often.** `P` is a set of
results of the game. Every answered path that ends in `P` ends at a position of `Q`
(`ends`), and has the same result on the answers at positions of `Q` alone (`reads`). Then
for every prover, every oracle and every answers so far, some prover restores and names
positions of `Q` alone, restores at most as often, and on the answers at positions of `Q`
names an answered path that ends in `P` with at least the probability of the prover. -/
theorem exists_within (O : T → F) (Q : Pos g → Prop) (P : β → Prop) (root : Pos g)
    (here : Q root)
    (ends : ∀ steps p b, follow g steps p = some b → P b → Q p)
    (reads : ∀ steps p b, follow g steps p = some b → P b →
      follow g (keep Q steps) p = some b) :
    ∀ (X : Restorer T F g α) (acc : List (Step g)),
      ∃ X' : Restorer T F g α, X'.Names Q ∧ (∀ n, X.AtMost n → X'.AtMost n) ∧
        Interaction.prob O (X.replay [] acc)
            (fun _ r => ∃ b, follow g r.1 r.2.1 = some b ∧ P b) ≤
          Interaction.prob O (X'.replay [] (keep Q acc))
            (fun _ r => ∃ b, follow g r.1 r.2.1 = some b ∧ P b) := by
  classical
  intro X
  induction X with
  | query t k ih =>
    intro acc
    choose X' names atMost le using fun u => ih u acc
    refine ⟨.query t X', .query names, fun n h => ?_, le (O t)⟩
    cases h with
    | query h => exact .query fun u => atMost u n (h u)
  | name p a =>
    intro acc
    by_cases at' : Q p
    · refine ⟨.name p a, .name a at', fun n _ => .name p a n, ?_⟩
      show Interaction.prob O (.done (acc, p, a)) _ ≤
        Interaction.prob O (.done (keep Q acc, p, a)) _
      simp only [Interaction.prob]
      by_cases won : ∃ b, follow g acc p = some b ∧ P b
      · obtain ⟨b, followed, holds⟩ := won
        rw [ite_eq_left ⟨b, followed, holds⟩, ite_eq_left ⟨b, reads acc p b followed holds, holds⟩]
      · rw [ite_eq_right won]
        split <;> norm_num
    · refine ⟨.name root a, .name a here, fun n _ => .name root a n, ?_⟩
      have lost : ¬ ∃ b, follow g acc p = some b ∧ P b := fun ⟨b, followed, holds⟩ =>
        at' (ends acc p b followed holds)
      show Interaction.prob O (.done (acc, p, a)) _ ≤ _
      simp only [Interaction.prob]
      rw [ite_eq_right lost]
      exact Interaction.prob_nonneg O _ _
  | restore p next ih =>
    intro acc
    cases answered : answerAt p acc with
    | some c =>
      have left : (Restorer.restore p next).replay [] acc = (next c).replay [] acc := by
        show replayStep p [] acc (fun c pre acc => replay (next c) pre acc) = _
        simp only [replayStep, answered]
      rw [left]
      by_cases at' : Q p
      · choose X' names atMost le using fun c' => ih c' acc
        refine ⟨.restore p X', .restore at' names, fun n h => ?_, ?_⟩
        · cases h with
          | restore h => exact .restore fun c' => atMost c' _ (h c')
        · have right : (Restorer.restore p X').replay [] (keep Q acc) =
              (X' c).replay [] (keep Q acc) := by
            show replayStep p [] (keep Q acc) (fun c pre acc => replay (X' c) pre acc) = _
            simp only [replayStep, answerAt_keep at' acc, answered]
          rw [right]
          exact le c
      · obtain ⟨X', names, atMost, le⟩ := ih c acc
        refine ⟨X', names, fun n h => ?_, le⟩
        cases h with
        | restore h => exact (atMost _ (h c)).succ
    | none =>
      have left : (Restorer.restore p next).replay [] acc =
          Drawn.into (Pos.node g p) fun c => (next c).replay [] (⟨p, c⟩ :: acc) := by
        show replayStep p [] acc (fun c pre acc => replay (next c) pre acc) = _
        simp only [replayStep, answered]
      rw [left]
      by_cases at' : Q p
      · choose X' names atMost le using fun c => ih c (⟨p, c⟩ :: acc)
        refine ⟨.restore p X', .restore at' names, fun n h => ?_, ?_⟩
        · cases h with
          | restore h => exact .restore fun c' => atMost c' _ (h c')
        · have right : (Restorer.restore p X').replay [] (keep Q acc) =
              Drawn.into (Pos.node g p) fun c => (X' c).replay [] (keep Q (⟨p, c⟩ :: acc)) := by
            show replayStep p [] (keep Q acc) (fun c pre acc => replay (X' c) pre acc) = _
            simp only [replayStep, answerAt_keep at' acc, answered]
            exact congrArg _ (funext fun c => by rw [keep_cons_pos (s := ⟨p, c⟩) acc at'])
          rw [right]
          exact Drawn.prob_into_le O _ le
      · obtain ⟨c, best⟩ := Drawn.exists_prob_into_le O (Pos.node g p)
          (fun c => (next c).replay [] (⟨p, c⟩ :: acc))
          (fun _ r => ∃ b, follow g r.1 r.2.1 = some b ∧ P b)
        obtain ⟨X', names, atMost, le⟩ := ih c (⟨p, c⟩ :: acc)
        rw [keep_cons_neg (s := ⟨p, c⟩) acc at'] at le
        refine ⟨X', names, fun n h => ?_, best.trans le⟩
        cases h with
        | restore h => exact (atMost _ (h c)).succ

end Restorer

namespace Emb

/-- **The map keeps the path and each draw on it**: the position is kept, and so is the
position of every draw on its path. A restoration at each draw of such a path is one that a
prover confined to kept positions makes. -/
def Kept (e : Emb g g') (p : Pos g) : Prop :=
  e.Live p ∧ Pos.Answered g (fun q _ => e.Live q) p

theorem cast_kept {g₁ g₂ : Game β'} (same : g₁ = g₂) (e : Emb g g₁) (p : Pos g) :
    (e.cast same).Kept p ↔ e.Kept p := by
  subst same
  rfl

/-- **A prover that names kept positions alone and reaches the event at least as often.**
If the map keeps every answered path that ends in `P`, with its draws (`kept`), then for
every prover and every oracle some prover restores and names kept positions alone, restores
at most as often, and names an answered path that ends in `P` with at least the probability
of the prover. -/
theorem exists_names_live (e : Emb g g') (O : T → F) (P : β → Prop) (root : Pos g)
    (here : e.Live root)
    (kept : ∀ steps p b, follow g steps p = some b → P b → e.Kept p)
    (X : Restorer T F g α) :
    ∃ X' : Restorer T F g α, X'.Names e.Live ∧ (∀ n, X.AtMost n → X'.AtMost n) ∧
      Interaction.prob O (X.replay [] [])
          (fun _ r => ∃ b, follow g r.1 r.2.1 = some b ∧ P b) ≤
        Interaction.prob O (X'.replay [] [])
          (fun _ r => ∃ b, follow g r.1 r.2.1 = some b ∧ P b) :=
  Restorer.exists_within O e.Live P root here
    (fun steps p b followed holds => (kept steps p b followed holds).1)
    (fun steps p b followed holds => follow_of_answered g steps _ p b
      (((follow_answered g steps p b followed).and (kept steps p b followed holds).2).mono
        fun _ _ both => mem_keep.mpr both) followed) X []

end Emb

end ProtogaLattice.Compression.Game
