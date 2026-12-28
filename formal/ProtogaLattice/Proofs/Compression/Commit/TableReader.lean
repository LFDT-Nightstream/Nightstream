import ProtogaLattice.Proofs.Compression.Commit.TwoCheckpoint
import ProtogaLattice.Proofs.Compression.Commit.Embed

/-!
# An opening argument that reads the tables off the commitments

Decision record: `paper/decisions/DR-050-final-composition.md`.

`two_checkpoint_opening_assumption` is assumed of an opening argument. For one kind of
argument it is a theorem: the argument accepts only where tables that a fixed function `w`
reads off the messages have the clear parts, open the commitments and pass the ideal check
(`CommitProtocol.Reads`). The strategy returns those tables and reruns nothing. An accepted
path that they do not explain has a coin in a bad set of the ideal game on them, and the
tables were fixed by the messages before that coin, so the state-restoration bound of the
tree (`Game.restore_avoids`, `Game.restore_cost`) applies.

The bound is for a game with those bad sets on the tree of the committed game
(`CommitProtocol.checked`). The committed game is mapped into it (`CommitProtocol.audit`,
an `Emb`), and no position is lost.

* `Game.plain`, `Emb.plain`, `Emb.ite`: a game with no bad set, and maps into it.
* `CommitProtocol.checked`, `CommitProtocol.audit`: **the committed game with the ideal
  game's bad sets on the tables read**, whose result carries the explanation of the path.
* `CommitProtocol.Reads`: **the opening argument accepts only what the tables read
  explain**, up to the coins.
* `CommitProtocol.checked_avoids`, `CommitProtocol.checked_densityLe`,
  `CommitProtocol.audit_live`, `CommitProtocol.audit_result`: the facts of that game.
* `Game.StageCostLe.densityLe`: stage densities bound the density of every draw.
* `PathExtractor.reader`: the strategy that returns the tables read.
* `Committed.prob_unexplained_le`: **an accepted path that the tables read do not explain
  has probability at most the restorations times the draws' density.**
* `two_checkpoint_opening_of_reads`: **the opening assumption, proved**, at the errors 0 and
  the kernel term 0, for that strategy.
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Compression.Game ProtogaLattice.Compression.Game.Interaction

namespace Game

variable {β β' : Type}

/-- The game with no bad set and its results mapped. -/
def plain (f : β → β') : Game β → Game β'
  | pure b => pure (f b)
  | draw C _ next => draw C ∅ fun c => (next c).plain f
  | recv M next => recv M fun m => (next m).plain f

theorem plain_densityLe (f : β → β') {ε : ℝ} (nonneg : 0 ≤ ε) :
    ∀ g : Game β, (g.plain f).DensityLe ε
  | pure _ => trivial
  | draw _ _ next => ⟨by simpa using nonneg, fun c => plain_densityLe f nonneg (next c)⟩
  | recv _ next => fun m => plain_densityLe f nonneg (next m)

theorem plain_avoids (f : β → β') (Q : β' → Prop) :
    ∀ g : Game β, (g.Ends fun b => Q (f b)) → (g.plain f).Avoids Q
  | pure _, ends => ends
  | draw _ _ next, ends => fun c _ => plain_avoids f Q (next c) (ends c)
  | recv _ next, ends => fun m => plain_avoids f Q (next m) (ends m)

/-- The map of a game into itself with no bad set. -/
def Emb.plain (f : β → β') : (g : Game β) → Emb g (g.plain f)
  | Game.pure b => .tail (Game.pure b) (f b)
  | Game.draw _ _ next => .draw fun c => Emb.plain f (next c)
  | Game.recv _ next => .recv id fun m => Emb.plain f (next m)

theorem Emb.plain_live (f : β → β') : ∀ (g : Game β) (p : Pos g), (Emb.plain f g).Live p
  | Game.pure _, _ => fun h => h
  | Game.draw _ _ _, none => trivial
  | Game.draw _ _ next, some ⟨c, p⟩ => Emb.plain_live f (next c) p
  | Game.recv _ _, none => trivial
  | Game.recv _ next, some ⟨m, p⟩ => Emb.plain_live f (next m) p

theorem Emb.plain_result (f : β → β') : ∀ (g : Game β) (steps : List (Step g)) (p : Pos g)
    (b : β), follow g steps p = some b → (Emb.plain f g).result p = some (f b)
  | Game.pure a, _, _, b, h => by
    simp only [follow, Option.some.injEq] at h
    exact congrArg (fun x => some (f x)) h
  | Game.draw _ _ _, _, none, _, h => absurd h (by simp [follow])
  | Game.draw _ _ next, _, some ⟨c, q⟩, b, h => by
    simp only [follow] at h
    split_ifs at h
    exact Emb.plain_result f (next c) _ q b h
  | Game.recv _ _, _, none, _, h => absurd h (by simp [follow])
  | Game.recv _ next, _, some ⟨m, q⟩, b, h => by
    simp only [follow] at h
    exact Emb.plain_result f (next m) _ q b h

/-- A map into one of two games, chosen by a condition. -/
def Emb.ite {c : Prop} (h : Decidable c) {g : Game β} {A B : Game β'} (e₁ : c → Emb g A)
    (e₂ : ¬ c → Emb g B) : Emb g (@_root_.ite _ c h A B) :=
  match h with
  | isTrue hc => e₁ hc
  | isFalse hn => e₂ hn

theorem Emb.ite_live {c : Prop} (h : Decidable c) {g : Game β} {A B : Game β'}
    (e₁ : c → Emb g A) (e₂ : ¬ c → Emb g B) (p : Pos g) (l₁ : ∀ hc, (e₁ hc).Live p)
    (l₂ : ∀ hn, (e₂ hn).Live p) : (Emb.ite h e₁ e₂).Live p := by
  cases h with
  | isTrue hc => exact l₁ hc
  | isFalse hn => exact l₂ hn

theorem Emb.ite_result_pos {c : Prop} (h : Decidable c) {g : Game β} {A B : Game β'}
    (e₁ : c → Emb g A) (e₂ : ¬ c → Emb g B) (p : Pos g) (hc : c) :
    (Emb.ite h e₁ e₂).result p = (e₁ hc).result p := by
  cases h with
  | isTrue _ => rfl
  | isFalse hn => exact absurd hc hn

theorem Emb.ite_result_neg {c : Prop} (h : Decidable c) {g : Game β} {A B : Game β'}
    (e₁ : c → Emb g A) (e₂ : ¬ c → Emb g B) (p : Pos g) (hn : ¬ c) :
    (Emb.ite h e₁ e₂).result p = (e₂ hn).result p := by
  cases h with
  | isTrue hc => exact absurd hc hn
  | isFalse _ => rfl

theorem StageCostLe.densityLe : ∀ {g : Game β} {es : List ℝ} {ε : ℝ},
    g.StageCostLe es → (∀ e ∈ es, e ≤ ε) → g.DensityLe ε
  | pure _, _, _, _, _ => trivial
  | draw _ _ _, [], _, h, _ => h.elim
  | draw _ _ next, _ :: _, _, h, le =>
      ⟨h.1.trans (le _ List.mem_cons_self), fun c =>
        StageCostLe.densityLe (g := next c) (h.2 c) fun e mem => le e (List.mem_cons_of_mem _ mem)⟩
  | recv _ next, _, _, h, le => fun m => StageCostLe.densityLe (g := next m) (h m) le

end Game

variable {Key V A : Type}

namespace CommitProtocol

open Classical in
/-- **The committed game with the bad sets of the ideal game on the tables that `w` reads.**
It has the tree of `real`. At a message whose clear part is that of the table read and
whose commitment opens to it, the game goes on with that table; at any other message it goes
on as the committed game, with no bad set. A draw has the ideal game's bad set on the tables
read so far. The result is the committed game's, with the view and the accepted result of
the ideal check when the path is explained: `clean` holds, no coin was in its bad set, every
message was consistent, and the ideal check is a test that accepts. -/
noncomputable def checked : {Ts Cs : Type} → (P : CommitProtocol Key V A Ts Cs) →
    P.Relaxation → P.Tables → Key → Ts → Cs → Prop → Game ((V × Bool) × Option (V × A))
  | _, _, close view check argue, _, _, key, ts, cs, clean =>
      ((argue key cs).bind fun ok => Game.pure (view, ok)).plain fun y =>
        (y, if h : clean ∧ ∃ a, check ts = Game.pure (some a) then some (view, h.2.choose)
          else none)
  | _, _, draw C bad next, rel, w, key, ts, cs, clean =>
      Game.draw C (bad ts) fun c =>
        (next c).checked (rel c) (w c) key ts cs (clean ∧ c ∉ bad ts)
  | _, _, send _ X Com clear _ next, rel, w, key, ts, cs, clean =>
      Game.recv (X × Com) fun m =>
        if clear ts (w.1 m) = m.1 ∧ rel.1 key m.2 (w.1 m) then
          (next m.1).checked (rel.2 m.1) (w.2 m.1) key (ts, w.1 m) (cs, m.2) clean
        else ((next m.1).real key (cs, m.2)).plain fun y => (y, none)

open Classical in
/-- The map of the committed game into `checked`. -/
noncomputable def audit : {Ts Cs : Type} → (P : CommitProtocol Key V A Ts Cs) →
    (rel : P.Relaxation) → (w : P.Tables) → (key : Key) → (ts : Ts) → (cs : Cs) →
    (clean : Prop) → Emb (P.real key cs) (P.checked rel w key ts cs clean)
  | _, _, close _ _ _, _, _, _, _, _, _ => Emb.plain _ _
  | _, _, draw _ bad next, rel, w, key, ts, cs, clean =>
      .draw fun c => (next c).audit (rel c) (w c) key ts cs (clean ∧ c ∉ bad ts)
  | _, _, send _ _ _ _ _ next, rel, w, key, ts, cs, clean =>
      .recv id fun m => Emb.ite _
        (fun _ => (next m.1).audit (rel.2 m.1) (w.2 m.1) key (ts, w.1 m) (cs, m.2) clean)
        (fun _ => Emb.plain _ _)

/-- **The opening argument accepts only what the tables read explain.** Along the committed
game: at a message whose clear part is not that of the table that `w` reads, or whose
commitment does not open to it, the committed verifier rejects at every end below; and at
the close, wherever the opening argument accepts, the ideal check on the tables read is a
test that accepts. Nothing is said of the coins. -/
def Reads : {Ts Cs : Type} → (P : CommitProtocol Key V A Ts Cs) → P.Relaxation → P.Tables →
    Key → Ts → Cs → Prop
  | _, _, close _ check argue, _, _, key, ts, cs =>
      (argue key cs).Ends fun ok => ok = true → ∃ a, check ts = Game.pure (some a)
  | _, _, draw _ _ next, rel, w, key, ts, cs => ∀ c, (next c).Reads (rel c) (w c) key ts cs
  | _, _, send _ _ _ clear _ next, rel, w, key, ts, cs => ∀ m,
      (clear ts (w.1 m) = m.1 ∧ rel.1 key m.2 (w.1 m) →
        (next m.1).Reads (rel.2 m.1) (w.2 m.1) key (ts, w.1 m) (cs, m.2)) ∧
      (¬ (clear ts (w.1 m) = m.1 ∧ rel.1 key m.2 (w.1 m)) →
        ((next m.1).real key (cs, m.2)).Ends fun y => y.2 = false)

theorem audit_live {Ts Cs : Type} (P : CommitProtocol Key V A Ts Cs) :
    ∀ (rel : P.Relaxation) (w : P.Tables) (key : Key) (ts : Ts) (cs : Cs) (clean : Prop)
      (p : Pos (P.real key cs)), (P.audit rel w key ts cs clean).Live p := by
  induction P with
  | close view check argue => exact fun _ _ _ _ _ _ p => Emb.plain_live _ _ p
  | draw C bad next ih =>
    intro rel w key ts cs clean p
    match p with
    | none => exact trivial
    | some ⟨c, q⟩ => exact ih c _ _ _ _ _ _ q
  | send M X Com clear commit next ih =>
    intro rel w key ts cs clean p
    match p with
    | none => exact trivial
    | some ⟨m, q⟩ =>
      exact Emb.ite_live _ _ _ q (fun _ => ih m.1 _ _ _ _ _ _ q) fun _ => Emb.plain_live _ _ q

open Classical in
/-- **The paths of `checked` off its bad sets end in an explanation wherever the opening
argument accepts**, for an argument that accepts only what the tables read explain. -/
theorem checked_avoids {Ts Cs : Type} (P : CommitProtocol Key V A Ts Cs) :
    ∀ (rel : P.Relaxation) (w : P.Tables) (key : Key) (ts : Ts) (cs : Cs) (clean : Prop),
      clean → P.Reads rel w key ts cs →
      (P.checked rel w key ts cs clean).Avoids fun r => r.1.2 = true → r.2.isSome = true := by
  induction P with
  | close view check argue =>
    intro rel w key ts cs clean holds reads
    refine Game.plain_avoids _ _ _ ((ends_bind _ _ _).mpr (reads.mono fun ok passes => ?_))
    intro accepted
    have h : clean ∧ ∃ a, check ts = Game.pure (some a) := ⟨holds, passes accepted⟩
    show (if h : clean ∧ ∃ a, check ts = Game.pure (some a) then some (view, h.2.choose)
      else none).isSome = true
    rw [dite_eq_left_of_eq_true (eq_true h)]
    rfl
  | draw C bad next ih =>
    intro rel w key ts cs clean holds reads c out
    exact ih c _ _ _ _ _ _ ⟨holds, out⟩ (reads c)
  | send M X Com clear commit next ih =>
    intro rel w key ts cs clean holds reads m
    show Game.Avoids (if clear ts (w.1 m) = m.1 ∧ rel.1 key m.2 (w.1 m) then _ else _) _
    split_ifs with consistent
    · exact ih m.1 _ _ _ _ _ _ holds ((reads m).1 consistent)
    · exact Game.plain_avoids _ _ _ (((reads m).2 consistent).mono fun y rejected accepted =>
        absurd accepted (by rw [rejected]; exact Bool.false_ne_true))

open Classical in
/-- **The draws of `checked` have the density of the ideal game's.** -/
theorem checked_densityLe {Ts Cs : Type} (P : CommitProtocol Key V A Ts Cs) {ε : ℝ}
    (nonneg : 0 ≤ ε) :
    ∀ (rel : P.Relaxation) (w : P.Tables) (key : Key) (ts : Ts) (cs : Cs) (clean : Prop),
      (P.ideal ts).DensityLe ε → (P.checked rel w key ts cs clean).DensityLe ε := by
  induction P with
  | close view check argue => exact fun _ _ _ _ _ _ _ => Game.plain_densityLe _ nonneg _
  | draw C bad next ih =>
    intro rel w key ts cs clean density
    exact ⟨density.1, fun c => ih c _ _ _ _ _ _ (density.2 c)⟩
  | send M X Com clear commit next ih =>
    intro rel w key ts cs clean density m
    show Game.DensityLe (if clear ts (w.1 m) = m.1 ∧ rel.1 key m.2 (w.1 m) then _ else _) _
    split_ifs with consistent
    · have at_table : ((next (clear ts (w.1 m))).ideal (ts, w.1 m)).DensityLe ε :=
        density (w.1 m)
      rw [consistent.1] at at_table
      exact ih m.1 _ _ _ _ _ _ at_table
    · exact Game.plain_densityLe _ nonneg _

open Classical in
/-- **The result of `checked` on an answered path** is the committed game's, with an
explanation only where `clean` holds and the tables read explain the path. -/
theorem audit_result {Ts Cs : Type} (P : CommitProtocol Key V A Ts Cs) :
    ∀ (rel : P.Relaxation) (w : P.Tables) (key : Key) (ts : Ts) (cs : Cs) (clean : Prop)
      (steps : List (Step (P.real key cs))) (p : Pos (P.real key cs)) (y : V × Bool),
      follow (P.real key cs) steps p = some y →
      ∃ e, (P.audit rel w key ts cs clean).result p = some (y, e) ∧
        ∀ y', e = some y' → clean ∧ P.ExplainsWith rel w key ts cs p y' := by
  induction P with
  | close view check argue =>
    intro rel w key ts cs clean steps p y followed
    refine ⟨_, Emb.plain_result _ _ steps p y followed, fun y' some' => ?_⟩
    by_cases h : clean ∧ ∃ a, check ts = Game.pure (some a)
    · rw [dite_eq_left_of_eq_true (eq_true h)] at some'
      obtain rfl := Option.some.inj some'
      exact ⟨h.1, h.2.choose_spec, rfl⟩
    · rw [dite_eq_right_of_eq_false (eq_false h)] at some'
      cases some'
  | draw C bad next ih =>
    intro rel w key ts cs clean steps p y followed
    match p with
    | none => exact absurd followed (by simp [real, follow])
    | some ⟨c, q⟩ =>
      simp only [real, follow] at followed
      split_ifs at followed
      obtain ⟨e, result, explains⟩ := ih c (rel c) (w c) key ts cs (clean ∧ c ∉ bad ts) _ q y
        followed
      exact ⟨e, result, fun y' some' =>
        ⟨(explains y' some').1.1, (explains y' some').1.2, (explains y' some').2⟩⟩
  | send M X Com clear commit next ih =>
    intro rel w key ts cs clean steps p y followed
    match p with
    | none => exact absurd followed (by simp [real, follow])
    | some ⟨m, q⟩ =>
      simp only [real, follow] at followed
      by_cases consistent : clear ts (w.1 m) = m.1 ∧ rel.1 key m.2 (w.1 m)
      · obtain ⟨e, result, explains⟩ := ih m.1 (rel.2 m.1) (w.2 m.1) key (ts, w.1 m) (cs, m.2)
          clean _ q y followed
        exact ⟨e, (Emb.ite_result_pos _ _ _ q consistent).trans result, fun y' some' =>
          ⟨(explains y' some').1, consistent.1, consistent.2, (explains y' some').2⟩⟩
      · exact ⟨none, (Emb.ite_result_neg _ _ _ q consistent).trans
          (Emb.plain_result _ _ _ q y followed), fun _ some' => nomatch some'⟩

end CommitProtocol

namespace Game.Restorer

variable {T F α β : Type} {g : Game β}

theorem names_of_forall {Q : Pos g → Prop} (all : ∀ p, Q p) :
    ∀ X : Restorer T F g α, X.Names Q
  | .query _ k => .query fun u => names_of_forall all (k u)
  | .restore p next => .restore (all p) fun c => names_of_forall all (next c)
  | .name p a => .name a (all p)

end Game.Restorer

section Bound

variable {T F α Sol : Type} {Ω : Type} [Fintype Ω]

theorem share_le_of_prob [Nonempty Ω] {γ : Type} (ans : Ω → T → F) (I : Interaction T F γ)
    {E : Ω → List (T × F) → γ → Prop} {c : ℝ} (each : ∀ ω, prob (ans ω) I (E ω) ≤ c) :
    share ans I E ≤ c := by
  have card : (0 : ℝ) < Fintype.card Ω := by exact_mod_cast Fintype.card_pos
  rw [share, div_le_iff₀ card]
  calc ∑ ω, prob (ans ω) I (E ω) ≤ ∑ _ω : Ω, c := Finset.sum_le_sum fun ω _ => each ω
    _ = c * Fintype.card Ω := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm]

variable {V A : Type} {S : Committed Key V A}

open Committed

/-- **An accepted path that the tables read do not explain has probability at most the
restorations times the draws' density.** For an opening argument that accepts only what the
tables `w` explain (`CommitProtocol.Reads`), an ideal game whose draws have density at most
`ε`, and any prover of the committed game with at most `n` restorations, at every oracle. -/
theorem Committed.prob_unexplained_le (rel : S.protocol.Relaxation) (w : S.protocol.Tables)
    (k : Key) (reads : S.protocol.Reads rel w k () ()) {ε : ℝ} (nonneg : 0 ≤ ε)
    (density : ∀ x m, (S.idealAt x m).DensityLe ε) (O : T → F) {n : ℕ}
    (X : Restorer T F (S.real k) α) (atMost : X.AtMost n) :
    prob O (X.replay [] [])
        (fun _ r => S.Accepted k r ∧ ¬ ∃ y, S.Explained rel k r w y) ≤ n * ε := by
  let Q : (V × Bool) × Option (V × A) → Prop := fun r => r.1.2 = true → r.2.isSome = true
  let e : Emb (S.real k) (S.protocol.checked rel w k () () True) :=
    S.protocol.audit rel w k () () True
  have first := Emb.prob_replay_le e O X
    (Restorer.names_of_forall (S.protocol.audit_live rel w k () () True) X)
    (fun r => S.Accepted k r ∧ ¬ ∃ y, S.Explained rel k r w y)
    (fun y => ¬ ∀ r, y.2 = some r → Q r)
    (by
      rintro acc p a ⟨⟨v, accepted⟩, unexplained⟩ -
      obtain ⟨x, result, explains⟩ :=
        S.protocol.audit_result rel w k () () True acc p (v, true) accepted
      refine ⟨⟨_, accepted⟩, fun all => ?_⟩
      have some' := all _ result rfl
      cases x with
      | none => cases some'
      | some y => exact unexplained ⟨y, (explains y rfl).2⟩)
  refine first.trans ?_
  have bounded : ((X.memo []).along e).AtMost n := (Restorer.atMost_memo atMost []).along e
  rw [← Restorer.erase_padTo _ n]
  exact (Restorer.plays O (Restorer.rounds_padTo bounded) []).prob_not_le
    (fun r => ∀ a, r = some a → Q a) _
    (restore_avoids _ Q (S.protocol.checked_avoids rel w k () () True trivial reads) n []
      (by simp [Keeps]))
    (restore_cost _ ε (S.protocol.checked_densityLe nonneg rel w k () () True
      fun m => density (S.clear m) m) nonneg n [])

end Bound

section Family

variable {T F α Sol : Type} {Ω : Type} [Fintype Ω] [Nonempty Ω] {V A : List UInt8 → Type}

/-- **The strategy that returns the tables read**: for each seed, the tables `w seed`. It
reads no run and reruns nothing. -/
def PathExtractor.reader (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (α Sol : Type) (w : ∀ seed, (S seed).protocol.Tables) : PathExtractor S key α Sol :=
  fun seed _ => .out (some (.inl (w seed)))

/-- **The opening assumption, proved, for an opening argument that accepts only what the
tables read explain.** If at each seed the argument has `CommitProtocol.Reads` for the
tables `w seed`, then `two_checkpoint_opening_assumption` holds at the errors `εopen = 0` and
`δsetup = 0`, at the kernel term 0, at any `tree`, any codes and any predicate of a solution,
for the strategy that returns `w seed`. The strategy reruns nothing and returns no solution.
An accepted path that `w seed` does not explain has a coin in a bad set of the ideal game on
those tables, which has probability at most `n` times the sum of the stage densities. The
shape premise of the assumption is not used. -/
theorem two_checkpoint_opening_of_reads (S : ∀ seed, Committed Key (V seed) (A seed))
    (key : List UInt8 → Key) (ans : Ω → T → F) (rel : ∀ seed, (S seed).protocol.Relaxation)
    (w : ∀ seed, (S seed).protocol.Tables)
    (reads : ∀ seed, (S seed).protocol.Reads (rel seed) (w seed) (key seed) () ())
    (Solves : Key → Sol → Prop) (tree : ℕ)
    (codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α) :
    two_checkpoint_opening_assumption S key ans rel Solves tree 0 0 codes (fun _ _ => 0)
      (PathExtractor.reader S key α Sol w) := by
  intro es nonneg _ costs tape n prover atMost
  have sum_nonneg := List.sum_nonneg nonneg
  refine ⟨(seedMean_eq fun _ _ => shareMean_experiment_out ans _ _).le.trans (by positivity),
    ?_, fun _ _ => (seedMean_eq fun _ _ => share_eq_zero ans _ fun ω =>
      prob_zero_of_all (ans ω) _ ((all_experiment_out _ _).mono fun _ h ⟨s, out, _⟩ => by
        rw [h] at out
        cases out)).le⟩
  refine (seedMean_mono (f' := fun _ _ => n * es.sum) fun z r => ?_).trans
    ((seedMean_const tape _).le.trans (by nlinarith))
  refine share_le_of_prob ans _ fun ω => ?_
  refine (prob_le_of_all (ans ω) _ ((all_experiment_out _ _).mono fun y out fails => ?_)).trans
    ((prob_seq_fst (ans ω) (fun r => (S (List.ofFn z)).Accepted (key (List.ofFn z)) r ∧
        ¬ ∃ y, (S (List.ofFn z)).Explained (rel (List.ofFn z)) (key (List.ofFn z)) r
          (w (List.ofFn z)) y) _ _).le.trans
      (Committed.prob_unexplained_le (rel (List.ofFn z)) (w (List.ofFn z)) (key (List.ofFn z))
        (reads (List.ofFn z)) sum_nonneg
        (fun x m => (costs (List.ofFn z) x m).densityLe fun e mem =>
          List.single_le_sum nonneg e mem)
        (ans ω) (prover (List.ofFn z) r) (atMost z r)))
  exact ⟨fails.1, fails.2.1 (w (List.ofFn z)) (congrArg Prod.fst out)⟩

end Family

end ProtogaLattice.Compression
