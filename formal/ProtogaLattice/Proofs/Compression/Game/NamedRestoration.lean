import ProtogaLattice.Proofs.Compression.Game.OracleExperiment
import ProtogaLattice.Proofs.Compression.Game.RestorationDrawBudget

/-!
# A state-restoration prover with its positions as data

`Interaction.Plays` and `Interaction.Restores` say that an experiment is a run of the
state-restoration experiment of a game. Both are propositions: the positions that the prover
names exist, and no function of the experiment returns them. A transformation of the prover
that acts at the positions, such as asking a query before a position is named, needs them as
data.

A `Restorer` is the prover of `restore` with an oracle: it asks a query, or names a position
for one restoration, or names the final path. It is every strategy of `restore` with queries
between the moves, and nothing else: a restoration at a position draws the coins of the node
there (`Game.Drawn`), which is no coin where the node is not a draw.

* `Game.Drawn`, `Game.Drawn.log`, `Game.Drawn.into`: the coins of one restoration at a node, the
  draw it answers, and the experiment's step.
* `Restorer`, `Restorer.erase`: **the prover with its positions**, and the experiment it is.
  The result of the experiment is the prover's output with the game's result on the final
  path.
* `Restorer.Rounds`, `Restorer.Asks`, `Restorer.asks_erase`: the restorations and the
  queries.
* `Restorer.AtMost`, `Restorer.padTo`, `Restorer.erase_padTo`, `Restorer.AtMost.exists_rounds`:
  **a prover with at most `n` restorations is one with exactly `n`**: idle restorations at a
  position whose node is a result draw no coin and ask no query. `Restorer.atMost_not_rounds`
  is a prover with at most one restoration and no exact number.
* `Restorer.LegalOn`, `Restorer.restores`, `Restorer.plays`: **the experiment is a run** of
  `restore`, and a run with legal positions when each named position is legal at the queries
  asked before it.
* `Interaction.Plays.exists_restorer`: **every run of `restore` on one oracle is a
  `Restorer`'s**, with the same probability of every event of the queries, the output and the
  game's result.
* `Game.map`, `Pos.map`, `Pos.node_map`, `map_bind`: a game with its results relabelled, and
  its positions.
* `Game.Free`, `walk_map`: **a counted path stays counted** in the relabelled game, when each
  answered draw has its relabelled draw answered.
* `Pos.mapTo`, `Drawn.back`, `walk_mapTo`, `Drawn.log_back`, `prob_into_back`: the same along
  an equation of games.
* `Game.Opens`, `opens_bind`, `free_bind`: a node's first moves, for telling nodes apart.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset ProtogaLattice.RoK

variable {T F α β γ : Type}

/-- **The coins of one restoration at a node**: the node's draw, and no coin at a node that is
not a draw. -/
def Drawn : Game β → Type
  | draw C _ _ => C
  | pure _ => Unit
  | recv _ _ => Unit

/-- The draws answered after one restoration at the node `n` with the coins `c`: `answer`'s
log. -/
def Drawn.log : (n : Game β) → n.Drawn → Log β → Log β
  | n@(draw _ _ next), c, log => (n, next c) :: log
  | pure _, _, log => log
  | recv _ _, _, log => log

/-- One restoration at the node `n` in an experiment: a draw of the node's coins, and no move
at a node that is not a draw. -/
def Drawn.into : (n : Game β) → (n.Drawn → Interaction T F γ) → Interaction T F γ
  | draw C _ _, k => .draw C k
  | pure _, k => k ()
  | recv _ _, k => k ()

theorem Drawn.queryBound_into (n : Game β) {k : n.Drawn → Interaction T F γ} {m : ℕ}
    (each : ∀ c, (k c).QueryBound m) : (Drawn.into n k).QueryBound m := by
  cases n with
  | pure b => exact each ()
  | draw C bad next => exact .draw each
  | recv M next => exact each ()

theorem Drawn.prob_into_le (O : T → F) (n : Game β) {k k' : n.Drawn → Interaction T F γ}
    {E E' : List (T × F) → γ → Prop}
    (each : ∀ c, Interaction.prob O (k c) E ≤ Interaction.prob O (k' c) E') :
    Interaction.prob O (Drawn.into n k) E ≤ Interaction.prob O (Drawn.into n k') E' := by
  cases n with
  | pure b => exact each ()
  | draw C bad next => exact Finset.expect_le_expect fun c _ => each c
  | recv M next => exact each ()

/-- **A state-restoration prover with an oracle, with its positions as data.** It asks the
oracle a query and reads the answer, or names a position for one restoration and reads the
coins drawn there, or names the final path with an output. -/
inductive Restorer (T F : Type) {β : Type} (g : Game β) (α : Type) : Type where
  | query (t : T) (k : F → Restorer T F g α) : Restorer T F g α
  | restore (p : Pos g) (next : (Pos.node g p).Drawn → Restorer T F g α) : Restorer T F g α
  | name (p : Pos g) (a : α) : Restorer T F g α

namespace Restorer

variable {g : Game β}

/-- **The experiment of a prover with positions**, from the draws `log` answered so far. Its
result is the prover's output with the game's result on the final path (`walk`). -/
noncomputable def erase : Restorer T F g α → Log β → Interaction T F (α × Option β)
  | .query t k, log => .query t fun u => (k u).erase log
  | .restore p next, log =>
      Drawn.into (Pos.node g p) fun c => (next c).erase (Drawn.log (Pos.node g p) c log)
  | .name p a, log => .done (a, walk log g p)

/-- Every path has exactly `n` restorations. -/
inductive Rounds : Restorer T F g α → ℕ → Prop
  | query {t : T} {k : F → Restorer T F g α} {n : ℕ} (h : ∀ u, Rounds (k u) n) :
      Rounds (.query t k) n
  | restore {p : Pos g} {next : (Pos.node g p).Drawn → Restorer T F g α} {n : ℕ}
      (h : ∀ c, Rounds (next c) n) : Rounds (.restore p next) (n + 1)
  | name (p : Pos g) (a : α) : Rounds (.name p a) 0

/-- Every path asks at most `n` queries. -/
inductive Asks : Restorer T F g α → ℕ → Prop
  | query {t : T} {k : F → Restorer T F g α} {n : ℕ} (h : ∀ u, Asks (k u) n) :
      Asks (.query t k) (n + 1)
  | restore {p : Pos g} {next : (Pos.node g p).Drawn → Restorer T F g α} {n : ℕ}
      (h : ∀ c, Asks (next c) n) : Asks (.restore p next) n
  | name (p : Pos g) (a : α) (n : ℕ) : Asks (.name p a) n

theorem Asks.mono {X : Restorer T F g α} {n m : ℕ} (asks : X.Asks n) (le : n ≤ m) :
    X.Asks m := by
  induction asks generalizing m with
  | query h ih =>
      obtain ⟨m, rfl⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by omega⟩
      exact .query fun u => ih u (by omega)
  | restore h ih => exact .restore fun c => ih c le
  | name p a n => exact .name p a m

/-- The experiment asks no more queries than the prover. -/
theorem asks_erase {X : Restorer T F g α} {n : ℕ} (asks : X.Asks n) (log : Log β) :
    (X.erase log).QueryBound n := by
  induction asks generalizing log with
  | query h ih => exact .query fun u => ih u log
  | restore h ih => exact Drawn.queryBound_into _ fun c => ih c _
  | name p a n => exact .done _ n

/-- **Each named position is legal at the queries asked before it**, on the oracle `O` and
after the queries `pre`. -/
def LegalOn (O : T → F) (Legal : List (T × F) → Pos g → Prop) :
    Restorer T F g α → List (T × F) → Prop
  | .query t k, pre => (k (O t)).LegalOn O Legal (pre ++ [(t, O t)])
  | .restore p next, pre => Legal pre p ∧ ∀ c, (next c).LegalOn O Legal pre
  | .name p _, pre => Legal pre p

theorem restores_into {O : T → F} {res : γ → Option β} {Legal : List (T × F) → Pos g → Prop}
    {pre : List (T × F)} {m : ℕ} {log : Log β} (p : Pos g) (legal : Legal pre p) (n : Game β)
    (hn : Pos.node g p = n) (k : n.Drawn → Interaction T F γ)
    (each : ∀ c, Interaction.Restores O res g Legal pre m (Drawn.log n c log) (k c)) :
    Interaction.Restores O res g Legal pre (m + 1) log (Drawn.into n k) := by
  cases n with
  | pure b => exact .idle p legal (fun k' => by rw [hn]; rfl) (each ())
  | draw C bad next => exact .draw p legal hn each
  | recv M next => exact .idle p legal (fun k' => by rw [hn]; rfl) (each ())

/-- **The experiment of a prover whose named positions are legal is a run with legal
positions** of the state-restoration experiment, on the oracle `O`. -/
theorem restores {O : T → F} {Legal : List (T × F) → Pos g → Prop} {X : Restorer T F g α}
    {n : ℕ} (rounds : X.Rounds n) :
    ∀ (pre : List (T × F)) (log : Log β), X.LegalOn O Legal pre →
      Interaction.Restores O Prod.snd g Legal pre n log (X.erase log) := by
  induction rounds with
  | query h ih => exact fun pre log legal => .query (ih (O _) _ log legal)
  | @restore p next n h ih =>
      exact fun pre log legal => restores_into p legal.1 _ rfl _ fun c => ih c pre _ (legal.2 c)
  | name p a => exact fun pre log legal => .name p legal rfl

theorem legalOn_true (O : T → F) (X : Restorer T F g α) (pre : List (T × F)) :
    X.LegalOn O (fun _ _ => True) pre := by
  induction X generalizing pre with
  | query t k ih => exact ih (O t) _
  | restore p next ih => exact ⟨trivial, fun c => ih c pre⟩
  | name p a => trivial

/-- **The experiment of a prover with positions is a run of the state-restoration
experiment**, on every oracle. -/
theorem plays_into (O : T → F) {res : γ → Option β} {m : ℕ} {log : Log β} (p : Pos g)
    (n : Game β) (hn : Pos.node g p = n) (k : n.Drawn → Interaction T F γ)
    (each : ∀ c, Interaction.Plays O res (k c) (Game.restore g m (Drawn.log n c log))) :
    Interaction.Plays O res (Drawn.into n k) (Game.restore g (m + 1) log) := by
  refine Interaction.Plays.send
    (after := fun p => answer (fun log' => Game.restore g m log') log (Pos.node g p)) p ?_
  show Interaction.Plays O res _ (answer (fun log' => Game.restore g m log') log (Pos.node g p))
  rw [hn]
  cases n with
  | pure b => exact each ()
  | draw C bad next => exact .draw each
  | recv M next => exact each ()

theorem plays (O : T → F) {X : Restorer T F g α} {n : ℕ} (rounds : X.Rounds n) (log : Log β) :
    Interaction.Plays O Prod.snd (X.erase log) (Game.restore g n log) := by
  induction rounds generalizing log with
  | query h ih => exact .query (ih (O _) log)
  | @restore p next n h ih => exact plays_into O p _ rfl _ fun c => ih c _
  | name p a =>
      exact Interaction.Plays.send (after := fun p => Game.pure (walk log g p)) p
        (.done (a, walk log g p))

/-- A restoration at a position whose node is `n`. -/
def restoreAs (p : Pos g) (n : Game β) (hn : Pos.node g p = n)
    (next : n.Drawn → Restorer T F g α) : Restorer T F g α :=
  .restore p fun c => next (hn ▸ c)

theorem erase_restoreAs (p : Pos g) (n : Game β) (hn : Pos.node g p = n)
    (next : n.Drawn → Restorer T F g α) (log : Log β) :
    (restoreAs p n hn next).erase log =
      Drawn.into n fun c => (next c).erase (Drawn.log n c log) := by
  subst hn
  rfl

theorem rounds_restoreAs (p : Pos g) (n : Game β) (hn : Pos.node g p = n)
    {next : n.Drawn → Restorer T F g α} {m : ℕ} (each : ∀ c, (next c).Rounds m) :
    (restoreAs p n hn next).Rounds (m + 1) :=
  .restore fun _ => each _

theorem asks_restoreAs (p : Pos g) (n : Game β) (hn : Pos.node g p = n)
    {next : n.Drawn → Restorer T F g α} {m : ℕ} (each : ∀ c, (next c).Asks m) :
    (restoreAs p n hn next).Asks m :=
  .restore fun _ => each _

/-- The prover that asks the queries `ts` in order and continues from the queries asked,
with their answers. -/
def ask : List T → List (T × F) → (List (T × F) → Restorer T F g α) → Restorer T F g α
  | [], pre, k => k pre
  | t :: ts, pre, k => .query t fun u => ask ts (pre ++ [(t, u)]) k

theorem rounds_ask (ts : List T) {k : List (T × F) → Restorer T F g α} {n : ℕ}
    (each : ∀ pre, (k pre).Rounds n) (pre : List (T × F)) : (ask ts pre k).Rounds n := by
  induction ts generalizing pre with
  | nil => exact each pre
  | cons t ts ih => exact .query fun u => ih _

theorem asks_ask (ts : List T) {k : List (T × F) → Restorer T F g α} {n : ℕ}
    (each : ∀ pre, (k pre).Asks n) (pre : List (T × F)) :
    (ask ts pre k).Asks (n + ts.length) := by
  induction ts generalizing pre with
  | nil => exact each pre
  | cons t ts ih => exact .query fun u => ih _

theorem legalOn_ask (O : T → F) (Legal : List (T × F) → Pos g → Prop) (ts : List T)
    {k : List (T × F) → Restorer T F g α} (pre : List (T × F))
    (legal : (k (pre ++ ts.map fun t => (t, O t))).LegalOn O Legal
      (pre ++ ts.map fun t => (t, O t))) : (ask ts pre k).LegalOn O Legal pre := by
  induction ts generalizing pre with
  | nil => simpa [ask] using legal
  | cons t ts ih => exact ih _ (by simpa using legal)

theorem prob_erase_ask (O : T → F) (ts : List T) (k : List (T × F) → Restorer T F g α)
    (pre : List (T × F)) (log : Log β) (E : α × Option β → Prop) :
    Interaction.prob O ((ask ts pre k).erase log) (fun _ y => E y) =
      Interaction.prob O ((k (pre ++ ts.map fun t => (t, O t))).erase log) fun _ y => E y := by
  induction ts generalizing pre with
  | nil => simp [ask]
  | cons t ts ih =>
      have step := ih (pre ++ [(t, O t)])
      simp only [List.append_assoc, List.singleton_append] at step
      exact step

theorem prob_done_le (O : T → F) {δ δ' : Type} {y : δ} {y' : δ'}
    {E : List (T × F) → δ → Prop} {E' : List (T × F) → δ' → Prop} (imp : E [] y → E' [] y') :
    Interaction.prob O (.done y) E ≤ Interaction.prob O (.done y') E' := by
  classical
  simp only [Interaction.prob]
  by_cases h : E [] y
  · rw [ite_eq_left_of_eq_true _ _ (eq_true h), ite_eq_left_of_eq_true _ _ (eq_true (imp h))]
  · rw [ite_eq_right_of_eq_false _ _ (eq_false h)]
    split_ifs <;> norm_num

end Restorer

/-- What a run of `restore` has left to play, at the points of a run where a prover with
positions is read off: `rounds` restorations from the draws `log`, or the draw of a
restoration that was named with `rounds - 1` after it, or the result of a named path. -/
inductive Pending (g : Game β) : Game (Option β) → ℕ → Log β → Prop
  | restore (n : ℕ) (log : Log β) : Pending g (restore g n log) n log
  | draw (n : ℕ) (log : Log β) (p : Pos g) {C : Type} [Fintype C] [Nonempty C] {bad : Finset C}
      {next : C → Game β} (node : Pos.node g p = .draw C bad next) :
      Pending g (.draw C bad fun c => restore g n ((Game.draw C bad next, next c) :: log))
        (n + 1) log
  | named (log : Log β) (p : Pos g) : Pending g (.pure (walk log g p)) 0 log

/-- **Every run of `restore` on one oracle is the experiment of a prover with positions.**
For an experiment `I` that on the oracle `O` is a run of the state-restoration experiment of
`g` with `n` restorations, some prover with positions has `n` restorations, asks no more
queries than `I`, and its experiment has every event of the queries, the output and the
game's result with the probability that `I` has it. The prover is read off the run on `O`: it
ignores the answers that `O` does not give. -/
theorem Interaction.Plays.exists_restorer {O : T → F} {res : α → Option β} {g : Game β}
    {I : Interaction T F α} {G : Game (Option β)} (plays : Interaction.Plays O res I G) :
    ∀ (n : ℕ) (log : Log β), Pending g G n log →
      ∃ X : Restorer T F g α, X.Rounds n ∧ (∀ m, I.QueryBound m → X.Asks m) ∧
        ∀ E : List (T × F) → α → Option β → Prop,
          Interaction.prob O I (fun tr a => E tr a (res a)) =
            Interaction.prob O (X.erase log) fun tr y => E tr y.1 y.2 := by
  induction plays with
  | done a =>
      intro n log pending
      generalize hG : Game.pure (res a) = G at pending
      cases pending with
      | restore n log => cases n <;> simp [restore] at hG
      | draw n log p node => cases hG
      | named log p =>
          have result : res a = walk log g p := by simpa using hG
          refine ⟨.name p a, .name p a, fun m _ => .name p a m, fun E => ?_⟩
          simp only [Restorer.erase, Interaction.prob]
          generalize walk log g p = w at result ⊢
          subst result
          rfl
  | @draw C _ _ bad next after h ih =>
      intro n log pending
      generalize hG : Game.draw C bad after = G at pending
      cases pending with
      | restore n log => cases n <;> simp [restore] at hG
      | named log p => cases hG
      | @draw n log p C' _ _ bad' next' node =>
          cases hG
          choose X rounds asks same using fun c => ih c n _ (.restore n _)
          let after : (Game.draw C bad next').Drawn → Restorer T F g α := X
          refine ⟨Restorer.restoreAs p _ node after, Restorer.rounds_restoreAs p _ node rounds,
            fun m bound => ?_, fun E => ?_⟩
          · cases bound with
            | draw each => exact Restorer.asks_restoreAs p _ node fun c => asks c m (each c)
          · rw [Restorer.erase_restoreAs]
            exact Finset.expect_congr rfl fun c _ => same c E
  | @query t k G h ih =>
      intro n log pending
      obtain ⟨X, rounds, asks, same⟩ := ih n log pending
      refine ⟨.query t fun _ => X, .query fun _ => rounds, fun m bound => ?_, fun E => ?_⟩
      · cases bound with
        | query each => exact .query fun _ => asks _ (each (O t))
      · exact same fun tr a r => E ((t, O t) :: tr) a r
  | @send M _ I after m h ih =>
      intro n log pending
      generalize hG : Game.recv M after = G at pending
      cases pending with
      | draw n log p node => cases hG
      | named log p => cases hG
      | restore n log =>
          cases n with
          | zero =>
              simp only [restore] at hG
              cases hG
              exact ih 0 log (.named log m)
          | succ n =>
              simp only [restore] at hG
              cases hG
              cases node : Pos.node g m with
              | draw C bad next =>
                  refine ih (n + 1) log ?_
                  show Pending g (answer (fun log' => restore g n log') log (Pos.node g m)) _ _
                  rw [node]
                  exact .draw n log m node
              | pure b =>
                  obtain ⟨X, rounds, asks, same⟩ := ih n log (by
                    show Pending g (answer (fun log' => restore g n log') log (Pos.node g m)) _ _
                    rw [node]
                    exact .restore n log)
                  exact ⟨Restorer.restoreAs m _ node fun _ => X,
                    Restorer.rounds_restoreAs m _ node fun _ => rounds,
                    fun k bound => Restorer.asks_restoreAs m _ node fun _ => asks k bound,
                    fun E => by rw [Restorer.erase_restoreAs]; exact same E⟩
              | recv M' next =>
                  obtain ⟨X, rounds, asks, same⟩ := ih n log (by
                    show Pending g (answer (fun log' => restore g n log') log (Pos.node g m)) _ _
                    rw [node]
                    exact .restore n log)
                  exact ⟨Restorer.restoreAs m _ node fun _ => X,
                    Restorer.rounds_restoreAs m _ node fun _ => rounds,
                    fun k bound => Restorer.asks_restoreAs m _ node fun _ => asks k bound,
                    fun E => by rw [Restorer.erase_restoreAs]; exact same E⟩

/-! ## A game with its results relabelled -/

/-- The game with each result `a` replaced by `h a`. -/
def map (h : α → β) : Game α → Game β
  | pure a => pure (h a)
  | draw C bad next => draw C bad fun c => map h (next c)
  | recv M next => recv M fun m => map h (next m)

theorem map_bind (h : β → γ) (g : Game α) (k : α → Game β) :
    (bind g k).map h = bind g fun a => (k a).map h := by
  induction g with
  | pure a => rfl
  | draw C bad next ih => exact congrArg (draw C bad) (funext ih)
  | recv M next ih => exact congrArg (recv M) (funext ih)

theorem map_congr_of_ends {h h' : α → β} {P : α → Prop} {g : Game α} (ends : g.Ends P)
    (same : ∀ a, P a → h a = h' a) : g.map h = g.map h' := by
  induction g with
  | pure a => exact congrArg pure (same a ends)
  | draw C bad next ih => exact congrArg (draw C bad) (funext fun c => ih c (ends c))
  | recv M next ih => exact congrArg (recv M) (funext fun m => ih m (ends m))

/-- A position of the game, in the game with its results relabelled. -/
def Pos.map (h : α → β) : (g : Game α) → Pos g → Pos (g.map h)
  | pure _, u => u
  | draw _ _ _, none => none
  | draw _ _ next, some ⟨c, p⟩ => some ⟨c, Pos.map h (next c) p⟩
  | recv _ _, none => none
  | recv _ next, some ⟨m, p⟩ => some ⟨m, Pos.map h (next m) p⟩

theorem Pos.node_map (h : α → β) :
    ∀ (g : Game α) (p : Pos g), Pos.node (g.map h) (Pos.map h g p) = (Pos.node g p).map h
  | pure _, _ => rfl
  | draw _ _ _, none => rfl
  | draw _ _ next, some ⟨c, p⟩ => Pos.node_map h (next c) p
  | recv _ _, none => rfl
  | recv _ next, some ⟨m, p⟩ => Pos.node_map h (next m) p

theorem Ends.node {P : α → Prop} {g : Game α} (ends : g.Ends P) (p : Pos g) :
    (Pos.node g p).Ends P := by
  induction g with
  | pure a => exact ends
  | draw C bad next ih =>
      match p with
      | none => exact ends
      | some ⟨c, p⟩ => exact ih c (ends c) p
  | recv M next ih =>
      match p with
      | none => exact ends
      | some ⟨m, p⟩ => exact ih m (ends m) p

/-- No draw of the game is `Special`. -/
def Free (Special : Game α → Prop) : Game α → Prop
  | pure _ => True
  | n@(draw _ _ next) => ¬ Special n ∧ ∀ c, Free Special (next c)
  | recv _ next => ∀ m, Free Special (next m)

theorem Free.mono {Special Special' : Game α → Prop} {g : Game α} (free : g.Free Special)
    (imp : ∀ n, Special' n → Special n) : g.Free Special' := by
  induction g with
  | pure a => trivial
  | draw C bad next ih => exact ⟨fun special => free.1 (imp _ special), fun c => ih c (free.2 c)⟩
  | recv M next ih => exact fun m => ih m (free m)

theorem Free.node {Special : Game α → Prop} {g : Game α} (free : g.Free Special) (p : Pos g) :
    (Pos.node g p).Free Special := by
  induction g with
  | pure a => exact free
  | draw C bad next ih =>
      match p with
      | none => exact free
      | some ⟨c, p⟩ => exact ih c (free.2 c) p
  | recv M next ih =>
      match p with
      | none => exact free
      | some ⟨m, p⟩ => exact ih m (free m) p

/-- **A counted path stays counted in the relabelled game.** Let each answered draw of `log`
be `Special`, or have its relabelling by some `h'` answered in `log'`, where `h'` is `h` once
some end below the draw has `Target`. Then a path of a game with no `Special` draw that `log`
counts, and that ends in a result with `Target`, is counted by `log'` in the game relabelled
by `h`, and ends in the relabelled result. -/
theorem walk_map {h : α → β} {log : Log α} {log' : Log β} {Special : Game α → Prop}
    {Target : α → Prop}
    (keep : ∀ e ∈ log, Special e.1 ∨ ∃ (P : α → Prop) (h' : α → β), e.1.Ends P ∧
      (∀ a, P a → Target a → h' = h) ∧ (e.1.map h', e.2.map h') ∈ log') :
    ∀ (g : Game α), g.Free Special → ∀ (p : Pos g) (a : α), Target a →
      walk log g p = some a → walk log' (g.map h) (Pos.map h g p) = some (h a) := by
  classical
  intro g
  induction g with
  | pure b =>
      intro free p a target equal
      simp only [walk, Option.some.injEq] at equal
      subst equal
      rfl
  | draw C bad next ih =>
      intro free p a target equal
      match p with
      | none => simp [walk] at equal
      | some ⟨c, p⟩ =>
          simp only [walk] at equal
          split_ifs at equal with logged
          rcases keep _ logged with special | ⟨P, h', ends, same, member⟩
          · exact absurd special free.1
          · obtain rfl := same a (walk_ends (next c) p a (ends c) equal) target
            show (if (Game.draw C bad fun c => (next c).map h', (next c).map h') ∈ log' then
              walk log' ((next c).map h') (Pos.map h' (next c) p) else none) = _
            have member' : (Game.draw C bad fun c => (next c).map h', (next c).map h') ∈ log' :=
              member
            rw [ite_eq_left_of_eq_true _ _ (eq_true member')]
            exact ih c (free.2 c) p a target equal
  | recv M next ih =>
      intro free p a target equal
      match p with
      | none => simp [walk] at equal
      | some ⟨m, p⟩ => exact ih m (free m) p a target equal

/-- The coins of a restoration at a position of the relabelled game are those at the position
of the game. -/
def Drawn.unmap (h : α → β) :
    (g : Game α) → (p : Pos g) → (Pos.node (g.map h) (Pos.map h g p)).Drawn → (Pos.node g p).Drawn
  | pure _, _, c => c
  | draw _ _ _, none, c => c
  | draw _ _ next, some ⟨c₀, p⟩, c => Drawn.unmap h (next c₀) p c
  | recv _ _, none, c => c
  | recv _ next, some ⟨m, p⟩, c => Drawn.unmap h (next m) p c

/-- **One restoration answers corresponding draws in the game and in the relabelled game**:
none in either, or a draw of the node and its relabelling. -/
theorem Drawn.log_unmap (h : α → β) (log : Log α) (log' : Log β) :
    ∀ (g : Game α) (p : Pos g) (c : (Pos.node (g.map h) (Pos.map h g p)).Drawn),
      (Drawn.log (Pos.node g p) (Drawn.unmap h g p c) log = log ∧
        Drawn.log (Pos.node (g.map h) (Pos.map h g p)) c log' = log') ∨
      ∃ child : Game α,
        Drawn.log (Pos.node g p) (Drawn.unmap h g p c) log = (Pos.node g p, child) :: log ∧
        Drawn.log (Pos.node (g.map h) (Pos.map h g p)) c log' =
          ((Pos.node g p).map h, child.map h) :: log' ∧ ∃ (C : Type) (_ : Fintype C)
            (_ : Nonempty C) (bad : Finset C) (next : C → Game α),
            Pos.node g p = Game.draw C bad next
  | pure _, _, _ => Or.inl ⟨rfl, rfl⟩
  | draw C bad next, none, c => Or.inr ⟨next c, rfl, rfl, C, _, _, bad, next, rfl⟩
  | draw _ _ next, some ⟨c₀, p⟩, c => Drawn.log_unmap h log log' (next c₀) p c
  | recv _ _, none, _ => Or.inl ⟨rfl, rfl⟩
  | recv _ next, some ⟨m, p⟩, c => Drawn.log_unmap h log log' (next m) p c

theorem Drawn.prob_into_unmap (O : T → F) (h : α → β) {δ δ' : Type}
    {E : List (T × F) → δ → Prop} {E' : List (T × F) → δ' → Prop} :
    ∀ (g : Game α) (p : Pos g) (A : (Pos.node g p).Drawn → Interaction T F δ)
      (B : (Pos.node (g.map h) (Pos.map h g p)).Drawn → Interaction T F δ'),
      (∀ c, Interaction.prob O (A (Drawn.unmap h g p c)) E ≤ Interaction.prob O (B c) E') →
      Interaction.prob O (Drawn.into (Pos.node g p) A) E ≤
        Interaction.prob O (Drawn.into (Pos.node (g.map h) (Pos.map h g p)) B) E'
  | pure _, _, _, _, each => each ()
  | draw _ _ _, none, _, _, each => Finset.expect_le_expect fun c _ => each c
  | draw _ _ next, some ⟨c₀, p⟩, A, B, each => Drawn.prob_into_unmap O h (next c₀) p A B each
  | recv _ _, none, _, _, each => each ()
  | recv _ next, some ⟨m, p⟩, A, B, each => Drawn.prob_into_unmap O h (next m) p A B each

section Along

variable {g : Game α} {g' : Game β} {h : α → β}

/-- A position of a game, in a game that is the first with its results relabelled. -/
def Pos.mapTo (e : g' = g.map h) (p : Pos g) : Pos g' :=
  e ▸ Pos.map h g p

/-- The coins of a restoration at `Pos.mapTo e p` are those at `p`. -/
def Drawn.back (e : g' = g.map h) (p : Pos g) :
    (Pos.node g' (Pos.mapTo e p)).Drawn → (Pos.node g p).Drawn := by
  subst e
  exact Drawn.unmap h g p

theorem walk_mapTo (e : g' = g.map h) (log' : Log β) (p : Pos g) :
    walk log' g' (Pos.mapTo e p) = walk log' (g.map h) (Pos.map h g p) := by
  subst e
  rfl

theorem Pos.node_mapTo (e : g' = g.map h) (p : Pos g) :
    Pos.node g' (Pos.mapTo e p) = (Pos.node g p).map h := by
  subst e
  exact Pos.node_map h g p

theorem Drawn.log_back (e : g' = g.map h) (log : Log α) (log' : Log β) (p : Pos g)
    (c : (Pos.node g' (Pos.mapTo e p)).Drawn) :
    (Drawn.log (Pos.node g p) (Drawn.back e p c) log = log ∧
        Drawn.log (Pos.node g' (Pos.mapTo e p)) c log' = log') ∨
      ∃ child : Game α,
        Drawn.log (Pos.node g p) (Drawn.back e p c) log = (Pos.node g p, child) :: log ∧
        Drawn.log (Pos.node g' (Pos.mapTo e p)) c log' =
          ((Pos.node g p).map h, child.map h) :: log' ∧ ∃ (C : Type) (_ : Fintype C)
            (_ : Nonempty C) (bad : Finset C) (next : C → Game α),
            Pos.node g p = Game.draw C bad next := by
  subst e
  exact Drawn.log_unmap h log log' g p c

theorem Drawn.prob_into_back (O : T → F) (e : g' = g.map h) {δ δ' : Type}
    {E : List (T × F) → δ → Prop} {E' : List (T × F) → δ' → Prop} (p : Pos g)
    (A : (Pos.node g p).Drawn → Interaction T F δ)
    (B : (Pos.node g' (Pos.mapTo e p)).Drawn → Interaction T F δ')
    (each : ∀ c, Interaction.prob O (A (Drawn.back e p c)) E ≤ Interaction.prob O (B c) E') :
    Interaction.prob O (Drawn.into (Pos.node g p) A) E ≤
      Interaction.prob O (Drawn.into (Pos.node g' (Pos.mapTo e p)) B) E' := by
  subst e
  exact Drawn.prob_into_unmap O h g p A B each

end Along

/-! ## A node's first moves -/

/-- **The node's first moves follow the pattern**, a draw for `true` and a move of the prover
for `false`, along some path. Two nodes with different patterns are different nodes. -/
def Opens : List Bool → Game α → Prop
  | [], _ => True
  | true :: s, draw _ _ next => ∃ c, Opens s (next c)
  | false :: s, recv _ next => ∃ m, Opens s (next m)
  | _ :: _, _ => False

theorem opens_bind (s : List Bool) (g : Game α) (k : α → Game β)
    (ends : ∀ a, ∃ b, k a = pure b) : Opens s (bind g k) ↔ Opens s g := by
  induction g generalizing s with
  | pure a =>
      obtain ⟨b, hb⟩ := ends a
      show Opens s (k a) ↔ _
      rw [hb]
      cases s with
      | nil => exact Iff.rfl
      | cons d s => cases d <;> exact Iff.rfl
  | draw C bad next ih =>
      cases s with
      | nil => exact Iff.rfl
      | cons d s =>
          cases d
          · exact Iff.rfl
          · exact exists_congr fun c => ih c s
  | recv M next ih =>
      cases s with
      | nil => exact Iff.rfl
      | cons d s =>
          cases d
          · exact exists_congr fun m => ih m s
          · exact Iff.rfl

theorem free_bind (s : List Bool) (g : Game α) (k : α → Game β)
    (ends : ∀ a, ∃ b, k a = pure b) : (bind g k).Free (Opens s) ↔ g.Free (Opens s) := by
  induction g with
  | pure a =>
      obtain ⟨b, hb⟩ := ends a
      show (k a).Free _ ↔ _
      rw [hb]
      exact Iff.rfl
  | draw C bad next ih =>
      exact and_congr (not_congr (opens_bind s (draw C bad next) k ends))
        (forall_congr' ih)
  | recv M next ih => exact forall_congr' ih

/-! ## A prover with at most a number of restorations -/

/-- A position whose node is a result: an arbitrary coin and message at each node. -/
noncomputable def Pos.leaf : (g : Game β) → Pos g
  | pure _ => ()
  | draw C _ next => some ⟨Classical.arbitrary C, Pos.leaf (next (Classical.arbitrary C))⟩
  | recv M next => some ⟨Classical.arbitrary M, Pos.leaf (next (Classical.arbitrary M))⟩

theorem Pos.node_leaf (g : Game β) : ∃ b, Pos.node g (Pos.leaf g) = pure b := by
  induction g with
  | pure b => exact ⟨b, rfl⟩
  | draw C bad next ih => exact ih _
  | recv M next ih => exact ih _

namespace Restorer

variable {g : Game β}

/-- Every path has at most `n` restorations. -/
inductive AtMost : Restorer T F g α → ℕ → Prop
  | query {t : T} {k : F → Restorer T F g α} {n : ℕ} (h : ∀ u, AtMost (k u) n) :
      AtMost (.query t k) n
  | restore {p : Pos g} {next : (Pos.node g p).Drawn → Restorer T F g α} {n : ℕ}
      (h : ∀ c, AtMost (next c) n) : AtMost (.restore p next) (n + 1)
  | name (p : Pos g) (a : α) (n : ℕ) : AtMost (.name p a) n

theorem Rounds.atMost {X : Restorer T F g α} {n : ℕ} (rounds : X.Rounds n) : X.AtMost n := by
  induction rounds with
  | query h ih => exact .query ih
  | restore h ih => exact .restore ih
  | name p a => exact .name p a 0

/-- One restoration at a position whose node is a result, and then `X`. It draws no coin. -/
noncomputable def idle (X : Restorer T F g α) : Restorer T F g α :=
  .restore (Pos.leaf g) fun _ => X

theorem erase_idle (X : Restorer T F g α) (log : Log β) : (idle X).erase log = X.erase log := by
  obtain ⟨b, node⟩ := Pos.node_leaf g
  exact erase_restoreAs (Pos.leaf g) (pure b) node (fun _ => X) log

/-- `n` idle restorations and then `X`. -/
noncomputable def idles (X : Restorer T F g α) : ℕ → Restorer T F g α
  | 0 => X
  | n + 1 => idle (idles X n)

theorem erase_idles (X : Restorer T F g α) (n : ℕ) (log : Log β) :
    (idles X n).erase log = X.erase log := by
  induction n with
  | zero => rfl
  | succ n ih => exact (erase_idle _ log).trans ih

theorem rounds_idles {X : Restorer T F g α} {m : ℕ} (rounds : X.Rounds m) (n : ℕ) :
    (idles X n).Rounds (m + n) := by
  induction n with
  | zero => exact rounds
  | succ n ih => exact .restore fun _ => ih

theorem asks_idles {X : Restorer T F g α} {m : ℕ} (asks : X.Asks m) (n : ℕ) :
    (idles X n).Asks m := by
  induction n with
  | zero => exact asks
  | succ n ih => exact .restore fun _ => ih

/-- **The prover padded to `n` restorations on every path**: idle restorations before each
final path. -/
noncomputable def padTo : Restorer T F g α → ℕ → Restorer T F g α
  | .query t k, n => .query t fun u => (k u).padTo n
  | .restore p next, n => .restore p fun c => (next c).padTo (n - 1)
  | .name p a, n => idles (.name p a) n

/-- **The padded prover is the same experiment.** -/
theorem erase_padTo (X : Restorer T F g α) (n : ℕ) (log : Log β) :
    (X.padTo n).erase log = X.erase log := by
  induction X generalizing n log with
  | query t k ih => exact congrArg (Interaction.query t) (funext fun u => ih u n log)
  | restore p next ih =>
      exact congrArg (Drawn.into (Pos.node g p)) (funext fun c => ih c (n - 1) _)
  | name p a => exact erase_idles _ n log

theorem rounds_padTo {X : Restorer T F g α} {n : ℕ} (atMost : X.AtMost n) :
    (X.padTo n).Rounds n := by
  induction atMost with
  | query h ih => exact .query ih
  | restore h ih => exact .restore ih
  | name p a n =>
      have padded := rounds_idles (T := T) (F := F) (.name p a) n
      rwa [Nat.zero_add] at padded

theorem asks_padTo {X : Restorer T F g α} {m : ℕ} (asks : X.Asks m) (n : ℕ) :
    (X.padTo n).Asks m := by
  induction asks generalizing n with
  | query h ih => exact .query fun u => ih u n
  | restore h ih => exact .restore fun c => ih c (n - 1)
  | name p a m => exact asks_idles (.name p a m) n

/-- **The padded prover has exactly `n` restorations, the same bound on its queries, and is
the same experiment.** -/
theorem AtMost.padTo_exact {X : Restorer T F g α} {n m : ℕ} (atMost : X.AtMost n)
    (asks : X.Asks m) :
    (X.padTo n).Rounds n ∧ (X.padTo n).Asks m ∧ ∀ log, (X.padTo n).erase log = X.erase log :=
  ⟨rounds_padTo atMost, asks_padTo asks n, erase_padTo X n⟩

/-- **A prover with at most `n` restorations is one with exactly `n`**, with the same bound on
its queries and the same probability of every event on every oracle. Padding costs no query
and no coin. -/
theorem AtMost.exists_rounds {X : Restorer T F g α} {n m : ℕ} (atMost : X.AtMost n)
    (asks : X.Asks m) :
    ∃ X' : Restorer T F g α, X'.Rounds n ∧ X'.Asks m ∧
      ∀ (O : T → F) (E : List (T × F) → α × Option β → Prop),
        Interaction.prob O (X.erase []) E = Interaction.prob O (X'.erase []) E :=
  ⟨X.padTo n, rounds_padTo atMost, asks_padTo asks n, fun O E => by rw [erase_padTo]⟩

/-- A prover that restores once after one answer and never after the other has no exact
number of restorations, and has at most one. -/
theorem atMost_not_rounds (p : Pos g) (a : α) :
    (Restorer.query () fun u : Bool =>
        if u then (.name p a : Restorer Unit Bool g α) else .restore p fun _ => .name p a).AtMost 1 ∧
      ¬ ∃ n, (Restorer.query () fun u : Bool =>
        if u then (.name p a : Restorer Unit Bool g α)
        else .restore p fun _ => .name p a).Rounds n := by
  refine ⟨.query fun u => ?_, ?_⟩
  · cases u
    · exact .restore fun _ => .name p a 0
    · exact .name p a 1
  · rintro ⟨n, h⟩
    cases h with
    | query h =>
      have h1 := h true
      have h2 := h false
      simp only [ite_true] at h1
      simp only [Bool.false_eq_true, ite_false] at h2
      cases h1
      cases h2

end Restorer
end ProtogaLattice.Compression.Game
