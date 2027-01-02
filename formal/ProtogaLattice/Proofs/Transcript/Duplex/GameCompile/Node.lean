import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Calls
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Sponge
import ProtogaLattice.Proofs.Compression.Game.ExtraDraws

/-!
# The node a sponge state names

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

Chiesa and Orrù's simulator (ePrint 2025/536, Section 5.5) reads, from the query-answer trace,
which round of the interactive protocol a permutation query belongs to: BackTrack returns the
absorbed blocks, and the codec parses them into prover messages. This module is that step for a
`Compression.Game` compiled as in `Spec.Transcript.Duplex.GameCompile`.

* `Item`, `Node`: an item of a transcript is a vector absorbed or a vector squeezed; a node is a
  game with its codec. `stepAt` moves from a node along an item, and `play` runs a transcript
  from the root against a table `O`, with the sponge state and the calls so far. A transcript
  that plays is one the compiled verifier follows on some proof.
* `play_positive`, `play_runs`, `play_last_squeeze`, `play_full_of_no_call`: a play keeps the
  codec's draws positive and the game's runs of draws short; a play whose state holds unread
  elements of a rate ends with a squeeze; a play with no call has read nothing.
* `replay`: an accepting run of the compiled verifier is a transcript that plays to its result,
  with the verifier's calls.
* `play_prefix_or_diverged`: two transcripts that play on one table are one a prefix of the
  other, or absorb different encoded messages after a common prefix.
* `Site h O tr K st j x`: the transcript `tr` plays to the draw `K` with calls among the pairs
  `h`, and after what the rate still holds and `j` more rates of the draw, whose calls are in `h`
  too, the block is `x`.
* `Site.unique`: where chains are unique, a state that the pairs do not answer is the block of at
  most one site. So the state names one draw of the game, and the rates squeezed for it so far.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.RoK

variable {α : Type} {F : Type}

/-- A game with its codec. -/
abbrev Node (α F : Type) := Σ g : Game α, Codec F g

/-- An item of a transcript: a vector absorbed, or a vector squeezed. -/
abbrev Item (F : Type) := List F ⊕ List F

/-- The sponge operation of an item. -/
def Item.op : Item F → SpongeOp F
  | .inl v => .absorb v
  | .inr v => .squeeze v.length

section Step

variable [Zero F]

open Classical in
/-- The node after an item: at a message, the node of the message that the absorbed vector
encodes; at a draw, the node of the challenge that the squeezed vector decodes to. -/
noncomputable def stepAt : (g : Game α) → Codec F g → Item F → Option (Node α F)
  | pure _, _, _ => none
  | recv _M next, ⟨_, enc, cods⟩, .inl v =>
    if h : ∃ m, List.ofFn (enc.1 m) = v then some ⟨next h.choose, cods h.choose⟩ else none
  | recv _M _next, _, .inr _ => none
  | draw _C _bad next, ⟨len, dec, cods⟩, .inr v =>
    if v.length = len then some ⟨next (dec.1 (vecOf len v)), cods (dec.1 (vecOf len v))⟩
    else none
  | draw _C _bad _next, _, .inl _ => none

/-- The number of elements a draw reads. -/
def drawLen : (g : Game α) → Codec F g → Option ℕ
  | draw _C _bad _next, ⟨len, _, _⟩ => some len
  | pure _, _ => none
  | recv _M _next, _ => none

/-- The game after a draw that read the elements `es`. -/
def childOf : (g : Game α) → Codec F g → List F → Game α
  | draw _C _bad next, ⟨len, dec, _⟩, es => next (dec.1 (vecOf len es))
  | pure a, _, _ => pure a
  | recv M next, _, _ => recv M next

/-- The node after a draw that read the elements `es`. -/
def childNode : (g : Game α) → Codec F g → List F → Node α F
  | draw _C _bad next, ⟨len, dec, cods⟩, es =>
    ⟨next (dec.1 (vecOf len es)), cods (dec.1 (vecOf len es))⟩
  | pure a, cod, _ => ⟨pure a, cod⟩
  | recv M next, cod, _ => ⟨recv M next, cod⟩

theorem childNode_fst (g' : Game α) (cod' : Codec F g') (es : List F) :
    (childNode g' cod' es).1 = childOf g' cod' es := by
  cases g' <;> rfl

theorem stepAt_inl {g' : Game α} {cod' : Codec F g'} {v : List F} {K : Node α F}
    (h : stepAt g' cod' (.inl v) = some K) : drawLen g' cod' = none := by
  cases g' with
  | pure a => rfl
  | recv M next => rfl
  | draw C bad next => simp [stepAt] at h

theorem stepAt_inl_length {g' : Game α} {cod' : Codec F g'} {v₁ v₂ : List F} {K₁ K₂ : Node α F}
    (h₁ : stepAt g' cod' (.inl v₁) = some K₁) (h₂ : stepAt g' cod' (.inl v₂) = some K₂) :
    v₁.length = v₂.length := by
  cases g' with
  | pure a => simp [stepAt] at h₁
  | draw C bad next => simp [stepAt] at h₁
  | recv M next =>
    obtain ⟨len, enc, cods⟩ := cod'
    simp only [stepAt] at h₁ h₂
    split at h₁
    next e₁ =>
      split at h₂
      next e₂ => rw [← e₁.choose_spec, ← e₂.choose_spec, List.length_ofFn, List.length_ofFn]
      next => cases h₂
    next => cases h₁

theorem stepAt_inl_arrives {g g' : Game α} {cod' : Codec F g'} {v : List F} {K : Node α F}
    {log : Log α} (h : stepAt g' cod' (.inl v) = some K) (arrives : Arrives log g g') :
    Arrives log g K.1 := by
  cases g' with
  | pure a => simp [stepAt] at h
  | draw C bad next => simp [stepAt] at h
  | recv M next =>
    obtain ⟨len, enc, cods⟩ := cod'
    simp only [stepAt] at h
    split at h
    next e =>
      obtain rfl := Option.some.inj h
      exact .recv _ arrives
    next => cases h

theorem stepAt_inr {g' : Game α} {cod' : Codec F g'} {v : List F} {K : Node α F}
    (h : stepAt g' cod' (.inr v) = some K) :
    drawLen g' cod' = some v.length ∧ K = childNode g' cod' v := by
  cases g' with
  | pure a => simp [stepAt] at h
  | recv M next => simp [stepAt] at h
  | draw C bad next =>
    obtain ⟨len, dec, cods⟩ := cod'
    simp only [stepAt] at h
    split at h
    next e =>
      obtain rfl := Option.some.inj h
      exact ⟨congrArg some e.symm, rfl⟩
    next => cases h

theorem arrives_childOf {g g' : Game α} {cod' : Codec F g'} {len : ℕ} {es : List F}
    {log : Log α} (isDraw : drawLen g' cod' = some len) (arrives : Arrives log g g')
    (logged : (g', childOf g' cod' es) ∈ log) : Arrives log g (childOf g' cod' es) := by
  cases g' with
  | pure a => cases isDraw
  | recv M next => cases isDraw
  | draw C bad next =>
    obtain ⟨len', dec, cods⟩ := cod'
    exact .draw (dec.1 (vecOf len' es)) arrives logged

theorem stepAt_positive {g' : Game α} {cod' : Codec F g'} {it : Item F} {K : Node α F}
    (positive : Codec.Positive g' cod') (h : stepAt g' cod' it = some K) :
    Codec.Positive K.1 K.2 := by
  cases g' with
  | pure a => simp [stepAt] at h
  | recv M next =>
    obtain ⟨len, enc, cods⟩ := cod'
    cases it with
    | inr v => simp [stepAt] at h
    | inl v =>
      simp only [stepAt] at h
      split at h
      next e =>
        obtain rfl := Option.some.inj h
        exact positive _
      next => cases h
  | draw C bad next =>
    obtain ⟨len, dec, cods⟩ := cod'
    cases it with
    | inl v => simp [stepAt] at h
    | inr v =>
      simp only [stepAt] at h
      split at h
      next e =>
        obtain rfl := Option.some.inj h
        exact positive.2 _
      next => cases h

omit [Zero F] in
/-- A game with runs of at most `D` draws after `k` draws has them after fewer. -/
theorem RunsLe.mono_count {D : ℕ} {g' : Game α} {k k' : ℕ} (h : RunsLe D g' k) (le : k' ≤ k) :
    RunsLe D g' k' := by
  induction g' generalizing k k' with
  | pure a => trivial
  | recv M next ih => exact h
  | draw C bad next ih =>
    exact ⟨lt_of_le_of_lt le h.1, fun c => ih c (h.2 c) (Nat.succ_le_succ le)⟩

theorem stepAt_runs {D : ℕ} {g' : Game α} {cod' : Codec F g'} {it : Item F} {K : Node α F}
    (runs : RunsLe D g' 0) (h : stepAt g' cod' it = some K) : RunsLe D K.1 0 := by
  cases g' with
  | pure a => simp [stepAt] at h
  | recv M next =>
    obtain ⟨len, enc, cods⟩ := cod'
    cases it with
    | inr v => simp [stepAt] at h
    | inl v =>
      simp only [stepAt] at h
      split at h
      next e =>
        obtain rfl := Option.some.inj h
        exact runs _
      next => cases h
  | draw C bad next =>
    obtain ⟨len, dec, cods⟩ := cod'
    cases it with
    | inl v => simp [stepAt] at h
    | inr v =>
      simp only [stepAt] at h
      split at h
      next e =>
        obtain rfl := Option.some.inj h
        exact (runs.2 _).mono_count (Nat.zero_le _)
      next => cases h

omit [Zero F] in
theorem drawLen_pos {g' : Game α} {cod' : Codec F g'} {len : ℕ}
    (positive : Codec.Positive g' cod') (h : drawLen g' cod' = some len) : 0 < len := by
  cases g' with
  | pure a => cases h
  | recv M next => cases h
  | draw C bad next =>
    obtain ⟨len', dec, cods⟩ := cod'
    obtain rfl := Option.some.inj h
    exact positive.1

theorem RunsLe.child {D : ℕ} {g' : Game α} {cod' : Codec F g'} {len k : ℕ}
    (runs : RunsLe D g' k) (h : drawLen g' cod' = some len) (es : List F) :
    k < D ∧ RunsLe D (childNode g' cod' es).1 (k + 1) := by
  cases g' with
  | pure a => cases h
  | recv M next => cases h
  | draw C bad next =>
    obtain ⟨len', dec, cods⟩ := cod'
    exact ⟨runs.1, runs.2 _⟩

theorem Codec.Positive.child {g' : Game α} {cod' : Codec F g'}
    (positive : Codec.Positive g' cod') (es : List F) :
    Codec.Positive (childNode g' cod' es).1 (childNode g' cod' es).2 := by
  cases g' with
  | pure a => exact positive
  | recv M next => exact positive
  | draw C bad next =>
    obtain ⟨len', dec, cods⟩ := cod'
    exact positive.2 _

end Step

section Play

variable [Add F] [Zero F] {r c : ℕ}

/-- The state of a play: the node, the sponge state, and the calls so far, oldest first. -/
abbrev PlayState (α F : Type) (r c : ℕ) :=
  Node α F × DState F r c × List (Block F r c × Block F r c)

open Classical in
/-- One item of a play on the table `O`: absorb the vector, or squeeze as many elements as the
vector has and require that they are the vector. -/
noncomputable def playStep (O : Block F r c → Block F r c) :
    PlayState α F r c → Item F → Option (PlayState α F r c)
  | (K, st, T), .inl v =>
    (stepAt K.1 K.2 (.inl v)).map fun K' =>
      (K', (Duplex.absorb st v).run O, T ++ (Duplex.absorb st v).trace O)
  | (K, st, T), .inr v =>
    if ((Duplex.squeeze st v.length).run O).1 = v then
      (stepAt K.1 K.2 (.inr v)).map fun K' =>
        (K', ((Duplex.squeeze st v.length).run O).2, T ++ (Duplex.squeeze st v.length).trace O)
    else none

variable (g : Game α) (cod : Codec F g) (tag : Fin c → F) (O : Block F r c → Block F r c)

/-- The play of a transcript from the root of `g` and the capacity `tag`, on the table `O`. -/
noncomputable def play (tr : List (Item F)) : Option (PlayState α F r c) :=
  tr.foldlM (playStep O) (⟨g, cod⟩, Duplex.init tag, [])

theorem play_nil : play g cod tag O [] = some (⟨g, cod⟩, Duplex.init tag, []) := rfl

theorem play_concat (tr : List (Item F)) (it : Item F) :
    play g cod tag O (tr ++ [it]) = (play g cod tag O tr).bind fun s => playStep O s it := by
  simp [play, List.foldlM_append]

variable {g cod tag O}

theorem play_append {P T : List (Item F)} {s : PlayState α F r c}
    (h : play g cod tag O (P ++ T) = some s) :
    ∃ s₀, play g cod tag O P = some s₀ ∧ T.foldlM (playStep O) s₀ = some s := by
  simpa [play, List.foldlM_append, Option.bind_eq_some_iff] using h

theorem playStep_calls {s s' : PlayState α F r c} {it : Item F}
    (h : playStep O s it = some s') : s.2.2 <+: s'.2.2 := by
  obtain ⟨K, st, T⟩ := s
  cases it with
  | inl v =>
    simp only [playStep, Option.map_eq_some_iff] at h
    obtain ⟨K', -, rfl⟩ := h
    exact List.prefix_append _ _
  | inr v =>
    simp only [playStep] at h
    split at h
    next =>
      simp only [Option.map_eq_some_iff] at h
      obtain ⟨K', -, rfl⟩ := h
      exact List.prefix_append _ _
    next => cases h

theorem foldlM_playStep_calls :
    ∀ {T : List (Item F)} {s s' : PlayState α F r c},
      T.foldlM (playStep O) s = some s' → s.2.2 <+: s'.2.2
  | [], s, s', h => by
    obtain rfl : s = s' := by simpa using h
    exact List.prefix_rfl
  | it :: T, s, s', h => by
    simp only [List.foldlM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨s₁, h₁, h₂⟩ := h
    exact (playStep_calls h₁).trans (foldlM_playStep_calls h₂)

/-- The sponge state and the calls of a play are those of its items' operations. -/
theorem play_run :
    ∀ {tr : List (Item F)} {K : Node α F} {st : DState F r c}
      {T : List (Block F r c × Block F r c)},
      play g cod tag O tr = some (K, st, T) →
        st = Duplex.endState tag O (tr.map Item.op) ∧
          T = Duplex.callsOf tag O (tr.map Item.op) := by
  intro tr
  induction tr using List.reverseRecOn with
  | nil =>
    intro K st T h
    obtain ⟨-, rfl, rfl⟩ : _ ∧ Duplex.init tag = st ∧ [] = T := by simpa [play] using h
    exact ⟨rfl, rfl⟩
  | append_singleton tr it ih =>
    intro K st T h
    rw [play_concat, Option.bind_eq_some_iff] at h
    obtain ⟨⟨K₀, st₀, T₀⟩, h₀, hstep⟩ := h
    obtain ⟨rfl, rfl⟩ := ih h₀
    rw [List.map_append, List.map_singleton]
    cases it with
    | inl v =>
      simp only [playStep, Option.map_eq_some_iff, Prod.mk.injEq] at hstep
      obtain ⟨K', -, -, rfl, rfl⟩ := hstep
      exact ⟨(Duplex.endState_concat_absorb tag O _ v).symm,
        (Duplex.callsOf_concat_absorb tag O _ v).symm⟩
    | inr v =>
      simp only [playStep] at hstep
      split at hstep
      next =>
        simp only [Option.map_eq_some_iff, Prod.mk.injEq] at hstep
        obtain ⟨K', -, -, rfl, rfl⟩ := hstep
        exact ⟨(Duplex.endState_concat_squeeze tag O _ v.length).symm,
          (Duplex.callsOf_concat_squeeze tag O _ v.length).symm⟩
      next => cases hstep

/-- A play on `O` is a play on every table that answers its calls as `O` does. -/
theorem play_transfer {O' : Block F r c → Block F r c} :
    ∀ {tr : List (Item F)} {s : PlayState α F r c},
      play g cod tag O tr = some s → (∀ e ∈ s.2.2, O' e.1 = e.2) →
        play g cod tag O' tr = some s := by
  intro tr
  induction tr using List.reverseRecOn with
  | nil => exact fun h _ => h
  | append_singleton tr it ih =>
    intro s h same
    rw [play_concat, Option.bind_eq_some_iff] at h ⊢
    obtain ⟨⟨K₀, st₀, T₀⟩, h₀, hstep⟩ := h
    have pre := playStep_calls hstep
    refine ⟨(K₀, st₀, T₀), ih h₀ fun e he => same e (pre.subset he), ?_⟩
    cases it with
    | inl v =>
      simp only [playStep, Option.map_eq_some_iff] at hstep ⊢
      obtain ⟨K', hK, rfl⟩ := hstep
      have calls : ∀ e ∈ (Duplex.absorb st₀ v).trace O, O' e.1 = e.2 := fun e he =>
        same e (List.mem_append_right _ he)
      exact ⟨K', hK, by rw [OracleComp.run_eq_of_trace calls, OracleComp.trace_eq_of_trace calls]⟩
    | inr v =>
      simp only [playStep] at hstep ⊢
      split at hstep
      next check =>
        simp only [Option.map_eq_some_iff] at hstep
        obtain ⟨K', hK, rfl⟩ := hstep
        have calls : ∀ e ∈ (Duplex.squeeze st₀ v.length).trace O, O' e.1 = e.2 := fun e he =>
          same e (List.mem_append_right _ he)
        rw [OracleComp.run_eq_of_trace calls, OracleComp.trace_eq_of_trace calls,
          ite_eq_left check]
        exact Option.map_eq_some_iff.mpr ⟨K', hK, rfl⟩
      next => cases hstep

/-- A property of the root that each item keeps holds of every node that a play reaches. -/
theorem play_keeps {P : Node α F → Prop} (root : P ⟨g, cod⟩)
    (step : ∀ (K K' : Node α F) (it : Item F), P K → stepAt K.1 K.2 it = some K' → P K') :
    ∀ {tr : List (Item F)} {K : Node α F} {st : DState F r c}
      {T : List (Block F r c × Block F r c)},
      play g cod tag O tr = some (K, st, T) → P K := by
  intro tr
  induction tr using List.reverseRecOn with
  | nil =>
    intro K st T h
    obtain ⟨rfl, -, -⟩ : (⟨g, cod⟩ : Node α F) = K ∧ Duplex.init tag = st ∧ [] = T := by
      simpa [play] using h
    exact root
  | append_singleton tr it ih =>
    intro K st T h
    rw [play_concat, Option.bind_eq_some_iff] at h
    obtain ⟨⟨K₀, st₀, T₀⟩, h₀, hstep⟩ := h
    cases it with
    | inl v =>
      simp only [playStep, Option.map_eq_some_iff, Prod.mk.injEq] at hstep
      obtain ⟨K', hK, rfl, -, -⟩ := hstep
      exact step _ _ _ (ih h₀) hK
    | inr v =>
      simp only [playStep] at hstep
      split at hstep
      next =>
        simp only [Option.map_eq_some_iff, Prod.mk.injEq] at hstep
        obtain ⟨K', hK, rfl, -, -⟩ := hstep
        exact step _ _ _ (ih h₀) hK
      next => cases hstep

/-- A play keeps the codec's draws positive. -/
theorem play_positive (positive : Codec.Positive g cod) {tr : List (Item F)} {K : Node α F}
    {st : DState F r c} {T : List (Block F r c × Block F r c)}
    (h : play g cod tag O tr = some (K, st, T)) : Codec.Positive K.1 K.2 :=
  play_keeps (P := fun K => Codec.Positive K.1 K.2) positive
    (fun _ _ _ kept hK => stepAt_positive kept hK) h

/-- A play keeps the game's runs of draws short. -/
theorem play_runs {D : ℕ} (runs : RunsLe D g 0) {tr : List (Item F)} {K : Node α F}
    {st : DState F r c} {T : List (Block F r c × Block F r c)}
    (h : play g cod tag O tr = some (K, st, T)) : RunsLe D K.1 0 :=
  play_keeps (P := fun K => RunsLe D K.1 0) runs (fun _ _ _ kept hK => stepAt_runs kept hK) h

/-- A play whose state still holds unread elements of the rate ends with a squeeze. -/
theorem play_last_squeeze {tr : List (Item F)} {K : Node α F} {st : DState F r c}
    {T : List (Block F r c × Block F r c)} (h : play g cod tag O tr = some (K, st, T))
    (unread : Duplex.rest st ≠ []) :
    ∃ (tr₀ : List (Item F)) (v : List F) (K₀ : Node α F) (st₀ : DState F r c)
      (T₀ : List (Block F r c × Block F r c)),
      tr = tr₀ ++ [.inr v] ∧ play g cod tag O tr₀ = some (K₀, st₀, T₀) ∧
        drawLen K₀.1 K₀.2 = some v.length ∧ K = childNode K₀.1 K₀.2 v ∧
        ((Duplex.squeeze st₀ v.length).run O).1 = v ∧
        st = ((Duplex.squeeze st₀ v.length).run O).2 ∧
        T = T₀ ++ (Duplex.squeeze st₀ v.length).trace O := by
  induction tr using List.reverseRecOn with
  | nil =>
    obtain ⟨-, rfl, -⟩ : (⟨g, cod⟩ : Node α F) = K ∧ Duplex.init tag = st ∧ [] = T := by
      simpa [play] using h
    exact absurd (Duplex.rest_of_full rfl) unread
  | append_singleton tr it _ =>
    rw [play_concat, Option.bind_eq_some_iff] at h
    obtain ⟨⟨K₀, st₀, T₀⟩, h₀, hstep⟩ := h
    cases it with
    | inl v =>
      simp only [playStep, Option.map_eq_some_iff, Prod.mk.injEq] at hstep
      obtain ⟨K', -, -, rfl, -⟩ := hstep
      exact absurd (Duplex.rest_of_full (by simp [Duplex.absorb])) unread
    | inr v =>
      simp only [playStep] at hstep
      split at hstep
      next check =>
        simp only [Option.map_eq_some_iff, Prod.mk.injEq] at hstep
        obtain ⟨K', hK, rfl, rfl, rfl⟩ := hstep
        exact ⟨tr, v, K₀, st₀, T₀, rfl, h₀, (stepAt_inr hK).1, (stepAt_inr hK).2, check, rfl, rfl⟩
      next => cases hstep

/-- A play with no call has read nothing of a rate: its squeeze position is full. -/
theorem play_full_of_no_call (positive : Codec.Positive g cod) (hr : 0 < r) :
    ∀ {tr : List (Item F)} {K : Node α F} {st : DState F r c},
      play g cod tag O tr = some (K, st, []) → st.squeezePos = Fin.last r := by
  intro tr
  induction tr using List.reverseRecOn with
  | nil =>
    intro K st h
    obtain ⟨-, rfl, -⟩ : (⟨g, cod⟩ : Node α F) = K ∧ Duplex.init tag = st ∧
        ([] : List (Block F r c × Block F r c)) = [] := by
      simpa [play] using h
    rfl
  | append_singleton tr it ih =>
    intro K st h
    refine Classical.byContradiction fun open' => ?_
    obtain ⟨tr₀, v, K₀, st₀, T₀, same, h₀, hlen, -, -, -, calls⟩ :=
      play_last_squeeze h fun empty => open' (Duplex.full_of_rest empty)
    obtain ⟨rfl, -⟩ := List.append_inj' same rfl
    obtain ⟨rfl, none⟩ := List.append_eq_nil_iff.mp calls.symm
    have full := ih h₀
    have positive₀ := play_positive positive h₀
    exact absurd none (List.ne_nil_of_mem (Duplex.mem_squeeze_trace_of_rest_lt O hr st₀ (j := 0)
      (by rw [Duplex.rest_of_full full]; simpa using drawLen_pos positive₀ hlen)))

end Play

section Replay

variable [Add F] [Zero F] {r c : ℕ} {g : Game α} {cod : Codec F g} {tag : Fin c → F}
  {O : Block F r c → Block F r c}

/-- **An accepting run is a play.** From a node that a transcript plays to, an accepting run of the
compiled verifier extends the transcript to one that plays to its result, and whose calls are the
transcript's and then the verifier's. -/
theorem replay :
    ∀ (g' : Game α) (cod' : Codec F g') (st : DState F r c) (proof : List F)
      (pre : List (Item F)) (T : List (Block F r c × Block F r c)) (a : α),
      play g cod tag O pre = some (⟨g', cod'⟩, st, T) →
      (compiledRun g' cod' st proof).run O = some a →
      ∃ (tr : List (Item F)) (st' : DState F r c), play g cod tag O (pre ++ tr) =
        some (⟨pure a, ()⟩, st', T ++ (compiledRun g' cod' st proof).trace O) := by
  intro g'
  induction g' with
  | pure b =>
    intro cod' st proof pre T a hplay hrun
    simp only [compiledRun] at hrun ⊢
    have result : (if proof = [] then some b else none) = some a := hrun
    split at result
    · obtain rfl : b = a := Option.some.inj result
      exact ⟨[], st, by simp only [List.append_nil, OracleComp.trace]; exact hplay⟩
    · cases result
  | recv M next ih =>
    rintro ⟨len, enc, cods⟩ st proof pre T a hplay hrun
    simp only [compiledRun] at hrun ⊢
    by_cases h : ∃ m, List.ofFn (enc.1 m) = proof.take len
    · simp only [h, ↓reduceDIte, OracleComp.run_bind] at hrun
      simp only [h, ↓reduceDIte, OracleComp.trace_bind]
      have hpre : play g cod tag O (pre ++ [.inl (proof.take len)]) =
          some (⟨next h.choose, cods h.choose⟩, (Duplex.absorb st (proof.take len)).run O,
            T ++ (Duplex.absorb st (proof.take len)).trace O) := by
        rw [play_concat, hplay]
        simp only [Option.bind_some, playStep, stepAt, h, ↓reduceDIte, Option.map_some]
      obtain ⟨tr, st', htr⟩ := ih _ (cods _) _ (proof.drop len) _ _ a hpre hrun
      exact ⟨.inl (proof.take len) :: tr, st', by simpa [List.append_assoc] using htr⟩
    · simp only [h, ↓reduceDIte] at hrun
      cases hrun
  | draw C bad next ih =>
    rintro ⟨len, dec, cods⟩ st proof pre T a hplay hrun
    simp only [compiledRun, OracleComp.run_bind] at hrun
    simp only [compiledRun, OracleComp.trace_bind]
    have hlen : ((Duplex.squeeze st len).run O).1.length = len := Duplex.length_squeeze_run O len st
    have hpre : play g cod tag O (pre ++ [.inr ((Duplex.squeeze st len).run O).1]) =
        some (⟨next (dec.1 (vecOf len ((Duplex.squeeze st len).run O).1)),
            cods (dec.1 (vecOf len ((Duplex.squeeze st len).run O).1))⟩,
          ((Duplex.squeeze st len).run O).2, T ++ (Duplex.squeeze st len).trace O) := by
      rw [play_concat, hplay]
      simp only [Option.bind_some, playStep, stepAt, hlen, ↓reduceIte, Option.map_some]
    obtain ⟨tr, st', htr⟩ := ih _ (cods _) _ proof _ _ a hpre hrun
    exact ⟨.inr ((Duplex.squeeze st len).run O).1 :: tr, st',
      by simpa [List.append_assoc] using htr⟩

open Classical in
/-- **Two plays on one table.** One transcript is a prefix of the other, or after a common prefix
they absorb different vectors of one length: the encodings of two messages at one node. -/
theorem play_prefix_or_diverged {tr₁ tr₂ : List (Item F)} {s₁ s₂ : PlayState α F r c}
    (h₁ : play g cod tag O tr₁ = some s₁) (h₂ : play g cod tag O tr₂ = some s₂) :
    tr₁ <+: tr₂ ∨ tr₂ <+: tr₁ ∨ Duplex.Diverged (tr₁.map Item.op) (tr₂.map Item.op) := by
  rcases RoK.List.prefix_or_diverge tr₁ tr₂ with pre | pre | ⟨P, a, b, T₁, T₂, hab, rfl, rfl⟩
  · exact Or.inl pre
  · exact Or.inr (Or.inl pre)
  · refine Or.inr (Or.inr ?_)
    obtain ⟨y, hP, hT₁⟩ := play_append h₁
    obtain ⟨y', hP', hT₂⟩ := play_append h₂
    obtain rfl : y = y' := Option.some.inj (hP.symm.trans hP')
    obtain ⟨K, st, T⟩ := y
    simp only [List.foldlM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff] at hT₁ hT₂
    obtain ⟨z₁, hz₁, -⟩ := hT₁
    obtain ⟨z₂, hz₂, -⟩ := hT₂
    cases a with
    | inl va =>
      simp only [playStep, Option.map_eq_some_iff] at hz₁
      obtain ⟨K₁, hK₁, -⟩ := hz₁
      cases b with
      | inl vb =>
        simp only [playStep, Option.map_eq_some_iff] at hz₂
        obtain ⟨K₂, hK₂, -⟩ := hz₂
        exact ⟨P.map Item.op, va, vb, T₁.map Item.op, T₂.map Item.op,
          fun h => hab (congrArg Sum.inl h), stepAt_inl_length hK₁ hK₂, by simp [Item.op],
          by simp [Item.op]⟩
      | inr vb =>
        simp only [playStep] at hz₂
        split at hz₂
        next =>
          simp only [Option.map_eq_some_iff] at hz₂
          obtain ⟨K₂, hK₂, -⟩ := hz₂
          have := (stepAt_inr hK₂).1
          rw [stepAt_inl hK₁] at this
          cases this
        next => cases hz₂
    | inr va =>
      simp only [playStep] at hz₁
      split at hz₁
      next check₁ =>
        simp only [Option.map_eq_some_iff] at hz₁
        obtain ⟨K₁, hK₁, -⟩ := hz₁
        cases b with
        | inl vb =>
          simp only [playStep, Option.map_eq_some_iff] at hz₂
          obtain ⟨K₂, hK₂, -⟩ := hz₂
          have := (stepAt_inr hK₁).1
          rw [stepAt_inl hK₂] at this
          cases this
        | inr vb =>
          simp only [playStep] at hz₂
          split at hz₂
          next check₂ =>
            simp only [Option.map_eq_some_iff] at hz₂
            obtain ⟨K₂, hK₂, -⟩ := hz₂
            have len : va.length = vb.length :=
              Option.some.inj ((stepAt_inr hK₁).1.symm.trans (stepAt_inr hK₂).1)
            rw [len] at check₁
            exact absurd (congrArg Sum.inr (check₁.symm.trans check₂)) hab
          next => cases hz₂
      next => cases hz₁

end Replay

section Sites

variable [Add F] [Zero F] {r c : ℕ}

/-- The transcript `tr` plays on `O` to the draw `K` at the sponge state `st`, and after the
elements that the rate still holds and `j` more rates of the draw the block is `x`; the calls of
the play and of those rates are among the pairs `h`. -/
def Site (g : Game α) (cod : Codec F g) (tag : Fin c → F) (h : List (Block F r c × Block F r c))
    (O : Block F r c → Block F r c) (tr : List (Item F)) (K : Node α F) (st : DState F r c)
    (j : ℕ) (x : Block F r c) : Prop :=
  ∃ T len, play g cod tag O tr = some (K, st, T) ∧ drawLen K.1 K.2 = some len ∧
    (Duplex.rest st).length + j * r < len ∧
    (∀ e ∈ T ++ (Duplex.squeeze st ((Duplex.rest st).length + j * r)).trace O, e ∈ h) ∧
    ((Duplex.squeeze st ((Duplex.rest st).length + j * r)).run O).2.block = x

variable {g : Game α} {cod : Codec F g} {tag : Fin c → F} {h : List (Block F r c × Block F r c)}
  {O : Block F r c → Block F r c}

/-- A longer squeeze from a site calls at the site's block, so its calls are not among the pairs
when they do not answer the block. -/
theorem Site.not_extends (hr : 0 < r) {tr : List (Item F)}
    {K : Node α F} {st : DState F r c} {j : ℕ} {x : Block F r c}
    (site : Site g cod tag h O tr K st j x) (hx : x ∉ h.map Prod.fst) {n : ℕ}
    (hn : (Duplex.rest st).length + j * r < n)
    (sub : ∀ e ∈ (Duplex.squeeze st n).trace O, e ∈ h) : False := by
  obtain ⟨T, len, hplay, hlen, -, -, rfl⟩ := site
  have mem := Duplex.mem_squeeze_trace_of_rest_lt O hr st hn
  exact hx (List.mem_map.mpr ⟨_, sub _ mem, rfl⟩)

/-- No play among the pairs goes on past a site whose block they do not answer. -/
theorem Site.not_strict_prefix (hr : 0 < r) {tr : List (Item F)}
    {K : Node α F} {st : DState F r c} {j : ℕ} {x : Block F r c}
    (site : Site g cod tag h O tr K st j x) (hx : x ∉ h.map Prod.fst) {it : Item F}
    {rest : List (Item F)} {s : PlayState α F r c}
    (longer : play g cod tag O (tr ++ it :: rest) = some s) (sub : ∀ e ∈ s.2.2, e ∈ h) :
    False := by
  obtain ⟨T, len, hplay, hlen, lt, -, -⟩ := id site
  obtain ⟨y, hy, hfold⟩ := play_append longer
  obtain rfl : (K, st, T) = y := Option.some.inj (hplay.symm.trans hy)
  simp only [List.foldlM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff] at hfold
  obtain ⟨z, hz, hrest⟩ := hfold
  have calls := foldlM_playStep_calls hrest
  cases it with
  | inl v =>
    simp only [playStep, Option.map_eq_some_iff] at hz
    obtain ⟨K', hK', -⟩ := hz
    rw [stepAt_inl hK'] at hlen
    cases hlen
  | inr v =>
    simp only [playStep] at hz
    split at hz
    next =>
      simp only [Option.map_eq_some_iff] at hz
      obtain ⟨K', hK', rfl⟩ := hz
      obtain rfl : v.length = len := Option.some.inj ((stepAt_inr hK').1.symm.trans hlen)
      exact site.not_extends hr hx lt fun e he =>
        sub e (calls.subset (List.mem_append_right _ he))
    next => cases hz

end Sites

section Unique

variable [AddCommGroup F] [DecidableEq F] {r c : ℕ} {g : Game α} {cod : Codec F g}
  {tag : Fin c → F} {h : List (Block F r c × Block F r c)} {O : Block F r c → Block F r c}

/-- **A state names one site.** Where chains are unique among the pairs `h`, a state that `h` does
not answer is the block of at most one site: one transcript, and one number of rates of its
draw. -/
theorem Site.unique {roots : Finset (Fin c → F)} (htag : tag ∈ roots)
    (hu : ChainsUnique roots h) (hr : 0 < r) {x : Block F r c}
    (hx : x ∉ h.map Prod.fst) {tr₁ tr₂ : List (Item F)} {K₁ K₂ : Node α F}
    {st₁ st₂ : DState F r c} {j₁ j₂ : ℕ} (s₁ : Site g cod tag h O tr₁ K₁ st₁ j₁ x)
    (s₂ : Site g cod tag h O tr₂ K₂ st₂ j₂ x) : tr₁ = tr₂ ∧ j₁ = j₂ := by
  obtain ⟨T₁, len₁, p₁, l₁, lt₁, sub₁, e₁⟩ := id s₁
  obtain ⟨T₂, len₂, p₂, l₂, lt₂, sub₂, e₂⟩ := id s₂
  have run₁ := play_run p₁
  have run₂ := play_run p₂
  have same : Duplex.blocks (r := r) tag
        (tr₁.map Item.op ++ [.squeeze ((Duplex.rest st₁).length + j₁ * r)]) =
      Duplex.blocks tag (tr₂.map Item.op ++ [.squeeze ((Duplex.rest st₂).length + j₂ * r)]) := by
    refine Duplex.blocks_eq_of_block_eq (O := O) htag hu ?_ ?_ ?_
    · rw [Duplex.callsOf_concat_squeeze, ← run₁.1, ← run₁.2]
      exact sub₁
    · rw [Duplex.callsOf_concat_squeeze, ← run₂.1, ← run₂.2]
      exact sub₂
    · rw [Duplex.endState_concat_squeeze, Duplex.endState_concat_squeeze, ← run₁.1, ← run₂.1,
        e₁, e₂]
  have later : ∀ {tr : List (Item F)} {K : Node α F} {st : DState F r c} {j j' : ℕ},
      Site g cod tag h O tr K st j x → j < j' →
        (∀ e ∈ (Duplex.squeeze st ((Duplex.rest st).length + j' * r)).trace O, e ∈ h) → False :=
    fun site lt sub => site.not_extends hr hx
      (Nat.add_lt_add_left (Nat.mul_lt_mul_of_pos_right lt hr) _) sub
  rcases play_prefix_or_diverged p₁ p₂ with pre | pre | div
  · obtain ⟨t, rfl⟩ := pre
    cases t with
    | nil =>
      rw [List.append_nil] at p₂ ⊢
      obtain ⟨-, rfl, -⟩ : K₁ = K₂ ∧ st₁ = st₂ ∧ T₁ = T₂ := by
        simpa using Option.some.inj (p₁.symm.trans p₂)
      refine ⟨rfl, ?_⟩
      rcases lt_trichotomy j₁ j₂ with lt | eq | gt
      · exact (later s₁ lt fun e he => sub₂ e (List.mem_append_right _ he)).elim
      · exact eq
      · exact (later s₂ gt fun e he => sub₁ e (List.mem_append_right _ he)).elim
    | cons it rest =>
      exact (s₁.not_strict_prefix hr hx p₂ fun e he =>
        sub₂ e (List.mem_append_left _ he)).elim
  · obtain ⟨t, rfl⟩ := pre
    cases t with
    | nil =>
      rw [List.append_nil] at p₁ ⊢
      obtain ⟨-, rfl, -⟩ : K₁ = K₂ ∧ st₁ = st₂ ∧ T₁ = T₂ := by
        simpa using Option.some.inj (p₁.symm.trans p₂)
      refine ⟨rfl, ?_⟩
      rcases lt_trichotomy j₁ j₂ with lt | eq | gt
      · exact (later s₁ lt fun e he => sub₂ e (List.mem_append_right _ he)).elim
      · exact eq
      · exact (later s₂ gt fun e he => sub₁ e (List.mem_append_right _ he)).elim
    | cons it rest =>
      exact (s₂.not_strict_prefix hr hx p₁ fun e he =>
        sub₁ e (List.mem_append_left _ he)).elim
  · exact absurd same (Duplex.blocks_ne_of_diverged hr tag (div.append _ _))

end Unique

end ProtogaLattice.Compression.Game
