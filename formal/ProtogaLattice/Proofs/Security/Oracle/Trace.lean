import ProtogaLattice.Proofs.Transcript.Duplex.Capacity

/-!
# Traces of a permutation's queries, and the backtracking and lookahead of a sponge's calls

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, the permutation
step. Chiesa and Orrù (ePrint 2025/536, sections 5.1 to 5.3) read a prover's query-answer trace to
translate it into a prover against a random oracle. BackTrack follows a permutation input back
through the trace to the sponge's start and recovers what was absorbed; LookAhead follows outputs
forwards and recovers what was squeezed. Their bad events (section 5.6) make both unambiguous. The
states here are `R × C`, and v1's sponges start from fixed capacities, the roots, in place of the
paper's `h` oracle.

* `OracleComp.trace A O`: the queries and answers of the run on the table `O`, oldest first.
  `known h tr`: the input-output pairs known after the permutation trace `tr`, newest first.
* `OracleComp.eq_of_mem_trace`, `OracleComp.run_eq_of_trace`: every entry of a trace is a query
  with the table's answer, and a run depends on the table through the answers of its trace alone.
* `TraceEscapes esc h tr`: some entry of `tr` that the pairs before it do not answer has its
  answer in its escape set. On a run it is `PermEscapes` (`permEscapes_iff_traceEscapes`), so
  `capCollision_le` bounds the capacity collisions of the trace, the bad event `E` of section 5.6
  with the roots for `h`.
* `BTChain roots P s ch`: pairs of `P`, newest first, that lead back from the state `s` to a root
  (the paper's Definition 5.3). `chainRoot` and `chainBlocks` read off the root and, in DR-008's
  adding mode, the blocks added before each call. `backTrack roots P s` returns them for the only
  chain, `err` for two.
* `LAMax P L s ch`: a maximal chain of at most `L` pairs forwards from `s` (section 5.3).
  `lookAhead P L s` returns its outputs' rates, `err` for two.
* `chainsUnique_known`: on a trace of a permutation with no capacity collision, every state has at
  most one chain after every prefix (the paper's Claim 5.19 with Lemma 5.14). `BackTrackStable`:
  along a trace BackTrack never errs and keeps what it finds as the trace grows, what Lemma 5.16 is
  for; it holds on such a trace (`backTrackStable_of_not_traceEscapes`), so on a run it fails only
  where `capCollision_le` counts (`permEscapes_of_not_backTrackStable`). `lookAhead_ne_err`:
  LookAhead never errs on pairs of one permutation (Claim 5.20).

The paper's chains also exclude loops and are maximal, which its search needs to stop. Here a chain
is a relation, and the uniqueness holds without either condition. The paper's Lemma 5.10 needs
`p⁻¹` to answer a known output with its known input, which a permutation does; the theorems here
take the trace to agree with one permutation.
-/

namespace ProtogaLattice.RoK

open Finset Equiv PermQuery

universe u

namespace OracleComp

variable {T F α β : Type*}

/-- The queries and their answers on the run against the table `O`, oldest first. -/
def trace : OracleComp T F α → (T → F) → List (T × F)
  | .pure _, _ => []
  | .query t k, O => (t, O t) :: (k (O t)).trace O

theorem trace_bind (A : OracleComp T F α) (f : α → OracleComp T F β) (O : T → F) :
    (A.bind f).trace O = A.trace O ++ (f (A.run O)).trace O := by
  induction A with
  | pure a => rfl
  | query t k ih => exact congrArg ((t, O t) :: ·) (ih (O t))

@[simp] theorem trace_map {α β : Type u} (f : α → β) (A : OracleComp T F α) (O : T → F) :
    (f <$> A).trace O = A.trace O :=
  (trace_bind A _ O).trans (List.append_nil _)

@[simp] theorem trace_ask (t : T) (O : T → F) : (ask t).trace O = [(t, O t)] :=
  rfl

@[simp] theorem trace_pure {α : Type u} (a : α) (O : T → F) :
    (pure a : OracleComp T F α).trace O = [] :=
  rfl

theorem trace_mapQuery {T' : Type*} (f : T → T') (A : OracleComp T F α) (O : T' → F) :
    (A.mapQuery f).trace O = (A.trace (O ∘ f)).map fun e => (f e.1, e.2) := by
  induction A with
  | pure a => rfl
  | query t k ih => exact congrArg ((f t, O (f t)) :: ·) (ih (O (f t)))

theorem QueryBound.mapQuery {T' : Type*} (f : T → T') {A : OracleComp T F α} {Q : ℕ}
    (h : A.QueryBound Q) : (A.mapQuery f).QueryBound Q := by
  induction h with
  | pure a Q => exact .pure a Q
  | query _ ih => exact .query ih

/-- Every entry of a trace is a query and the table's answer. -/
theorem eq_of_mem_trace {A : OracleComp T F α} {O : T → F} {e : T × F} (he : e ∈ A.trace O) :
    e.2 = O e.1 := by
  induction A with
  | pure a => simp [trace] at he
  | query t k ih =>
    rcases List.mem_cons.mp he with rfl | he
    · rfl
    · exact ih (O t) he

/-- A run depends on the table through the answers of its trace alone: a table that gives every
query of the trace on `O` the same answer gives the same result. -/
theorem run_eq_of_trace {A : OracleComp T F α} {O O' : T → F}
    (h : ∀ e ∈ A.trace O, O' e.1 = e.2) : A.run O' = A.run O := by
  induction A with
  | pure a => rfl
  | query t k ih =>
    have ht : O' t = O t := h (t, O t) (List.mem_cons_self ..)
    show (k (O' t)).run O' = (k (O t)).run O
    rw [ht]
    exact ih (O t) fun e he => h e (List.mem_cons_of_mem _ he)

end OracleComp

/-! ## Traces of a permutation -/

section Trace

variable {S α : Type*}

/-- The pairs known after the entries of the permutation trace `tr`, newest first, from `h`. -/
def known (h : List (S × S)) (tr : List (PermQuery S × S)) : List (S × S) :=
  tr.foldl (fun h e => reveal e.1 e.2 :: h) h

theorem known_append (h : List (S × S)) (tr₁ tr₂ : List (PermQuery S × S)) :
    known h (tr₁ ++ tr₂) = known (known h tr₁) tr₂ :=
  List.foldl_append

theorem mem_known {h : List (S × S)} {tr : List (PermQuery S × S)} {p : S × S} :
    p ∈ known h tr ↔ p ∈ h ∨ ∃ e ∈ tr, reveal e.1 e.2 = p := by
  induction tr generalizing h with
  | nil => simp [known]
  | cons e tr ih =>
    show p ∈ known (reveal e.1 e.2 :: h) tr ↔ _
    rw [ih]
    simp only [List.mem_cons]
    constructor
    · rintro ((hp | hp) | ⟨x, hx, hp⟩)
      · exact Or.inr ⟨e, Or.inl rfl, hp.symm⟩
      · exact Or.inl hp
      · exact Or.inr ⟨x, Or.inr hx, hp⟩
    · rintro (hp | ⟨x, rfl | hx, hp⟩)
      · exact Or.inl (Or.inr hp)
      · exact Or.inl (Or.inl hp.symm)
      · exact Or.inr ⟨x, hx, hp⟩

/-- The pairs known after a prefix of a trace are known after the whole trace. -/
theorem mem_known_append {h : List (S × S)} {tr₁ tr₂ : List (PermQuery S × S)} {p : S × S}
    (hp : p ∈ known h tr₁) : p ∈ known h (tr₁ ++ tr₂) := by
  rw [known_append, mem_known]
  exact Or.inl hp

/-- Some entry of the trace `tr`, oldest first, that the pairs before it (`h`, newest first) do not
answer has its answer in its escape set. -/
def TraceEscapes (esc : List (S × S) → PermQuery S → Finset S) :
    List (S × S) → List (PermQuery S × S) → Prop
  | _, [] => False
  | h, (t, u) :: tr => (¬ Known h t ∧ u ∈ esc h t) ∨ TraceEscapes esc (reveal t u :: h) tr

theorem traceEscapes_append (esc : List (S × S) → PermQuery S → Finset S) (h : List (S × S))
    (tr₁ tr₂ : List (PermQuery S × S)) :
    TraceEscapes esc h (tr₁ ++ tr₂) ↔
      TraceEscapes esc h tr₁ ∨ TraceEscapes esc (known h tr₁) tr₂ := by
  induction tr₁ generalizing h with
  | nil => simp [TraceEscapes, known]
  | cons e tr₁ ih =>
    obtain ⟨t, u⟩ := e
    simp only [List.cons_append, TraceEscapes, ih]
    exact or_assoc.symm

/-- A computation escapes on `σ` exactly when its trace does. -/
theorem permEscapes_iff_traceEscapes (esc : List (S × S) → PermQuery S → Finset S)
    (A : OracleComp (PermQuery S) S α) (h : List (S × S)) (σ : Perm S) :
    PermEscapes esc A h σ ↔ TraceEscapes esc h (A.trace (answer σ)) := by
  induction A generalizing h with
  | pure a => exact Iff.rfl
  | query t k ih =>
    simp only [PermEscapes, OracleComp.trace, TraceEscapes]
    rw [ih]

/-- Pairs that agree with `σ` still agree after a trace of `σ`'s answers. -/
theorem agrees_known {σ : Perm S} {h : List (S × S)} {tr : List (PermQuery S × S)}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) (hh : Agrees σ h) : Agrees σ (known h tr) := by
  induction tr generalizing h with
  | nil => exact hh
  | cons e tr ih =>
    refine ih (fun e' he' => htr e' (List.mem_cons_of_mem _ he')) ?_
    exact agrees_reveal_cons.mpr ⟨hh, (htr e (List.mem_cons_self ..)).symm⟩

/-- A query the pairs answer reveals a pair they hold. -/
theorem reveal_mem_of_known {σ : Perm S} {h : List (S × S)} (hh : Agrees σ h) {t : PermQuery S}
    (ht : Known h t) : reveal t (answer σ t) ∈ h := by
  cases t with
  | inl x =>
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp ht
    simpa [reveal, answer, hh p hp] using hp
  | inr y =>
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp ht
    have : σ.symm p.2 = p.1 := (Equiv.symm_apply_eq σ).mpr (hh p hp).symm
    simpa [reveal, answer, this] using hp

end Trace

/-! ## Searches -/

/-- The outcome of a search: no candidate, two different ones, or the only one. -/
inductive Search (β : Type*)
  | none
  | err
  | found (b : β)

namespace Search

variable {β γ : Type*}

/-- The outcome with its candidate mapped. -/
def map (f : β → γ) : Search β → Search γ
  | .none => .none
  | .err => .err
  | .found b => .found (f b)

theorem map_ne_err {s : Search β} (f : β → γ) (h : s ≠ .err) : s.map f ≠ .err := by
  cases s <;> simp_all [map]

theorem eq_found_of_map {s : Search β} {f : β → γ} {c : γ} (h : s.map f = .found c) :
    ∃ b, s = .found b ∧ f b = c := by
  cases s <;> simp_all [map]

end Search

open Classical in
/-- Search the candidates that satisfy `p`. -/
noncomputable def search {β : Type*} (p : β → Prop) : Search β :=
  if ∃ x y, p x ∧ p y ∧ x ≠ y then .err else if h : ∃ x, p x then .found h.choose else .none

theorem search_eq_found {β : Type*} {p : β → Prop} (hu : ∀ x y, p x → p y → x = y) {b : β}
    (hb : p b) : search p = .found b := by
  unfold search
  split_ifs with h2 h1
  · obtain ⟨x, y, hx, hy, hne⟩ := h2
    exact absurd (hu x y hx hy) hne
  · rw [hu _ _ h1.choose_spec hb]
  · exact absurd ⟨b, hb⟩ h1

theorem search_ne_err {β : Type*} {p : β → Prop} (hu : ∀ x y, p x → p y → x = y) :
    search p ≠ .err := by
  unfold search
  split_ifs with h2
  · obtain ⟨x, y, hx, hy, hne⟩ := h2
    exact absurd (hu x y hx hy) hne
  all_goals simp

theorem of_search_eq_found {β : Type*} {p : β → Prop} {b : β} (h : search p = .found b) : p b := by
  unfold search at h
  split_ifs at h with h2 h1
  cases h
  exact h1.choose_spec

/-! ## Backtracking -/

section Chains

variable {R C : Type*}

/-- A backtracking chain to the state `s` among the pairs `P` (the paper's Definition 5.3, with
root capacities for its `h` oracle): pairs, newest first, the newest with an output of `s`'s
capacity, each one's input reached by the rest, and the oldest one's input, or `s` if there is
none, of a root capacity. -/
def BTChain (roots : Finset C) (P : List ((R × C) × (R × C))) :
    R × C → List ((R × C) × (R × C)) → Prop
  | s, [] => s.2 ∈ roots
  | s, p :: ch => p ∈ P ∧ p.2.2 = s.2 ∧ BTChain roots P p.1 ch

/-- The capacity a chain to `s` starts from. -/
def chainRoot : R × C → List ((R × C) × (R × C)) → C
  | s, [] => s.2
  | _, p :: ch => chainRoot p.1 ch

/-- The blocks added before each call of a chain to `s` in the adding mode, newest first: `s`'s
rate minus the newest output's, each input's rate minus the output before it, and the oldest
input's rate. -/
def chainBlocks [Sub R] : R × C → List ((R × C) × (R × C)) → List R
  | s, [] => [s.1]
  | s, p :: ch => (s.1 - p.2.1) :: chainBlocks p.1 ch

/-- Every state has at most one backtracking chain among `P`. -/
def ChainsUnique (roots : Finset C) (P : List ((R × C) × (R × C))) : Prop :=
  ∀ s ch₁ ch₂, BTChain roots P s ch₁ → BTChain roots P s ch₂ → ch₁ = ch₂

/-- BackTrack (the paper's section 5.2) in the adding mode: the root and the blocks of the only
chain to `s` among `P`, `err` if there are two, and `none` if there is none. -/
noncomputable def backTrack [Sub R] (roots : Finset C) (P : List ((R × C) × (R × C)))
    (s : R × C) : Search (C × List R) :=
  (search (BTChain roots P s)).map fun ch => (chainRoot s ch, chainBlocks s ch)

variable {roots : Finset C} {P P' : List ((R × C) × (R × C))}

theorem btChain_cap {s s' : R × C} (hs : s.2 = s'.2) {ch : List ((R × C) × (R × C))} :
    BTChain roots P s ch ↔ BTChain roots P s' ch := by
  cases ch <;> simp [BTChain, hs]

theorem btChain_mono (hP : ∀ p ∈ P, p ∈ P') :
    ∀ {s : R × C} {ch : List ((R × C) × (R × C))}, BTChain roots P s ch → BTChain roots P' s ch
  | _, [], h => h
  | _, _ :: _, ⟨hp, hcap, h⟩ => ⟨hP _ hp, hcap, btChain_mono hP h⟩

theorem chainsUnique_cons_of_mem {p : (R × C) × (R × C)} (hp : p ∈ P)
    (hu : ChainsUnique roots P) : ChainsUnique roots (p :: P) := by
  have hmono : ∀ q ∈ p :: P, q ∈ P := fun q hq => by
    rcases List.mem_cons.mp hq with rfl | hq
    · exact hp
    · exact hq
  exact fun s _ _ h₁ h₂ => hu s _ _ (btChain_mono hmono h₁) (btChain_mono hmono h₂)

/-- A pair whose output capacity is new, no root, not its input's and no capacity of `P`'s pairs,
ends a chain among `p :: P` only to a state of that capacity, and is in no other. -/
theorem btChain_cons_newOut {p : (R × C) × (R × C)} (hroot : p.2.2 ∉ roots)
    (hself : p.1.2 ≠ p.2.2) (hP : ∀ q ∈ P, q.1.2 ≠ p.2.2 ∧ q.2.2 ≠ p.2.2)
    {s : R × C} {ch : List ((R × C) × (R × C))} (h : BTChain roots (p :: P) s ch) :
    (s.2 ≠ p.2.2 → BTChain roots P s ch) ∧
      (s.2 = p.2.2 → ∃ ch', ch = p :: ch' ∧ BTChain roots P p.1 ch') := by
  have hold : ∀ (ch : List ((R × C) × (R × C))) (s : R × C),
      BTChain roots (p :: P) s ch → s.2 ≠ p.2.2 → BTChain roots P s ch := by
    intro ch
    induction ch with
    | nil => exact fun _ h _ => h
    | cons q ch ih =>
      rintro s ⟨hq, hqs, hrest⟩ hne
      have hqP : q ∈ P := by
        rcases List.mem_cons.mp hq with rfl | hq
        · exact absurd hqs.symm hne
        · exact hq
      exact ⟨hqP, hqs, ih q.1 hrest (hP q hqP).1⟩
  refine ⟨hold ch s h, fun hs => ?_⟩
  cases ch with
  | nil => exact absurd (hs ▸ (h : s.2 ∈ roots)) hroot
  | cons q ch =>
    obtain ⟨hq, hqs, hrest⟩ := h
    by_cases hqP : q ∈ P
    · exact absurd (hqs.trans hs) (hP q hqP).2
    · obtain rfl : q = p := (List.mem_cons.mp hq).resolve_right hqP
      exact ⟨ch, rfl, hold ch q.1 hrest hself⟩

/-- A pair whose input capacity is new, no root, not its output's and no capacity of `P`'s pairs,
is in no chain among `p :: P`. -/
theorem btChain_cons_newIn {p : (R × C) × (R × C)} (hroot : p.1.2 ∉ roots)
    (hself : p.1.2 ≠ p.2.2) (hP : ∀ q ∈ P, q.1.2 ≠ p.1.2 ∧ q.2.2 ≠ p.1.2) :
    ∀ {s : R × C} {ch : List ((R × C) × (R × C))},
      BTChain roots (p :: P) s ch → BTChain roots P s ch := by
  have hnone : ∀ (ch : List ((R × C) × (R × C))) (s : R × C), s.2 = p.1.2 →
      ¬ BTChain roots (p :: P) s ch := by
    intro ch
    induction ch with
    | nil => exact fun s hs h => hroot (hs ▸ (h : s.2 ∈ roots))
    | cons q ch _ =>
      rintro s hs ⟨hq, hqs, -⟩
      rcases List.mem_cons.mp hq with rfl | hq
      · exact hself (hqs.trans hs).symm
      · exact (hP q hq).2 (hqs.trans hs)
  intro s ch
  induction ch generalizing s with
  | nil => exact id
  | cons q ch ih =>
    rintro ⟨hq, hqs, hrest⟩
    rcases List.mem_cons.mp hq with rfl | hq
    · exact absurd hrest (hnone ch q.1 rfl)
    · exact ⟨hq, hqs, ih hrest⟩

theorem chainsUnique_cons_newOut {p : (R × C) × (R × C)} (hroot : p.2.2 ∉ roots)
    (hself : p.1.2 ≠ p.2.2) (hP : ∀ q ∈ P, q.1.2 ≠ p.2.2 ∧ q.2.2 ≠ p.2.2)
    (hu : ChainsUnique roots P) : ChainsUnique roots (p :: P) := by
  intro s ch₁ ch₂ h₁ h₂
  have k₁ := btChain_cons_newOut hroot hself hP h₁
  have k₂ := btChain_cons_newOut hroot hself hP h₂
  by_cases hs : s.2 = p.2.2
  · obtain ⟨c₁, rfl, hc₁⟩ := k₁.2 hs
    obtain ⟨c₂, rfl, hc₂⟩ := k₂.2 hs
    rw [hu _ _ _ hc₁ hc₂]
  · exact hu s _ _ (k₁.1 hs) (k₂.1 hs)

theorem chainsUnique_cons_newIn {p : (R × C) × (R × C)} (hroot : p.1.2 ∉ roots)
    (hself : p.1.2 ≠ p.2.2) (hP : ∀ q ∈ P, q.1.2 ≠ p.1.2 ∧ q.2.2 ≠ p.1.2)
    (hu : ChainsUnique roots P) : ChainsUnique roots (p :: P) :=
  fun s _ _ h₁ h₂ => hu s _ _ (btChain_cons_newIn hroot hself hP h₁)
    (btChain_cons_newIn hroot hself hP h₂)

theorem chainsUnique_nil : ChainsUnique roots ([] : List ((R × C) × (R × C))) := by
  intro s ch₁ ch₂ h₁ h₂
  cases ch₁ with
  | cons p _ => exact absurd h₁.1 (List.not_mem_nil)
  | nil =>
    cases ch₂ with
    | nil => rfl
    | cons p _ => exact absurd h₂.1 (List.not_mem_nil)

theorem backTrack_eq_found [Sub R] (hu : ChainsUnique roots P) {s : R × C}
    {ch : List ((R × C) × (R × C))} (hch : BTChain roots P s ch) :
    backTrack roots P s = .found (chainRoot s ch, chainBlocks s ch) := by
  rw [backTrack, search_eq_found (hu s) hch]
  rfl

theorem backTrack_ne_err [Sub R] (hu : ChainsUnique roots P) (s : R × C) :
    backTrack roots P s ≠ .err :=
  Search.map_ne_err _ (search_ne_err (hu s))

/-- A result BackTrack finds stays when pairs are added, while chains stay unique. -/
theorem backTrack_mono [Sub R] (hP : ∀ p ∈ P, p ∈ P') (hu : ChainsUnique roots P') {s : R × C}
    {x : C × List R} (h : backTrack roots P s = .found x) : backTrack roots P' s = .found x := by
  obtain ⟨ch, hch, rfl⟩ := Search.eq_found_of_map h
  exact backTrack_eq_found hu (btChain_mono hP (of_search_eq_found hch))

/-! ## Unique chains on a trace with no capacity collision -/

variable [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C]

omit [Fintype R] [Fintype C] in
/-- A capacity outside `knownCaps` is no root, not the one the query names, and no capacity of the
pairs, when they agree with a permutation. -/
theorem not_mem_knownCaps {σ : Perm (R × C)} {h : List ((R × C) × (R × C))} (hh : Agrees σ h)
    {t : PermQuery (R × C)} {c : C} (hc : c ∉ knownCaps roots h t) :
    c ∉ roots ∧ c ≠ t.cap ∧ ∀ q ∈ h, q.1.2 ≠ c ∧ q.2.2 ≠ c := by
  have hin : ∀ q ∈ h, q.1 ∈ dom h := fun q hq => by
    simp only [dom, List.mem_toFinset, List.mem_map]
    exact ⟨q, hq, rfl⟩
  refine ⟨fun hr => hc ?_, fun ht => hc ?_, fun q hq => ⟨fun h1 => hc ?_, fun h2 => hc ?_⟩⟩
  · simp [knownCaps, hr]
  · simp [knownCaps, ht]
  · simp only [knownCaps, mem_union, mem_image]
    exact Or.inl (Or.inl ⟨q.1, hin q hq, h1⟩)
  · have hlook : lookup h q.1 = q.2 := by
      rw [← (agrees_iff_eqOn hh σ).mp hh q.1 (hin q hq), hh q hq]
    simp only [knownCaps, mem_union, mem_image]
    exact Or.inl (Or.inr ⟨q.2, ⟨q.1, hin q hq, hlook⟩, h2⟩)

/-- **Unique chains** (the paper's Claim 5.19, with Lemma 5.14). After a trace of the permutation
`σ` in which no entry the earlier pairs do not answer has an answer of a known capacity, every
state has at most one backtracking chain. A fresh forward answer's capacity is new, so its pair can
only end a chain; a fresh backward answer's capacity is new, so its pair is in none. -/
theorem chainsUnique_known {σ : Perm (R × C)} :
    ∀ {h : List ((R × C) × (R × C))} {tr : List (PermQuery (R × C) × (R × C))},
      (∀ e ∈ tr, e.2 = answer σ e.1) → Agrees σ h → ChainsUnique roots h →
        ¬ TraceEscapes (capEsc roots) h tr → ChainsUnique roots (known h tr)
  | _, [], _, _, hu, _ => hu
  | h, (t, u) :: tr, htr, hh, hu, hE => by
    have hu' : u = answer σ t := htr (t, u) (List.mem_cons_self ..)
    subst hu'
    simp only [TraceEscapes, not_or] at hE
    show ChainsUnique roots (known (reveal t (answer σ t) :: h) tr)
    refine chainsUnique_known (h := reveal t (answer σ t) :: h) (tr := tr)
      (fun e he => htr e (List.mem_cons_of_mem _ he)) (agrees_reveal_cons.mpr ⟨hh, rfl⟩) ?_ hE.2
    by_cases hk : Known h t
    · exact chainsUnique_cons_of_mem (reveal_mem_of_known hh hk) hu
    · have hc : (answer σ t).2 ∉ knownCaps roots h t := fun hm =>
        hE.1 ⟨hk, by simp [capEsc, hm]⟩
      obtain ⟨hr, hcap, hP⟩ := not_mem_knownCaps hh hc
      cases t with
      | inl x => exact chainsUnique_cons_newOut hr (Ne.symm hcap) hP hu
      | inr y => exact chainsUnique_cons_newIn hr hcap hP hu

/-- With no capacity collision on the trace of `σ`, chains are unique after every prefix. -/
theorem chainsUnique_known_take {σ : Perm (R × C)} {tr : List (PermQuery (R × C) × (R × C))}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) (hE : ¬ TraceEscapes (capEsc roots) [] tr) (j : ℕ) :
    ChainsUnique roots (known [] (tr.take j)) := by
  have hE' : ¬ TraceEscapes (capEsc roots) [] (tr.take j) := fun h =>
    hE (by rw [← List.take_append_drop j tr, traceEscapes_append]; exact Or.inl h)
  exact chainsUnique_known (fun e he => htr e (List.mem_of_mem_take he)) (by simp [Agrees])
    chainsUnique_nil hE'

/-- **BackTrack along a trace** (Claim 5.19, and the role of Lemma 5.16). On a trace of `σ` with no
capacity collision, BackTrack never errs after any prefix, and a result it finds after a prefix is
the one it finds after every longer prefix. -/
theorem backTrack_known_append {σ : Perm (R × C)} {tr : List (PermQuery (R × C) × (R × C))}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) (hE : ¬ TraceEscapes (capEsc roots) [] tr)
    [Sub R] (s : R × C) :
    (∀ j, backTrack roots (known [] (tr.take j)) s ≠ .err) ∧
      ∀ j j' x, j ≤ j' → backTrack roots (known [] (tr.take j)) s = .found x →
        backTrack roots (known [] (tr.take j')) s = .found x := by
  refine ⟨fun j => backTrack_ne_err (chainsUnique_known_take htr hE j) s, fun j j' x hj h => ?_⟩
  refine backTrack_mono (fun p hp => ?_) (chainsUnique_known_take htr hE j') h
  have hpre : tr.take j = (tr.take j').take j := by rw [List.take_take, Nat.min_eq_left hj]
  rw [hpre] at hp
  rw [← List.take_append_drop j (tr.take j')]
  exact mem_known_append hp

omit [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C] in
/-- Along the trace `tr`, BackTrack never errs, and a result it finds after a prefix is the one it
finds after every longer prefix. -/
def BackTrackStable [Sub R] (roots : Finset C) (tr : List (PermQuery (R × C) × (R × C))) : Prop :=
  ∀ s j, backTrack roots (known [] (tr.take j)) s ≠ .err ∧
    ∀ j' x, j ≤ j' → backTrack roots (known [] (tr.take j)) s = .found x →
      backTrack roots (known [] (tr.take j')) s = .found x

theorem backTrackStable_of_not_traceEscapes [Sub R] {σ : Perm (R × C)}
    {tr : List (PermQuery (R × C) × (R × C))} (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (capEsc roots) [] tr) : BackTrackStable roots tr :=
  fun s j => ⟨(backTrack_known_append htr hE s).1 j,
    fun j' x hj hx => (backTrack_known_append htr hE s).2 j j' x hj hx⟩

/-- BackTrack is stable along the trace of a computation on `σ` unless the computation draws a
fresh answer of a known capacity, the event `capCollision_le` bounds. -/
theorem permEscapes_of_not_backTrackStable [Sub R] {α : Type*} {σ : Perm (R × C)}
    {A : OracleComp (PermQuery (R × C)) (R × C) α}
    (h : ¬ BackTrackStable roots (A.trace (answer σ))) : PermEscapes (capEsc roots) A [] σ := by
  rw [permEscapes_iff_traceEscapes]
  exact not_not.mp fun hE =>
    h (backTrackStable_of_not_traceEscapes (fun _ he => OracleComp.eq_of_mem_trace he) hE)

end Chains

/-! ## Lookahead -/

section LookAhead

variable {S : Type*}

/-- A lookahead chain from `s` among the pairs `P` (the paper's section 5.3): pairs, oldest first,
the first from `s` and each next from the previous output. -/
def LAChain (P : List (S × S)) : S → List (S × S) → Prop
  | _, [] => True
  | s, p :: ch => p.1 = s ∧ p ∈ P ∧ LAChain P p.2 ch

/-- The last output of a lookahead chain from `s`, or `s` for the empty chain. -/
def laEnd : S → List (S × S) → S
  | s, [] => s
  | _, p :: ch => laEnd p.2 ch

/-- A lookahead chain of at most `L` pairs that stops early only where `P` has no pair from its
end. -/
def LAMax (P : List (S × S)) (L : ℕ) (s : S) (ch : List (S × S)) : Prop :=
  LAChain P s ch ∧ ch.length ≤ L ∧ (ch.length < L → ∀ y, (laEnd s ch, y) ∉ P)

/-- Pairs that give each input at most one output. -/
def Functional (P : List (S × S)) : Prop :=
  ∀ x y y', (x, y) ∈ P → (x, y') ∈ P → y = y'

theorem functional_of_agrees {σ : Perm S} {P : List (S × S)} (hP : Agrees σ P) : Functional P :=
  fun _ _ _ h h' => (hP _ h).symm.trans (hP _ h')

/-- **Unique lookahead** (the paper's Claim 5.20). On pairs that give each input at most one
output, a state has at most one maximal lookahead chain for each bound on its length. -/
theorem laMax_unique {P : List (S × S)} (hP : Functional P) {L : ℕ} {s : S}
    {ch₁ ch₂ : List (S × S)} (h₁ : LAMax P L s ch₁) (h₂ : LAMax P L s ch₂) : ch₁ = ch₂ := by
  induction ch₁ generalizing L s ch₂ with
  | nil =>
    cases ch₂ with
    | nil => rfl
    | cons q ch₂ =>
      obtain ⟨⟨hq, hqP, -⟩, hlen, -⟩ := h₂
      have hq' : (s, q.2) ∈ P := by rw [← hq]; exact hqP
      exact absurd hq' (h₁.2.2 (by simp at hlen ⊢; omega) q.2)
  | cons p ch₁ ih =>
    cases ch₂ with
    | nil =>
      obtain ⟨⟨hp, hpP, -⟩, hlen, -⟩ := h₁
      have hp' : (s, p.2) ∈ P := by rw [← hp]; exact hpP
      exact absurd hp' (h₂.2.2 (by simp at hlen ⊢; omega) p.2)
    | cons q ch₂ =>
      obtain ⟨⟨hp, hpP, hc₁⟩, hl₁, hs₁⟩ := h₁
      obtain ⟨⟨hq, hqP, hc₂⟩, hl₂, hs₂⟩ := h₂
      have hp' : (s, p.2) ∈ P := by rw [← hp]; exact hpP
      have hq' : (s, q.2) ∈ P := by rw [← hq]; exact hqP
      obtain rfl : p = q := Prod.ext (hp.trans hq.symm) (hP s p.2 q.2 hp' hq')
      obtain ⟨L, rfl⟩ : ∃ L', L = L' + 1 := ⟨L - 1, by simp at hl₁; omega⟩
      rw [ih ⟨hc₁, by simpa using hl₁, fun h => hs₁ (by simpa using h)⟩
        ⟨hc₂, by simpa using hl₂, fun h => hs₂ (by simpa using h)⟩]

/-- LookAhead (the paper's section 5.3): the outputs' rates of the only maximal chain of at most
`L` pairs from `s`, `err` if there are two, and the empty list when no pair leaves `s`. The paper
then samples the rates of the blocks the chain lacks; that is its caller's step. -/
noncomputable def lookAhead {R C : Type*} (P : List ((R × C) × (R × C))) (L : ℕ) (s : R × C) :
    Search (List R) :=
  (search (LAMax P L s)).map fun ch => ch.map fun p => p.2.1

theorem lookAhead_ne_err {R C : Type*} {P : List ((R × C) × (R × C))} (hP : Functional P)
    (L : ℕ) (s : R × C) : lookAhead P L s ≠ .err :=
  Search.map_ne_err _ (search_ne_err fun _ _ h₁ h₂ => laMax_unique hP h₁ h₂)

/-- LookAhead never errs on the pairs known after a trace of one permutation. -/
theorem lookAhead_known_ne_err {R C : Type*} {σ : Perm (R × C)}
    {tr : List (PermQuery (R × C) × (R × C))} (htr : ∀ e ∈ tr, e.2 = answer σ e.1) (L : ℕ)
    (s : R × C) : lookAhead (known [] tr) L s ≠ .err :=
  lookAhead_ne_err (functional_of_agrees (agrees_known htr (by simp [Agrees]))) L s

end LookAhead

end ProtogaLattice.RoK
