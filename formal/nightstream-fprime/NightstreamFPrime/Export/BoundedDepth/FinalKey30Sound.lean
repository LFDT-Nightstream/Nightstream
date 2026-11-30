import NightstreamFPrime.Export.BoundedDepth.FinalKey30Join

/-! The law of the joined table of the final verifier over
`crates/ns-compress/artifacts/key30.aks` and the byte verifier of its Akita opening (SPEC.md
Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47, the paragraph
"Simulation").

- `overlayOn R g T V` is the table `T` with the answers `V` at the points `g d` for `d ∈ R`.
  `extendOn R fill V` is the table `V` on `R` and `fill` outside `R`. `expect_extendOn`: for a
  function that reads a uniform table only on `R`, the table on `R` is a uniform table of `R`.
- `expect_graft`: for a uniform table `T`, a value `P T` that reads `T` only on a set `A`, a map
  `g c` that is injective on a set `R c` and maps `R c` into the complement of `A`, and a
  function `F c` that reads a table only on `R c`: the table `T ∘ g (P T)` is a uniform table,
  independent of `P T`. With `P` the prefix of the stages before the batching root, `g` the
  addresses of the stages of the byte verifier after this prefix and `R` the addresses of the
  pages of the byte verifier, a byte table of the recording prover is the final table at these
  addresses.
- `joinAddress` is the key of the joined transcript for a key of the byte verifier: the messages
  of the prefix before the stage `s`, the message `merge` of the first page at the stage `s`, and
  the later pages. `rootMessage` keeps the data of the first page (the statement and the trace of
  the stage 0) and takes the cells and the nonce of the prefix. `joinPrefix` is the joined
  transcript. `joinAddress_trim_below`, `joinAddress_trim_above`, `joinAddress_outside`: the
  stage keys of a joined key.
- `stageKeys` are the keys of the stages of the byte verifier (`resolveAt_stageKeys`).
  `stageKeys30_eq`, `joinAddress_injOn30`: for a row of `key30.aks`, two keys of stages with the
  same later pages and the same data of the first page are equal, so the joined keys of one
  prefix are injective on them.
- `ran_of_root`: `Compose.Ran` reads the message at the batching root only through the reader,
  the commitments, the values and the points (`Segment.game_last`).
- `andThen`, `relabel`, `joinProver`: the joined prover of a sequential adversary.
  `played_joinProver`: its transcript is `joinPrefix` of the prefix and of the transcript of the
  byte prover on the joined keys. `joinProver_spread`: it has at most `max (Q_T + 1) Q_B`
  different keys of each stage. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open scoped BigOperators
open NightstreamFPrime.Spec.RandomOracle (expect_lens)

attribute [local instance low] Classical.propDecidable

section Graft

variable {Point Part Answer Value : Type}

/-- The table `T` with the answers `V` at the points `g d` for `d ∈ R`. -/
noncomputable def overlayOn (R : Set Part) (g : Part → Point) (T : Point → Answer)
    (V : R → Answer) : Point → Answer :=
  fun x => if found : ∃ d : R, g d = x then V (Classical.choose found) else T x

/-- The table `V` on `R` and `fill` outside `R`. -/
noncomputable def extendOn (R : Set Part) (fill : Answer) (V : R → Answer) : Part → Answer :=
  fun d => if inside : d ∈ R then V ⟨d, inside⟩ else fill

theorem overlayOn_at {R : Set Part} {g : Part → Point} (injective : Set.InjOn g R)
    (T : Point → Answer) (V : R → Answer) (d : R) : overlayOn R g T V (g d) = V d := by
  have found : ∃ d' : R, g d' = g d := ⟨d, rfl⟩
  unfold overlayOn
  rw [dite_eq_left found]
  exact congrArg V (Subtype.ext
    (injective (Classical.choose found).2 d.2 (Classical.choose_spec found)))

theorem overlayOn_outside {R : Set Part} {g : Part → Point} (T : Point → Answer)
    (V : R → Answer) {x : Point} (outside : ∀ d : R, g d ≠ x) : overlayOn R g T V x = T x := by
  unfold overlayOn
  rw [dite_eq_right fun found => outside _ (Classical.choose_spec found)]

variable [Fintype Part] [DecidableEq Part] [Fintype Answer] [Nonempty Answer]

/-- For a function that reads a uniform table only on `R`, the table on `R` is a uniform table
of `R`. -/
theorem expect_extendOn (R : Set Part) (fill : Answer) (F : (Part → Answer) → ℝ)
    (local_ : ∀ U U' : Part → Answer, (∀ d ∈ R, U d = U' d) → F U = F U') :
    𝔼 U : Part → Answer, F U = 𝔼 V : R → Answer, F (extendOn R fill V) := by
  let put : (Part → Answer) → (R → Answer) → Part → Answer :=
    fun U V d => if inside : d ∈ R then V ⟨d, inside⟩ else U d
  rw [expect_lens (fun U (r : R) => U r) put
    (fun U V => funext fun r => by simp [put, r.2])
    (fun U => funext fun d => by by_cases inside : d ∈ R <;> simp [put, inside])
    (fun U V V' => funext fun d => by by_cases inside : d ∈ R <;> simp [put, inside]) F]
  have same : ∀ (U : Part → Answer) (V : R → Answer), F (put U V) = F (extendOn R fill V) :=
    fun U V => local_ _ _ fun d inside => by simp [put, extendOn, inside]
  simp only [same]
  exact Fintype.expect_const _

variable [Fintype Point] [DecidableEq Point] [Fintype Value]

/-- For a uniform table `T`, a value `P T` that reads `T` only on the set `A`, a map `g c` that is
injective on `R c` and maps `R c` into the complement of `A`, and a function `F c` that reads a
table only on `R c`: the expectation of `F (P T)` at the table `T ∘ g (P T)` is its expectation
at an independent uniform table. -/
theorem expect_graft (P : (Point → Answer) → Value) (A : Set Point)
    (reads : ∀ T T' : Point → Answer, (∀ x ∈ A, T x = T' x) → P T = P T')
    (g : Value → Part → Point) (R : Value → Set Part)
    (injective : ∀ c, Set.InjOn (g c) (R c)) (outside : ∀ c, ∀ d ∈ R c, g c d ∉ A)
    (F : Value → (Part → Answer) → ℝ)
    (local_ : ∀ c (U U' : Part → Answer), (∀ d ∈ R c, U d = U' d) → F c U = F c U') :
    𝔼 T : Point → Answer, F (P T) (fun d => T (g (P T) d)) =
      𝔼 T : Point → Answer, 𝔼 U : Part → Answer, F (P T) U := by
  obtain ⟨fill⟩ := (inferInstance : Nonempty Answer)
  have each : ∀ c, 𝔼 T : Point → Answer,
      (if P T = c then F c (fun d => T (g c d)) else 0) =
      𝔼 T : Point → Answer, (if P T = c then 𝔼 U : Part → Answer, F c U else 0) := by
    intro c
    have kept : ∀ T (V : R c → Answer), P (overlayOn (R c) (g c) T V) = P T := fun T V =>
      reads _ _ fun x inside => overlayOn_outside T V fun d at_ =>
        outside c d d.2 (at_ ▸ inside)
    have reading : ∀ T : Point → Answer, F c (fun d => T (g c d)) =
        F c (extendOn (R c) fill fun r => T (g c r)) := fun T =>
      local_ c _ _ fun d inside => by simp [extendOn, inside]
    rw [expect_lens (fun T (r : R c) => T (g c r)) (overlayOn (R c) (g c))
      (fun T V => funext fun r => overlayOn_at (injective c) T V r)
      (fun T => funext fun x => by
        by_cases found : ∃ d : R c, g c d = x
        · obtain ⟨d, rfl⟩ := found
          exact overlayOn_at (injective c) T _ d
        · exact overlayOn_outside T _ fun d at_ => found ⟨d, at_⟩)
      (fun T V V' => funext fun x => by
        by_cases found : ∃ d : R c, g c d = x
        · obtain ⟨d, rfl⟩ := found
          rw [overlayOn_at (injective c), overlayOn_at (injective c)]
        · have away : ∀ d : R c, g c d ≠ x := fun d at_ => found ⟨d, at_⟩
          rw [overlayOn_outside _ _ away, overlayOn_outside _ _ away,
            overlayOn_outside _ _ away])]
    refine Finset.expect_congr rfl fun T _ => ?_
    rw [expect_extendOn (R c) fill (F c) (local_ c)]
    by_cases at_ : P T = c
    · simp only [kept, at_, ↓reduceIte, reading]
      refine Finset.expect_congr rfl fun V _ => ?_
      rw [show (fun r : R c => overlayOn (R c) (g c) T V (g c r)) = V from
        funext fun r => overlayOn_at (injective c) T V r]
    · simp only [kept, at_, ↓reduceIte, Finset.expect_const_zero]
  calc 𝔼 T : Point → Answer, F (P T) (fun d => T (g (P T) d))
      = 𝔼 T : Point → Answer, ∑ c, (if P T = c then F c (fun d => T (g c d)) else 0) := by
        refine Finset.expect_congr rfl fun T _ => ?_
        rw [Finset.sum_ite_eq]
        simp only [Finset.mem_univ, ↓reduceIte]
    _ = ∑ c, 𝔼 T : Point → Answer, (if P T = c then F c (fun d => T (g c d)) else 0) :=
        Finset.expect_sum_comm _ _ _
    _ = ∑ c, 𝔼 T : Point → Answer, (if P T = c then 𝔼 U : Part → Answer, F c U else 0) :=
        Finset.sum_congr rfl fun c _ => each c
    _ = 𝔼 T : Point → Answer, 𝔼 U : Part → Answer, F (P T) U := by
        rw [← Finset.expect_sum_comm]
        refine Finset.expect_congr rfl fun T _ => ?_
        rw [Finset.sum_ite_eq]
        simp only [Finset.mem_univ, ↓reduceIte]

end Graft

section Join

open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)

variable {Wire Reply : Type} {s t : ℕ}

/-- The key of the joined transcript for a key `a` of the byte verifier: the first message and
the messages `1, …, s − 1` of the prefix `p`, the message `merge a.first` at the stage `s`, and
the later messages of `a`. -/
def joinAddress (one : 1 ≤ s) (merge : Wire → Wire) (p : Prefix Wire Reply (s + t))
    (a : Address Wire t) : Address Wire (s + t) :=
  ⟨p.first, (p.rest.take (s - 1)).map Prod.snd ++ merge a.first :: a.rest, by
    have := a.short
    simp only [List.length_append, List.length_map, List.length_take, List.length_cons]
    omega⟩

/-- The joined transcript: the stages of the prefix `p` before the stage `s − 1`, the answer of
`p` at the stage `s − 1` with the message `merge q.first`, and the stages of the transcript `q` of
the byte verifier. -/
def joinPrefix (one : 1 ≤ s) (merge : Wire → Wire) (p : Prefix Wire Reply (s + t))
    (q : Prefix Wire Reply t) : Prefix Wire Reply (s + t) :=
  ⟨p.first, p.rest.take (s - 1) ++
      ((p.rest.drop (s - 1)).take 1).map (fun move => (move.1, merge q.first)) ++ q.rest, by
    have := q.short
    simp only [List.length_append, List.length_map, List.length_take, List.length_drop]
    omega⟩

variable (one : 1 ≤ s) (merge : Wire → Wire) {p : Prefix Wire Reply (s + t)}

theorem joinAddress_rank (long : s - 1 ≤ p.rest.length) (a : Address Wire t) :
    (joinAddress one merge p a).rest.length = s + a.rest.length := by
  simp only [joinAddress, List.length_append, List.length_map, List.length_take,
    List.length_cons]
  omega

/-- Below the stage `s`, a joined key has the key of the prefix. -/
theorem joinAddress_trim_below (long : s - 1 ≤ p.rest.length) (a : Address Wire t) {ℓ : ℕ}
    (below : ℓ < s) : (joinAddress one merge p a).trim ℓ = some (p.take ℓ).address := by
  unfold Address.trim
  rw [joinAddress_rank one merge long a, ite_eq_left (by omega)]
  refine congrArg some (Address.ext rfl ?_)
  show ((p.rest.take (s - 1)).map Prod.snd ++ merge a.first :: a.rest).take ℓ =
    (p.rest.take ℓ).map Prod.snd
  rw [List.take_append_of_le_length (by simp only [List.length_map, List.length_take]; omega),
    ← List.map_take, List.take_take, Nat.min_eq_left (by omega)]

/-- From the stage `s`, the key of a joined key is the joined key of the key of `a`. -/
theorem joinAddress_trim_above (long : s - 1 ≤ p.rest.length) (a : Address Wire t) (j : ℕ) :
    (joinAddress one merge p a).trim (s + j) = (a.trim j).map (joinAddress one merge p) := by
  unfold Address.trim
  rw [joinAddress_rank one merge long a]
  by_cases inside : j ≤ a.rest.length
  · rw [ite_eq_left (by omega), ite_eq_left inside, Option.map_some]
    refine congrArg some (Address.ext rfl ?_)
    show ((p.rest.take (s - 1)).map Prod.snd ++ merge a.first :: a.rest).take (s + j) =
      (p.rest.take (s - 1)).map Prod.snd ++ merge a.first :: a.rest.take j
    have size : ((p.rest.take (s - 1)).map Prod.snd).length = s - 1 := by
      simp only [List.length_map, List.length_take]
      omega
    rw [List.take_append, size, List.take_of_length_le (by omega),
      show s + j - (s - 1) = j + 1 by omega, List.take_succ_cons]
  · rw [ite_eq_right (by omega), ite_eq_right inside]
    rfl

/-- A joined key has a stage `s` or later: it is not a key of a stage of the prefix. -/
theorem joinAddress_outside (long : s - 1 ≤ p.rest.length) (a : Address Wire t) :
    ¬ (joinAddress one merge p a).rest.length < s := by
  rw [joinAddress_rank one merge long a]
  omega

/-- Two joined keys of one prefix are equal only for keys with the same later messages and the
same message `merge` of the first message. -/
theorem joinAddress_inj {a b : Address Wire t}
    (same : joinAddress one merge p a = joinAddress one merge p b) :
    merge a.first = merge b.first ∧ a.rest = b.rest := by
  have rest := List.append_cancel_left (congrArg Address.rest same)
  exact ⟨(List.cons.inj rest).1, (List.cons.inj rest).2⟩

end Join

section Root

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)

variable {r : Key30.Row} {E : Type} [CommRing E] [Algebra Zq E] {Reply : Type} {total : ℕ}

/-- The message of the joined transcript at the stage `s` for the first page `w` of the byte
verifier: the data of `w` (the statement of the Akita opening and the trace of its first stage),
with the cells and the nonce of the message `s` of the prefix `p`, which the final verifier
reads before the opening. -/
def rootMessage (s : ℕ) (p : Prefix (Key30.Wire r E) Reply total) (w : Key30.Wire r E) :
    Key30.Wire r E :=
  ⟨w.data, (p.wire s).cells, (p.wire s).nonce⟩

end Root

section Keys

open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open Replayer

variable (M : Paged)

/-- The keys of the stages of the byte verifier for the public input `pub`: the key `addressAt`
of a stage of a run with some answers `y` in the sponge. -/
def stageKeys (pub : Public) (t : ℕ) : Set (Address M.Wire t) :=
  {a | ∃ (y : List Duplex.Event → ℕ → ByteArray) (events : List Duplex.Event) (k : ℕ)
      (proof : ByteArray) (messages : Array Message)
      (tLast : ℕ → Rq Common.terminal.innerDegree) (eLast : Rq Common.terminal.innerDegree),
    M.Stage (pub.reideal (some y)) events k proof messages ∧
      a = M.addressAt (pub.reideal (some y)) proof messages tLast eLast t k}

/-- A key that `resolveAt` gives is a key of a stage. -/
theorem resolveAt_stageKeys {L B C S D t : ℕ} {pub : Public}
    {fs : Sponge.Base L B C → Sponge.Y S C} {record : List (Sponge.Str D × Bytes 32)}
    {point : Sponge.Base L B C} {a : Address M.Wire t}
    (resolved : M.resolveAt t pub fs record point = some a) : a ∈ stageKeys M pub t := by
  unfold Paged.resolveAt Paged.resolveWith Paged.resolve at resolved
  split at resolved
  · rename_i found
    obtain rfl := Option.some.inj resolved
    exact ⟨_, _, _, _, _, _, _, Classical.choose_spec found, rfl⟩
  · cases resolved

/-- No squeeze is in a list of absorbs: each two answer functions agree on it. -/
theorem agreeOn_absorbs (new : List ByteArray) (a a' : List Duplex.Event → ℕ → ByteArray) :
    AgreeOn (new.map Duplex.Event.absorb) a a' := by
  intro before count suffix
  obtain ⟨x, -, same⟩ := List.mem_map.mp (suffix.subset List.mem_cons_self)
  cases same

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}

/-- The page 0 does not read the last blocks. -/
theorem page30_zero (member : r ∈ Key30.rows) (pub : Public) (proof : ByteArray)
    (messages : Array Message) (tLast : ℕ → Rq Common.terminal.innerDegree)
    (eLast : Rq Common.terminal.innerDegree) :
    (pages30 E member).page pub proof messages tLast eLast 0 =
      pageAt30 r pub proof messages (fun _ => 0) 0 0 :=
  rfl

/-- Two keys of stages of the byte verifier for a row of `key30.aks`, for a public input with a
script of `layout30 r` and a sponge with no event, with the same data of the first page and the
same later pages, are equal: the data of the first page has the trace of the stage 0, which gives
the bytes that the run absorbs before the first squeeze, and these bytes give the first page for
each answers of the sponge (`Replay.pageAt30_causal`). -/
theorem stageKeys30_eq (member : r ∈ Key30.rows) {pub : Public}
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (fresh : pub.sponge.events = []) {t : ℕ} {a b : Address (Key30.Wire r E) t}
    (inA : a ∈ stageKeys (pages30 E member) pub t) (inB : b ∈ stageKeys (pages30 E member) pub t)
    (data : a.first.data = b.first.data) (rest : a.rest = b.rest) : a = b := by
  obtain ⟨y, events, k, proof, messages, tLast, eLast, stage, rfl⟩ := inA
  obtain ⟨y', events', k', proof', messages', tLast', eLast', stage', rfl⟩ := inB
  refine Address.ext ?_ rest
  obtain ⟨inside, ⟨left, decoded⟩, ran, -⟩ := stage
  obtain ⟨inside', ⟨left', decoded'⟩, ran', -⟩ := stage'
  have ran0 := (stateBefore_le (pub.reideal (some y)) proof messages pub.ops
    ((table30 r member).stageIndex_mono (pub.reideal (some y)) (Nat.zero_le k) inside) ran).1
  have ran0' := (stateBefore_le (pub.reideal (some y')) proof' messages' pub.ops
    ((table30 r member).stageIndex_mono (pub.reideal (some y')) (Nat.zero_le k') inside') ran').1
  obtain ⟨new, zero⟩ := (table30 r member).eventsAt_zero_parts (pub := pub.reideal (some y'))
    proof' messages' erased
  have agree : AgreeOn ((table30 r member).eventsAt (pub.reideal (some y')) proof' messages' 0)
      y' y := by
    rw [zero, show (pub.reideal (some y')).sponge.events = [] from fresh, List.append_nil]
    exact agreeOn_absorbs new y' y
  have moved := (pages30 E member).stagePage_reideal (pub := pub.reideal (some y')) (a := y')
    (a' := y) rfl (le_refl 0) (table30 r member).positive ran0' agree tLast' eLast'
  have staged := (table30 r member).stage_reideal (pub := pub.reideal (some y')) (a := y')
    (a' := y) rfl agree ⟨(table30 r member).positive, ⟨left', decoded'⟩, ran0', rfl⟩
  obtain ⟨-, -, ranMoved, -⟩ := staged
  show (pages30 E member).page (pub.reideal (some y)) proof messages tLast eLast 0 =
    (pages30 E member).page (pub.reideal (some y')) proof' messages' tLast' eLast' 0
  have traces : (table30 r member).traceAt (pub.reideal (some y)) proof messages 0 =
      (table30 r member).traceAt (pub.reideal (some y)) proof' messages' 0 := by
    have same : ((pages30 E member).page (pub.reideal (some y)) proof messages tLast eLast
        0).data.trace = ((pages30 E member).page ((pub.reideal (some y')).reideal (some y)) proof'
        messages' tLast' eLast' 0).data.trace := by
      rw [moved]
      exact congrArg (fun d : Key30.Note r E => d.trace) data
    rw [page30_zero member, page30_zero member, pageAt30_trace _ _ (by decide),
      pageAt30_trace _ _ (by decide)] at same
    exact same
  rw [← moved, page30_zero member, page30_zero member]
  have inputs := (table30 r member).traceAt_inj erased decoded decoded'
    (table30 r member).positive (fits30_table member (by decide)) traces
  have alike := (table30 r member).stage_alike (table30 r member).positive decoded decoded' ran0
    ranMoved fun j le => by
      obtain rfl : j = 0 := Nat.le_zero.mp le
      exact inputs
  exact pageAt30_causal _ _ member (by decide) decoded decoded' ran0 ranMoved alike.2

/-- The joined keys of one prefix for a row of `key30.aks` are injective on the keys of the
stages of the byte verifier. -/
theorem joinAddress_injOn30 (member : r ∈ Key30.rows) {pub : Public}
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (fresh : pub.sponge.events = []) {Reply : Type} {s t : ℕ} (one : 1 ≤ s)
    (p : Prefix (Key30.Wire r E) Reply (s + t)) :
    Set.InjOn (joinAddress one (rootMessage s p) p) (stageKeys (pages30 E member) pub t) := by
  intro a inA b inB same
  obtain ⟨merged, rest⟩ := joinAddress_inj one (rootMessage s p) same
  have data : (rootMessage s p a.first).data = (rootMessage s p b.first).data :=
    congrArg Extract.Page.data merged
  exact stageKeys30_eq member erased fresh inA inB data rest

end Keys

section RootRan

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Extract

section Settle

variable {Wire Reply : Type} [Fintype Reply] {α : Type} {read : Reader Wire} {wire wire' : Wire}

/-- The game after the messages of one wire message reads the wire message only through the
reader. -/
theorem settle_congr
    (cells : ∀ (M : Type) (nonempty : Nonempty M) (index : ℕ),
      @Reader.message _ read M nonempty wire index = @Reader.message _ read M nonempty wire' index)
    (game : Game α) (index : ℕ) : settle read wire game index = settle read wire' game index := by
  induction game generalizing index with
  | pure result => rfl
  | draw C bad next _ => rfl
  | @recv M nonempty next induction =>
      show settle read wire (next (@Reader.message _ read M nonempty wire index)) (index + 1) =
        settle read wire' (next (@Reader.message _ read M nonempty wire' index)) (index + 1)
      rw [cells M nonempty index]
      exact induction _ _

/-- The game after a transcript reads its last wire message only through the reader. -/
theorem position_last
    (cells : ∀ (M : Type) (nonempty : Nonempty M) (index : ℕ),
      @Reader.message _ read M nonempty wire index = @Reader.message _ read M nonempty wire' index)
    (start : Game α) (first : Wire) (moves : List (Reply × Wire)) (reply : Reply) :
    position read start first (moves ++ [(reply, wire)]) =
      position read start first (moves ++ [(reply, wire')]) := by
  rw [position_append, position_append]
  exact settle_congr cells _ 0

end Settle

variable {Wire Reply : Type} {total : ℕ}

/-- The stage input of the stage `k + 1` is the stage input of the stage `k` with the answer of
the stage `k` and the message `k + 1`. -/
theorem rest_take_succ {point : Prefix Wire Reply total} {k : ℕ}
    (long : k + 1 ≤ point.rest.length) :
    ∃ answer, point.reply k = some answer ∧
      point.rest.take (k + 1) = point.rest.take k ++ [(answer, point.wire (k + 1))] := by
  have found : point.rest[k]? = some (point.rest[k]'(by omega)) := List.getElem?_eq_getElem _
  refine ⟨(point.rest[k]'(by omega)).1, ?_, ?_⟩
  · simp only [Prefix.reply, found, Option.map_some]
  · rw [List.take_add_one, found]
    simp only [Option.toList_some, Prefix.wire, found, Option.map_some, Option.getD_some]

variable {Coord Slot Result Cand : Type} [Fintype Slot] [Fintype Coord]
  [DecidableEq Coord]

/-- The game of a segment that ends at the stage `k + 1` reads the message `k + 1` only through
the reader: two transcripts with the same stage input of the stage `k`, the same answer of the
stage `k` and messages `k + 1` with the same readings have the same game. -/
theorem Segment.game_last (G : Segment Wire Coord Slot Result Cand total) {k : ℕ}
    (finish : G.finish = k + 1) (start : G.start ≤ k)
    {point point' : Prefix Wire (Option Coord → Slot) total} (long : k + 1 ≤ point.rest.length)
    (long' : k + 1 ≤ point'.rest.length) (before : point.take k = point'.take k)
    (reply : point.reply k = point'.reply k)
    (cells : ∀ (M : Type) (nonempty : Nonempty M) (index : ℕ),
      @Reader.message _ G.read M nonempty (point.wire (k + 1)) index =
        @Reader.message _ G.read M nonempty (point'.wire (k + 1)) index)
    (candidate : Cand) : G.game candidate point = G.game candidate point' := by
  have taken : point.take G.start = point'.take G.start := by
    rw [← Prefix.take_take start point, before, Prefix.take_take start]
  have wire : point.wire G.start = point'.wire G.start := by
    rw [← Prefix.wire_take start point, before, Prefix.wire_take start]
  have rest : point.rest.take k = point'.rest.take k := congrArg Prefix.rest before
  obtain ⟨answer, found, split⟩ := rest_take_succ long
  obtain ⟨answer', found', split'⟩ := rest_take_succ long'
  obtain rfl : answer = answer' := Option.some.inj (found.symm.trans (reply.trans found'))
  unfold Segment.game
  rw [taken, wire, finish, split, split', rest,
    List.drop_append_of_le_length (by rw [List.length_take]; omega),
    List.drop_append_of_le_length (by rw [List.length_take]; omega), List.map_append,
    List.map_append, List.map_singleton, List.map_singleton]
  exact position_last cells _ _ _ _

end RootRan

section Ran

open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract

variable {E : Type} [Field E] [Fintype E] {Slot : Type} [Fintype Slot] [Nonempty Slot]
  [FieldSlot Slot E] [DecidableEq E] [Algebra Zq E] {P : Compression.Verifier.Params Zq E}
  {B : Batch (Fin 3)} {Wire Coord Lead : Type} {total : ℕ} [Fintype Coord] [DecidableEq Coord]
  {C : Compose P B Wire Coord Slot Lead total} {vf : Compression.Verifier.VerifierData P}
  {commit : Wire → (g : Fin 3) → (B.shape g).Payload} {value : Wire → Fin 3 → E}
  {place : Wire → Fin 3 → List E}

omit [Nonempty Slot] [FieldSlot Slot E] in
/-- `Compose.Ran` reads the message at the stage `Compose.root` only through the reader, the
commitments, the values and the points of the Akita opening: a transcript with the stage input
of the stage `Compose.root − 1` and the answer of this stage of a transcript with `Compose.Ran`,
and with a message at the stage `Compose.root` with the same readings, commitments, values and
points, has `Compose.Ran`. -/
theorem ran_of_root {point point' : Prefix Wire (Option Coord → Slot) total}
    (ran : C.Ran vf commit value place point')
    (long : C.root vf ≤ point.rest.length) (long' : C.root vf ≤ point'.rest.length)
    (before : point.take (C.root vf - 1) = point'.take (C.root vf - 1))
    (reply : point.reply (C.root vf - 1) = point'.reply (C.root vf - 1))
    (cells : ∀ (M : Type) (nonempty : Nonempty M) (index : ℕ),
      @Reader.message _ C.read M nonempty (point.wire (C.root vf)) index =
        @Reader.message _ C.read M nonempty (point'.wire (C.root vf)) index)
    (commits : commit (point.wire (C.root vf)) = commit (point'.wire (C.root vf)))
    (values : value (point.wire (C.root vf)) = value (point'.wire (C.root vf)))
    (places : place (point.wire (C.root vf)) = place (point'.wire (C.root vf))) :
    C.Ran vf commit value place point := by
  have nonempty : Compression.Verifier.backCosts vf ≠ [] := List.cons_ne_nil _ _
  have positive : 0 < (Compression.Verifier.backCosts vf).length :=
    List.length_pos_of_ne_nil nonempty
  obtain ⟨k, root⟩ : ∃ k, C.root vf = k + 1 := ⟨C.root vf - 1, by unfold Compose.root; omega⟩
  have below : C.front.finish ≤ k := by
    unfold Compose.root at root
    omega
  have before' : point.take k = point'.take k := by
    have taken := before
    rwa [root, Nat.add_sub_cancel] at taken
  have reply' : point.reply k = point'.reply k := by
    have answered := reply
    rwa [root, Nat.add_sub_cancel] at answered
  have front : point.take C.front.finish = point'.take C.front.finish := by
    rw [← Prefix.take_take below point, before', Prefix.take_take below]
  have frontGame : ∀ tables, C.front.game tables point = C.front.game tables point' :=
    fun tables => by
      rw [← C.front.game_take_finish tables point, front, C.front.game_take_finish]
  have backGame : ∀ tables, (C.back vf).game tables point = (C.back vf).game tables point' :=
    fun tables => Segment.game_last (C.back vf) root below (root ▸ long) (root ▸ long') before'
      reply' (root ▸ cells) tables
  obtain ⟨led, bound, ended⟩ := ran
  refine ⟨?_, ?_, ?_⟩
  · rw [frontGame]
    exact led
  · rw [commits, front]
    exact bound
  · obtain ⟨claims, game, placed, valued⟩ := ended
    exact ⟨claims, (backGame _).trans game, places.trans placed, values.trans valued⟩

end Ran


section Prover

open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address transcript)

section Comp

variable {Point Other Answer Output Result : Type}

/-- The algorithm `first`, and then the algorithm `next` of its output. -/
def andThen : OracleComp Point Answer Output → (Output → OracleComp Point Answer Result) →
    OracleComp Point Answer Result
  | .done output, next => next output
  | .query point rest, next => .query point fun answer => andThen (rest answer) next

theorem run_andThen (oracle : Point → Answer) (first : OracleComp Point Answer Output)
    (next : Output → OracleComp Point Answer Result) :
    (andThen first next).run oracle = (next (first.run oracle)).run oracle := by
  induction first with
  | done output => rfl
  | query point rest induction => exact induction (oracle point)

theorem queries_andThen (oracle : Point → Answer) (first : OracleComp Point Answer Output)
    (next : Output → OracleComp Point Answer Result) :
    (andThen first next).queries oracle =
      first.queries oracle ++ (next (first.run oracle)).queries oracle := by
  induction first with
  | done output => rfl
  | query point rest induction => exact congrArg (point :: ·) (induction (oracle point))

/-- The algorithm with each query point mapped by `g`. -/
def relabel (g : Point → Other) : OracleComp Point Answer Output → OracleComp Other Answer Output
  | .done output => .done output
  | .query point next => .query (g point) fun answer => relabel g (next answer)

theorem run_relabel (g : Point → Other) (oracle : Other → Answer)
    (computation : OracleComp Point Answer Output) :
    (relabel g computation).run oracle = computation.run fun point => oracle (g point) := by
  induction computation with
  | done output => rfl
  | query point next induction => exact induction (oracle (g point))

theorem queries_relabel (g : Point → Other) (oracle : Other → Answer)
    (computation : OracleComp Point Answer Output) :
    (relabel g computation).queries oracle =
      (computation.queries fun point => oracle (g point)).map g := by
  induction computation with
  | done output => rfl
  | query point next induction => exact congrArg (g point :: ·) (induction (oracle (g point)))

theorem QueryBound.relabel (g : Point → Other) {computation : OracleComp Point Answer Output}
    {bound : ℕ} (bounded : computation.QueryBound bound) :
    (relabel g computation).QueryBound bound := by
  induction bounded with
  | done output bound => exact .done output bound
  | query point next bound _ induction => exact .query (g point) _ bound induction

end Comp

section Paths

variable {Wire Reply : Type} [Nonempty Reply] {total : ℕ} (accept : Prefix Wire Reply total → Prop)
  (proof : ℕ → Wire) (table : Address Wire total → Reply)

theorem path_rest_succ {level : ℕ} (room : level < total) :
    ((transcript total accept).path proof table (level + 1)).rest =
      ((transcript total accept).path proof table level).rest ++
        [(table ((transcript total accept).path proof table level).address, proof (level + 1))] := by
  have stage : ((transcript total accept).path proof table level).rest.length = level :=
    (transcript total accept).stage_path proof table (Nat.le_of_lt room)
  have room' : ((transcript total accept).path proof table level).rest.length < total := by
    rw [stage]
    exact room
  show (if room : ((transcript total accept).path proof table level).rest.length < total
    then _ else (transcript total accept).path proof table level).rest = _
  rw [dite_eq_left room']
  simp only [stage]
  rfl

/-- The entry `i` of a stage input of a transcript: the answer of the table at the key of the
stage `i` and the message `i + 1` of the proof. -/
theorem path_entry {level : ℕ} (inside : level ≤ total) {i : ℕ} (below : i < level) :
    ((transcript total accept).path proof table level).rest[i]? =
      some (table ((transcript total accept).path proof table i).address, proof (i + 1)) := by
  induction level with
  | zero => exact absurd below (Nat.not_lt_zero i)
  | succ level induction =>
      have stage : ((transcript total accept).path proof table level).rest.length = level :=
        (transcript total accept).stage_path proof table (Nat.le_of_succ_le inside)
      rw [path_rest_succ accept proof table inside]
      rcases Nat.lt_or_ge i level with early | late
      · rw [List.getElem?_append_left (by omega)]
        exact induction (Nat.le_of_succ_le inside) early
      · obtain rfl : i = level := by omega
        rw [List.getElem?_append_right (by omega), stage, Nat.sub_self]
        rfl

theorem path_take {level i : ℕ} (below : i ≤ level) (inside : level ≤ total) :
    ((transcript total accept).path proof table level).take i =
      (transcript total accept).path proof table i := by
  have cut := (transcript total accept).cut_path proof table below inside
  have stage : ((transcript total accept).path proof table level).rest.length = level :=
    (transcript total accept).stage_path proof table inside
  change (if i ≤ ((transcript total accept).path proof table level).rest.length then
    some (((transcript total accept).path proof table level).take i) else none) = _ at cut
  rw [ite_eq_left (by rw [stage]; exact below)] at cut
  exact Option.some.inj cut

/-- A stage input whose entries are the answers of the table at the keys of their stages and the
messages of the proof is the transcript of the proof. -/
theorem path_eq_take (P : Prefix Wire Reply total) (first : P.first = proof 0)
    (entries : ∀ i < total, P.rest[i]? = some (table (P.take i).address, proof (i + 1))) :
    ∀ level ≤ total, (transcript total accept).path proof table level = P.take level
  | 0, _ => Prefix.ext first.symm (show [] = P.rest.take 0 from List.take_zero.symm)
  | level + 1, inside => by
      have before := path_eq_take P first entries level (Nat.le_of_succ_le inside)
      refine Prefix.ext ?_ ?_
      · rw [FinalCommon.path_first]
        exact first.symm
      · rw [path_rest_succ accept proof table inside, before]
        show P.rest.take level ++ _ = P.rest.take (level + 1)
        rw [List.take_add_one, entries level inside]
        rfl

end Paths

section Joined

variable {Wire Reply : Type} [Nonempty Reply] {s t : ℕ}

/-- The messages of the joined transcript: the messages of the prefix `p` before the stage `s`,
the message `merge (second 0)` at the stage `s`, and the later messages of `second`. -/
def joinWires (s : ℕ) (merge : Wire → Wire) (p : Prefix Wire Reply (s + t)) (second : ℕ → Wire) :
    ℕ → Wire :=
  fun n => if n < s then p.wire n else if n = s then merge (second 0) else second (n - s)

/-- The stage input of the stage `s` of the transcript of `prefixer` for a table. -/
noncomputable def joinPoint (s : ℕ) (prefixer : OracleComp (Address Wire (s + t)) Reply (ℕ → Wire))
    (table : Address Wire (s + t) → Reply) : Prefix Wire Reply (s + t) :=
  (transcript (s + t) fun _ => True).path (prefixer.run table) table s

/-- The joined prover of a sequential adversary: the prover `prefixer` of the stages before the
stage `s`; the queries of the verifier at these stages, which give the prefix `p`; and the prover
`bytes p` of the byte verifier, whose queries are the joined keys of `p`. -/
noncomputable def joinProver (one : 1 ≤ s) (merge : Prefix Wire Reply (s + t) → Wire → Wire)
    (prefixer : OracleComp (Address Wire (s + t)) Reply (ℕ → Wire))
    (bytes : Prefix Wire Reply (s + t) → OracleComp (Address Wire t) Reply (ℕ → Wire)) :
    OracleComp (Address Wire (s + t)) Reply (ℕ → Wire) :=
  andThen prefixer fun first =>
    andThen ((transcript (s + t) fun _ => True).walk first s
        ((transcript (s + t) fun _ => True).root first)) fun p =>
      andThen (relabel (joinAddress one (merge p) p) (bytes p)) fun second =>
        .done (joinWires s (merge p) p second)

variable (one : 1 ≤ s) (merge : Prefix Wire Reply (s + t) → Wire → Wire)
  (prefixer : OracleComp (Address Wire (s + t)) Reply (ℕ → Wire))
  (bytes : Prefix Wire Reply (s + t) → OracleComp (Address Wire t) Reply (ℕ → Wire))
  (table : Address Wire (s + t) → Reply)

local notation "pt" => joinPoint s prefixer table

local notation "bt" => fun a => table (joinAddress one (merge pt) pt a)

theorem joinPoint_walk :
    ((transcript (s + t) fun _ => True).walk (prefixer.run table) s
      ((transcript (s + t) fun _ => True).root (prefixer.run table))).run table = pt := by
  have walked := (transcript (s + t) fun _ => True).run_walk (prefixer.run table) table s 0
  rw [Nat.zero_add] at walked
  exact walked

theorem joinProver_run :
    (joinProver one merge prefixer bytes).run table =
      joinWires s (merge pt) pt ((bytes pt).run bt) := by
  unfold joinProver
  rw [run_andThen, run_andThen, joinPoint_walk, run_andThen, run_relabel]
  rfl

theorem joinProver_queries :
    (joinProver one merge prefixer bytes).queries table =
      prefixer.queries table ++
        ((List.range s).map (fun level =>
          ((transcript (s + t) fun _ => True).path (prefixer.run table) table level).address) ++
        ((bytes pt).queries bt).map (joinAddress one (merge pt) pt)) := by
  unfold joinProver
  rw [queries_andThen, queries_andThen, joinPoint_walk, queries_andThen, queries_relabel]
  have walked := (transcript (s + t) fun _ => True).queries_walk (prefixer.run table) table s 0
  simp only [Nat.zero_add] at walked
  rw [show ((transcript (s + t) fun _ => True).root (prefixer.run table)) =
    (transcript (s + t) fun _ => True).path (prefixer.run table) table 0 from rfl, walked]
  simp only [OracleComp.queries, List.append_nil]
  rfl

omit [Nonempty Reply] in
/-- The joined transcript for a prefix with the stage `s`: the stages of the prefix before the
stage `s − 1`, the answer of the prefix at the stage `s − 1` with the message `merge q.first`, and
the stages of `q`. -/
theorem joinPrefix_rest {merge' : Wire → Wire} {p : Prefix Wire Reply (s + t)}
    (long : s ≤ p.rest.length) (q : Prefix Wire Reply t) :
    ∃ answer, p.reply (s - 1) = some answer ∧
      (joinPrefix one merge' p q).rest = p.rest.take (s - 1) ++ (answer, merge' q.first) :: q.rest := by
  have found : p.rest[s - 1]? = some (p.rest[s - 1]'(by omega)) := List.getElem?_eq_getElem _
  refine ⟨(p.rest[s - 1]'(by omega)).1, by simp only [Prefix.reply, found, Option.map_some], ?_⟩
  show p.rest.take (s - 1) ++
      ((p.rest.drop (s - 1)).take 1).map (fun move => (move.1, merge' q.first)) ++ q.rest = _
  rw [List.drop_eq_getElem_cons (by omega : s - 1 < p.rest.length), List.append_assoc]
  rfl

/-- The transcript of the joined prover is the joined transcript of its prefix and of the
transcript of the byte prover on the joined keys. -/
theorem played_joinProver :
    FinalCommon.played (joinProver one merge prefixer bytes) table =
      joinPrefix one (merge pt) pt (FinalCommon.played (bytes pt) bt) := by
  have pLen : (pt).rest.length = s :=
    (transcript (s + t) fun _ => True).stage_path (prefixer.run table) table
      (Nat.le_add_right s t)
  have pEntry : ∀ i < s, (pt).rest[i]? = some (table ((transcript (s + t) fun _ => True).path
      (prefixer.run table) table i).address, prefixer.run table (i + 1)) := fun i below =>
    path_entry _ (prefixer.run table) table (by omega) below
  have pTake : ∀ i ≤ s, (pt).take i =
      (transcript (s + t) fun _ => True).path (prefixer.run table) table i := fun i below =>
    path_take _ (prefixer.run table) table below (by omega)
  have pWire : ∀ n ≤ s, (pt).wire n = prefixer.run table n := by
    intro n below
    rcases n with _ | i
    · exact FinalCommon.path_first _ (prefixer.run table) table s
    · show (((pt).rest[i]?).map Prod.snd).getD (pt).first = _
      rw [pEntry i (by omega)]
      rfl
  have qLen : (FinalCommon.played (bytes pt) bt).rest.length = t :=
    (transcript t fun _ => True).stage_path ((bytes pt).run bt) bt le_rfl
  have qEntry : ∀ k < t, (FinalCommon.played (bytes pt) bt).rest[k]? =
      some (bt ((transcript t fun _ => True).path ((bytes pt).run bt) bt k).address,
        (bytes pt).run bt (k + 1)) := fun k below =>
    path_entry _ ((bytes pt).run bt) bt le_rfl below
  have qTake : ∀ k ≤ t, (FinalCommon.played (bytes pt) bt).take k =
      (transcript t fun _ => True).path ((bytes pt).run bt) bt k := fun k below =>
    path_take _ ((bytes pt).run bt) bt below le_rfl
  have qFirst : (FinalCommon.played (bytes pt) bt).first = (bytes pt).run bt 0 :=
    FinalCommon.path_first _ ((bytes pt).run bt) bt t
  obtain ⟨answer, replied, restEq⟩ :=
    joinPrefix_rest one (merge' := merge pt) (le_of_eq pLen.symm)
      (FinalCommon.played (bytes pt) bt)
  have answered : answer = table ((transcript (s + t) fun _ => True).path (prefixer.run table)
      table (s - 1)).address := by
    have entry : (pt).reply (s - 1) = some (table ((transcript (s + t) fun _ => True).path
        (prefixer.run table) table (s - 1)).address) := by
      unfold Prefix.reply
      rw [pEntry (s - 1) (by omega)]
      rfl
    exact Option.some.inj (replied.symm.trans entry)
  have size : ((pt).rest.take (s - 1)).length = s - 1 := by
    rw [List.length_take, pLen]
    omega
  have takeBelow : ∀ i ≤ s - 1, (joinPrefix one (merge pt) pt
      (FinalCommon.played (bytes pt) bt)).take i = (pt).take i := fun i below =>
    Prefix.ext rfl (by
      show (joinPrefix one (merge pt) pt (FinalCommon.played (bytes pt) bt)).rest.take i =
        (pt).rest.take i
      rw [restEq, List.take_append_of_le_length (by omega), List.take_take,
        Nat.min_eq_left below])
  have takeAbove : ∀ k ≤ t, ((joinPrefix one (merge pt) pt
      (FinalCommon.played (bytes pt) bt)).take (s + k)).address =
      joinAddress one (merge pt) pt ((FinalCommon.played (bytes pt) bt).take k).address :=
    fun k _ => Address.ext rfl (by
      show ((joinPrefix one (merge pt) pt (FinalCommon.played (bytes pt) bt)).rest.take
          (s + k)).map Prod.snd = ((pt).rest.take (s - 1)).map Prod.snd ++
        merge pt (FinalCommon.played (bytes pt) bt).first ::
          ((FinalCommon.played (bytes pt) bt).rest.take k).map Prod.snd
      rw [restEq, List.take_append, size, List.take_of_length_le (by omega),
        show s + k - (s - 1) = k + 1 by omega, List.take_succ_cons, List.map_append,
        List.map_cons])
  have entries : ∀ i < s + t, (joinPrefix one (merge pt) pt
      (FinalCommon.played (bytes pt) bt)).rest[i]? = some (table ((joinPrefix one (merge pt) pt
        (FinalCommon.played (bytes pt) bt)).take i).address,
        joinWires s (merge pt) pt ((bytes pt).run bt) (i + 1)) := by
    intro i below
    rcases Nat.lt_or_ge i (s - 1) with early | late
    · rw [restEq, List.getElem?_append_left (by omega), List.getElem?_take_of_lt early,
        pEntry i (by omega), takeBelow i (by omega), pTake i (by omega)]
      unfold joinWires
      rw [ite_eq_left (by omega : i + 1 < s), pWire (i + 1) (by omega)]
    · rcases Nat.lt_or_ge i s with root | after
      · obtain rfl : i = s - 1 := by omega
        rw [restEq, List.getElem?_append_right (by omega), size, Nat.sub_self,
          takeBelow (s - 1) le_rfl, pTake (s - 1) (by omega), ← answered, qFirst]
        unfold joinWires
        rw [ite_eq_right (by omega : ¬ s - 1 + 1 < s), ite_eq_left (by omega : s - 1 + 1 = s)]
        rfl
      · obtain ⟨k, rfl⟩ : ∃ k, i = s + k := ⟨i - s, by omega⟩
        rw [restEq, List.getElem?_append_right (by omega), size,
          show s + k - (s - 1) = k + 1 by omega, List.getElem?_cons_succ, qEntry k (by omega),
          takeAbove k (by omega), qTake k (by omega)]
        unfold joinWires
        rw [ite_eq_right (by omega : ¬ s + k + 1 < s), ite_eq_right (by omega : ¬ s + k + 1 = s),
          show s + k + 1 - s = k + 1 by omega]
  have firstEq : (joinPrefix one (merge pt) pt (FinalCommon.played (bytes pt) bt)).first =
      joinWires s (merge pt) pt ((bytes pt).run bt) 0 := by
    unfold joinWires
    rw [ite_eq_left (by omega : 0 < s)]
    rfl
  have path := path_eq_take (fun _ => True) _ table _ firstEq entries (s + t) le_rfl
  show (transcript (s + t) fun _ => True).path ((joinProver one merge prefixer bytes).run table)
    table (s + t) = _
  rw [joinProver_run, path]
  exact Prefix.ext rfl (List.take_of_length_le (joinPrefix one (merge pt) pt
    (FinalCommon.played (bytes pt) bt)).short)

/-- The count `Protocol.Spread` of the joined prover. A prover `prefixer` whose queries have
stages before `s` and at most `Q_T` different keys of each stage, and byte provers with at most
`Q_B` different keys of each stage, give a joined prover with at most `max (Q_T + 1) Q_B`
different keys of each stage: below the stage `s` the keys of `prefixer` and the key of the
prefix, from the stage `s` the joined keys of the byte prover. -/
theorem joinProver_spread (accept : Prefix Wire Reply (s + t) → Prop)
    (acceptB : Prefix Wire Reply t → Prop) {queriesT queriesB : ℕ}
    (early : ∀ table, ∀ key ∈ prefixer.queries table, key.rest.length < s)
    (spreadT : (transcript (s + t) accept).Spread prefixer queriesT)
    (spreadB : ∀ p, (transcript t acceptB).Spread (bytes p) queriesB) :
    (transcript (s + t) accept).Spread (joinProver one merge prefixer bytes)
      (max (queriesT + 1) queriesB) := by
  intro table level
  have pLen : (joinPoint s prefixer table).rest.length = s :=
    (transcript (s + t) fun _ => True).stage_path (prefixer.run table) table
      (Nat.le_add_right s t)
  have walked : ∀ offset < s, ∀ anchor,
      Address.trim level ((transcript (s + t) fun _ => True).path (prefixer.run table) table
        offset).address = some anchor →
      level < s ∧ anchor =
        ((transcript (s + t) fun _ => True).path (prefixer.run table) table level).address := by
    intro offset inside anchor trimmed
    have stage : ((transcript (s + t) fun _ => True).path (prefixer.run table) table
        offset).rest.length = offset :=
      (transcript (s + t) fun _ => True).stage_path (prefixer.run table) table
        (show offset ≤ s + t by omega)
    obtain ⟨-, rank⟩ := Address.trim_rank trimmed
    rw [Prefix.length_address, stage] at rank
    rw [show Address.trim level ((transcript (s + t) fun _ => True).path (prefixer.run table) table
        offset).address = _ from (transcript (s + t) fun _ => True).trim_address level _,
      (transcript (s + t) fun _ => True).cut_path (prefixer.run table) table rank
        (show offset ≤ s + t by omega), Option.map_some] at trimmed
    exact ⟨by omega, (Option.some.inj trimmed).symm⟩
  show ∃ anchors : Finset (Address Wire (s + t)), anchors.card ≤ max (queriesT + 1) queriesB ∧
    ∀ key ∈ (joinProver one merge prefixer bytes).queries table, ∀ anchor,
      Address.trim level key = some anchor → anchor ∈ anchors
  rw [joinProver_queries]
  by_cases below : level < s
  · obtain ⟨anchorsT, cardT, holdsT⟩ := spreadT table level
    refine ⟨insert ((transcript (s + t) fun _ => True).path (prefixer.run table) table
      level).address anchorsT, (Finset.card_insert_le _ _).trans (by omega), ?_⟩
    intro key member anchor trimmed
    rcases List.mem_append.mp member with fromT | later
    · exact Finset.mem_insert_of_mem (holdsT key fromT anchor trimmed)
    · rcases List.mem_append.mp later with walk | byte
      · obtain ⟨offset, inside, rfl⟩ := List.mem_map.mp walk
        rw [(walked offset (List.mem_range.mp inside) anchor trimmed).2]
        exact Finset.mem_insert_self _ _
      · obtain ⟨a, -, rfl⟩ := List.mem_map.mp byte
        rw [joinAddress_trim_below one (merge (joinPoint s prefixer table)) (by omega) a below] at trimmed
        have taken := path_take (fun _ => True) (prefixer.run table) table (Nat.le_of_lt below)
          (show s ≤ s + t by omega)
        rw [← Option.some.inj trimmed]
        change ((joinPoint s prefixer table).take level).address ∈ _
        rw [show (joinPoint s prefixer table).take level = _ from taken]
        exact Finset.mem_insert_self _ _
  · obtain ⟨j, rfl⟩ : ∃ j, level = s + j := ⟨level - s, by omega⟩
    obtain ⟨anchorsB, cardB, holdsB⟩ := spreadB (joinPoint s prefixer table) (fun a => table (joinAddress one (merge (joinPoint s prefixer table)) (joinPoint s prefixer table) a)) j
    refine ⟨anchorsB.image (joinAddress one (merge (joinPoint s prefixer table)) (joinPoint s prefixer table)),
      Finset.card_image_le.trans (cardB.trans (le_max_right _ _)), ?_⟩
    intro key member anchor trimmed
    rcases List.mem_append.mp member with fromT | later
    · have rank := (Address.trim_rank trimmed).2
      have := early table key fromT
      omega
    · rcases List.mem_append.mp later with walk | byte
      · obtain ⟨offset, inside, rfl⟩ := List.mem_map.mp walk
        exact absurd (walked offset (List.mem_range.mp inside) anchor trimmed).1 below
      · obtain ⟨a, queried, rfl⟩ := List.mem_map.mp byte
        rw [joinAddress_trim_above one (merge (joinPoint s prefixer table)) (by omega) a j] at trimmed
        obtain ⟨anchorB, trimmedB, rfl⟩ := Option.map_eq_some_iff.mp trimmed
        exact Finset.mem_image_of_mem _ (holdsB a queried anchorB trimmedB)

end Joined

end Prover

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
