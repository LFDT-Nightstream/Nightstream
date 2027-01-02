import ProtogaLattice.Proofs.Transcript.Duplex.Layout
import ProtogaLattice.Proofs.Transcript.Duplex.Squeeze
import ProtogaLattice.Proofs.Transcript.Duplex.Separation
import ProtogaLattice.Proofs.Security.Oracle.Traced

/-!
# The sponge's calls among known pairs

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

Facts about DR-008's sponge (`Spec.Transcript.Duplex.Model`) that the compilation of a game
uses, in the adding mode of `Proofs.Transcript.Duplex.Trace`. They are the adding-mode
counterparts of the properties of BackTrack that Chiesa and Orrù prove for their simulator
(ePrint 2025/536, Section 5.2 and Claim 5.19).

* `squeeze_trace_add`, `squeeze_last_block`: the calls of a squeeze of `a + b` elements are those
  of `a` and then of `b`; from a full squeeze position, the last `t ≤ r` elements cost one call,
  at the block, and are the first `t` elements of its answer's rate.
* `rest`, `squeeze_within`, `squeeze_last_call`: the elements of the rate not yet squeezed; a
  squeeze of no more than those makes no call; a longer one ends with a call whose answer it
  reads from the start, and leaves the rest of that answer's rate.
* `endState`, `callsOf`: the state after operations from a tag, and their calls.
* `calls_subset_or_last`: if the calls of a run are among known pairs and one new pair whose
  output capacity is no input's, they are all known, or the new pair is the last call and the
  others are known. `calls_subset_of_new_input`: a new pair whose input capacity is no output's
  and not the tag is no call.
* `blocks_eq_of_block_eq`: where chains are unique, two runs from the tag that end at one state
  added the same blocks.
* `Diverged`, `blocks_ne_of_diverged`: two runs that absorb different vectors of one length after
  the same operations add different blocks, whatever follows.
-/

namespace ProtogaLattice.RoK

namespace OracleComp

variable {T V α : Type*}

theorem trace_foldlM_concat {β γ : Type} (f : β → γ → OracleComp T V β) (O : T → V) (o : γ) :
    ∀ (xs : List γ) (b : β),
      ((xs ++ [o]).foldlM f b).trace O =
        (xs.foldlM f b).trace O ++ (f ((xs.foldlM f b).run O) o).trace O
  | [], b => by
    simp only [List.nil_append, List.foldlM_cons, List.foldlM_nil, bind_eq, trace_bind]
    exact List.append_nil _
  | x :: xs, b => by
    simp only [List.cons_append, List.foldlM_cons, bind_eq, trace_bind, run_bind,
      trace_foldlM_concat f O o xs, List.append_assoc]

theorem run_foldlM_concat {β γ : Type} (f : β → γ → OracleComp T V β) (O : T → V) (o : γ)
    (xs : List γ) (b : β) :
    ((xs ++ [o]).foldlM f b).run O = (f ((xs.foldlM f b).run O) o).run O := by
  rw [run_foldlM, run_foldlM, List.foldl_append]
  rfl

end OracleComp

theorem List.prefix_or_diverge {β : Type*} [DecidableEq β] :
    ∀ l₁ l₂ : List β, l₁ <+: l₂ ∨ l₂ <+: l₁ ∨
      ∃ P a b T₁ T₂, a ≠ b ∧ l₁ = P ++ a :: T₁ ∧ l₂ = P ++ b :: T₂
  | [], l₂ => Or.inl l₂.nil_prefix
  | a :: l₁, [] => Or.inr (Or.inl (List.nil_prefix))
  | a :: l₁, b :: l₂ => by
    by_cases hab : a = b
    · subst hab
      rcases List.prefix_or_diverge l₁ l₂ with h | h | ⟨P, x, y, T₁, T₂, hxy, h₁, h₂⟩
      · exact Or.inl ((List.prefix_cons_inj a).mpr h)
      · exact Or.inr (Or.inl ((List.prefix_cons_inj a).mpr h))
      · exact Or.inr (Or.inr ⟨a :: P, x, y, T₁, T₂, hxy, by rw [h₁]; rfl, by rw [h₂]; rfl⟩)
    · exact Or.inr (Or.inr ⟨[], a, b, l₁, l₂, hab, rfl, rfl⟩)

namespace Duplex

section Squeeze

variable {F : Type*} [Zero F] {r c : ℕ}

theorem squeezeOne_trace (st : DState F r c) (O : Block F r c → Block F r c) :
    (squeezeOne st).trace O =
      if st.squeezePos = Fin.last r then [(st.block, O st.block)] else [] := by
  unfold squeezeOne
  split <;> rfl

theorem squeeze_trace_succ (st : DState F r c) (n : ℕ) (O : Block F r c → Block F r c) :
    (squeeze st (n + 1)).trace O =
      (squeezeOne st).trace O ++ (squeeze ((squeezeOne st).run O).2 n).trace O := by
  simp [squeeze, OracleComp.trace_bind]

/-- The calls of a squeeze of `a + b` elements are those of `a` and then of `b`. -/
theorem squeeze_trace_add (O : Block F r c → Block F r c) :
    ∀ (a b : ℕ) (st : DState F r c),
      (squeeze st (a + b)).trace O =
        (squeeze st a).trace O ++ (squeeze ((squeeze st a).run O).2 b).trace O
  | 0, b, st => by rw [Nat.zero_add]; rfl
  | a + 1, b, st => by
    rw [Nat.add_right_comm, squeeze_trace_succ, squeeze_trace_succ, squeeze_trace_add O a b,
      squeeze_run_succ, List.append_assoc]

/-- A squeeze that stays within the rate makes no call. -/
theorem squeeze_trace_within (O : Block F r c → Block F r c) :
    ∀ (j : ℕ) (st : DState F r c), st.squeezePos.val + j ≤ r → (squeeze st j).trace O = []
  | 0, _, _ => rfl
  | j + 1, st, hj => by
    have hlt : st.squeezePos.val < r := by omega
    have hne : st.squeezePos ≠ Fin.last r := fun h => by
      rw [h, Fin.val_last] at hlt
      exact lt_irrefl _ hlt
    have hpos : (readAt st).2.squeezePos.val = st.squeezePos.val + 1 := by
      simp [readAt, hlt]
    rw [squeeze_trace_succ, squeezeOne_trace, ite_eq_right hne, squeezeOne_run,
      ite_eq_right hne, List.nil_append]
    exact squeeze_trace_within O j _ (by omega)

/-- From a full squeeze position, a squeeze of `j` rates leaves the squeeze position full. -/
theorem squeezePos_squeeze_blocks (O : Block F r c → Block F r c) (hr : 0 < r) :
    ∀ (j : ℕ) (st : DState F r c), st.squeezePos = Fin.last r →
      ((squeeze st (j * r)).run O).2.squeezePos = Fin.last r
  | 0, st, hfull => by rw [Nat.zero_mul]; exact hfull
  | j + 1, st, hfull => by
    rw [Nat.succ_mul, Nat.add_comm (j * r) r, squeeze_run_add, squeeze_run_block O st hfull hr]
    exact squeezePos_squeeze_blocks O hr j _ rfl

/-- **The last rate of a squeeze.** From a full squeeze position, a squeeze of `0 < t ≤ r`
elements calls the permutation once, at the block, returns the first `t` elements of the answer's
rate and leaves the answer as the block. -/
theorem squeeze_last_block (O : Block F r c → Block F r c) (st : DState F r c)
    (hfull : st.squeezePos = Fin.last r) {t : ℕ} (ht : 0 < t) (htr : t ≤ r) :
    (squeeze st t).trace O = [(st.block, O st.block)] ∧
      ((squeeze st t).run O).1 = (List.ofFn (O st.block).1).take t ∧
      ((squeeze st t).run O).2.block = O st.block := by
  obtain ⟨t, rfl⟩ : ∃ t', t = t' + 1 := ⟨t - 1, by omega⟩
  have hr : 0 < r := by omega
  have hread : readAt (⟨O st.block, 0, 0⟩ : DState F r c) =
      ((O st.block).1 ⟨0, hr⟩, ⟨O st.block, 0, ⟨0 + 1, by omega⟩⟩) := by
    simp [readAt, hr]
  refine ⟨?_, ?_, ?_⟩
  · rw [squeeze_trace_succ, squeezeOne_trace, ite_eq_left hfull, squeezeOne_run,
      ite_eq_left hfull, hread, squeeze_trace_within O t _ (by simp only; omega)]
    rfl
  · have hsplit := squeeze_run_add O (t + 1) (r - (t + 1)) st
    rw [show t + 1 + (r - (t + 1)) = r by omega, squeeze_run_block O st hfull hr] at hsplit
    have hlen := length_squeeze_run O (t + 1) st
    have := congrArg (fun p : List F × DState F r c => p.1.take (t + 1)) hsplit
    simp only [List.take_left' hlen] at this
    exact this.symm
  · rw [squeeze_run_succ, squeezeOne_run, ite_eq_left hfull, hread,
      squeeze_run_within O t _ (by simp only; omega)]

/-- The elements of the rate that a squeeze reads before its next call. -/
def rest (st : DState F r c) : List F :=
  (List.ofFn st.block.1).drop st.squeezePos.val

omit [Zero F] in
theorem length_rest (st : DState F r c) : (rest st).length = r - st.squeezePos.val := by
  simp [rest]

omit [Zero F] in
theorem rest_of_full {st : DState F r c} (hfull : st.squeezePos = Fin.last r) : rest st = [] := by
  refine List.eq_nil_of_length_eq_zero ?_
  rw [length_rest, hfull, Fin.val_last, Nat.sub_self]

omit [Zero F] in
theorem full_of_rest {st : DState F r c} (empty : rest st = []) :
    st.squeezePos = Fin.last r := by
  have len := length_rest st
  rw [empty, List.length_nil] at len
  have := st.squeezePos.isLt
  exact Fin.ext (by rw [Fin.val_last]; omega)

/-- **A squeeze within the rate.** A squeeze of no more elements than the rate still holds makes
no call, returns the first of them, keeps the block and leaves the others. -/
theorem squeeze_within (O : Block F r c → Block F r c) (st : DState F r c) {n : ℕ}
    (hn : n ≤ (rest st).length) :
    (squeeze st n).trace O = [] ∧ ((squeeze st n).run O).1 = (rest st).take n ∧
      rest ((squeeze st n).run O).2 = (rest st).drop n ∧
      ((squeeze st n).run O).2.block = st.block := by
  rw [length_rest] at hn
  have room : st.squeezePos.val + n ≤ r := by
    have := st.squeezePos.isLt
    omega
  refine ⟨squeeze_trace_within O n st room, ?_, ?_, ?_⟩
  · rw [squeeze_run_within O n st room]
    refine List.ext_getElem (by simp [rest]; omega) fun i h₁ h₂ => ?_
    simp [rest]
  · rw [squeeze_run_within O n st room]
    simp [rest, Nat.add_comm]
  · rw [squeeze_run_within O n st room]

/-- A squeeze of all the rate holds leaves the squeeze position full. -/
theorem squeezePos_squeeze_rest (O : Block F r c → Block F r c) (st : DState F r c) :
    ((squeeze st (rest st).length).run O).2.squeezePos = Fin.last r := by
  refine full_of_rest ?_
  rw [(squeeze_within O st le_rfl).2.2.1, List.drop_length]

/-- A squeeze of all the rate holds and `j` more rates leaves the squeeze position full. -/
theorem squeezePos_squeeze_rest_blocks (O : Block F r c → Block F r c) (hr : 0 < r) (j : ℕ)
    (st : DState F r c) :
    ((squeeze st ((rest st).length + j * r)).run O).2.squeezePos = Fin.last r := by
  rw [squeeze_run_add]
  exact squeezePos_squeeze_blocks O hr j _ (squeezePos_squeeze_rest O st)

/-- A squeeze of more elements than the rate holds and `j` more rates calls at the block that
those leave. -/
theorem mem_squeeze_trace_of_rest_lt (O : Block F r c → Block F r c) (hr : 0 < r)
    (st : DState F r c) {j n : ℕ} (hn : (rest st).length + j * r < n) :
    (((squeeze st ((rest st).length + j * r)).run O).2.block,
        O ((squeeze st ((rest st).length + j * r)).run O).2.block) ∈ (squeeze st n).trace O := by
  obtain ⟨b, rfl⟩ : ∃ b, n = (rest st).length + j * r + (b + 1) :=
    ⟨n - ((rest st).length + j * r) - 1, by omega⟩
  rw [squeeze_trace_add, squeeze_trace_succ, squeezeOne_trace,
    ite_eq_left (squeezePos_squeeze_rest_blocks O hr j st)]
  simp

/-- From a full squeeze position, a squeeze of `0 < t ≤ r` elements leaves the rest of the
answer's rate. -/
theorem rest_squeeze_last (O : Block F r c → Block F r c) (st : DState F r c)
    (hfull : st.squeezePos = Fin.last r) {t : ℕ} (ht : 0 < t) (htr : t ≤ r) :
    rest ((squeeze st t).run O).2 = (List.ofFn (O st.block).1).drop t := by
  obtain ⟨t, rfl⟩ : ∃ t', t = t' + 1 := ⟨t - 1, by omega⟩
  have hr : 0 < r := by omega
  have hread : readAt (⟨O st.block, 0, 0⟩ : DState F r c) =
      ((O st.block).1 ⟨0, hr⟩, ⟨O st.block, 0, ⟨0 + 1, by omega⟩⟩) := by
    simp [readAt, hr]
  rw [squeeze_run_succ, squeezeOne_run, ite_eq_left hfull, hread,
    squeeze_run_within O t _ (by simp only; omega)]
  simp [rest, Nat.add_comm]

/-- **The last call of a squeeze.** A squeeze of all the rate holds, `j` more rates and
`0 < m ≤ r` more elements ends with one call at the block that the rates leave: it returns the
first `m` elements of the answer's rate, and leaves the answer as the block with the rest of its
rate. -/
theorem squeeze_last_call (O : Block F r c → Block F r c) (hr : 0 < r) (st : DState F r c)
    (j : ℕ) {m : ℕ} (hm : 0 < m) (hmr : m ≤ r) :
    (squeeze st ((rest st).length + j * r + m)).trace O =
        (squeeze st ((rest st).length + j * r)).trace O ++
          [(((squeeze st ((rest st).length + j * r)).run O).2.block,
            O ((squeeze st ((rest st).length + j * r)).run O).2.block)] ∧
      ((squeeze st ((rest st).length + j * r + m)).run O).1 =
        ((squeeze st ((rest st).length + j * r)).run O).1 ++
          (List.ofFn (O ((squeeze st ((rest st).length + j * r)).run O).2.block).1).take m ∧
      ((squeeze st ((rest st).length + j * r + m)).run O).2.block =
        O ((squeeze st ((rest st).length + j * r)).run O).2.block ∧
      rest ((squeeze st ((rest st).length + j * r + m)).run O).2 =
        (List.ofFn (O ((squeeze st ((rest st).length + j * r)).run O).2.block).1).drop m := by
  have full := squeezePos_squeeze_rest_blocks O hr j st
  obtain ⟨tr, run, blk⟩ := squeeze_last_block O _ full hm hmr
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [squeeze_trace_add, tr]
  · rw [squeeze_run_add, run]
  · rw [squeeze_run_add]
    exact blk
  · rw [squeeze_run_add]
    exact rest_squeeze_last O _ full hm hmr

omit [Zero F] in
/-- A count of squeezed elements is within what the rate holds, or all of it, some rates and
`0 < m ≤ r` more. -/
theorem squeeze_count_cases (hr : 0 < r) (st : DState F r c) (n : ℕ) :
    n ≤ (rest st).length ∨ ∃ j m, n = (rest st).length + j * r + m ∧ 0 < m ∧ m ≤ r := by
  by_cases within : n ≤ (rest st).length
  · exact Or.inl within
  · refine Or.inr ⟨(n - (rest st).length - 1) / r, (n - (rest st).length - 1) % r + 1, ?_,
      Nat.succ_pos _, Nat.mod_lt _ hr⟩
    have := Nat.div_add_mod (n - (rest st).length - 1) r
    rw [Nat.mul_comm] at this
    omega

end Squeeze

section Run

variable {F : Type} [Add F] [Zero F] {r c : ℕ}

/-- The sponge's state after the operations `E` from `tag`, on `O`. -/
def endState (tag : Fin c → F) (O : Block F r c → Block F r c) (E : List (SpongeOp F)) :
    DState F r c :=
  ((run tag E).run O).1

/-- The calls of the operations `E` from `tag`, on `O`, oldest first. -/
def callsOf (tag : Fin c → F) (O : Block F r c → Block F r c) (E : List (SpongeOp F)) :
    List (Block F r c × Block F r c) :=
  (run tag E).trace O

variable (tag : Fin c → F) (O : Block F r c → Block F r c)

theorem endState_nil : endState tag O [] = init tag := rfl

theorem callsOf_nil : callsOf tag O [] = [] := rfl

theorem endState_concat_absorb (E : List (SpongeOp F)) (v : List F) :
    endState tag O (E ++ [.absorb v]) = (absorb (endState tag O E) v).run O := by
  unfold endState run
  rw [OracleComp.run_foldlM_concat]
  simp [step]

theorem callsOf_concat_absorb (E : List (SpongeOp F)) (v : List F) :
    callsOf tag O (E ++ [.absorb v]) =
      callsOf tag O E ++ (absorb (endState tag O E) v).trace O := by
  unfold callsOf endState run
  rw [OracleComp.trace_foldlM_concat]
  simp [step]

theorem endState_concat_squeeze (E : List (SpongeOp F)) (n : ℕ) :
    endState tag O (E ++ [.squeeze n]) = ((squeeze (endState tag O E) n).run O).2 := by
  unfold endState run
  rw [OracleComp.run_foldlM_concat]
  simp [step]

theorem callsOf_concat_squeeze (E : List (SpongeOp F)) (n : ℕ) :
    callsOf tag O (E ++ [.squeeze n]) =
      callsOf tag O E ++ (squeeze (endState tag O E) n).trace O := by
  unfold callsOf endState run
  rw [OracleComp.trace_foldlM_concat]
  simp [step]

end Run

section Calls

variable {F : Type} [AddMonoid F] {r c : ℕ} {O : Block F r c → Block F r c}

/-- In a trace that follows its blocks, a call whose answer has a capacity that no call's input
has is the last call. -/
theorem follows_last_of_cap {cnew : Fin c → F} :
    ∀ {base s : Block F r c} {ds : List (Fin r → F)} {tr : List (Block F r c × Block F r c)},
      Follows O base ds tr s → (∀ e ∈ tr, e.1.2 ≠ cnew) →
        ∀ (tr₁ : List (Block F r c × Block F r c)) (q o : Block F r c)
          (tr₂ : List (Block F r c × Block F r c)),
          tr = tr₁ ++ (q, o) :: tr₂ → o.2 = cnew → tr₂ = []
  | _, _, [], [], hf, _, _, _, _, _, _, _ => hf.elim
  | _, _, [_], [], _, _, tr₁, _, _, _, htr, _ => by cases tr₁ <;> simp at htr
  | _, _, _ :: _ :: _, [], hf, _, _, _, _, _, _, _ => hf.elim
  | _, _, [], _ :: _, hf, _, _, _, _, _, _, _ => hf.elim
  | base, s, d :: ds, (q', o') :: tr, ⟨_, _, hf⟩, hin, tr₁, q, o, tr₂, htr, ho => by
    cases tr₁ with
    | nil =>
      simp only [List.nil_append, List.cons.injEq, Prod.mk.injEq] at htr
      obtain ⟨⟨-, rfl⟩, rfl⟩ := htr
      cases tr with
      | nil => rfl
      | cons e tr =>
        cases ds with
        | nil => exact hf.elim
        | cons d' ds =>
          obtain ⟨hq, -, -⟩ := hf
          exact absurd (by rw [hq]; exact ho) (hin e (by simp))
    | cons e tr₁ =>
      simp only [List.cons_append, List.cons.injEq] at htr
      exact follows_last_of_cap hf (fun e he => hin e (List.mem_cons_of_mem _ he)) tr₁ q o tr₂
        htr.2 ho

/-- In a trace that follows its blocks from a base of another capacity, no call's input has a
capacity that no call's answer has. -/
theorem follows_input_cap_ne {cnew : Fin c → F} :
    ∀ {base s : Block F r c} {ds : List (Fin r → F)} {tr : List (Block F r c × Block F r c)},
      Follows O base ds tr s → base.2 ≠ cnew → (∀ e ∈ tr, e.2.2 ≠ cnew) →
        ∀ e ∈ tr, e.1.2 ≠ cnew
  | _, _, _, [], _, _, _, _, he => absurd he List.not_mem_nil
  | _, _, [], _ :: _, hf, _, _, _, _ => hf.elim
  | base, s, d :: ds, (q, o) :: tr, ⟨hq, _, hf⟩, hbase, hout, e, he => by
    rcases List.mem_cons.mp he with rfl | he
    · rw [hq]
      exact hbase
    · exact follows_input_cap_ne hf (hout (q, o) (by simp))
        (fun e he => hout e (List.mem_cons_of_mem _ he)) e he

variable (tag : Fin c → F) (E : List (SpongeOp F))

/-- **A new forward pair is the last call.** If the calls of a run are known pairs or one new pair
whose answer's capacity is no known input's and not its own input's, then all of them are known,
or the new pair is the last call and the calls before it are known. -/
theorem calls_subset_or_last {h : List (Block F r c × Block F r c)} {x u : Block F r c}
    (hself : x.2 ≠ u.2) (hin : ∀ q ∈ h, q.1.2 ≠ u.2)
    (sub : ∀ e ∈ callsOf tag O E, e ∈ (x, u) :: h) :
    (∀ e ∈ callsOf tag O E, e ∈ h) ∨
      ∃ T, callsOf tag O E = T ++ [(x, u)] ∧ ∀ e ∈ T, e ∈ h := by
  by_cases all : ∀ e ∈ callsOf tag O E, e ∈ h
  · exact Or.inl all
  · right
    have hf := follows_run O tag E
    have caps : ∀ e ∈ callsOf tag O E, e.1.2 ≠ u.2 := by
      intro e he
      rcases List.mem_cons.mp (sub e he) with rfl | he'
      · exact hself
      · exact hin e he'
    simp only [not_forall] at all
    obtain ⟨e, he, hne⟩ := all
    obtain rfl : e = (x, u) := (List.mem_cons.mp (sub e he)).resolve_right hne
    obtain ⟨T₁, T₂, hT⟩ := List.append_of_mem he
    obtain rfl : T₂ = [] := follows_last_of_cap hf caps T₁ x u T₂ hT rfl
    refine ⟨T₁, hT, fun e he₁ => ?_⟩
    have hmem : e ∈ callsOf tag O E := by rw [hT]; exact List.mem_append_left _ he₁
    refine (List.mem_cons.mp (sub e hmem)).resolve_left fun heq => ?_
    subst heq
    obtain ⟨A, B, hAB⟩ := List.append_of_mem he₁
    have := follows_last_of_cap hf caps A x u (B ++ [(x, u)])
      (by show callsOf tag O E = _; rw [hT, hAB, List.append_assoc]; rfl) rfl
    simp at this

/-- **A new backward pair is no call.** If the calls of a run are known pairs or one new pair
whose input's capacity is not the tag, no known answer's and not its own answer's, then all of
them are known. -/
theorem calls_subset_of_new_input {h : List (Block F r c × Block F r c)} {u y : Block F r c}
    (htag : tag ≠ u.2) (hself : y.2 ≠ u.2) (hout : ∀ q ∈ h, q.2.2 ≠ u.2)
    (sub : ∀ e ∈ callsOf tag O E, e ∈ (u, y) :: h) : ∀ e ∈ callsOf tag O E, e ∈ h := by
  have hf := follows_run O tag E
  have outs : ∀ e ∈ callsOf tag O E, e.2.2 ≠ u.2 := by
    intro e he
    rcases List.mem_cons.mp (sub e he) with rfl | he'
    · exact hself
    · exact hout e he'
  intro e he
  refine (List.mem_cons.mp (sub e he)).resolve_left fun heq => ?_
  exact follows_input_cap_ne hf htag outs e he (by rw [heq])

end Calls

section Blocks

variable {F : Type} [AddCommGroup F] {r c : ℕ} {O : Block F r c → Block F r c}

/-- **One state, one list of blocks.** Where chains are unique among pairs that hold the calls of
two runs from the tag, runs that end at the same block added the same blocks. -/
theorem blocks_eq_of_block_eq {roots : Finset (Fin c → F)} {tag : Fin c → F} (htag : tag ∈ roots)
    {h : List (Block F r c × Block F r c)} (hu : ChainsUnique roots h)
    {E₁ E₂ : List (SpongeOp F)} (h₁ : ∀ e ∈ callsOf tag O E₁, e ∈ h)
    (h₂ : ∀ e ∈ callsOf tag O E₂, e ∈ h)
    (hend : (endState tag O E₁).block = (endState tag O E₂).block) :
    blocks (r := r) tag E₁ = blocks tag E₂ := by
  have b₁ := backTrack_run_end (O := O) htag E₁ hu h₁
  have b₂ := backTrack_run_end (O := O) htag E₂ hu h₂
  have : (Search.found (tag, (blocks (r := r) tag E₁).reverse) : Search _) =
      .found (tag, (blocks tag E₂).reverse) := by
    rw [← b₁, ← b₂]
    exact congrArg _ hend
  simp only [Search.found.injEq, Prod.mk.injEq, true_and, List.reverse_inj] at this
  exact this

/-- Two lists of operations that absorb different vectors of one length after the same
operations. -/
def Diverged (E₁ E₂ : List (SpongeOp F)) : Prop :=
  ∃ P v₁ v₂ T₁ T₂, v₁ ≠ v₂ ∧ v₁.length = v₂.length ∧
    E₁ = P ++ .absorb v₁ :: T₁ ∧ E₂ = P ++ .absorb v₂ :: T₂

omit [AddCommGroup F] in
theorem Diverged.append {E₁ E₂ : List (SpongeOp F)} (h : Diverged E₁ E₂)
    (s₁ s₂ : List (SpongeOp F)) : Diverged (E₁ ++ s₁) (E₂ ++ s₂) := by
  obtain ⟨P, v₁, v₂, T₁, T₂, hne, hlen, rfl, rfl⟩ := h
  exact ⟨P, v₁, v₂, T₁ ++ s₁, T₂ ++ s₂, hne, hlen, by simp, by simp⟩

namespace Layout

theorem blocks_eq_observed_compile (root : Fin c → F) (xs : List (SpongeOp F)) :
    blocks (r := r) root xs = observed (init root) (compile xs) := by
  rw [observed_eq, exec_ops (init root, []) xs]
  simp only [blocks, run, OracleComp.trace_map, OracleComp.run_map]

theorem observed_append_cancel :
    ∀ (A R₁ R₂ : List (Atom F)) (s : DState F r c),
      observed s (A ++ R₁) = observed s (A ++ R₂) → ∃ s' : DState F r c,
        observed s' R₁ = observed s' R₂
  | [], _, _, s, h => ⟨s, h⟩
  | a :: A, R₁, R₂, s, h => by
    simp only [List.cons_append, observed] at h
    exact observed_append_cancel A R₁ R₂ _ (List.append_cancel_left h)

theorem observed_write_inj (positive : 0 < r) (s : DState F r c) (x y : F)
    (xs ys : List (Atom F))
    (same : observed s (.write x :: xs) = observed s (.write y :: ys)) : x = y := by
  by_cases full : s.absorbPos = Fin.last r
  · have eq : observed (addAt {cleared s with squeezePos := s.squeezePos} x) xs =
        observed (addAt {cleared s with squeezePos := s.squeezePos} y) ys := by
      simp only [observed, stepAtom, full, ite_true, Option.toList_some, List.cons_append,
        List.nil_append] at same
      exact (List.cons.inj same).2
    let t : DState F r c := {cleared s with squeezePos := s.squeezePos}
    have room : t.absorbPos.val < r := positive
    have current := congrArg List.head? eq
    rw [firstRate_eq, firstRate_eq, Option.some.injEq] at current
    have atSlot := congrFun current ⟨t.absorbPos.val, room⟩
    rw [rate_write t xs x room, rate_write t ys y room] at atSlot
    exact add_left_cancel atSlot
  · have room : s.absorbPos.val < r := by
      have upper := s.absorbPos.isLt
      have avoid : s.absorbPos.val ≠ r := fun eq => full (Fin.ext eq)
      omega
    have eq : observed (addAt s x) xs = observed (addAt s y) ys := by
      simpa only [observed, stepAtom, ite_eq_right full, Option.toList_none, List.nil_append]
        using same
    have current := congrArg List.head? eq
    rw [firstRate_eq, firstRate_eq, Option.some.injEq] at current
    have atSlot := congrFun current ⟨s.absorbPos.val, room⟩
    rw [rate_write s xs x room, rate_write s ys y room] at atSlot
    exact add_left_cancel atSlot

end Layout

open Layout in
/-- **Diverged runs add different blocks.** At a positive rate, runs that absorb different vectors
of one length after the same operations do not add the same blocks. -/
theorem blocks_ne_of_diverged [DecidableEq F] (positive : 0 < r) (tag : Fin c → F)
    {E₁ E₂ : List (SpongeOp F)} (h : Diverged E₁ E₂) :
    blocks (r := r) tag E₁ ≠ blocks tag E₂ := by
  obtain ⟨P, v₁, v₂, T₁, T₂, hne, hlen, rfl, rfl⟩ := h
  intro same
  rcases List.prefix_or_diverge v₁ v₂ with hp | hp | ⟨a, x, y, b₁, b₂, hxy, rfl, rfl⟩
  · exact hne (hp.eq_of_length hlen)
  · exact hne (hp.eq_of_length hlen.symm).symm
  · rw [blocks_eq_observed_compile, blocks_eq_observed_compile] at same
    have shape : ∀ (z : F) (b : List F) (T : List (SpongeOp F)),
        compile (P ++ .absorb (a ++ z :: b) :: T) =
          (compile P ++ a.map Atom.write) ++
            (Atom.write z :: (b.map Atom.write ++ [Atom.mark] ++ compile T)) := by
      intro z b T
      simp [compile, compileOp, List.flatMap_append]
    rw [shape, shape] at same
    obtain ⟨s', hs'⟩ := observed_append_cancel _ _ _ _ same
    exact hxy (observed_write_inj positive s' x y _ _ hs')

end Blocks

end Duplex

end ProtogaLattice.RoK
