import ProtogaLattice.Spec.Transcript.Duplex.Model
import ProtogaLattice.Proofs.Security.Oracle.Trace

/-!
# The duplex sponge's trace in the adding mode, and its backtracking

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, the permutation
step. In Chiesa and Orrù's overwrite mode (ePrint 2025/536, section 3.3) a permutation input's rate
holds the absorbed block itself, and BackTrack (section 5.2) reads it there. DR-008's sponge
(`Spec.Transcript.Duplex.Model`) adds each block into the rate of the permutation's previous output instead. So a
sponge's calls are fixed by its root and the blocks it adds between calls, the blocks depend only
on its operations, not on the permutation, and BackTrack recovers them as differences of rates.

* `clearRate`: the call `(x, y) ↦ (0, y)`. `blocks root ops`: the rates the sponge passes to it,
  then its final rate, oldest first. These are the elements added between two calls, each at its
  position, and zero elsewhere.
* `Follows O base ds tr s`: the trace `tr` of calls that `O` answers starts from `base`. Each query
  is the previous answer, or `base` for the first, with the next block of `ds` added to its rate,
  and `s` is the last answer with the last block added.
* `follows_run`: the sponge's run on any `O` follows its `blocks` from `(0, root)`, the trace of
  the paper's section 5.1 in the adding mode. `follows_prefix`: each query ends the trace before it.
* `backTrack_follows`: where chains are unique among pairs that hold the trace, BackTrack at the
  final state returns the root and the blocks, newest first. `backTrack_run`, `backTrack_run_end`:
  so at each of the sponge's own calls, and at its final state. `backTrack_after`: after any
  adversary, on a trace with no capacity collision.

The paper's BackTrack goes on to parse the absorbed blocks into the instance, the salt and the
prover's messages against the I/O pattern, checking that the rate carries over where nothing was
written. Here it returns the blocks, which the operations fix, and in the adding mode those checks
say that the blocks are zero where nothing was added.
-/

namespace ProtogaLattice.RoK

namespace Duplex

variable {F : Type*} {r c : ℕ}

/-- The call that clears the rate and keeps the capacity. -/
def clearRate [Zero F] (s : Block F r c) : Block F r c :=
  (0, s.2)

/-- The blocks the sponge adds into the rate before each permutation call, and then before its
final state, oldest first: the rates it passes to `clearRate`, then its final rate. -/
def blocks [Add F] [Zero F] (root : Fin c → F) (ops : List (SpongeOp F)) : List (Fin r → F) :=
  ((run root ops).trace clearRate).map (fun e => e.1.1) ++
    [((run root ops).run clearRate).1.block.1]

/-- The trace `tr` of calls that `O` answers, oldest first, adds the blocks `ds` from `base` and
ends at `s`: each query is the previous answer, `base` for the first, with the next block added to
its rate, and `s` is the last answer with the last block added. -/
def Follows [Add F] (O : Block F r c → Block F r c) (base : Block F r c) (ds : List (Fin r → F))
    (tr : List (Block F r c × Block F r c)) (s : Block F r c) : Prop :=
  match tr, ds with
  | [], [d] => s = (base.1 + d, base.2)
  | (q, o) :: tr, d :: ds => q = (base.1 + d, base.2) ∧ o = O q ∧ Follows O o ds tr s
  | _, _ => False

/-! ## The trace against `O` and against `clearRate` -/

/-- Two sponge states with the same positions, the first's rate `base`'s plus the second's and its
capacity `base`'s. -/
def Shifted [Add F] (base : Block F r c) (st st' : DState F r c) : Prop :=
  st.absorbPos = st'.absorbPos ∧ st.squeezePos = st'.squeezePos ∧
    st.block = (base.1 + st'.block.1, base.2)

/-- Two traces of calls, answered by `O` and by `clearRate`, from states shifted by `base`, ending
at the base `e`: each `O` query is the current base with the other query's rate added, and its
answer is the next base. -/
def Coupled [Add F] (O : Block F r c → Block F r c) :
    Block F r c → List (Block F r c × Block F r c) → List (Block F r c × Block F r c) →
      Block F r c → Prop
  | base, [], [], e => e = base
  | base, (q, o) :: tr, (q', _) :: tr', e =>
    q = (base.1 + q'.1, base.2) ∧ o = O q ∧ Coupled O o tr tr' e
  | _, _, _, _ => False

section Coupling

variable [AddMonoid F] (O : Block F r c → Block F r c)

theorem coupled_append {base m e : Block F r c} :
    ∀ {tr₁ tr₁' tr₂ tr₂' : List (Block F r c × Block F r c)},
      Coupled O base tr₁ tr₁' m → Coupled O m tr₂ tr₂' e →
        Coupled O base (tr₁ ++ tr₂) (tr₁' ++ tr₂') e
  | [], [], _, _, h₁, h₂ => by
    obtain rfl : m = base := h₁
    exact h₂
  | (q, o) :: tr₁, (q', o') :: tr₁', _, _, ⟨hq, ho, h₁⟩, h₂ =>
    ⟨hq, ho, coupled_append (base := o) h₁ h₂⟩

theorem shifted_addAt {base : Block F r c} {st st' : DState F r c} (h : Shifted base st st')
    (x : F) : Shifted base (addAt st x) (addAt st' x) := by
  obtain ⟨ha, hs, hb⟩ := h
  unfold addAt
  by_cases hlt : st.absorbPos.val < r
  · have hlt' : st'.absorbPos.val < r := ha ▸ hlt
    simp only [hlt, hlt', ↓reduceDIte]
    refine ⟨by simp [ha], hs, ?_⟩
    simp only [hb]
    refine Prod.ext ?_ rfl
    funext j
    by_cases hj : j = ⟨st.absorbPos, hlt⟩
    · subst hj
      have hi : (⟨st'.absorbPos, hlt'⟩ : Fin r) = ⟨st.absorbPos, hlt⟩ := Fin.ext (by simp [ha])
      simp [hi, add_assoc]
    · have hj' : j ≠ ⟨st'.absorbPos, hlt'⟩ := fun h => hj (h.trans (Fin.ext (by simp [ha])))
      simp [Function.update_of_ne hj, Function.update_of_ne hj']
  · have hlt' : ¬ st'.absorbPos.val < r := ha ▸ hlt
    simp only [hlt, hlt', ↓reduceDIte]
    exact ⟨ha, hs, hb⟩

theorem shifted_readAt {base : Block F r c} {st st' : DState F r c}
    (h : Shifted base st st') : Shifted base (readAt st).2 (readAt st').2 := by
  obtain ⟨ha, hs, hb⟩ := h
  unfold readAt
  by_cases hlt : st.squeezePos.val < r
  · have hlt' : st'.squeezePos.val < r := hs ▸ hlt
    simp only [hlt, hlt', ↓reduceDIte]
    exact ⟨ha, by simp [hs], hb⟩
  · have hlt' : ¬ st'.squeezePos.val < r := hs ▸ hlt
    simp only [hlt, hlt', ↓reduceDIte]
    exact ⟨ha, hs, hb⟩

/-- A call from shifted states: the queries are coupled, and the states after it are shifted by its
answer. -/
theorem shifted_call {base : Block F r c} {st st' : DState F r c} (h : Shifted base st st')
    (a s : Fin (r + 1)) :
    Coupled O base [(st.block, O st.block)] [(st'.block, clearRate st'.block)] (O st.block) ∧
      Shifted (O st.block) ⟨O st.block, a, s⟩ ⟨clearRate st'.block, a, s⟩ :=
  ⟨⟨h.2.2, rfl, rfl⟩, rfl, rfl, by simp [clearRate]⟩

theorem coupled_absorbOne {base : Block F r c} {st st' : DState F r c} (h : Shifted base st st')
    (x : F) :
    ∃ e, Coupled O base ((absorbOne st x).trace O) ((absorbOne st' x).trace clearRate) e ∧
      Shifted e ((absorbOne st x).run O) ((absorbOne st' x).run clearRate) := by
  unfold absorbOne
  by_cases hl : st.absorbPos = Fin.last r
  · have hl' : st'.absorbPos = Fin.last r := h.1 ▸ hl
    simp only [hl, hl', ↓reduceIte, OracleComp.trace_map, OracleComp.trace_ask,
      OracleComp.run_map, OracleComp.run_ask]
    have hc := shifted_call O h 0 st.squeezePos
    refine ⟨O st.block, hc.1, ?_⟩
    rw [h.2.1] at hc ⊢
    exact shifted_addAt hc.2 x
  · have hl' : ¬ st'.absorbPos = Fin.last r := h.1 ▸ hl
    simp only [hl, hl', ↓reduceIte]
    exact ⟨base, rfl, shifted_addAt h x⟩

theorem coupled_foldlM_absorbOne (xs : List F) :
    ∀ {base : Block F r c} {st st' : DState F r c}, Shifted base st st' →
      ∃ e, Coupled O base ((xs.foldlM absorbOne st).trace O)
          ((xs.foldlM absorbOne st').trace clearRate) e ∧
        Shifted e ((xs.foldlM absorbOne st).run O) ((xs.foldlM absorbOne st').run clearRate) := by
  induction xs with
  | nil => exact fun h => ⟨_, rfl, h⟩
  | cons x xs ih =>
    intro base st st' h
    simp only [List.foldlM_cons, OracleComp.bind_eq, OracleComp.trace_bind, OracleComp.run_bind]
    obtain ⟨e₁, hc₁, hs₁⟩ := coupled_absorbOne O h x
    obtain ⟨e₂, hc₂, hs₂⟩ := ih hs₁
    exact ⟨e₂, coupled_append O hc₁ hc₂, hs₂⟩

theorem coupled_absorb {base : Block F r c} {st st' : DState F r c} (h : Shifted base st st')
    (xs : List F) :
    ∃ e, Coupled O base ((absorb st xs).trace O) ((absorb st' xs).trace clearRate) e ∧
      Shifted e ((absorb st xs).run O) ((absorb st' xs).run clearRate) := by
  unfold absorb
  simp only [OracleComp.trace_map, OracleComp.run_map]
  obtain ⟨e, hc, ha, -, hb⟩ := coupled_foldlM_absorbOne O xs h
  exact ⟨e, hc, ha, rfl, hb⟩

theorem coupled_squeezeOne {base : Block F r c} {st st' : DState F r c}
    (h : Shifted base st st') :
    ∃ e, Coupled O base ((squeezeOne st).trace O) ((squeezeOne st').trace clearRate) e ∧
      Shifted e ((squeezeOne st).run O).2 ((squeezeOne st').run clearRate).2 := by
  unfold squeezeOne
  by_cases hl : st.squeezePos = Fin.last r
  · have hl' : st'.squeezePos = Fin.last r := h.2.1 ▸ hl
    simp only [hl, hl', ↓reduceIte, OracleComp.trace_map, OracleComp.trace_ask,
      OracleComp.run_map, OracleComp.run_ask]
    have hc := shifted_call O h 0 0
    exact ⟨O st.block, hc.1, shifted_readAt hc.2⟩
  · have hl' : ¬ st'.squeezePos = Fin.last r := h.2.1 ▸ hl
    simp only [hl, hl', ↓reduceIte]
    exact ⟨base, rfl, shifted_readAt h⟩

theorem coupled_squeeze (n : ℕ) :
    ∀ {base : Block F r c} {st st' : DState F r c}, Shifted base st st' →
      ∃ e, Coupled O base ((squeeze st n).trace O) ((squeeze st' n).trace clearRate) e ∧
        Shifted e ((squeeze st n).run O).2 ((squeeze st' n).run clearRate).2 := by
  induction n with
  | zero => exact fun h => ⟨_, rfl, h⟩
  | succ n ih =>
    intro base st st' h
    simp only [squeeze, OracleComp.bind_eq, OracleComp.trace_bind, OracleComp.run_bind,
      OracleComp.trace_map, OracleComp.run_map]
    obtain ⟨e₁, hc₁, hs₁⟩ := coupled_squeezeOne O h
    obtain ⟨e₂, hc₂, hs₂⟩ := ih hs₁
    exact ⟨e₂, coupled_append O hc₁ hc₂, hs₂⟩

theorem coupled_step {base : Block F r c} {acc acc' : DState F r c × List F}
    (h : Shifted base acc.1 acc'.1) (o : SpongeOp F) :
    ∃ e, Coupled O base ((step acc o).trace O) ((step acc' o).trace clearRate) e ∧
      Shifted e ((step acc o).run O).1 ((step acc' o).run clearRate).1 := by
  cases o with
  | absorb xs =>
    simp only [step, OracleComp.trace_map, OracleComp.run_map]
    exact coupled_absorb O h xs
  | squeeze n =>
    simp only [step, OracleComp.trace_map, OracleComp.run_map]
    exact coupled_squeeze O n h

theorem coupled_foldlM_step (ops : List (SpongeOp F)) :
    ∀ {base : Block F r c} {acc acc' : DState F r c × List F}, Shifted base acc.1 acc'.1 →
      ∃ e, Coupled O base ((ops.foldlM step acc).trace O)
          ((ops.foldlM step acc').trace clearRate) e ∧
        Shifted e ((ops.foldlM step acc).run O).1 ((ops.foldlM step acc').run clearRate).1 := by
  induction ops with
  | nil => exact fun h => ⟨_, rfl, h⟩
  | cons o os ih =>
    intro base acc acc' h
    simp only [List.foldlM_cons, OracleComp.bind_eq, OracleComp.trace_bind, OracleComp.run_bind]
    obtain ⟨e₁, hc₁, hs₁⟩ := coupled_step O h o
    obtain ⟨e₂, hc₂, hs₂⟩ := ih hs₁
    exact ⟨e₂, coupled_append O hc₁ hc₂, hs₂⟩

theorem follows_of_coupled :
    ∀ {base e : Block F r c} {tr tr' : List (Block F r c × Block F r c)} {st st' : DState F r c},
      Coupled O base tr tr' e → Shifted e st st' →
        Follows O base (tr'.map (fun p => p.1.1) ++ [st'.block.1]) tr st.block
  | _, _, [], [], _, _, hc, hs => by
    obtain rfl := hc
    exact hs.2.2
  | _, _, (q, o) :: tr, (q', o') :: tr', _, _, ⟨hq, ho, hc⟩, hs =>
    ⟨hq, ho, follows_of_coupled hc hs⟩

/-- **The sponge's trace in the adding mode.** On any `O`, the calls of the sponge's run follow its
`blocks` from `(0, root)`: each query is the previous answer, `(0, root)` for the first, with the
next block added to its rate, and the final state is the last answer with the last block added. -/
theorem follows_run (root : Fin c → F) (ops : List (SpongeOp F)) :
    Follows O (0, root) (blocks root ops) ((run root ops).trace O)
      ((run root ops).run O).1.block := by
  have h0 : Shifted ((0 : Fin r → F), root) (init root, ([] : List F)).1 (init root, []).1 :=
    ⟨rfl, rfl, by simp [init]⟩
  obtain ⟨e, hc, hs⟩ := coupled_foldlM_step O ops h0
  exact follows_of_coupled O hc hs

end Coupling

section Chains

variable [Add F] {O : Block F r c → Block F r c}

/-- Each query of a trace that follows its blocks ends the trace before it, with the blocks so
far. -/
theorem follows_prefix :
    ∀ {base s q o : Block F r c} {ds : List (Fin r → F)}
      {tr₁ tr₂ : List (Block F r c × Block F r c)},
      Follows O base ds (tr₁ ++ (q, o) :: tr₂) s → Follows O base (ds.take (tr₁.length + 1)) tr₁ q
  | _, _, _, _, [], [], _, h => h.elim
  | _, _, _, _, [], _ :: _, _, h => h.elim
  | _, _, _, _, _ :: _, [], _, ⟨hq, _, _⟩ => hq
  | _, _, _, _, _ :: _, _ :: _, _, ⟨hq, ho, h⟩ => ⟨hq, ho, follows_prefix h⟩

/-- The trace's pairs, newest first, continue a chain to its base into a chain to its end. -/
theorem btChain_follows {roots : Finset (Fin c → F)}
    {P : List (Block F r c × Block F r c)} :
    ∀ {base s : Block F r c} {ds : List (Fin r → F)} {tr : List (Block F r c × Block F r c)}
      {ch₀ : List (Block F r c × Block F r c)},
      Follows O base ds tr s → (∀ p ∈ tr, p ∈ P) → BTChain roots P base ch₀ →
        BTChain roots P s (tr.reverse ++ ch₀)
  | _, _, [], [], _, hf, _, _ => hf.elim
  | _, _, [], _ :: _, _, hf, _, _ => hf.elim
  | _, _, _ :: _ :: _, [], _, hf, _, _ => hf.elim
  | base, s, [_], [], ch₀, hf, _, h₀ => (btChain_cap (by rw [hf])).mpr h₀
  | base, s, _ :: _, (q, o) :: tr, ch₀, ⟨hq, _, hf⟩, hP, h₀ => by
    rw [List.reverse_cons, List.append_assoc, List.singleton_append]
    refine btChain_follows hf (fun p hp => hP p (List.mem_cons_of_mem _ hp))
      ⟨hP _ (List.mem_cons_self ..), rfl, (btChain_cap (by rw [hq])).mpr h₀⟩

/-- The capacity a trace's chain starts from is its base's. -/
theorem chainRoot_follows {ρ : Fin c → F} :
    ∀ {base s : Block F r c} {ds : List (Fin r → F)} {tr : List (Block F r c × Block F r c)}
      {ch₀ : List (Block F r c × Block F r c)},
      Follows O base ds tr s → (∀ x : Block F r c, x.2 = base.2 → chainRoot x ch₀ = ρ) →
        chainRoot s (tr.reverse ++ ch₀) = ρ
  | _, _, [], [], _, hf, _ => hf.elim
  | _, _, [], _ :: _, _, hf, _ => hf.elim
  | _, _, _ :: _ :: _, [], _, hf, _ => hf.elim
  | base, s, [_], [], ch₀, hf, h₀ => h₀ s (by rw [hf])
  | base, s, _ :: _, (q, o) :: tr, ch₀, ⟨hq, _, hf⟩, h₀ => by
    rw [List.reverse_cons, List.append_assoc, List.singleton_append]
    exact chainRoot_follows hf fun x _ => h₀ q (by rw [hq])

end Chains

section Blocks

variable {F : Type*} [AddCommGroup F] {O : Block F r c → Block F r c}

/-- The blocks of a trace's chain are its blocks, newest first. -/
theorem chainBlocks_follows :
    ∀ {base s : Block F r c} {ds : List (Fin r → F)} {tr : List (Block F r c × Block F r c)}
      {ch₀ : List (Block F r c × Block F r c)} {T : List (Fin r → F)},
      Follows O base ds tr s → (∀ x : Block F r c, chainBlocks x ch₀ = (x.1 - base.1) :: T) →
        chainBlocks s (tr.reverse ++ ch₀) = ds.reverse ++ T
  | _, _, [], [], _, _, hf, _ => hf.elim
  | _, _, [], _ :: _, _, _, hf, _ => hf.elim
  | _, _, _ :: _ :: _, [], _, _, hf, _ => hf.elim
  | base, s, [d], [], ch₀, T, hf, h₀ => by
    simp only [List.reverse_nil, List.nil_append]
    rw [h₀ s, hf]
    simp
  | base, s, d :: ds, (q, o) :: tr, ch₀, T, ⟨hq, _, hf⟩, h₀ => by
    rw [List.reverse_cons, List.append_assoc, List.singleton_append,
      chainBlocks_follows (T := d :: T) hf fun x => by rw [chainBlocks, h₀ q, hq]; simp,
      List.reverse_cons, List.append_assoc, List.singleton_append]

/-- **BackTrack at the end of a trace that follows its blocks from `(0, root)`.** Where chains are
unique among pairs that hold the trace, BackTrack returns the root and the blocks, newest first. -/
theorem backTrack_follows {roots : Finset (Fin c → F)} {root : Fin c → F} (hroot : root ∈ roots)
    {P : List (Block F r c × Block F r c)} (hu : ChainsUnique roots P) {s : Block F r c}
    {ds : List (Fin r → F)} {tr : List (Block F r c × Block F r c)}
    (hf : Follows O (0, root) ds tr s) (hP : ∀ p ∈ tr, p ∈ P) :
    backTrack roots P s = .found (root, ds.reverse) := by
  have hch : BTChain roots P s (tr.reverse ++ []) := btChain_follows hf hP hroot
  have hr : chainRoot s (tr.reverse ++ []) = root :=
    chainRoot_follows (ch₀ := []) hf fun _ hx => hx
  have hb : chainBlocks s (tr.reverse ++ []) = ds.reverse ++ [] :=
    chainBlocks_follows (ch₀ := []) (T := []) hf fun x => by simp [chainBlocks]
  rw [backTrack_eq_found hu hch, hr, hb, List.append_nil]

/-- **BackTrack at the sponge's own calls.** Where chains are unique among pairs `P` that hold the
calls before a query of the sponge's run, BackTrack at that query returns the sponge's root and
the blocks it added so far, newest first. -/
theorem backTrack_run {roots : Finset (Fin c → F)} {root : Fin c → F} (hroot : root ∈ roots)
    (ops : List (SpongeOp F)) {P : List (Block F r c × Block F r c)} (hu : ChainsUnique roots P)
    {tr₁ tr₂ : List (Block F r c × Block F r c)} {q o : Block F r c}
    (htr : (run root ops).trace O = tr₁ ++ (q, o) :: tr₂) (hP : ∀ p ∈ tr₁, p ∈ P) :
    backTrack roots P q = .found (root, ((blocks root ops).take (tr₁.length + 1)).reverse) := by
  have hf := follows_run O root ops
  rw [htr] at hf
  exact backTrack_follows hroot hu (follows_prefix hf) hP

/-- BackTrack at the sponge's final state, where chains are unique among pairs that hold all its
calls, returns its root and all its blocks, newest first. -/
theorem backTrack_run_end {roots : Finset (Fin c → F)} {root : Fin c → F} (hroot : root ∈ roots)
    (ops : List (SpongeOp F)) {P : List (Block F r c × Block F r c)} (hu : ChainsUnique roots P)
    (hP : ∀ p ∈ (run root ops).trace O, p ∈ P) :
    backTrack roots P ((run root ops).run O).1.block = .found (root, (blocks root ops).reverse) :=
  backTrack_follows hroot hu (follows_run O root ops) hP

/-- **BackTrack after an adversary.** Run any computation `A` against a permutation `σ` of the
sponge's states, then the sponge from `root`, its calls forward queries. If no fresh answer on the
whole trace has a known capacity, BackTrack at each of the sponge's calls, on the pairs known before
it, returns the root and the blocks the sponge added up to it, newest first. -/
theorem backTrack_after [Fintype F] [DecidableEq F] {α : Type*} {roots : Finset (Fin c → F)}
    {root : Fin c → F} (hroot : root ∈ roots) (σ : Equiv.Perm (Block F r c))
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) α) (ops : List (SpongeOp F))
    (hE : ¬ TraceEscapes (capEsc roots) [] (A.trace (PermQuery.answer σ) ++
      ((run root ops).trace σ).map fun e => (.inl e.1, e.2)))
    {tr₁ tr₂ : List (Block F r c × Block F r c)} {q o : Block F r c}
    (htr : (run root ops).trace σ = tr₁ ++ (q, o) :: tr₂) :
    backTrack roots (known [] (A.trace (PermQuery.answer σ) ++
        tr₁.map fun e => (.inl e.1, e.2))) q =
      .found (root, ((blocks root ops).take (tr₁.length + 1)).reverse) := by
  have hcons : ∀ e ∈ A.trace (PermQuery.answer σ) ++
      ((run root ops).trace σ).map (fun e => ((.inl e.1 : PermQuery (Block F r c)), e.2)),
      e.2 = PermQuery.answer σ e.1 := by
    intro e he
    rcases List.mem_append.mp he with he | he
    · exact OracleComp.eq_of_mem_trace he
    · obtain ⟨e', he', rfl⟩ := List.mem_map.mp he
      exact (OracleComp.eq_of_mem_trace he' : e'.2 = σ e'.1)
  have hu := chainsUnique_known_take hcons hE
    ((A.trace (PermQuery.answer σ)).length + tr₁.length)
  have htake : (A.trace (PermQuery.answer σ) ++
      ((run root ops).trace σ).map (fun e => ((.inl e.1 : PermQuery (Block F r c)), e.2))).take
        ((A.trace (PermQuery.answer σ)).length + tr₁.length) =
      A.trace (PermQuery.answer σ) ++ tr₁.map fun e => (.inl e.1, e.2) := by
    simp [htr, List.take_append]
  rw [htake] at hu
  refine backTrack_run hroot ops hu htr fun p hp => ?_
  rw [mem_known]
  exact Or.inr ⟨(.inl p.1, p.2), List.mem_append_right _ (List.mem_map_of_mem hp), rfl⟩

end Blocks

end Duplex

end ProtogaLattice.RoK
