import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Count
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Event
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.QueryBound
import ProtogaLattice.Proofs.Transcript.Duplex.Layout

/-!
# The absorbed blocks name one stage of the compiled transcript

Paper: ePrint 2025/753, Theorem 10.3, whose proof cites the Fiat-Shamir step and does not state
it; Chiesa and Orrù, ePrint 2025/536, section 5.2, where BackTrack parses the absorbed blocks
against the I/O pattern. Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`,
Next item 1.

`Spec.Accumulation.Hash.CompiledPath` names a stage at a state by the blocks BackTrack returns
(`Named`). This module shows that the blocks name at most one valid stage, and counts what
follows from it: the bad set of a squeeze at a query and the escape sets of `compiledEsc`.

## One stage at a state

* `Duplex.blocks_injective_of_erase`: operations with the same sizes and the same blocks are
  equal (`Duplex.Layout.blocks_inj_same_schedule`).
* `Duplex.length_blocks_eq_of_erase`, `Duplex.length_blocks_lt`: the number of blocks reads only
  the operations' sizes, and a squeeze of at least one element after an absorb adds a block.
* `encK_injective`, `encVec_injective`, `encClaim_injective`, `encStatement_injective`,
  `roundOps_injective`, `firstOps_inj`: the encodings are injective at fixed sizes.
* `Stage.rank`: the number of squeezes before a stage's own. `Stage.erase_ops_eq`: valid stages
  of one rank have operations of the same sizes. `Stage.exists_pred`,
  `Stage.length_blocks_pre_lt`: a valid stage of a higher rank has more blocks.
* `Stage.eq_of_blocks_pre_eq`, `Named.unique`: valid stages with the same blocks are equal, so
  at most one stage is named at a state.

The number of blocks separates the stages because every squeeze has at least one element, so
each absorb starts a block: the head and the rounds by `acc_width_pos`, the mid by hypothesis.
The transcript absorbs no stage or length marker and needs none.

## The bad set of a squeeze at a query

* `pointHits_iff`, `pointsHits_iff`, `headHits_of_HeadHits`, `midHits_of_MidHits`,
  `firstHitAt_iff`, `sumcheckHitAt_iff`: the predicates of the path
  (`Spec.Accumulation.Hash.CompiledPath`) in the form `Proofs.Accumulation.Hash.Compiled.Count`
  counts. A round's challenge is in its bad set exactly when it is in one fixed set.
* `stageBound err n`: the number `β` of a squeeze of `n` elements. `Stage.card_bad_le`: the bad
  lists of one valid stage number at most `stageBound` at its size.
* `card_stageBad_le`: `#(stageBad roots n h x) ≤ stageBound err n`, for every `n`.
  `card_stageBad_head_le`, `card_stageBad_round_le`, `card_stageBad_mid_le`: the bounds
  `headBound`, `max (roundBound err) 2` and `midBound` when the three sizes differ.

A squeeze is recognised by its number of elements, and the three sizes can coincide: `headSize`
is `acc.width` when `ℓ₁ m + λ = 0`. The bound at a size is then the largest of those that
apply, which is what `stageBound` says. The two sum-checks always share a size.

## The escape sets

* `card_freshTargets_le`, `card_accTargets_le`: at most `#dom h + 1` fresh roots and
  `(#dom h + 1) (ℓ₂ + 1)` accumulators' roots.
* `compiledEscBound`, `card_compiledEsc_le`, `card_compiledEscapes_le`: the size of
  `compiledEsc` as a function of the number of known inputs, and the bound
  `card_permEscapes_le` gives for it.

## Tag separation

* `hashVec_call_not_named`, `pathDigestM_call_not_named`, `tree_call_not_named`: with the
  transcript's tag distinct from the trees' capacities, no call made to hash a tree is at a state
  where a stage is named.
-/

namespace ProtogaLattice.RoK.Duplex

namespace Layout

variable {F : Type*} [AddLeftCancelMonoid F] {r c : ℕ}

/-- The sponge's blocks are what its atoms show against `clearRate`. -/
theorem blocks_eq_observed (root : Fin c → F) (ops : List (SpongeOp F)) :
    blocks (r := r) root ops = observed (init root) (compile ops) := by
  rw [observed_eq, exec_ops (init root, []) ops]
  simp only [blocks, run, OracleComp.trace_map, OracleComp.run_map]

/-- Whether an atom calls, and the positions after it, read only the positions and the atom's
shape. -/
theorem stepAtom_shape {s s' : DState F r c} (hp : s.pos = s'.pos) {a b : Atom F}
    (hab : atomShape a = atomShape b) :
    (stepAtom s a).1.toList.length = (stepAtom s' b).1.toList.length ∧
      (stepAtom s a).2.pos = (stepAtom s' b).2.pos := by
  have ha : s.absorbPos = s'.absorbPos := congrArg Prod.fst hp
  have hs : s.squeezePos = s'.squeezePos := congrArg Prod.snd hp
  cases a <;> cases b <;> simp only [atomShape, reduceCtorEq] at hab
  case write.write x y =>
    simp only [stepAtom, ← ha]
    split
    · simp [pos_addAt, cleared, hs]
    · simp [pos_addAt, ha, hs]
  case mark.mark => simp [stepAtom, DState.pos, ha]
  case read.read =>
    simp only [stepAtom, ← hs]
    split
    · simp [pos_readAt, cleared]
    · simp [pos_readAt, ha, hs]

theorem length_observed_shape :
    ∀ (xs ys : List (Atom F)) {s s' : DState F r c}, s.pos = s'.pos →
      xs.map atomShape = ys.map atomShape → (observed s xs).length = (observed s' ys).length
  | [], [], _, _, _, _ => rfl
  | [], _ :: _, _, _, _, h => by simp at h
  | _ :: _, [], _, _, _, h => by simp at h
  | a :: xs, b :: ys, s, s', hp, h => by
    simp only [List.map_cons, List.cons.injEq] at h
    obtain ⟨h1, h2⟩ := stepAtom_shape hp h.1
    simp only [observed, List.length_append]
    rw [h1, length_observed_shape xs ys h2 h.2]

theorem length_observed_pos (xs : List (Atom F)) :
    ∀ s : DState F r c, 0 < (observed s xs).length := by
  induction xs with
  | nil => exact fun _ => Nat.one_pos
  | cons a xs ih =>
    intro s
    simp only [observed, List.length_append]
    exact Nat.add_pos_right _ (ih _)

/-- The state after atoms, against `clearRate`. -/
def endState (s : DState F r c) (xs : List (Atom F)) : DState F r c :=
  xs.foldl (fun s a => (stepAtom s a).2) s

theorem length_observed_append (xs ys : List (Atom F)) :
    ∀ s : DState F r c, (observed s (xs ++ ys)).length + 1 =
      (observed s xs).length + (observed (endState s xs) ys).length := by
  induction xs with
  | nil =>
    intro s
    simp only [List.nil_append, observed, endState, List.foldl_nil, List.length_singleton]
    omega
  | cons a xs ih =>
    intro s
    have h := ih (stepAtom s a).2
    simp only [List.cons_append, observed, List.length_append, endState, List.foldl_cons] at h ⊢
    omega

/-- A read after a mark adds a block. -/
theorem length_observed_lt (s : DState F r c) (A B : List (Atom F)) :
    (observed s (A ++ [.mark])).length <
      (observed s (A ++ [.mark] ++ .read :: B)).length := by
  have h := length_observed_append (A ++ [.mark]) (.read :: B) s
  have he : (endState s (A ++ [.mark])).squeezePos = Fin.last r := by
    simp [endState, stepAtom]
  have h2 : 2 ≤ (observed (endState s (A ++ [.mark])) (.read :: B)).length := by
    have hpos := length_observed_pos B (readAt (cleared (endState s (A ++ [.mark])))).2
    simp only [observed, stepAtom, he, ↓reduceIte, Option.toList_some, List.length_append,
      List.length_cons, List.length_nil]
    omega
  omega

end Layout

section Blocks

variable {F : Type*} [AddLeftCancelMonoid F] {r c : ℕ}

/-- The number of blocks reads only the operations' sizes. -/
theorem length_blocks_eq_of_erase (root : Fin c → F) {ops ops' : List (SpongeOp F)}
    (he : ops.map SpongeOp.erase = ops'.map SpongeOp.erase) :
    (blocks (r := r) root ops).length = (blocks (r := r) root ops').length := by
  rw [Layout.blocks_eq_observed, Layout.blocks_eq_observed]
  exact Layout.length_observed_shape _ _ rfl
    (by rw [Layout.compile_shape, Layout.compile_shape, he])

/-- **A squeeze after an absorb adds a block.** Operations that go on with a squeeze of at least
one element after an absorb have more blocks than the operations up to the absorb. -/
theorem length_blocks_lt (root : Fin c → F) (init : List (SpongeOp F)) (ys : List F) {n : ℕ}
    (hn : 0 < n) (rest : List (SpongeOp F)) :
    (blocks (r := r) root (init ++ [.absorb ys])).length <
      (blocks (r := r) root (init ++ [.absorb ys] ++ .squeeze n :: rest)).length := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
  rw [Layout.blocks_eq_observed, Layout.blocks_eq_observed]
  have h1 : Layout.compile (init ++ [SpongeOp.absorb ys]) =
      (Layout.compile init ++ ys.map Layout.Atom.write) ++ [.mark] := by
    simp [Layout.compile, Layout.compileOp]
  have h2 : Layout.compile (init ++ [SpongeOp.absorb ys] ++ .squeeze (n + 1) :: rest) =
      (Layout.compile init ++ ys.map Layout.Atom.write) ++ [.mark] ++
        .read :: (List.replicate n .read ++ Layout.compile rest) := by
    simp [Layout.compile, Layout.compileOp, List.replicate_succ]
  rw [h1, h2]
  exact Layout.length_observed_lt _ _ _

end Blocks

/-- **The blocks fix the operations at fixed sizes.** Operations with the same sizes, absorb by
absorb and squeeze by squeeze, and the same blocks from one root are equal, at a rate of at
least one element. -/
theorem blocks_injective_of_erase {F : Type*} [AddCommGroup F] {r c : ℕ} (hr : 0 < r)
    (root : Fin c → F) {ops ops' : List (SpongeOp F)}
    (he : ops.map SpongeOp.erase = ops'.map SpongeOp.erase)
    (hb : blocks (r := r) root ops = blocks root ops') : ops = ops' :=
  Layout.blocks_inj_same_schedule hr root he hb

end ProtogaLattice.RoK.Duplex

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

/-- Lists of equal length whose parts under `f`, each of `d` elements, join to the same list are
equal, for an injective `f`. -/
theorem eq_of_flatMap_eq {α β : Type*} {f : α → List β} {d : ℕ} (hf : Function.Injective f)
    (hl : ∀ a, (f a).length = d) {l l' : List α} (hlen : l.length = l'.length)
    (h : l.flatMap f = l'.flatMap f) : l = l' := by
  rw [List.flatMap_def, List.flatMap_def] at h
  refine List.map_injective_iff.mpr hf (Duplex.flatten_injOn_length (r := d) _ _ ?_ ?_ ?_ h)
  · intro x hx
    obtain ⟨a, -, rfl⟩ := List.mem_map.mp hx
    exact hl a
  · intro x hx
    obtain ⟨a, -, rfl⟩ := List.mem_map.mp hx
    exact hl a
  · simpa using hlen

theorem length_flatMap_of_length {α β : Type*} {f : α → List β} {d : ℕ}
    (hl : ∀ a, (f a).length = d) (l : List α) : (l.flatMap f).length = l.length * d := by
  induction l with
  | nil => simp
  | cons a l ih => rw [List.flatMap_cons, List.length_append, ih, hl, List.length_cons]; ring

namespace CompiledStep

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-! ## The encodings are injective -/

theorem encK_injective : Function.Injective Z.encK :=
  fun _ _ h => Z.coords.injective (List.ofFn_injective h)

theorem encVec_injective {n : ℕ} : Function.Injective (Z.encVec (n := n)) :=
  fun _ _ h => List.ofFn_injective
    (eq_of_flatMap_eq Z.encK_injective Z.length_encK (by simp) h)

theorem encClaim_injective : Function.Injective Z.encClaim := by
  intro a b h
  simp only [encClaim] at h
  obtain ⟨h, h5⟩ := List.append_inj h (by simp [length_encVec, length_encK])
  obtain ⟨h, h4⟩ := List.append_inj h (by simp [length_encVec, length_encK])
  obtain ⟨h, h3⟩ := List.append_inj h (by simp [length_encVec, length_encK])
  obtain ⟨h1, h2⟩ := List.append_inj h (by simp [length_encVec])
  cases a
  cases b
  simp only [Claim.mk.injEq]
  exact ⟨Z.encVec_injective h1, Z.encK_injective h2, Z.encVec_injective h3,
    Z.encVec_injective h4, Z.encK_injective h5⟩

theorem encStatement_injective : Function.Injective Z.encStatement := by
  intro a b h
  simp only [encStatement] at h
  have hold : ∀ u : AccInstance Z.acc.Digest K m κ ν,
      (List.ofFn u.root ++ Z.encClaim u.claim).length =
        Z.acc.digest + (ν + 1 + m + κ + 1) * Z.acc.width := fun u => by
    rw [List.length_append, List.length_ofFn, length_encClaim]
  have hrow : ∀ u : Fin κ → F, (List.ofFn u).length = κ := fun u => List.length_ofFn
  obtain ⟨h, h3⟩ := List.append_inj h (by
    rw [List.length_append, List.length_append, length_flatMap_of_length hrow,
      length_flatMap_of_length hrow]
    simp)
  obtain ⟨h1, h2⟩ := List.append_inj h (by
    rw [length_flatMap_of_length hrow, length_flatMap_of_length hrow]
    simp)
  have hinj : Function.Injective fun u : AccInstance Z.acc.Digest K m κ ν =>
      List.ofFn u.root ++ Z.encClaim u.claim := by
    intro u v huv
    obtain ⟨hr, hc⟩ := List.append_inj huv (by simp)
    cases u
    cases v
    simp only [AccInstance.mk.injEq]
    exact ⟨List.ofFn_injective hr, Z.encClaim_injective hc⟩
  cases a
  cases b
  simp only [Statement.mk.injEq]
  exact ⟨List.ofFn_injective (eq_of_flatMap_eq List.ofFn_injective hrow (by simp) h1),
    List.ofFn_injective h2,
    List.ofFn_injective (eq_of_flatMap_eq hinj hold (by simp) h3)⟩

/-! ## The operations of rounds -/

theorem roundOps_cons (msg : List F) (msgs : List (List F)) :
    Z.roundOps (msg :: msgs) = .absorb msg :: .squeeze Z.acc.width :: Z.roundOps msgs := by
  simp [roundOps]

theorem length_roundOps (msgs : List (List F)) : (Z.roundOps msgs).length = 2 * msgs.length := by
  induction msgs with
  | nil => rfl
  | cons a as ih =>
    rw [roundOps_cons, List.length_cons, List.length_cons, ih, List.length_cons]
    ring

theorem roundOps_injective : Function.Injective Z.roundOps := by
  intro a
  induction a with
  | nil =>
    intro b h
    cases b with
    | nil => rfl
    | cons y b => simp [roundOps] at h
  | cons x a ih =>
    intro b h
    cases b with
    | nil => simp [roundOps] at h
    | cons y b =>
      rw [roundOps_cons, roundOps_cons] at h
      simp only [List.cons.injEq, SpongeOp.absorb.injEq, true_and] at h
      rw [h.1, ih h.2]

omit [Field F] in
/-- An absorb's size is its number of elements. -/
theorem erase_absorb (xs : List F) :
    (SpongeOp.absorb xs).erase = .absorb (List.replicate xs.length ()) := by
  simp only [SpongeOp.erase, List.map_const']

theorem erase_roundOps {n : ℕ} :
    ∀ a b : List (Fin n → K), a.length = b.length →
      (Z.roundOps (a.map Z.encVec)).map SpongeOp.erase =
        (Z.roundOps (b.map Z.encVec)).map SpongeOp.erase
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | x :: a, y :: b, h => by
    simp only [List.map_cons, roundOps_cons, erase_absorb, length_encVec]
    rw [erase_roundOps a b (by simpa using h)]

theorem erase_firstOps {x x' : Z.Statement} {μs μs' : Fin Z.fresh.width → K}
    {f f' : List (Fin (Z.step.roundDegree + 1) → K)} (h : f.length = f'.length) :
    (Z.firstOps x μs f).map SpongeOp.erase = (Z.firstOps x' μs' f').map SpongeOp.erase := by
  simp only [firstOps, headOps, List.map_append, List.map_cons, List.map_nil, erase_absorb,
    List.length_append, length_encStatement, length_encVec]
  rw [Z.erase_roundOps _ _ h]

theorem length_firstOps (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (f : List (Fin (Z.step.roundDegree + 1) → K)) :
    (Z.firstOps x μs f).length = 2 + 2 * f.length := by
  simp only [firstOps, headOps, List.length_append, List.length_cons, List.length_nil,
    length_roundOps, List.length_map]

/-- The operations up to a squeeze of the first sum-check fix the statement, the fresh targets
and the round messages. -/
theorem firstOps_inj {x x' : Z.Statement} {μs μs' : Fin Z.fresh.width → K}
    {f f' : List (Fin (Z.step.roundDegree + 1) → K)}
    (h : Z.firstOps x μs f = Z.firstOps x' μs' f') : x = x' ∧ μs = μs' ∧ f = f' := by
  simp only [firstOps, headOps, List.cons_append, List.nil_append, List.cons.injEq,
    SpongeOp.absorb.injEq, true_and] at h
  obtain ⟨hx, hμ⟩ := List.append_inj h.1 (by simp [length_encStatement])
  exact ⟨Z.encStatement_injective hx, Z.encVec_injective hμ,
    List.map_injective_iff.mpr Z.encVec_injective (Z.roundOps_injective h.2)⟩

namespace Stage

variable {Z} (st : Z.Stage)

/-- The number of squeezes before a stage's own: the rounds of the first sum-check so far, and
after the new root is absorbed the head, all `λ` rounds and the rounds of the second sum-check
so far. -/
def rank : ℕ :=
  match st.mid with
  | none => st.first.length
  | some _ => lam + 1 + st.second.length

variable {st} {st' : Z.Stage}

/-- Valid stages of one rank have operations of the same sizes. -/
theorem erase_ops_eq (hv : st.Valid) (hv' : st'.Valid) (hrank : st.rank = st'.rank) :
    st.ops.map SpongeOp.erase = st'.ops.map SpongeOp.erase := by
  obtain ⟨x, μs, first, mid, second⟩ := st
  obtain ⟨x', μs', first', mid', second'⟩ := st'
  cases mid <;> cases mid' <;> simp only [Valid, rank] at hv hv' hrank
  · simp only [ops]
    exact Z.erase_firstOps hrank
  · omega
  · omega
  · simp only [ops, Stage.midOps, List.map_append, List.map_cons, List.map_nil, erase_absorb,
      List.length_append, List.length_ofFn, length_encK]
    rw [Z.erase_firstOps (x' := x') (μs' := μs') (hv.1.trans hv'.1.symm),
      Z.erase_roundOps second second' (by omega)]

theorem erase_pre_eq (hv : st.Valid) (hv' : st'.Valid) (hrank : st.rank = st'.rank) :
    st.pre.map SpongeOp.erase = st'.pre.map SpongeOp.erase := by
  rw [pre, pre, List.map_dropLast, List.map_dropLast, erase_ops_eq hv hv' hrank]

/-- Valid stages of one rank with the same operations are equal. -/
theorem eq_of_ops_eq (hv : st.Valid) (hv' : st'.Valid) (hrank : st.rank = st'.rank)
    (h : st.ops = st'.ops) : st = st' := by
  obtain ⟨x, μs, first, mid, second⟩ := st
  obtain ⟨x', μs', first', mid', second'⟩ := st'
  cases mid <;> cases mid' <;> simp only [Valid, rank] at hv hv' hrank
  · simp only [ops] at h
    obtain ⟨rfl, rfl, rfl⟩ := Z.firstOps_inj h
    rw [hv.2, hv'.2]
  · omega
  · omega
  · rename_i a a'
    simp only [ops, Stage.midOps] at h
    obtain ⟨h, hsec⟩ := List.append_inj h (by
      simp only [List.length_append, length_firstOps, List.length_cons, List.length_nil]
      omega)
    obtain ⟨hfirst, hmid⟩ := List.append_inj h (by
      simp only [length_firstOps]
      omega)
    obtain ⟨rfl, rfl, rfl⟩ := Z.firstOps_inj hfirst
    obtain rfl := List.map_injective_iff.mpr Z.encVec_injective (Z.roundOps_injective hsec)
    simp only [List.cons.injEq, SpongeOp.absorb.injEq, and_true] at hmid
    obtain ⟨hm, h2⟩ := List.append_inj hmid (by simp [length_encK])
    obtain ⟨h0, h1⟩ := List.append_inj hm (by simp)
    obtain ⟨a0, a1, a2⟩ := a
    obtain ⟨b0, b1, b2⟩ := a'
    obtain rfl : a0 = b0 := List.ofFn_injective h0
    obtain rfl : a1 = b1 := Z.encK_injective h1
    obtain rfl : a2 = b2 := Z.encK_injective h2
    rfl

/-- **The stage before.** A valid stage after the head is one absorb after the squeeze of a
valid stage of the rank before. -/
theorem exists_pred (hv : st.Valid) (hpos : 0 < st.rank) :
    ∃ p : Z.Stage, p.Valid ∧ p.rank + 1 = st.rank ∧
      ∃ xs, st.pre = p.ops ++ [SpongeOp.absorb xs] := by
  obtain ⟨x, μs, first, mid, second⟩ := st
  cases mid with
  | none =>
    simp only [Valid, rank] at hv hpos
    rcases List.eq_nil_or_concat first with rfl | ⟨init, last, rfl⟩
    · simp at hpos
    · rw [List.concat_eq_append, List.length_append, List.length_singleton] at hv
      refine ⟨⟨x, μs, init, none, second⟩, ⟨Nat.le_of_succ_le hv.1, hv.2⟩, by simp [rank],
        Z.encVec last, ?_⟩
      simp only [pre, ops]
      rw [List.concat_eq_append, firstOps, List.map_append, List.map_singleton, roundOps_concat,
        ← List.append_assoc, ← firstOps,
        show Z.firstOps x μs init ++ [SpongeOp.absorb (Z.encVec last),
            SpongeOp.squeeze Z.acc.width] =
          (Z.firstOps x μs init ++ [SpongeOp.absorb (Z.encVec last)]) ++
            [SpongeOp.squeeze Z.acc.width] by simp, List.dropLast_concat]
  | some a =>
    simp only [Valid, rank] at hv hpos
    rcases List.eq_nil_or_concat second with rfl | ⟨init, last, rfl⟩
    · refine ⟨⟨x, μs, first, none, []⟩, ⟨hv.1.le, rfl⟩, by simp [rank, hv.1],
        List.ofFn a.1 ++ Z.encK a.2.1 ++ Z.encK a.2.2, ?_⟩
      simp only [pre, ops, Stage.midOps, List.map_nil, roundOps, List.flatMap_nil,
        List.append_nil]
      rw [show Z.firstOps x μs first ++ [SpongeOp.absorb
            (List.ofFn a.1 ++ Z.encK a.2.1 ++ Z.encK a.2.2), SpongeOp.squeeze Z.midSize] =
          (Z.firstOps x μs first ++ [SpongeOp.absorb
            (List.ofFn a.1 ++ Z.encK a.2.1 ++ Z.encK a.2.2)]) ++
            [SpongeOp.squeeze Z.midSize] by simp, List.dropLast_concat]
    · rw [List.concat_eq_append, List.length_append, List.length_singleton] at hv
      refine ⟨⟨x, μs, first, some a, init⟩, ⟨hv.1, Nat.le_of_succ_le hv.2⟩,
        by simp [rank]; omega, Z.encVec last, ?_⟩
      simp only [pre, ops]
      rw [List.concat_eq_append, List.map_append, List.map_singleton, roundOps_concat,
        ← List.append_assoc,
        show ∀ A : List (SpongeOp F), A ++ [SpongeOp.absorb (Z.encVec last),
            SpongeOp.squeeze Z.acc.width] =
          (A ++ [SpongeOp.absorb (Z.encVec last)]) ++ [SpongeOp.squeeze Z.acc.width] from
          fun A => by simp, List.dropLast_concat]
      rfl

/-- A stage's squeeze has at least one element, for a mid squeeze of at least one. -/
theorem size_pos (hmid : 0 < Z.midSize) (st : Z.Stage) : 0 < st.size := by
  rcases st.size_cases with h | h | h <;> rw [h]
  · exact Nat.mul_pos (Nat.succ_pos _) Z.acc_width_pos
  · exact Z.acc_width_pos
  · exact hmid

/-- **A later stage has more blocks.** -/
theorem length_blocks_pre_lt (hmid : 0 < Z.midSize) (hv : st.Valid) :
    ∀ (d : ℕ) {st' : Z.Stage}, st'.Valid → st'.rank = st.rank + d + 1 →
      (Duplex.blocks (r := r) Z.tag st.pre).length <
        (Duplex.blocks (r := r) Z.tag st'.pre).length := by
  have step : ∀ {p q : Z.Stage} {xs : List F}, q.pre = p.ops ++ [SpongeOp.absorb xs] →
      (Duplex.blocks (r := r) Z.tag p.pre).length <
        (Duplex.blocks (r := r) Z.tag q.pre).length := by
    intro p q xs hq
    obtain ⟨init, ys, hp⟩ := p.pre_eq_append_absorb
    rw [hq, p.ops_eq_pre_append, hp,
      show init ++ [SpongeOp.absorb ys] ++ [SpongeOp.squeeze p.size] ++ [SpongeOp.absorb xs] =
        init ++ [SpongeOp.absorb ys] ++ SpongeOp.squeeze p.size :: [SpongeOp.absorb xs] by simp]
    exact Duplex.length_blocks_lt Z.tag init ys (p.size_pos hmid) _
  intro d
  induction d with
  | zero =>
    intro st' hv' hrk
    obtain ⟨p, hp, hpr, xs, hpre⟩ := exists_pred hv' (by omega)
    rw [Duplex.length_blocks_eq_of_erase Z.tag (erase_pre_eq hv hp (by omega))]
    exact step hpre
  | succ d ih =>
    intro st' hv' hrk
    obtain ⟨p, hp, hpr, xs, hpre⟩ := exists_pred hv' (by omega)
    exact (ih hp (by omega)).trans (step hpre)

/-- **The blocks before a stage's squeeze fix the stage.** Two valid stages whose operations
before the squeeze add the same blocks from the transcript's tag are equal, at a rate and a mid
squeeze of at least one element. -/
theorem eq_of_blocks_pre_eq (hr : 0 < r) (hmid : 0 < Z.midSize) {st st' : Z.Stage}
    (hv : st.Valid) (hv' : st'.Valid)
    (h : Duplex.blocks (r := r) Z.tag st.pre = Duplex.blocks (r := r) Z.tag st'.pre) :
    st = st' := by
  have hlen := congrArg List.length h
  have hrank : st.rank = st'.rank := by
    rcases Nat.lt_trichotomy st.rank st'.rank with hlt | heq | hgt
    · have := length_blocks_pre_lt (r := r) hmid hv (st'.rank - st.rank - 1) hv' (by omega)
      omega
    · exact heq
    · have := length_blocks_pre_lt (r := r) hmid hv' (st.rank - st'.rank - 1) hv (by omega)
      omega
  have hpre : st.pre = st'.pre :=
    Duplex.blocks_injective_of_erase hr Z.tag (erase_pre_eq hv hv' hrank) h
  have hE := erase_ops_eq hv hv' hrank
  rw [st.ops_eq_pre_append, st'.ops_eq_pre_append, hpre] at hE
  have hsize : st.size = st'.size := by simpa [SpongeOp.erase] using hE
  refine eq_of_ops_eq hv hv' hrank ?_
  rw [st.ops_eq_pre_append, st'.ops_eq_pre_append, hpre, hsize]

end Stage

variable {Z}

/-- **At most one stage is named at a state.** BackTrack returns one list of blocks, and the
blocks fix the stage. -/
theorem Named.unique (hr : 0 < r) (hmid : 0 < Z.midSize) {roots : Finset (Fin c → F)}
    {h : List (Block F r c × Block F r c)} {x : Block F r c} {st st' : Z.Stage}
    (hn : Z.Named roots h x st) (hn' : Z.Named roots h x st') : st = st' := by
  have e := hn.2.symm.trans hn'.2
  simp only [Search.found.injEq, Prod.mk.injEq, true_and, List.reverse_inj] at e
  exact Stage.eq_of_blocks_pre_eq hr hmid hn.1 hn'.1 e

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game

/-! ## The path's predicates and the counted ones -/

section Hits

variable {F K : Type} [Field F] [Field K] [Fintype K] [DecidableEq K]
  {m κ k ν lam l₁ l₂ s t ρ n : ℕ}

section Points

variable {V : Type*} [AddCommGroup V] [Module K V] [DecidableEq V]

omit [DecidableEq K] in
theorem pointHits_iff :
    ∀ (n : ℕ) (T : (Fin n → Bool) → V) (γ : Fin n → K), PointHits n T γ ↔ pointHits n T γ
  | 0, _, _ => Iff.rfl
  | n + 1, _, _ => or_congr Iff.rfl (pointHits_iff n _ _)

omit [DecidableEq K] in
theorem pointsHits_iff :
    ∀ (l : ℕ) (T : Fin l → (Fin n → Bool) → V) (τs : Fin l → Fin n → K),
      PointsHits l T τs ↔ pointsHits l T τs
  | 0, _, _ => Iff.rfl
  | l + 1, _, _ => or_congr (pointHits_iff n _ _) (pointsHits_iff l _ _)

end Points

/-- **The bad set of round `j` of the second sum-check.** With the challenges before round `j`
fixed, the challenge of round `j` is in its bad set exactly when it is a zero of one polynomial,
a message minus the true round polynomial at a point of `j` more challenges. -/
theorem sumcheckHitAt_iff (d : ℕ) (round : List K → K[X]) :
    ∀ (n : ℕ) (point : List K) (msgs : Fin n → Fin (d + 1) → K) (g : Fin n → K) (j : ℕ),
      j < n → ∃ (point' : List K) (msg : Fin (d + 1) → K),
        point'.length = point.length + j ∧ ∀ c : K,
          SumcheckHitAt d round n point msgs (fun i => if (i : ℕ) < j then g i else c) j ↔
            c ∈ zeros (coeffPoly msg - round point')
  | 0, _, _, _, _, hj => absurd hj (Nat.not_lt_zero _)
  | n + 1, point, msgs, _, 0, _ => ⟨point, msgs 0, rfl, fun _ => Iff.rfl⟩
  | n + 1, point, msgs, g, j + 1, hj => by
    obtain ⟨point', msg, hlen, h⟩ := sumcheckHitAt_iff d round n (point ++ [g 0]) (Fin.tail msgs)
      (Fin.tail g) j (Nat.lt_of_succ_lt_succ hj)
    refine ⟨point', msg, by rw [hlen, List.length_append, List.length_singleton]; omega,
      fun c => ?_⟩
    rw [← h c]
    have h0 : (if ((0 : Fin (n + 1)) : ℕ) < j + 1 then g 0 else c) = g 0 := by simp
    have ht : Fin.tail (fun i : Fin (n + 1) => if (i : ℕ) < j + 1 then g i else c) =
        fun i : Fin n => if (i : ℕ) < j then Fin.tail g i else c := by
      funext i
      simp [Fin.tail]
    simp only [SumcheckHitAt]
    rw [h0, ht]

variable [Algebra F K]

/-- **The bad set of round `j` of the first sum-check.** With the challenges before round `j`
fixed, the challenge of round `j` is in its bad set exactly when it is in `firstBad` of one
level with at most `r` rounds left and one message. -/
theorem firstHitAt_iff (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) :
    ∀ (r : ℕ) (L : Level K m κ ν r) (msgs : Fin r → Fin (P.roundDegree + 1) → K) (g : Fin r → K)
      (j : ℕ), j < r → ∃ (r' : ℕ) (_ : r' + 1 ≤ r) (L' : Level K m κ ν (r' + 1))
        (msg : Fin (P.roundDegree + 1) → K), ∀ c : K,
          FirstHitAt P r L msgs (fun i => if (i : ℕ) < j then g i else c) j ↔
            c ∈ firstBad P L' msg
  | 0, _, _, _, _, hj => absurd hj (Nat.not_lt_zero _)
  | r + 1, L, msgs, _, 0, _ => ⟨r, le_rfl, L, msgs 0, fun _ => Iff.rfl⟩
  | r + 1, L, msgs, g, j + 1, hj => by
    obtain ⟨r', hr', L', msg, h⟩ := firstHitAt_iff P r (L.fold (g 0)) (Fin.tail msgs)
      (Fin.tail g) j (Nat.lt_of_succ_lt_succ hj)
    refine ⟨r', Nat.le_succ_of_le hr', L', msg, fun c => ?_⟩
    rw [← h c]
    have h0 : (if ((0 : Fin (r + 1)) : ℕ) < j + 1 then g 0 else c) = g 0 := by simp
    have ht : Fin.tail (fun i : Fin (r + 1) => if (i : ℕ) < j + 1 then g i else c) =
        fun i : Fin r => if (i : ℕ) < j then Fin.tail g i else c := by
      funext i
      simp [Fin.tail]
    simp only [FirstHitAt]
    rw [h0, ht]

/-- A draw of the head squeeze in its bad set, in the form `card_headBad_le_headBound` counts. -/
theorem headHits_of_HeadHits (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K)
    (h : (Fin l₁ → Fin m → K) × (Fin lam → K) × K) (hit : HeadHits P I μs h.1 h.2.1 h.2.2) :
    headHits
      (fun j => P.system.rowVal (liftWord K (I.xs j))
        (nearest P.code P.radius (liftWord K (I.fresh j))))
      (fun τs => claimGap P.system (I.claims P.system μs τs)
        (codeWitnesses P.code (candidate P.code P.radius (I.words (lam := lam)))))
      (fun τs τ => mlFold τ (claimGap P.system (I.claims P.system μs τs)
        (codeWitnesses P.code (candidate P.code P.radius (I.words (lam := lam)))))) h :=
  hit.imp (pointsHits_iff _ _ _).mp (Or.imp (pointHits_iff _ _ _).mp id)

/-- A draw of the mid squeeze in its bad set, in the form `card_midBad_le_midBound` counts. -/
theorem midHits_of_MidHits (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K)
    (γ : Fin lam → K) (newWord : (Fin ν → Bool) → K) (ν₀ : K)
    (d : (Fin t → Fin ν → Bool) × (Fin ρ → K)) (hit : MidHits P I μs τs γ newWord ν₀ d.1 d.2) :
    midHits
      (shiftBad P.radius t (P.code.encode (nearest P.code P.radius newWord))
        (mlFold γ (I.words (lam := lam))))
      (fun shift i => mleVal (P.code.encode (nearest P.code P.radius newWord))
          (stepPoints P.points (I.claims P.system μs τs) γ shift i) -
        evalValues P.points ν₀ (fun j => mlFold γ fun i => I.words i (shift j)) i) d :=
  hit.imp id (pointHits_iff _ _ _).mp

end Hits

theorem listSet_subset_listsWhere {F : Type} [Fintype F] {n : ℕ} {p q : List F → Prop}
    (h : ∀ l, p l → q l) : listSet n p ⊆ listsWhere n q := fun l hl =>
  mem_listsWhere.mpr ⟨(mem_listSet.mp hl).1, h l (mem_listSet.mp hl).2⟩

namespace CompiledStep

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-! ## The bad set of a squeeze at a query -/

section Bad

variable [DecidableEq F] [Fintype F] [Fintype K] [DecidableEq K]

/-- **The number `β` of a squeeze of `n` elements**: the head's bound if `n` is the head's size,
the larger of the two sum-checks' bounds if it is a round's, the mid's if it is the mid's, and
the largest of those that apply when sizes coincide. -/
noncomputable def stageBound (err : ℚ) (n : ℕ) : ℕ :=
  max (if n = Z.headSize then Z.headBound else 0)
    (max (if n = Z.acc.width then max (Z.roundBound err) 2 else 0)
      (if n = Z.midSize then Z.midBound else 0))

omit [DecidableEq F] [DecidableEq K] in
theorem headBound_le_stageBound (err : ℚ) : Z.headBound ≤ Z.stageBound err Z.headSize := by
  simp [stageBound]

omit [DecidableEq F] [DecidableEq K] in
theorem roundBound_le_stageBound (err : ℚ) :
    max (Z.roundBound err) 2 ≤ Z.stageBound err Z.acc.width := by
  simp only [stageBound, ↓reduceIte]
  exact (le_max_left _ _).trans (le_max_right _ _)

omit [DecidableEq F] [DecidableEq K] in
theorem midBound_le_stageBound (err : ℚ) : Z.midBound ≤ Z.stageBound err Z.midSize := by
  simp only [stageBound, ↓reduceIte]
  exact (le_max_right _ _).trans (le_max_right _ _)

omit [DecidableEq F] [DecidableEq K] in
theorem stageBound_headSize (err : ℚ) (h₁ : Z.headSize ≠ Z.acc.width)
    (h₂ : Z.headSize ≠ Z.midSize) : Z.stageBound err Z.headSize = Z.headBound := by
  simp [stageBound, h₁, h₂]

omit [DecidableEq F] [DecidableEq K] in
theorem stageBound_width (err : ℚ) (h₁ : Z.acc.width ≠ Z.headSize)
    (h₂ : Z.acc.width ≠ Z.midSize) :
    Z.stageBound err Z.acc.width = max (Z.roundBound err) 2 := by
  simp [stageBound, h₁, h₂]

omit [DecidableEq F] [DecidableEq K] in
theorem stageBound_midSize (err : ℚ) (h₁ : Z.midSize ≠ Z.headSize)
    (h₂ : Z.midSize ≠ Z.acc.width) : Z.stageBound err Z.midSize = Z.midBound := by
  simp [stageBound, h₁, h₂]

variable {Z}

/-- **The bad lists of one stage.** For a valid stage, the lists of `size` elements that are
`Stage.Bad` on any oracle and trace number at most `stageBound` at the stage's size: they are
within `headBad`, `roundBad` of a `firstBad` set, `midBad` at `shiftBad`, or `roundBad` of the
zeros of a polynomial of degree at most `2`. -/
theorem Stage.card_bad_le (hdeg : Z.step.system.degree ≤ Z.step.degree) {err : ℚ}
    (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K))
      Z.step.radius err)
    (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F) {st : Z.Stage}
    (hv : st.Valid) (O : Block F r c → Block F r c)
    (w : List (PermQuery (Block F r c) × Block F r c)) :
    #(listSet st.size (st.Bad O w)) ≤ Z.stageBound err st.size := by
  obtain ⟨x, μs, first, mid, second⟩ := st
  cases mid with
  | none =>
    cases first with
    | nil =>
      have hs : Stage.size (⟨x, μs, [], none, second⟩ : Z.Stage) = Z.headSize := by
        simp [Stage.size, Stage.ops, firstOps, headOps, roundOps, lastSize]
      rw [hs]
      have hsub := listSet_subset_listsWhere (n := Z.headSize) fun l hl =>
        headHits_of_HeadHits Z.step (Z.readInput w x) μs (Z.decodeHead l) hl
      exact le_trans (card_le_card hsub)
        ((Z.card_headBad_le_headBound _ _ _).trans (Z.headBound_le_stageBound err))
    | cons f fs =>
      have hs : Stage.size (⟨x, μs, f :: fs, none, second⟩ : Z.Stage) = Z.acc.width :=
        Z.lastSize_append_roundOps (by simp)
      rw [hs]
      have hlen : (f :: fs).length - 1 < lam := by
        have := hv.1
        simp only [List.length_cons] at this ⊢
        omega
      obtain ⟨r', hr', L', msg, h⟩ := firstHitAt_iff Z.step lam
        (Level.start ((Z.readInput w x).claims Z.step.system μs
            (Stage.head (⟨x, μs, f :: fs, none, second⟩ : Z.Stage) O).1)
          (Z.readInput w x).words (Stage.head (⟨x, μs, f :: fs, none, second⟩ : Z.Stage) O).2.1
          (Stage.head (⟨x, μs, f :: fs, none, second⟩ : Z.Stage) O).2.2)
        (fun i => (f :: fs).getD i 0)
        (fun i : Fin lam => Stage.γ (⟨x, μs, f :: fs, none, second⟩ : Z.Stage) O i)
        ((f :: fs).length - 1) hlen
      refine le_trans (card_le_card (?_ : _ ⊆ Z.roundBad (firstBad Z.step L' msg)))
        ((Z.card_firstRoundBad_le hdeg herr hmca hr' L' msg).trans
          ((le_max_left _ _).trans (Z.roundBound_le_stageBound err)))
      refine listSet_subset_listsWhere fun l hl => (h (Z.decK l)).mp ?_
      have hfun : (fun i : Fin lam => if (i : ℕ) + 1 < (f :: fs).length then
            Stage.γ (⟨x, μs, f :: fs, none, second⟩ : Z.Stage) O i else Z.decK l) =
          fun i : Fin lam => if (i : ℕ) < (f :: fs).length - 1 then
            Stage.γ (⟨x, μs, f :: fs, none, second⟩ : Z.Stage) O i else Z.decK l := by
        funext i
        simp only [List.length_cons, Nat.add_sub_cancel, Nat.add_lt_add_iff_right]
      rw [← hfun]
      exact hl
  | some a =>
    cases second with
    | nil =>
      have hs : Stage.size (⟨x, μs, first, some a, []⟩ : Z.Stage) = Z.midSize := by
        simp [Stage.size, Stage.ops, Stage.midOps, roundOps, lastSize]
      rw [hs]
      have hsub := listSet_subset_listsWhere (n := Z.midSize) fun l hl =>
        midHits_of_MidHits Z.step (Z.readInput w x) μs
          (Stage.head (⟨x, μs, first, some a, []⟩ : Z.Stage) O).1
          (fun i : Fin lam => Stage.γ (⟨x, μs, first, some a, []⟩ : Z.Stage) O i)
          (Z.readAcc w a.1) a.2.1 (Z.decodeMid l) hl
      exact le_trans (card_le_card hsub)
        ((Z.card_midBad_le_midBound hval hlt _ _ _).trans (Z.midBound_le_stageBound err))
    | cons f fs =>
      have hs : Stage.size (⟨x, μs, first, some a, f :: fs⟩ : Z.Stage) = Z.acc.width :=
        Z.lastSize_append_roundOps (by simp)
      rw [hs]
      have hlen : (f :: fs).length - 1 < ν := by
        have := hv.2
        simp only [List.length_cons] at this ⊢
        omega
      obtain ⟨point', msg, hpl, h⟩ := sumcheckHitAt_iff 2
        (secondRound (Stage.midCh (⟨x, μs, first, some a, f :: fs⟩ : Z.Stage) O a).2
          (stepPoints Z.step.points
            ((Z.readInput w x).claims Z.step.system μs
              (Stage.head (⟨x, μs, first, some a, f :: fs⟩ : Z.Stage) O).1)
            (fun i : Fin lam => Stage.γ (⟨x, μs, first, some a, f :: fs⟩ : Z.Stage) O i)
            (Stage.midCh (⟨x, μs, first, some a, f :: fs⟩ : Z.Stage) O a).1)
          (Z.step.code.encode (nearest Z.step.code Z.step.radius (Z.readAcc w a.1))))
        ν [] (fun i => (f :: fs).getD i 0)
        (fun i : Fin ν => Stage.α (⟨x, μs, first, some a, f :: fs⟩ : Z.Stage) O a i)
        ((f :: fs).length - 1) hlen
      have hpt : point'.length < ν := by
        rw [hpl]
        simpa using hlen
      have hdeg2 : ∀ (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K)
          (fw : (Fin ν → Bool) → K),
          (coeffPoly msg - secondRound ξ ζs fw point').natDegree ≤ 2 := fun ξ ζs fw =>
        (Polynomial.natDegree_sub_le_of_le (coeffPoly_natDegree msg)
          ((secondRound_truth ξ ζs fw).degree point' hpt)).trans (by simp)
      have hfun : ∀ l : List F, (fun i : Fin ν => if (i : ℕ) + 1 < (f :: fs).length then
            Stage.α (⟨x, μs, first, some a, f :: fs⟩ : Z.Stage) O a i else Z.decK l) =
          fun i : Fin ν => if (i : ℕ) < (f :: fs).length - 1 then
            Stage.α (⟨x, μs, first, some a, f :: fs⟩ : Z.Stage) O a i else Z.decK l := by
        intro l
        funext i
        simp only [List.length_cons, Nat.add_sub_cancel, Nat.add_lt_add_iff_right]
      have hsub : listSet Z.acc.width
            (Stage.Bad (⟨x, μs, first, some a, f :: fs⟩ : Z.Stage) O w) ⊆
          Z.roundBad (zeros (coeffPoly msg - secondRound _ _ _ point')) :=
        listSet_subset_listsWhere fun l hl => (h (Z.decK l)).mp (by
          rw [← hfun l]
          exact hl)
      exact le_trans (card_le_card hsub) ((Z.card_secondRoundBad_le (hdeg2 _ _ _)).trans
        ((le_max_right _ _).trans (Z.roundBound_le_stageBound err)))

variable {roots : Finset (Fin c → F)}

/-- **The bad set of a squeeze at a query is small.** At most one stage is named at the queried
state (`Named.unique`), so the bad set `stageBad` of a squeeze of `n` elements is the bad lists
of that stage, at most `stageBound err n`. -/
theorem card_stageBad_le (hr : 0 < r) (hmid : 0 < Z.midSize)
    (hdeg : Z.step.system.degree ≤ Z.step.degree) {err : ℚ} (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K))
      Z.step.radius err)
    (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F) (n : ℕ)
    (h : List (Block F r c × Block F r c)) (x : Block F r c) :
    #(Z.stageBad roots n h x) ≤ Z.stageBound err n := by
  by_cases hex : ∃ st : Z.Stage, Z.Named roots h x st ∧ st.size = n
  · obtain ⟨st, hn, rfl⟩ := hex
    refine le_trans (card_le_card ?_)
      (Stage.card_bad_le hdeg herr hmca hval hlt hn.1 (lookup h) (pairsTrace h))
    intro l hl
    rw [stageBad, mem_listSet] at hl
    obtain ⟨hlen, st', hn', -, hbad⟩ := hl
    obtain rfl := hn.unique hr hmid hn'
    exact mem_listSet.mpr ⟨hlen, hbad⟩
  · have hempty : Z.stageBad roots n h x = ∅ := by
      refine eq_empty_of_forall_notMem fun l hl => hex ?_
      rw [stageBad, mem_listSet] at hl
      obtain ⟨-, st, hn, hs, -⟩ := hl
      exact ⟨st, hn, hs⟩
    rw [hempty]
    exact Nat.zero_le _

/-- **The head squeeze at a query**, when the head's size is no other squeeze's. -/
theorem card_stageBad_head_le (hr : 0 < r) (hmid : 0 < Z.midSize)
    (hdeg : Z.step.system.degree ≤ Z.step.degree) {err : ℚ} (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K))
      Z.step.radius err)
    (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F)
    (h₁ : Z.headSize ≠ Z.acc.width) (h₂ : Z.headSize ≠ Z.midSize)
    (h : List (Block F r c × Block F r c)) (x : Block F r c) :
    #(Z.stageBad roots Z.headSize h x) ≤ Z.headBound :=
  (card_stageBad_le hr hmid hdeg herr hmca hval hlt _ h x).trans
    (Z.stageBound_headSize err h₁ h₂).le

/-- **A round's squeeze at a query**, when one element's size is no other squeeze's: the larger
of the first sum-check's bound and the second's, since both squeeze one element. -/
theorem card_stageBad_round_le (hr : 0 < r) (hmid : 0 < Z.midSize)
    (hdeg : Z.step.system.degree ≤ Z.step.degree) {err : ℚ} (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K))
      Z.step.radius err)
    (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F)
    (h₁ : Z.acc.width ≠ Z.headSize) (h₂ : Z.acc.width ≠ Z.midSize)
    (h : List (Block F r c × Block F r c)) (x : Block F r c) :
    #(Z.stageBad roots Z.acc.width h x) ≤ max (Z.roundBound err) 2 :=
  (card_stageBad_le hr hmid hdeg herr hmca hval hlt _ h x).trans
    (Z.stageBound_width err h₁ h₂).le

/-- **The mid squeeze at a query**, when the mid's size is no other squeeze's. -/
theorem card_stageBad_mid_le (hr : 0 < r) (hmid : 0 < Z.midSize)
    (hdeg : Z.step.system.degree ≤ Z.step.degree) {err : ℚ} (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K))
      Z.step.radius err)
    (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F)
    (h₁ : Z.midSize ≠ Z.headSize) (h₂ : Z.midSize ≠ Z.acc.width)
    (h : List (Block F r c × Block F r c)) (x : Block F r c) :
    #(Z.stageBad roots Z.midSize h x) ≤ Z.midBound :=
  (card_stageBad_le hr hmid hdeg herr hmca hval hlt _ h x).trans
    (Z.stageBound_midSize err h₁ h₂).le

/-! ## The escape sets -/

omit [Fintype K] [DecidableEq K] in
/-- **The fresh roots of the named stages**: one for the queried state and one for each known
input. -/
theorem card_freshTargets_le (hr : 0 < r) (hmid : 0 < Z.midSize)
    (h : List (Block F r c × Block F r c)) (q : PermQuery (Block F r c)) :
    #(Z.freshTargets roots h q) ≤ #(dom h) + 1 := by
  classical
  have hsub : Z.freshTargets roots h q ⊆ (insert q.point (dom h)).biUnion fun y =>
      univ.filter fun g => ∃ st : Z.Stage, Z.Named roots h y st ∧ st.HasFreshRoot g := by
    intro g hg
    simp only [freshTargets, mem_filter, mem_univ, true_and] at hg
    obtain ⟨y, hy, st, hn, hg⟩ := hg
    exact mem_biUnion.mpr ⟨y, hy, by
      simp only [mem_filter, mem_univ, true_and]
      exact ⟨st, hn, hg⟩⟩
  refine (card_le_card hsub).trans ((card_biUnion_le_card_mul _ _ 1 fun y _ => ?_).trans ?_)
  · refine card_le_one.mpr fun a ha b hb => ?_
    simp only [mem_filter, mem_univ, true_and] at ha hb
    obtain ⟨st, hn, ha⟩ := ha
    obtain ⟨st', hn', hb⟩ := hb
    have ea : a = st.x.freshRoot := ha
    have eb : b = st'.x.freshRoot := hb
    rw [ea, eb, hn.unique hr hmid hn']
  · rw [mul_one]
    exact card_insert_le _ _

omit [Fintype K] [DecidableEq K] in
/-- **The accumulators' roots of the named stages**: the `ℓ₂` old roots and the new one, for the
queried state and for each known input. -/
theorem card_accTargets_le (hr : 0 < r) (hmid : 0 < Z.midSize)
    (h : List (Block F r c × Block F r c)) (q : PermQuery (Block F r c)) :
    #(Z.accTargets roots h q) ≤ (#(dom h) + 1) * (l₂ + 1) := by
  classical
  have hsub : Z.accTargets roots h q ⊆ (insert q.point (dom h)).biUnion fun y =>
      univ.filter fun g => ∃ st : Z.Stage, Z.Named roots h y st ∧ st.HasAccRoot g := by
    intro g hg
    simp only [accTargets, mem_filter, mem_univ, true_and] at hg
    obtain ⟨y, hy, st, hn, hg⟩ := hg
    exact mem_biUnion.mpr ⟨y, hy, by
      simp only [mem_filter, mem_univ, true_and]
      exact ⟨st, hn, hg⟩⟩
  refine (card_le_card hsub).trans ((card_biUnion_le_card_mul _ _ (l₂ + 1) fun y _ => ?_).trans
    (Nat.mul_le_mul_right _ (card_insert_le _ _)))
  by_cases hex : ∃ st : Z.Stage, Z.Named roots h y st
  · obtain ⟨st, hn⟩ := hex
    have hs : (univ.filter fun g => ∃ st' : Z.Stage, Z.Named roots h y st' ∧
        st'.HasAccRoot g) ⊆ (univ : Finset (Option (Fin l₂))).image fun o =>
          o.elim ((st.mid.map Prod.fst).getD 0) fun j => (st.x.olds j).root := by
      intro g hg
      simp only [mem_filter, mem_univ, true_and] at hg
      obtain ⟨st', hn', hg⟩ := hg
      obtain rfl := hn.unique hr hmid hn'
      rcases hg with ⟨j, hj⟩ | ⟨a, ha, hga⟩
      · exact mem_image.mpr ⟨some j, mem_univ _, hj.symm⟩
      · refine mem_image.mpr ⟨none, mem_univ _, ?_⟩
        rw [Option.mem_def] at ha
        simp [ha, hga]
    refine (card_le_card hs).trans (card_image_le.trans ?_)
    simp
  · have hempty : (univ.filter fun g => ∃ st : Z.Stage, Z.Named roots h y st ∧
        st.HasAccRoot g) = ∅ :=
      filter_eq_empty_iff.mpr fun g _ hg => hex ⟨hg.choose, hg.choose_spec.1⟩
    rw [hempty]
    simp

variable (Z)

/-- **The number of escapes of the compiled step** at `k` known inputs and `n` roots: the known
capacities at every rate, and for each tree the known outputs' digests, the children of the known
inputs and the roots of the named stages, each at `|F|^(r − d) |F|^c` states. -/
def compiledEscBound (r n k : ℕ) : ℕ :=
  (2 * k + 1 + n) * Fintype.card (Fin r → F) +
    (k + (k + 1) * Z.fresh.arity + (k + 1)) *
      (Fintype.card F ^ (r - Z.fresh.digest) * Fintype.card F ^ c) +
    (k + (k + 1) * Z.acc.arity + (k + 1) * (l₂ + 1)) *
      (Fintype.card F ^ (r - Z.acc.digest) * Fintype.card F ^ c)

variable {Z}

omit [Fintype K] [DecidableEq K] in
/-- **The escape sets of the compiled step are small**, for digests within the rate. The
capacity event is counted once for the two trees. -/
theorem card_compiledEsc_le (hr : 0 < r) (hmid : 0 < Z.midSize) (hdf : Z.fresh.digest ≤ r)
    (hda : Z.acc.digest ≤ r) (h : List (Block F r c × Block F r c))
    (q : PermQuery (Block F r c)) :
    #(Z.compiledEsc roots h q) ≤ Z.compiledEscBound r #roots #(dom h) := by
  have hφf := fun g : Fin Z.fresh.digest → F => card_digestOf_eq_le (r := r) (c := c) hdf g
  have hφa := fun g : Fin Z.acc.digest → F => card_digestOf_eq_le (r := r) (c := c) hda g
  have hsub : Z.compiledEsc roots h q ⊆ capEsc roots h q ∪
      digEsc (digestOf Z.fresh.digest) h q ∪ chunkEsc Z.fresh.arity Z.fresh.digest h q ∪
      (univ.filter fun y : Block F r c =>
        digestOf Z.fresh.digest y.1 ∈ Z.freshTargets roots h q) ∪
      digEsc (digestOf Z.acc.digest) h q ∪ chunkEsc Z.acc.arity Z.acc.digest h q ∪
      univ.filter fun y : Block F r c =>
        digestOf Z.acc.digest y.1 ∈ Z.accTargets roots h q := by
    intro u hu
    simp only [compiledEsc, treeEsc, mem_union] at hu ⊢
    rcases hu with ((((((hu | hu) | (hu | hu)) | hu) | hu) | hu) | hu)
    · exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl hu)))))
    · exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr hu)))))
    · exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl hu)))))
    · exact Or.inl (Or.inl (Or.inr hu))
    · exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inr hu))))
    · exact Or.inl (Or.inr hu)
    · exact Or.inl (Or.inl (Or.inl (Or.inr hu)))
    · exact Or.inr hu
  have h₁ := card_capEsc_le roots h q
  have h₂ := card_digEsc_le (digestOf Z.fresh.digest) hφf h q
  have h₃ := card_chunkEsc_le Z.fresh.arity hφf h q
  have h₄ := (card_filter_dig_mem_le (digestOf Z.fresh.digest) hφf
    (Z.freshTargets roots h q)).trans
    (Nat.mul_le_mul_right _ (card_freshTargets_le hr hmid h q))
  have h₅ := card_digEsc_le (digestOf Z.acc.digest) hφa h q
  have h₆ := card_chunkEsc_le Z.acc.arity hφa h q
  have h₇ := (card_filter_dig_mem_le (digestOf Z.acc.digest) hφa
    (Z.accTargets roots h q)).trans
    (Nat.mul_le_mul_right _ (card_accTargets_le hr hmid h q))
  refine (card_le_card hsub).trans ?_
  generalize capEsc roots h q = A₁ at h₁ ⊢
  generalize digEsc (digestOf Z.fresh.digest) h q = A₂ at h₂ ⊢
  generalize chunkEsc Z.fresh.arity Z.fresh.digest h q = A₃ at h₃ ⊢
  generalize (univ.filter fun y : Block F r c =>
    digestOf Z.fresh.digest y.1 ∈ Z.freshTargets roots h q) = A₄ at h₄ ⊢
  generalize digEsc (digestOf Z.acc.digest) h q = A₅ at h₅ ⊢
  generalize chunkEsc Z.acc.arity Z.acc.digest h q = A₆ at h₆ ⊢
  generalize (univ.filter fun y : Block F r c =>
    digestOf Z.acc.digest y.1 ∈ Z.accTargets roots h q) = A₇ at h₇ ⊢
  have hu : #(A₁ ∪ A₂ ∪ A₃ ∪ A₄ ∪ A₅ ∪ A₆ ∪ A₇) ≤ #A₁ + #A₂ + #A₃ + #A₄ + #A₅ + #A₆ + #A₇ := by
    iterate 5 refine (card_union_le _ _).trans (Nat.add_le_add_right ?_ _)
    exact card_union_le _ _
  refine hu.trans ((Nat.add_le_add (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add
    (Nat.add_le_add (Nat.add_le_add h₁ h₂) h₃) h₄) h₅) h₆) h₇).trans (le_of_eq ?_))
  unfold compiledEscBound
  ring

omit [Fintype K] [DecidableEq K] in
/-- **Escapes of the compiled step over a uniform permutation.** A computation of at most `Q`
forward and backward queries draws an escape of `compiledEsc` on at most a
`∑_{k < Q} compiledEscBound r #roots k / (|R||C| − k)` share of the permutations, the bound
`card_permEscapes_le` gives. -/
theorem card_compiledEscapes_le (hr : 0 < r) (hmid : 0 < Z.midSize) (hdf : Z.fresh.digest ≤ r)
    (hda : Z.acc.digest ≤ r) {α : Type*}
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Equiv.Perm (Block F r c) | PermEscapes (Z.compiledEsc roots) A [] σ} : ℚ) ≤
      permEscapeSum (Z.compiledEscBound r #roots) (Fintype.card (Block F r c)) 0 Q *
        (Fintype.card (Block F r c)).factorial :=
  card_permEscapes_le _ _ (fun h q _ => card_compiledEsc_le hr hmid hdf hda h q) hA

end Bad

/-! ## Tag separation -/

section Separation

variable {Z} {O : Block F r c → Block F r c} {roots : Finset (Fin c → F)}
  {P : List (Block F r c × Block F r c)}

/-- **A hash from another capacity is at no transcript state.** Where chains are unique among
the pairs `P`, no call of a hash from a capacity `ρ` of the roots other than the transcript's
tag, with its calls in `P`, is at a state where a stage is named. It is
`Duplex.hashVec_call_ne_of_root_ne` with the transcript's state given by BackTrack. -/
theorem hashVec_call_not_named (hu : ChainsUnique roots P) {ρ : Fin c → F} (hρ : ρ ∈ roots)
    (hne : Z.tag ≠ ρ) {n d : ℕ} (v : Fin n → F) (hd : 0 < d) (hdr : d ≤ r)
    (hP : ∀ p ∈ (Duplex.hashVec d ρ v).trace O, p ∈ P) :
    ∀ e ∈ (Duplex.hashVec d ρ v).trace O, ∀ st : Z.Stage, ¬ Z.Named roots P e.1 st := by
  obtain ⟨tr₁, q, B, htrace, -, hfh, -, -⟩ := HashTree.hashVec_anatomy O ρ v hd hdr
  rw [htrace] at hP ⊢
  intro e he st hn
  have key : ∀ {y : Block F r c} {ds' : List (Fin r → F)}
      {tr' : List (Block F r c × Block F r c)}, Duplex.Follows O (0, ρ) ds' tr' y →
      (∀ p ∈ tr', p ∈ P) → ¬ Z.Named roots P y st := by
    intro y ds' tr' hf hS hn
    have e₁ := Duplex.backTrack_follows hρ hu hf hS
    rw [hn.2] at e₁
    exact hne (Prod.ext_iff.mp (Search.found.inj e₁)).1
  rcases List.mem_append.mp he with he | he
  · obtain ⟨ds', tr', hf', hsub⟩ := Duplex.follows_of_mem hfh he
    exact key hf' (fun p hp => hP p (List.mem_append_left _ (hsub p hp))) hn
  · rw [List.mem_singleton.mp he] at hn
    exact key hfh (fun p hp => hP p (List.mem_append_left _ hp)) hn

/-- **No call for a tree is at a transcript state.** For a tree whose two capacities are among
the roots and are not the transcript's tag, with a digest of at least one element within the
rate: where chains are unique among the pairs `P`, no call of the hashing of an authentication
path, with its calls in `P`, is at a state where a stage is named. -/
theorem pathDigestM_call_not_named (T : SpongeTree F c) (hu : ChainsUnique roots P)
    (hl : T.leafRoot ∈ roots) (hn : T.nodeRoot ∈ roots) (hnl : Z.tag ≠ T.leafRoot)
    (hnn : Z.tag ≠ T.nodeRoot) (hd : 0 < T.digest) (hdr : T.digest ≤ r) (leaf : T.Leaf) :
    ∀ path : List (Step T.Digest T.arity),
      (∀ p ∈ (T.pathDigestM leaf path).trace O, p ∈ P) →
        ∀ e ∈ (T.pathDigestM leaf path).trace O, ∀ st : Z.Stage, ¬ Z.Named roots P e.1 st
  | [], hP => hashVec_call_not_named hu hl hnl leaf hd hdr hP
  | (i, kids) :: path, hP => by
    simp only [SpongeTree.pathDigestM, OracleComp.bind_eq, OracleComp.trace_bind,
      List.mem_append] at hP ⊢
    rintro e (he | he)
    · exact pathDigestM_call_not_named T hu hl hn hnl hnn hd hdr leaf path
        (fun p hp => hP p (Or.inl hp)) e he
    · exact hashVec_call_not_named hu hn hnn _ hd hdr (fun p hp => hP p (Or.inr hp)) e he

/-- **Tag separation for the compiled step.** With the transcript's tag distinct from the four
capacities of the two trees, no call of the verifier's hashing of an opened path, of the fresh
tree or of an accumulator's tree, is at a state where a stage is named. -/
theorem tree_call_not_named (hu : ChainsUnique roots P) (hfl : Z.fresh.leafRoot ∈ roots)
    (hfn : Z.fresh.nodeRoot ∈ roots) (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (htfl : Z.tag ≠ Z.fresh.leafRoot)
    (htfn : Z.tag ≠ Z.fresh.nodeRoot) (htal : Z.tag ≠ Z.acc.leafRoot)
    (htan : Z.tag ≠ Z.acc.nodeRoot) (hdf : 0 < Z.fresh.digest) (hdfr : Z.fresh.digest ≤ r)
    (hda : 0 < Z.acc.digest) (hdar : Z.acc.digest ≤ r) :
    (∀ (leaf : Z.fresh.Leaf) (path : List (Step Z.fresh.Digest Z.fresh.arity)),
      (∀ p ∈ (Z.fresh.pathDigestM leaf path).trace O, p ∈ P) →
        ∀ e ∈ (Z.fresh.pathDigestM leaf path).trace O, ∀ st : Z.Stage,
          ¬ Z.Named roots P e.1 st) ∧
      ∀ (leaf : Z.acc.Leaf) (path : List (Step Z.acc.Digest Z.acc.arity)),
        (∀ p ∈ (Z.acc.pathDigestM leaf path).trace O, p ∈ P) →
          ∀ e ∈ (Z.acc.pathDigestM leaf path).trace O, ∀ st : Z.Stage,
            ¬ Z.Named roots P e.1 st :=
  ⟨pathDigestM_call_not_named Z.fresh hu hfl hfn htfl htfn hdf hdfr,
    pathDigestM_call_not_named Z.acc hu hal han htal htan hda hdar⟩

end Separation

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
