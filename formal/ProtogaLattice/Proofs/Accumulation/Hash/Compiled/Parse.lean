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
(`Named`). This module shows that the blocks name at most one valid stage.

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
  | cons a as ih => rw [roundOps_cons, List.length_cons, List.length_cons, ih, List.length_cons]; ring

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
