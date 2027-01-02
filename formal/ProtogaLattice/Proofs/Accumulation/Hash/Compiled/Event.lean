import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Fixed
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Target
import ProtogaLattice.Proofs.Transcript.Duplex.Squeeze

/-!
# A stage's bad squeeze is a squeeze event of the run

`Duplex.squeezeEvent n bad` (`Proofs.Transcript.Duplex.Squeeze`) is the event that
`card_squeezeEvent_le` counts: a forward query at a state the known pairs do not answer, from
which the sponge squeezes `n` elements in the set `bad` names from those pairs and the state.
This module shows that a stage of the transcript whose own squeeze on `σ` is in its bad set, read
on `σ` and the whole trace, is such an event with the set `stageBad`, fixed at the query.

* `Duplex.visits_squeezeEvent_of_trace`: a forward query of a run's trace, not answered by the
  pairs before it, whose squeeze is in the bad set of those pairs, is a visit of the event.
* `Duplex.squeezePos_run_append_absorb`, `Duplex.mem_trace_run_append_squeeze`: after an absorb
  the squeeze position is full, and a squeeze of at least one element from a full position
  calls the permutation at the state's block.
* `mem_listSet`, `Stage.size_cases`, `acc_width_pos`: the three sizes of a stage's squeeze.
* `Stage.visits_of_bad`: for a computation whose trace on `σ` has no escape of `compiledEsc`
  and holds the calls of a valid stage's operations, `Stage.Bad` of the stage's squeeze on `σ`
  and the trace is a visit of `squeezeEvent st.size (stageBad roots st.size)`.
* `game_visits_of_stage_bad`: the same for the adversary followed by the compiled verifier and
  a stage whose operations start the transcript of the adversary's output.

## What the event excludes

`game_visits_of_stage_bad` asks for no escape of `compiledEsc roots`, for roots that hold the
transcript's tag and the four capacities of the two trees. Its six events are listed in
`Proofs.Accumulation.Hash.Compiled.Fixed`. The capacity event of `treeEsc` also makes the chains
of the sponge unique, so that `backTrack` names the stage at the query.
-/

namespace ProtogaLattice.RoK.Duplex

open Finset Equiv PermQuery

section Visits

variable {F : Type*} [Zero F] {r c : ℕ} {α : Type*}

/-- **A bad squeeze at a fresh forward query of the trace is a visit of the event.** -/
theorem visits_squeezeEvent_of_trace (n : ℕ)
    (bad : List (Block F r c × Block F r c) → Block F r c → Finset (List F))
    (σ : Perm (Block F r c)) :
    ∀ (A : OracleComp (PermQuery (Block F r c)) (Block F r c) α)
      (h : List (Block F r c × Block F r c))
      (tr₀ tr₁ : List (PermQuery (Block F r c) × Block F r c)) (x y : Block F r c),
      A.trace (answer σ) = tr₀ ++ (.inl x, y) :: tr₁ → x ∉ (known h tr₀).map Prod.fst →
        squeezed σ x n ∈ bad (known h tr₀) x →
          PermutationVisits.visits (squeezeEvent n bad) A h σ ()
  | .pure _, _, tr₀, _, _, _, hT, _, _ => by
    cases tr₀ <;> simp [OracleComp.trace] at hT
  | .query t k, h, [], tr₁, x, y, hT, hx, hb => by
    have hT' : (t, answer σ t) :: (k (answer σ t)).trace (answer σ) = (.inl x, y) :: tr₁ := hT
    exact Or.inl ⟨x, congrArg Prod.fst (List.cons.inj hT').1, hx, hb⟩
  | .query t k, h, e :: tr₀, tr₁, x, y, hT, hx, hb => by
    have hT' : (t, answer σ t) :: (k (answer σ t)).trace (answer σ) =
        e :: (tr₀ ++ (.inl x, y) :: tr₁) := hT
    obtain ⟨he, hT''⟩ := List.cons.inj hT'
    subst he
    exact Or.inr (visits_squeezeEvent_of_trace n bad σ (k (answer σ t)) _ tr₀ tr₁ x y hT'' hx hb)

end Visits

section Calls

variable {F : Type*} [Add F] [Zero F] {r c : ℕ}

/-- After an absorb the squeeze position is full. -/
theorem squeezePos_run_append_absorb (root : Fin c → F) (init : List (SpongeOp F)) (xs : List F)
    (O : Block F r c → Block F r c) :
    ((run root (init ++ [.absorb xs])).run O).1.squeezePos = Fin.last r := by
  simp [run, OracleComp.run_foldlM, List.foldl_append, step, absorb]

/-- **A squeeze from a full position calls the permutation at the state's block.** -/
theorem mem_trace_run_append_squeeze (root : Fin c → F) (pre : List (SpongeOp F)) {n : ℕ}
    (hn : 0 < n) (O : Block F r c → Block F r c)
    (hfull : ((run root pre).run O).1.squeezePos = Fin.last r) :
    (((run root pre).run O).1.block, O ((run root pre).run O).1.block) ∈
      (run root (pre ++ [.squeeze n])).trace O := by
  obtain ⟨n, rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
  rw [trace_run_append]
  refine List.mem_append_right _ ?_
  simp [List.foldlM_cons, step, squeeze, squeezeOne, hfull, OracleComp.trace_bind]

end Calls

end ProtogaLattice.RoK.Duplex

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}

omit [Field F] in
/-- The members of `listSet n p` are the lists of length `n` with `p`. -/
theorem mem_listSet [Fintype F] {n : ℕ} {p : List F → Prop} {l : List F} :
    l ∈ listSet n p ↔ l.length = n ∧ p l := by
  simp only [listSet, mem_map, mem_filter, mem_univ, true_and, Function.Embedding.coeFn_mk]
  constructor
  · rintro ⟨v, hv, rfl⟩
    exact ⟨List.length_ofFn, hv⟩
  · rintro ⟨rfl, hl⟩
    exact ⟨l.get, by rwa [List.ofFn_get], List.ofFn_get l⟩

namespace CompiledStep

variable (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- An element of `K` has at least one coordinate over `F`. -/
theorem acc_width_pos : 0 < Z.acc.width := by
  by_contra h
  have h0 : Z.acc.width = 0 := by omega
  have hemp : IsEmpty (Fin Z.acc.width) := by
    rw [h0]
    infer_instance
  exact one_ne_zero (Z.coords.injective (funext fun i => isEmptyElim i) : (1 : K) = 0)

theorem stateOn_eq_run (O : Block F r c → Block F r c) (root : Fin c → F)
    (ops : List (SpongeOp F)) :
    stateOn O (Duplex.init root) ops = ((Duplex.run root ops).run O).1 := by
  simp [Duplex.run, OracleComp.run_foldlM, stateOn]

theorem lastSize_append_roundOps {ops : List (SpongeOp F)} {msgs : List (List F)}
    (h : msgs ≠ []) : lastSize (ops ++ Z.roundOps msgs) = Z.acc.width := by
  rcases List.eq_nil_or_concat msgs with rfl | ⟨init, last, rfl⟩
  · exact absurd rfl h
  · rw [List.concat_eq_append, roundOps_concat]
    simp [lastSize]

namespace Stage

variable {Z} (st : Z.Stage)

/-- **The three sizes of a stage's squeeze**: the head's, a round's, or the mid's. -/
theorem size_cases :
    st.size = Z.headSize ∨ st.size = Z.acc.width ∨ st.size = Z.midSize := by
  unfold size
  cases hm : st.mid with
  | none =>
    rw [st.ops_of_mid_none hm]
    cases hf : st.first with
    | nil => exact Or.inl (by simp [firstOps, headOps, roundOps, lastSize])
    | cons f fs =>
      exact Or.inr (Or.inl (Z.lastSize_append_roundOps (by simp)))
  | some a =>
    rw [st.ops_of_mid_some hm]
    cases hs : st.second with
    | nil => exact Or.inr (Or.inr (by simp [Stage.midOps, roundOps, lastSize]))
    | cons f fs =>
      exact Or.inr (Or.inl (Z.lastSize_append_roundOps (by simp)))

end Stage

section Event

variable [DecidableEq F] [Fintype F] [Fintype K] [DecidableEq K] {σ : Perm (Block F r c)}
  {roots : Finset (Fin c → F)} {st : Z.Stage}

/-- **A stage's bad squeeze is a squeeze event.** Let the trace of `B` on `σ` have no escape of
`compiledEsc roots`, for roots that hold the transcript's tag and the trees' capacities, and let
it hold the calls of the operations of a valid stage `st` with a squeeze of at least one
element. If the stage's squeeze on `σ` is `Stage.Bad` on `σ` and the whole trace, then `B` makes
a forward query, which the pairs before it do not answer, at a state from which the sponge
squeezes `st.size` elements in `stageBad roots st.size` of those pairs and the state. -/
theorem Stage.visits_of_bad {β : Type}
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} (htag : Z.tag ∈ roots)
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (hfa : Z.fresh.arity * Z.fresh.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r)
    (hr : 0 < r) (hv : st.Valid) (hsize : 0 < st.size)
    (hin : ∀ p ∈ (Duplex.run Z.tag st.ops).trace σ, p ∈ known [] (B.trace (answer σ)))
    (hE : ¬ PermEscapes (Z.compiledEsc roots) B [] σ)
    (hbad : st.Bad σ (B.trace (answer σ)) (Z.squeezeOn σ st.ops)) :
    PermutationVisits.visits (Duplex.squeezeEvent st.size (Z.stageBad roots st.size)) B [] σ
      () := by
  have htr : ∀ e ∈ B.trace (answer σ), e.2 = answer σ e.1 :=
    fun e he => OracleComp.eq_of_mem_trace he
  rw [permEscapes_iff_traceEscapes] at hE
  obtain ⟨init, xs, hpre⟩ := st.pre_eq_append_absorb
  have hfull : ((Duplex.run Z.tag st.pre).run σ).1.squeezePos = Fin.last r := by
    rw [hpre]
    exact Duplex.squeezePos_run_append_absorb _ _ _ _
  have hq := Duplex.mem_trace_run_append_squeeze Z.tag st.pre hsize σ hfull
  rw [← st.ops_eq_pre_append] at hq
  have hpreT : ∀ p ∈ (Duplex.run Z.tag st.pre).trace σ, p ∈ known [] (B.trace (answer σ)) :=
    fun p hp => hin p
      (Duplex.mem_trace_run_of_prefix _ ⟨_, st.ops_eq_pre_append.symm⟩ _ hp)
  have hch : BTChain roots (known [] (B.trace (answer σ)))
      ((Duplex.run Z.tag st.pre).run σ).1.block
      (((Duplex.run Z.tag st.pre).trace σ).reverse ++ []) :=
    Duplex.btChain_follows (Duplex.follows_run σ Z.tag st.pre) hpreT htag
  obtain ⟨tr₀, tr₁, hsplit, hfresh, -, hch₀⟩ :=
    forward_fresh_of_btChain (Z.capEsc_subset_compiledEsc (roots := roots)) _ htr hE
      (((Duplex.run Z.tag st.pre).run σ).1.block, σ ((Duplex.run Z.tag st.pre).run σ).1.block)
      (hin _ hq) _ hch
  dsimp only at hsplit hfresh hch₀
  rw [hsplit] at htr hE hbad
  have hpre₀ : ∀ p ∈ (Duplex.run Z.tag st.pre).trace σ, p ∈ known [] tr₀ :=
    fun p hp => mem_of_btChain hch₀ p (by simp [hp])
  have hnamed : Z.Named roots (known [] tr₀) ((Duplex.run Z.tag st.pre).run σ).1.block st :=
    ⟨hv, Duplex.backTrack_run_end htag st.pre (Z.chainsUnique_of_compiledEsc htr hE) hpre₀⟩
  have hval : Z.squeezeOn σ st.ops =
      Duplex.squeezed σ ((Duplex.run Z.tag st.pre).run σ).1.block st.size := by
    rw [squeezeOn, st.ops_eq_pre_append, run_append_squeeze, stateOn_eq_run,
      Duplex.squeeze_run_eq_squeezed σ (m := st.size) (Nat.le_mul_of_pos_right _ hr) _ hfull]
  refine Duplex.visits_squeezeEvent_of_trace _ _ σ B [] tr₀ tr₁ _ _ hsplit hfresh ?_
  rw [stageBad, mem_listSet]
  refine ⟨Duplex.length_squeeze_run _ _ _, st, hnamed, rfl, ?_⟩
  refine (Stage.bad_fixed Z hfl hfn hal han hfa haa hnamed htr hE hpre₀ _).mpr ?_
  rw [← hval]
  exact hbad

variable {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)}

/-- **A bad squeeze of the transcript is a squeeze event of the adversary's run.** Let the
adversary `A` followed by the compiled verifier have no escape of `compiledEsc roots` on `σ`,
for roots that hold the transcript's tag and the trees' capacities, with `0 < r`, each tree's
children within the rate and a mid squeeze of at least one element. Let `st` be a valid stage
whose operations start the transcript of the adversary's output. If the stage's squeeze on `σ`
is `Stage.Bad` on `σ` and the trace of the run, then for `n` one of the three squeeze sizes the
run visits `squeezeEvent n (stageBad roots n)`, the event that `card_squeezeEvent_le` counts. -/
theorem game_visits_of_stage_bad (htag : Z.tag ∈ roots) (hfl : Z.fresh.leafRoot ∈ roots)
    (hfn : Z.fresh.nodeRoot ∈ roots) (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (hfa : Z.fresh.arity * Z.fresh.digest ≤ r)
    (haa : Z.acc.arity * Z.acc.digest ≤ r) (hr : 0 < r) (hmid : 0 < Z.midSize)
    (hv : st.Valid)
    (hpre : st.ops <+: Z.transcriptOps (A.run (answer σ)).1 (A.run (answer σ)).2.1
      (A.run (answer σ)).2.2)
    (hE : ¬ PermEscapes (Z.compiledEsc roots) (Z.game A) [] σ)
    (hbad : st.Bad σ ((Z.game A).trace (answer σ)) (Z.squeezeOn σ st.ops)) :
    ∃ n ∈ ({Z.headSize, Z.acc.width, Z.midSize} : Finset ℕ),
      PermutationVisits.visits (Duplex.squeezeEvent n (Z.stageBad roots n)) (Z.game A) [] σ
        () := by
  have hσ : answer σ ∘ Sum.inl = (σ : Block F r c → Block F r c) := rfl
  have hsz := st.size_cases
  have hpos : 0 < st.size := by
    rcases hsz with h | h | h <;> rw [h]
    · exact Nat.mul_pos (Nat.succ_pos _) Z.acc_width_pos
    · exact Z.acc_width_pos
    · exact hmid
  refine ⟨st.size, by simpa only [mem_insert, mem_singleton] using hsz, ?_⟩
  refine Stage.visits_of_bad Z htag hfl hfn hal han hfa haa hr hv hpos (fun p hp => ?_) hE hbad
  rw [mem_known]
  refine Or.inr ⟨(Sum.inl p.1, p.2), ?_, rfl⟩
  rw [game, OracleComp.trace_bind, OracleComp.trace_mapQuery, hσ]
  exact List.mem_append_right _ (List.mem_map_of_mem
    (Z.mem_trace_verify_transcript σ _ _ _ (Duplex.mem_trace_run_of_prefix _ hpre _ hp)))

end Event

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
