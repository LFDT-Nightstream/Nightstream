import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Stage
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Verifier
import ProtogaLattice.Proofs.Transcript.Duplex.Separation

/-!
# The bad set of a squeeze is fixed when the squeeze is made

`Spec.Accumulation.Hash.CompiledPath` reads a stage's bad set (`Stage.Bad`) from an oracle, which
gives the earlier squeezes, and from a trace, which gives the words under the stage's roots. The
compiled verifier's outcome reads both at the end: the permutation `σ` and the whole trace. The
bad set of a squeeze has to be a function of what is known when the squeeze's first call is made.
This module shows that the two agree on a trace with no escape of `compiledEsc`.

* `known_pairsTrace`, `readInput_pairsTrace`, `readAcc_pairsTrace`: the words read from the
  pairs known after a trace are the words read from the trace.
* `mem_or_fresh_append`, `SpongeTree.readWord_append_eq_of_targets`: `readWord_append_eq`
  (`Proofs.Transcript.HashTree.Stable`) with the target event asked only at the fresh forward
  queries of the trace's second part, at the pairs known before each.
* `squeezeOn_lookup`: a squeeze of operations whose calls the known pairs hold is the same on the
  pairs as on `σ`.
* `Stage.bad_congr`: `Stage.Bad` reads the oracle through the squeezes of prefixes of the
  stage's operations, and the trace through the words under the stage's roots.
* `readWord_fresh_fixed`, `readWord_acc_fixed`, `Stage.bad_fixed`: on a trace
  `tr₀ ++ (x, y) :: tr₁` of `σ` with no
  escape of `compiledEsc`, for a stage named at the forward query `x` whose earlier calls are
  known after `tr₀`, the words under the stage's roots and the stage's bad set are the same read
  at the query and read at the end.

## The escape events

Beyond the two `treeEsc` events of `compiled_reaches`, a known capacity or a known output's
digest at each tree's digest length, `compiledEsc` adds four:

* `chunkEsc` for the fresh tree and for the accumulators' tree: a fresh answer whose digest is a
  child in the rate of a known input, a node hashed before its child;
* a fresh answer whose digest at the fresh tree's length is the fresh root of a stage named at
  the queried state or at a known input (`freshTargets`);
* a fresh answer whose digest at the accumulators' length is an old root or the new root of
  such a stage (`accTargets`).

A node's children have to fit the rate, `arity * digest ≤ r`, for each tree.
-/

namespace ProtogaLattice.RoK

open Finset Equiv PermQuery

section Pairs

variable {S : Type*}

/-- The pairs known after the trace of forward queries at the pairs `h` are `h`. -/
theorem known_pairsTrace (h : List (S × S)) :
    known [] (Protocols.HashAccumulation.pairsTrace h) = h := by
  induction h with
  | nil => rfl
  | cons p h ih =>
    simp only [Protocols.HashAccumulation.pairsTrace, List.reverse_cons, List.map_append,
      List.map_cons, List.map_nil] at ih ⊢
    rw [known_append, ih]
    rfl

end Pairs

section Fresh

variable {R C : Type*} {roots : Finset C} [Fintype R] [Fintype C] [DecidableEq R]
  [DecidableEq C]

/-- **A late sponge call, with its place.** Let `tr₁ ++ tr₂` be a trace of `σ` with no escape of
`esc`, whose sets contain those of a capacity collision. A known pair whose input has a
backtracking chain to a root is known after `tr₁`, or it is a forward query of `tr₂` whose answer
was outside its escape set at the pairs known before it. -/
theorem mem_or_fresh_append {σ : Perm (R × C)}
    {esc : List ((R × C) × (R × C)) → PermQuery (R × C) → Finset (R × C)}
    (hcap : ∀ h t, capEsc roots h t ⊆ esc h t) {tr₁ tr₂ : List (PermQuery (R × C) × (R × C))}
    (htr : ∀ e ∈ tr₁ ++ tr₂, e.2 = answer σ e.1) (hE : ¬ TraceEscapes esc [] (tr₁ ++ tr₂))
    {p : (R × C) × (R × C)} (hp : p ∈ known [] (tr₁ ++ tr₂))
    {ch : List ((R × C) × (R × C))} (hch : BTChain roots (known [] (tr₁ ++ tr₂)) p.1 ch) :
    p ∈ known [] tr₁ ∨ ∃ a tr₃, tr₂ = a ++ (.inl p.1, p.2) :: tr₃ ∧
      p.2 ∉ esc (known [] (tr₁ ++ a)) (.inl p.1) := by
  obtain ⟨tr₀, tr₃, hsplit, -, hout, -⟩ := forward_fresh_of_btChain hcap _ htr hE p hp ch hch
  rcases List.append_eq_append_iff.mp hsplit with ⟨a, rfl, h₂⟩ | ⟨c', rfl, hc'⟩
  · exact Or.inr ⟨a, tr₃, h₂, hout⟩
  · cases c' with
    | nil => exact Or.inr ⟨[], tr₃, by simpa using hc'.symm, by simpa using hout⟩
    | cons y c'' =>
      obtain rfl : (.inl p.1, p.2) = y := (List.cons.inj hc').1
      exact Or.inl (mem_known.mpr (Or.inr ⟨(.inl p.1, p.2), by simp, rfl⟩))

end Fresh

namespace HashTree.SpongeTree

variable {F : Type*} [AddCommGroup F] [DecidableEq F] [Fintype F] {r c : ℕ} (T : SpongeTree F c)

/-- **A leaf read late was there**, with the target event asked only where it can occur. As
`readTree_of_append_eq_some`, but the digest `rt` is asked to be in the escape set only at the
fresh forward queries of `tr₂`, each at the pairs known before it. -/
theorem readTree_of_append_eq_some_of_targets {roots : Finset (Fin c → F)}
    (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots) (har : T.arity * T.digest ≤ r)
    {σ : Perm (Block F r c)} {tr₁ tr₂ : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr₁ ++ tr₂, e.2 = answer σ e.1)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hdigE : ∀ h t, digEsc (digestOf T.digest) h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t) {rt : T.Digest}
    (htgt : ∀ a x y tr₃, tr₂ = a ++ (.inl x, y) :: tr₃ →
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆
        esc (known [] (tr₁ ++ a)) (.inl x))
    (hE : ¬ TraceEscapes esc [] (tr₁ ++ tr₂)) {pos : List (Fin T.arity)} {leaf : T.Leaf}
    (h : T.readTree (tr₁ ++ tr₂) rt pos = some leaf) : T.readTree tr₁ rt pos = some leaf := by
  have hu : ChainsUnique roots (known [] (tr₁ ++ tr₂)) :=
    chainsUnique_known htr (by simp [Agrees]) chainsUnique_nil fun h =>
      hE (traceEscapes_mono hcapE h)
  have hdu : DigestsUnique (digestOf T.digest) roots (known [] (tr₁ ++ tr₂)) :=
    digestsUnique_known hcapE hdigE htr (by simp [Agrees]) digestsUnique_nil hE
  have hag : ∀ a tr₃, tr₂ = a ++ tr₃ → Agrees σ (known [] (tr₁ ++ a)) := fun a tr₃ h₂ =>
    agrees_known (fun e he => htr e (by
      rw [h₂, ← List.append_assoc]
      exact List.mem_append_left _ he)) (by simp [Agrees])
  refine T.read_restrict hleaf hnode har (fun _ hp => mem_known_append hp) hu hdu
    (fun p hp hch => ?_) pos rt (fun p hp hch hpd => ?_) h
  · obtain ⟨ch, hch⟩ := hch
    rcases mem_or_fresh_append hcapE htr hE hp hch with hp₁ | ⟨a, tr₃, h₂, hout⟩
    · exact Or.inl hp₁
    · have hag' := hag a _ h₂
      refine Or.inr ⟨fun q hq hqe => ?_, fun q hq i hi hqe => ?_⟩
      · have hc : p.2.2 ∉ knownCaps roots (known [] (tr₁ ++ a)) (.inl p.1) := fun hm =>
          hout (hcapE _ _ (by simp [capEsc, hm]))
        exact ((not_mem_knownCaps hag' hc).2.2 q (mem_known_append hq)).1 hqe
      · refine hout (hchE _ _ ?_)
        simp only [chunkEsc, mem_filter, mem_univ, true_and, mem_biUnion, mem_insert, mem_image,
          mem_range]
        exact ⟨q.1, Or.inr (lookup_of_mem hag' (mem_known_append hq)).1, i, hi, hqe⟩
  · obtain ⟨ch, hch⟩ := hch
    rcases mem_or_fresh_append hcapE htr hE hp hch with hp₁ | ⟨a, tr₃, h₂, hout⟩
    · exact hp₁
    · exact absurd (htgt a _ _ tr₃ h₂ (by simp [hpd])) hout

/-- **The read word is stable**, with the target event asked only at the fresh forward queries
of `tr₂`. -/
theorem readWord_append_eq_of_targets {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (har : T.arity * T.digest ≤ r) {σ : Perm (Block F r c)}
    {tr₁ tr₂ : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr₁ ++ tr₂, e.2 = answer σ e.1)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hdigE : ∀ h t, digEsc (digestOf T.digest) h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t) {rt : T.Digest}
    (htgt : ∀ a x y tr₃, tr₂ = a ++ (.inl x, y) :: tr₃ →
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆
        esc (known [] (tr₁ ++ a)) (.inl x))
    (hE : ¬ TraceEscapes esc [] (tr₁ ++ tr₂)) (n h : ℕ) :
    T.readWord n h (tr₁ ++ tr₂) rt = T.readWord n h tr₁ rt := by
  have hE' : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] (tr₁ ++ tr₂) := fun h =>
    hE (traceEscapes_mono (fun h t => union_subset (hcapE h t) (hdigE h t)) h)
  funext j
  simp only [readWord]
  cases h₁ : T.readTree tr₁ rt (digits T.arity h j) with
  | some leaf => exact T.readTree_append_of_eq_some hleaf hnode htr hE' h₁
  | none =>
    cases h₂ : T.readTree (tr₁ ++ tr₂) rt (digits T.arity h j) with
    | none => rfl
    | some leaf =>
      rw [T.readTree_of_append_eq_some_of_targets hleaf hnode har htr hcapE hdigE hchE htgt hE
        h₂] at h₁
      exact absurd h₁ (by simp)

end HashTree.SpongeTree

namespace Duplex

variable {F : Type*} [Add F] [Zero F] {r c : ℕ}

theorem trace_foldlM_step_append (O : Block F r c → Block F r c)
    (ops₁ ops₂ : List (SpongeOp F)) :
    ∀ acc : DState F r c × List F, ((ops₁ ++ ops₂).foldlM step acc).trace O =
      (ops₁.foldlM step acc).trace O ++
        (ops₂.foldlM step ((ops₁.foldlM step acc).run O)).trace O := by
  induction ops₁ with
  | nil => exact fun _ => rfl
  | cons o ops ih =>
    intro acc
    rw [List.cons_append, List.foldlM_cons, List.foldlM_cons, OracleComp.bind_eq,
      OracleComp.bind_eq, OracleComp.trace_bind, OracleComp.trace_bind, OracleComp.run_bind, ih,
      List.append_assoc]

/-- The calls of a run are the calls of a prefix of its operations, then those of the rest. -/
theorem trace_run_append (root : Fin c → F) (ops₁ ops₂ : List (SpongeOp F))
    (O : Block F r c → Block F r c) :
    (run root (ops₁ ++ ops₂)).trace O =
      (run root ops₁).trace O ++ (ops₂.foldlM step ((run root ops₁).run O)).trace O :=
  trace_foldlM_step_append O ops₁ ops₂ _

/-- The calls of a prefix of the operations are among the calls of the run. -/
theorem mem_trace_run_of_prefix (root : Fin c → F) {ops₁ ops : List (SpongeOp F)}
    (hpre : ops₁ <+: ops) (O : Block F r c → Block F r c) {p : Block F r c × Block F r c}
    (hp : p ∈ (run root ops₁).trace O) : p ∈ (run root ops).trace O := by
  obtain ⟨ops₂, rfl⟩ := hpre
  rw [trace_run_append]
  exact List.mem_append_left _ hp

end Duplex

end ProtogaLattice.RoK

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

section Read

variable [DecidableEq F] {w w' : List (PermQuery (Block F r c) × Block F r c)}

/-- The fresh words read from a trace depend on it through its known pairs. -/
theorem readFresh_congr (hk : known [] w = known [] w') (rt : Z.fresh.Digest) :
    Z.readFresh w rt = Z.readFresh w' rt := by
  funext i p
  simp only [readFresh, SpongeTree.readWord, SpongeTree.readTree, hk]

/-- The word read from a trace under an accumulator's root depends on the trace through its
known pairs. -/
theorem readAcc_congr (hk : known [] w = known [] w') (rt : Z.acc.Digest) :
    Z.readAcc w rt = Z.readAcc w' rt := by
  funext p
  simp only [readAcc, SpongeTree.readWord, SpongeTree.readTree, hk]

/-- The words read from the pairs known after a trace are the words read from the trace. -/
theorem readInput_pairsTrace (tr : List (PermQuery (Block F r c) × Block F r c))
    (x : Z.Statement) : Z.readInput (pairsTrace (known [] tr)) x = Z.readInput tr x := by
  simp only [readInput, Z.readFresh_congr (known_pairsTrace _),
    Z.readAcc_congr (known_pairsTrace _)]

theorem readAcc_pairsTrace (tr : List (PermQuery (Block F r c) × Block F r c))
    (rt : Z.acc.Digest) : Z.readAcc (pairsTrace (known [] tr)) rt = Z.readAcc tr rt :=
  Z.readAcc_congr (known_pairsTrace _) rt

/-- **Replay of a squeeze.** A squeeze of operations whose calls on `σ` are among pairs that
agree with `σ` is the same answered from the pairs. -/
theorem squeezeOn_lookup {σ : Perm (Block F r c)} {h : List (Block F r c × Block F r c)}
    (hh : Agrees σ h) {ops : List (SpongeOp F)}
    (hin : ∀ p ∈ (Duplex.run Z.tag ops).trace σ, p ∈ h) :
    Z.squeezeOn (lookup h) ops = Z.squeezeOn σ ops := by
  have e₁ : (answerFrom h ∘ Sum.inl : Block F r c → Block F r c) = lookup h := rfl
  have e₂ : (answer σ ∘ Sum.inl : Block F r c → Block F r c) = σ := rfl
  have key := run_answerFrom hh ((Duplex.run Z.tag ops).mapQuery Sum.inl) fun e he => by
    rw [OracleComp.trace_mapQuery, e₂] at he
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp he
    exact hin p hp
  rw [OracleComp.run_mapQuery, OracleComp.run_mapQuery, e₁, e₂] at key
  exact congrArg Prod.snd key

end Read

theorem roundOps_ne_nil {msgs : List (List F)} (h : msgs ≠ []) : Z.roundOps msgs ≠ [] := by
  cases msgs with
  | nil => exact absurd rfl h
  | cons a as => simp [roundOps]

namespace Stage

variable {Z} (st : Z.Stage)

theorem prefix_pre_of_append {A B : List (SpongeOp F)} (h : A ++ B = st.ops) (hB : B ≠ []) :
    A <+: st.pre := by
  rw [pre, ← h, List.dropLast_append_of_ne_nil hB]
  exact List.prefix_append _ _

theorem ops_of_mid_none (hm : st.mid = none) : st.ops = Z.firstOps st.x st.μs st.first := by
  simp only [ops, hm]

theorem ops_of_mid_some {a : Z.acc.Digest × K × K} (hm : st.mid = some a) :
    st.ops = st.midOps a ++ Z.roundOps (st.second.map Z.encVec) := by
  simp only [ops, hm]

/-- Before the new root is absorbed, the operations up to an earlier round's squeeze are among
those before the stage's squeeze. -/
theorem firstOps_take_prefix_of_none (hm : st.mid = none) {i : ℕ} (hi : i < st.first.length) :
    Z.firstOps st.x st.μs (st.first.take i) <+: st.pre := by
  refine st.prefix_pre_of_append (B := Z.roundOps ((st.first.drop i).map Z.encVec)) ?_
    (Z.roundOps_ne_nil ?_)
  · rw [firstOps_append_drop, st.ops_of_mid_none hm]
  · simpa using hi

/-- After the new root is absorbed, the operations up to any squeeze of the first sum-check are
among those before the stage's squeeze. -/
theorem firstOps_take_prefix_of_some {a : Z.acc.Digest × K × K} (hm : st.mid = some a) (i : ℕ) :
    Z.firstOps st.x st.μs (st.first.take i) <+: st.pre := by
  refine st.prefix_pre_of_append (B := Z.roundOps ((st.first.drop i).map Z.encVec) ++
    ([.absorb (List.ofFn a.1 ++ Z.encK a.2.1 ++ Z.encK a.2.2), .squeeze Z.midSize] ++
      Z.roundOps (st.second.map Z.encVec))) ?_ (by simp)
  rw [← List.append_assoc, firstOps_append_drop, st.ops_of_mid_some hm, midOps]
  simp

/-- The operations up to an earlier squeeze of the second sum-check, or up to the mid squeeze at
`i = 0`, are among those before the stage's squeeze. -/
theorem midOps_take_prefix {a : Z.acc.Digest × K × K} (hm : st.mid = some a) {i : ℕ}
    (hi : i < st.second.length) :
    st.midOps a ++ Z.roundOps ((st.second.take i).map Z.encVec) <+: st.pre := by
  refine st.prefix_pre_of_append (B := Z.roundOps ((st.second.drop i).map Z.encVec)) ?_
    (Z.roundOps_ne_nil ?_)
  · rw [List.append_assoc, ← roundOps_append, ← List.map_append, List.take_append_drop,
      st.ops_of_mid_some hm]
  · simpa using hi

variable {O O' : Block F r c → Block F r c}
  (hO : ∀ ops', ops' <+: st.pre → Z.squeezeOn O ops' = Z.squeezeOn O' ops')

include hO

theorem head_congr (h : st.mid.isSome ∨ st.first ≠ []) : st.head O = st.head O' := by
  unfold head
  rw [hO]
  cases hm : st.mid with
  | some a => simpa using st.firstOps_take_prefix_of_some hm 0
  | none =>
    have hf : st.first ≠ [] := by
      rcases h with h | h
      · simp [hm] at h
      · exact h
    simpa using st.firstOps_take_prefix_of_none hm (List.length_pos_iff.mpr hf)

theorem γ_congr (i : ℕ) (h : st.mid.isSome ∨ i + 1 < st.first.length) : st.γ O i = st.γ O' i := by
  unfold γ
  rw [hO]
  cases hm : st.mid with
  | some a => exact st.firstOps_take_prefix_of_some hm _
  | none =>
    have hi : i + 1 < st.first.length := by
      rcases h with h | h
      · simp [hm] at h
      · exact h
    exact st.firstOps_take_prefix_of_none hm hi

theorem midCh_congr {a : Z.acc.Digest × K × K} (hm : st.mid = some a) (h : st.second ≠ []) :
    st.midCh O a = st.midCh O' a := by
  unfold midCh
  rw [hO]
  simpa [roundOps] using st.midOps_take_prefix hm (List.length_pos_iff.mpr h)

theorem α_congr {a : Z.acc.Digest × K × K} (hm : st.mid = some a) {i : ℕ}
    (h : i + 1 < st.second.length) : st.α O a i = st.α O' a i := by
  unfold α
  rw [hO]
  exact st.midOps_take_prefix hm h

variable [DecidableEq F] [Fintype K] [DecidableEq K]

/-- **A stage's bad set reads the oracle and the trace through the stage.** Two oracles that
give the same squeeze to every prefix of the operations before the stage's squeeze, and two
traces that give the same words to the stage's statement and the same word to its new root, give
the stage the same bad set. -/
theorem bad_congr {w w' : List (PermQuery (Block F r c) × Block F r c)}
    (hI : Z.readInput w st.x = Z.readInput w' st.x)
    (hacc : ∀ a, st.mid = some a → Z.readAcc w a.1 = Z.readAcc w' a.1) (l : List F) :
    st.Bad O w l ↔ st.Bad O' w' l := by
  obtain ⟨x, μs, first, mid, second⟩ := st
  cases mid with
  | none =>
    cases first with
    | nil =>
      dsimp only [Bad] at hI ⊢
      rw [hI]
    | cons f fs =>
      have hh := head_congr _ hO (Or.inr (List.cons_ne_nil f fs))
      have hγ := fun i hi => γ_congr _ hO i (Or.inr hi)
      dsimp only [Bad] at hI hh hγ ⊢
      rw [hI, hh]
      apply iff_of_eq
      congr 1
      funext i
      split_ifs with hi
      · exact hγ i hi
      · rfl
  | some a =>
    have hh := head_congr _ hO (Or.inl rfl)
    have hγ : ∀ i, Stage.γ ⟨x, μs, first, some a, second⟩ O i = Stage.γ _ O' i :=
      fun i => γ_congr _ hO i (Or.inl rfl)
    have ha := hacc a rfl
    cases second with
    | nil =>
      dsimp only [Bad] at hI hh ha ⊢
      rw [hI, hh, ha]
      simp only [hγ]
    | cons f fs =>
      have hm := midCh_congr _ hO (a := a) rfl (List.cons_ne_nil f fs)
      have hα := fun i hi => α_congr _ hO (a := a) rfl (i := i) hi
      dsimp only [Bad] at hI hh ha hm hα ⊢
      rw [hI, hh, ha, hm]
      simp only [hγ]
      apply iff_of_eq
      congr 1
      funext i
      split_ifs with hi
      · exact hα i hi
      · rfl

end Stage

section Fixed

variable [DecidableEq F] [Fintype F] {σ : Perm (Block F r c)}
  {roots : Finset (Fin c → F)} {tr₀ tr₁ : List (PermQuery (Block F r c) × Block F r c)}
  {q y : Block F r c} {st : Z.Stage}

theorem capEsc_subset_compiledEsc (h : List (Block F r c × Block F r c))
    (e : PermQuery (Block F r c)) : capEsc roots h e ⊆ Z.compiledEsc roots h e := by
  intro u hu
  simp only [compiledEsc, treeEsc, mem_union]
  tauto

/-- Chains are unique among the pairs known after a prefix of a trace with no escape of
`compiledEsc`. -/
theorem chainsUnique_of_compiledEsc {a b : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ a ++ b, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.compiledEsc roots) [] (a ++ b)) :
    ChainsUnique roots (known [] a) :=
  chainsUnique_known (fun e he => htr e (List.mem_append_left _ he)) (by simp [Agrees])
    chainsUnique_nil fun h => hE (by
      rw [traceEscapes_append]
      exact Or.inl (traceEscapes_mono (Z.capEsc_subset_compiledEsc) h))

/-- A stage named at a state stays named there after more of an escape-free trace. -/
theorem Named.append (hnamed : Z.Named roots (known [] tr₀) q st)
    {a b : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ (tr₀ ++ a) ++ b, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.compiledEsc roots) [] ((tr₀ ++ a) ++ b)) :
    Z.Named roots (known [] (tr₀ ++ a)) q st :=
  ⟨hnamed.1, backTrack_mono (fun _ hp => mem_known_append hp)
    (Z.chainsUnique_of_compiledEsc htr hE) hnamed.2⟩

/-- After the forward query at a state where a stage is named, the state or a known input is
named with that stage. -/
theorem named_target (hnamed : Z.Named roots (known [] tr₀) q st)
    (htr : ∀ e ∈ tr₀ ++ (.inl q, y) :: tr₁, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.compiledEsc roots) [] (tr₀ ++ (.inl q, y) :: tr₁))
    {a tr₃ : List (PermQuery (Block F r c) × Block F r c)} {x' y' : Block F r c}
    (h₂ : (.inl q, y) :: tr₁ = a ++ (.inl x', y') :: tr₃) :
    ∃ z ∈ insert (PermQuery.point (.inl x' : PermQuery (Block F r c)))
        (dom (known [] (tr₀ ++ a))), Z.Named roots (known [] (tr₀ ++ a)) z st := by
  have hsplit : tr₀ ++ (.inl q, y) :: tr₁ = (tr₀ ++ a) ++ (.inl x', y') :: tr₃ := by
    rw [h₂, List.append_assoc]
  rw [hsplit] at htr hE
  refine ⟨q, ?_, hnamed.append Z htr hE⟩
  cases a with
  | nil =>
    obtain rfl : q = x' := by simpa using congrArg (fun e => e.1) (List.cons.inj h₂).1
    exact mem_insert_self _ _
  | cons e a' =>
    obtain rfl : (.inl q, y) = e := (List.cons.inj h₂).1
    refine mem_insert_of_mem ?_
    simp only [dom, List.mem_toFinset, List.mem_map]
    exact ⟨(q, y), mem_known.mpr (Or.inr ⟨(.inl q, y), by simp, rfl⟩), rfl⟩

/-- **The fresh words of a named stage are fixed at its query.** On a trace of `σ` with no
escape of `compiledEsc`, the word read under the fresh root of a stage named at a forward query
is the same read before the query and read at the end. -/
theorem readWord_fresh_fixed (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hfa : Z.fresh.arity * Z.fresh.digest ≤ r)
    (hnamed : Z.Named roots (known [] tr₀) q st)
    (htr : ∀ e ∈ tr₀ ++ (.inl q, y) :: tr₁, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.compiledEsc roots) [] (tr₀ ++ (.inl q, y) :: tr₁))
    {g : Z.fresh.Digest} (hg : st.HasFreshRoot g) (n h : ℕ) :
    Z.fresh.readWord n h (tr₀ ++ (.inl q, y) :: tr₁) g = Z.fresh.readWord n h tr₀ g := by
  refine Z.fresh.readWord_append_eq_of_targets hfl hfn hfa htr
    (Z.capEsc_subset_compiledEsc) (fun h e u hu => ?_) (fun h e u hu => ?_)
    (fun a x' y' tr₃ h₂ u hu => ?_) hE n h
  · simp only [compiledEsc, treeEsc, mem_union]
    tauto
  · simp only [compiledEsc, mem_union]
    tauto
  · obtain ⟨z, hz, hzn⟩ := Z.named_target hnamed htr hE h₂
    have hmem : u ∈ univ.filter fun v : Block F r c =>
        digestOf Z.fresh.digest v.1 ∈ Z.freshTargets roots (known [] (tr₀ ++ a)) (.inl x') :=
      Finset.mem_filter.mpr ⟨mem_univ _, by
        classical
        rw [freshTargets, Finset.mem_filter]
        exact ⟨mem_univ _, z, hz, st, hzn, (Finset.mem_filter.mp hu).2 ▸ hg⟩⟩
    simp only [compiledEsc, mem_union]
    tauto

/-- **The accumulators' words of a named stage are fixed at its query.** The same for the word
under an old root, or under the new root once the stage has absorbed it. -/
theorem readWord_acc_fixed (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (haa : Z.acc.arity * Z.acc.digest ≤ r) (hnamed : Z.Named roots (known [] tr₀) q st)
    (htr : ∀ e ∈ tr₀ ++ (.inl q, y) :: tr₁, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.compiledEsc roots) [] (tr₀ ++ (.inl q, y) :: tr₁))
    {g : Z.acc.Digest} (hg : st.HasAccRoot g) (n h : ℕ) :
    Z.acc.readWord n h (tr₀ ++ (.inl q, y) :: tr₁) g = Z.acc.readWord n h tr₀ g := by
  refine Z.acc.readWord_append_eq_of_targets hal han haa htr
    (Z.capEsc_subset_compiledEsc) (fun h e u hu => ?_) (fun h e u hu => ?_)
    (fun a x' y' tr₃ h₂ u hu => ?_) hE n h
  · simp only [compiledEsc, treeEsc, mem_union]
    tauto
  · simp only [compiledEsc, mem_union]
    tauto
  · obtain ⟨z, hz, hzn⟩ := Z.named_target hnamed htr hE h₂
    have hmem : u ∈ univ.filter fun v : Block F r c =>
        digestOf Z.acc.digest v.1 ∈ Z.accTargets roots (known [] (tr₀ ++ a)) (.inl x') :=
      Finset.mem_filter.mpr ⟨mem_univ _, by
        classical
        rw [accTargets, Finset.mem_filter]
        exact ⟨mem_univ _, z, hz, st, hzn, (Finset.mem_filter.mp hu).2 ▸ hg⟩⟩
    simp only [compiledEsc, mem_union]
    tauto

/-- **The bad set of a squeeze is fixed at its first call.** Let `tr₀ ++ (x, y) :: tr₁` be a
trace of `σ` with no escape of `compiledEsc`, for roots that hold the trees' capacities, and let
the stage `st` be named at the forward query `x` on the pairs known after `tr₀`, which hold the
calls of the operations before the stage's squeeze. Then `Stage.Bad` with the earlier squeezes
replayed on those pairs and the words read from them is `Stage.Bad` on `σ` and the whole
trace. -/
theorem Stage.bad_fixed [Fintype K] [DecidableEq K] (hfl : Z.fresh.leafRoot ∈ roots)
    (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (hfa : Z.fresh.arity * Z.fresh.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r)
    (hnamed : Z.Named roots (known [] tr₀) q st)
    (htr : ∀ e ∈ tr₀ ++ (.inl q, y) :: tr₁, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.compiledEsc roots) [] (tr₀ ++ (.inl q, y) :: tr₁))
    (hcalls : ∀ p ∈ (Duplex.run Z.tag st.pre).trace σ, p ∈ known [] tr₀) (l : List F) :
    st.Bad (lookup (known [] tr₀)) (pairsTrace (known [] tr₀)) l ↔
      st.Bad σ (tr₀ ++ (.inl q, y) :: tr₁) l := by
  have hag : Agrees σ (known [] tr₀) :=
    agrees_known (fun e he => htr e (List.mem_append_left _ he)) (by simp [Agrees])
  have hf : ∀ g, st.HasFreshRoot g →
      Z.readFresh (tr₀ ++ (.inl q, y) :: tr₁) g = Z.readFresh tr₀ g := fun g hg => by
    funext i p
    simp only [readFresh, Z.readWord_fresh_fixed hfl hfn hfa hnamed htr hE hg]
  have ha : ∀ g, st.HasAccRoot g →
      Z.readAcc (tr₀ ++ (.inl q, y) :: tr₁) g = Z.readAcc tr₀ g := fun g hg => by
    funext p
    simp only [readAcc, Z.readWord_acc_fixed hal han haa hnamed htr hE hg]
  have hold : ∀ j, Z.readAcc (tr₀ ++ (.inl q, y) :: tr₁) (st.x.olds j).root =
      Z.readAcc tr₀ (st.x.olds j).root := fun j => ha _ (Or.inl ⟨j, rfl⟩)
  refine st.bad_congr (fun ops' hpre => Z.squeezeOn_lookup hag fun p hp =>
    hcalls p (Duplex.mem_trace_run_of_prefix _ hpre _ hp)) ?_ (fun a hm => ?_) l
  · rw [readInput_pairsTrace]
    simp only [readInput, hf _ rfl, hold]
  · rw [readAcc_pairsTrace, ha _ (Or.inr ⟨a, hm, rfl⟩)]

end Fixed

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
