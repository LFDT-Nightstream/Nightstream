import ProtogaLattice.Proofs.Transcript.HashTree.RootLower

/-!
# A root is sensitive at every call it makes on a collision-free oracle

`SpongeTree.card_le_of_computes_roots` (`Proofs.Transcript.HashTree.RootLower`) bounds a
computation of roots from below with a constant oracle, on which every node hashes the same
children. This module bounds it with any oracle `f` and a set `G` of states that holds the calls
of the roots on `f`: a computation of the roots makes at least as many calls as the roots make
distinct calls on `f`, nodes and later leaf calls included.

* `Duplex.hashBlocks`, `Duplex.hash_follows`, `Duplex.hashVec_follows`: the blocks a hash adds
  between its calls depend on its input alone, and on any oracle its calls follow them.
* `Duplex.chain`, `Duplex.follows_chain`: the queries of a trace that follows blocks, when the
  oracle's answers along it are known.
* `Duplex.gateOn`: the oracle that answers the states of `G` as `f` does and every other state
  with one fixed state `junk`.
* `SpongeTree.Clean`, `SpongeTree.Used`: every call of a root on `f` is in `G`, and `p` is one
  of those calls.
* `SpongeTree.card_le_of_computes_roots_on`: **a computation of the roots of several trees makes
  at least as many calls as the trees make distinct calls on `f`**, when no state of `G` has the
  capacity of `junk`, no node call of `G` has the digest of `junk` among its children, and no
  root on `f` is the digest of `junk`.
-/

namespace ProtogaLattice.RoK

namespace Duplex

variable {F : Type} {r c : ℕ}

section Blocks

variable [AddMonoid F]

/-- The blocks a hash of `xs` adds into the rate before each of its calls, oldest first. They
depend on `xs` and on no oracle. -/
def hashBlocks (root : Fin c → F) (xs : List F) : List (Fin r → F) :=
  ((absorb (init root) xs).trace clearRate).map (fun e => e.1.1) ++
    [((absorb (init root) xs).run clearRate).block.1]

/-- **One hash's calls follow its blocks**: `hash_anatomy` with the blocks named. -/
theorem hash_follows (O : Block F r c → Block F r c) (root : Fin c → F) (xs : List F) {d : ℕ}
    (hd : 0 < d) (hdr : d ≤ r) :
    ∃ (tr₁ : List (Block F r c × Block F r c)) (q : Block F r c),
      (hash root xs d).trace O = tr₁ ++ [(q, O q)] ∧
      (hash root xs d).run O = (List.ofFn (O q).1).take d ∧
      Follows O (0, root) (hashBlocks root xs) tr₁ q ∧
      (xs.length ≤ r → tr₁ = []) := by
  obtain ⟨n, rfl⟩ : ∃ n, d = n + 1 := ⟨d - 1, by omega⟩
  have hsq : ((absorb (init root) xs).run O).squeezePos = Fin.last r := by
    simp [absorb]
  obtain ⟨htr, hrun⟩ := squeeze_of_full O _ hsq n hdr
  have h0 : Shifted ((0 : Fin r → F), root) (init root) (init root) :=
    ⟨rfl, rfl, by simp [init]⟩
  obtain ⟨e, hc, hs⟩ := coupled_absorb O h0 xs
  refine ⟨(absorb (init root) xs).trace O, ((absorb (init root) xs).run O).block, ?_, ?_,
    follows_of_coupled O hc hs, fun hle => ?_⟩
  · simp only [hash, OracleComp.bind_eq, OracleComp.trace_bind, OracleComp.trace_map, htr]
  · simp only [hash, OracleComp.bind_eq, OracleComp.run_bind, OracleComp.run_map, hrun]
  · simp only [absorb, OracleComp.trace_map]
    exact foldlM_absorbOne_of_room O xs (init root) (by simpa [init] using hle)

/-- The blocks of a hash hold its input. -/
theorem take_hashBlocks (hr : 0 < r) (root : Fin c → F) (xs : List F) :
    ((hashBlocks (r := r) root xs).flatMap List.ofFn).take xs.length = xs := by
  have := absorb_blocks (c := c) hr xs (init root) [] ⟨rfl, fun i => by simp [init]⟩
  simpa [hashBlocks, absorb] using this

/-- **One vector hash's calls follow its blocks.** -/
theorem hashVec_follows (O : Block F r c → Block F r c) (root : Fin c → F) {d : ℕ}
    (hd : 0 < d) (hdr : d ≤ r) {n : ℕ} (v : Fin n → F) :
    ∃ (tr₁ : List (Block F r c × Block F r c)) (q : Block F r c),
      (hashVec d root v).trace O = tr₁ ++ [(q, O q)] ∧
      (hashVec d root v).run O = answerDigest (O q) d ∧
      Follows O (0, root) (hashBlocks root (List.ofFn v)) tr₁ q ∧
      (n ≤ r → tr₁ = []) := by
  obtain ⟨tr₁, q, htr, hrun, hf, hone⟩ := hash_follows O root (List.ofFn v) hd hdr
  rw [List.length_ofFn] at hone
  refine ⟨tr₁, q, ?_, ?_, hf, hone⟩
  · rw [hashVec, OracleComp.trace_map, htr]
  · rw [hashVec, OracleComp.run_map, hrun]
    rfl

/-- The queries that follow the blocks `ds` from `base` when the `j`-th answer is `Ans (t + j)`:
each query is the answer before it, `base` for the first, with the next block added. -/
def chain (Ans : ℕ → Block F r c) : Block F r c → ℕ → List (Fin r → F) → List (Block F r c)
  | _, _, [] => []
  | base, t, d :: ds => (base.1 + d, base.2) :: chain Ans (Ans t) (t + 1) ds

theorem length_chain (Ans : ℕ → Block F r c) :
    ∀ (ds : List (Fin r → F)) (base : Block F r c) (t : ℕ),
      (chain Ans base t ds).length = ds.length
  | [], _, _ => rfl
  | _ :: ds, _, t => congrArg (· + 1) (length_chain Ans ds _ (t + 1))

/-- A query of a chain past the first has the capacity of the answer before it. -/
theorem chain_cap_succ (Ans : ℕ → Block F r c) :
    ∀ (ds : List (Fin r → F)) (base : Block F r c) (t j : ℕ) (q : Block F r c),
      (chain Ans base t ds)[j + 1]? = some q → q.2 = (Ans (t + j)).2
  | [], _, _, _, _, h => by simp [chain] at h
  | [_], _, _, _, _, h => by simp [chain] at h
  | _ :: d' :: ds, _, t, 0, q, h => by
    have hq : q = ((Ans t).1 + d', (Ans t).2) := by simpa [chain] using h.symm
    rw [hq]
    rfl
  | _ :: d' :: ds, _, t, j + 1, q, h => by
    have := chain_cap_succ Ans (d' :: ds) (Ans t) (t + 1) j q (by simpa [chain] using h)
    rwa [show t + 1 + j = t + (j + 1) by omega] at this

/-- **A trace that follows blocks is their chain**, when the oracle answers every query of the
chain but the last as `Ans` says. -/
theorem follows_chain {O : Block F r c → Block F r c} {Ans : ℕ → Block F r c} :
    ∀ (ds : List (Fin r → F)) (base : Block F r c) (t : ℕ)
      (tr : List (Block F r c × Block F r c)) (s : Block F r c), Follows O base ds tr s →
      (∀ j q, (chain Ans base t ds)[j]? = some q → j + 1 < ds.length → O q = Ans (t + j)) →
      tr.map Prod.fst ++ [s] = chain Ans base t ds
  | [], _, _, [], _, hf, _ => hf.elim
  | [], _, _, _ :: _, _, hf, _ => hf.elim
  | [_], _, _, [], s, hf, _ => by
    rw [show s = _ from hf]
    rfl
  | [_], _, _, (_, _) :: [], _, ⟨_, _, hf⟩, _ => hf.elim
  | [_], _, _, (_, _) :: _ :: _, _, ⟨_, _, hf⟩, _ => hf.elim
  | _ :: _ :: _, _, _, [], _, hf, _ => hf.elim
  | d :: d' :: ds, base, t, (q, o) :: tr, s, ⟨hq, ho, hf⟩, hA => by
    have hoA : o = Ans t := by
      rw [ho]
      simpa using hA 0 q (by simp [chain, hq]) (by simp)
    rw [hoA] at hf
    have ih := follows_chain (d' :: ds) (Ans t) (t + 1) tr s hf fun j q' hj hlt => by
      have := hA (j + 1) q' (by simpa [chain] using hj) (by simp at hlt ⊢; omega)
      rwa [show t + (j + 1) = t + 1 + j by omega] at this
    rw [List.map_cons, List.cons_append, ih, hq]
    rfl

end Blocks

open Classical in
/-- The oracle that answers a state of `G` as `f` does and every other state with `junk`. -/
noncomputable def gateOn (f : Block F r c → Block F r c) (G : Block F r c → Prop)
    (junk : Block F r c) : Block F r c → Block F r c :=
  fun s => if G s then f s else junk

section GateOn

variable {f : Block F r c → Block F r c} {G : Block F r c → Prop} {junk : Block F r c}

theorem gateOn_of (s : Block F r c) (h : G s) : gateOn f G junk s = f s :=
  ite_eq_left h

theorem gateOn_of_not (s : Block F r c) (h : ¬ G s) : gateOn f G junk s = junk :=
  ite_eq_right h

variable [AddMonoid F]

/-- A trace on `gateOn` that starts at the capacity of `junk`, or has a query outside `G`, ends
at the capacity of `junk`. -/
theorem follows_gateOn_junk (hG : ∀ s, G s → s.2 ≠ junk.2) :
    ∀ (B : List (Fin r → F)) (tr : List (Block F r c × Block F r c)) (base s : Block F r c),
      Follows (gateOn f G junk) base B tr s → (base.2 = junk.2 ∨ ∃ e ∈ tr, ¬ G e.1) →
        s.2 = junk.2
  | [], [], _, _, hf, _ => hf.elim
  | _ :: _ :: _, [], _, _, hf, _ => hf.elim
  | [], _ :: _, _, _, hf, _ => hf.elim
  | [_], [], base, s, hf, hb => by
    rcases hb with hb | ⟨e, he, _⟩
    · rw [show s = _ from hf]
      exact hb
    · simp at he
  | _ :: ds, (q, o) :: tr, base, s, ⟨hq, ho, hf⟩, hb => by
    by_cases hGq : G q
    · refine follows_gateOn_junk hG ds tr o s hf (Or.inr ?_)
      rcases hb with hb | ⟨e, he, hne⟩
      · exact absurd (by rw [hq]; exact hb) (hG q hGq)
      · rcases List.mem_cons.mp he with rfl | he
        · exact absurd hGq hne
        · exact ⟨e, he, hne⟩
    · refine follows_gateOn_junk hG ds tr o s hf (Or.inl ?_)
      rw [ho, gateOn_of_not q hGq]

/-- **A vector hash on `gateOn`** returns the digest of `junk`, or every one of its calls is in
`G` and it makes the same calls with the same result on `f`. -/
theorem hashVec_gateOn (hG : ∀ s, G s → s.2 ≠ junk.2) (root : Fin c → F) {d : ℕ} (hd : 0 < d)
    (hdr : d ≤ r) {n : ℕ} (v : Fin n → F) :
    (hashVec d root v).run (gateOn f G junk) = answerDigest junk d ∨
      ((∀ e ∈ (hashVec d root v).trace (gateOn f G junk), G e.1) ∧
        (hashVec d root v).trace f = (hashVec d root v).trace (gateOn f G junk) ∧
        (hashVec d root v).run f = (hashVec d root v).run (gateOn f G junk)) := by
  obtain ⟨tr₁, q, B, htr, hrun, hf, -, -⟩ := hashVec_anatomy (gateOn f G junk) root hd hdr v
  by_cases hq : G q
  · have hall : ∀ e ∈ (hashVec d root v).trace (gateOn f G junk), G e.1 := fun e he => by
      rw [htr] at he
      rcases List.mem_append.mp he with he | he
      · by_contra hne
        exact hG q hq (follows_gateOn_junk hG B tr₁ _ q hf (Or.inr ⟨e, he, hne⟩))
      · rw [List.mem_singleton.mp he]
        exact hq
    have hag : ∀ e ∈ (hashVec d root v).trace (gateOn f G junk), f e.1 = e.2 := fun e he => by
      rw [OracleComp.eq_of_mem_trace he, gateOn_of e.1 (hall e he)]
    exact Or.inr ⟨hall, OracleComp.trace_eq_of_trace hag, OracleComp.run_eq_of_trace hag⟩
  · exact Or.inl (by rw [hrun, gateOn_of_not q hq])

/-- A vector hash whose calls on `f` are all in `G` makes the same calls with the same result on
`gateOn`. -/
theorem hashVec_gateOn_of (root : Fin c → F) {d n : ℕ} (v : Fin n → F)
    (h : ∀ e ∈ (hashVec d root v).trace f, G e.1) :
    (hashVec d root v).trace (gateOn f G junk) = (hashVec d root v).trace f ∧
      (hashVec d root v).run (gateOn f G junk) = (hashVec d root v).run f := by
  have hag : ∀ e ∈ (hashVec d root v).trace f, gateOn f G junk e.1 = e.2 := fun e he => by
    rw [OracleComp.eq_of_mem_trace he, gateOn_of e.1 (h e he)]
  exact ⟨OracleComp.trace_eq_of_trace hag, OracleComp.run_eq_of_trace hag⟩

end GateOn

end Duplex

namespace HashTree.SpongeTree

open Duplex OracleComp

variable {F : Type} [AddMonoid F] {r c : ℕ} (T : SpongeTree F c)

/-- Every call that the root of the tree of height `h` over `L` makes on `f` is in `G`. -/
def Clean (f : Block F r c → Block F r c) (G : Block F r c → Prop) :
    ℕ → (List (Fin T.arity) → T.Leaf) → Prop
  | 0, L => ∀ e ∈ (T.leafHash (L [])).trace f, G e.1
  | h + 1, L => (∀ i, Clean f G h fun pos => L (i :: pos)) ∧
      ∀ e ∈ (T.nodeHash fun i => T.rootOn f h fun pos => L (i :: pos)).trace f, G e.1

/-- The state `p` is a call that the root of the tree of height `h` over `L` makes on `f`: a
call of a leaf's hash or of a node's hash. -/
def Used (f : Block F r c → Block F r c) (p : Block F r c) :
    ℕ → (List (Fin T.arity) → T.Leaf) → Prop
  | 0, L => p ∈ ((T.leafHash (L [])).trace f).map Prod.fst
  | h + 1, L => (∃ i, Used f p h fun pos => L (i :: pos)) ∨
      p ∈ ((T.nodeHash fun i => T.rootOn f h fun pos => L (i :: pos)).trace f).map Prod.fst

variable {T} {f : Block F r c → Block F r c} {G : Block F r c → Prop} {junk : Block F r c}

/-- The root of a tree whose calls on `f` are in `G` is the same on `gateOn`. -/
theorem rootOn_gateOn_clean :
    ∀ (h : ℕ) (L : List (Fin T.arity) → T.Leaf), T.Clean f G h L →
      T.rootOn (gateOn f G junk) h L = T.rootOn f h L
  | 0, L, hc => (hashVec_gateOn_of T.leafRoot (L []) hc).2
  | h + 1, L, hc => by
    have hk : (fun i => T.rootOn (gateOn f G junk) h fun pos => L (i :: pos)) =
        fun i => T.rootOn f h fun pos => L (i :: pos) :=
      funext fun i => rootOn_gateOn_clean h _ (hc.1 i)
    show T.nodeOn (gateOn f G junk) (fun i =>
      T.rootOn (gateOn f G junk) h fun pos => L (i :: pos)) =
        T.nodeOn f fun i => T.rootOn f h fun pos => L (i :: pos)
    rw [hk]
    exact (hashVec_gateOn_of T.nodeRoot _ hc.2).2

/-- **A changed answer reaches the root.** On `gateOn` without the state `p`, the root of a tree
whose calls on `f` are in `G` is the digest of `junk` or the root on `f`, and it is the digest
of `junk` when `p` is one of those calls. -/
theorem rootOn_gateOn_changed (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (hnode : T.arity * T.digest ≤ r) (hG : ∀ s, G s → s.2 ≠ junk.2)
    (hslot : ∀ (B₁ : Fin r → F) (kids : Fin T.arity → T.Digest), G (B₁, T.nodeRoot) →
      (List.ofFn B₁).take (T.arity * T.digest) = List.ofFn (flat kids) →
      ∀ i, kids i ≠ answerDigest junk T.digest)
    (p : Block F r c) :
    ∀ (h : ℕ) (L : List (Fin T.arity) → T.Leaf), T.Clean f G h L →
      (T.rootOn (gateOn f (fun s => G s ∧ s ≠ p) junk) h L = answerDigest junk T.digest ∨
        T.rootOn (gateOn f (fun s => G s ∧ s ≠ p) junk) h L = T.rootOn f h L) ∧
      (T.Used f p h L →
        T.rootOn (gateOn f (fun s => G s ∧ s ≠ p) junk) h L = answerDigest junk T.digest) := by
  have hG' : ∀ s : Block F r c, (G s ∧ s ≠ p) → s.2 ≠ junk.2 := fun s hs => hG s hs.1
  intro h
  induction h with
  | zero =>
    intro L _
    have hg := hashVec_gateOn (f := f) hG' T.leafRoot hd hdr (L [])
    refine ⟨hg.imp_right fun h => h.2.2.symm, fun hu => ?_⟩
    rcases hg with hg | ⟨hall, htr, -⟩
    · exact hg
    · have hu' : p ∈ ((hashVec T.digest T.leafRoot (L [])).trace f).map Prod.fst := hu
      rw [htr] at hu'
      obtain ⟨e, he, rfl⟩ := List.mem_map.mp hu'
      exact absurd rfl (hall e he).2
  | succ h ih =>
    intro L hc
    have hkids := fun i => ih (fun pos => L (i :: pos)) (hc.1 i)
    have hg := hashVec_gateOn (f := f) hG' T.nodeRoot hd hdr
      (flat fun i => T.rootOn (gateOn f (fun s => G s ∧ s ≠ p) junk) h fun pos => L (i :: pos))
    by_cases hpoison : ∃ i, T.rootOn (gateOn f (fun s => G s ∧ s ≠ p) junk) h
        (fun pos => L (i :: pos)) = answerDigest junk T.digest
    · have hnodeJ : T.rootOn (gateOn f (fun s => G s ∧ s ≠ p) junk) (h + 1) L =
          answerDigest junk T.digest := by
        rcases hg with hg | ⟨hall, -, -⟩
        · exact hg
        · exfalso
          obtain ⟨i, hi⟩ := hpoison
          obtain ⟨B₁, htr, -, hB⟩ := hashVec_single
            (gateOn f (fun s => G s ∧ s ≠ p) junk) T.nodeRoot hd hdr hnode
            (flat fun i => T.rootOn (gateOn f (fun s => G s ∧ s ≠ p) junk) h
              fun pos => L (i :: pos))
          exact hslot B₁ _ (hall _ (by rw [htr]; exact List.mem_singleton_self _)).1 hB i hi
      exact ⟨Or.inl hnodeJ, fun _ => hnodeJ⟩
    · have hk : (fun i => T.rootOn (gateOn f (fun s => G s ∧ s ≠ p) junk) h
          fun pos => L (i :: pos)) = fun i => T.rootOn f h fun pos => L (i :: pos) :=
        funext fun i => ((hkids i).1.resolve_left fun hi => hpoison ⟨i, hi⟩)
      rw [hk] at hg
      have hroot : T.rootOn (gateOn f (fun s => G s ∧ s ≠ p) junk) (h + 1) L =
          (hashVec T.digest T.nodeRoot (flat fun i => T.rootOn f h fun pos => L (i :: pos))).run
            (gateOn f (fun s => G s ∧ s ≠ p) junk) := by
        show T.nodeOn (gateOn f (fun s => G s ∧ s ≠ p) junk) (fun i =>
          T.rootOn (gateOn f (fun s => G s ∧ s ≠ p) junk) h fun pos => L (i :: pos)) = _
        rw [hk]
        rfl
      rw [hroot]
      refine ⟨hg.imp_right fun h => h.2.2.symm, fun hu => ?_⟩
      rcases hu with ⟨i, hu⟩ | hu
      · exact absurd ((hkids i).2 hu) fun hi => hpoison ⟨i, hi⟩
      · rcases hg with hg | ⟨hall, htr, -⟩
        · exact hg
        · have hu' : p ∈ ((hashVec T.digest T.nodeRoot
              (flat fun i => T.rootOn f h fun pos => L (i :: pos))).trace f).map Prod.fst := hu
          rw [htr] at hu'
          obtain ⟨e, he, rfl⟩ := List.mem_map.mp hu'
          exact absurd rfl (hall e he).2

/-- **A computation of the roots of several trees makes at least as many calls as the trees make
distinct calls on `f`**, leaf calls and node calls alike. The calls of the roots on `f` are in
`G`, no state of `G` has the capacity of `junk`, no node call of `G` has the digest of `junk`
among its children, and no root on `f` is the digest of `junk`. -/
theorem card_le_of_computes_roots_on (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (hnode : T.arity * T.digest ≤ r) (hG : ∀ s, G s → s.2 ≠ junk.2)
    (hslot : ∀ (B₁ : Fin r → F) (kids : Fin T.arity → T.Digest), G (B₁, T.nodeRoot) →
      (List.ofFn B₁).take (T.arity * T.digest) = List.ofFn (flat kids) →
      ∀ i, kids i ≠ answerDigest junk T.digest)
    {ι : Type} (h : ℕ) (L : ι → List (Fin T.arity) → T.Leaf)
    (hclean : ∀ i, T.Clean f G h (L i))
    (hroot : ∀ i, T.rootOn f h (L i) ≠ answerDigest junk T.digest)
    (P : Finset (Block F r c)) (hP : ∀ p ∈ P, ∃ i, T.Used f p h (L i)) {n : ℕ}
    (hC : Computes n fun (O : Block F r c → Block F r c) i => T.rootOn O h (L i)) :
    P.card ≤ n := by
  classical
  refine hC.card_le_of_sensitive (gateOn f G junk) P fun p hp => ⟨junk, ?_⟩
  have hup : Function.update (gateOn f G junk) p junk =
      gateOn f (fun s => G s ∧ s ≠ p) junk := by
    funext s
    by_cases hs : s = p
    · rw [hs, Function.update_self, gateOn_of_not p fun h => h.2 rfl]
    · rw [Function.update_of_ne hs]
      by_cases hc : G s
      · rw [gateOn_of s hc, gateOn_of s ⟨hc, hs⟩]
      · rw [gateOn_of_not s hc, gateOn_of_not s fun h => hc h.1]
  obtain ⟨i, hu⟩ := hP p hp
  intro heq
  have hi := congrFun heq i
  rw [hup, rootOn_gateOn_clean h (L i) (hclean i),
    (rootOn_gateOn_changed hd hdr hnode hG hslot p h (L i) (hclean i)).2 hu] at hi
  exact hroot i hi.symm

end HashTree.SpongeTree

end ProtogaLattice.RoK
