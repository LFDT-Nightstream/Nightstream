import ProtogaLattice.Proofs.Transcript.HashTree.RootSensitive
import ProtogaLattice.Proofs.Transcript.Code.Extract

/-!
# A commitment's leaf calls and node calls, counted once for each content

`SpongeTree.card_le_of_computes_roots_on` (`Proofs.Transcript.HashTree.RootSensitive`) needs an
oracle on which the calls of the roots are distinct. This module builds one from the trees'
contents and reads the roots' calls on it.

* `Shape`, `Shape.of`, `Shape.subs`: the content of a tree, a leaf or a node over its
  children's contents, and the contents of the trees inside it. Two positions with one content
  make the same calls on every oracle, so the calls are counted by content.
* `SpongeTree.Item`, `SpongeTree.Live`: what an answer stands for, a content or a call of a
  leaf's hash before the last.
* `SpongeTree.codeOracle`, `SpongeTree.Coded`: **the coded oracle** answers the call of an item
  with the item's digest code in the rate at the item's capacity code, and `Coded` asks that
  the codes are injective on the live items and off the tree's capacities and the junk state.
* `SpongeTree.itemQuery_inj`: live items have different calls on it.
* `SpongeTree.rootOn_coded`: the root of a tree on it is the digest code of the tree's content.
* `SpongeTree.card_le_of_computes_roots_coded`: **a computation of the roots of several trees
  makes at least as many calls as there are states among the calls of their leaves' hashes and
  of their nodes on the coded oracle.**
-/

namespace ProtogaLattice.RoK

namespace Duplex

variable {F : Type} {r c : ℕ}

/-- A rate that starts with the digest `g` and is zero after it. -/
def rateOf [Zero F] {d : ℕ} (g : Fin d → F) : Fin r → F :=
  fun i => if h : i.val < d then g ⟨i, h⟩ else 0

theorem answerDigest_rateOf [Zero F] {d : ℕ} (hdr : d ≤ r) (g : Fin d → F) (cap : Fin c → F) :
    answerDigest ((rateOf g : Fin r → F), cap) d = g := by
  funext i
  have hi : i.val < r := lt_of_lt_of_le i.isLt hdr
  simp [answerDigest, List.getD_eq_getElem?_getD, hi, rateOf]

variable [AddMonoid F]

theorem exists_hashBlocks_cons (root : Fin c → F) (xs : List F) :
    ∃ b rest, hashBlocks (r := r) root xs = b :: rest :=
  match hl : hashBlocks (r := r) root xs with
  | [] => absurd hl (by simp [hashBlocks])
  | b :: rest => ⟨b, rest, rfl⟩

/-- The first block of a hash holds the first `r` elements of its input. -/
theorem take_headD (hr : 0 < r) (root : Fin c → F) (xs : List F) :
    xs.take r = (List.ofFn ((hashBlocks (r := r) root xs).headD 0)).take (min r xs.length) := by
  obtain ⟨b, rest, hB⟩ := exists_hashBlocks_cons (r := r) root xs
  have h := take_hashBlocks hr root xs
  rw [hB] at h ⊢
  conv_lhs => rw [← h]
  rw [List.headD_cons, List.flatMap_cons, List.take_take,
    List.take_append_of_le_length (by simp)]

end Duplex

namespace HashTree

/-- The content of a tree: a leaf, or a node over its children's contents. Two positions with
one content hash to one digest on every oracle. -/
inductive Shape (α : Type) (a : ℕ) : Type
  | leaf : α → Shape α a
  | node : (Fin a → Shape α a) → Shape α a

namespace Shape

variable {α : Type} {a : ℕ}

/-- The content of the tree of height `h` over the leaves `L`. -/
def of : ℕ → (List (Fin a) → α) → Shape α a
  | 0, L => .leaf (L [])
  | h + 1, L => .node fun i => of h fun pos => L (i :: pos)

/-- A tree's content and the contents of the trees inside it. -/
noncomputable def subs : Shape α a → Finset (Shape α a)
  | .leaf x => {.leaf x}
  | .node kids =>
    letI := Classical.decEq (Shape α a)
    insert (.node kids) (Finset.univ.biUnion fun i => (kids i).subs)

theorem mem_subs_self : ∀ τ : Shape α a, τ ∈ τ.subs
  | .leaf x => by simp [subs]
  | .node kids => by simp [subs]

theorem kid_mem_subs {kids : Fin a → Shape α a} (i : Fin a) :
    ∀ {τ : Shape α a}, .node kids ∈ τ.subs → kids i ∈ τ.subs
  | .leaf x, h => by simp [subs] at h
  | .node ks, h => by
    simp only [subs, Finset.mem_insert, Finset.mem_biUnion, Finset.mem_univ, true_and] at h ⊢
    rcases h with h | ⟨j, hj⟩
    · obtain rfl : kids = ks := by injection h
      exact Or.inr ⟨i, mem_subs_self _⟩
    · exact Or.inr ⟨j, kid_mem_subs i hj⟩

/-- The nodes and leaves of a tree of arity `a` and height `h`. -/
def nodeCount (a : ℕ) : ℕ → ℕ
  | 0 => 1
  | h + 1 => 1 + a * nodeCount a h

theorem card_subs_of : ∀ (h : ℕ) (L : List (Fin a) → α),
    ((of h L).subs).card ≤ nodeCount a h
  | 0, L => by simp [of, subs, nodeCount]
  | h + 1, L => by
    classical
    simp only [of, subs, nodeCount]
    refine (Finset.card_insert_le _ _).trans ?_
    have hb := Finset.card_biUnion_le (s := (Finset.univ : Finset (Fin a)))
      (t := fun i => (of h fun pos => L (i :: pos)).subs)
    have hs : ∑ i : Fin a, ((of h fun pos => L (i :: pos)).subs).card ≤ a * nodeCount a h :=
      (Finset.sum_le_sum fun i _ => card_subs_of h fun pos => L (i :: pos)).trans (by simp)
    omega

theorem leaf_mem_subs_of : ∀ (h : ℕ) (L : List (Fin a) → α) (x : α),
    .leaf x ∈ (of h L).subs → ∃ pos, x = L pos
  | 0, L, x, hx => by
    simp only [of, subs, Finset.mem_singleton] at hx
    exact ⟨[], by injection hx⟩
  | h + 1, L, x, hx => by
    simp only [of, subs, Finset.mem_insert, Finset.mem_biUnion, Finset.mem_univ, true_and,
      reduceCtorEq, false_or] at hx
    obtain ⟨i, hi⟩ := hx
    obtain ⟨pos, hpos⟩ := leaf_mem_subs_of h _ x hi
    exact ⟨i :: pos, hpos⟩

theorem of_height (ha : 0 < a) : ∀ (h h' : ℕ) (L L' : List (Fin a) → α),
    of h L = of h' L' → h = h'
  | 0, 0, _, _, _ => rfl
  | 0, h' + 1, _, _, e => by simp [of] at e
  | h + 1, 0, _, _, e => by simp [of] at e
  | h + 1, h' + 1, L, L', e => by
    have hk : (fun i => of h fun pos => L (i :: pos)) = fun i => of h' fun pos => L' (i :: pos) := by
      injection e
    rw [of_height ha h h' _ _ (congrFun hk ⟨0, ha⟩)]

theorem of_leftmost (ha : 0 < a) : ∀ (h : ℕ) (L L' : List (Fin a) → α), of h L = of h L' →
    L (List.replicate h ⟨0, ha⟩) = L' (List.replicate h ⟨0, ha⟩)
  | 0, _, _, e => by injection e
  | h + 1, L, L', e => by
    have hk : (fun i => of h fun pos => L (i :: pos)) = fun i => of h fun pos => L' (i :: pos) := by
      injection e
    exact of_leftmost ha h _ _ (congrFun hk ⟨0, ha⟩)

end Shape

namespace SpongeTree

open Duplex OracleComp

variable {F : Type} [AddMonoid F] {c : ℕ} (T : SpongeTree F c) (r : ℕ)

/-- What an answer of the coded oracle stands for: a tree's content, whose digest it holds, or
a call of a leaf's hash before the last, whose capacity it holds. -/
abbrev Item : Type :=
  Shape T.Leaf T.arity ⊕ (T.Leaf × ℕ)

/-- The blocks of a leaf's hash. -/
def leafBlocks (x : T.Leaf) : List (Fin r → F) :=
  hashBlocks T.leafRoot (List.ofFn x)

/-- The items that the trees of `Sub` use: their contents, and for each of their leaves every
call of its hash before the last. -/
def Live (Sub : Shape T.Leaf T.arity → Prop) : T.Item → Prop
  | .inl τ => Sub τ
  | .inr (x, t) => Sub (.leaf x) ∧ t + 1 < (T.leafBlocks r x).length

variable (γ : T.Item → Fin c → F) (δ : T.Item → T.Digest)

/-- The answer that stands for an item: its digest code in the rate at its capacity code. -/
def ans (it : T.Item) : Block F r c :=
  (rateOf (δ it), γ it)

/-- The calls of a leaf's hash on the coded oracle. -/
def leafQueries (x : T.Leaf) : List (Block F r c) :=
  chain (fun t => T.ans r γ δ (.inr (x, t))) (0, T.leafRoot) 0 (T.leafBlocks r x)

/-- The call of a node's hash over the children `kids`. -/
def nodeQuery (kids : Fin T.arity → T.Digest) : Block F r c :=
  (0 + (hashBlocks T.nodeRoot (List.ofFn (flat kids))).headD 0, T.nodeRoot)

/-- The call that the coded oracle answers with an item's answer: for a leaf's content the last
call of the leaf's hash, for a node's content the node's call over its children's digest codes,
and for an earlier call of a leaf's hash that call. -/
def itemQuery : T.Item → Block F r c
  | .inl (.leaf x) => (T.leafQueries r γ δ x).getD ((T.leafBlocks r x).length - 1) (0, T.leafRoot)
  | .inl (.node kids) => T.nodeQuery r fun i => δ (.inl (kids i))
  | .inr (x, t) => (T.leafQueries r γ δ x).getD t (0, T.leafRoot)

open Classical in
/-- **The coded oracle**: a call of a live item is answered with the item's answer, and every
other state with `junk`. -/
noncomputable def codeOracle (Sub : Shape T.Leaf T.arity → Prop) (junk : Block F r c) :
    Block F r c → Block F r c :=
  fun s => if h : ∃ it, T.Live r Sub it ∧ T.itemQuery r γ δ it = s then
    T.ans r γ δ (Classical.choose h) else junk

/-- What the lower bound asks of the codes: the tree's sizes, capacity codes and digest codes
that are injective on the live items and avoid the two capacities of the tree and the capacity
and digest of `junk`, leaves that differ in their first `r` elements, and `Sub` closed under
children. -/
structure Coded (Sub : Shape T.Leaf T.arity → Prop) (junk : Block F r c) : Prop where
  digest_pos : 0 < T.digest
  digest_le : T.digest ≤ r
  node_le : T.arity * T.digest ≤ r
  roots : T.leafRoot ≠ T.nodeRoot
  cap_inj : ∀ it it', T.Live r Sub it → T.Live r Sub it' → γ it = γ it' → it = it'
  dig_inj : ∀ it it', T.Live r Sub it → T.Live r Sub it' → δ it = δ it' → it = it'
  cap_leaf : ∀ it, T.Live r Sub it → γ it ≠ T.leafRoot
  cap_node : ∀ it, T.Live r Sub it → γ it ≠ T.nodeRoot
  cap_junk : ∀ it, T.Live r Sub it → γ it ≠ junk.2
  dig_junk : ∀ it, T.Live r Sub it → δ it ≠ answerDigest junk T.digest
  junk_leaf : junk.2 ≠ T.leafRoot
  junk_node : junk.2 ≠ T.nodeRoot
  first : ∀ x y, Sub (.leaf x) → Sub (.leaf y) →
    (List.ofFn x).take r = (List.ofFn y).take r → x = y
  kid : ∀ kids i, Sub (.node kids) → Sub (kids i)

variable {T r γ δ} {Sub : Shape T.Leaf T.arity → Prop} {junk : Block F r c}

theorem leafQueries_length (x : T.Leaf) :
    (T.leafQueries r γ δ x).length = (T.leafBlocks r x).length :=
  length_chain _ _ _ _

theorem leafBlocks_pos (x : T.Leaf) : 0 < (T.leafBlocks r x).length := by
  obtain ⟨b, rest, hB⟩ := exists_hashBlocks_cons (r := r) T.leafRoot (List.ofFn x)
  rw [leafBlocks, hB]
  simp

theorem leafQueries_zero (x : T.Leaf) :
    (T.leafQueries r γ δ x)[0]? =
      some (0 + (T.leafBlocks r x).headD 0, T.leafRoot) := by
  obtain ⟨b, rest, hB⟩ := exists_hashBlocks_cons (r := r) T.leafRoot (List.ofFn x)
  rw [leafQueries, leafBlocks, hB]
  rfl

theorem leafQueries_succ_cap {x : T.Leaf} {j : ℕ} {q : Block F r c}
    (h : (T.leafQueries r γ δ x)[j + 1]? = some q) : q.2 = γ (.inr (x, j)) := by
  have := chain_cap_succ _ _ _ _ _ _ h
  rwa [Nat.zero_add] at this

theorem leafQueries_getD {x : T.Leaf} {j : ℕ} (hj : j < (T.leafBlocks r x).length) :
    (T.leafQueries r γ δ x)[j]? = some ((T.leafQueries r γ δ x).getD j (0, T.leafRoot)) := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [leafQueries_length]; exact hj)]
  rfl

/-- A call of a leaf's hash has the leaf capacity or the capacity code of a live item. -/
theorem leafQueries_cap {x : T.Leaf} (hx : Sub (.leaf x)) {j : ℕ} {q : Block F r c}
    (hj : j < (T.leafBlocks r x).length) (h : (T.leafQueries r γ δ x)[j]? = some q) :
    q.2 = T.leafRoot ∨ ∃ it, T.Live r Sub it ∧ q.2 = γ it := by
  cases j with
  | zero =>
    rw [leafQueries_zero] at h
    exact Or.inl (by rw [← Option.some.inj h])
  | succ s => exact Or.inr ⟨.inr (x, s), ⟨hx, hj⟩, leafQueries_succ_cap h⟩

variable (C : T.Coded r γ δ Sub junk)

include C

/-- **Two leaves' hashes share no call**: a state that is call `j` of one leaf and call `j'` of
another is the same call of the same leaf. -/
theorem leafQueries_inj {x y : T.Leaf} (hx : Sub (.leaf x)) (hy : Sub (.leaf y)) {j j' : ℕ}
    {q : Block F r c} (hj : j < (T.leafBlocks r x).length)
    (hj' : j' < (T.leafBlocks r y).length) (h : (T.leafQueries r γ δ x)[j]? = some q)
    (h' : (T.leafQueries r γ δ y)[j']? = some q) : x = y ∧ j = j' := by
  have hr : 0 < r := lt_of_lt_of_le C.digest_pos C.digest_le
  cases j with
  | zero =>
    cases j' with
    | zero =>
      rw [leafQueries_zero] at h h'
      have hq := (Option.some.inj h).trans (Option.some.inj h').symm
      have hb : (T.leafBlocks r x).headD 0 = (T.leafBlocks r y).headD 0 := by
        simpa using congrArg Prod.fst hq
      refine ⟨C.first x y hx hy ?_, rfl⟩
      rw [take_headD hr T.leafRoot (List.ofFn x), take_headD hr T.leafRoot (List.ofFn y)]
      simp only [List.length_ofFn]
      exact congrArg (fun b => (List.ofFn b).take (min r T.width)) hb
    | succ s' =>
      rw [leafQueries_zero] at h
      have h1 : q.2 = T.leafRoot := by rw [← Option.some.inj h]
      exact absurd ((leafQueries_succ_cap h').symm.trans h1) (C.cap_leaf (.inr (y, s')) ⟨hy, hj'⟩)
  | succ s =>
    cases j' with
    | zero =>
      rw [leafQueries_zero] at h'
      have h1 : q.2 = T.leafRoot := by rw [← Option.some.inj h']
      exact absurd ((leafQueries_succ_cap h).symm.trans h1) (C.cap_leaf (.inr (x, s)) ⟨hx, hj⟩)
    | succ s' =>
      have e := C.cap_inj (.inr (x, s)) (.inr (y, s')) ⟨hx, hj⟩ ⟨hy, hj'⟩
        ((leafQueries_succ_cap h).symm.trans (leafQueries_succ_cap h'))
      have e' : (x, s) = (y, s') := Sum.inr.inj e
      exact ⟨congrArg Prod.fst e', congrArg (· + 1) (congrArg Prod.snd e')⟩

/-- A node's call is no call of a leaf's hash. -/
theorem nodeQuery_ne_leaf {x : T.Leaf} (hx : Sub (.leaf x)) {j : ℕ}
    (hj : j < (T.leafBlocks r x).length) (kids : Fin T.arity → T.Digest) :
    (T.leafQueries r γ δ x)[j]? ≠ some (T.nodeQuery r kids) := fun h => by
  rcases leafQueries_cap hx hj h with h1 | ⟨it, hit, h1⟩
  · exact C.roots h1.symm
  · exact C.cap_node it hit h1.symm

/-- Two nodes with one call have the same children. -/
theorem nodeQuery_inj {kids kids' : Fin T.arity → T.Digest}
    (h : T.nodeQuery r kids = T.nodeQuery r kids') : kids = kids' := by
  have hr : 0 < r := lt_of_lt_of_le C.digest_pos C.digest_le
  have hb : (hashBlocks (r := r) T.nodeRoot (List.ofFn (flat kids))).headD 0 =
      (hashBlocks T.nodeRoot (List.ofFn (flat kids'))).headD 0 := by
    simpa [nodeQuery] using congrArg Prod.fst h
  have ht := take_headD hr T.nodeRoot (List.ofFn (flat kids))
  have ht' := take_headD hr T.nodeRoot (List.ofFn (flat kids'))
  rw [List.length_ofFn, List.take_of_length_le (by simpa using C.node_le)] at ht ht'
  have hflat : flat kids = flat kids' := List.ofFn_injective (by rw [ht, ht', hb])
  rw [← unflat_flat kids, hflat, unflat_flat]

/-- **Live items have different calls.** -/
theorem itemQuery_inj : ∀ it it' : T.Item, T.Live r Sub it → T.Live r Sub it' →
    T.itemQuery r γ δ it = T.itemQuery r γ δ it' → it = it'
  | .inl (.leaf x), .inl (.leaf y), hx, hy, e => by
    have hx' : (T.leafBlocks r x).length - 1 < (T.leafBlocks r x).length :=
      Nat.sub_lt (leafBlocks_pos x) Nat.one_pos
    have hy' : (T.leafBlocks r y).length - 1 < (T.leafBlocks r y).length :=
      Nat.sub_lt (leafBlocks_pos y) Nat.one_pos
    have := (leafQueries_inj C hx hy hx' hy' (leafQueries_getD hx')
      ((leafQueries_getD hy').trans (congrArg some e.symm))).1
    rw [this]
  | .inl (.leaf x), .inr (y, t), hx, hy, e => by
    have hx' : (T.leafBlocks r x).length - 1 < (T.leafBlocks r x).length :=
      Nat.sub_lt (leafBlocks_pos x) Nat.one_pos
    have hy' : t < (T.leafBlocks r y).length := by have := hy.2; omega
    obtain ⟨rfl, ht⟩ := leafQueries_inj C hx hy.1 hx' hy' (leafQueries_getD hx')
      ((leafQueries_getD hy').trans (congrArg some e.symm))
    have := hy.2
    omega
  | .inr (y, t), .inl (.leaf x), hy, hx, e => by
    have hx' : (T.leafBlocks r x).length - 1 < (T.leafBlocks r x).length :=
      Nat.sub_lt (leafBlocks_pos x) Nat.one_pos
    have hy' : t < (T.leafBlocks r y).length := by have := hy.2; omega
    obtain ⟨rfl, ht⟩ := leafQueries_inj C hx hy.1 hx' hy' (leafQueries_getD hx')
      ((leafQueries_getD hy').trans (congrArg some e))
    have := hy.2
    omega
  | .inr (x, t), .inr (y, t'), hx, hy, e => by
    have hx' : t < (T.leafBlocks r x).length := by have := hx.2; omega
    have hy' : t' < (T.leafBlocks r y).length := by have := hy.2; omega
    obtain ⟨rfl, rfl⟩ := leafQueries_inj C hx.1 hy.1 hx' hy' (leafQueries_getD hx')
      ((leafQueries_getD hy').trans (congrArg some e.symm))
    rfl
  | .inl (.node kids), .inl (.node kids'), hk, hk', e => by
    have hd := nodeQuery_inj C e
    have : kids = kids' := funext fun i =>
      Sum.inl.inj (C.dig_inj _ _ (C.kid kids i hk) (C.kid kids' i hk') (congrFun hd i))
    rw [this]
  | .inl (.node kids), .inl (.leaf x), _, hx, e => by
    have hx' : (T.leafBlocks r x).length - 1 < (T.leafBlocks r x).length :=
      Nat.sub_lt (leafBlocks_pos x) Nat.one_pos
    exact absurd ((leafQueries_getD hx').trans (congrArg some e.symm))
      (nodeQuery_ne_leaf C hx hx' _)
  | .inl (.leaf x), .inl (.node kids), hx, _, e => by
    have hx' : (T.leafBlocks r x).length - 1 < (T.leafBlocks r x).length :=
      Nat.sub_lt (leafBlocks_pos x) Nat.one_pos
    exact absurd ((leafQueries_getD hx').trans (congrArg some e))
      (nodeQuery_ne_leaf C hx hx' _)
  | .inl (.node kids), .inr (x, t), _, hx, e => by
    have hx' : t < (T.leafBlocks r x).length := by have := hx.2; omega
    exact absurd ((leafQueries_getD hx').trans (congrArg some e.symm))
      (nodeQuery_ne_leaf C hx.1 hx' _)
  | .inr (x, t), .inl (.node kids), hx, _, e => by
    have hx' : t < (T.leafBlocks r x).length := by have := hx.2; omega
    exact absurd ((leafQueries_getD hx').trans (congrArg some e))
      (nodeQuery_ne_leaf C hx.1 hx' _)

/-- The coded oracle answers a live item's call with the item's answer. -/
theorem codeOracle_item {it : T.Item} (hit : T.Live r Sub it) :
    T.codeOracle r γ δ Sub junk (T.itemQuery r γ δ it) = T.ans r γ δ it := by
  have hex : ∃ it', T.Live r Sub it' ∧ T.itemQuery r γ δ it' = T.itemQuery r γ δ it :=
    ⟨it, hit, rfl⟩
  unfold codeOracle
  split
  · next h =>
    have hs := Classical.choose_spec h
    rw [itemQuery_inj C _ _ hs.1 hit hs.2]
  · next h => exact absurd hex h

/-- **A leaf's hash on the coded oracle** makes the calls `leafQueries` and returns the digest
code of the leaf's content. -/
theorem leafHash_coded {x : T.Leaf} (hx : Sub (.leaf x)) :
    ((T.leafHash x).trace (T.codeOracle r γ δ Sub junk)).map Prod.fst =
        T.leafQueries r γ δ x ∧
      (T.leafHash x).run (T.codeOracle r γ δ Sub junk) = δ (.inl (.leaf x)) := by
  obtain ⟨tr₁, q, htr, hrun, hf, -⟩ := hashVec_follows (T.codeOracle r γ δ Sub junk)
    T.leafRoot C.digest_pos C.digest_le x
  have hch : tr₁.map Prod.fst ++ [q] = T.leafQueries r γ δ x :=
    follows_chain (Ans := fun t => T.ans r γ δ (.inr (x, t))) (T.leafBlocks r x)
      (0, T.leafRoot) 0 tr₁ q hf fun j q' hj hlt => by
        have hj' : j < (T.leafBlocks r x).length := by omega
        have hq' : q' = T.itemQuery r γ δ (.inr (x, j)) :=
          Option.some.inj (hj.symm.trans (leafQueries_getD hj'))
        rw [hq', codeOracle_item C (it := .inr (x, j)) ⟨hx, hlt⟩, Nat.zero_add]
  have hlen : tr₁.length + 1 = (T.leafBlocks r x).length := by
    have := congrArg List.length hch
    simpa [leafQueries_length] using this
  have hq : q = T.itemQuery r γ δ (.inl (.leaf x)) := by
    show q = (T.leafQueries r γ δ x).getD ((T.leafBlocks r x).length - 1) (0, T.leafRoot)
    rw [← hch, ← hlen]
    simp [List.getD_eq_getElem?_getD]
  refine ⟨?_, ?_⟩
  · show ((hashVec T.digest T.leafRoot x).trace _).map Prod.fst = _
    rw [htr, List.map_append]
    exact hch
  · show (hashVec T.digest T.leafRoot x).run _ = _
    rw [hrun, hq, codeOracle_item C (it := .inl (.leaf x)) hx]
    exact answerDigest_rateOf C.digest_le _ _

/-- **A node's hash on the coded oracle**, over the digest codes of its children's contents,
makes one call and returns the digest code of the node's content. -/
theorem nodeHash_coded {kids : Fin T.arity → Shape T.Leaf T.arity} (hk : Sub (.node kids)) :
    ((T.nodeHash fun i => δ (.inl (kids i))).trace (T.codeOracle r γ δ Sub junk)).map
        Prod.fst = [T.itemQuery r γ δ (.inl (.node kids))] ∧
      (T.nodeHash fun i => δ (.inl (kids i))).run (T.codeOracle r γ δ Sub junk) =
        δ (.inl (.node kids)) := by
  obtain ⟨tr₁, q, htr, hrun, hf, hone⟩ := hashVec_follows (T.codeOracle r γ δ Sub junk)
    T.nodeRoot C.digest_pos C.digest_le (flat fun i => δ (.inl (kids i)))
  obtain rfl := hone C.node_le
  have hq : q = T.itemQuery r γ δ (.inl (.node kids)) := by
    show q = (0 + (hashBlocks T.nodeRoot
      (List.ofFn (flat fun i => δ (.inl (kids i))))).headD 0, T.nodeRoot)
    revert hf
    generalize hashBlocks T.nodeRoot (List.ofFn (flat fun i => δ (.inl (kids i)))) = B
    intro hf
    match B, hf with
    | [], hf => exact hf.elim
    | [b], hf => exact hf
    | _ :: _ :: _, hf => exact hf.elim
  refine ⟨?_, ?_⟩
  · show ((hashVec T.digest T.nodeRoot _).trace _).map Prod.fst = _
    rw [htr, hq]
    rfl
  · show (hashVec T.digest T.nodeRoot _).run _ = _
    rw [hrun, hq, codeOracle_item C (it := .inl (.node kids)) hk]
    exact answerDigest_rateOf C.digest_le _ _

/-- **The root of a tree on the coded oracle is the digest code of the tree's content.** -/
theorem rootOn_coded : ∀ (h : ℕ) (L : List (Fin T.arity) → T.Leaf), Sub (Shape.of h L) →
    T.rootOn (T.codeOracle r γ δ Sub junk) h L = δ (.inl (Shape.of h L))
  | 0, _, hs => (leafHash_coded C hs).2
  | h + 1, L, hs => by
    have hk : (fun i => T.rootOn (T.codeOracle r γ δ Sub junk) h fun pos => L (i :: pos)) =
        fun i => δ (.inl (Shape.of h fun pos => L (i :: pos))) :=
      funext fun i => rootOn_coded h _ (C.kid _ i hs)
    show T.nodeOn _ (fun i => T.rootOn (T.codeOracle r γ δ Sub junk) h fun pos => L (i :: pos)) = _
    rw [hk]
    exact (nodeHash_coded C hs).2

omit C in
/-- A state is the call of a live item. -/
def Called (T : SpongeTree F c) (r : ℕ) (γ : T.Item → Fin c → F) (δ : T.Item → T.Digest)
    (Sub : Shape T.Leaf T.arity → Prop) (s : Block F r c) : Prop :=
  ∃ it, T.Live r Sub it ∧ T.itemQuery r γ δ it = s

omit C in
theorem leafQueries_called {x : T.Leaf} (hx : Sub (.leaf x)) (q : Block F r c)
    (hq : q ∈ T.leafQueries r γ δ x) : T.Called r γ δ Sub q := by
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hq
  have hj' : j < (T.leafBlocks r x).length := by rwa [leafQueries_length] at hj
  by_cases hlt : j + 1 < (T.leafBlocks r x).length
  · exact ⟨.inr (x, j), ⟨hx, hlt⟩, List.getD_eq_getElem _ _ hj⟩
  · refine ⟨.inl (.leaf x), hx, ?_⟩
    show (T.leafQueries r γ δ x).getD ((T.leafBlocks r x).length - 1) (0, T.leafRoot) = _
    rw [show (T.leafBlocks r x).length - 1 = j by omega]
    exact List.getD_eq_getElem _ _ hj

/-- Every call of a tree on the coded oracle is the call of a live item. -/
theorem clean_coded : ∀ (h : ℕ) (L : List (Fin T.arity) → T.Leaf), Sub (Shape.of h L) →
    T.Clean (T.codeOracle r γ δ Sub junk) (T.Called r γ δ Sub) h L
  | 0, _, hs => fun e he => leafQueries_called hs _ (by
      rw [← (leafHash_coded C hs).1]
      exact List.mem_map_of_mem he)
  | h + 1, L, hs => by
    have hk : (fun i => T.rootOn (T.codeOracle r γ δ Sub junk) h fun pos => L (i :: pos)) =
        fun i => δ (.inl (Shape.of h fun pos => L (i :: pos))) :=
      funext fun i => rootOn_coded C h _ (C.kid _ i hs)
    refine ⟨fun i => clean_coded h _ (C.kid _ i hs), fun e he => ?_⟩
    rw [hk] at he
    have he' : e.1 ∈ [T.itemQuery r γ δ
        (.inl (.node fun i => Shape.of h fun pos => L (i :: pos)))] := by
      rw [← (nodeHash_coded C hs).1]
      exact List.mem_map_of_mem he
    exact ⟨.inl (Shape.of (h + 1) L), hs, (List.mem_singleton.mp he').symm⟩

/-- No call of a live item has the capacity of `junk`. -/
theorem called_cap (s : Block F r c) (hs : T.Called r γ δ Sub s) : s.2 ≠ junk.2 := by
  obtain ⟨it, hit, rfl⟩ := hs
  have leafy : ∀ (x : T.Leaf) (j : ℕ), Sub (.leaf x) → j < (T.leafBlocks r x).length →
      ((T.leafQueries r γ δ x).getD j (0, T.leafRoot)).2 ≠ junk.2 := fun x j hx hj => by
    rcases leafQueries_cap hx hj (leafQueries_getD hj) with h1 | ⟨it', hit', h1⟩
    · rw [h1]
      exact C.junk_leaf.symm
    · rw [h1]
      exact C.cap_junk it' hit'
  match it, hit with
  | .inl (.leaf x), hx => exact leafy x _ hx (Nat.sub_lt (leafBlocks_pos x) Nat.one_pos)
  | .inl (.node kids), _ => exact C.junk_node.symm
  | .inr (x, t), hx => exact leafy x t hx.1 (by have := hx.2; omega)

/-- No node call of a live item has the digest of `junk` among its children. -/
theorem called_slot (B₁ : Fin r → F) (kids : Fin T.arity → T.Digest)
    (hs : T.Called r γ δ Sub (B₁, T.nodeRoot))
    (hB : (List.ofFn B₁).take (T.arity * T.digest) = List.ofFn (flat kids)) (i : Fin T.arity) :
    kids i ≠ answerDigest junk T.digest := by
  have hr : 0 < r := lt_of_lt_of_le C.digest_pos C.digest_le
  obtain ⟨it, hit, e⟩ := hs
  have leafy : ∀ (x : T.Leaf) (j : ℕ), Sub (.leaf x) → j < (T.leafBlocks r x).length →
      (T.leafQueries r γ δ x).getD j (0, T.leafRoot) ≠ (B₁, T.nodeRoot) := fun x j hx hj he => by
    rcases leafQueries_cap hx hj (leafQueries_getD hj) with h1 | ⟨it', hit', h1⟩
    · rw [he] at h1
      exact C.roots h1.symm
    · rw [he] at h1
      exact C.cap_node it' hit' h1.symm
  match it, hit, e with
  | .inl (.leaf x), hx, e => exact absurd e (leafy x _ hx (Nat.sub_lt (leafBlocks_pos x) Nat.one_pos))
  | .inr (x, t), hx, e => exact absurd e (leafy x t hx.1 (by have := hx.2; omega))
  | .inl (.node ks), hk, e =>
    have hb : (hashBlocks (r := r) T.nodeRoot
        (List.ofFn (flat fun i => δ (.inl (ks i))))).headD 0 = B₁ := by
      simpa [itemQuery, nodeQuery] using congrArg Prod.fst e
    have ht := take_headD hr T.nodeRoot (List.ofFn (flat fun i => δ (.inl (ks i))))
    rw [List.length_ofFn, List.take_of_length_le (by simpa using C.node_le), hb,
      Nat.min_eq_right C.node_le, hB] at ht
    have hflat := List.ofFn_injective ht
    have hk' : (fun i => δ (.inl (ks i))) = kids := by
      rw [← unflat_flat kids, ← hflat, unflat_flat]
    rw [← hk']
    exact C.dig_junk _ (C.kid ks i hk)

/-- A call of the hash of a leaf of the tree is a call of the tree. -/
theorem used_leaf : ∀ (h : ℕ) (L : List (Fin T.arity) → T.Leaf) (pos : List (Fin T.arity)),
    pos.length = h → Sub (Shape.of h L) → ∀ q ∈ T.leafQueries r γ δ (L pos),
      T.Used (T.codeOracle r γ δ Sub junk) q h L
  | 0, L, [], _, hs, q, hq => by
    show q ∈ ((T.leafHash (L [])).trace _).map Prod.fst
    rw [(leafHash_coded C hs).1]
    exact hq
  | 0, _, _ :: _, hl, _, _, _ => by simp at hl
  | _ + 1, _, [], hl, _, _, _ => by simp at hl
  | h + 1, L, i :: pos, hl, hs, q, hq =>
    Or.inl ⟨i, used_leaf h (fun p => L (i :: p)) pos (by simpa using hl) (C.kid _ i hs) q hq⟩

/-- The call of a node of the tree, at the position `pre`, is a call of the tree. -/
theorem used_node : ∀ (h : ℕ) (L : List (Fin T.arity) → T.Leaf) (pre : List (Fin T.arity))
    (l : ℕ), pre.length + (l + 1) = h → Sub (Shape.of h L) →
      T.Used (T.codeOracle r γ δ Sub junk)
        (T.itemQuery r γ δ (.inl (Shape.of (l + 1) fun pos => L (pre ++ pos)))) h L
  | 0, _, _, _, hl, _ => by omega
  | h + 1, L, [], l, hl, hs => by
    obtain rfl : l = h := by simpa using hl
    have hk : (fun i => T.rootOn (T.codeOracle r γ δ Sub junk) l fun pos => L (i :: pos)) =
        fun i => δ (.inl (Shape.of l fun pos => L (i :: pos))) :=
      funext fun i => rootOn_coded C l _ (C.kid _ i hs)
    refine Or.inr ?_
    show _ ∈ ((T.nodeHash fun i =>
      T.rootOn (T.codeOracle r γ δ Sub junk) l fun pos => L (i :: pos)).trace _).map Prod.fst
    rw [hk, (nodeHash_coded C hs).1]
    exact List.mem_singleton.mpr rfl
  | h + 1, L, i :: pre, l, hl, hs =>
    Or.inl ⟨i, used_node h (fun p => L (i :: p)) pre l
      (by simp only [List.length_cons] at hl; omega) (C.kid _ i hs)⟩

/-- **A computation of the roots of several trees makes at least as many calls as there are
states among the calls of their leaves' hashes and the calls of their nodes on the coded
oracle.** -/
theorem card_le_of_computes_roots_coded {ι : Type} (h : ℕ)
    (L : ι → List (Fin T.arity) → T.Leaf) (hsub : ∀ i, Sub (Shape.of h (L i)))
    (P : Finset (Block F r c))
    (hP : ∀ p ∈ P, (∃ i pos, pos.length = h ∧ p ∈ T.leafQueries r γ δ (L i pos)) ∨
      ∃ i pre l, pre.length + (l + 1) = h ∧
        p = T.itemQuery r γ δ (.inl (Shape.of (l + 1) fun pos => L i (pre ++ pos))))
    {n : ℕ} (hC : Computes n fun (O : Block F r c → Block F r c) i => T.rootOn O h (L i)) :
    P.card ≤ n :=
  card_le_of_computes_roots_on C.digest_pos C.digest_le C.node_le (called_cap C)
    (called_slot C) h L (fun i => clean_coded C h _ (hsub i))
    (fun i => by
      rw [rootOn_coded C h _ (hsub i)]
      exact C.dig_junk _ (hsub i)) P
    (fun p hp => by
      rcases hP p hp with ⟨i, pos, hl, hq⟩ | ⟨i, pre, l, hl, rfl⟩
      · exact ⟨i, used_leaf C h _ pos hl (hsub i) p hq⟩
      · exact ⟨i, used_node C h _ pre l hl (hsub i)⟩) hC

end SpongeTree

end HashTree

end ProtogaLattice.RoK
