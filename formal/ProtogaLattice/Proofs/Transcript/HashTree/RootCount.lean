import ProtogaLattice.Proofs.Transcript.HashTree.RootDistinct

/-!
# A commitment's leaf calls and node calls, counted

`SpongeTree.le_of_computes_commits` (`Proofs.Transcript.HashTree.RootLower`) counts one call a
row. This module counts every call of a row's hash and one call for every node above a row.

* `exists_code`: a finite set is coded injectively into a type with room, off a forbidden set.
* `SpongeTree.exists_coded`: the codes of `SpongeTree.Coded` exist for a finite set of tree
  contents when the capacity and the digest have more values than the set has items.
* `SpongeTree.le_of_computes_commits_all`: **a computation of the commitments to `k` words of
  `n` rows makes at least `k (n ⌈width / r⌉ + Σ_{l < h} ⌈n / arity^(l+1)⌉)` calls** when the
  rows of all the words differ in their first `r` elements and from the zero row there.
-/

namespace ProtogaLattice.RoK

theorem exists_code {α β : Type} [Fintype β] (s : Finset α) (B : Finset β) (b₀ : β)
    (h : s.card + B.card ≤ Fintype.card β) :
    ∃ f : α → β, (∀ x ∈ s, ∀ y ∈ s, f x = f y → x = y) ∧ ∀ x ∈ s, f x ∉ B := by
  classical
  have hc : Fintype.card ↥s ≤ Fintype.card ↥(Bᶜ) := by
    rw [Fintype.card_coe, Fintype.card_coe, Finset.card_compl]
    omega
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le hc
  refine ⟨fun x => if hx : x ∈ s then (e ⟨x, hx⟩).1 else b₀, fun x hx y hy hxy => ?_,
    fun x hx => ?_⟩
  · simp only [hx, hy, ↓reduceDIte] at hxy
    exact congrArg Subtype.val (e.injective (Subtype.ext hxy))
  · simp only [hx, ↓reduceDIte]
    exact Finset.mem_compl.mp (e ⟨x, hx⟩).2

namespace Duplex

variable {F : Type} [Add F] {r c : ℕ}

theorem Follows.length_eq {O : Block F r c → Block F r c} :
    ∀ (ds : List (Fin r → F)) (base : Block F r c) (tr : List (Block F r c × Block F r c))
      (s : Block F r c), Follows O base ds tr s → ds.length = tr.length + 1
  | [], _, [], _, hf => hf.elim
  | [], _, (_, _) :: _, _, hf => hf.elim
  | [_], _, [], _, _ => rfl
  | _ :: _ :: _, _, [], _, hf => hf.elim
  | _ :: ds, _, (_, o) :: tr, s, hf => by
    have := Follows.length_eq ds o tr s hf.2.2
    simp [this]

end Duplex

namespace HashTree

theorem index_append {a : ℕ} : ∀ p q : List (Fin a),
    index (p ++ q) = index p * a ^ q.length + index q
  | [], q => by simp [index]
  | i :: p, q => by
    rw [List.cons_append, index_cons, index_cons, index_append p q, List.length_append, pow_add]
    ring

theorem index_replicate_zero {a : ℕ} (ha : 0 < a) :
    ∀ s : ℕ, index (List.replicate s (⟨0, ha⟩ : Fin a)) = 0
  | 0 => rfl
  | s + 1 => by
    rw [List.replicate_succ, index_cons, index_replicate_zero ha s]
    simp

namespace Shape

variable {α : Type} {a : ℕ}

/-- The content of the tree below a position is among the contents of the tree. -/
theorem of_mem_subs : ∀ (pre : List (Fin a)) (h m : ℕ) (L : List (Fin a) → α),
    pre.length + m = h → of m (fun pos => L (pre ++ pos)) ∈ (of h L).subs
  | [], h, m, L, e => by
    obtain rfl : m = h := by simpa using e
    exact mem_subs_self _
  | _ :: _, 0, _, _, e => by simp at e
  | i :: pre, h + 1, m, L, e => by
    simp only [of, subs, Finset.mem_insert, Finset.mem_biUnion, Finset.mem_univ, true_and]
    exact Or.inr ⟨i, of_mem_subs pre h m (fun pos => L (i :: pos))
      (by simp only [List.length_cons] at e; omega)⟩

end Shape

namespace SpongeTree

open Duplex OracleComp

variable {F : Type} [AddMonoid F] {c : ℕ} (T : SpongeTree F c) (r : ℕ)

theorem leafBlocks_length_le (hd : 0 < T.digest) (hdr : T.digest ≤ r) (x : T.Leaf) :
    (T.leafBlocks r x).length ≤ hashCalls r T.width T.digest := by
  obtain ⟨tr₁, q, htr, -, hf, -⟩ :=
    hashVec_follows (id : Block F r c → Block F r c) T.leafRoot hd hdr x
  have hl := Follows.length_eq _ _ _ _ hf
  have hb := length_trace_le (queryBound_hashVec (r := r) T.digest T.leafRoot x) id
  rw [htr, List.length_append, List.length_singleton] at hb
  unfold leafBlocks
  omega

theorem le_leafBlocks_length (hr : 0 < r) (x : T.Leaf) :
    (T.width + r - 1) / r ≤ (T.leafBlocks r x).length := by
  have h := congrArg List.length (take_hashBlocks hr T.leafRoot (List.ofFn x))
  have hlen : ((hashBlocks (r := r) T.leafRoot (List.ofFn x)).flatMap List.ofFn).length =
      (T.leafBlocks r x).length * r := by
    simp [leafBlocks, List.length_flatMap]
  rw [List.length_take, hlen, List.length_ofFn] at h
  refine Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul hr).mpr ?_)
  rw [Nat.succ_mul]
  generalize (T.leafBlocks r x).length * r = m at h ⊢
  omega

theorem wordLeaves_of_index {n : ℕ} (W : Fin n → T.Leaf) (pos : List (Fin T.arity))
    (hlt : index pos < n) : T.wordLeaves W pos = W ⟨index pos, hlt⟩ := by
  simp [wordLeaves, hlt]

/-- The item of a tree content and a number: the content at zero and at a node, and the call
before the number at a leaf. -/
def itemOf (p : Shape T.Leaf T.arity × ℕ) : T.Item :=
  match p.1, p.2 with
  | .leaf x, t + 1 => .inr (x, t)
  | τ, _ => .inl τ

/-- **The codes exist** for a finite set of tree contents that is closed under children and
whose leaves differ in their first `r` elements, when the capacity has three more values and
the digest one more than the set has items. -/
theorem exists_coded [Fintype F] (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (hnode : T.arity * T.digest ≤ r) (hln : T.leafRoot ≠ T.nodeRoot)
    (S : Finset (Shape T.Leaf T.arity)) (hkid : ∀ kids i, .node kids ∈ S → kids i ∈ S)
    (hfirst : ∀ x y, .leaf x ∈ S → .leaf y ∈ S →
      (List.ofFn x).take r = (List.ofFn y).take r → x = y)
    (hcap : S.card * (hashCalls r T.width T.digest + 1) + 3 ≤ Fintype.card (Fin c → F))
    (hdig : S.card * (hashCalls r T.width T.digest + 1) + 1 ≤ Fintype.card T.Digest) :
    ∃ (γ : T.Item → Fin c → F) (δ : T.Item → T.Digest) (junk : Block F r c),
      T.Coded r γ δ (fun τ => τ ∈ S) junk := by
  classical
  have hlive : ∀ it, T.Live r (fun τ => τ ∈ S) it →
      it ∈ (S ×ˢ Finset.range (hashCalls r T.width T.digest + 1)).image T.itemOf := by
    rintro (τ | ⟨x, t⟩) hit
    · refine Finset.mem_image.mpr ⟨(τ, 0),
        Finset.mem_product.mpr ⟨hit, Finset.mem_range.mpr (Nat.succ_pos _)⟩, ?_⟩
      cases τ <;> rfl
    · have hx := T.leafBlocks_length_le r hd hdr x
      exact Finset.mem_image.mpr ⟨(.leaf x, t + 1),
        Finset.mem_product.mpr ⟨hit.1, Finset.mem_range.mpr (by have := hit.2; omega)⟩, rfl⟩
  have hcard : ((S ×ˢ Finset.range (hashCalls r T.width T.digest + 1)).image T.itemOf).card ≤
      S.card * (hashCalls r T.width T.digest + 1) :=
    Finset.card_image_le.trans (by rw [Finset.card_product, Finset.card_range])
  obtain ⟨g, -, hg⟩ := exists_code ({()} : Finset Unit)
    ({T.leafRoot, T.nodeRoot} : Finset (Fin c → F)) T.leafRoot (by
      have := Finset.card_le_two (a := T.leafRoot) (b := T.nodeRoot)
      rw [Finset.card_singleton]
      omega)
  have hg0 := hg () (Finset.mem_singleton_self _)
  simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hg0
  obtain ⟨γ, hγi, hγB⟩ := exists_code
    ((S ×ˢ Finset.range (hashCalls r T.width T.digest + 1)).image T.itemOf)
    ({T.leafRoot, T.nodeRoot, g ()} : Finset (Fin c → F)) T.leafRoot
    ((Nat.add_le_add hcard Finset.card_le_three).trans hcap)
  obtain ⟨δ, hδi, hδB⟩ := exists_code
    ((S ×ˢ Finset.range (hashCalls r T.width T.digest + 1)).image T.itemOf)
    ({fun _ => 0} : Finset T.Digest) (fun _ => 0)
    ((Nat.add_le_add hcard (Finset.card_singleton _).le).trans hdig)
  refine ⟨γ, δ, (rateOf (fun _ => 0 : T.Digest), g ()), ?_⟩
  exact {
    digest_pos := hd
    digest_le := hdr
    node_le := hnode
    roots := hln
    cap_inj := fun it it' h h' => hγi it (hlive it h) it' (hlive it' h')
    dig_inj := fun it it' h h' => hδi it (hlive it h) it' (hlive it' h')
    cap_leaf := fun it h e => hγB it (hlive it h) (by simp [e])
    cap_node := fun it h e => hγB it (hlive it h) (by simp [e])
    cap_junk := fun it h e => hγB it (hlive it h) (by simp [e])
    dig_junk := fun it h e => hδB it (hlive it h) (by
      rw [e, answerDigest_rateOf hdr]
      exact Finset.mem_singleton_self _)
    junk_leaf := hg0.1
    junk_node := hg0.2
    first := hfirst
    kid := hkid }

/-- **A computation of the commitments to `k` words of `n` rows makes at least
`k (n ⌈width / r⌉ + Σ_{l < h} ⌈n / arity^(l+1)⌉)` calls**: every call of every row's hash and
one call for every node with a row below it. The rows of all the words differ in their first
`r` elements and differ there from the zero row, which pads a word. The tree's node is one
call, its leaf and node capacities differ, and the capacity and the digest have more values
than the trees have contents and leaf calls. -/
theorem le_of_computes_commits_all [Fintype F] (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (hnode : T.arity * T.digest ≤ r) (hln : T.leafRoot ≠ T.nodeRoot) {k n h : ℕ}
    (hn : n ≤ T.arity ^ h) (W : Fin k → Fin n → T.Leaf)
    (hW : Function.Injective fun ij : Fin k × Fin n => (List.ofFn (W ij.1 ij.2)).take r)
    (hpad : ∀ i j, (List.ofFn (W i j)).take r ≠ (List.ofFn (fun _ => 0 : T.Leaf)).take r)
    (hcap : k * Shape.nodeCount T.arity h * (hashCalls r T.width T.digest + 1) + 3 ≤
      Fintype.card (Fin c → F))
    (hdig : k * Shape.nodeCount T.arity h * (hashCalls r T.width T.digest + 1) + 1 ≤
      Fintype.card T.Digest)
    {m : ℕ}
    (hC : Computes m fun (O : Block F r c → Block F r c) i => T.commit O h (W i)) :
    k * (n * ((T.width + r - 1) / r) +
      ∑ l ∈ Finset.range h, (n + T.arity ^ (l + 1) - 1) / T.arity ^ (l + 1)) ≤ m := by
  classical
  have hr : 0 < r := lt_of_lt_of_le hd hdr
  have hScard : (Finset.univ.biUnion fun i : Fin k =>
      (Shape.of h (T.wordLeaves (W i))).subs).card ≤ k * Shape.nodeCount T.arity h :=
    Finset.card_biUnion_le.trans
      ((Finset.sum_le_sum fun i _ => Shape.card_subs_of h (T.wordLeaves (W i))).trans (by simp))
  generalize hS : (Finset.univ.biUnion fun i : Fin k =>
      (Shape.of h (T.wordLeaves (W i))).subs) = S at hScard
  have hmem : ∀ i τ, τ ∈ (Shape.of h (T.wordLeaves (W i))).subs → τ ∈ S := fun i τ hτ => by
    rw [← hS]
    exact Finset.mem_biUnion.mpr ⟨i, Finset.mem_univ _, hτ⟩
  have hsub : ∀ i, Shape.of h (T.wordLeaves (W i)) ∈ S := fun i =>
    hmem i _ (Shape.mem_subs_self _)
  have hleafS : ∀ x, Shape.leaf x ∈ S → (∃ i j, x = W i j) ∨ x = fun _ => 0 := fun x hx => by
    rw [← hS] at hx
    obtain ⟨i, -, hi⟩ := Finset.mem_biUnion.mp hx
    obtain ⟨pos, rfl⟩ := Shape.leaf_mem_subs_of h (T.wordLeaves (W i)) x hi
    unfold wordLeaves
    split
    · exact Or.inl ⟨i, _, rfl⟩
    · exact Or.inr rfl
  have hkid : ∀ kids i, Shape.node kids ∈ S → kids i ∈ S := fun kids i hk => by
    rw [← hS] at hk
    obtain ⟨i', -, hi'⟩ := Finset.mem_biUnion.mp hk
    exact hmem i' _ (Shape.kid_mem_subs i hi')
  have hfirst : ∀ x y, Shape.leaf x ∈ S → Shape.leaf y ∈ S →
      (List.ofFn x).take r = (List.ofFn y).take r → x = y := fun x y hx hy e => by
    rcases hleafS x hx with ⟨i, j, rfl⟩ | rfl
    · rcases hleafS y hy with ⟨i', j', rfl⟩ | rfl
      · obtain ⟨rfl, rfl⟩ := Prod.mk.inj (hW (a₁ := (i, j)) (a₂ := (i', j')) e)
        rfl
      · exact absurd e (hpad i j)
    · rcases hleafS y hy with ⟨i', j', rfl⟩ | rfl
      · exact absurd e.symm (hpad i' j')
      · rfl
  obtain ⟨γ, δ, junk, C⟩ := T.exists_coded r hd hdr hnode hln S hkid hfirst
    ((Nat.add_le_add_right (Nat.mul_le_mul_right _ hScard) 3).trans hcap)
    ((Nat.add_le_add_right (Nat.mul_le_mul_right _ hScard) 1).trans hdig)
  have hrow : ∀ i j, Shape.leaf (W i j) ∈ S := fun i j => by
    have := Shape.of_mem_subs (digits T.arity h j) h 0 (T.wordLeaves (W i))
      (by rw [length_digits h j (lt_of_lt_of_le j.isLt hn)]; rfl)
    simp only [Shape.of, List.append_nil] at this
    rw [T.wordLeaves_digits hn (W i) j] at this
    exact hmem i _ this
  have hlen : ∀ i j (t : Fin ((T.width + r - 1) / r)), t.val < (T.leafBlocks r (W i j)).length :=
    fun i j t => lt_of_lt_of_le t.isLt (T.le_leafBlocks_length r hr (W i j))
  have hI : ∀ {l j : ℕ}, (⟨l, j⟩ : Σ _ : ℕ, ℕ) ∈ (Finset.range h).sigma (fun l =>
      Finset.range ((n + T.arity ^ (l + 1) - 1) / T.arity ^ (l + 1))) →
      l < h ∧ 0 < T.arity ∧ j * T.arity ^ (l + 1) < n ∧ j < T.arity ^ (h - (l + 1)) := by
    intro l j hlj
    obtain ⟨hl, hj⟩ := Finset.mem_sigma.mp hlj
    have hl' : l < h := Finset.mem_range.mp hl
    have hj' : j < (n + T.arity ^ (l + 1) - 1) / T.arity ^ (l + 1) := Finset.mem_range.mp hj
    have hpos : 0 < T.arity ^ (l + 1) := Nat.pos_of_ne_zero fun h0 => by
      rw [h0, Nat.div_zero] at hj'
      omega
    have ha : 0 < T.arity := Nat.pos_of_ne_zero fun h0 => by
      rw [h0, zero_pow (Nat.succ_ne_zero l)] at hpos
      omega
    have hmul : (j + 1) * T.arity ^ (l + 1) ≤ n + T.arity ^ (l + 1) - 1 :=
      (Nat.le_div_iff_mul_le hpos).mp hj'
    have hjn : j * T.arity ^ (l + 1) < n := by
      rw [Nat.succ_mul] at hmul
      omega
    refine ⟨hl', ha, hjn, ?_⟩
    have hsplit : T.arity ^ h = T.arity ^ (h - (l + 1)) * T.arity ^ (l + 1) := by
      rw [← pow_add]
      congr 1
      omega
    exact Nat.lt_of_mul_lt_mul_right (a := T.arity ^ (l + 1))
      (lt_of_lt_of_le hjn (hsplit ▸ hn))
  have hnodeS : ∀ i {l j : ℕ}, (⟨l, j⟩ : Σ _ : ℕ, ℕ) ∈ (Finset.range h).sigma (fun l =>
      Finset.range ((n + T.arity ^ (l + 1) - 1) / T.arity ^ (l + 1))) →
      Shape.of (l + 1) (fun pos =>
        T.wordLeaves (W i) (digits T.arity (h - (l + 1)) j ++ pos)) ∈ S := by
    intro i l j hlj
    obtain ⟨hl, -, -, hj⟩ := hI hlj
    exact hmem i _ (Shape.of_mem_subs _ h (l + 1) _ (by
      rw [length_digits _ j hj]
      omega))
  have hleft : ∀ i {l j : ℕ} (hlj : (⟨l, j⟩ : Σ _ : ℕ, ℕ) ∈ (Finset.range h).sigma (fun l =>
      Finset.range ((n + T.arity ^ (l + 1) - 1) / T.arity ^ (l + 1)))),
      T.wordLeaves (W i) (digits T.arity (h - (l + 1)) j ++
        List.replicate (l + 1) ⟨0, (hI hlj).2.1⟩) =
        W i ⟨j * T.arity ^ (l + 1), (hI hlj).2.2.1⟩ := by
    intro i l j hlj
    have hidx : index (digits T.arity (h - (l + 1)) j ++
        List.replicate (l + 1) (⟨0, (hI hlj).2.1⟩ : Fin T.arity)) = j * T.arity ^ (l + 1) := by
      rw [index_append, index_replicate_zero, index_digits _ j (hI hlj).2.2.2,
        List.length_replicate, Nat.add_zero]
    rw [T.wordLeaves_of_index (W i) _ (by rw [hidx]; exact (hI hlj).2.2.1)]
    exact congrArg (W i) (Fin.ext hidx)
  have hLinj : Function.Injective fun x : Fin k × Fin n × Fin ((T.width + r - 1) / r) =>
      (T.leafQueries r γ δ (W x.1 x.2.1)).getD x.2.2 (0, T.leafRoot) := by
    rintro ⟨i, j, t⟩ ⟨i', j', t'⟩ e
    obtain ⟨hw, ht⟩ := leafQueries_inj C (hrow i j) (hrow i' j') (hlen i j t) (hlen i' j' t')
      (leafQueries_getD (hlen i j t)) ((leafQueries_getD (hlen i' j' t')).trans
        (congrArg some e.symm))
    have hij := hW (a₁ := (i, j)) (a₂ := (i', j'))
      (congrArg (fun x : T.Leaf => (List.ofFn x).take r) hw)
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hij
    obtain rfl := Fin.ext ht
    rfl
  have hNinj : Set.InjOn (fun x : Fin k × (Σ _ : ℕ, ℕ) =>
      T.itemQuery r γ δ (.inl (Shape.of (x.2.1 + 1) fun pos =>
        T.wordLeaves (W x.1) (digits T.arity (h - (x.2.1 + 1)) x.2.2 ++ pos))))
      ↑((Finset.univ : Finset (Fin k)) ×ˢ (Finset.range h).sigma (fun l =>
        Finset.range ((n + T.arity ^ (l + 1) - 1) / T.arity ^ (l + 1)))) := by
    rintro ⟨i, l, j⟩ hx ⟨i', l', j'⟩ hy e
    have hx' := (Finset.mem_product.mp (Finset.mem_coe.mp hx)).2
    have hy' := (Finset.mem_product.mp (Finset.mem_coe.mp hy)).2
    have ha := (hI hx').2.1
    have hsh := Sum.inl.inj (itemQuery_inj C _ _ (hnodeS i hx') (hnodeS i' hy') e)
    obtain rfl : l = l' := Nat.succ_injective (Shape.of_height ha _ _ _ _ hsh)
    have hl := Shape.of_leftmost ha _ _ _ hsh
    rw [hleft i hx', hleft i' hy'] at hl
    have hij := hW (a₁ := (i, ⟨j * T.arity ^ (l + 1), (hI hx').2.2.1⟩))
      (a₂ := (i', ⟨j' * T.arity ^ (l + 1), (hI hy').2.2.1⟩))
      (congrArg (fun x : T.Leaf => (List.ofFn x).take r) hl)
    obtain ⟨rfl, hjj⟩ := Prod.mk.inj hij
    obtain rfl : j = j' :=
      Nat.eq_of_mul_eq_mul_right (Nat.pow_pos ha) (Fin.mk.inj hjj)
    rfl
  have hdisj : Disjoint
      ((Finset.univ : Finset (Fin k × Fin n × Fin ((T.width + r - 1) / r))).image fun x =>
        (T.leafQueries r γ δ (W x.1 x.2.1)).getD x.2.2 (0, T.leafRoot))
      (((Finset.univ : Finset (Fin k)) ×ˢ (Finset.range h).sigma (fun l =>
        Finset.range ((n + T.arity ^ (l + 1) - 1) / T.arity ^ (l + 1)))).image
        fun x : Fin k × (Σ _ : ℕ, ℕ) =>
          T.itemQuery r γ δ (.inl (Shape.of (x.2.1 + 1) fun pos =>
            T.wordLeaves (W x.1) (digits T.arity (h - (x.2.1 + 1)) x.2.2 ++ pos)))) := by
    refine Finset.disjoint_left.mpr fun p hp hp' => ?_
    obtain ⟨⟨i, j, t⟩, -, rfl⟩ := Finset.mem_image.mp hp
    obtain ⟨⟨i', l, j'⟩, -, e⟩ := Finset.mem_image.mp hp'
    exact nodeQuery_ne_leaf C (hrow i j) (hlen i j t) _
      ((leafQueries_getD (hlen i j t)).trans (congrArg some e.symm))
  have hcard := card_le_of_computes_roots_coded C h (fun i => T.wordLeaves (W i)) hsub
    (((Finset.univ : Finset (Fin k × Fin n × Fin ((T.width + r - 1) / r))).image fun x =>
        (T.leafQueries r γ δ (W x.1 x.2.1)).getD x.2.2 (0, T.leafRoot)) ∪
      (((Finset.univ : Finset (Fin k)) ×ˢ (Finset.range h).sigma (fun l =>
        Finset.range ((n + T.arity ^ (l + 1) - 1) / T.arity ^ (l + 1)))).image
        fun x : Fin k × (Σ _ : ℕ, ℕ) =>
          T.itemQuery r γ δ (.inl (Shape.of (x.2.1 + 1) fun pos =>
            T.wordLeaves (W x.1) (digits T.arity (h - (x.2.1 + 1)) x.2.2 ++ pos)))))
    (fun p hp => by
      rcases Finset.mem_union.mp hp with hp | hp
      · obtain ⟨⟨i, j, t⟩, -, rfl⟩ := Finset.mem_image.mp hp
        refine Or.inl ⟨i, digits T.arity h j,
          length_digits h j (lt_of_lt_of_le j.isLt hn), ?_⟩
        rw [T.wordLeaves_digits hn (W i) j]
        have ht : t.val < (T.leafQueries r γ δ (W i j)).length := by
          rw [leafQueries_length]
          exact hlen i j t
        show (T.leafQueries r γ δ (W i j)).getD t.val (0, T.leafRoot) ∈ _
        rw [List.getD_eq_getElem _ _ ht]
        exact List.getElem_mem ht
      · obtain ⟨⟨i, l, j⟩, hx, rfl⟩ := Finset.mem_image.mp hp
        have hx' := (Finset.mem_product.mp hx).2
        obtain ⟨hl, -, -, hj⟩ := hI hx'
        exact Or.inr ⟨i, digits T.arity (h - (l + 1)) j, l, by
          rw [length_digits _ j hj]
          omega, rfl⟩) hC
  rw [Finset.card_union_of_disjoint hdisj, Finset.card_image_of_injective _ hLinj,
    Finset.card_image_of_injOn hNinj, Finset.card_univ, Finset.card_product, Finset.card_univ,
    Finset.card_sigma] at hcard
  simp only [Fintype.card_prod, Fintype.card_fin, Finset.card_range] at hcard
  rw [Nat.mul_add]
  exact hcard

end SpongeTree

end HashTree

end ProtogaLattice.RoK
