import ProtogaLattice.Proofs.Security.Oracle.Computes
import ProtogaLattice.Proofs.Security.Oracle.Traced
import ProtogaLattice.Proofs.Transcript.HashTree.Anatomy

/-!
# How few calls compute a tree's root

`SpongeTree.rootCalls` counts the calls of `SpongeTree.rootM`, which hashes every leaf and every
node once. This module bounds the calls of every computation of the root from below, and shows
that `rootCalls` is not that bound.

* `OracleComp.Computes.card_le_of_sensitive`: a function computed within `n` queries has at most
  `n` points of an oracle at which a change of the oracle's value changes the function.
* `SpongeTree.gate`, `SpongeTree.CleanCall`: the oracle of the lower bound. It answers the calls
  that the leaves' hashes and a node's hash make on a constant oracle with that constant, and
  every other state with a second constant whose capacity no such call has. A changed answer
  moves its hash to that capacity, and a node with such a child is no call of the constant
  oracle, so the change reaches the root.
* `SpongeTree.card_le_of_computes_roots`, `SpongeTree.card_le_of_computes_rootOn`: **a
  computation of the roots of several trees makes at least as many calls as their leaves' hashes
  make distinct calls on a constant oracle**, for trees whose node is one call and whose leaf
  and node capacities differ.
* `SpongeTree.le_of_computes_commits`, `SpongeTree.le_of_computes_commit`: **a computation of
  the commitments to `k` words of `n` rows, all of which differ in their first `r` elements,
  makes at least `k n` calls.**
* `SpongeTree.computes_rootOn_const`, `SpongeTree.computes_commit_zero`: the root over equal
  leaves, and so the commitment to the zero word, is computed within one leaf hash and one node
  hash a level. So `rootCalls` bounds no computation from below without a hypothesis on the
  word.

What is not counted. On the oracle of the lower bound every node hashes the same children, so
the nodes' calls are one point and the bound has none of them. The second and later calls of a
leaf's hash are in the bound of `card_le_of_computes_roots` and not in that of
`le_of_computes_commits`. `SpongeTree.le_of_computes_commits_all`
(`Proofs.Transcript.HashTree.RootCount`) counts every call of a row's hash and one call for
every node above a row, on another oracle and under further hypotheses: the rows differ from
the zero row, and the capacity and the digest have room for a code of every content.
-/

namespace ProtogaLattice.RoK

namespace OracleComp

variable {T F α : Type}

/-- **A function computed within `n` queries is sensitive at no more than `n` points of an
oracle**: the points of `O` at which some other value of the oracle changes the function number
at most `n`. -/
theorem Computes.card_le_of_sensitive [DecidableEq T] {n : ℕ} {f : (T → F) → α}
    (h : Computes n f) (O : T → F) (P : Finset T)
    (hP : ∀ p ∈ P, ∃ v, f (Function.update O p v) ≠ f O) : P.card ≤ n := by
  obtain ⟨S, hlen, hS⟩ := h.reads O
  have hsub : P ⊆ S.toFinset := fun p hp => by
    by_contra hnot
    obtain ⟨v, hv⟩ := hP p hp
    refine hv (hS _ fun t ht => Function.update_of_ne ?_ _ _)
    rintro rfl
    exact hnot (List.mem_toFinset.mpr ht)
  exact (Finset.card_le_card hsub).trans ((List.toFinset_card_le S).trans hlen)

end OracleComp

namespace Duplex

variable {F : Type} {r c : ℕ}

/-- The digest of `d` elements that a hash reads from the answer `b` of its last call. -/
def answerDigest [Zero F] (b : Block F r c) (d : ℕ) : Fin d → F :=
  fun i => ((List.ofFn b.1).take d).getD i 0

open Classical in
/-- The oracle that answers a state of `G` with the zero rate at the capacity `κ` and every other
state with the rate of `u`s at the capacity `star`. -/
noncomputable def gate [Zero F] (G : Block F r c → Prop) (κ star : Fin c → F) (u : F) :
    Block F r c → Block F r c :=
  fun s => if G s then (0, κ) else (fun _ => u, star)

section Gate

variable [AddMonoid F] {G : Block F r c → Prop} {κ star : Fin c → F} {u : F}

theorem gate_of (s : Block F r c) (h : G s) : gate G κ star u s = (0, κ) :=
  ite_eq_left h

theorem gate_of_not (s : Block F r c) (h : ¬ G s) : gate G κ star u s = (fun _ => u, star) :=
  ite_eq_right h

/-- The digests of the two answers of `gate` differ. -/
theorem answerDigest_clean_ne {d : ℕ} (hd : 0 < d) (hdr : d ≤ r) (hu : u ≠ 0) :
    answerDigest ((0 : Fin r → F), κ) d ≠ answerDigest ((fun _ => u : Fin r → F), star) d := by
  intro h
  have h0 := congrFun h ⟨0, hd⟩
  have hr : 0 < r := lt_of_lt_of_le hd hdr
  simp [answerDigest, List.getD_eq_getElem?_getD, hd, hr] at h0
  exact hu h0.symm

/-- A trace on `gate` that starts at the capacity `star`, or has a query outside `G`, ends at
the capacity `star`. -/
theorem follows_gate_star (hG : ∀ s, G s → s.2 ≠ star) :
    ∀ (B : List (Fin r → F)) (tr : List (Block F r c × Block F r c)) (base s : Block F r c),
      Follows (gate G κ star u) base B tr s → (base.2 = star ∨ ∃ e ∈ tr, ¬ G e.1) → s.2 = star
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
    · refine follows_gate_star hG ds tr o s hf (Or.inr ?_)
      rcases hb with hb | ⟨e, he, hne⟩
      · exact absurd (by rw [hq]; exact hb) (hG q hGq)
      · rcases List.mem_cons.mp he with rfl | he
        · exact absurd hGq hne
        · exact ⟨e, he, hne⟩
    · refine follows_gate_star hG ds tr o s hf (Or.inl ?_)
      rw [ho, gate_of_not q hGq]

/-- A trace on a constant oracle has the capacity of its base or of the constant. -/
theorem follows_const_cap (z : Block F r c) :
    ∀ (B : List (Fin r → F)) (tr : List (Block F r c × Block F r c)) (base s : Block F r c),
      Follows (fun _ => z) base B tr s →
        (∀ e ∈ tr, e.1.2 = base.2 ∨ e.1.2 = z.2) ∧ (s.2 = base.2 ∨ s.2 = z.2)
  | [], [], _, _, hf => hf.elim
  | _ :: _ :: _, [], _, _, hf => hf.elim
  | [], _ :: _, _, _, hf => hf.elim
  | [_], [], base, s, hf => ⟨fun e he => by simp at he, Or.inl (by rw [show s = _ from hf])⟩
  | _ :: ds, (q, o) :: tr, base, s, ⟨hq, ho, hf⟩ => by
    obtain ⟨htr, hs⟩ := follows_const_cap z ds tr o s hf
    have ho2 : o.2 = z.2 := by rw [ho]
    refine ⟨fun e he => ?_, Or.inr (hs.elim (fun h => h.trans ho2) id)⟩
    rcases List.mem_cons.mp he with rfl | he
    · exact Or.inl (by rw [hq])
    · exact Or.inr ((htr e he).elim (fun h => h.trans ho2) id)

/-- **One vector hash's calls**: `hash_anatomy` for `hashVec`. -/
theorem hashVec_anatomy (O : Block F r c → Block F r c) (root : Fin c → F) {d : ℕ}
    (hd : 0 < d) (hdr : d ≤ r) {n : ℕ} (v : Fin n → F) :
    ∃ (tr₁ : List (Block F r c × Block F r c)) (q : Block F r c) (B : List (Fin r → F)),
      (hashVec d root v).trace O = tr₁ ++ [(q, O q)] ∧
      (hashVec d root v).run O = answerDigest (O q) d ∧
      Follows O (0, root) B tr₁ q ∧
      (B.flatMap List.ofFn).take n = List.ofFn v ∧
      (n ≤ r → tr₁ = []) := by
  obtain ⟨tr₁, q, B, htr, hrun, hf, hB, hone⟩ := hash_anatomy O root (List.ofFn v) hd hdr
  rw [List.length_ofFn] at hB hone
  refine ⟨tr₁, q, B, ?_, ?_, hf, hB, hone⟩
  · rw [hashVec, OracleComp.trace_map, htr]
  · rw [hashVec, OracleComp.run_map, hrun]
    rfl

/-- A vector hash within the rate is one call, at the vector in the rate at the hash's
capacity. -/
theorem hashVec_single (O : Block F r c → Block F r c) (root : Fin c → F) {d : ℕ}
    (hd : 0 < d) (hdr : d ≤ r) {n : ℕ} (hn : n ≤ r) (v : Fin n → F) :
    ∃ B₁ : Fin r → F,
      (hashVec d root v).trace O = [((B₁, root), O (B₁, root))] ∧
      (hashVec d root v).run O = answerDigest (O (B₁, root)) d ∧
      (List.ofFn B₁).take n = List.ofFn v := by
  obtain ⟨tr₁, q, B, htr, hrun, hf, hB, hone⟩ := hashVec_anatomy O root hd hdr v
  obtain rfl := hone hn
  match B, hf with
  | [], hf => exact hf.elim
  | _ :: _ :: _, hf => exact hf.elim
  | [B₁], hf =>
    have hq : q = (B₁, root) := by
      rw [show q = _ from hf]
      simp
    subst hq
    exact ⟨B₁, by simpa using htr, hrun, by simpa using hB⟩

/-- The first call of a vector hash is at the capacity of the hash, with the vector's first `r`
elements at the start of the rate. -/
theorem hashVec_first (O : Block F r c → Block F r c) (root : Fin c → F) {d : ℕ}
    (hd : 0 < d) (hdr : d ≤ r) {n : ℕ} (v : Fin n → F) :
    ∃ B₁ : Fin r → F,
      (B₁, root) ∈ ((hashVec d root v).trace O).map Prod.fst ∧
      (List.ofFn v).take r = (List.ofFn B₁).take (min r n) := by
  obtain ⟨tr₁, q, B, htr, -, hf, hB, -⟩ := hashVec_anatomy O root hd hdr v
  have key : ∀ (B₁ : Fin r → F) (rest : List (Fin r → F)), B = B₁ :: rest →
      (List.ofFn v).take r = (List.ofFn B₁).take (min r n) := fun B₁ rest hBe => by
    rw [← hB, hBe, List.flatMap_cons, List.take_take,
      List.take_append_of_le_length (by simp)]
  match B, tr₁, hf with
  | [], [], hf => exact hf.elim
  | _ :: _ :: _, [], hf => exact hf.elim
  | [], _ :: _, hf => exact hf.elim
  | [B₁], [], hf =>
    refine ⟨B₁, ?_, key B₁ [] rfl⟩
    have hq : q = (B₁, root) := by
      rw [show q = _ from hf]
      simp
    rw [htr, hq]
    simp
  | B₁ :: ds, (q₁, o) :: tr, ⟨hq, _, _⟩ =>
    refine ⟨B₁, ?_, key B₁ ds rfl⟩
    have hq' : q₁ = (B₁, root) := by
      rw [hq]
      simp
    rw [htr, hq']
    simp

/-- The calls of a vector hash on a constant oracle are at the capacity of the hash or of the
constant. -/
theorem hashVec_const_cap (z : Block F r c) (root : Fin c → F) {d : ℕ} (hd : 0 < d)
    (hdr : d ≤ r) {n : ℕ} (v : Fin n → F) {s : Block F r c}
    (hs : s ∈ ((hashVec d root v).trace fun _ => z).map Prod.fst) : s.2 = root ∨ s.2 = z.2 := by
  obtain ⟨tr₁, q, B, htr, -, hf, -, -⟩ := hashVec_anatomy (fun _ => z) root hd hdr v
  obtain ⟨htr₁, hq⟩ := follows_const_cap z B tr₁ _ q hf
  obtain ⟨e, he, rfl⟩ := List.mem_map.mp hs
  rw [htr] at he
  rcases List.mem_append.mp he with he | he
  · exact htr₁ e he
  · rw [List.mem_singleton.mp he]
    exact hq

/-- **A vector hash on `gate`** returns the digest of the second answer, or it returns the
digest of the first and every one of its calls is in `G`. -/
theorem hashVec_gate (hG : ∀ s, G s → s.2 ≠ star) (root : Fin c → F) {d : ℕ} (hd : 0 < d)
    (hdr : d ≤ r) {n : ℕ} (v : Fin n → F) :
    (hashVec d root v).run (gate G κ star u) = answerDigest ((fun _ => u : Fin r → F), star) d ∨
      ((hashVec d root v).run (gate G κ star u) = answerDigest ((0 : Fin r → F), κ) d ∧
        ∀ e ∈ (hashVec d root v).trace (gate G κ star u), G e.1) := by
  obtain ⟨tr₁, q, B, htr, hrun, hf, -, -⟩ := hashVec_anatomy (gate G κ star u) root hd hdr v
  by_cases hq : G q
  · refine Or.inr ⟨by rw [hrun, gate_of q hq], fun e he => ?_⟩
    rw [htr] at he
    rcases List.mem_append.mp he with he | he
    · by_contra hne
      exact hG q hq (follows_gate_star hG B tr₁ _ q hf (Or.inr ⟨e, he, hne⟩))
    · rw [List.mem_singleton.mp he]
      exact hq
  · exact Or.inl (by rw [hrun, gate_of_not q hq])

/-- A vector hash whose calls on the constant oracle are all in `G` returns the same digest on
`gate`. -/
theorem hashVec_gate_of_const (root : Fin c → F) {d : ℕ} (hd : 0 < d) (hdr : d ≤ r) {n : ℕ}
    (v : Fin n → F)
    (h : ∀ s ∈ ((hashVec d root v).trace fun _ => ((0 : Fin r → F), κ)).map Prod.fst, G s) :
    (hashVec d root v).run (gate G κ star u) = answerDigest ((0 : Fin r → F), κ) d := by
  have hag : ∀ e ∈ (hashVec d root v).trace fun _ => ((0 : Fin r → F), κ),
      gate G κ star u e.1 = e.2 := fun e he => by
    rw [OracleComp.eq_of_mem_trace he]
    exact gate_of e.1 (h e.1 (List.mem_map_of_mem he))
  rw [OracleComp.run_eq_of_trace hag]
  obtain ⟨tr₁, q, B, -, hrun, -, -, -⟩ :=
    hashVec_anatomy (fun _ => ((0 : Fin r → F), κ)) root hd hdr v
  exact hrun

/-- A vector hash whose calls on `gate` are all in `G` makes the same calls on the constant
oracle. -/
theorem hashVec_const_of_gate (root : Fin c → F) {d n : ℕ} (v : Fin n → F)
    (h : ∀ e ∈ (hashVec d root v).trace (gate G κ star u), G e.1) :
    ((hashVec d root v).trace fun _ => ((0 : Fin r → F), κ)) =
      (hashVec d root v).trace (gate G κ star u) :=
  OracleComp.trace_eq_of_trace fun e he => by
    rw [OracleComp.eq_of_mem_trace he]
    exact (gate_of e.1 (h e he)).symm

end Gate

end Duplex

namespace HashTree.SpongeTree

open Duplex OracleComp

variable {F : Type} [AddMonoid F] {r c : ℕ} (T : SpongeTree F c)

/-- A call that the hash of a leaf of `Ls`, or the hash of a node whose children are the digest
of the zero rate, makes on the constant oracle of the zero rate at the capacity `κ`. -/
def CleanCall (κ : Fin c → F) (Ls : T.Leaf → Prop) (s : Block F r c) : Prop :=
  (∃ x, Ls x ∧ s ∈ ((T.leafHash x).trace fun _ => ((0 : Fin r → F), κ)).map Prod.fst) ∨
    s ∈ ((T.nodeHash fun _ => answerDigest ((0 : Fin r → F), κ) T.digest).trace
      fun _ => ((0 : Fin r → F), κ)).map Prod.fst

section Lower

variable {T} {κ star : Fin c → F} {u : F} {Ls : T.Leaf → Prop}

theorem cleanCall_cap (hd : 0 < T.digest) (hdr : T.digest ≤ r) {s : Block F r c}
    (hs : T.CleanCall κ Ls s) : s.2 = T.leafRoot ∨ s.2 = T.nodeRoot ∨ s.2 = κ := by
  rcases hs with ⟨x, -, hs⟩ | hs
  · exact (hashVec_const_cap _ T.leafRoot hd hdr _ hs).elim Or.inl fun h => Or.inr (Or.inr h)
  · exact Or.inr (hashVec_const_cap _ T.nodeRoot hd hdr _ hs)

/-- The root over leaves of `Ls` on the gate of the clean calls is the digest of the zero
rate. -/
theorem rootOn_gate_clean (hd : 0 < T.digest) (hdr : T.digest ≤ r) :
    ∀ (h : ℕ) (L : List (Fin T.arity) → T.Leaf), (∀ pos, Ls (L pos)) →
      T.rootOn (r := r) (gate (T.CleanCall κ Ls) κ star u) h L =
        answerDigest ((0 : Fin r → F), κ) T.digest
  | 0, L, hL => by
    exact hashVec_gate_of_const T.leafRoot hd hdr _ fun s hs => Or.inl ⟨L [], hL [], hs⟩
  | h + 1, L, hL => by
    have hk : (fun i => T.rootOn (gate (T.CleanCall κ Ls) κ star u) h fun pos =>
        L (i :: pos)) = fun _ => answerDigest ((0 : Fin r → F), κ) T.digest :=
      funext fun i => rootOn_gate_clean hd hdr h _ fun pos => hL (i :: pos)
    show T.nodeOn (gate (T.CleanCall κ Ls) κ star u) (fun i =>
      T.rootOn (gate (T.CleanCall κ Ls) κ star u) h fun pos => L (i :: pos)) = _
    rw [hk]
    exact hashVec_gate_of_const T.nodeRoot hd hdr _ fun s hs => Or.inr hs

/-- **A changed answer reaches the root.** On the gate of the clean calls other than `p`, the
root over leaves of `Ls` is one of the two digests, and it is the digest of the second
answer when `p` is a call of the hash of one of the tree's leaves. -/
theorem rootOn_gate_changed (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (hnode : T.arity * T.digest ≤ r) (hln : T.leafRoot ≠ T.nodeRoot) (hκ : κ ≠ T.nodeRoot)
    (hsl : star ≠ T.leafRoot) (hsn : star ≠ T.nodeRoot) (hsκ : star ≠ κ) (hu : u ≠ 0)
    (p : Block F r c) :
    ∀ (h : ℕ) (L : List (Fin T.arity) → T.Leaf), (∀ pos, Ls (L pos)) →
      (T.rootOn (gate (fun s => T.CleanCall κ Ls s ∧ s ≠ p) κ star u) h L =
          answerDigest ((fun _ => u : Fin r → F), star) T.digest ∨
        T.rootOn (gate (fun s => T.CleanCall κ Ls s ∧ s ≠ p) κ star u) h L =
          answerDigest ((0 : Fin r → F), κ) T.digest) ∧
      ((∃ pos, pos.length = h ∧
          p ∈ ((T.leafHash (L pos)).trace fun _ => ((0 : Fin r → F), κ)).map Prod.fst) →
        T.rootOn (gate (fun s => T.CleanCall κ Ls s ∧ s ≠ p) κ star u) h L =
          answerDigest ((fun _ => u : Fin r → F), star) T.digest) := by
  have hG : ∀ s : Block F r c, (T.CleanCall κ Ls s ∧ s ≠ p) → s.2 ≠ star := fun s hs => by
    rcases cleanCall_cap hd hdr hs.1 with h | h | h <;> rw [h]
    exacts [hsl.symm, hsn.symm, hsκ.symm]
  intro h
  induction h with
  | zero =>
    intro L _
    have hg := hashVec_gate (κ := κ) (u := u) hG T.leafRoot hd hdr (L [])
    refine ⟨hg.imp_right fun h => h.1, ?_⟩
    rintro ⟨pos, hlen, hp⟩
    obtain rfl := List.length_eq_zero_iff.mp hlen
    rcases hg with hg | ⟨-, hall⟩
    · exact hg
    · rw [show T.leafHash (L []) = hashVec T.digest T.leafRoot (L []) from rfl,
        hashVec_const_of_gate T.leafRoot (L []) hall] at hp
      obtain ⟨e, he, rfl⟩ := List.mem_map.mp hp
      exact absurd rfl (hall e he).2
  | succ h ih =>
    intro L hL
    have hkids := fun i => ih (fun pos => L (i :: pos)) fun pos => hL (i :: pos)
    have hg := hashVec_gate (κ := κ) (u := u) hG T.nodeRoot hd hdr
      (flat fun i => T.rootOn (gate (fun s => T.CleanCall κ Ls s ∧ s ≠ p) κ star u) h
        fun pos => L (i :: pos))
    refine ⟨hg.imp_right fun h => h.1, ?_⟩
    rintro ⟨pos, hlen, hp⟩
    match pos, hlen with
    | [], hlen => simp at hlen
    | i :: pos, hlen =>
      have hi := (hkids i).2 ⟨pos, by simpa using hlen, hp⟩
      rcases hg with hg | ⟨-, hall⟩
      · exact hg
      · exfalso
        obtain ⟨B₁, htr, -, hB⟩ := hashVec_single
          (gate (fun s => T.CleanCall κ Ls s ∧ s ≠ p) κ star u) T.nodeRoot hd hdr hnode
          (flat fun i => T.rootOn (gate (fun s => T.CleanCall κ Ls s ∧ s ≠ p) κ star u) h
            fun pos => L (i :: pos))
        have hclean : T.CleanCall κ Ls (B₁, T.nodeRoot) :=
          (hall _ (by rw [htr]; exact List.mem_singleton_self _)).1
        rcases hclean with ⟨x, -, hs⟩ | hs
        · rcases hashVec_const_cap _ T.leafRoot hd hdr _ hs with h | h
          · exact hln h.symm
          · exact hκ h.symm
        · obtain ⟨B₁', htr', -, hB'⟩ := hashVec_single
            (fun _ => ((0 : Fin r → F), κ)) T.nodeRoot hd hdr hnode
            (flat fun _ : Fin T.arity => answerDigest ((0 : Fin r → F), κ) T.digest)
          rw [show T.nodeHash (fun _ => answerDigest ((0 : Fin r → F), κ) T.digest) =
            hashVec T.digest T.nodeRoot
              (flat fun _ : Fin T.arity => answerDigest ((0 : Fin r → F), κ) T.digest) from rfl,
            htr'] at hs
          have hBB : B₁ = B₁' := by simpa using hs
          rw [hBB, hB'] at hB
          have hflat := List.ofFn_injective hB
          have hk := congrFun (congrArg unflat hflat) i
          rw [unflat_flat, unflat_flat] at hk
          exact answerDigest_clean_ne hd hdr hu (hk.trans hi)

/-- **A computation of the roots of several trees makes at least as many calls as the hashes of
their leaves make distinct calls on a constant oracle.** The trees have one shape, a node is one
call, the leaf and node capacities differ, and `κ` and `star` are two more capacities; the
constant is the zero rate at the capacity `κ`. -/
theorem card_le_of_computes_roots (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (hnode : T.arity * T.digest ≤ r) (hln : T.leafRoot ≠ T.nodeRoot) (hκ : κ ≠ T.nodeRoot)
    (hsl : star ≠ T.leafRoot) (hsn : star ≠ T.nodeRoot) (hsκ : star ≠ κ) (hu : u ≠ 0)
    {ι : Type} (h : ℕ) (L : ι → List (Fin T.arity) → T.Leaf) (P : Finset (Block F r c))
    (hP : ∀ p ∈ P, ∃ i pos, pos.length = h ∧
      p ∈ ((T.leafHash (L i pos)).trace fun _ => ((0 : Fin r → F), κ)).map Prod.fst)
    {n : ℕ} (hC : Computes n fun (O : Block F r c → Block F r c) i => T.rootOn O h (L i)) :
    P.card ≤ n := by
  classical
  refine hC.card_le_of_sensitive
    (gate (T.CleanCall κ fun x => ∃ i pos, L i pos = x) κ star u) P fun p hp => ?_
  refine ⟨(fun _ => u, star), ?_⟩
  have hup : Function.update (gate (T.CleanCall κ fun x => ∃ i pos, L i pos = x) κ star u) p
      (fun _ => u, star) =
      gate (fun s => T.CleanCall κ (fun x => ∃ i pos, L i pos = x) s ∧ s ≠ p) κ star u := by
    funext s
    by_cases hs : s = p
    · rw [hs, Function.update_self, gate_of_not p fun h => h.2 rfl]
    · rw [Function.update_of_ne hs]
      by_cases hc : T.CleanCall κ (fun x => ∃ i pos, L i pos = x) s
      · rw [gate_of s hc, gate_of s ⟨hc, hs⟩]
      · rw [gate_of_not s hc, gate_of_not s fun h => hc h.1]
  obtain ⟨i, pos, hlen, hmem⟩ := hP p hp
  intro heq
  have hi := congrFun heq i
  rw [hup, rootOn_gate_clean hd hdr h (L i) fun pos => ⟨i, pos, rfl⟩,
    (rootOn_gate_changed hd hdr hnode hln hκ hsl hsn hsκ hu p h (L i)
      fun pos => ⟨i, pos, rfl⟩).2 ⟨pos, hlen, hmem⟩] at hi
  exact answerDigest_clean_ne hd hdr hu hi.symm

/-- **A computation of a tree's root makes at least as many calls as the hashes of its leaves
make distinct calls on a constant oracle**: `card_le_of_computes_roots` at one tree. -/
theorem card_le_of_computes_rootOn (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (hnode : T.arity * T.digest ≤ r) (hln : T.leafRoot ≠ T.nodeRoot) (hκ : κ ≠ T.nodeRoot)
    (hsl : star ≠ T.leafRoot) (hsn : star ≠ T.nodeRoot) (hsκ : star ≠ κ) (hu : u ≠ 0)
    (h : ℕ) (leaves : List (Fin T.arity) → T.Leaf) (P : Finset (Block F r c))
    (hP : ∀ p ∈ P, ∃ pos, pos.length = h ∧
      p ∈ ((T.leafHash (leaves pos)).trace fun _ => ((0 : Fin r → F), κ)).map Prod.fst)
    {n : ℕ} (hC : Computes n fun O : Block F r c → Block F r c => T.rootOn O h leaves) :
    P.card ≤ n :=
  card_le_of_computes_roots hd hdr hnode hln hκ hsl hsn hsκ hu (ι := Unit) h (fun _ => leaves) P
    (fun p hp => ⟨(), hP p hp⟩) (hC.map fun g _ => g)

/-- **A computation of the commitments to `k` words of `n` rows makes at least `k n` calls**
when the rows of all the words differ in their first `r` elements. The tree's node is one call,
its leaf and node capacities differ, and the capacity has more than three values. -/
theorem le_of_computes_commits [Fintype F] [DecidableEq F] [Nontrivial F] (hd : 0 < T.digest)
    (hdr : T.digest ≤ r) (hnode : T.arity * T.digest ≤ r) (hln : T.leafRoot ≠ T.nodeRoot)
    (hcap : 3 < Fintype.card (Fin c → F)) {k n h : ℕ} (hn : n ≤ T.arity ^ h)
    (W : Fin k → Fin n → T.Leaf)
    (hW : Function.Injective fun ij : Fin k × Fin n => (List.ofFn (W ij.1 ij.2)).take r)
    {m : ℕ}
    (hC : Computes m fun (O : Block F r c → Block F r c) i => T.commit O h (W i)) :
    k * n ≤ m := by
  have hout : ∀ s : Finset (Fin c → F), s.card ≤ 3 → ∃ x, x ∉ s := fun s hs => by
    by_contra hall
    push Not at hall
    have := Finset.card_le_card (fun x _ => hall x : (Finset.univ : Finset (Fin c → F)) ⊆ s)
    rw [Finset.card_univ] at this
    omega
  obtain ⟨κ, hκ⟩ := hout {T.nodeRoot} (by simp)
  obtain ⟨star, hstar⟩ := hout {T.leafRoot, T.nodeRoot, κ}
    (Finset.card_le_three (a := T.leafRoot) (b := T.nodeRoot) (c := κ))
  simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hκ hstar
  obtain ⟨u, hu⟩ := exists_ne (0 : F)
  have hfirst := fun ij : Fin k × Fin n =>
    hashVec_first (fun _ => ((0 : Fin r → F), κ)) T.leafRoot hd hdr (W ij.1 ij.2)
  choose B hmem hB using hfirst
  have hinj : Function.Injective fun ij : Fin k × Fin n => ((B ij, T.leafRoot) : Block F r c) :=
    fun ij ij' hjj => hW (by
      have hBB : B ij = B ij' := congrArg Prod.fst hjj
      show (List.ofFn (W ij.1 ij.2)).take r = (List.ofFn (W ij'.1 ij'.2)).take r
      rw [hB ij, hB ij', hBB])
  have hcard := card_le_of_computes_roots hd hdr hnode hln hκ hstar.1 hstar.2.1 hstar.2.2 hu h
    (fun i => T.wordLeaves (W i))
    (Finset.univ.image fun ij : Fin k × Fin n => ((B ij, T.leafRoot) : Block F r c))
    (fun p hp => by
      obtain ⟨ij, -, rfl⟩ := Finset.mem_image.mp hp
      refine ⟨ij.1, digits T.arity h ij.2,
        length_digits h ij.2 (lt_of_lt_of_le ij.2.isLt hn), ?_⟩
      rw [T.wordLeaves_digits hn (W ij.1) ij.2]
      exact hmem ij) hC
  rwa [Finset.card_image_of_injective _ hinj, Finset.card_univ, Fintype.card_prod,
    Fintype.card_fin, Fintype.card_fin] at hcard

/-- **A computation of the commitment to a word whose rows differ in their first `r` elements
makes at least one call a row**: `le_of_computes_commits` at one word. -/
theorem le_of_computes_commit [Fintype F] [DecidableEq F] [Nontrivial F] (hd : 0 < T.digest)
    (hdr : T.digest ≤ r) (hnode : T.arity * T.digest ≤ r) (hln : T.leafRoot ≠ T.nodeRoot)
    (hcap : 3 < Fintype.card (Fin c → F)) {n h : ℕ} (hn : n ≤ T.arity ^ h)
    (W : Fin n → T.Leaf) (hW : Function.Injective fun j => (List.ofFn (W j)).take r) {m : ℕ}
    (hC : Computes m fun O : Block F r c → Block F r c => T.commit O h W) : n ≤ m := by
  have h := le_of_computes_commits (k := 1) hd hdr hnode hln hcap hn (fun _ => W)
    (fun ij ij' hij => Prod.ext (Subsingleton.elim _ _) (hW hij)) (hC.map fun g _ => g)
  rwa [Nat.one_mul] at h

end Lower

/-! ## Equal leaves -/

section Upper

variable {F : Type} [Add F] [Zero F] {r c : ℕ} (T : SpongeTree F c)

/-- **The root over equal leaves is computed within one leaf hash and one node hash a level.** -/
theorem computes_rootOn_const (ℓ : T.Leaf) :
    ∀ h : ℕ, Computes (Duplex.hashCalls r T.width T.digest +
        h * Duplex.hashCalls r (T.arity * T.digest) T.digest)
      fun O : Block F r c → Block F r c => T.rootOn O h fun _ => ℓ
  | 0 => by
    exact ((Computes.of (T.leafHash (r := r) ℓ)
      (queryBound_hashVec (r := r) T.digest T.leafRoot ℓ)).mono (by simp)).congr fun _ => rfl
  | h + 1 => by
    have hb := (computes_rootOn_const ℓ h).bind fun g : T.Digest =>
      Computes.of (T.nodeHash (r := r) fun _ => g)
        (queryBound_hashVec (r := r) T.digest T.nodeRoot (Duplex.flat fun _ => g))
    exact (hb.mono (by rw [Nat.succ_mul]; omega)).congr fun _ => rfl

/-- **The commitment to the zero word is computed within one leaf hash and one node hash a
level**, whatever the word's length. -/
theorem computes_commit_zero (n h : ℕ) :
    Computes (Duplex.hashCalls r T.width T.digest +
        h * Duplex.hashCalls r (T.arity * T.digest) T.digest)
      fun O : Block F r c → Block F r c => T.commit O h fun _ : Fin n => (0 : T.Leaf) :=
  (T.computes_rootOn_const 0 h).congr fun O => by
    show T.rootOn O h _ = T.rootOn O h (T.wordLeaves fun _ : Fin n => (0 : T.Leaf))
    congr 1
    funext pos
    unfold wordLeaves
    split <;> rfl

end Upper

end HashTree.SpongeTree

end ProtogaLattice.RoK
