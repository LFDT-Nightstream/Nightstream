import ProtogaLattice.Proofs.Transcript.HashTree.Extract
import Mathlib.Data.Fintype.BigOperators

/-!
# The reader's error over a uniform permutation

`Proofs.Transcript.HashTree.Extract` makes the reader right on a trace with no capacity collision
and no digest collision. Here both are counted over a uniform permutation of the sponge's states
that an adversary queries forwards and backwards, by the escape bound `card_permEscapes_le`
(`Proofs.Transcript.Duplex.PermOracle`) that also gives `capCollision_le`.

* `card_digEsc_le`, `card_treeEsc_le`: with `k` known inputs, a fresh answer has a known output's
  digest for at most `k φ` states, where `φ` bounds the states of one digest, and it has a known
  capacity or such a digest for at most `(2k + 1 + #roots) |R| + k φ`.
* `card_digestOf_eq_le`: the first `d` of `r` rate elements are a given digest on at most
  `|F|^(r - d) · |F|^c` states.
* `SpongeTree.verifyCalls`, `queryBound_pathDigestM`: checking a path of at most `H` levels calls
  the permutation at most `verifyCalls` times.
* `SpongeTree.openGame A`: the adversary `A`, which outputs a root, a leaf and a path, followed
  by the path's check, its calls forward queries. `SpongeTree.card_readTree_ne_le`: the path
  verifies and the reader, on the game's trace, returns another leaf or none on at most a
  `∑_{k < Q + verifyCalls} ((2k + 1 + #roots) |R| + k φ) / (|R||C| − k)` share of the
  permutations.

The roots are every capacity a sponge starts from on the same permutation: the two of the tree
and those of every transcript. Each costs one more known capacity at each query, the term
`#roots` above, and the queries of a transcript count in `Q`.
-/

namespace ProtogaLattice.RoK.HashTree

open Finset Equiv PermQuery

section Count

variable {R C D : Type*} [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C] [DecidableEq D]

/-- The states whose rate has a digest in `K`: at most `#K φ`, where `φ` bounds the states of
one digest. -/
theorem card_filter_dig_mem_le (dig : R → D) {φ : ℕ} (hφ : ∀ g, #{s : R × C | dig s.1 = g} ≤ φ)
    (K : Finset D) : #{s : R × C | dig s.1 ∈ K} ≤ #K * φ := by
  have hsub : (univ.filter fun s : R × C => dig s.1 ∈ K) ⊆
      K.biUnion fun g => univ.filter fun s : R × C => dig s.1 = g := by
    intro s hs
    simp only [mem_filter, mem_univ, true_and] at hs
    simp only [mem_biUnion, mem_filter, mem_univ, true_and]
    exact ⟨_, hs, rfl⟩
  calc #{s : R × C | dig s.1 ∈ K} ≤ #(K.biUnion fun g => univ.filter fun s : R × C => dig s.1 = g) :=
        card_le_card hsub
    _ ≤ ∑ g ∈ K, #{s : R × C | dig s.1 = g} := card_biUnion_le
    _ ≤ ∑ _g ∈ K, φ := sum_le_sum fun g _ => hφ g
    _ = #K * φ := by rw [sum_const, smul_eq_mul]

theorem card_digEsc_le (dig : R → D) {φ : ℕ} (hφ : ∀ g, #{s : R × C | dig s.1 = g} ≤ φ)
    (h : List ((R × C) × (R × C))) (t : PermQuery (R × C)) :
    #(digEsc dig h t) ≤ #(dom h) * φ :=
  (card_filter_dig_mem_le dig hφ _).trans
    (Nat.mul_le_mul_right _ (card_image_le.trans card_image_le))

theorem card_treeEsc_le (roots : Finset C) (dig : R → D) {φ : ℕ}
    (hφ : ∀ g, #{s : R × C | dig s.1 = g} ≤ φ) (h : List ((R × C) × (R × C)))
    (t : PermQuery (R × C)) :
    #(treeEsc roots dig h t) ≤ (2 * #(dom h) + 1 + #roots) * Fintype.card R + #(dom h) * φ :=
  (card_union_le _ _).trans (Nat.add_le_add (card_capEsc_le roots h t) (card_digEsc_le dig hφ h t))

/-- **Capacity and digest collisions.** Over a uniform permutation of `R × C`, a computation of
at most `Q` queries draws a fresh answer of a known capacity or of a known output's digest on at
most a `∑_{k<Q} ((2k + 1 + #roots) |R| + k φ) / (|R||C| − k)` share of the permutations. -/
theorem card_treeEscapes_le (roots : Finset C) (dig : R → D) {φ : ℕ}
    (hφ : ∀ g, #{s : R × C | dig s.1 = g} ≤ φ) {α : Type*}
    {A : OracleComp (PermQuery (R × C)) (R × C) α} {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Perm (R × C) | PermEscapes (treeEsc roots dig) A [] σ} : ℚ) ≤
      permEscapeSum (fun k => (2 * k + 1 + #roots) * Fintype.card R + k * φ)
        (Fintype.card (R × C)) 0 Q * (Fintype.card (R × C)).factorial :=
  card_permEscapes_le _ _ (fun h t _ => card_treeEsc_le roots dig hφ h t) hA

end Count

section Fiber

variable {F : Type*} {r c : ℕ}

theorem digestOf_apply [Zero F] {d : ℕ} (hdr : d ≤ r) (x : Fin r → F) (i : Fin d) :
    digestOf d x i = x ⟨i, by omega⟩ := by
  have hi : i.val < (List.ofFn x).length := by simp; omega
  rw [digestOf, List.getD_eq_getElem _ _ hi, List.getElem_ofFn]

/-- The first `d` of `r` rate elements are a given digest on at most `|F|^(r - d) · |F|^c` of the
sponge's states. -/
theorem card_digestOf_eq_le [Fintype F] [DecidableEq F] [Zero F] {d : ℕ} (hdr : d ≤ r)
    (g : Fin d → F) :
    #{s : Block F r c | digestOf d s.1 = g} ≤ Fintype.card F ^ (r - d) * Fintype.card F ^ c := by
  have hinj : Set.InjOn (fun s : Block F r c =>
      ((fun j : Fin (r - d) => s.1 ⟨d + j, by omega⟩, s.2) : (Fin (r - d) → F) × (Fin c → F)))
      (univ.filter fun s : Block F r c => digestOf d s.1 = g) := by
    intro s hs s' hs' he
    simp only [coe_filter, mem_univ, true_and, Set.mem_ofPred_eq] at hs hs'
    simp only [Prod.mk.injEq] at he
    refine Prod.ext (funext fun i => ?_) he.2
    by_cases hi : i.val < d
    · have h₁ := congrFun hs ⟨i, hi⟩
      have h₂ := congrFun hs' ⟨i, hi⟩
      rw [digestOf_apply hdr] at h₁ h₂
      exact h₁.trans h₂.symm
    · have := congrFun he.1 ⟨i - d, by omega⟩
      simpa [show d + (i.val - d) = i.val by omega] using this
  have h := card_le_card_of_injOn _ (fun _ _ => mem_univ _) hinj
  simpa using h

end Fiber

namespace SpongeTree

variable {F : Type*} {r c : ℕ} (T : SpongeTree F c)

/-- A root, a leaf and a path: what an adversary against the tree outputs. -/
abbrev Claim : Type _ := T.Digest × T.Leaf × List (Step T.Digest T.arity)

/-- The permutation's calls in checking a path of `H` levels at rate `r`: one leaf hash and `H`
node hashes. -/
def verifyCalls (r H : ℕ) : ℕ :=
  Duplex.hashCalls r T.width T.digest + H * Duplex.hashCalls r (T.arity * T.digest) T.digest

section Calls

variable [Add F] [Zero F]

theorem queryBound_hashVec (d : ℕ) (root : Fin c → F) {n : ℕ} (v : Fin n → F) :
    (Duplex.hashVec (r := r) d root v).QueryBound (Duplex.hashCalls r n d) := by
  have := (Duplex.queryBound_hash (r := r) root (List.ofFn v) d).map
    (f := fun out (i : Fin d) => out.getD i 0)
  rwa [List.length_ofFn] at this

theorem queryBound_pathDigestM (leaf : T.Leaf) :
    ∀ path : List (Step T.Digest T.arity),
      (T.pathDigestM (r := r) leaf path).QueryBound (T.verifyCalls r path.length)
  | [] => (queryBound_hashVec (r := r) T.digest T.leafRoot leaf).mono (by simp [verifyCalls])
  | (i, kids) :: path => by
    have h := (queryBound_pathDigestM leaf path).bind
      (OracleComp.Ensures.of_forall (fun _ => trivial) _)
      (fun g (_ : True) => queryBound_hashVec (r := r) T.digest T.nodeRoot
        (Duplex.flat (Function.update kids i g)))
    refine h.mono (le_of_eq ?_)
    simp only [verifyCalls, List.length_cons]
    ring

/-- The adversary `A`, then the check of the path it outputs, its calls forward queries. The
result is the adversary's claim and the digest its path gives its leaf. -/
def openGame (A : OracleComp (PermQuery (Block F r c)) (Block F r c) T.Claim) :
    OracleComp (PermQuery (Block F r c)) (Block F r c) (T.Claim × T.Digest) :=
  A.bind fun cl => (fun g => (cl, g)) <$> (T.pathDigestM cl.2.1 cl.2.2).mapQuery Sum.inl

theorem queryBound_openGame {A : OracleComp (PermQuery (Block F r c)) (Block F r c) T.Claim}
    {Q H : ℕ} (hA : A.QueryBound Q) (hH : A.Ensures fun cl => cl.2.2.length ≤ H) :
    (T.openGame A).QueryBound (Q + T.verifyCalls r H) :=
  hA.bind hH fun cl hcl =>
    (((T.queryBound_pathDigestM cl.2.1 cl.2.2).mono
      (Nat.add_le_add_left (Nat.mul_le_mul_right _ hcl) _)).mapQuery _).map

/-- The game's trace on `σ`: the adversary's, then the check's calls as forward queries. -/
theorem trace_openGame (A : OracleComp (PermQuery (Block F r c)) (Block F r c) T.Claim)
    (σ : Perm (Block F r c)) :
    (T.openGame A).trace (answer σ) = A.trace (answer σ) ++
      ((T.pathDigestM (A.run (answer σ)).2.1 (A.run (answer σ)).2.2).trace σ).map
        fun e => (.inl e.1, e.2) := by
  simp only [openGame, OracleComp.trace_bind, OracleComp.trace_map, OracleComp.trace_mapQuery]
  rfl

end Calls

variable [AddCommGroup F] [DecidableEq F] [Fintype F]

/-- A permutation on which the reader, on the game's trace, misses a verifying path draws a
capacity or digest collision. -/
theorem permEscapes_of_readTree_ne {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) T.Claim) {σ : Perm (Block F r c)}
    (hv : T.VerifiesOn σ (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2)
    (hne : T.readTree ((T.openGame A).trace (answer σ)) (A.run (answer σ)).1
      ((A.run (answer σ)).2.2.map Prod.fst) ≠ some (A.run (answer σ)).2.1) :
    PermEscapes (treeEsc roots (digestOf T.digest)) (T.openGame A) [] σ := by
  rw [permEscapes_iff_traceEscapes]
  by_contra hE
  refine hne (T.readTree_eq_of_verifiesOn hleaf hnode hd hdr
    (fun _ he => OracleComp.eq_of_mem_trace he) hE (fun p hp => ?_) hv)
  rw [trace_openGame, mem_known]
  exact Or.inr ⟨(.inl p.1, p.2), List.mem_append_right _ (List.mem_map_of_mem hp), rfl⟩

/-- **Extraction over a uniform permutation.** An adversary of at most `Q` forward and backward
queries outputs a root, a leaf and a path of at most `H` levels, and the path is checked. On at
most a `∑_{k < Q + verifyCalls} ((2k + 1 + #roots) |R| + k φ) / (|R||C| − k)` share of the
permutations of the sponge's states `R × C`, the path verifies and the reader, on the trace of
the adversary's queries and the check's calls, returns another leaf or none at the path's
position. Here `φ = |F|^(r - d) · |F|^c`, the states of one digest. -/
theorem card_readTree_ne_le {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) T.Claim} {Q H : ℕ}
    (hA : A.QueryBound Q) (hH : A.Ensures fun cl => cl.2.2.length ≤ H) :
    (#{σ : Perm (Block F r c) |
        T.VerifiesOn σ (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2 ∧
        T.readTree ((T.openGame A).trace (answer σ)) (A.run (answer σ)).1
          ((A.run (answer σ)).2.2.map Prod.fst) ≠ some (A.run (answer σ)).2.1} : ℚ) ≤
      permEscapeSum (fun k => (2 * k + 1 + #roots) * Fintype.card (Fin r → F) +
          k * (Fintype.card F ^ (r - T.digest) * Fintype.card F ^ c))
        (Fintype.card (Block F r c)) 0 (Q + T.verifyCalls r H) *
        (Fintype.card (Block F r c)).factorial := by
  refine le_trans ?_ (card_treeEscapes_le roots (digestOf T.digest)
    (fun g => card_digestOf_eq_le hdr g) (T.queryBound_openGame hA hH))
  exact_mod_cast card_le_card fun σ hσ => by
    simp only [mem_filter, mem_univ, true_and] at hσ ⊢
    exact T.permEscapes_of_readTree_ne hleaf hnode hd hdr A hσ.1 hσ.2

end SpongeTree

end ProtogaLattice.RoK.HashTree
