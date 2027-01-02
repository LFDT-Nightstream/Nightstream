import ProtogaLattice.Proofs.Transcript.HashTree.Closed
import ProtogaLattice.Implementation.Transcript.HashTree
import Mathlib.Data.ZMod.Defs
import Mathlib.Algebra.Group.Pi.Basic
import tests.Meta.AxiomAudit
import tests.V1.Knowledge

/-!
# The hash tree on the sponge: completeness, the reader, and its error

The foundation of `paper/decisions/DR-041-refresh-certificate.md`, section 3: a Merkle tree on
DR-008's sponge (`Spec.Transcript.HashTree.Tree`) and a reader that recovers its leaves from a
trace of permutation queries with no rewinding (`Proofs.Transcript.HashTree.Reader`).

* `HashTreeComplete`: an honest path verifies, whatever answers the permutation's calls.
* `HashTreeReads`: on a trace of a permutation with no capacity collision and no digest collision
  that holds a verifying path's calls, the reader returns the path's leaf. `HashTreeBinding`: so
  two such paths to one position open one leaf.
* `HashTreeExtraction`: over a uniform permutation queried both ways, the share on which a path
  verifies and the reader, on the adversary's queries alone, misses its leaf.
  `V1HashTreeExtraction` is that share at v1's rate 12 and capacity 4 with three children and
  digests of four elements, and `v1HashTreeShare_small` evaluates it at `2^64` queries.
* `ToyHashTreeReads`: the hypotheses of `HashTreeReads` hold on a tree of four leaves over a
  three-round Feistel permutation of `F_251^6`, given that its honest trace has no collision,
  which a `#guard` computes with `collides` (`traceEscapes_iff_collides`).

The `#guard`s run the toy tree and a tree on Poseidon2 with DR-008's tags: an honest path
verifies, a path with a changed leaf, sibling or position does not, and the reader returns the
leaves from the honest trace.
-/

namespace ProtogaLattice.Tests.HashTree

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.Tests.Knowledge

universe u

/-- Whatever answers the permutation's calls, the honest authentication path to a position of
the tree's height verifies against the tree's root (`RoK.HashTree.SpongeTree.VerifiesOn`). -/
def HashTreeComplete : Prop :=
  ∀ (F : Type u) [Add F] [Zero F] (r c : ℕ) (T : SpongeTree F c)
    (O : Block F r c → Block F r c) (h : ℕ) (leaves : List (Fin T.arity) → T.Leaf)
    (pos : List (Fin T.arity)),
    pos.length = h →
    T.VerifiesOn O (T.rootOn O h leaves) (leaves pos) (T.openOn O h leaves pos) ∧
      (T.openOn O h leaves pos).map Prod.fst = pos

theorem hashTreeComplete : HashTreeComplete.{u} :=
  fun _ _ _ _ _ T O h leaves pos hp =>
    ⟨T.verifiesOn_openOn O h leaves pos hp, map_fst_openPath _ _ h leaves pos hp⟩

/-- The reader returns every leaf a verifying path opens. Let `tr` be a list of queries to a
permutation `σ` of the sponge's states, forwards or backwards, each with `σ`'s answer, in which no
entry that the pairs before it do not answer gets an answer whose capacity is known or whose rate
starts with the digest of a known output (`RoK.HashTree.treeEsc`), for roots that include the
tree's leaf and node capacities. If `tr` holds every call a path makes and the path verifies
against `rt`, then `RoK.HashTree.SpongeTree.readTree`, a function of `tr` and `rt` alone, returns
the path's leaf at its position. -/
def HashTreeReads : Prop :=
  ∀ (F : Type u) [AddCommGroup F] [DecidableEq F] [Fintype F] (r c : ℕ) (T : SpongeTree F c)
    (roots : Finset (Fin c → F)) (σ : Perm (Block F r c))
    (tr : List (PermQuery (Block F r c) × Block F r c)) (rt : T.Digest) (leaf : T.Leaf)
    (path : List (Step T.Digest T.arity)),
    T.leafRoot ∈ roots → T.nodeRoot ∈ roots → 0 < T.digest → T.digest ≤ r →
    (∀ e ∈ tr, e.2 = PermQuery.answer σ e.1) →
    ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr →
    (∀ p ∈ (T.pathDigestM leaf path).trace σ, p ∈ known [] tr) →
    T.VerifiesOn σ rt leaf path →
    T.readTree tr rt (path.map Prod.fst) = some leaf

theorem hashTreeReads : HashTreeReads.{u} :=
  fun _ _ _ _ _ _ T _ _ _ _ _ _ hleaf hnode hd hdr htr hE hin hv =>
    T.readTree_eq_of_verifiesOn hleaf hnode hd hdr htr hE hin hv

/-- On a trace as in `HashTreeReads`, two paths to one position that verify against one root,
with all their calls in the trace, open the same leaf. -/
def HashTreeBinding : Prop :=
  ∀ (F : Type u) [AddCommGroup F] [DecidableEq F] [Fintype F] (r c : ℕ) (T : SpongeTree F c)
    (roots : Finset (Fin c → F)) (σ : Perm (Block F r c))
    (tr : List (PermQuery (Block F r c) × Block F r c)) (rt : T.Digest) (leaf₁ leaf₂ : T.Leaf)
    (path₁ path₂ : List (Step T.Digest T.arity)),
    T.leafRoot ∈ roots → T.nodeRoot ∈ roots → 0 < T.digest → T.digest ≤ r →
    (∀ e ∈ tr, e.2 = PermQuery.answer σ e.1) →
    ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr →
    path₁.map Prod.fst = path₂.map Prod.fst →
    (∀ p ∈ (T.pathDigestM leaf₁ path₁).trace σ, p ∈ known [] tr) →
    (∀ p ∈ (T.pathDigestM leaf₂ path₂).trace σ, p ∈ known [] tr) →
    T.VerifiesOn σ rt leaf₁ path₁ → T.VerifiesOn σ rt leaf₂ path₂ → leaf₁ = leaf₂

theorem hashTreeBinding : HashTreeBinding.{u} :=
  fun _ _ _ _ _ _ T _ _ _ _ _ _ _ _ hleaf hnode hd hdr htr hE hpos hin₁ hin₂ hv₁ hv₂ =>
    T.leaf_unique_of_verifiesOn hleaf hnode hd hdr htr hE hpos hin₁ hin₂ hv₁ hv₂

/-- The reader's error over a uniform permutation. An adversary of at most `Q` forward and
backward queries to a permutation `σ` of the sponge's states outputs a root, a leaf and a path of
at most `H` levels, for a tree whose digests fit the rate and whose nodes' children fit it too.
Write `N` for `Q` plus the calls of the path's check. With `N ≤ |F|^r` and at least two
capacities, the share of the permutations on which the path verifies and the reader, on the
adversary's queries alone, returns another leaf or none at the path's position is at most
`(N² + #roots · N)/(|F|^c − 1) + (arity + 1)(N (N − 1) + 2 N)/|F|^digest`. The roots are every
capacity a sponge starts from on this permutation, the tree's two among them. -/
def HashTreeExtraction : Prop :=
  ∀ (F : Type u) [AddCommGroup F] [DecidableEq F] [Fintype F] (r c : ℕ) (T : SpongeTree F c)
    (roots : Finset (Fin c → F)) (Q H : ℕ)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) T.Claim),
    T.leafRoot ∈ roots → T.nodeRoot ∈ roots → 0 < T.digest → T.digest ≤ r →
    T.arity * T.digest ≤ r → A.QueryBound Q → (A.Ensures fun cl => cl.2.2.length ≤ H) →
    Q + T.verifyCalls r H ≤ Fintype.card F ^ r → 2 ≤ Fintype.card F ^ c →
    (#{σ : Perm (Block F r c) |
        T.VerifiesOn σ (A.run (PermQuery.answer σ)).1 (A.run (PermQuery.answer σ)).2.1
          (A.run (PermQuery.answer σ)).2.2 ∧
        T.readTree (A.trace (PermQuery.answer σ)) (A.run (PermQuery.answer σ)).1
          ((A.run (PermQuery.answer σ)).2.2.map Prod.fst) ≠
            some (A.run (PermQuery.answer σ)).2.1} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      (((Q + T.verifyCalls r H) ^ 2 + #roots * (Q + T.verifyCalls r H) : ℕ) : ℚ) /
          (Fintype.card F ^ c - 1 : ℕ) +
        (((T.arity + 1) * ((Q + T.verifyCalls r H) * (Q + T.verifyCalls r H - 1)) +
            2 * (T.arity + 1) * (Q + T.verifyCalls r H) : ℕ) : ℚ) /
          (Fintype.card F ^ T.digest : ℕ)

theorem hashTreeExtraction : HashTreeExtraction.{u} :=
  fun _ _ _ _ _ _ T _ _ _ _ hleaf hnode hd hdr har hA hH hN hC =>
    T.readTree_adversary_ne_le hleaf hnode hd hdr har hA hH hN hC

instance : NeZero Params.v1Modulus := ⟨by decide⟩

/-- `HashTreeExtraction` at v1's sponge (DR-008: rate 12 and capacity 4 over `2^64 − 59`) for a
tree of three children a node and digests of four elements, of any leaf width. With
`N = Q + verifyCalls` at most `q^12`, the share is at most
`(N² + #roots · N)/(q^4 − 1) + (4 N (N − 1) + 8 N)/q^4`. -/
def V1HashTreeExtraction : Prop :=
  ∀ (width : ℕ) (leafRoot nodeRoot : Fin 4 → Fin Params.v1Modulus)
    (roots : Finset (Fin 4 → Fin Params.v1Modulus)) (Q H : ℕ),
    let T : SpongeTree (Fin Params.v1Modulus) 4 := ⟨3, width, 4, leafRoot, nodeRoot⟩
    ∀ A : OracleComp (PermQuery V1SpongeState) V1SpongeState T.Claim,
    leafRoot ∈ roots → nodeRoot ∈ roots → A.QueryBound Q →
    (A.Ensures fun cl => cl.2.2.length ≤ H) →
    Q + T.verifyCalls 12 H ≤ Params.v1Modulus ^ 12 →
    (#{σ : Perm V1SpongeState |
        T.VerifiesOn σ (A.run (PermQuery.answer σ)).1 (A.run (PermQuery.answer σ)).2.1
          (A.run (PermQuery.answer σ)).2.2 ∧
        T.readTree (A.trace (PermQuery.answer σ)) (A.run (PermQuery.answer σ)).1
          ((A.run (PermQuery.answer σ)).2.2.map Prod.fst) ≠
            some (A.run (PermQuery.answer σ)).2.1} : ℚ) /
        (Fintype.card V1SpongeState).factorial ≤
      (((Q + T.verifyCalls 12 H) ^ 2 + #roots * (Q + T.verifyCalls 12 H) : ℕ) : ℚ) /
          (Params.v1Modulus ^ 4 - 1 : ℕ) +
        ((4 * ((Q + T.verifyCalls 12 H) * (Q + T.verifyCalls 12 H - 1)) +
            8 * (Q + T.verifyCalls 12 H) : ℕ) : ℚ) / (Params.v1Modulus ^ 4 : ℕ)

theorem v1HashTreeExtraction : V1HashTreeExtraction := by
  intro width leafRoot nodeRoot roots Q H T A hleaf hnode hA hH hN
  have hq : Fintype.card (Fin Params.v1Modulus) = Params.v1Modulus := Fintype.card_fin _
  have h := T.readTree_adversary_ne_le (r := 12) hleaf hnode (show 0 < 4 by norm_num)
    (show 4 ≤ 12 by norm_num) (show 3 * 4 ≤ 12 by norm_num)
    hA hH (by rw [hq]; exact hN) (by rw [hq, Params.v1Modulus_eq]; norm_num)
  rw [hq] at h
  exact h

/-- At `N = 2^64` queries and eight roots, v1's share of `V1HashTreeExtraction` is below
`2^-125`. -/
theorem v1HashTreeShare_small :
    (((2 ^ 64) ^ 2 + 8 * 2 ^ 64 : ℕ) : ℚ) / (Params.v1Modulus ^ 4 - 1 : ℕ) +
        ((4 * (2 ^ 64 * (2 ^ 64 - 1)) + 8 * 2 ^ 64 : ℕ) : ℚ) / (Params.v1Modulus ^ 4 : ℕ) <
      1 / 2 ^ 125 := by
  rw [Params.v1Modulus_eq]
  norm_num

/-! ## Deciding the two events -/

section Collides

variable {F : Type u} [Fintype F] [DecidableEq F] [Zero F] {r c : ℕ}

/-- `TraceEscapes` for `treeEsc`, computed on the known capacities and digests without listing the
sponge's states. -/
def collides (roots : Finset (Fin c → F)) (d : ℕ) :
    List (Block F r c × Block F r c) → List (PermQuery (Block F r c) × Block F r c) → Bool
  | _, [] => false
  | h, (t, u) :: tr =>
    (!decide (PermQuery.Known h t) &&
      (decide (u.2 ∈ knownCaps roots h t) ||
        decide (digestOf d u.1 ∈ ((dom h).image (lookup h)).image fun y => digestOf d y.1))) ||
      collides roots d (PermQuery.reveal t u :: h) tr

theorem traceEscapes_iff_collides (roots : Finset (Fin c → F)) (d : ℕ) :
    ∀ (h : List (Block F r c × Block F r c)) (tr : List (PermQuery (Block F r c) × Block F r c)),
      TraceEscapes (treeEsc roots (digestOf d)) h tr ↔ collides roots d h tr = true
  | _, [] => by simp [TraceEscapes, collides]
  | h, (t, u) :: tr => by
    simp only [TraceEscapes, collides, traceEscapes_iff_collides roots d _ tr, treeEsc, capEsc,
      digEsc, mem_union, mem_filter, mem_univ, true_and, Bool.or_eq_true, Bool.and_eq_true,
      Bool.not_eq_true', decide_eq_false_iff_not, decide_eq_true_eq]

end Collides

/-! ## A toy tree -/

/-- The toy field. -/
abbrev K := Fin 251

/-- The toy sponge's states: rate 4 and capacity 2. -/
abbrev ToyState := Block K 4 2

def capMix (x : Fin 4 → K) : Fin 2 → K :=
  fun j => x ⟨j, by omega⟩ * x ⟨j + 2, by omega⟩ + 3 * x ⟨j + 1, by omega⟩ + 7

def rateMix (y : Fin 2 → K) : Fin 4 → K :=
  fun i => y ⟨i % 2, by omega⟩ * y ⟨(i + 1) % 2, by omega⟩ + 5 * y ⟨i / 2, by omega⟩ + 11

/-- One Feistel round: add `capMix` of the rate to the capacity, then `rateMix` of the capacity
to the rate. -/
def toyRound : Perm ToyState :=
  (Equiv.prodShear (Equiv.refl _) fun x => Equiv.addRight (capMix x)).trans
    ((Equiv.prodComm _ _).trans
      ((Equiv.prodShear (Equiv.refl _) fun y => Equiv.addRight (rateMix y)).trans
        (Equiv.prodComm _ _)))

/-- The toy permutation: three rounds. -/
def toy : Perm ToyState := toyRound.trans (toyRound.trans toyRound)

/-- A state with its elements computed once. -/
def freeze (s : ToyState) : ToyState :=
  let xs := List.ofFn s.1
  let ys := List.ofFn s.2
  (fun i => xs.getD i 0, fun j => ys.getD j 0)

theorem freeze_eq (s : ToyState) : freeze s = s := by
  refine Prod.ext (funext fun i => ?_) (funext fun j => ?_)
  · have hi : i.val < (List.ofFn s.1).length := by rw [List.length_ofFn]; exact i.isLt
    simp only [freeze]
    rw [List.getD_eq_getElem _ _ hi, List.getElem_ofFn]
  · have hj : j.val < (List.ofFn s.2).length := by rw [List.length_ofFn]; exact j.isLt
    simp only [freeze]
    rw [List.getD_eq_getElem _ _ hj, List.getElem_ofFn]

/-- The toy permutation as a function that computes each round's state once. -/
def toyFn (s : ToyState) : ToyState :=
  freeze (toyRound (freeze (toyRound (freeze (toyRound s)))))

theorem toyFn_eq : toyFn = toy := by
  funext s
  simp only [toyFn, freeze_eq]
  rfl

/-- The toy tree: two children a node, rows of five elements, digests of two. -/
abbrev toyTree : SpongeTree K 2 := ⟨2, 5, 2, fun _ => 1, fun _ => 2⟩

def toyRoots : Finset (Fin 2 → K) := {toyTree.leafRoot, toyTree.nodeRoot}

def toyRows : List (Fin 5 → K) :=
  [fun i => Fin.ofNat 251 i.val, fun i => Fin.ofNat 251 (2 * i.val + 1), fun _ => 3,
    fun i => Fin.ofNat 251 (i.val * i.val + 9)]

def toyLeaves : List (Fin 2) → Fin 5 → K := ofList (fun _ => 0) toyRows

def toyPositions : List (List (Fin 2)) := [[0, 0], [0, 1], [1, 0], [1, 1]]

/-- The honest trace on `O`: the calls of every position's path, as forward queries. -/
def honestTrace (O : ToyState → ToyState) : List (PermQuery ToyState × ToyState) :=
  toyPositions.flatMap fun pos =>
    ((toyTree.pathDigestM (r := 4) (toyLeaves pos) (toyTree.openOn O 2 toyLeaves pos)).trace
      O).map fun e => (.inl e.1, e.2)

/-- The hypotheses of `HashTreeReads` hold on the toy tree over the permutation `toy`, given that
its honest trace has no collision. On the trace of the honest paths to the four positions, the
reader returns each position's row at the tree's root. -/
def ToyHashTreeReads : Prop :=
  collides toyRoots 2 [] (honestTrace toyFn) = false →
    ∀ pos ∈ toyPositions,
      toyTree.readTree (honestTrace toyFn) (toyTree.rootOn toyFn 2 toyLeaves) pos =
        some (toyLeaves pos)

theorem toyHashTreeReads : ToyHashTreeReads := by
  intro hcol pos hpos
  rw [toyFn_eq] at hcol ⊢
  have hlen : pos.length = 2 := by
    simp only [toyPositions, List.mem_cons, List.not_mem_nil, or_false] at hpos
    rcases hpos with rfl | rfl | rfl | rfl <;> rfl
  have hE : ¬ TraceEscapes (treeEsc toyRoots (digestOf toyTree.digest)) [] (honestTrace toy) := by
    rw [traceEscapes_iff_collides, hcol]
    simp
  have htr : ∀ e ∈ honestTrace toy, e.2 = PermQuery.answer toy e.1 := by
    intro e he
    simp only [honestTrace, List.mem_flatMap, List.mem_map] at he
    obtain ⟨_, _, e', he', rfl⟩ := he
    exact (OracleComp.eq_of_mem_trace he' : e'.2 = toy e'.1)
  have hread := toyTree.readTree_eq_of_verifiesOn (r := 4) (roots := toyRoots)
    (by simp [toyRoots]) (by simp [toyRoots]) (by decide) (by decide) htr hE
    (leaf := toyLeaves pos) (path := toyTree.openOn toy 2 toyLeaves pos)
    (fun p hp => mem_known.mpr (Or.inr ⟨(.inl p.1, p.2),
      List.mem_flatMap.mpr ⟨pos, hpos, List.mem_map_of_mem hp⟩, rfl⟩))
    (toyTree.verifiesOn_openOn toy 2 toyLeaves pos hlen)
  rwa [SpongeTree.openOn, map_fst_openPath _ _ 2 toyLeaves pos hlen] at hread

#guard collides toyRoots 2 [] (honestTrace toyFn) == false

#guard (honestTrace toyFn).length == 16

#guard toyPositions.map (fun pos =>
    (toyTree.readTree (honestTrace toyFn) (toyTree.rootOn toyFn 2 toyLeaves) pos).map List.ofFn) ==
  toyRows.map fun row => some (List.ofFn row)

#guard toyPositions.all fun pos =>
  decide (toyTree.VerifiesOn toyFn (toyTree.rootOn toyFn 2 toyLeaves) (toyLeaves pos)
    (toyTree.openOn toyFn 2 toyLeaves pos))

/-- The honest path to the position `[1, 0]`, whose row is the third. -/
def toyPath : List (Step (Fin 2 → K) 2) := toyTree.openOn toyFn 2 toyLeaves [1, 0]

#guard decide (toyTree.VerifiesOn toyFn (toyTree.rootOn toyFn 2 toyLeaves) (fun _ => 3) toyPath)

#guard !decide (toyTree.VerifiesOn toyFn (toyTree.rootOn toyFn 2 toyLeaves)
  (Function.update (fun _ => 3) 4 4) toyPath)

#guard !decide (toyTree.VerifiesOn toyFn (toyTree.rootOn toyFn 2 toyLeaves) (fun _ => 3)
  (toyPath.map fun st => (st.1, Function.update st.2 (1 - st.1) (st.2 (1 - st.1) + 1))))

#guard !decide (toyTree.VerifiesOn toyFn (toyTree.rootOn toyFn 2 toyLeaves) (fun _ => 3)
  (toyPath.map fun st => (1 - st.1, st.2)))

#guard (toyTree.readTree ((honestTrace toyFn).take 4) (toyTree.rootOn toyFn 2 toyLeaves) [1, 0]).isNone

/-! ## A tree on Poseidon2 with DR-008's tags -/

open ProtogaLattice.Exec in
/-- Three children a node and digests of four elements on DR-008's sponge, with rows of 13
elements, two calls a leaf. -/
abbrev v1Tree : SpongeTree (Fin Params.v1Modulus) 4 :=
  Exec.HashTree.shape Params.v1.words 3 13 4

def v1Rows : List (Fin 13 → Fin Params.v1Modulus) :=
  [fun i => Fin.ofNat _ i.val, fun i => Fin.ofNat _ (100 + i.val), fun i => Fin.ofNat _ (7 * i.val)]

def v1Leaves : List (Fin 3) → Fin 13 → Fin Params.v1Modulus := ofList (fun _ => 0) v1Rows

def v1Perm : Block (Fin Params.v1Modulus) 12 4 → Block (Fin Params.v1Modulus) 12 4 :=
  (Exec.Duplex.v1 (q := Params.v1Modulus)).permute

def v1Root : Fin 4 → Fin Params.v1Modulus :=
  let rt := List.ofFn (v1Tree.rootOn v1Perm 1 v1Leaves)
  fun i => rt.getD i 0

def v1Trace : List (PermQuery V1SpongeState × V1SpongeState) :=
  [[0], [1], [2]].flatMap fun pos : List (Fin 3) =>
    ((v1Tree.pathDigestM (r := 12) (v1Leaves pos) (v1Tree.openOn v1Perm 1 v1Leaves pos)).trace
      v1Perm).map fun e => (.inl e.1, e.2)

#guard v1Tree.leafRoot ≠ v1Tree.nodeRoot

#guard v1Trace.length == 9

#guard ([[0], [1], [2]] : List (List (Fin 3))).all fun pos =>
  decide (v1Tree.VerifiesOn v1Perm v1Root (v1Leaves pos) (v1Tree.openOn v1Perm 1 v1Leaves pos))

#guard !decide (v1Tree.VerifiesOn v1Perm v1Root (Function.update (v1Leaves [1]) 12 0)
  (v1Tree.openOn v1Perm 1 v1Leaves [1]))

#guard ([[0], [1], [2]] : List (List (Fin 3))).map (fun pos =>
    (v1Tree.readTree v1Trace v1Root pos).map List.ofFn) ==
  v1Rows.map fun row => some (List.ofFn row)

#guard collides {v1Tree.leafRoot, v1Tree.nodeRoot} 4 [] v1Trace == false

#audit_axioms ProtogaLattice.Tests.HashTree.hashTreeComplete
#audit_axioms ProtogaLattice.Tests.HashTree.hashTreeReads
#audit_axioms ProtogaLattice.Tests.HashTree.hashTreeBinding
#audit_axioms ProtogaLattice.Tests.HashTree.hashTreeExtraction
#audit_axioms ProtogaLattice.Tests.HashTree.v1HashTreeExtraction
#audit_axioms ProtogaLattice.Tests.HashTree.v1HashTreeShare_small
#audit_axioms ProtogaLattice.Tests.HashTree.traceEscapes_iff_collides
#audit_axioms ProtogaLattice.Tests.HashTree.freeze_eq
#audit_axioms ProtogaLattice.Tests.HashTree.toyFn_eq
#audit_axioms ProtogaLattice.Tests.HashTree.toyHashTreeReads

end ProtogaLattice.Tests.HashTree
