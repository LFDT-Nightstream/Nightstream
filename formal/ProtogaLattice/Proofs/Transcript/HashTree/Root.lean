import ProtogaLattice.Spec.Transcript.HashTree.Root
import ProtogaLattice.Proofs.Transcript.Code.Extract
import Mathlib.Algebra.Order.Ring.GeomSum

/-!
# Recomputing the root of a hash tree: its result, its calls and its trace

`SpongeTree.rootM` hashes every node of a tree once. It returns the tree's root, it calls the
permutation at most `rootCalls` times, and its calls hold the calls of the honest path to every
leaf, so a reader of the trace finds every leaf under the root without one path being opened.

* `OracleComp.run_collect`, `OracleComp.mem_trace_collect`, `OracleComp.queryBound_collect`:
  the results, the calls and the number of calls of computations run in order.
* `SpongeTree.run_rootM`: on `O`, `rootM` returns `rootOn O`.
* `SpongeTree.rootCalls_succ`, `SpongeTree.rootCalls_eq`: `rootCalls` one level up, and in
  closed form at arity at least two, `a^h · leaf + (a^h − 1)/(a − 1) · node`.
* `SpongeTree.queryBound_rootM`: `rootM` calls the permutation at most `rootCalls r h` times.
* `SpongeTree.mem_trace_rootM_of_openOn`: every call of the honest path to a position of the
  tree's height is a call of `rootM`.
* `SpongeTree.run_commitM`, `SpongeTree.mem_trace_commitM_of_openAt`: the same for the tree that
  holds a word.
-/

namespace ProtogaLattice.RoK

namespace OracleComp

variable {T F α : Type*}

/-- Computations run in order return each one's result. -/
theorem run_collect (O : T → F) :
    ∀ (n : ℕ) (f : Fin n → OracleComp T F α), (collect n f).run O = fun i => (f i).run O
  | 0, _ => funext fun i => i.elim0
  | n + 1, f => by
    simp only [collect, run_bind, run_pure', run_collect O n]
    funext i
    refine Fin.cases ?_ (fun j => ?_) i <;> simp

/-- The calls of computations run in order hold the calls of each. -/
theorem mem_trace_collect (O : T → F) :
    ∀ (n : ℕ) (f : Fin n → OracleComp T F α) (i : Fin n) {p : T × F},
      p ∈ (f i).trace O → p ∈ (collect n f).trace O
  | 0, _, i, _, _ => i.elim0
  | n + 1, f, i, p, hp => by
    simp only [collect, trace_bind, List.mem_append]
    revert hp
    refine Fin.cases (fun hp => Or.inl hp) (fun j hp => ?_) i
    exact Or.inr (Or.inl (mem_trace_collect O n (fun i => f i.succ) j hp))

/-- `n` computations of at most `Q` queries each, run in order, ask at most `n Q`. -/
theorem queryBound_collect {Q : ℕ} :
    ∀ (n : ℕ) (f : Fin n → OracleComp T F α), (∀ i, (f i).QueryBound Q) →
      (collect n f).QueryBound (n * Q)
  | 0, _, _ => .pure _ _
  | n + 1, f, hf => by
    have h := (hf 0).bind (Ensures.of_forall (fun _ => trivial) _) fun x (_ : True) =>
      (queryBound_collect n (fun i => f i.succ) fun i => hf i.succ).bind
        (Ensures.of_forall (fun _ => trivial) _) fun xs (_ : True) =>
          QueryBound.pure (Fin.cons x xs : Fin (n + 1) → α) 0
    exact h.mono (by rw [Nat.succ_mul]; omega)

end OracleComp

namespace HashTree.SpongeTree

variable {F : Type*} [Add F] [Zero F] {r c : ℕ} (T : SpongeTree F c)
  (O : Block F r c → Block F r c)

/-- **Recomputing the root returns the root.** On `O`, `rootM` is the root of the tree over the
hashes on `O`. -/
theorem run_rootM :
    ∀ (h : ℕ) (leaves : List (Fin T.arity) → T.Leaf),
      (T.rootM h leaves).run O = T.rootOn O h leaves
  | 0, _ => rfl
  | h + 1, leaves => by
    simp only [rootM, OracleComp.run_bind, OracleComp.run_collect, run_rootM h]
    rfl

omit [Add F] [Zero F] in
theorem rootCalls_succ (r h : ℕ) :
    T.rootCalls r (h + 1) =
      T.arity * T.rootCalls r h + Duplex.hashCalls r (T.arity * T.digest) T.digest := by
  have hsum : ∑ i ∈ Finset.range (h + 1), T.arity ^ i =
      T.arity * ∑ i ∈ Finset.range h, T.arity ^ i + 1 := by
    rw [Finset.sum_range_succ', Finset.mul_sum]
    simp [pow_succ, Nat.mul_comm]
  rw [rootCalls, rootCalls, hsum, pow_succ]
  ring

omit [Add F] [Zero F] in
/-- **The calls of recomputing a root in closed form**, at arity at least two:
`arity ^ h` leaf hashes and `(arity ^ h − 1) / (arity − 1)` node hashes. -/
theorem rootCalls_eq (ha : 2 ≤ T.arity) (r h : ℕ) :
    T.rootCalls r h = T.arity ^ h * Duplex.hashCalls r T.width T.digest +
      (T.arity ^ h - 1) / (T.arity - 1) * Duplex.hashCalls r (T.arity * T.digest) T.digest := by
  rw [rootCalls, Nat.geomSum_eq ha]

/-- **Recomputing the root of a tree of height `h` calls the permutation at most `rootCalls r h`
times**, whatever the leaves. -/
theorem queryBound_rootM :
    ∀ (h : ℕ) (leaves : List (Fin T.arity) → T.Leaf),
      (T.rootM (r := r) h leaves).QueryBound (T.rootCalls r h)
  | 0, leaves => by
    have h := queryBound_hashVec (r := r) T.digest T.leafRoot (leaves [])
    simpa [rootCalls, rootM, leafHash] using h
  | h + 1, leaves => by
    rw [rootCalls_succ]
    exact (OracleComp.queryBound_collect T.arity _ fun i =>
      queryBound_rootM h fun pos => leaves (i :: pos)).bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun kids (_ : True) =>
          queryBound_hashVec (r := r) T.digest T.nodeRoot (Duplex.flat kids)

/-- **The calls of recomputing a root hold the calls of every honest path.** Every call of the
honest path to a position of the tree's height is a call of `rootM`. -/
theorem mem_trace_rootM_of_openOn :
    ∀ (h : ℕ) (leaves : List (Fin T.arity) → T.Leaf) (pos : List (Fin T.arity)),
      pos.length = h → ∀ {p : Block F r c × Block F r c},
        p ∈ (T.pathDigestM (leaves pos) (T.openOn O h leaves pos)).trace O →
          p ∈ (T.rootM h leaves).trace O
  | 0, _, [], _, _, hp => hp
  | 0, _, _ :: _, hpos, _, _ => by simp at hpos
  | _ + 1, _, [], hpos, _, _ => by simp at hpos
  | h + 1, leaves, i :: pos, hpos, p, hp => by
    have hlen : pos.length = h := by simpa using hpos
    have hkid : (T.pathDigestM (leaves (i :: pos))
        (T.openOn O h (fun q => leaves (i :: q)) pos)).run O =
        T.rootOn O h fun q => leaves (i :: q) := by
      rw [T.run_pathDigestM]
      exact T.verifiesOn_openOn O h (fun q => leaves (i :: q)) pos hlen
    simp only [openOn, openPath, pathDigestM, OracleComp.bind_eq, OracleComp.trace_bind,
      List.mem_append] at hp
    simp only [rootM, OracleComp.trace_bind, List.mem_append, OracleComp.run_collect, run_rootM]
    rcases hp with hp | hp
    · exact Or.inl (OracleComp.mem_trace_collect O T.arity _ i
        (mem_trace_rootM_of_openOn h (fun q => leaves (i :: q)) pos hlen hp))
    · refine Or.inr ?_
      have hk := hkid
      simp only [openOn] at hk
      rw [hk] at hp
      rwa [show Function.update (fun j => root (T.leafOn O) (T.nodeOn O) h fun q => leaves (j :: q))
        i (T.rootOn O h fun q => leaves (i :: q)) =
          fun j => T.rootOn O h fun q => leaves (j :: q) from Function.update_eq_self i _] at hp

variable {n : ℕ}

/-- Recomputing a word's commitment returns the commitment. -/
theorem run_commitM (h : ℕ) (W : Fin n → T.Leaf) : (T.commitM h W).run O = T.commit O h W :=
  T.run_rootM O h _

/-- Recomputing the commitment to a word calls the permutation at most `rootCalls r h` times. -/
theorem queryBound_commitM (h : ℕ) (W : Fin n → T.Leaf) :
    (T.commitM (r := r) h W).QueryBound (T.rootCalls r h) :=
  T.queryBound_rootM h _

/-- **The calls of recomputing a commitment hold the calls of every honest opening**, in a tree
of at least as many leaves as the word has symbols. -/
theorem mem_trace_commitM_of_openAt {h : ℕ} (hn : n ≤ T.arity ^ h) (W : Fin n → T.Leaf)
    (j : Fin n) {p : Block F r c × Block F r c}
    (hp : p ∈ (T.pathDigestM (W j) (T.openAt O h W j)).trace O) :
    p ∈ (T.commitM h W).trace O := by
  rw [← T.wordLeaves_digits hn W j] at hp
  exact T.mem_trace_rootM_of_openOn O h _ _ (length_digits h j (lt_of_lt_of_le j.isLt hn)) hp

end HashTree.SpongeTree

end ProtogaLattice.RoK
