import ProtogaLattice.Spec.Transcript.HashTree.Tree
import ProtogaLattice.Proofs.Security.Oracle.Trace

/-!
# Reading a hash tree's leaves out of a trace of permutation queries

The reader of `paper/decisions/DR-041-refresh-certificate.md`, section 3, as a function of the
trace alone: it walks node hashes down from a root and reads each leaf's row, with no access to
the permutation and no rewinding. Chiesa and Orrù's BackTrack (ePrint 2025/536, section 5.2;
`Proofs.Security.Oracle.Trace`) is the step for one sponge, and `backTrack` there chooses its
chain classically. Here the search is a list.

* `chainsUpTo P root fuel s`: every backtracking chain (`BTChain`) of at most `fuel` pairs of `P`
  from the state `s` back to the capacity `root` (`mem_chainsUpTo`).
* `digestOf d x`: the first `d` elements of a rate, the digest a hash squeezes.
  `decodeVec n blocks`: the first `n` elements of the blocks, oldest first.
* `readVec P root d n g`: a vector of `n` elements whose hash from `root` has the digest `g`, read
  from the pairs `P`: a pair whose output has that digest, a chain from its input back to `root`,
  and the blocks the chain added.
* `read readLeaf readNode g pos`: the leaf at the position `pos` under the digest `g`, walking the
  nodes down. `SpongeTree.readTree T tr rt`: the partial assignment of leaves that the trace `tr`
  of forward and backward queries gives the root `rt`.
-/

namespace ProtogaLattice.RoK.HashTree

open Finset

section Chains

variable {R C : Type*} [DecidableEq C]

/-- Every backtracking chain of at most `fuel` pairs of `P` from the state `s` back to the
capacity `root`, each newest first. -/
def chainsUpTo (P : List ((R × C) × (R × C))) (root : C) :
    ℕ → R × C → List (List ((R × C) × (R × C)))
  | 0, s => if s.2 = root then [[]] else []
  | fuel + 1, s =>
    (if s.2 = root then [[]] else []) ++
      (P.filter fun p => p.2.2 = s.2).flatMap fun p =>
        (chainsUpTo P root fuel p.1).map (p :: ·)

theorem mem_chainsUpTo {P : List ((R × C) × (R × C))} {root : C} :
    ∀ {fuel : ℕ} {s : R × C} {ch : List ((R × C) × (R × C))},
      ch ∈ chainsUpTo P root fuel s ↔ BTChain {root} P s ch ∧ ch.length ≤ fuel
  | 0, s, ch => by
    cases ch with
    | nil => by_cases hs : s.2 = root <;> simp [chainsUpTo, BTChain, hs]
    | cons p ch => by_cases hs : s.2 = root <;> simp [chainsUpTo, hs]
  | fuel + 1, s, ch => by
    cases ch with
    | nil => by_cases hs : s.2 = root <;> simp [chainsUpTo, BTChain, hs]
    | cons p ch =>
      have ih := mem_chainsUpTo (P := P) (root := root) (fuel := fuel) (s := p.1) (ch := ch)
      by_cases hs : s.2 = root <;>
        simp only [chainsUpTo, hs, ↓reduceIte, List.mem_append, List.mem_singleton,
          List.mem_flatMap, List.mem_filter, List.mem_map, List.cons.injEq, decide_eq_true_eq,
          BTChain, List.length_cons, Nat.add_le_add_iff_right, reduceCtorEq, false_or,
          List.not_mem_nil] <;>
      · constructor
        · rintro ⟨p', ⟨hp', hcap⟩, ch', hch', rfl, rfl⟩
          exact ⟨⟨hp', hcap, (ih.mp hch').1⟩, (ih.mp hch').2⟩
        · rintro ⟨⟨hp, hcap, hch⟩, hlen⟩
          exact ⟨p, ⟨hp, hcap⟩, ch, ih.mpr ⟨hch, hlen⟩, rfl, rfl⟩

end Chains

section Vector

variable {F : Type*} {r c : ℕ}

/-- The first `d` elements of a rate, zero past its end: the digest a hash squeezes. -/
def digestOf [Zero F] (d : ℕ) (x : Fin r → F) : Fin d → F :=
  fun i => (List.ofFn x).getD i 0

/-- The first `n` elements of the blocks, oldest first, zero past their end. -/
def decodeVec [Zero F] (n : ℕ) (blocks : List (Fin r → F)) : Fin n → F :=
  fun i => (blocks.flatMap List.ofFn).getD i 0

/-- A vector of `n` elements whose hash from the capacity `root` has the digest `g`, read from
the pairs `P`: for a pair whose output has the digest `g`, and a chain from its input back to
`root`, the blocks the chain added. -/
def readVec [DecidableEq F] [Zero F] [Sub F] (P : List (Block F r c × Block F r c))
    (root : Fin c → F) (d n : ℕ) (g : Fin d → F) : Option (Fin n → F) :=
  ((P.filter fun p => digestOf d p.2.1 = g).flatMap fun p =>
    (chainsUpTo P root (Duplex.hashCalls r n d) p.1).map fun ch =>
      decodeVec n (chainBlocks p.1 ch).reverse).head?

end Vector

/-- The leaf at the position `pos` under the digest `g`: read each node's children on the way
down, then the leaf. -/
def read {L D : Type*} {a : ℕ} (readLeaf : D → Option L) (readNode : D → Option (Fin a → D)) :
    D → List (Fin a) → Option L
  | g, [] => readLeaf g
  | g, i :: pos => (readNode g).bind fun kids => read readLeaf readNode (kids i) pos

namespace SpongeTree

variable {F : Type*} [DecidableEq F] [Zero F] [Sub F] {r c : ℕ} (T : SpongeTree F c)

/-- The row whose leaf hash is `g`, read from the pairs `P`. -/
def readLeaf (P : List (Block F r c × Block F r c)) (g : T.Digest) : Option T.Leaf :=
  readVec P T.leafRoot T.digest T.width g

/-- The children whose node hash is `g`, read from the pairs `P`. -/
def readNode (P : List (Block F r c × Block F r c)) (g : T.Digest) :
    Option (Fin T.arity → T.Digest) :=
  (readVec P T.nodeRoot T.digest (T.arity * T.digest) g).map Duplex.unflat

/-- **The reader.** The partial assignment of leaves that a trace of forward and backward
permutation queries, oldest first, gives the root `rt`. -/
def readTree (tr : List (PermQuery (Block F r c) × Block F r c)) (rt : T.Digest) :
    List (Fin T.arity) → Option T.Leaf :=
  read (T.readLeaf (known [] tr)) (T.readNode (known [] tr)) rt

end SpongeTree

end ProtogaLattice.RoK.HashTree
