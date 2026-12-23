import ProtogaLattice.Spec.Accumulation.Hash.Compiled
import ProtogaLattice.Proofs.Transcript.Duplex.Squeeze
import ProtogaLattice.Proofs.Transcript.HashTree.StableBound

/-!
# The compiled step's path of the game, and the bad sets fixed at each squeeze

Paper: ePrint 2025/753, Theorem 10.3, whose proof cites the Fiat-Shamir step and does not state
it. Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.
Specification only. `Proofs.Accumulation.Hash.Compiled.{Path,Parse,Fixed,Event}` prove what is
said here.

## The draws of a path that are in their bad sets

`stepGame` draws its challenges one at a time, and a draw's bad set reads the earlier messages
and challenges. For given messages and challenges, the predicates below say that one of the draws
is in its bad set, grouped by the squeeze of the compiled transcript that yields the draw.

* `PointHits`, `PointsHits`: a coordinate of a point drawn by `drawPoint`, `drawPoints`.
* `HeadHits`: a draw of the head squeeze, a coordinate of a `τ_i` or of `τ`, or `ω`.
* `FirstHits`, `FirstHitAt`: a draw `γ_j` of the first sum-check, some round or round `j`.
* `MidHits`: a draw of the mid squeeze, the shift queries or a coordinate of `ξ`.
* `SumcheckHits`, `SumcheckHitAt`: a draw `α_j` of the second sum-check.
* `StepHits`: any of them.

## Stages

A `Stage` is a statement, fresh targets and the messages absorbed so far: what the transcript
has absorbed when it makes one of its squeezes. `Stage.ops` are the operations up to and
including that squeeze, `Stage.pre` those before it, and `Stage.size` its number of elements.
`Stage.Bad O w l` says that the squeezed elements `l` decode to a draw in its bad set, at the
game node that the stage's messages, the earlier squeezes on the oracle `O` and the words read
from the trace `w` give.

## At a query

`Named roots h x s` says that BackTrack on the known pairs `h` gives the state `x` the
transcript's tag and the blocks that the stage `s` adds before its squeeze. `stageBad roots n h x`
is the bad set of a squeeze of `n` elements at the state `x`: the lists of `n` elements that are
`Stage.Bad` for a stage named at `x`, with the earlier squeezes replayed on `h` (`lookup h`) and
the words read from `h` (`pairsTrace h`). It is a function of the pairs known before the query
and of the queried state, the shape that `Duplex.squeezeEvent` asks.

`freshTargets`, `accTargets` are the roots of the stages named at the queried state or at a known
input, and `compiledEsc` joins the escape sets of the two trees (`treeEsc`, `chunkEsc`) with the
states whose digest is one of those roots.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game

variable {F K : Type} [Field F] [Field K] {m κ k ν lam l₁ l₂ s t ρ r n : ℕ}

section Points

variable [Fintype K] [DecidableEq K] {V : Type*} [AddCommGroup V] [Module K V] [DecidableEq V]

/-- A coordinate of the point `γ`, drawn by `drawPoint` against the table `T`, is in its bad
set. -/
noncomputable def PointHits : (n : ℕ) → ((Fin n → Bool) → V) → (Fin n → K) → Prop
  | 0, _, _ => False
  | n + 1, T, γ => γ 0 ∈ collapseSet T ∨ PointHits n (foldHead (γ 0) T) (Fin.tail γ)

/-- A coordinate of one of the points `τs`, drawn by `drawPoints` against the tables `T`, is in
its bad set. -/
noncomputable def PointsHits :
    (l : ℕ) → (Fin l → (Fin n → Bool) → V) → (Fin l → Fin n → K) → Prop
  | 0, _, _ => False
  | l + 1, T, τs => PointHits n (T 0) (τs 0) ∨ PointsHits l (Fin.tail T) (Fin.tail τs)

end Points

section Rounds

variable [Fintype K] [DecidableEq K]

/-- A challenge of the `n` rounds of `Compression.Game.sumcheck` from the point `point` is in its
bad set, the zeros of the round's message minus the true round polynomial. -/
noncomputable def SumcheckHits (d : ℕ) (round : List K → K[X]) :
    (n : ℕ) → List K → (Fin n → Fin (d + 1) → K) → (Fin n → K) → Prop
  | 0, _, _, _ => False
  | n + 1, point, msgs, cs =>
    cs 0 ∈ zeros (coeffPoly (msgs 0) - round point) ∨
      SumcheckHits d round n (point ++ [cs 0]) (Fin.tail msgs) (Fin.tail cs)

/-- The challenge of round `j` of `Compression.Game.sumcheck` is in its bad set. -/
noncomputable def SumcheckHitAt (d : ℕ) (round : List K → K[X]) :
    (n : ℕ) → List K → (Fin n → Fin (d + 1) → K) → (Fin n → K) → ℕ → Prop
  | 0, _, _, _, _ => False
  | _ + 1, point, msgs, cs, 0 => cs 0 ∈ zeros (coeffPoly (msgs 0) - round point)
  | n + 1, point, msgs, cs, j + 1 =>
    SumcheckHitAt d round n (point ++ [cs 0]) (Fin.tail msgs) (Fin.tail cs) j

variable [Algebra F K]

/-- A challenge of the rounds of `firstRounds` from the level `L` is in its bad set `firstBad`. -/
noncomputable def FirstHits (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) :
    (r : ℕ) → Level K m κ ν r → (Fin r → Fin (P.roundDegree + 1) → K) → (Fin r → K) → Prop
  | 0, _, _, _ => False
  | r + 1, L, msgs, γ =>
    γ 0 ∈ firstBad P L (msgs 0) ∨ FirstHits P r (L.fold (γ 0)) (Fin.tail msgs) (Fin.tail γ)

/-- The challenge of round `j` of `firstRounds` from the level `L` is in its bad set. -/
noncomputable def FirstHitAt (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) :
    (r : ℕ) → Level K m κ ν r → (Fin r → Fin (P.roundDegree + 1) → K) → (Fin r → K) → ℕ → Prop
  | 0, _, _, _, _ => False
  | _ + 1, L, msgs, γ, 0 => γ 0 ∈ firstBad P L (msgs 0)
  | r + 1, L, msgs, γ, j + 1 =>
    FirstHitAt P r (L.fold (γ 0)) (Fin.tail msgs) (Fin.tail γ) j

end Rounds

section Step

variable [Algebra F K] [Fintype K] [DecidableEq K]

/-- A draw of the head squeeze is in its bad set: a coordinate of a `τ_i`, a coordinate of `τ`,
or `ω`. -/
noncomputable def HeadHits (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K)
    (τ : Fin lam → K) (ω : K) : Prop :=
  PointsHits l₁
      (fun j => P.system.rowVal (liftWord K (I.xs j))
        (nearest P.code P.radius (liftWord K (I.fresh j)))) τs ∨
    PointHits lam
      (claimGap P.system (I.claims P.system μs τs)
        (codeWitnesses P.code (candidate P.code P.radius (I.words (lam := lam))))) τ ∨
    ω ∈ pairBad (mlFold τ (claimGap P.system (I.claims P.system μs τs)
      (codeWitnesses P.code (candidate P.code P.radius (I.words (lam := lam))))))

/-- A draw of the mid squeeze is in its bad set: the shift queries, or a coordinate of `ξ`. -/
noncomputable def MidHits (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K)
    (γ : Fin lam → K) (newWord : (Fin ν → Bool) → K) (ν₀ : K) (shift : Fin t → Fin ν → Bool)
    (ξ : Fin ρ → K) : Prop :=
  shift ∈ shiftBad P.radius t (P.code.encode (nearest P.code P.radius newWord))
      (mlFold γ (I.words (lam := lam))) ∨
    PointHits ρ
      (fun i => mleVal (P.code.encode (nearest P.code P.radius newWord))
          (stepPoints P.points (I.claims P.system μs τs) γ shift i) -
        evalValues P.points ν₀ (fun j => mlFold γ fun i => I.words i (shift j)) i) ξ

/-- **A draw of the path is in its bad set.** For the input `I`, the fresh targets, the `τ_i`,
the messages `M` and the challenges `ch` of `stepGame`: a draw of the head, of a round of the
first sum-check, of the mid, or of a round of the second sum-check is in the bad set of its
node. -/
noncomputable def StepHits (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K)
    (M : StepMessages K P.roundDegree lam ν) (ch : StepChallenges K lam ν t ρ) : Prop :=
  HeadHits P I μs τs ch.τ ch.ω ∨
    FirstHits P lam (Level.start (I.claims P.system μs τs) I.words ch.τ ch.ω) M.first ch.γ ∨
    MidHits P I μs τs ch.γ M.newWord M.ν₀ ch.shift ch.ξ ∨
    SumcheckHits 2
      (secondRound ch.ξ (stepPoints P.points (I.claims P.system μs τs) ch.γ ch.shift)
        (P.code.encode (nearest P.code P.radius M.newWord))) ν [] M.second ch.α

end Step

/-- The size of the squeeze that ends the operations, and `0` if they do not end in one. -/
def lastSize (ops : List (SpongeOp F)) : ℕ :=
  match ops.getLast? with
  | some (.squeeze n) => n
  | _ => 0

/-- A trace of forward queries whose known pairs are `h`. -/
def pairsTrace {S : Type*} (h : List (S × S)) : List (PermQuery S × S) :=
  h.reverse.map fun p => (.inl p.1, p.2)

open Classical in
/-- The lists of `n` elements with the property `p`. -/
noncomputable def listSet [Fintype F] (n : ℕ) (p : List F → Prop) : Finset (List F) :=
  (univ.filter fun v : Fin n → F => p (List.ofFn v)).map ⟨List.ofFn, List.ofFn_injective⟩

namespace CompiledStep

variable [Algebra F K] {c : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- **A stage of the transcript**: the statement, the fresh targets, and the messages absorbed
when the transcript makes one of its squeezes. `first` holds the messages of the first sum-check
so far, `mid` the new root with `ν₀` and `η` once absorbed, and `second` the messages of the
second sum-check so far. -/
structure Stage where
  x : Z.Statement
  μs : Fin Z.fresh.width → K
  first : List (Fin (Z.step.roundDegree + 1) → K)
  mid : Option (Z.acc.Digest × K × K)
  second : List (Fin 3 → K)

namespace Stage

variable {Z} (st : Z.Stage)

/-- A stage that the transcript reaches: before the new root is absorbed at most `λ` messages of
the first sum-check and none of the second, and after it all `λ` and at most `ν` of the
second. -/
def Valid : Prop :=
  match st.mid with
  | none => st.first.length ≤ lam ∧ st.second = []
  | some _ => st.first.length = lam ∧ st.second.length ≤ ν

/-- The operations up to the mid squeeze, for the new root, `ν₀` and `η` in `a`. -/
def midOps (a : Z.acc.Digest × K × K) : List (SpongeOp F) :=
  Z.firstOps st.x st.μs st.first ++
    [.absorb (List.ofFn a.1 ++ Z.encK a.2.1 ++ Z.encK a.2.2), .squeeze Z.midSize]

/-- The operations up to and including the stage's squeeze. -/
def ops : List (SpongeOp F) :=
  match st.mid with
  | none => Z.firstOps st.x st.μs st.first
  | some a => st.midOps a ++ Z.roundOps (st.second.map Z.encVec)

/-- The operations before the stage's squeeze. They end with an absorb. -/
def pre : List (SpongeOp F) :=
  st.ops.dropLast

/-- The number of elements of the stage's squeeze. -/
def size : ℕ :=
  lastSize st.ops

variable {r : ℕ} (O : Block F r c → Block F r c)

/-- The `τ_i`, `τ` and `ω` that `O` gives the stage's statement and fresh targets. -/
def head : (Fin Z.fresh.width → Fin m → K) × (Fin lam → K) × K :=
  Z.decodeHead (Z.squeezeOn O (Z.firstOps st.x st.μs []))

/-- The challenge `γ_i` that `O` gives the first `i + 1` messages of the first sum-check. -/
def γ (i : ℕ) : K :=
  Z.decK (Z.squeezeOn O (Z.firstOps st.x st.μs (st.first.take (i + 1))))

/-- The shift queries and `ξ` that `O` gives the stage's messages up to `a`. -/
def midCh (a : Z.acc.Digest × K × K) : (Fin t → Fin ν → Bool) × (Fin ρ → K) :=
  Z.decodeMid (Z.squeezeOn O (st.midOps a))

/-- The challenge `α_i` that `O` gives the first `i + 1` messages of the second sum-check. -/
def α (a : Z.acc.Digest × K × K) (i : ℕ) : K :=
  Z.decK (Z.squeezeOn O (st.midOps a ++ Z.roundOps ((st.second.take (i + 1)).map Z.encVec)))

variable [DecidableEq F] [Fintype K] [DecidableEq K]

/-- **The stage's squeeze decodes to a draw in its bad set.** The node of `stepGame` is the one
that the stage's messages, the earlier squeezes on `O` and the words read from the trace `w`
under the stage's roots give. The elements `l` are read as the stage's squeeze: the head by
`decodeHead`, a round's challenge by `decK`, the mid by `decodeMid`. -/
noncomputable def Bad (w : List (PermQuery (Block F r c) × Block F r c)) (l : List F) : Prop :=
  match st.mid with
  | none =>
    match st.first with
    | [] =>
      HeadHits Z.step (Z.readInput w st.x) st.μs (Z.decodeHead l).1 (Z.decodeHead l).2.1
        (Z.decodeHead l).2.2
    | _ :: _ =>
      FirstHitAt Z.step lam
        (Level.start ((Z.readInput w st.x).claims Z.step.system st.μs (st.head O).1)
          (Z.readInput w st.x).words (st.head O).2.1 (st.head O).2.2)
        (fun i => st.first.getD i 0)
        (fun i => if (i : ℕ) + 1 < st.first.length then st.γ O i else Z.decK l)
        (st.first.length - 1)
  | some a =>
    match st.second with
    | [] =>
      MidHits Z.step (Z.readInput w st.x) st.μs (st.head O).1 (fun i : Fin lam => st.γ O i)
        (Z.readAcc w a.1) a.2.1 (Z.decodeMid l).1 (Z.decodeMid l).2
    | _ :: _ =>
      SumcheckHitAt 2
        (secondRound (st.midCh O a).2
          (stepPoints Z.step.points
            ((Z.readInput w st.x).claims Z.step.system st.μs (st.head O).1)
            (fun i : Fin lam => st.γ O i) (st.midCh O a).1)
          (Z.step.code.encode (nearest Z.step.code Z.step.radius (Z.readAcc w a.1))))
        ν [] (fun i => st.second.getD i 0)
        (fun i => if (i : ℕ) + 1 < st.second.length then st.α O a i else Z.decK l)
        (st.second.length - 1)

/-- A root of the fresh tree that the stage has absorbed. -/
def HasFreshRoot (g : Z.fresh.Digest) : Prop :=
  g = st.x.freshRoot

/-- A root of an accumulator's tree that the stage has absorbed: an old accumulator's, or the
new one. -/
def HasAccRoot (g : Z.acc.Digest) : Prop :=
  (∃ j, g = (st.x.olds j).root) ∨ ∃ a ∈ st.mid, g = a.1

end Stage

variable {r : ℕ} [DecidableEq F]

/-- **BackTrack names the stage at the state.** On the known pairs `h`, the state `x` has the
transcript's tag and the blocks that the stage adds before its squeeze. -/
def Named (roots : Finset (Fin c → F)) (h : List (Block F r c × Block F r c)) (x : Block F r c)
    (st : Z.Stage) : Prop :=
  st.Valid ∧ backTrack roots h x = .found (Z.tag, (Duplex.blocks Z.tag st.pre).reverse)

variable [Fintype F] [Fintype K] [DecidableEq K]

/-- **The bad set of a squeeze of `n` elements, fixed at the query.** For the pairs `h` known
before a query at the state `x`: the lists of `n` elements that are `Stage.Bad` for a stage of
squeeze size `n` named at `x`, with the earlier squeezes replayed on `h` and the words read from
`h`. -/
noncomputable def stageBad (roots : Finset (Fin c → F)) (n : ℕ)
    (h : List (Block F r c × Block F r c)) (x : Block F r c) : Finset (List F) :=
  listSet n fun l => ∃ st : Z.Stage, Z.Named roots h x st ∧ st.size = n ∧
    st.Bad (lookup h) (pairsTrace h) l

open Classical in
/-- The roots of the fresh tree that a stage named at the queried state or at a known input has
absorbed. -/
noncomputable def freshTargets (roots : Finset (Fin c → F))
    (h : List (Block F r c × Block F r c)) (q : PermQuery (Block F r c)) :
    Finset Z.fresh.Digest :=
  univ.filter fun g => ∃ y ∈ insert q.point (dom h), ∃ st : Z.Stage,
    Z.Named roots h y st ∧ st.HasFreshRoot g

open Classical in
/-- The roots of accumulators' trees that a stage named at the queried state or at a known input
has absorbed. -/
noncomputable def accTargets (roots : Finset (Fin c → F))
    (h : List (Block F r c × Block F r c)) (q : PermQuery (Block F r c)) :
    Finset Z.acc.Digest :=
  univ.filter fun g => ∃ y ∈ insert q.point (dom h), ∃ st : Z.Stage,
    Z.Named roots h y st ∧ st.HasAccRoot g

/-- **The escape sets of the compiled step**, apart from a squeeze in its bad set: for each tree
a known capacity or a known output's digest (`treeEsc`) and a child of a known input
(`chunkEsc`), and a digest that is a root some named stage has absorbed. -/
noncomputable def compiledEsc (roots : Finset (Fin c → F))
    (h : List (Block F r c × Block F r c)) (q : PermQuery (Block F r c)) :
    Finset (Block F r c) :=
  treeEsc roots (digestOf Z.fresh.digest) h q ∪ treeEsc roots (digestOf Z.acc.digest) h q ∪
    chunkEsc Z.fresh.arity Z.fresh.digest h q ∪ chunkEsc Z.acc.arity Z.acc.digest h q ∪
    (univ.filter fun y => digestOf Z.fresh.digest y.1 ∈ Z.freshTargets roots h q) ∪
    univ.filter fun y => digestOf Z.acc.digest y.1 ∈ Z.accTargets roots h q

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
