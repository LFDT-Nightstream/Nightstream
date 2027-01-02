import ProtogaLattice.Spec.Accumulation.Hash.Extract
import ProtogaLattice.Spec.Accumulation.Hash.Fields
import ProtogaLattice.Proofs.Transcript.Code.Extract
import ProtogaLattice.Proofs.Transcript.Duplex.IndexDraw

/-!
# The accumulation step compiled to a non-interactive argument over one permutation

Paper: ePrint 2025/753, Construction 10.4, with the Merkle tree and the Fiat-Shamir transcript
both DR-008's duplex sponge on one permutation
(`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1). Specification only: the proof
format, the transcript, the verifier as a computation that calls the permutation, the relaxed
decider and the words that a trace of permutation queries gives a statement.

Construction 10.4's prover absorbs `(rt₀, (µ_i))` and then squeezes the `τ_i`, and its verifier
absorbs `rt₀`, squeezes, and then absorbs `(µ_i)`. The two derive different challenges. The
order here is the order of `stepGame`: the targets `µ_i` are absorbed before the `τ_i` are
squeezed.

## The transcript

The sponge starts from the capacity `tag`. `transcriptOps` lists its operations:

1. absorb the statement (public inputs, the root of the fresh words, each old accumulator's root
   and claim) and the fresh targets `µ_i`; squeeze the **head**;
2. for each round `j` of the first sum-check, absorb the round's coefficients and squeeze `γ_j`;
3. absorb the new root, `ν₀` and `η`; squeeze the **mid**;
4. for each round `j` of the second sum-check, absorb the round's coefficients and squeeze `α_j`.

The last message `µ` is not absorbed: no challenge follows it.

## The map from the game's draws to the squeezes

A squeeze that follows an absorb starts at a full squeeze position, so it is one draw of
`Duplex.squeezed` (`Proofs.Transcript.Duplex.Squeeze`). The transcript has `2 + λ + ν` squeezes.
In the order of `transcriptOps`, with `δ` the degree of `K` over `F` (`acc.width`):

| squeeze | index | elements of `F` | draws of `stepGame` |
| --- | --- | --- | --- |
| head | `0` | `(ℓ₁ m + λ + 1) δ` | the `ℓ₁ m` coordinates of the `τ_i`, the `λ` of `τ`, and `ω` |
| first round `j` | `1 + j` | `δ` | `γ_j` |
| mid | `1 + λ` | `t + ρ δ` | the one draw of the `t` shift queries, and the `ρ` of `ξ` |
| second round `j` | `2 + λ + j` | `δ` | `α_j` |

`squeezeOn O ops` is the squeeze that ends the operations `ops`, and `challengesOn` reads squeeze
`g` from the prefix of `transcriptOps` that ends with it (`firstOps`, `secondOps`).

## Encodings

* An element of `K` is absorbed as its `δ` coordinates under `coords` (`encK`), and a challenge
  of `K` is `coords.symm` of `δ` squeezed elements (`decK`, `kAt`). `coords` is a linear
  isomorphism, so the challenge is uniform when the elements are.
* A shift query is one squeezed element `x`, read as the position `val x mod 2^ν`
  (`IndexDraw.position`) and then as the point `(binEquiv ν).symm` of the cube.
* In the head, coordinate `i` of `τ_j` is the `K`-element `j m + i`, coordinate `i` of `τ` is
  `ℓ₁ m + i`, and `ω` is `ℓ₁ m + λ`. In the mid, shift query `j` is element `j` of `F`, and
  coordinate `i` of `ξ` is the `δ` elements from `t + i δ`.

## The trees

`fresh` holds the fresh words together, a leaf the symbols of the `ℓ₁ = fresh.width` words at one
position (`freshCommit`). `acc` holds one accumulator's word, a leaf the coordinates of one
symbol (`accCommit`). The verifier opens the fresh tree and each old accumulator's tree at the
shift queries. It does not open the new accumulator's tree: `StepAccepts` reads no symbol of the
new word.

A proof carries its authentication paths as lists, so their lengths are the prover's choice. The
verifier accepts only a proof whose paths have the trees' heights (`Proof.Shaped`), and it
compares the lengths before it hashes any path: a proof of another shape is rejected after the
transcript's calls and costs no call for a tree.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

/-- The parameters of the compiled step: the two trees, the step with `ℓ₁ = fresh.width`, the
transcript's capacity `tag`, the trees' heights, the coordinates of `K` over `F`, and the value
of a field element that names a position. -/
structure CompiledStep (F K : Type) [Field F] [Field K] [Algebra F K]
    (c m κ k ν lam l₂ s t ρ : ℕ) where
  fresh : SpongeTree F c
  acc : SpongeTree F c
  step : StepParams F K m κ k ν lam fresh.width l₂ s t ρ
  tag : Fin c → F
  freshHeight : ℕ
  accHeight : ℕ
  coords : K ≃ₗ[F] acc.Leaf
  val : F → ℕ

namespace CompiledStep

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- The statement of the compiled step: the public inputs, the root of the fresh words, and the
old accumulators' instances. -/
structure Statement where
  xs : Fin Z.fresh.width → Fin κ → F
  freshRoot : Z.fresh.Digest
  olds : Fin l₂ → AccInstance Z.acc.Digest K m κ ν

/-- The proof of the compiled step: the fresh targets `µ_i`, the round messages of the two
sum-checks, `ν₀`, and for each shift query the opened row of the fresh tree and the opened row of
each old accumulator's tree, each with its authentication path. The new accumulator's instance
carries the new root, `η` and `µ`. -/
structure Proof where
  μs : Fin Z.fresh.width → K
  first : Fin lam → Fin (Z.step.roundDegree + 1) → K
  ν₀ : K
  second : Fin ν → Fin 3 → K
  freshOpen : Fin t → Z.fresh.Leaf × List (Step Z.fresh.Digest Z.fresh.arity)
  oldOpen : Fin t → Fin l₂ → Z.acc.Leaf × List (Step Z.acc.Digest Z.acc.arity)

/-! ## Encodings -/

/-- An element of `K` as its coordinates over `F`. -/
def encK (x : K) : List F :=
  List.ofFn (Z.coords x)

/-- A vector of elements of `K`, element by element. -/
def encVec {n : ℕ} (v : Fin n → K) : List F :=
  (List.ofFn v).flatMap Z.encK

/-- The element of `K` whose coordinates are the first `acc.width` elements of the list. -/
def decK (l : List F) : K :=
  Z.coords.symm fun i => l.getD i 0

/-- The `i`-th element of `K` in a list of coordinates. -/
def kAt (l : List F) (i : ℕ) : K :=
  Z.decK (l.drop (i * Z.acc.width))

/-- A claim as elements of `F`: `α`, `µ`, `τ`, `x`, `η`. -/
def encClaim (cl : Claim K m κ ν) : List F :=
  Z.encVec cl.α ++ Z.encK cl.μ ++ Z.encVec cl.τ ++ Z.encVec cl.x ++ Z.encK cl.η

/-- The statement as elements of `F`: the public inputs, the fresh root, and each old
accumulator's root and claim. -/
def encStatement (x : Z.Statement) : List F :=
  (List.ofFn x.xs).flatMap List.ofFn ++ List.ofFn x.freshRoot ++
    (List.ofFn x.olds).flatMap fun a => List.ofFn a.root ++ Z.encClaim a.claim

/-! ## The transcript -/

/-- The number of elements of the head squeeze: the `τ_i`, `τ` and `ω`. -/
def headSize : ℕ :=
  (Z.fresh.width * m + lam + 1) * Z.acc.width

/-- The number of elements of the mid squeeze: the shift queries and `ξ`. -/
def midSize : ℕ :=
  t + ρ * Z.acc.width

/-- The operations of sum-check rounds: absorb a round's message, squeeze one challenge. -/
def roundOps (msgs : List (List F)) : List (SpongeOp F) :=
  msgs.flatMap fun msg => [.absorb msg, .squeeze Z.acc.width]

/-- The operations up to the head squeeze. -/
def headOps (x : Z.Statement) (μs : Fin Z.fresh.width → K) : List (SpongeOp F) :=
  [.absorb (Z.encStatement x ++ Z.encVec μs), .squeeze Z.headSize]

/-- The operations up to the squeeze after the rounds `msgs` of the first sum-check. -/
def firstOps (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (msgs : List (Fin (Z.step.roundDegree + 1) → K)) : List (SpongeOp F) :=
  Z.headOps x μs ++ Z.roundOps (msgs.map Z.encVec)

/-- The operations up to the mid squeeze. -/
def midOps (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (first : Fin lam → Fin (Z.step.roundDegree + 1) → K) (rt : Z.acc.Digest) (ν₀ η : K) :
    List (SpongeOp F) :=
  Z.firstOps x μs (List.ofFn first) ++
    [.absorb (List.ofFn rt ++ Z.encK ν₀ ++ Z.encK η), .squeeze Z.midSize]

/-- The operations up to the squeeze after the rounds `msgs` of the second sum-check. -/
def secondOps (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (first : Fin lam → Fin (Z.step.roundDegree + 1) → K) (rt : Z.acc.Digest) (ν₀ η : K)
    (msgs : List (Fin 3 → K)) : List (SpongeOp F) :=
  Z.midOps x μs first rt ν₀ η ++ Z.roundOps (msgs.map Z.encVec)

/-- **The transcript's operations** on a statement, a new accumulator and a proof. -/
def transcriptOps (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) :
    List (SpongeOp F) :=
  Z.secondOps x π.μs π.first new.root π.ν₀ new.claim.η (List.ofFn π.second)

/-- The number of squeezes among operations. -/
def squeezeCount : List (SpongeOp F) → ℕ
  | [] => 0
  | .absorb _ :: ops => squeezeCount ops
  | .squeeze _ :: ops => squeezeCount ops + 1

/-- One operation of the sponge, keeping the elements of every squeeze so far. -/
def collectStep (acc : DState F r c × List (List F)) :
    SpongeOp F → BlockComp F r c (DState F r c × List (List F))
  | .absorb xs => (fun st => (st, acc.2)) <$> Duplex.absorb acc.1 xs
  | .squeeze n => (fun p => (p.2, acc.2 ++ [p.1])) <$> Duplex.squeeze acc.1 n

/-- The elements of every squeeze of the operations `ops` from the capacity `root`, in order. Its
calls are those of `Duplex.run root ops`. -/
def squeezesM (root : Fin c → F) (ops : List (SpongeOp F)) : BlockComp F r c (List (List F)) :=
  Prod.snd <$> ops.foldlM collectStep (Duplex.init root, [])

/-- The elements of the squeeze that ends the operations `ops`, with `O` answering the calls. -/
def squeezeOn (O : Block F r c → Block F r c) (ops : List (SpongeOp F)) : List F :=
  ((Duplex.run Z.tag ops).run O).2

/-! ## Challenges -/

/-- The head squeeze as the `τ_i`, `τ` and `ω`. -/
def decodeHead (l : List F) : (Fin Z.fresh.width → Fin m → K) × (Fin lam → K) × K :=
  (fun j i => Z.kAt l (j * m + i), fun i => Z.kAt l (Z.fresh.width * m + i),
    Z.kAt l (Z.fresh.width * m + lam))

/-- The mid squeeze as the shift queries and `ξ`. -/
def decodeMid (l : List F) : (Fin t → Fin ν → Bool) × (Fin ρ → K) :=
  (fun j => (binEquiv ν).symm (IndexDraw.position Z.val (2 ^ ν) (l.getD j 0)),
    fun i => Z.decK (l.drop (t + i * Z.acc.width)))

/-- The `τ_i` and the step's challenges from the decoded squeezes. -/
def assemble (head : (Fin Z.fresh.width → Fin m → K) × (Fin lam → K) × K) (γ : Fin lam → K)
    (mid : (Fin t → Fin ν → Bool) × (Fin ρ → K)) (α : Fin ν → K) :
    (Fin Z.fresh.width → Fin m → K) × StepChallenges K lam ν t ρ :=
  (head.1, ⟨head.2.1, head.2.2, γ, mid.1, mid.2, α⟩)

/-- **The challenges of a statement, a new accumulator and a proof** on `O`: each squeeze read
from the prefix of the transcript that ends with it. -/
def challengesOn (O : Block F r c → Block F r c) (x : Z.Statement)
    (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) :
    (Fin Z.fresh.width → Fin m → K) × StepChallenges K lam ν t ρ :=
  Z.assemble (Z.decodeHead (Z.squeezeOn O (Z.firstOps x π.μs [])))
    (fun j => Z.decK (Z.squeezeOn O (Z.firstOps x π.μs ((List.ofFn π.first).take (j + 1)))))
    (Z.decodeMid (Z.squeezeOn O (Z.secondOps x π.μs π.first new.root π.ν₀ new.claim.η [])))
    (fun j => Z.decK (Z.squeezeOn O
      (Z.secondOps x π.μs π.first new.root π.ν₀ new.claim.η ((List.ofFn π.second).take (j + 1)))))

/-- The challenges from the list of the transcript's squeezes, by index: the head at `0`, round
`j` of the first sum-check at `1 + j`, the mid at `1 + λ`, and round `j` of the second sum-check
at `2 + λ + j`. -/
def challengesOf (outs : List (List F)) :
    (Fin Z.fresh.width → Fin m → K) × StepChallenges K lam ν t ρ :=
  Z.assemble (Z.decodeHead (outs.getD 0 [])) (fun j => Z.decK (outs.getD (1 + j) []))
    (Z.decodeMid (outs.getD (1 + lam) [])) (fun j => Z.decK (outs.getD (2 + lam + j) []))

/-! ## The decision -/

/-- The `2^λ` claims of the step on a statement, at the targets `µ_i` and the `τ_i`. -/
noncomputable def claims (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (τs : Fin Z.fresh.width → Fin m → K) : (Fin lam → Bool) → Claim K m κ ν :=
  (⟨x.xs, fun _ _ => 0, fun j => (x.olds j).claim, fun _ _ => 0⟩ :
    StepInput F K m κ ν Z.fresh.width l₂).claims Z.step.system μs τs

/-- The symbols of the `2^λ` words at shift query `j`, from the opened rows: the fresh symbols
lifted to `K`, the old symbols from their coordinates, and `0` for the padding. -/
def opened (π : Z.Proof) (j : Fin t) : (Fin lam → Bool) → K :=
  padCube 0 (Fin.append (fun i => algebraMap F K ((π.freshOpen j).1 i))
    fun i => Z.coords.symm (π.oldOpen j i).1)

/-- The openings of the fresh tree that the verifier checks, each with its root. -/
def freshOpenings (x : Z.Statement) (π : Z.Proof) :
    List (Z.fresh.Digest × Z.fresh.Leaf × List (Step Z.fresh.Digest Z.fresh.arity)) :=
  List.ofFn fun j => (x.freshRoot, π.freshOpen j)

/-- The openings of the old accumulators' trees that the verifier checks, each with its root. -/
def oldOpenings (x : Z.Statement) (π : Z.Proof) :
    List (Z.acc.Digest × Z.acc.Leaf × List (Step Z.acc.Digest Z.acc.arity)) :=
  (List.finRange t).flatMap fun j => List.ofFn fun i => ((x.olds i).root, π.oldOpen j i)

/-- **The proof's paths have the trees' heights**: every opened path of the fresh tree has
`freshHeight` steps, and every opened path of an old accumulator's tree has `accHeight`. The
verifier rejects any other proof before it hashes a path. -/
def Proof.Shaped (π : Z.Proof) : Prop :=
  (∀ j, (π.freshOpen j).2.length = Z.freshHeight) ∧
    ∀ j i, (π.oldOpen j i).2.length = Z.accHeight

/-- **The verifier's decision after the openings**, at the `τ_i` and the challenges `ch`: every
opened path is a path to its shift query, the new claim is the step's output claim, and the
decision `StepAccepts` of the interactive verifier holds on the opened symbols. -/
def Decides (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof)
    (ch : (Fin Z.fresh.width → Fin m → K) × StepChallenges K lam ν t ρ) : Prop :=
  (∀ j, (π.freshOpen j).2.map Prod.fst =
      digits Z.fresh.arity Z.freshHeight (binEquiv ν (ch.2.shift j))) ∧
    (∀ j i, (π.oldOpen j i).2.map Prod.fst =
      digits Z.acc.arity Z.accHeight (binEquiv ν (ch.2.shift j))) ∧
    new.claim = outClaim (Z.claims x π.μs ch.1) ch.2.γ ch.2.α new.claim.μ new.claim.η ∧
    StepAccepts Z.step (Z.claims x π.μs ch.1)
      ⟨π.first, 0, π.ν₀, new.claim.η, π.second, new.claim.μ⟩ ch.2 (Z.opened π)

/-- **The compiled verifier accepts on `O`**: the proof's paths have the trees' heights, every
opening verifies against its root, and the decision holds at the challenges that `O` gives the
transcript. -/
def AcceptsOn (O : Block F r c → Block F r c) (x : Z.Statement)
    (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) : Prop :=
  Proof.Shaped Z π ∧ (∀ j, Z.fresh.VerifiesOn O x.freshRoot (π.freshOpen j).1 (π.freshOpen j).2) ∧
    (∀ j i, Z.acc.VerifiesOn O (x.olds i).root (π.oldOpen j i).1 (π.oldOpen j i).2) ∧
    Z.Decides x new π (Z.challengesOn O x new π)

section Verifier

variable [DecidableEq F]

/-- The check of each opening against its root, in order. -/
def opensM (T : SpongeTree F c) :
    List (T.Digest × T.Leaf × List (Step T.Digest T.arity)) → BlockComp F r c Bool
  | [] => .pure true
  | o :: os =>
    (T.pathDigestM o.2.1 o.2.2).bind fun g => (fun b => decide (g = o.1) && b) <$> opensM T os

open Classical in
/-- **The compiled verifier**, a computation whose queries are the permutation's calls: run the
transcript and keep its squeezes, reject a proof whose paths do not have the trees' heights,
check the openings of the fresh tree and of the old accumulators' trees, and decide. The lengths
are compared before any path is hashed, so the calls for the trees are those of `t` paths of
`freshHeight` steps and `t ℓ₂` paths of `accHeight` steps, or none. It accepts on `O` exactly
when `AcceptsOn O` holds (`Proofs.Accumulation.Hash.Compiled.Verifier`, `verify_run`), and its
calls are at most `verifyCalls` on every proof
(`Proofs.Accumulation.Hash.Compiled.QueryBound`, `verify_queryBound`). -/
noncomputable def verify (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν)
    (π : Z.Proof) : BlockComp F r c Bool :=
  (squeezesM Z.tag (Z.transcriptOps x new π)).bind fun outs =>
    if Proof.Shaped Z π then
      (opensM Z.fresh (Z.freshOpenings x π)).bind fun fb =>
        (opensM Z.acc (Z.oldOpenings x π)).bind fun ob =>
          .pure (fb && ob && decide (Z.Decides x new π (Z.challengesOf outs)))
    else .pure false

/-! ## The words of a trace -/

/-- The fresh words that a trace gives a root of the fresh tree: at each position the row the
reader returns, and the zero row where it returns none. -/
def readFresh (tr : List (PermQuery (Block F r c) × Block F r c)) (rt : Z.fresh.Digest) :
    Fin Z.fresh.width → (Fin ν → Bool) → F :=
  fun i p => ((Z.fresh.readWord (2 ^ ν) Z.freshHeight tr rt (binEquiv ν p)).getD 0) i

/-- The word that a trace gives a root of an accumulator's tree: at each position the symbol
whose coordinates the reader returns, and `0` where it returns none. -/
def readAcc (tr : List (PermQuery (Block F r c) × Block F r c)) (rt : Z.acc.Digest) :
    (Fin ν → Bool) → K :=
  fun p => Z.coords.symm ((Z.acc.readWord (2 ^ ν) Z.accHeight tr rt (binEquiv ν p)).getD 0)

/-- The input of `stepGame` that a trace gives a statement: the statement's public inputs and
old claims, with the words read from the trace under its roots. -/
def readInput (tr : List (PermQuery (Block F r c) × Block F r c)) (x : Z.Statement) :
    StepInput F K m κ ν Z.fresh.width l₂ :=
  ⟨x.xs, Z.readFresh tr x.freshRoot, fun j => (x.olds j).claim,
    fun j => Z.readAcc tr (x.olds j).root⟩

/-- **The outcome of `stepGame` that an accepted proof names** on the permutation `O` and the
trace `tr`: the input read from the trace, the proof's targets, the challenges that `O` gives the
transcript, the word read under the new root, and the new claim's `η` and `µ`. -/
def outcome (O : Block F r c → Block F r c) (tr : List (PermQuery (Block F r c) × Block F r c))
    (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) :
    Outcome F K m κ ν lam Z.fresh.width l₂ t ρ :=
  ⟨Z.readInput tr x, π.μs, (Z.challengesOn O x new π).1, (Z.challengesOn O x new π).2,
    Z.readAcc tr new.root, new.claim.η, new.claim.μ⟩

/-- **The relaxed decider**, relative to a trace: the claim holds of the codeword of some
message, and the word read from the trace under the root, with `0` at the positions the reader
does not return, is within the radius of that codeword. It is the hypothesis on the new
accumulator and the conclusion on each old one in `Extracts`, so it chains across steps. -/
def RelaxedAcc [DecidableEq K] (tr : List (PermQuery (Block F r c) × Block F r c))
    (a : AccInstance Z.acc.Digest K m κ ν) : Prop :=
  ∃ w : Fin k → K, a.claim.Holds Z.step.code Z.step.system (Z.step.code.encode w) ∧
    hammingDist (Z.readAcc tr a.root) (Z.step.code.encode w) ≤ Z.step.radius

end Verifier

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
