import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Count
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.QueryBound

/-!
# Target statement: knowledge soundness of the compiled step

Paper: ePrint 2025/753, Definition 10.2 and Theorem 10.3, whose proof cites three works that do
not state it. Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`CompiledTarget` is the statement a later module has to prove for the scheme of
`Spec.Accumulation.Hash.Compiled`. It is not proved here, and no declaration takes it as a
hypothesis. What this module proves is the deterministic part: where the scheme fails on a trace
with no tree escape, a path of `stepGame` that ends in the outcome the proof names has a draw in
its bad set.

The target is stated for the concrete scheme and not through a schema of schemes that play a
game, for two reasons. An accepted proof is a play of `stepGame` only on a trace with no escape of
`treeEsc` (`compiled_reaches`): with a digest collision the opened symbols need not be the
symbols the reader returns. And `Extracts` is a property of the outcome, which holds the proof's
targets, the challenges and the words read from the trace, not of the permutation, the statement,
the accumulator and a witness alone.

* `game A`: the adversary `A` followed by the compiled verifier on its output, the verifier's
  calls forward queries. `game_queryBound`: it makes at most the adversary's queries plus
  `verifyCalls r`, whatever proof the adversary outputs (`verify_queryBound`).
* `Fails C₀ ec A σ`: the verifier accepts the output of `A` on `σ`, and the outcome that the
  output names on the game's trace does not have `Extracts`. `SoundWithin`: the share of the
  permutations on which an adversary of at most `Q` queries fails.
* `game_reaches`: `compiled_reaches` on the game's trace.
* `exists_pos_of_reaches`: a play that ends in `a` is a path whose outcome is `a`.
* `fails_hits`: a failure on a trace with no tree escape gives a path of `stepGame` to the named
  outcome with a draw in its bad set. The path is not yet tied to the squeezes: that the draws on
  it are `challengesOn` holds for the path `stepGame_reaches` builds and is not stated by
  `Reaches`.
* `relaxed_of_not_fails`: off the failures, `RelaxedAcc` of the new accumulator gives fresh
  witnesses that satisfy the system and `RelaxedAcc` of every old accumulator, the conclusion of
  Definition 10.2.
* `squeezeBlocks`, `squeezeError`, `countError`: the error of the target, `Duplex.treeError`,
  the capacity collisions of `Duplex.spongeError`, and `Duplex.walkError` for each of the four
  kinds of squeeze at the number of bad lists that `Count` proves for it.
* `CompiledTarget`: the target, with no hypothesis on the verifier's calls.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.Compression in
/-- A play of a game that ends in `a` is a path of the game whose outcome is `a`. -/
theorem exists_pos_of_reaches {α : Type} {g : Game α} {a : α} (h : Reaches g a) :
    ∃ p : Game.Pos g, Game.Pos.outcome g p = some a := by
  induction g with
  | pure b => exact ⟨(), congrArg some h⟩
  | draw C bad next ih =>
    obtain ⟨c, hc⟩ := h
    obtain ⟨p, hp⟩ := ih c hc
    exact ⟨some ⟨c, p⟩, hp⟩
  | recv M next ih =>
    obtain ⟨v, hv⟩ := h
    obtain ⟨p, hp⟩ := ih v hv
    exact ⟨some ⟨v, p⟩, hp⟩

namespace CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- The adversary `A`, which outputs a statement, a new accumulator and a proof, followed by the
compiled verifier on that output, its calls forward queries. -/
noncomputable def game (A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)) :
    OracleComp (PermQuery (Block F r c)) (Block F r c) Bool :=
  A.bind fun o => (Z.verify o.1 o.2.1 o.2.2).mapQuery Sum.inl

/-- **The compiled step fails** on `σ` against `A`: the verifier accepts the output of `A`, and
the outcome that the output names, on `σ` and the trace of `A` followed by the verifier, does not
have `Extracts`. -/
def Fails (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c)
      (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof))
    (σ : Perm (Block F r c)) : Prop :=
  (Z.game A).run (PermQuery.answer σ) = true ∧
    ¬ Extracts Z.step C₀ ec (Z.outcome σ ((Z.game A).trace (PermQuery.answer σ))
      (A.run (PermQuery.answer σ)).1 (A.run (PermQuery.answer σ)).2.1
      (A.run (PermQuery.answer σ)).2.2)

open Classical in
/-- Every adversary with at most `Q` queries fails on at most an `err Q` share of the
permutations of the sponge's states. -/
def SoundWithin (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)) (r : ℕ) (err : ℕ → ℝ) :
    Prop :=
  ∀ (Q : ℕ) (A : OracleComp (PermQuery (Block F r c)) (Block F r c)
      (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)), A.QueryBound Q →
    (#{σ : Perm (Block F r c) | Z.Fails C₀ ec A σ} : ℝ) / (Fintype.card (Block F r c)).factorial ≤
      err Q

variable {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)} {σ : Perm (Block F r c)}
  {roots : Finset (Fin c → F)}

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The game makes at most the adversary's queries plus `verifyCalls r`**, at a positive rate,
extension degree and mid squeeze, with no hypothesis on the proof the adversary outputs. -/
theorem game_queryBound (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize) {Q : ℕ}
    (hA : A.QueryBound Q) : (Z.game A).QueryBound (Q + Z.verifyCalls r) :=
  hA.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun o (_ : True) =>
    (Z.verify_queryBound hr hw hmid o.1 o.2.1 o.2.2).mapQuery _

/-- **An accepted output is a play of the step's game**, on the trace of the adversary followed
by the verifier, when that trace has no escape of `treeEsc` for either tree
(`compiled_reaches`). -/
theorem game_reaches (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (hfd : 0 < Z.fresh.digest)
    (hfr : Z.fresh.digest ≤ r) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) []
      ((Z.game A).trace (PermQuery.answer σ)))
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) []
      ((Z.game A).trace (PermQuery.answer σ)))
    (hacc : (Z.game A).run (PermQuery.answer σ) = true) :
    Reaches (stepGame Z.step) (some (Z.outcome σ ((Z.game A).trace (PermQuery.answer σ))
        (A.run (PermQuery.answer σ)).1 (A.run (PermQuery.answer σ)).2.1
        (A.run (PermQuery.answer σ)).2.2)) ∧
      (Z.outcome σ ((Z.game A).trace (PermQuery.answer σ)) (A.run (PermQuery.answer σ)).1
        (A.run (PermQuery.answer σ)).2.1 (A.run (PermQuery.answer σ)).2.2).newClaim Z.step =
        (A.run (PermQuery.answer σ)).2.1.claim := by
  have hσ : PermQuery.answer σ ∘ Sum.inl = (σ : Block F r c → Block F r c) := rfl
  refine Z.compiled_reaches hfl hfn hal han hfd hfr had har
    (fun e he => OracleComp.eq_of_mem_trace he) hEf hEa (fun p hp => ?_) ?_
  · rw [mem_known]
    refine Or.inr ⟨(Sum.inl p.1, p.2), ?_, rfl⟩
    rw [game, OracleComp.trace_bind, OracleComp.trace_mapQuery, hσ]
    exact List.mem_append_right _ (List.mem_map_of_mem hp)
  · rw [game, OracleComp.run_bind, OracleComp.run_mapQuery, hσ] at hacc
    exact hacc

/-- **A failure hits a bad set.** Let the step's code be the extension of `C₀`, of distance `d`
with `2 · radius < d`, and let `ec` correct its erasures. Where the compiled step fails on a
trace with no escape of `treeEsc` for either tree, some path of `stepGame` ends in the outcome
that the adversary's output names and has a draw in its bad set. -/
theorem fails_hits {d : ℕ} (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdist : HasDist (Set.range Z.step.code.encode) d) (he : 2 * Z.step.radius < d)
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hec : IsErasureCorrector (Set.range Z.step.code.encode) d ec)
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (hfd : 0 < Z.fresh.digest)
    (hfr : Z.fresh.digest ≤ r) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) []
      ((Z.game A).trace (PermQuery.answer σ)))
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) []
      ((Z.game A).trace (PermQuery.answer σ)))
    (hfails : Z.Fails C₀ ec A σ) :
    ∃ p : Game.Pos (stepGame Z.step),
      Game.Pos.outcome (stepGame Z.step) p =
        some (some (Z.outcome σ ((Z.game A).trace (PermQuery.answer σ))
          (A.run (PermQuery.answer σ)).1 (A.run (PermQuery.answer σ)).2.1
          (A.run (PermQuery.answer σ)).2.2)) ∧
      Game.Pos.Hits (stepGame Z.step) p := by
  obtain ⟨p, hp⟩ := exists_pos_of_reaches
    (Z.game_reaches hfl hfn hal han hfd hfr had har hEf hEa hfails.1).1
  refine ⟨p, hp, ?_⟩
  by_contra clean
  exact hfails.2 (Game.Avoids.outcome_of_not_hits
    (stepGame_avoids Z.step C₀ hcode hdist he hec) p _ clean hp _ rfl)

/-- **Off the failures the relaxed decider chains** (ePrint 2025/753, Definition 10.2). Where the
verifier accepts the adversary's output on a trace with no escape of `treeEsc` for either tree
and the compiled step does not fail, `RelaxedAcc` of the new accumulator on that trace gives
fresh witnesses over `F` that satisfy the system with the public inputs, each with its base
codeword within the radius of the fresh word read from the trace, and `RelaxedAcc` of every old
accumulator. -/
theorem relaxed_of_not_fails (C₀ : Code.LinearCode F k (2 ^ ν))
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (hfd : 0 < Z.fresh.digest)
    (hfr : Z.fresh.digest ≤ r) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) []
      ((Z.game A).trace (PermQuery.answer σ)))
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) []
      ((Z.game A).trace (PermQuery.answer σ)))
    (hacc : (Z.game A).run (PermQuery.answer σ) = true) (hfails : ¬ Z.Fails C₀ ec A σ)
    (hnew : Z.RelaxedAcc ((Z.game A).trace (PermQuery.answer σ))
      (A.run (PermQuery.answer σ)).2.1) :
    ∃ ws : Fin Z.fresh.width → Fin k → F,
      Z.step.system.FamilySat (A.run (PermQuery.answer σ)).1.xs ws ∧
      (∀ j, hammingDist (cubeWord ν (C₀.enc (ws j)))
        (Z.readFresh ((Z.game A).trace (PermQuery.answer σ))
          (A.run (PermQuery.answer σ)).1.freshRoot j) ≤ Z.step.radius) ∧
      ∀ j, Z.RelaxedAcc ((Z.game A).trace (PermQuery.answer σ))
        ((A.run (PermQuery.answer σ)).1.olds j) :=
  Z.relaxedAcc_olds_of_extracts C₀ ec (not_not.mp fun h => hfails ⟨hacc, h⟩)
    (Z.game_reaches hfl hfn hal han hfd hfr had har hEf hEa hacc).2 hnew

end CompiledStep

/-! ## The target -/

/-- The blocks of rate `r` that a squeeze of `n` elements takes. -/
def squeezeBlocks (r n : ℕ) : ℕ :=
  (n + r - 1) / r

open ProtogaLattice.RoK in
/-- `Duplex.walkError` at `N` queries for a squeeze of `n` elements of a field of `q` elements, at
rate `r` and capacity `c`, with at most `β` bad lists: the squeeze is one draw of
`squeezeBlocks r n` blocks, and its bad tuples of rates number at most `β q^(b r − n)`
(`Duplex.card_squeezeEvent_le`). -/
noncomputable def squeezeError (q r c n β N : ℕ) : ℚ :=
  Duplex.walkError (q ^ r) (q ^ c) N (squeezeBlocks r n)
    (β * q ^ (squeezeBlocks r n * r - n))

namespace CompiledStep

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- **The error of the compiled step at `N` queries**, at rate `r`, pair error `err` and `ρ₀`
capacities that sponges start from. Its terms are `Duplex.treeError` for trees of at most
`ℓ₂ + 2` roots in a transcript, the capacity collisions of `Duplex.spongeError`, and
`squeezeError` for each kind of squeeze at the number of bad lists that
`Proofs.Accumulation.Hash.Compiled.Count` proves for it: `headBound` for the head
(`card_headBad_le_headBound`), `roundBound err` for a round of the first sum-check
(`card_firstRoundBad_le`), `midBound` for the mid (`card_midBad_le_midBound`), and `2` for a
round of the second sum-check (`card_secondRoundBad_le`). -/
noncomputable def countError (r : ℕ) (err : ℚ) (ρ₀ N : ℕ) : ℚ :=
  Duplex.treeError ρ₀ (max Z.fresh.arity Z.acc.arity) (l₂ + 2) (Fintype.card F ^ c)
      (Fintype.card F ^ min Z.fresh.digest Z.acc.digest) N +
    Duplex.spongeError ρ₀ 0 (Fintype.card F ^ r) (Fintype.card F ^ c) N +
    squeezeError (Fintype.card F) r c Z.headSize Z.headBound N +
    squeezeError (Fintype.card F) r c Z.acc.width (Z.roundBound err) N +
    squeezeError (Fintype.card F) r c Z.midSize Z.midBound N +
    squeezeError (Fintype.card F) r c Z.acc.width 2 N

/-- Target statement, proved nowhere and assumed nowhere: **knowledge soundness of the compiled
step over one permutation.** Let the step's code be the extension of `C₀`, of distance `d` with
`2 · radius < d`, let `ec` correct its erasures, let the system have degree at most the declared
one, and let the pair generator have mutual correlated agreement at the radius with error
`err`, the hypotheses of `step_restore_sound`. Let the transcript's capacity differ from the
trees' four, with at most `ρ₀` capacities in all, let the rate and the mid squeeze be positive,
let a digest and a node's children of each tree fit the rate, and let the values that name
positions be distinct and below `|F|`. Then the compiled step is sound within `countError` at the
adversary's queries plus `verifyCalls r`, the queries of `game` (`game_queryBound`).

No hypothesis bounds the verifier's calls: `verify_queryBound` proves `verifyCalls r` for every
proof. The weights of the terms of `countError` are those of `v1CountError`
(`tests/V1/AccumulationCompiledV1.lean`): one `squeezeError` for each kind of squeeze, though the
transcript has `λ` rounds of the first sum-check and `ν` of the second. They are not checked. -/
def CompiledTarget (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)) (r d : ℕ) (err : ℚ)
    (ρ₀ : ℕ) : Prop :=
  Z.step.code = (C₀.extend K).onCube → HasDist (Set.range Z.step.code.encode) d →
    2 * Z.step.radius < d → IsErasureCorrector (Set.range Z.step.code.encode) d ec →
    Z.step.system.degree ≤ Z.step.degree → 0 ≤ err →
    MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K)) Z.step.radius
      err →
    #({Z.tag, Z.fresh.leafRoot, Z.fresh.nodeRoot, Z.acc.leafRoot, Z.acc.nodeRoot} :
      Finset (Fin c → F)) ≤ ρ₀ →
    Z.tag ∉ ({Z.fresh.leafRoot, Z.fresh.nodeRoot, Z.acc.leafRoot, Z.acc.nodeRoot} :
      Finset (Fin c → F)) →
    0 < r → 0 < Z.midSize →
    0 < Z.fresh.digest → Z.fresh.arity * Z.fresh.digest ≤ r →
    0 < Z.acc.digest → Z.acc.arity * Z.acc.digest ≤ r →
    Function.Injective Z.val → (∀ x, Z.val x < Fintype.card F) →
      Z.SoundWithin C₀ ec r fun N => ((Z.countError r err ρ₀ (N + Z.verifyCalls r) : ℚ) : ℝ)

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
