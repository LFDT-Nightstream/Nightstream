import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.Event
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Sound
import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Bound

/-!
# Soundness of the spot-check decider over one permutation

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R), whose
final decider this one relaxes. Paper: Chiesa and Orrù,
ePrint 2025/536, Theorem 6.2, for the shape of the bound.

The probability bound. `near_of_spotDecideM` (`Proofs.Accumulation.Hash.SpotDecider.Event`)
shows that an accepted message is near its accumulator unless the run has an escape of `spotEsc`
or visits the decider's squeeze event. This module counts the two.

* `SpotBadOn`: **the bad event of the spot-check decider inside a computation**: an escape of
  `spotEsc`, or a forward query from which the sponge squeezes a list of `spotBad`.
* `spotError`: the escape sum of `spotEscBound` plus `squeezeError` at `spotBound` bad lists.
* `card_spotBadOn_le`: **the bad event has at most a `spotError` share of the permutations**, at
  the computation's number of queries.
* `spotEscSum_le`, `spotEscRate`, `spotRate`, `spotError_le_mul`: at `N ≤ B` queries the error
  is at most `N · spotRate` at `B`: the capacity collisions, the digest events of the
  accumulators' tree and the squeeze's rate at the density of its bad lists.
* `spotDecide_sound`: **soundness of the spot-check decider.** Against an adversary of at most
  `Q` queries that outputs an accumulator and an opening, the share of the permutations on
  which the decider accepts and the accumulator's claim does not hold of a codeword within the
  radius of the word read under the root is at most `spotError` at `Q + spotCalls r` queries.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
  (D : SpotDecider F c)

/-- **The bad event of the spot-check decider inside a computation `B`**, on the permutation
`σ`: an escape of `spotEsc`, or a forward query, which the pairs before it do not answer, at a
state from which the sponge squeezes `queries` elements in `spotBad`. -/
def SpotBadOn {β : Type} (roots : Finset (Fin c → F))
    (B : OracleComp (PermQuery (Block F r c)) (Block F r c) β) (σ : Perm (Block F r c)) : Prop :=
  PermEscapes (Z.spotEsc D roots) B [] σ ∨
    PermutationVisits.visits (Duplex.squeezeEvent D.queries (Z.spotBad D roots)) B [] σ ()

/-- **The error of the spot-check decider at `N` queries**, at rate `r` and `n` roots: the
escapes of `spotEsc` (`card_spotEscapes_le`), and `squeezeError` for the decider's squeeze at the
number of bad lists `spotBound` (`card_spotBad_le`). -/
noncomputable def spotError (r n N : ℕ) : ℚ :=
  permEscapeSum (Z.spotEscBound r n) (Fintype.card F ^ r * Fintype.card F ^ c) 0 N +
    squeezeError (Fintype.card F) r c D.queries (Z.spotBound D) N

variable {Z D}

open Classical in
/-- **The bad event of the spot-check decider, counted.** For a rate and a number of positions
that are positive, a digest within the rate, and values that name positions distinct and below
`|F|`, a computation of at most `Q` forward and backward queries has the bad event on at most a
`spotError` share of the permutations. -/
theorem card_spotBadOn_le (hr : 0 < r) (hda : Z.acc.digest ≤ r) (hn : 0 < D.queries)
    (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F)
    (roots : Finset (Fin c → F)) {β : Type}
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {Q : ℕ} (hB : B.QueryBound Q) :
    (#{σ : Perm (Block F r c) | Z.SpotBadOn D roots B σ} : ℚ) ≤
      Z.spotError D r #roots Q * (Fintype.card (Block F r c)).factorial := by
  have hfact : (0 : ℚ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have hesc := card_spotEscapes_le (Z := Z) (D := D) hr hda roots hB
  have hcard : permEscapeSum (Z.spotEscBound r #roots) (Fintype.card (Block F r c)) 0 Q =
      permEscapeSum (Z.spotEscBound r #roots) (Fintype.card F ^ r * Fintype.card F ^ c) 0 Q := by
    simp
  rw [hcard] at hesc
  have hvis := Duplex.walkError_bounds_of_pos (squeezeBlocks r D.queries) D.queries
    (Z.spotBound D) (squeezeBlocks_pos hr hn) (le_squeezeBlocks_mul hr D.queries)
    (Z.spotBad D roots) (card_spotBad_le hr hval hlt roots) hB
  have hvis' : (#{σ : Perm (Block F r c) | PermutationVisits.visits
      (Duplex.squeezeEvent D.queries (Z.spotBad D roots)) B [] σ ()} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      squeezeError (Fintype.card F) r c D.queries (Z.spotBound D) Q := by
    simpa [squeezeError] using hvis
  rw [div_le_iff₀ hfact] at hvis'
  have hsub : (univ.filter fun σ : Perm (Block F r c) => Z.SpotBadOn D roots B σ) ⊆
      (univ.filter fun σ : Perm (Block F r c) => PermEscapes (Z.spotEsc D roots) B [] σ) ∪
        univ.filter fun σ : Perm (Block F r c) => PermutationVisits.visits
          (Duplex.squeezeEvent D.queries (Z.spotBad D roots)) B [] σ () := by
    intro σ hσ
    have h : Z.SpotBadOn D roots B σ := (mem_filter.mp hσ).2
    simp only [mem_union, mem_filter, mem_univ, true_and]
    exact h
  have hq : (#{σ : Perm (Block F r c) | Z.SpotBadOn D roots B σ} : ℚ) ≤ _ :=
    Nat.cast_le.mpr ((card_le_card hsub).trans (card_union_le _ _))
  push_cast at hq
  have hconv : (#{σ : Equiv.Perm (Block F r c) | PermEscapes (Z.spotEsc D roots) B [] σ} : ℚ) =
      #{σ : Perm (Block F r c) | PermEscapes (Z.spotEsc D roots) B [] σ} := by
    congr
  rw [spotError, add_mul]
  linarith

/-! ## The error in closed form -/

omit [DecidableEq F] [DecidableEq K] in
/-- **The escapes of the spot-check decider in closed form.** With `N` at most the rates, at
least two capacities and a digest within the rate, the escape sum of `spotEscBound` at `n`
roots is at most the capacity collisions `(N² + n N)/(|F|^c − 1)` plus the digest events
`(α N (N − 1) + 2 β N)/|F|^digest` of the accumulators' tree. -/
theorem spotEscSum_le (n : ℕ) {N : ℕ} (hN : N ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) (har : Z.acc.digest ≤ r) :
    permEscapeSum (Z.spotEscBound r n) (Fintype.card F ^ r * Fintype.card F ^ c) 0 N ≤
      ((N ^ 2 + n * N : ℕ) : ℚ) / (Fintype.card F ^ c - 1 : ℕ) +
        (((Z.acc.arity + 2) * (N * (N - 1)) + 2 * (Z.acc.arity + 1) * N : ℕ) : ℚ) /
          (Fintype.card F ^ Z.acc.digest : ℕ) := by
  have hq : 0 < Fintype.card F := Fintype.card_pos
  have hsplit : Z.spotEscBound r n = fun k =>
      (2 * k + 1 + n) * Fintype.card F ^ r +
        ((Z.acc.arity + 2) * k + (Z.acc.arity + 1)) *
          (Fintype.card F ^ (r - Z.acc.digest) * Fintype.card F ^ c) := by
    funext k
    simp only [spotEscBound, Fintype.card_fun, Fintype.card_fin]
    ring
  rw [hsplit]
  exact permEscapeSum_digest_le (Rr := Fintype.card F ^ r) (Cc := Fintype.card F ^ c) n
    (Z.acc.arity + 2) (Z.acc.arity + 1) (SpongeTree.digest_fiber_mul (F := F) (c := c) har) hN hC
    (Nat.pow_pos hq)

variable (Z) in
/-- The rate per query of the escapes of the spot-check decider at `B` queries and `n` roots. -/
def spotEscRate (n B : ℕ) : ℚ :=
  ((B + n : ℕ) : ℚ) / (Fintype.card F ^ c - 1 : ℕ) +
    (((Z.acc.arity + 2) * B + 2 * (Z.acc.arity + 1) : ℕ) : ℚ) /
      (Fintype.card F ^ Z.acc.digest : ℕ)

variable (Z D) in
/-- **The rate per query of `spotError` at `B` queries and `n` roots**, for bad lists of density
at most `δ` in the decider's squeeze. -/
noncomputable def spotRate (r n : ℕ) (δ : ℚ) (B : ℕ) : ℚ :=
  Z.spotEscRate n B + squeezeRate (Fintype.card F) r c D.queries δ B

omit [DecidableEq F] [DecidableEq K] in
/-- **The error of the spot-check decider is linear in the queries.** At `N ≤ B` queries, with
`B` at most the rates, at least two capacities, a digest within the rate, `spotBound` at
density at most `δ` and room for the squeeze's blocks, `spotError` is at most `N · spotRate` at
`B`. -/
theorem spotError_le_mul (n : ℕ) {N B : ℕ} (hN : N ≤ B) (hB : B ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) (hr : 0 < r) (har : Z.acc.digest ≤ r) {δ : ℚ}
    (hδ : (Z.spotBound D : ℚ) ≤ δ * (Fintype.card F : ℚ) ^ D.queries)
    (hroom : squeezeBlocks r D.queries * (B + squeezeBlocks r D.queries) <
      Fintype.card F ^ r * Fintype.card F ^ c) :
    Z.spotError D r n N ≤ N * Z.spotRate D r n δ B := by
  have hq : 0 < Fintype.card F := Fintype.card_pos
  have hcap : ((N ^ 2 + n * N : ℕ) : ℚ) / (Fintype.card F ^ c - 1 : ℕ) ≤
      N * (((B + n : ℕ) : ℚ) / (Fintype.card F ^ c - 1 : ℕ)) := by
    rw [← mul_div_assoc]
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
    have h : N ^ 2 + n * N ≤ N * (B + n) := by
      calc N ^ 2 + n * N = N * (N + n) := by ring
        _ ≤ N * (B + n) := Nat.mul_le_mul_left _ (by omega)
    exact_mod_cast h
  have ha := quad_div_le_mul (Z.acc.arity + 2) (Z.acc.arity + 1)
    (Fintype.card F ^ Z.acc.digest) hN
  rw [spotError, spotRate, spotEscRate, mul_add, mul_add]
  exact add_le_add ((spotEscSum_le n (hN.trans hB) hC har).trans (add_le_add hcap ha))
    (squeezeError_le_mul _ r c _ _ hN hq hr hδ hroom)

/-! ## Soundness -/

open Classical in
/-- **Soundness of the spot-check decider over one permutation.** Let the roots hold the
decider's tag and the capacities of the accumulators' tree, let the rate, the digest and the
number of positions be positive, let the digest and a node's children fit the rate, and let the
values that name positions be distinct and below `|F|`. Against an adversary of at most `Q`
forward and backward queries that outputs an accumulator and an opening, the share of the
permutations on which the decider accepts and either the accumulator's claim does not hold of
the message's codeword or that codeword is farther than the radius from the word read under
the root, on the trace of the adversary followed by the decider's calls, is at most `spotError`
at `Q + spotCalls r` queries. -/
theorem spotDecide_sound {roots : Finset (Fin c → F)} (htag : D.tag ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest)
    (har : Z.acc.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r) (hr : 0 < r)
    (hn : 0 < D.queries) (hval : Function.Injective Z.val)
    (hlt : ∀ x, Z.val x < Fintype.card F)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
      (AccInstance Z.acc.Digest K m κ ν × Z.SpotOpening D)} {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Perm (Block F r c) |
        (Z.spotDecideM D (A.run (answer σ)).1 (A.run (answer σ)).2).run σ = true ∧
          ¬ ((A.run (answer σ)).1.claim.Holds Z.step.code Z.step.system
              (Z.step.code.encode (A.run (answer σ)).2.msg) ∧
            hammingDist
              (Z.readAcc ((logGame A fun o => Z.spotDecideM D o.1 o.2).trace (answer σ))
                (A.run (answer σ)).1.root)
              (Z.step.code.encode (A.run (answer σ)).2.msg) ≤ Z.step.radius)} : ℚ) ≤
      Z.spotError D r #roots (Q + Z.spotCalls D r) *
        (Fintype.card (Block F r c)).factorial := by
  have hG : (logGame A fun o => Z.spotDecideM (r := r) D o.1 o.2).QueryBound
      (Q + Z.spotCalls D r) :=
    logGame_queryBound hA fun o => Z.queryBound_spotDecideM D o.1 o.2
  refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_))
    (card_spotBadOn_le hr har hn hval hlt roots hG)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  by_contra hbad
  simp only [SpotBadOn, not_or] at hbad
  exact hσ.2 (near_of_spotDecideM htag hal han had har haa hr hn hσ.1
    (fun p hp => mem_trace_logGame (answer σ) hp) hbad.1 hbad.2)

/-- **Off its bad event an accepted accumulator has the relaxed decider's relation**, with the
opening's message as the witness: `near_of_spotDecideM` as `RelaxedAcc` on the trace of a
computation that holds the decider's calls. -/
theorem relaxedAcc_of_spotDecideM {roots : Finset (Fin c → F)} {σ : Perm (Block F r c)}
    {a : AccInstance Z.acc.Digest K m κ ν} {β : Type}
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} (htag : D.tag ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest)
    (har : Z.acc.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r) (hr : 0 < r)
    (hn : 0 < D.queries) {W : Z.SpotOpening D} (hrun : (Z.spotDecideM D a W).run σ = true)
    (hin : ∀ p ∈ (Z.spotDecideM D a W).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈ B.trace (answer σ))
    (hbad : ¬ Z.SpotBadOn D roots B σ) : Z.RelaxedAcc (B.trace (answer σ)) a := by
  simp only [SpotBadOn, not_or] at hbad
  exact ⟨W.msg, near_of_spotDecideM htag hal han had har haa hr hn hrun hin hbad.1 hbad.2⟩

open Classical in
/-- **Soundness of the spot-check decider for the relaxed decider's relation.** With the
hypotheses of `spotDecide_sound`, against an adversary of at most `Q` forward and backward
queries that outputs an accumulator and an opening, the share of the permutations on which the
decider accepts and the accumulator does not have `RelaxedAcc`, on the trace of the adversary
followed by the decider's calls, is at most `spotError` at `Q + spotCalls r` queries. -/
theorem spotDecide_relaxed {roots : Finset (Fin c → F)} (htag : D.tag ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest)
    (har : Z.acc.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r) (hr : 0 < r)
    (hn : 0 < D.queries) (hval : Function.Injective Z.val)
    (hlt : ∀ x, Z.val x < Fintype.card F)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
      (AccInstance Z.acc.Digest K m κ ν × Z.SpotOpening D)} {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Perm (Block F r c) |
        (Z.spotDecideM D (A.run (answer σ)).1 (A.run (answer σ)).2).run σ = true ∧
          ¬ Z.RelaxedAcc ((logGame A fun o => Z.spotDecideM D o.1 o.2).trace (answer σ))
            (A.run (answer σ)).1} : ℚ) ≤
      Z.spotError D r #roots (Q + Z.spotCalls D r) *
        (Fintype.card (Block F r c)).factorial := by
  refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_))
    (spotDecide_sound htag hal han had har haa hr hn hval hlt hA)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  exact ⟨hσ.1, fun h => hσ.2 ⟨_, h⟩⟩

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
