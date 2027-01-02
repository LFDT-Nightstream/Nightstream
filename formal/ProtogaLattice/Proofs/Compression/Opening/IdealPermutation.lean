import ProtogaLattice.Proofs.Compression.Opening.IdealLeaves
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.SimSound

/-!
# The outer transcript of the verifier with two transcripts over a uniform permutation

Decision record: `paper/decisions/DR-052-two-slot-ivc-sound.md`, section 11.

`fiat_shamir_two_transcripts` assumes the whole Fiat-Shamir step of the verifier with two
transcripts at fixed functions. Here the outer half is a theorem in the ideal-permutation
model: the outer permutation is uniform and the adversary is an oracle computation with a
bound on its forward and inverse queries.

* `readFinal`, `outerRun`, `hybridProver`: what the outer transcript reads of a byte string,
  the adversary followed by the outer verifier, and its simulator, a state-restoration
  prover with coins of the outer game.
* `HybridWins`: **the event of the hybrid game.** The outer game is played interactively up
  to the draw of the session's 4 words. The opening verifier then runs, not interactively,
  on the opening bytes of the string that the prover outputs.
* `two_transcripts_uniform_le_sim`: **the outer step.** Over a uniform outer permutation,
  the share on which the verifier with two transcripts accepts the adversary's string with
  a view in `Bad` is at most `permSlack` times the probability that the simulator wins the
  hybrid game, plus the capacity collisions of `N = Q + calls` queries. The simulator
  restores at most `D · N` times. Both numbers are derived.

What is left of the Fiat-Shamir step after this theorem is the inner step: from the hybrid
game to the committed game whose opening argument is interactive
(`OpeningInstance.IdealRow.InnerStep`).

Read: ePrint 2025/536 (Chiesa, Orrù), Theorem 6.1: the Fiat-Shamir transformation on a
duplex sponge over an ideal permutation has soundness error at most the state-restoration
soundness error of the interactive proof at `t` queries, plus `25 t² / |Σ|^c` and terms of
the codec's bias; Theorem 6.2 is the same for knowledge soundness. ePrint 2019/1261
(Holmgren): the introduction recalls that a round-by-round sound protocol is sound against
state-restoration attacks, and Theorem 3.2 proves the converse. The theorem here is the
tree's `Game.compiled_aux_checked_sim` and not a transcription of either.
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof

variable {q r c : ℕ} [NeZero q] {Key W A' : Type}

/-- **What the outer transcript reads of a byte string**: the elements of the decoded final
proof, with the string itself kept as data. A string that does not decode reads as no
element. -/
def readFinal (f : Format) (elements : FinalProof f → List (ZMod q)) (bytes : List UInt8) :
    List (ZMod q) × List UInt8 :=
  (match decode f bytes with
    | some p => elements p
    | none => [], bytes)

/-- **The adversary followed by the outer verifier**, as one computation on the outer
permutation. The game is the common shape `G` of the outer games with the path as its
result. -/
noncomputable def outerRun (f : Format) (G : Game Unit) (tag : Fin c → ZMod q)
    (cod : Codec (ZMod q) G) (elements : FinalProof f → List (ZMod q))
    (Adv : OracleComp (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c) (List UInt8)) :
    OracleComp (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c)
      (((List (ZMod q) × List UInt8) × Option (Leaf G)) × Unit) :=
  compiledAux G.leaves tag (Codec.leaves G cod) (readFinal f elements <$> Adv)
    fun _ => (OracleComp.pure () : BlockComp (ZMod q) r c Unit)

/-- **The simulator of the adversary and the outer verifier**: a state-restoration prover
with coins of the outer game that returns its path (`Game.sim`). `D` bounds the runs of
draws of the outer game. -/
noncomputable def hybridProver (f : Format) (G : Game Unit) (tag : Fin c → ZMod q)
    (cod : Codec (ZMod q) G) (elements : FinalProof f → List (ZMod q)) (D : ℕ)
    (Adv : OracleComp (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c) (List UInt8)) :
    CoinRestorer (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c) G.leaves
      ((((List (ZMod q) × List UInt8) × Option (Leaf G)) × Unit) ×
        List (Block (ZMod q) r c × Block (ZMod q) r c)) :=
  sim G.leaves (Codec.leaves G cod) tag D
    (fun b : ((List (ZMod q) × List UInt8) × Option (Leaf G)) × Unit => b.1.2)
    (outerRun f G tag cod elements Adv)

/-- **The hybrid game is won at a path of the outer game by a byte string.** The string is
within the limit and decodes as a final proof `p`, and at the path the outer game at the
opening bytes of `p` returns an accepting verdict with a view in `Bad`. The path holds the
outer messages and the outer challenges, the session's 4 words among them; the verdict is
the opening verifier's, not interactive, on the opening bytes. -/
def HybridWins (f : Format) (S : CompressedArgument.Bytes → Committed Key W A') (key : Key)
    (G : Game Unit) (same : ∀ o, G = ((S o).real key).erase) (limit : ℕ) (Bad : W → Prop)
    (bytes : List UInt8) (l : Leaf G) : Prop :=
  bytes.length ≤ limit ∧ ∃ p, decode f bytes = some p ∧
    ∃ v, Leaf.value ((S (openingBytes f p)).real key) (same (openingBytes f p) ▸ l) =
      (v, true) ∧ Bad v

/-- The outer verifier read a path at which the adversary's string wins the hybrid game. -/
private def HybridRead (f : Format) (S : CompressedArgument.Bytes → Committed Key W A')
    (key : Key) (G : Game Unit) (same : ∀ o, G = ((S o).real key).erase) (limit : ℕ)
    (Bad : W → Prop) (b : ((List (ZMod q) × List UInt8) × Option (Leaf G)) × Unit) : Prop :=
  ∃ l, b.1.2 = some l ∧ HybridWins f S key G same limit Bad b.1.1.2 l

variable {tag : Fin c → ZMod q} {roots : Finset (Fin c → ZMod q)}

open Classical in
/-- **The outer step of the verifier with two transcripts, over a uniform outer
permutation.** `S o` is the outer protocol at the opening bytes `o`, and every outer game
has the shape `G` with the codec `cod` (`same`). The adversary `Adv` asks at most `Q`
forward and inverse queries of the outer permutation and prints a byte string. With
`N = Q + calls G cod r`:

* the simulator `hybridProver` asks at most `N` queries and restores at most `D · N` times,
  where no more than `D` draws of the outer game follow one another with no message between
  them;
* the share of the permutations on which the verifier with two transcripts, with the check
  of the limit, accepts the adversary's string with a view in `Bad` is at most `permSlack`
  at `N` times the probability, over a uniform permutation and the simulator's coins, that
  the simulator wins the hybrid game (`HybridWins`), plus the capacity collisions of `N`
  queries (`Duplex.spongeError`).

The adversary has no advice about the permutation: it is one computation, fixed before the
permutation is drawn. Nothing is assumed. The opening verifier is whatever the leaf of
`S o` holds, so the statement holds for every channel. -/
theorem two_transcripts_uniform_le_sim (f : Format)
    (S : CompressedArgument.Bytes → Committed Key W A') (key : Key) (G : Game Unit)
    (same : ∀ o, G = ((S o).real key).erase) (cod : Codec (ZMod q) G)
    (elements : FinalProof f → List (ZMod q)) (limit : ℕ) {D : ℕ}
    (positive : Codec.Positive G cod) (runs : RunsLe D G 0) (hr : 0 < r) (htag : tag ∈ roots)
    {Adv : OracleComp (PermQuery (Block (ZMod q) r c)) (Block (ZMod q) r c) (List UInt8)}
    {Q : ℕ} (hA : Adv.QueryBound Q)
    (hN : Q + calls G cod r ≤ Fintype.card (ZMod q) ^ r) (hC : 2 ≤ Fintype.card (ZMod q) ^ c)
    (Bad : W → Prop) :
    (hybridProver f G tag cod elements D Adv).Asks (Q + calls G cod r) ∧
      (hybridProver f G tag cod elements D Adv).AtMost (D * (Q + calls G cod r)) ∧
      (#{σ : Perm (Block (ZMod q) r c) | ∃ v,
            withinLimit limit (twoTranscriptAccepts f S key tag
              (fun o => Codec.unerase _ (same o ▸ cod)) (PermQuery.answer σ) elements)
              (Adv.run (PermQuery.answer σ)) v ∧ Bad v} : ℝ) /
          (Fintype.card (Block (ZMod q) r c)).factorial ≤
        permSlack (Fintype.card (Block (ZMod q) r c)) (Q + calls G cod r) *
            Interaction.share (fun σ : Perm (Block (ZMod q) r c) => PermQuery.answer σ)
              ((hybridProver f G tag cod elements D Adv).erase [])
              (fun _ _ y => ∃ l, y.2 = some l ∧
                HybridWins f S key G same limit Bad y.1.1.1.1.2 l) +
          ((Duplex.spongeError #roots 0 (Fintype.card (ZMod q) ^ r)
            (Fintype.card (ZMod q) ^ c) (Q + calls G cod r) : ℚ) : ℝ) := by
  have step := compiled_aux_checked_sim (tag := tag) (roots := roots) G.leaves
    (Codec.leaves G cod) (D := D) ((positive_leaves G cod).mpr positive)
    ((runsLe_leaves G 0).mpr runs) hr htag (A := readFinal f elements <$> Adv) (Q := Q)
    (Pq := 0) hA.map
    (chk := fun _ => (OracleComp.pure () : BlockComp (ZMod q) r c Unit))
    (fun _ => .pure _ _) (fun _ => OffTag.pure ())
    (by rw [calls_leaves]; exact hN) hC
    (HybridRead f S key G same limit Bad)
  rw [calls_leaves, Nat.add_zero] at step
  obtain ⟨asks, atMost, bound⟩ := step
  refine ⟨asks, atMost, le_trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card ?_))
    (Nat.cast_nonneg _)) (bound.trans (add_le_add (mul_le_mul_of_nonneg_left
      (Interaction.share_mono _ _ ?_) (permSlack_nonneg _ _)) le_rfl))⟩
  · intro σ hσ
    obtain ⟨v, ⟨short, p, decoded, result⟩, bad⟩ := (mem_filter.mp hσ).2
    have read : (readFinal f elements <$> Adv).run (PermQuery.answer σ) =
        (elements p, Adv.run (PermQuery.answer σ)) := by
      rw [OracleComp.run_map, readFinal, decoded]
    rw [Committed.finalResult, compiledVerify, OracleComp.run_mapQuery,
      compiledRun_unerase_cast _ G (same _) cod, OracleComp.run_bind] at result
    obtain ⟨l, path, value⟩ := Option.map_eq_some_iff.mp result
    have verified : (compiledVerify G.leaves tag (Codec.leaves G cod) (elements p)).run
        (PermQuery.answer σ) = some l := by
      rw [compiledVerify, OracleComp.run_mapQuery]
      exact path
    have run : (compiledAux G.leaves tag (Codec.leaves G cod) (readFinal f elements <$> Adv)
        (fun _ => (OracleComp.pure () : BlockComp (ZMod q) r c Unit))).run
          (PermQuery.answer σ) =
        (((elements p, Adv.run (PermQuery.answer σ)), some l), ()) := by
      rw [run_compiledAux, read, verified]
    refine mem_filter.mpr ⟨mem_univ _, ?_⟩
    rw [run]
    exact ⟨rfl, l, rfl, short, p, decoded, v, value, bad⟩
  · rintro σ tr y ⟨⟨a, result, verdict⟩, ⟨l, path, wins⟩, -⟩
    exact ⟨l, by rw [result, ← verdict]; exact path, wins⟩

end ProtogaLattice.Compression
