import ProtogaLattice.Proofs.Transcript.Duplex.Separation
import ProtogaLattice.Proofs.Transcript.HashTree.StableBound
import ProtogaLattice.Spec.Compression.Game.Restoration

/-!
# Target statement: the compiled scheme over one permutation

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

This module proves nothing. `CompileTarget` is the statement a later module has to prove. No
declaration takes it as a hypothesis.

The shape follows the straight-line case of Chiesa and Orrù, "A Fiat-Shamir Transformation From
Duplex Sponges" (ePrint 2025/536), Theorem 6.2, Section 6, p. 55: the error of the compiled
argument against a prover with `t` permutation queries is the state-restoration error of the
interactive protocol at `t` moves plus an additive term in `t²/|Σ|^c`, and the extractor reads
the prover's query trace and the verifier's. The state-restoration game is that of Holmgren, "On
Round-By-Round Soundness and State Restoration Attacks" (ePrint 2019/1261), Definitions 2.7 and
2.8, Section 2, p. 3; `Compression.Game.restore_sound` bounds it by the query count times the
density. Reading the committed words from the trace of tree queries follows Baweja, Mishra,
Mopuri and Shtepel, "FICS and FACS" (ePrint 2025/737), Lemma B.12, Appendix B.4, pp. 76-77, where
the tree's oracle and the challenge oracle are two independent random oracles. Here they are one
permutation, and the terms `Proofs.Transcript.Duplex.Separation.spongeEscapes_le` and
`Proofs.Transcript.HashTree.StableBound.readWord_append_ne_le` take the place of that
independence.

* `Compiled`: a verifier, a straight-line extractor that reads the query trace, and the relation
  the extracted witness has to satisfy.
* `Compiled.Fails`: the verifier accepts the adversary's output and the extracted witness is not
  in the relation.
* `Compiled.SoundWithin`: every adversary with at most `Q` queries fails on at most an `err Q`
  share of the permutations.
* `compileError`: `N ε + (N² + ρ N)/(|C| − 1) + ((a + 1) N (N − 1) + 2 (a + m) N)/|D|`.
* `CompileTarget`: for a game of density at most `ε`, the compiled scheme is sound within
  `compileError` at the adversary's queries plus the verifier's.
-/

namespace ProtogaLattice.RoK.Duplex

open Equiv Finset PermQuery

/-- A non-interactive scheme over a permutation of `S`. `verify` reads the step's public inputs,
the new accumulator and the proof. `extract` also reads the trace of the adversary's queries
followed by the verifier's and makes no query. `holds` may depend on the permutation, as a
relation on committed words does. -/
structure Compiled (S Stmt Acc Prf Wit : Type) where
  verify : Stmt → Acc → Prf → OracleComp (PermQuery S) S Bool
  extract : Stmt → Acc → Prf → List (PermQuery S × S) → Wit
  holds : Perm S → Stmt → Acc → Wit → Prop

variable {S Stmt Acc Prf Wit : Type}

/-- The verifier accepts what `A` outputs under `σ`, and the witness extracted from the trace of
`A` followed by the verifier is not in the relation. -/
def Compiled.Fails (P : Compiled S Stmt Acc Prf Wit)
    (A : OracleComp (PermQuery S) S (Stmt × Acc × Prf)) (σ : Perm S) : Prop :=
  (A.bind fun o => P.verify o.1 o.2.1 o.2.2).run (answer σ) = true ∧
    ¬ P.holds σ (A.run (answer σ)).1 (A.run (answer σ)).2.1
      (P.extract (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2
        ((A.bind fun o => P.verify o.1 o.2.1 o.2.2).trace (answer σ)))

open Classical in
/-- Every adversary with at most `Q` queries fails on at most an `err Q` share of the
permutations of `S`. -/
def Compiled.SoundWithin [Fintype S] (P : Compiled S Stmt Acc Prf Wit) (err : ℕ → ℝ) : Prop :=
  ∀ (Q : ℕ) (A : OracleComp (PermQuery S) S (Stmt × Acc × Prf)), A.QueryBound Q →
    (#{σ : Perm S | P.Fails A σ} : ℝ) / (Fintype.card S).factorial ≤ err Q

/-- The error of the target at `N` queries: `N` times the game's density `ε`, the capacity
collisions among `N` queries and `ρ` tags over `Cc` capacities, and the digest collisions of a
tree of arity `a` under at most `m` roots over `D` digests. -/
noncomputable def compileError (ε : ℝ) (ρ a m Cc D N : ℕ) : ℝ :=
  N * ε + ((N ^ 2 + ρ * N : ℕ) : ℝ) / (Cc - 1 : ℕ) +
    (((a + 1) * (N * (N - 1)) + 2 * (a + m) * N : ℕ) : ℝ) / D

/-- Target statement, proved nowhere and assumed nowhere. For the interactive game `g` of the
scheme `P` compiles, of density at most `ε` at every draw, and a verifier of at most `QV`
queries, `P` is sound within `compileError` at the adversary's queries plus `QV`. The later
module instantiates `P`, `g` and `ε`; `ε` is the density after the transfers of
`Proofs.Transcript.Duplex.MultiBlock.card_walkEvent_le` and
`Proofs.Transcript.Duplex.IndexDraw.density_position_le`. -/
def CompileTarget [Fintype S] {α : Type} (P : Compiled S Stmt Acc Prf Wit)
    (g : Compression.Game α) (ε : ℝ) (ρ a m Cc D QV : ℕ) : Prop :=
  g.DensityLe ε → (∀ x acc π, (P.verify x acc π).QueryBound QV) →
    P.SoundWithin fun Q => compileError ε ρ a m Cc D (Q + QV)

end ProtogaLattice.RoK.Duplex
