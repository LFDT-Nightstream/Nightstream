import NightstreamFPrime.Spec.Compression.Akita.Key30Accept

/-! # Claims: the Akita opening of a row of the schedule `key30.aks`

The results for the Lean verifier of the Akita opening of one row of the schedule file
`crates/ns-compress/artifacts/key30.aks`, the file of the key of `2^19` blocks (Akita, ePrint
2026/1983, revision of 2026-11-23, Section 9; `SPEC.md` Algorithm 10 and section 9;
`SECURITY_MODEL.md` adversary 6 and trust item 7). The claims of the final verifier over this
opening are in `Claims.AkitaKey30`, and the claims of the byte verifier are in
`Claims.AkitaSound30`.

- Model: the model of `Claims.Akita`. The answers of the stages are one uniform table on the keys
  of the stage inputs, with independent slots `Spec.Compression.Akita.Replay.CodeSlot E`. The
  verifier is the Lean verifier `Spec.Compression.Akita.Key30.Tower.accepts` of the opening with
  an offloaded root and the fold decoders `slotDecode` of the code. It is not the verifier of the
  pinned Akita code.
- Bounds: Nightstream results, not Akita Theorem 10.46. One query returns all the slots of a key,
  and the paper counts a query for each indexed coordinate stream (Akita Section 10.3). The file
  has no `(λ_FS, Q_max)`. The bound of `key30_opening_bound` is only for the event that the
  extractor returns no output, and a solution of Module-SIS (`[MSIS]`) is an output.
- Verifier keys: `key30_opening_sound` and `key30_opening_bound` are for the honest preprocessing
  (Akita Lemma 9.1): the verifier reads the data `Spec.Compression.Akita.Key30.Tower.preprocessed`,
  whose commitment of the setup prefix and its reference decommitment are the outputs of the Lean
  commitment algorithm for the table `flat` of the data. So the premise "correct preprocessing" is
  a theorem (`Spec.Compression.Akita.Key30.Tower.Staged.drawn`). The data
  `Spec.Compression.Akita.Key30.noteTower` of `key30_opening_played` has this form
  (`Spec.Compression.Akita.Key30.noteTower_preprocessed`). No result compares these keys with the
  bytes of `crates/ns-compress/artifacts/key30.vk`.
- Setup: the hypothesis `shared` states that the matrices `A`, `B` and `D` of the root are the
  views of the setup prefix (Akita (35)). From it Lean proves the split of the public weight of
  the root into the setup part (Akita (132)) in the form of the pinned Akita code, with the
  factor `powerScale` (`Batch.codeScan`).
- `key30_opening_accepts` states that the Lean verifier of the opening accepts a proof, and
  `key30_opening_played` that this proof is a prover of the game of `key30_opening_bound`, with no
  hypothesis on the fit for the zero tables and the zero setup prefix only. For another setup
  prefix and other tables, the fit conditions of the honest prover are hypotheses
  (`Spec.Compression.Akita.Key30.tower_complete`). The link from key30 proof bytes to
  `Key30.Tower.accepts` is `Spec.Compression.Akita.Replay.verifyProof_accepts30`. -/

namespace NightstreamFPrime.Claims.AkitaOpening30

open Spec Spec.Compression
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

/-- The output of the extractor for the opening of a row of
`crates/ns-compress/artifacts/key30.aks`, the file of the key of `2^19` blocks (Akita Proposition
10.44 (i) and Lemma 9.1 for this schedule). The verifier is the Lean verifier
`Key30.Tower.accepts` of the opening with an offloaded root, with the fold decoders of the
pinned Akita code, for the data `o.preprocessed` of the honest preprocessing: the commitment of
the setup prefix and its reference decommitment are the outputs of the Lean commitment algorithm
for the table `flat` of `o` (Akita Lemma 9.1, "correct preprocessing";
`Spec.Compression.Akita.Key30.Tower.Staged.drawn`).
Each output of the extractor is a certified decommitment of the commitment of each group of the
root to a table that has the claimed value at the claimed point, or a solution of Module-SIS for
a matrix of a group, of a level or for `A_term` (`[MSIS]`). `shared`: the matrices `A`, `B` and
`D` of the root are the views of the setup prefix (Akita (35)), so Lean proves the split (132) of
the public weight of the root. `staged`: the hypotheses `Key30.Tower.Staged` on the slots of the
fold coordinates, the stage of the terminal and its decoder. -/
theorem key30_opening_sound
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Akita.Zq E]
    [degree2E : Akita.Degree2 E]
    {Wire : Type}
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    [nonemptyCoord : Nonempty Coord]
    {total : ℕ}
    {r : Akita.Key30.Row}
    {member : r ∈ Akita.Key30.rows}
    {o : Akita.Key30.Tower r member E Wire Coord total}
    {shared : o.preprocessed.Shared}
    {read : Akita.Extract.Reader Wire}
    (staged : o.preprocessed.Staged shared read 0)
    (slots : 28 ≤ Fintype.card Coord)
    (prover : RandomOracle.OracleComp (Akita.Extract.Address Wire total) (Option Coord → Akita.Replay.CodeSlot E) (ℕ → Wire))
    (budget : ℕ)
    (table : Akita.Extract.Address Wire total → Option Coord → Akita.Replay.CodeSlot E)
    (tape : Checkpoint.Tape (Akita.Extract.Address Wire total) (Option Coord) (Akita.Replay.CodeSlot E) budget
          (o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)).protocol.stages)
    (out : Akita.Extract.Opened (Akita.Key30.root r).Weak
            (Akita.Extract.Opened (Akita.Key30.level₁ r).Weak
              (Akita.Extract.Opened (Akita.Weak (Akita.Key30.level₂ r).opening)
                (Akita.Extract.Opened (Akita.Weak (Akita.Key30.level₃ r).opening)
                  (Akita.Extract.Opened (Akita.Weak Akita.Key30.level₄.opening)
                    (Akita.Extract.Opened (Akita.Weak Akita.Key30.level₅.opening)
                      (Akita.Extract.Opened (Akita.Weak Akita.Key30.level₆.opening)
                        (Akita.Extract.Prefix Wire (Option Coord → Akita.Replay.CodeSlot E) total ×
                          Option (Akita.TerminalFork Akita.Key30.terminal)))))))) ⊕
          (Akita.Batch.LevelBreak o.key o.openKey fun g =>
              2 * (2 * Akita.Key30.mass g) *
                ((Akita.Key30.root r).fold g).sourceBound ((Akita.Key30.root r).shape g)) ⊕
            (Akita.Batch.LevelBreak o.key₁ o.openKey₁ fun g =>
                2 * (2 * Akita.Key30.mass₁ g) *
                  ((Akita.Key30.level₁ r).fold g).sourceBound ((Akita.Key30.level₁ r).shape g)) ⊕
              Akita.Extract.LevelBreak o.key₂ o.openKey₂
                  (2 * (2 * 51) * (Akita.Key30.level₂ r).fold.sourceBound (Akita.Key30.level₂ r).shape) ⊕
                Akita.Extract.LevelBreak o.key₃ o.openKey₃
                    (2 * (2 * 51) * (Akita.Key30.level₃ r).fold.sourceBound (Akita.Key30.level₃ r).shape) ⊕
                  Akita.Extract.Route.Break o.key₄ o.openKey₄ 31
                      (Akita.Key30.level₄.fold.sourceBound Akita.Key30.level₄.shape)
                      Akita.Extract.Route.coefficient ⊕
                    Akita.Extract.Route.Break o.key₅ o.openKey₅ 53
                        (Akita.Key30.level₅.fold.sourceBound Akita.Key30.level₅.shape)
                        (Akita.Extract.Route.euclidean (Akita.Key30.norm₅ r).operator (Akita.Key30.norm₅ r).limit) ⊕
                      Akita.Extract.Route.Break o.key₆ o.openKey₆ 53
                          (Akita.Key30.level₆.fold.sourceBound Akita.Key30.level₆.shape)
                          (Akita.Extract.Route.euclidean Akita.Key30.norm₆.operator Akita.Key30.norm₆.limit) ⊕
                        Option
                          ((Akita.Extract.Route.euclidean Akita.Key30.normTerminal.operator
                                Akita.Key30.normTerminal.limit).Kernel
                            o.terminal.matrix o.terminal.weight o.terminal.bound))
    (result : out ∈ Checkpoint.extract (o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)) prover budget table tape) :
    o.preprocessed.accepts shared read ((o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)).protocol.final prover table) ∧
      Sum.elim
        (fun certificate =>
          Akita.Extract.OpensAt 0 o.commit o.value o.place o.key Akita.Key30.mass
            ((o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)).protocol.input prover table 0)
            ((o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)).witness certificate))
        (o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)).breaks out :=
  @NightstreamFPrime.Spec.Compression.Akita.Key30.Tower.Staged.extract_sound E fieldE fintypeE
    decidableEqE algebraZqE degree2E Wire Coord total r member o read fintypeCoord decidableEqCoord
    nonemptyCoord shared staged slots prover budget table tape out result

/-- The Nightstream extraction bound (Bounds above), not Akita Theorem 10.46, for the opening of
a row of `crates/ns-compress/artifacts/key30.aks`, with Akita Lemma 9.1 for the offloaded root.
The model is that of `Claims.Akita.checkpoint_extraction`, and the verifier is the Lean verifier
`Key30.Tower.accepts` with the fold decoders of the code for the data `o.preprocessed` of the
honest preprocessing, as in `key30_opening_sound`. For each prover with at most `Q`
queries, the probability that the verifier accepts and the extractor returns no
output is at most `(Q + 1)·(1622923/(4096·|E|) + (1179 + B_1 + B_2 + B_3)/q²) +
(Q + 1)·(1188 + B_1 + B_2 + B_3)/budget`, where `|E| = Fintype.card E` is `q²`
(`Spec.Compression.Akita.Common.card_field`). `B_1`, `B_2` and `B_3` count the live blocks of the witness groups at levels 1, 2 and 3.
The counts are 148, 43 and 23 for `W` of 27 variables, and 139, 42 and 22 for `W` of 26 variables. The draw of each check has the factor `2^{−g}` for the work bits `g` of its site in
the Akita code (Akita Remark 10.18, `Extract.workBits`), and the fold terms have no work credit.
A solution of Module-SIS (`[MSIS]`) is an output, and the bound has no term for it. With `staged`,
each slot gives a fold challenge at each level (`Spec.Compression.Akita.Key30.Tower.Drawn.decodes`,
from the count `Spec.Compression.Akita.Common.kept` of Akita Table 12). -/
theorem key30_opening_bound
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Akita.Zq E]
    [degree2E : Akita.Degree2 E]
    {Wire : Type}
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    [nonemptyCoord : Nonempty Coord]
    {total : ℕ}
    {r : Akita.Key30.Row}
    {member : r ∈ Akita.Key30.rows}
    {o : Akita.Key30.Tower r member E Wire Coord total}
    {shared : o.preprocessed.Shared}
    {read : Akita.Extract.Reader Wire}
    [finiteWire : Finite Wire]
    (staged : o.preprocessed.Staged shared read 0)
    (slots : 28 ≤ Fintype.card Coord)
    (prover : RandomOracle.OracleComp (Akita.Extract.Address Wire total) (Option Coord → Akita.Replay.CodeSlot E) (ℕ → Wire))
    {queries : ℕ}
    (bounded : prover.QueryBound queries)
    {budget : ℕ}
    (positive : 0 < budget) :
    (𝔼 table,
        𝔼 tape,
          if
              o.preprocessed.accepts shared read
                  ((o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)).protocol.final prover table) ∧
                Checkpoint.extract (o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)) prover budget table tape =
                  none then
            1
          else 0) ≤
      ((↑queries : ℝ) + 1) *
          (1622923 / (4096 * (↑(Fintype.card E) : ℝ)) +
            (↑(1179 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℝ) * (1 / (↑fieldModulus : ℝ) ^ 2)) +
        ((↑queries : ℝ) + 1) * (↑(1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℝ) / (↑budget : ℝ) :=
  @NightstreamFPrime.Spec.Compression.Akita.Key30.Tower.Staged.extraction_le E fieldE fintypeE
    decidableEqE algebraZqE degree2E Wire Coord total r member o read fintypeCoord decidableEqCoord
    nonemptyCoord finiteWire shared staged slots prover queries bounded budget positive

/-- The Lean verifier of the opening of a row of `crates/ns-compress/artifacts/key30.aks` accepts
the proof of the honest prover (Akita Theorem 10.9, Section 9 with (136) and Akita Section 8.2)
for each setup prefix and each family of tables with the fit conditions of the honest prover.
`flat`: the setup prefix `S^♭`, with the commitment and the reference decommitment of the Lean
commitment algorithm. `tables`, `places`: the tables of the key polynomial, `W` and `V` and their
opening points (`live`, `lengths`: their sizes). `fit`: the fit conditions
`Spec.Compression.Akita.Key30.Fit` (Akita Definition 10.5): for each opening point and each fold
challenge vector that the decoders give, the response of each level satisfies `Enc` and the norm
limit of its route. For each split `scan` of the public weight of the root (Akita (132)) and each
table of the oracle on keys whose slots decode to fold challenges and whose work slots have 57 zero
work bits (`worked`: 57 is the largest count of work bits of a site, and Lean does not model the
search of the honest prover for the work bits of Akita Remark 10.18), a proof exists whose first
message has the commitments of the tables, the points and the values, and whose transcript the
verifier `offLinks` accepts. The proof is a sequence of messages of the type `Key30.Wire E`,
which is finite (`Spec.Compression.Akita.Key30.Note.finite`): the points are vectors, and
`Key30.Note.place` and `Key30.Note.places` read them as lists. For the decoders of the code of
`Key30.Tower`, the split `Key30.Tower.scan` and the readers of `Key30.Note`, the proof is a
prover with no queries of the game of `key30_opening_bound` (`key30_opening_played`). By the
count `Spec.Compression.Akita.Common.kept`, each slot decodes, so `decodes` to `decodesL` hold for
each table (`Spec.Compression.Akita.Key30.Tower.Drawn.decodes`). `fit` holds in two cases: for the zero setup prefix and the zero tables with each decoder
(`Spec.Compression.Akita.Key30.fit_zero`), and for each setup prefix and each family of tables
with decoders that give the fold challenge 0 (`Spec.Compression.Akita.Key30.fit_quiet`). For the
challenge families of the schedule and tables that are not 0, `fit` is not a theorem: a response
can be larger than the limit of `Enc`, and the honest prover of the Akita code has a search over
a nonce for a response that fits. The claim is an existence result for each table, not a
completeness bound: Lean has no bound on the probability that a response fits, and the Lean
verifier has no rejection at a zero tensor factor. The binder `accept` is the accept predicate of
the protocol `Spec.Compression.Akita.Extract.transcript`. Its final transcript does not read
`accept`, so the claim holds for each `accept`, and the binder has no effect. -/
theorem key30_opening_accepts
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Akita.Zq E]
    [degree2E : Akita.Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {r : Akita.Key30.Row}
    (member : r ∈ Akita.Key30.rows)
    (flat : Akita.Table)
    (β : (g : Fin 3) → Module.Basis (Fin ((Akita.Key30.root r).planes g)) Akita.Zq E)
    (key : (g : Fin 3) → Akita.Key ((Akita.Key30.root r).shape g))
    (openKey : (Akita.Key30.root r).OpenKey)
    (block : (Akita.Key30.root r).Block → Coord)
    (decode : (g : Fin 3) → Akita.Replay.CodeSlot E → Option (Akita.Rq ((Akita.Key30.root r).carrierDegree g)))
    (mass : Fin 3 → ℕ)
    (scan : (wire : Akita.Key30.Wire r E) →
          (challenge : (Akita.Key30.root r).Challenge) →
            Akita.SetupScan
              (Akita.Batch.liftedReduction β (Akita.Batch.Claim.statement key openKey wire.data.claim)
                challenge Akita.Key30.rootVars (Akita.Key30.root_sized r member).left 8
                Akita.Key30.quotientDigits₀ (Akita.Key30.root_sized r member).right.left Akita.Key30.rootBatch
                (Akita.Key30.root_sized r member).right.right.left)
              Akita.Key30.setupVars (((Akita.Key30.level₁ r).shape 0).pad flat))
    (β₁ : (g : Fin 2) → Module.Basis (Fin ((Akita.Key30.level₁ r).planes g)) Akita.Zq E)
    (key₁ : (g : Fin 2) → Akita.Key ((Akita.Key30.level₁ r).shape g))
    (openKey₁ : (Akita.Key30.level₁ r).OpenKey)
    (block₁ : (Akita.Key30.level₁ r).Block → Coord)
    (decode₁ : (g : Fin 2) → Akita.Replay.CodeSlot E → Option (Akita.Rq ((Akita.Key30.level₁ r).carrierDegree g)))
    (mass₁ : Fin 2 → ℕ)
    (β₂ : Module.Basis (Fin (Akita.Key30.level₂ r).opening.planes) Akita.Zq E)
    (key₂ : Akita.Key (Akita.Key30.level₂ r).shape)
    (openKey₂ : Akita.OpeningKey (Akita.Key30.level₂ r).opening)
    (block₂ : Fin (Akita.Key30.level₂ r).shape.blocks → Coord)
    (decode₂ : Akita.Replay.CodeSlot E → Option (Akita.Rq (Akita.Key30.level₂ r).opening.carrierDegree))
    (weight₂ : ℕ)
    (β₃ : Module.Basis (Fin (Akita.Key30.level₃ r).opening.planes) Akita.Zq E)
    (key₃ : Akita.Key (Akita.Key30.level₃ r).shape)
    (openKey₃ : Akita.OpeningKey (Akita.Key30.level₃ r).opening)
    (block₃ : Fin (Akita.Key30.level₃ r).shape.blocks → Coord)
    (decode₃ : Akita.Replay.CodeSlot E → Option (Akita.Rq (Akita.Key30.level₃ r).opening.carrierDegree))
    (weight₃ : ℕ)
    (key₄ : Akita.Key Akita.Key30.level₄.shape)
    (openKey₄ : Akita.OpeningKey Akita.Key30.level₄.opening)
    (block₄ : Fin Akita.Key30.level₄.shape.blocks → Coord)
    (decode₄ : Akita.Replay.CodeSlot E → Option (Akita.Rq Akita.Key30.level₄.shape.innerDegree))
    (weight₄ : ℕ)
    (key₅ : Akita.Key Akita.Key30.level₅.shape)
    (openKey₅ : Akita.OpeningKey Akita.Key30.level₅.opening)
    (block₅ : Fin Akita.Key30.level₅.shape.blocks → Coord)
    (decode₅ : Akita.Replay.CodeSlot E → Option (Akita.Rq Akita.Key30.level₅.shape.innerDegree))
    (weight₅ : ℕ)
    (key₆ : Akita.Key Akita.Key30.level₆.shape)
    (openKey₆ : Akita.OpeningKey Akita.Key30.level₆.opening)
    (block₆ : Fin Akita.Key30.level₆.shape.blocks → Coord)
    (decode₆ : Akita.Replay.CodeSlot E → Option (Akita.Rq Akita.Key30.level₆.shape.innerDegree))
    (weight₆ : ℕ)
    (matrix : Matrix (Fin Akita.Key30.terminal.innerRank)
          (Fin Akita.Key30.terminal.blockLength × Fin Akita.Key30.terminal.sourceDigits)
          (Akita.Rq Akita.Key30.terminal.innerDegree))
    (blockL : Fin Akita.Key30.terminal.blocks → Coord)
    (decodeL : Akita.Replay.CodeSlot E → Option (Akita.Rq Akita.Key30.terminal.innerDegree))
    {total : ℕ}
    (inside : ((Akita.Extract.committedTraceSq key₆ openKey₆
                  (Akita.Key30.Note.claim₆ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.level₆.vars
                  (Akita.Key30.tails_sized Akita.Key30.level₆
                      (List.mem_cons_of_mem Akita.Key30.level₅ List.mem_cons_self)).left
                  Akita.Key30.level₆.batch
                  (Akita.Key30.tails_sized Akita.Key30.level₆
                        (List.mem_cons_of_mem Akita.Key30.level₅ List.mem_cons_self)).right.left
                  block₆ decode₆ Akita.Extract.Page.read weight₆ Akita.Key30.norm₆.operator
                  Akita.Key30.norm₆.limit
                  ((Akita.Extract.committedTraceSq key₅ openKey₅
                          (Akita.Key30.Note.claim₅ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.level₅.vars
                          (Akita.Key30.tails_sized Akita.Key30.level₅ List.mem_cons_self).left
                          Akita.Key30.level₅.batch
                          (Akita.Key30.tails_sized Akita.Key30.level₅ List.mem_cons_self).right.left block₅
                          decode₅ Akita.Extract.Page.read weight₅ (Akita.Key30.norm₅ r).operator
                          (Akita.Key30.norm₅ r).limit
                          ((Akita.Extract.committedTrace key₄ openKey₄
                                  (Akita.Key30.Note.claim₄ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.level₄.vars
                                  Akita.Key30.level₄_sized.left Akita.Key30.level₄.batch
                                  Akita.Key30.level₄_sized.right.left block₄ decode₄ Akita.Extract.Page.read
                                  weight₄
                                  ((Akita.Extract.liftFold β₃ key₃ openKey₃
                                          (Akita.Key30.Note.claim₃ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                          (Akita.Key30.level₃ r).vars (Akita.Key30.level₃_sized r member).left
                                          Akita.Key30.quotientDigits (Akita.Key30.level₃_sized r member).right.left
                                          (Akita.Key30.level₃ r).batch (Akita.Key30.level₃_sized r member).right.right.left
                                          block₃ decode₃ Akita.Extract.Page.read weight₃
                                          (Akita.Extract.liftFold β₂ key₂ openKey₂
                                              (Akita.Key30.Note.claim₂ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                              (Akita.Key30.level₂ r).vars
                                              (Akita.Key30.level₂_sized r member).left
                                              Akita.Key30.quotientDigits
                                              (Akita.Key30.level₂_sized r member).right.left
                                              (Akita.Key30.level₂ r).batch
                                              (Akita.Key30.level₂_sized r member).right.right.left block₂
                                              decode₂ Akita.Extract.Page.read weight₂
                                              ((Akita.Extract.liftBatch β₁ key₁ openKey₁
                                                      (Akita.Key30.Note.claim₁ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                                      Akita.Key30.vars₁
                                                      (Akita.Key30.level₁_sized r member).left 16
                                                      Akita.Key30.quotientDigits
                                                      (Akita.Key30.level₁_sized r member).right.left
                                                      Akita.Key30.batch₁
                                                      (Akita.Key30.level₁_sized r member).right.right.left
                                                      block₁ decode₁ Akita.Extract.Page.read mass₁
                                                      ((Akita.Extract.offBatch β key openKey
                                                            (Akita.Key30.Note.claim ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                                            Akita.Key30.rootVars
                                                            (Akita.Key30.root_sized r member).left 8
                                                            Akita.Key30.quotientDigits₀
                                                            (Akita.Key30.root_sized r member).right.left
                                                            Akita.Key30.rootBatch
                                                            (Akita.Key30.root_sized r member).right.right.left
                                                            block decode Akita.Extract.Page.read mass (0 + 1)
                                                            Akita.Key30.setupVars (((Akita.Key30.level₁ r).shape 0).pad flat) scan).finish +
                                                        1)).pinned
                                                  (Akita.Batch.Pinned 0 (Akita.commit (key₁ 0) flat).1 (((Akita.Key30.level₁ r).shape 0).pad flat))
                                                  fun ω _ =>
                                                  Akita.Batch.pinBreak key₁ openKey₁
                                                    (fun g =>
                                                      2 * (2 * mass₁ g) *
                                                        ((Akita.Key30.level₁ r).fold g).sourceBound
                                                          ((Akita.Key30.level₁ r).shape g))
                                                    0 (Akita.commit (key₁ 0) flat).2 ω).finish).finish).tensored
                                      (Akita.Key30.level₃ r).tail).finish).tensored
                              Akita.Key30.level₄.tail).finish).tensored
                      Akita.Key30.level₅.tail).finish).tensored
              Akita.Key30.level₆.tail).finish <
          total)
    (accept : Akita.Extract.Prefix (Akita.Key30.Wire r E) (Option Coord → Akita.Replay.CodeSlot E) total → Prop)
    (table : Akita.Extract.Address (Akita.Key30.Wire r E) total → Option Coord → Akita.Replay.CodeSlot E)
    (decodes : ∀ (input : Akita.Extract.Address (Akita.Key30.Wire r E) total)
          (b : (Akita.Key30.root r).Block), (decode b.fst (table input (some (block b)))).isSome = true)
    (decodes₁ : ∀ (input : Akita.Extract.Address (Akita.Key30.Wire r E) total)
          (b : (Akita.Key30.level₁ r).Block), (decode₁ b.fst (table input (some (block₁ b)))).isSome = true)
    (decodes₂ : ∀ (input : Akita.Extract.Address (Akita.Key30.Wire r E) total)
          (i : Fin (Akita.Key30.level₂ r).shape.blocks),
          (decode₂ (table input (some (block₂ i)))).isSome = true)
    (decodes₃ : ∀ (input : Akita.Extract.Address (Akita.Key30.Wire r E) total)
          (i : Fin (Akita.Key30.level₃ r).shape.blocks), (decode₃ (table input (some (block₃ i)))).isSome = true)
    (decodes₄ : ∀ (input : Akita.Extract.Address (Akita.Key30.Wire r E) total)
          (i : Fin Akita.Key30.level₄.shape.blocks), (decode₄ (table input (some (block₄ i)))).isSome = true)
    (decodes₅ : ∀ (input : Akita.Extract.Address (Akita.Key30.Wire r E) total)
          (i : Fin Akita.Key30.level₅.shape.blocks), (decode₅ (table input (some (block₅ i)))).isSome = true)
    (decodes₆ : ∀ (input : Akita.Extract.Address (Akita.Key30.Wire r E) total)
          (i : Fin Akita.Key30.level₆.shape.blocks), (decode₆ (table input (some (block₆ i)))).isSome = true)
    (decodesL : ∀ (input : Akita.Extract.Address (Akita.Key30.Wire r E) total)
          (i : Fin Akita.Key30.terminal.blocks), (decodeL (table input (some (blockL i)))).isSome = true)
    (worked : ∀ (input : Akita.Extract.Address (Akita.Key30.Wire r E) total),
          table input none ∈ Akita.Extract.workZeros (Akita.Replay.CodeSlot E) 57)
    {tables : Fin 3 → Akita.Table}
    (live : ∀ (g : Fin 3) (cell : ℕ), 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    {places : Fin 3 → List E}
    (lengths : ∀ (g : Fin 3), (places g).length = ![30, r.vars, 26] g)
    (fit : Akita.Key30.Fit member flat β key openKey decode β₁ key₁ openKey₁ decode₁ β₂ key₂ openKey₂
        decode₂ β₃ key₃ openKey₃ decode₃ key₄ openKey₄ decode₄ key₅ openKey₅ decode₅ key₆ openKey₆
        decode₆ decodeL tables) :
    ∃ proof : ℕ → Akita.Key30.Wire r E,
      ((proof 0).data.commit = fun g => (Akita.commit (key g) (tables g)).1) ∧
      (proof 0).data.place = places ∧
      ((proof 0).data.value = fun g => Lib.mle (places g) (Akita.lifted E (tables g))) ∧
      Akita.Extract.offLinks (weight₅ := weight₅) (weight₆ := weight₆)
        (route₄ := Akita.Extract.Route.coefficient)
        (route₅ := Akita.Extract.Route.euclidean (Akita.Key30.norm₅ r).operator (Akita.Key30.norm₅ r).limit)
        (route₆ := Akita.Extract.Route.euclidean Akita.Key30.norm₆.operator Akita.Key30.norm₆.limit)
        (Akita.Extract.offBatch β key openKey (Akita.Key30.Note.claim ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
          Akita.Key30.rootVars (Akita.Key30.root_sized r member).left 8 Akita.Key30.quotientDigits₀
          (Akita.Key30.root_sized r member).right.left Akita.Key30.rootBatch
          (Akita.Key30.root_sized r member).right.right.left block decode Akita.Extract.Page.read mass
          (0 + 1) Akita.Key30.setupVars (((Akita.Key30.level₁ r).shape 0).pad flat) scan)
        ((Akita.Extract.liftBatch β₁ key₁ openKey₁ (Akita.Key30.Note.claim₁ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
              Akita.Key30.vars₁ (Akita.Key30.level₁_sized r member).left 16 Akita.Key30.quotientDigits
              (Akita.Key30.level₁_sized r member).right.left Akita.Key30.batch₁
              (Akita.Key30.level₁_sized r member).right.right.left block₁ decode₁ Akita.Extract.Page.read
              mass₁
              ((Akita.Extract.offBatch β key openKey (Akita.Key30.Note.claim ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                    Akita.Key30.rootVars (Akita.Key30.root_sized r member).left 8
                    Akita.Key30.quotientDigits₀ (Akita.Key30.root_sized r member).right.left
                    Akita.Key30.rootBatch (Akita.Key30.root_sized r member).right.right.left block decode
                    Akita.Extract.Page.read mass (0 + 1) Akita.Key30.setupVars (((Akita.Key30.level₁ r).shape 0).pad flat) scan).finish +
                1)).pinned
          (Akita.Batch.Pinned 0 (Akita.commit (key₁ 0) flat).1 (((Akita.Key30.level₁ r).shape 0).pad flat)) fun ω _ =>
          Akita.Batch.pinBreak key₁ openKey₁
            (fun g =>
              2 * (2 * mass₁ g) *
                ((Akita.Key30.level₁ r).fold g).sourceBound ((Akita.Key30.level₁ r).shape g))
            0 (Akita.commit (key₁ 0) flat).2 ω)
        (Akita.Extract.liftFold β₂ key₂ openKey₂ (Akita.Key30.Note.claim₂ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
          (Akita.Key30.level₂ r).vars (Akita.Key30.level₂_sized r member).left Akita.Key30.quotientDigits
          (Akita.Key30.level₂_sized r member).right.left (Akita.Key30.level₂ r).batch
          (Akita.Key30.level₂_sized r member).right.right.left block₂ decode₂ Akita.Extract.Page.read
          weight₂
          ((Akita.Extract.liftBatch β₁ key₁ openKey₁ (Akita.Key30.Note.claim₁ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                  Akita.Key30.vars₁ (Akita.Key30.level₁_sized r member).left 16 Akita.Key30.quotientDigits
                  (Akita.Key30.level₁_sized r member).right.left Akita.Key30.batch₁
                  (Akita.Key30.level₁_sized r member).right.right.left block₁ decode₁
                  Akita.Extract.Page.read mass₁
                  ((Akita.Extract.offBatch β key openKey
                        (Akita.Key30.Note.claim ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.rootVars
                        (Akita.Key30.root_sized r member).left 8 Akita.Key30.quotientDigits₀
                        (Akita.Key30.root_sized r member).right.left Akita.Key30.rootBatch
                        (Akita.Key30.root_sized r member).right.right.left block decode
                        Akita.Extract.Page.read mass (0 + 1) Akita.Key30.setupVars (((Akita.Key30.level₁ r).shape 0).pad flat) scan).finish +
                    1)).pinned
              (Akita.Batch.Pinned 0 (Akita.commit (key₁ 0) flat).1 (((Akita.Key30.level₁ r).shape 0).pad flat)) fun ω _ =>
              Akita.Batch.pinBreak key₁ openKey₁
                (fun g =>
                  2 * (2 * mass₁ g) *
                    ((Akita.Key30.level₁ r).fold g).sourceBound ((Akita.Key30.level₁ r).shape g))
                0 (Akita.commit (key₁ 0) flat).2 ω).finish)
        ((Akita.Extract.liftFold β₃ key₃ openKey₃ (Akita.Key30.Note.claim₃ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
              (Akita.Key30.level₃ r).vars (Akita.Key30.level₃_sized r member).left Akita.Key30.quotientDigits
              (Akita.Key30.level₃_sized r member).right.left (Akita.Key30.level₃ r).batch
              (Akita.Key30.level₃_sized r member).right.right.left block₃ decode₃ Akita.Extract.Page.read weight₃
              (Akita.Extract.liftFold β₂ key₂ openKey₂ (Akita.Key30.Note.claim₂ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                  (Akita.Key30.level₂ r).vars (Akita.Key30.level₂_sized r member).left
                  Akita.Key30.quotientDigits (Akita.Key30.level₂_sized r member).right.left
                  (Akita.Key30.level₂ r).batch (Akita.Key30.level₂_sized r member).right.right.left block₂
                  decode₂ Akita.Extract.Page.read weight₂
                  ((Akita.Extract.liftBatch β₁ key₁ openKey₁
                          (Akita.Key30.Note.claim₁ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.vars₁
                          (Akita.Key30.level₁_sized r member).left 16 Akita.Key30.quotientDigits
                          (Akita.Key30.level₁_sized r member).right.left Akita.Key30.batch₁
                          (Akita.Key30.level₁_sized r member).right.right.left block₁ decode₁
                          Akita.Extract.Page.read mass₁
                          ((Akita.Extract.offBatch β key openKey
                                (Akita.Key30.Note.claim ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.rootVars
                                (Akita.Key30.root_sized r member).left 8 Akita.Key30.quotientDigits₀
                                (Akita.Key30.root_sized r member).right.left Akita.Key30.rootBatch
                                (Akita.Key30.root_sized r member).right.right.left block decode
                                Akita.Extract.Page.read mass (0 + 1) Akita.Key30.setupVars (((Akita.Key30.level₁ r).shape 0).pad flat)
                                scan).finish +
                            1)).pinned
                      (Akita.Batch.Pinned 0 (Akita.commit (key₁ 0) flat).1 (((Akita.Key30.level₁ r).shape 0).pad flat)) fun ω _ =>
                      Akita.Batch.pinBreak key₁ openKey₁
                        (fun g =>
                          2 * (2 * mass₁ g) *
                            ((Akita.Key30.level₁ r).fold g).sourceBound ((Akita.Key30.level₁ r).shape g))
                        0 (Akita.commit (key₁ 0) flat).2 ω).finish).finish).tensored
          (Akita.Key30.level₃ r).tail)
        ((Akita.Extract.committedTrace key₄ openKey₄ (Akita.Key30.Note.claim₄ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
              Akita.Key30.level₄.vars Akita.Key30.level₄_sized.left Akita.Key30.level₄.batch
              Akita.Key30.level₄_sized.right.left block₄ decode₄ Akita.Extract.Page.read weight₄
              ((Akita.Extract.liftFold β₃ key₃ openKey₃
                      (Akita.Key30.Note.claim₃ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) (Akita.Key30.level₃ r).vars
                      (Akita.Key30.level₃_sized r member).left Akita.Key30.quotientDigits
                      (Akita.Key30.level₃_sized r member).right.left (Akita.Key30.level₃ r).batch
                      (Akita.Key30.level₃_sized r member).right.right.left block₃ decode₃ Akita.Extract.Page.read
                      weight₃
                      (Akita.Extract.liftFold β₂ key₂ openKey₂
                          (Akita.Key30.Note.claim₂ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) (Akita.Key30.level₂ r).vars
                          (Akita.Key30.level₂_sized r member).left Akita.Key30.quotientDigits
                          (Akita.Key30.level₂_sized r member).right.left (Akita.Key30.level₂ r).batch
                          (Akita.Key30.level₂_sized r member).right.right.left block₂ decode₂
                          Akita.Extract.Page.read weight₂
                          ((Akita.Extract.liftBatch β₁ key₁ openKey₁
                                  (Akita.Key30.Note.claim₁ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.vars₁
                                  (Akita.Key30.level₁_sized r member).left 16 Akita.Key30.quotientDigits
                                  (Akita.Key30.level₁_sized r member).right.left Akita.Key30.batch₁
                                  (Akita.Key30.level₁_sized r member).right.right.left block₁ decode₁
                                  Akita.Extract.Page.read mass₁
                                  ((Akita.Extract.offBatch β key openKey
                                        (Akita.Key30.Note.claim ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                        Akita.Key30.rootVars (Akita.Key30.root_sized r member).left 8
                                        Akita.Key30.quotientDigits₀
                                        (Akita.Key30.root_sized r member).right.left Akita.Key30.rootBatch
                                        (Akita.Key30.root_sized r member).right.right.left block decode
                                        Akita.Extract.Page.read mass (0 + 1) Akita.Key30.setupVars (((Akita.Key30.level₁ r).shape 0).pad flat)
                                        scan).finish +
                                    1)).pinned
                              (Akita.Batch.Pinned 0 (Akita.commit (key₁ 0) flat).1 (((Akita.Key30.level₁ r).shape 0).pad flat)) fun ω _ =>
                              Akita.Batch.pinBreak key₁ openKey₁
                                (fun g =>
                                  2 * (2 * mass₁ g) *
                                    ((Akita.Key30.level₁ r).fold g).sourceBound
                                      ((Akita.Key30.level₁ r).shape g))
                                0 (Akita.commit (key₁ 0) flat).2 ω).finish).finish).tensored
                  (Akita.Key30.level₃ r).tail).finish).tensored
          Akita.Key30.level₄.tail)
        ((Akita.Extract.committedTraceSq key₅ openKey₅ (Akita.Key30.Note.claim₅ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
              Akita.Key30.level₅.vars (Akita.Key30.tails_sized Akita.Key30.level₅ List.mem_cons_self).left
              Akita.Key30.level₅.batch
              (Akita.Key30.tails_sized Akita.Key30.level₅ List.mem_cons_self).right.left block₅ decode₅
              Akita.Extract.Page.read weight₅ (Akita.Key30.norm₅ r).operator (Akita.Key30.norm₅ r).limit
              ((Akita.Extract.committedTrace key₄ openKey₄
                      (Akita.Key30.Note.claim₄ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.level₄.vars
                      Akita.Key30.level₄_sized.left Akita.Key30.level₄.batch
                      Akita.Key30.level₄_sized.right.left block₄ decode₄ Akita.Extract.Page.read weight₄
                      ((Akita.Extract.liftFold β₃ key₃ openKey₃
                              (Akita.Key30.Note.claim₃ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) (Akita.Key30.level₃ r).vars
                              (Akita.Key30.level₃_sized r member).left Akita.Key30.quotientDigits
                              (Akita.Key30.level₃_sized r member).right.left (Akita.Key30.level₃ r).batch
                              (Akita.Key30.level₃_sized r member).right.right.left block₃ decode₃
                              Akita.Extract.Page.read weight₃
                              (Akita.Extract.liftFold β₂ key₂ openKey₂
                                  (Akita.Key30.Note.claim₂ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                  (Akita.Key30.level₂ r).vars (Akita.Key30.level₂_sized r member).left
                                  Akita.Key30.quotientDigits
                                  (Akita.Key30.level₂_sized r member).right.left
                                  (Akita.Key30.level₂ r).batch
                                  (Akita.Key30.level₂_sized r member).right.right.left block₂ decode₂
                                  Akita.Extract.Page.read weight₂
                                  ((Akita.Extract.liftBatch β₁ key₁ openKey₁
                                          (Akita.Key30.Note.claim₁ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                          Akita.Key30.vars₁ (Akita.Key30.level₁_sized r member).left 16
                                          Akita.Key30.quotientDigits
                                          (Akita.Key30.level₁_sized r member).right.left
                                          Akita.Key30.batch₁
                                          (Akita.Key30.level₁_sized r member).right.right.left block₁
                                          decode₁ Akita.Extract.Page.read mass₁
                                          ((Akita.Extract.offBatch β key openKey
                                                (Akita.Key30.Note.claim ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                                Akita.Key30.rootVars
                                                (Akita.Key30.root_sized r member).left 8
                                                Akita.Key30.quotientDigits₀
                                                (Akita.Key30.root_sized r member).right.left
                                                Akita.Key30.rootBatch
                                                (Akita.Key30.root_sized r member).right.right.left block
                                                decode Akita.Extract.Page.read mass (0 + 1)
                                                Akita.Key30.setupVars (((Akita.Key30.level₁ r).shape 0).pad flat) scan).finish +
                                            1)).pinned
                                      (Akita.Batch.Pinned 0 (Akita.commit (key₁ 0) flat).1 (((Akita.Key30.level₁ r).shape 0).pad flat)) fun ω _ =>
                                      Akita.Batch.pinBreak key₁ openKey₁
                                        (fun g =>
                                          2 * (2 * mass₁ g) *
                                            ((Akita.Key30.level₁ r).fold g).sourceBound
                                              ((Akita.Key30.level₁ r).shape g))
                                        0 (Akita.commit (key₁ 0) flat).2 ω).finish).finish).tensored
                          (Akita.Key30.level₃ r).tail).finish).tensored
                  Akita.Key30.level₄.tail).finish).tensored
          Akita.Key30.level₅.tail)
        ((Akita.Extract.committedTraceSq key₆ openKey₆ (Akita.Key30.Note.claim₆ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
              Akita.Key30.level₆.vars
              (Akita.Key30.tails_sized Akita.Key30.level₆
                  (List.mem_cons_of_mem Akita.Key30.level₅ List.mem_cons_self)).left
              Akita.Key30.level₆.batch
              (Akita.Key30.tails_sized Akita.Key30.level₆
                    (List.mem_cons_of_mem Akita.Key30.level₅ List.mem_cons_self)).right.left
              block₆ decode₆ Akita.Extract.Page.read weight₆ Akita.Key30.norm₆.operator
              Akita.Key30.norm₆.limit
              ((Akita.Extract.committedTraceSq key₅ openKey₅
                      (Akita.Key30.Note.claim₅ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.level₅.vars
                      (Akita.Key30.tails_sized Akita.Key30.level₅ List.mem_cons_self).left
                      Akita.Key30.level₅.batch
                      (Akita.Key30.tails_sized Akita.Key30.level₅ List.mem_cons_self).right.left block₅
                      decode₅ Akita.Extract.Page.read weight₅ (Akita.Key30.norm₅ r).operator
                      (Akita.Key30.norm₅ r).limit
                      ((Akita.Extract.committedTrace key₄ openKey₄
                              (Akita.Key30.Note.claim₄ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.level₄.vars
                              Akita.Key30.level₄_sized.left Akita.Key30.level₄.batch
                              Akita.Key30.level₄_sized.right.left block₄ decode₄ Akita.Extract.Page.read
                              weight₄
                              ((Akita.Extract.liftFold β₃ key₃ openKey₃
                                      (Akita.Key30.Note.claim₃ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                      (Akita.Key30.level₃ r).vars (Akita.Key30.level₃_sized r member).left
                                      Akita.Key30.quotientDigits (Akita.Key30.level₃_sized r member).right.left
                                      (Akita.Key30.level₃ r).batch (Akita.Key30.level₃_sized r member).right.right.left
                                      block₃ decode₃ Akita.Extract.Page.read weight₃
                                      (Akita.Extract.liftFold β₂ key₂ openKey₂
                                          (Akita.Key30.Note.claim₂ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                          (Akita.Key30.level₂ r).vars
                                          (Akita.Key30.level₂_sized r member).left
                                          Akita.Key30.quotientDigits
                                          (Akita.Key30.level₂_sized r member).right.left
                                          (Akita.Key30.level₂ r).batch
                                          (Akita.Key30.level₂_sized r member).right.right.left block₂
                                          decode₂ Akita.Extract.Page.read weight₂
                                          ((Akita.Extract.liftBatch β₁ key₁ openKey₁
                                                  (Akita.Key30.Note.claim₁ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                                  Akita.Key30.vars₁
                                                  (Akita.Key30.level₁_sized r member).left 16
                                                  Akita.Key30.quotientDigits
                                                  (Akita.Key30.level₁_sized r member).right.left
                                                  Akita.Key30.batch₁
                                                  (Akita.Key30.level₁_sized r member).right.right.left
                                                  block₁ decode₁ Akita.Extract.Page.read mass₁
                                                  ((Akita.Extract.offBatch β key openKey
                                                        (Akita.Key30.Note.claim ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                                        Akita.Key30.rootVars
                                                        (Akita.Key30.root_sized r member).left 8
                                                        Akita.Key30.quotientDigits₀
                                                        (Akita.Key30.root_sized r member).right.left
                                                        Akita.Key30.rootBatch
                                                        (Akita.Key30.root_sized r member).right.right.left
                                                        block decode Akita.Extract.Page.read mass (0 + 1)
                                                        Akita.Key30.setupVars (((Akita.Key30.level₁ r).shape 0).pad flat) scan).finish +
                                                    1)).pinned
                                              (Akita.Batch.Pinned 0 (Akita.commit (key₁ 0) flat).1 (((Akita.Key30.level₁ r).shape 0).pad flat))
                                              fun ω _ =>
                                              Akita.Batch.pinBreak key₁ openKey₁
                                                (fun g =>
                                                  2 * (2 * mass₁ g) *
                                                    ((Akita.Key30.level₁ r).fold g).sourceBound
                                                      ((Akita.Key30.level₁ r).shape g))
                                                0 (Akita.commit (key₁ 0) flat).2 ω).finish).finish).tensored
                                  (Akita.Key30.level₃ r).tail).finish).tensored
                          Akita.Key30.level₄.tail).finish).tensored
                  Akita.Key30.level₅.tail).finish).tensored
          Akita.Key30.level₆.tail)
        (Akita.Key30.terminalOf r total matrix blockL decodeL
          ((Akita.Extract.committedTraceSq key₆ openKey₆
                  (Akita.Key30.Note.claim₆ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.level₆.vars
                  (Akita.Key30.tails_sized Akita.Key30.level₆
                      (List.mem_cons_of_mem Akita.Key30.level₅ List.mem_cons_self)).left
                  Akita.Key30.level₆.batch
                  (Akita.Key30.tails_sized Akita.Key30.level₆
                        (List.mem_cons_of_mem Akita.Key30.level₅ List.mem_cons_self)).right.left
                  block₆ decode₆ Akita.Extract.Page.read weight₆ Akita.Key30.norm₆.operator
                  Akita.Key30.norm₆.limit
                  ((Akita.Extract.committedTraceSq key₅ openKey₅
                          (Akita.Key30.Note.claim₅ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.level₅.vars
                          (Akita.Key30.tails_sized Akita.Key30.level₅ List.mem_cons_self).left
                          Akita.Key30.level₅.batch
                          (Akita.Key30.tails_sized Akita.Key30.level₅ List.mem_cons_self).right.left
                          block₅ decode₅ Akita.Extract.Page.read weight₅ (Akita.Key30.norm₅ r).operator
                          (Akita.Key30.norm₅ r).limit
                          ((Akita.Extract.committedTrace key₄ openKey₄
                                  (Akita.Key30.Note.claim₄ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                  Akita.Key30.level₄.vars Akita.Key30.level₄_sized.left
                                  Akita.Key30.level₄.batch Akita.Key30.level₄_sized.right.left block₄
                                  decode₄ Akita.Extract.Page.read weight₄
                                  ((Akita.Extract.liftFold β₃ key₃ openKey₃
                                          (Akita.Key30.Note.claim₃ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                          (Akita.Key30.level₃ r).vars (Akita.Key30.level₃_sized r member).left
                                          Akita.Key30.quotientDigits (Akita.Key30.level₃_sized r member).right.left
                                          (Akita.Key30.level₃ r).batch
                                          (Akita.Key30.level₃_sized r member).right.right.left block₃ decode₃
                                          Akita.Extract.Page.read weight₃
                                          (Akita.Extract.liftFold β₂ key₂ openKey₂
                                              (Akita.Key30.Note.claim₂ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                              (Akita.Key30.level₂ r).vars
                                              (Akita.Key30.level₂_sized r member).left
                                              Akita.Key30.quotientDigits
                                              (Akita.Key30.level₂_sized r member).right.left
                                              (Akita.Key30.level₂ r).batch
                                              (Akita.Key30.level₂_sized r member).right.right.left block₂
                                              decode₂ Akita.Extract.Page.read weight₂
                                              ((Akita.Extract.liftBatch β₁ key₁ openKey₁
                                                      (Akita.Key30.Note.claim₁ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
                                                      Akita.Key30.vars₁
                                                      (Akita.Key30.level₁_sized r member).left 16
                                                      Akita.Key30.quotientDigits
                                                      (Akita.Key30.level₁_sized r member).right.left
                                                      Akita.Key30.batch₁
                                                      (Akita.Key30.level₁_sized r member).right.right.left
                                                      block₁ decode₁ Akita.Extract.Page.read mass₁
                                                      ((Akita.Extract.offBatch β key openKey
                                                            (Akita.Key30.Note.claim ∘
                                                              Akita.Extract.Page.data)
                                                            Akita.Key30.rootVars
                                                            (Akita.Key30.root_sized r member).left 8
                                                            Akita.Key30.quotientDigits₀
                                                            (Akita.Key30.root_sized r member).right.left
                                                            Akita.Key30.rootBatch
                                                            (Akita.Key30.root_sized r
                                                                    member).right.right.left
                                                            block decode Akita.Extract.Page.read mass
                                                            (0 + 1) Akita.Key30.setupVars (((Akita.Key30.level₁ r).shape 0).pad flat) scan).finish +
                                                        1)).pinned
                                                  (Akita.Batch.Pinned 0 (Akita.commit (key₁ 0) flat).1 (((Akita.Key30.level₁ r).shape 0).pad flat))
                                                  fun ω _ =>
                                                  Akita.Batch.pinBreak key₁ openKey₁
                                                    (fun g =>
                                                      2 * (2 * mass₁ g) *
                                                        ((Akita.Key30.level₁ r).fold g).sourceBound
                                                          ((Akita.Key30.level₁ r).shape g))
                                                    0 (Akita.commit (key₁ 0) flat).2
                                                    ω).finish).finish).tensored
                                      (Akita.Key30.level₃ r).tail).finish).tensored
                              Akita.Key30.level₄.tail).finish).tensored
                      Akita.Key30.level₅.tail).finish).tensored
              Akita.Key30.level₆.tail).finish)
        0 Akita.Extract.Page.read (Akita.Key30.Note.commit ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        (Akita.Key30.Note.value ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        (Akita.Key30.Note.place ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        (Akita.Key30.Note.commits ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        (Akita.Key30.Note.values ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        (Akita.Key30.Note.places ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) (Akita.commit (key₁ 0) flat).1
        (Akita.Key30.Note.commit₁ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        (Akita.Key30.Note.commit₂ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        (Akita.Key30.Note.commit₃ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _) Akita.Key30.quarters.left
        Akita.Key30.quarters.right.left Akita.Key30.quarters.right.right.left
        Akita.Key30.quarters.right.right.right (Akita.Key30.Note.commit₄ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        (Akita.Key30.Note.commit₅ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        (Akita.Key30.Note.commit₆ ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        (Akita.Key30.Note.state ∘ Akita.Extract.Page.data : Akita.Key30.Wire r E → _)
        ((Akita.Extract.transcript total accept).final (RandomOracle.OracleComp.done proof) table) :=
  @NightstreamFPrime.Spec.Compression.Akita.Key30.accepts_code E fieldE fintypeE decidableEqE algebraZqE
    degree2E Coord fintypeCoord decidableEqCoord r member flat β key openKey block decode mass scan β₁ key₁
    openKey₁ block₁ decode₁ mass₁ β₂ key₂ openKey₂ block₂ decode₂ weight₂ β₃ key₃ openKey₃ block₃ decode₃
    weight₃ key₄ openKey₄ block₄ decode₄ weight₄ key₅ openKey₅ block₅ decode₅ weight₅ key₆ openKey₆ block₆
    decode₆ weight₆ matrix blockL decodeL total inside accept table decodes decodes₁ decodes₂ decodes₃
    decodes₄ decodes₅ decodes₆ decodesL worked tables live places lengths fit

/-- The proof of the honest prover of the opening of a row of
`crates/ns-compress/artifacts/key30.aks` is a prover of the game of `key30_opening_bound` (Akita
Theorem 10.9, Section 9 with (136), and Theorem 10.17). The data `o.preprocessed` of that claim
is `Spec.Compression.Akita.Key30.noteTower`: the wire messages `Key30.Wire E` with the readers of
`Key30.Note`, the setup prefix `flat` with the commitment and the reference decommitment of the
Lean commitment algorithm, the decoders of the code of `Key30.Tower`, and free bases, matrices and
coordinates of the slots. It is `Key30.Tower.preprocessed` of the same data with the table `flat`
(`Spec.Compression.Akita.Key30.noteTower_preprocessed`). `shared` and `staged` are the hypotheses
of `key30_opening_bound` for this data, and `staged` fixes the stage `stage` of the terminal. Lean
proves that the wire type is
finite, so `key30_opening_bound` holds for `o`, and that for each table of the oracle on keys whose
work slots have 57 zero work bits (`worked`) and each family of tables with the fit conditions
`fit` for these decoders, a proof exists whose first message has the commitments of the tables,
the points and the values, such that the prover `.done proof` has no queries and the verifier
`o.accepts` accepts its transcript. So the accept event of `key30_opening_bound` is not empty
when `fit` holds. For the zero setup prefix and the zero tables `fit` holds with no hypothesis
(`Spec.Compression.Akita.Key30.noteTower_zero`, `Spec.Compression.Akita.Key30.noteTower_played`).
The proof is chosen for each table: the claim is an existence result for each table, not a
completeness bound. -/
theorem key30_opening_played
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Akita.Zq E]
    [degree2E : Akita.Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {r : Akita.Key30.Row}
    (member : r ∈ Akita.Key30.rows)
    (flat : Akita.Table)
    (β : (g : Fin 3) → Module.Basis (Fin ((Akita.Key30.root r).planes g)) Akita.Zq E)
    (key : (g : Fin 3) → Akita.Key ((Akita.Key30.root r).shape g))
    (openKey : (Akita.Key30.root r).OpenKey)
    (block : (Akita.Key30.root r).Block → Coord)
    (β₁ : (g : Fin 2) → Module.Basis (Fin ((Akita.Key30.level₁ r).planes g)) Akita.Zq E)
    (key₁ : (g : Fin 2) → Akita.Key ((Akita.Key30.level₁ r).shape g))
    (openKey₁ : (Akita.Key30.level₁ r).OpenKey)
    (block₁ : (Akita.Key30.level₁ r).Block → Coord)
    (β₂ : Module.Basis (Fin (Akita.Key30.level₂ r).opening.planes) Akita.Zq E)
    (key₂ : Akita.Key (Akita.Key30.level₂ r).shape)
    (openKey₂ : Akita.OpeningKey (Akita.Key30.level₂ r).opening)
    (block₂ : Fin (Akita.Key30.level₂ r).shape.blocks → Coord)
    (β₃ : Module.Basis (Fin (Akita.Key30.level₃ r).opening.planes) Akita.Zq E)
    (key₃ : Akita.Key (Akita.Key30.level₃ r).shape)
    (openKey₃ : Akita.OpeningKey (Akita.Key30.level₃ r).opening)
    (block₃ : Fin (Akita.Key30.level₃ r).shape.blocks → Coord)
    (key₄ : Akita.Key Akita.Key30.level₄.shape)
    (openKey₄ : Akita.OpeningKey Akita.Key30.level₄.opening)
    (block₄ : Fin Akita.Key30.level₄.shape.blocks → Coord)
    (key₅ : Akita.Key Akita.Key30.level₅.shape)
    (openKey₅ : Akita.OpeningKey Akita.Key30.level₅.opening)
    (block₅ : Fin Akita.Key30.level₅.shape.blocks → Coord)
    (key₆ : Akita.Key Akita.Key30.level₆.shape)
    (openKey₆ : Akita.OpeningKey Akita.Key30.level₆.opening)
    (block₆ : Fin Akita.Key30.level₆.shape.blocks → Coord)
    (matrix : Matrix (Fin Akita.Key30.terminal.innerRank)
          (Fin Akita.Key30.terminal.blockLength × Fin Akita.Key30.terminal.sourceDigits)
          (Akita.Rq Akita.Key30.terminal.innerDegree))
    (blockL : Fin Akita.Key30.terminal.blocks → Coord)
    {total stage : ℕ}
    [nonemptyCoord : Nonempty Coord]
    (shared : (Akita.Key30.noteTower member flat β key openKey block β₁ key₁ openKey₁ block₁ β₂ key₂ openKey₂
          block₂ β₃ key₃ openKey₃ block₃ key₄ openKey₄ block₄ key₅ openKey₅ block₅ key₆ openKey₆ block₆
          matrix blockL total stage).Shared)
    (staged : (Akita.Key30.noteTower member flat β key openKey block β₁ key₁ openKey₁ block₁ β₂ key₂ openKey₂
          block₂ β₃ key₃ openKey₃ block₃ key₄ openKey₄ block₄ key₅ openKey₅ block₅ key₆ openKey₆ block₆
          matrix blockL total stage).Staged shared Akita.Extract.Page.read 0)
    (table : Akita.Extract.Address (Akita.Key30.Wire r E) total → Option Coord → Akita.Replay.CodeSlot E)
    (worked : ∀ (input : Akita.Extract.Address (Akita.Key30.Wire r E) total),
          table input none ∈ Akita.Extract.workZeros (Akita.Replay.CodeSlot E) 57)
    {tables : Fin 3 → Akita.Table}
    (live : ∀ (g : Fin 3) (cell : ℕ), 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    {places : Fin 3 → List E}
    (lengths : ∀ (g : Fin 3), (places g).length = ![30, r.vars, 26] g)
    (fit : Akita.Key30.Fit member flat β key openKey (Akita.Key30.rootDecode E r) β₁ key₁ openKey₁
        (Akita.Key30.decode₁ E r) β₂ key₂ openKey₂
        (Akita.Replay.CodeSlot.open Akita.Common.open64 Akita.Common.open64_fits)
        β₃ key₃ openKey₃
        (Akita.Replay.CodeSlot.open Akita.Common.open64 Akita.Common.open64_fits)
        key₄ openKey₄
        (Akita.Replay.CodeSlot.open Akita.Common.open128 Akita.Common.open128_fits)
        key₅ openKey₅
        Akita.Replay.CodeSlot.kept64
        key₆ openKey₆
        Akita.Replay.CodeSlot.kept64
        Akita.Replay.CodeSlot.kept64
        tables) :
    Finite (Akita.Key30.Wire r E) ∧
      ∃ proof : ℕ → Akita.Key30.Wire r E,
        (RandomOracle.OracleComp.done proof :
            RandomOracle.OracleComp (Akita.Extract.Address (Akita.Key30.Wire r E) total) (Option Coord → Akita.Replay.CodeSlot E)
              (ℕ → Akita.Key30.Wire r E)).QueryBound 0 ∧
        ((proof 0).data.commit = fun g => (Akita.commit (key g) (tables g)).1) ∧
        (proof 0).data.place = places ∧
        ((proof 0).data.value = fun g => Lib.mle (places g) (Akita.lifted E (tables g))) ∧
        (Akita.Key30.noteTower member flat β key openKey block β₁ key₁ openKey₁ block₁ β₂ key₂ openKey₂
          block₂ β₃ key₃ openKey₃ block₃ key₄ openKey₄ block₄ key₅ openKey₅ block₅ key₆ openKey₆ block₆
          matrix blockL total stage).accepts shared Akita.Extract.Page.read
          (((Akita.Key30.noteTower member flat β key openKey block β₁ key₁ openKey₁ block₁ β₂ key₂ openKey₂
            block₂ β₃ key₃ openKey₃ block₃ key₄ openKey₄ block₄ key₅ openKey₅ block₅ key₆ openKey₆ block₆
            matrix blockL total stage).body shared Akita.Extract.Page.read 0
              ((Akita.Key30.noteTower member flat β key openKey block β₁ key₁ openKey₁ block₁ β₂ key₂ openKey₂
              block₂ β₃ key₃ openKey₃ block₃ key₄ openKey₄ block₄ key₅ openKey₅ block₅ key₆ openKey₆ block₆
              matrix blockL total stage).accepts shared Akita.Extract.Page.read)).protocol.final
            (RandomOracle.OracleComp.done proof) table) :=
  @NightstreamFPrime.Spec.Compression.Akita.Key30.noteTower_accepts E fieldE fintypeE decidableEqE algebraZqE
    degree2E Coord fintypeCoord decidableEqCoord r member flat β key openKey block β₁ key₁ openKey₁ block₁ β₂
    key₂ openKey₂ block₂ β₃ key₃ openKey₃ block₃ key₄ openKey₄ block₄ key₅ openKey₅ block₅ key₆ openKey₆ block₆
    matrix blockL total stage nonemptyCoord shared staged table worked tables live places lengths fit

end NightstreamFPrime.Claims.AkitaOpening30
