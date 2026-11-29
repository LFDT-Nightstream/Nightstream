import NightstreamFPrime.Spec.Compression.Akita.Key30Accept
import NightstreamFPrime.Spec.Compression.Akita.Replay.Link30Root
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinNote

/-! The wire messages and the tower data of the model for the replay of a row of `key30.aks`
(Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, Section 8.2 and
Section 9 with (136) and Lemma 9.1; `Key30.noteTower` of `Key30Accept.lean`).

- `rootClaimIn30`, `offClaimIn`, `packClaimIn`, `terminalStatementIn30` and `responseIn30` are the
  claims of the root, of level 1 and of the levels 2 and 3, and the statement and the response of
  the terminal from the recorded values of a state of the replay: the claims of
  `key30_rootLink_before`, `key30_offLink_before`, `key30_packLink_before` and
  `verifyProof_key30_terminal`. The claims of the levels 4 to 6 are `traceClaimIn`
  (`key30_traceLink_before`).
- `noteOf30` is the `Key30.Note` of these values for one state, and `note30` is the note with each
  value on the state of its link.
- `setup30`, `full30` and `flat30` are the setup prefixes of the folds and of the terminal of the
  replay, and the table of the first `2^23` elements of the setup vector.
- `Registered30` is the premise of Akita Lemma 9.1 ("correct preprocessing") for a public input:
  the payload of `Public.setupRows` is the commitment of the Lean algorithm `commit` for
  `flat30`, under the key of the group 0 of level 1.
- `tower30` is `Key30.noteTower` with the basis `basis20`, the setup prefix `flat30`, the matrices
  `A`, `B` and `D` of the root as the views of this setup prefix, and the matrices of the setup
  prefixes of the replay for the other levels. `tower30_shared` is `Key30.Tower.Shared` for it.
  `root30_over`: the statement of a claim with the matrices of the root of `tower30` is the
  statement of the replay over the setup prefix.
  `tower30_drawn` gives `Key30.Tower.Drawn` from injective coordinates, the stage 586 of the
  terminal and `Key20.Kept`.
- `offloadCheck_cast` and `tower30_scan`: the check of the root of `tower30`, with the split
  `Key30.Tower.scan`, is `offloadCheck` with the split `Batch.codeScan` of the game of the root
  (`key30_root_before`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

section Note

variable (r : Key30.Row) (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- The claim of the root fold of `RootLinked` on the state `s` (`key30_rootLink_before`). -/
noncomputable def rootClaimIn30 (s : Replayer) : (Key30.root r).Claim E :=
  let ϑ := fun g : Fin 3 =>
    (((recordedIn s ⟨0, "row_coefficients", none⟩).getD g Ext.zero).into : E)
  let v := fun g : Fin 3 => (((pub.groups.flatMap (·.value)).getD g Ext.zero).into : E)
  let ρ := rootPoint20 pub
  let a := fun g => Nat.log 2 ((Key30.root r).opening g).stride
  let b := fun g => Nat.log 2 ((Key30.root r).opening g).carrierDegree
  let m := fun g => Nat.log 2 ((Key30.root r).shape g).blockLength
  let pack := fun g => ((ρ g).take (a g)).map (Ext.into (E := E))
  let tail := fun g => (((ρ g).drop (a g)).take (b g)).map (Ext.into (E := E))
  let position := fun g => (((ρ g).drop (a g + b g)).take (m g)).map (Ext.into (E := E))
  let block := fun g => ((ρ g).drop (a g + b g + m g)).map (Ext.into (E := E))
  let run := fun g => groupRun (fun k => (Key30.root r).shape (groupOrder 3 k))
    (Key30.root r).openRank (Key30.root r).chain (fun k => .root (groupOrder 3 k).val)
    ((groupOrder 3).symm g)
  ⟨fun g => payloadOf ((Key30.root r).shape g).chain _ _
      (commitmentRows ((pub.groups[g.val]?.map (·.commitment)).getD .empty)
        ((run g).degree * (run g).count)),
    payloadOf (Key30.root r).chain _ _ ((s.fields.get? ⟨0, "opening_payload", none⟩).getD #[]),
    fun g => Point.ofSegments ((Key30.root r).opening g) (block g) (position g) (pack g) (tail g),
    ϑ, ∑ g, ϑ g * v g⟩

/-- The values `(s_{ρ_S}, v_W)` of the two claims of level 1 on the state `s` (Akita (136)). -/
def offValueIn (s : Replayer) (g : Fin 2) : Ext :=
  ![firstIn s ⟨0, "stage3.prefix_evaluation", none⟩, firstIn s ⟨0, "witness_evaluation", none⟩] g

/-- The points `(ρ_S, r_2)` of the two claims of level 1 on the state `s` (Akita (136)). -/
def offPointIn (s : Replayer) (g : Fin 2) : List Ext :=
  ![(recordedIn s ⟨0, "stage3.point", none⟩).toList,
    (recordedIn s ⟨0, "fused.point", none⟩).toList] g

/-- The claim of level 1 of `Tier.Offloaded` and of the second `RootLinked` on the states `s` and
`s'` (`key30_offLink_before`). -/
noncomputable def offClaimIn (s s' : Replayer) : (Key30.level₁ r).Claim E :=
  let ϑ := fun g : Fin 2 =>
    (((recordedIn s' ⟨1, "row_coefficients", none⟩).getD g Ext.zero).into : E)
  let v := fun g : Fin 2 => ((offValueIn s g).into : E)
  let ρ := offPointIn s
  let a := fun g => Nat.log 2 ((Key30.level₁ r).opening g).stride
  let b := fun g => Nat.log 2 ((Key30.level₁ r).opening g).carrierDegree
  let m := fun g => Nat.log 2 ((Key30.level₁ r).shape g).blockLength
  let pack := fun g => ((ρ g).take (a g)).map (Ext.into (E := E))
  let tail := fun g => (((ρ g).drop (a g)).take (b g)).map (Ext.into (E := E))
  let position := fun g => (((ρ g).drop (a g + b g)).take (m g)).map (Ext.into (E := E))
  let block := fun g => ((ρ g).drop (a g + b g + m g)).map (Ext.into (E := E))
  ⟨fun g => payloadOf ((Key30.level₁ r).shape g).chain _ _
      (![pub.setupRows, (s'.fields.get? ⟨0, "next_witness", none⟩).getD #[]] g),
    payloadOf (Key30.level₁ r).chain _ _ ((s'.fields.get? ⟨1, "opening_payload", none⟩).getD #[]),
    fun g => Point.ofSegments ((Key30.level₁ r).opening g) (block g) (position g) (pack g)
      (tail g),
    ϑ, ∑ g, ϑ g * v g⟩

/-- The claim of the level `level + 1` (the level `L'`) of `Tier.Linked` on the states `s` and
`s'` (`key30_packLink_before`). -/
noncomputable def packClaimIn (level : ℕ) (L' : Key20.Level) (s s' : Replayer) :
    Extract.Claim L'.opening E :=
  let r2 := (recordedIn s ⟨level, "fused.point", none⟩).toList
  let a := Nat.log 2 L'.opening.stride
  let b := Nat.log 2 L'.opening.carrierDegree
  let m := Nat.log 2 L'.shape.blockLength
  let pack := (r2.take a).map (Ext.into (E := E))
  let tail := ((r2.drop a).take b).map (Ext.into (E := E))
  let position := ((r2.drop (a + b)).take m).map (Ext.into (E := E))
  let block := (r2.drop (a + b + m)).map (Ext.into (E := E))
  ⟨payloadOf L'.shape.chain _ _ ((s'.fields.get? ⟨level, "next_witness", none⟩).getD #[]),
    payloadOf L'.opening.chain _ _
      ((s'.fields.get? ⟨level + 1, "opening_payload", none⟩).getD #[]),
    Point.ofSegments L'.opening block position pack tail,
    (firstIn s ⟨level, "witness_evaluation", none⟩).into⟩

/-- The setup prefix of the fold of the level `ℓ` of `layout30 r`. -/
def setup30 (ℓ : Fin 7) : Array Fq := (pub.setupFor (fold30 r ℓ).setupCount).getD #[]

/-- The setup prefix of the terminal. -/
def full30 : Array Fq := (pub.setupFor pub.layout.terminal.setupCount).getD #[]

/-- The table of the first `2^23` elements of the setup vector: the setup prefix `S^♭` of Akita
Section 9. -/
def flat30 : Table := fun p =>
  (Poly.get ((pub.setupFor (2 ^ Key30.setupVars)).getD #[]) p).toZq

/-- The statement of the terminal of `verifyProof_key30_terminal` on the state `s`, for the last
block `tLast` of `t`. -/
noncomputable def terminalStatementIn30 (s : Replayer)
    (tLast : ℕ → Rq Key30.terminal.innerDegree) : TerminalStatement Key30.terminal E :=
  let r2 := (recordedIn s ⟨6, "fused.point", none⟩).toList
  let ρ := (recordedIn s ⟨7, "tensor.sumcheck.point", none⟩).toList
  let η := firstIn s ⟨7, "tensor.eta", none⟩
  Extract.TerminalStatement.ofPoint (And.right (And.right (And.right Key30.quarters)))
    (matrixOf Key30.terminal (full30 pub))
    (stateOf Key30.terminal (terminalMessagesIn s 7) tLast)
    ((blockPoint Key30.terminal ρ).map (Ext.into (E := E)))
    ((positionPoint Key30.terminal ρ).map (Ext.into (E := E)))
    ((packPoint Key30.terminal ρ).map (Ext.into (E := E)))
    (mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into))
    (firstIn s ⟨7, "tensor.final_claims", none⟩).into

/-- The response `z` of the payload of the terminal on the state `s`, and 0 when the payload does
not decode. -/
def responseIn30 (s : Replayer) : Array ℤ :=
  (Golomb.decode pub.layout.terminal.params (terminalMessagesIn s 7).payload).getD #[]

/-- The data of a wire message of the model from one state `s` of the replay: the commitments,
values and points of the public statement, the two claims of level 1 with their commitments,
the claims of the levels 0 to 6 with their commitments, and the state with the last block
`tLast`, the statement, the clear partials with the last block `eLast` and the response of the
terminal, each on the recorded values of `s`. -/
noncomputable def noteOf30 (s : Replayer) (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree) : Key30.Note r E where
  commit := (rootClaimIn30 (E := E) r pub s).payload
  value g := (((pub.groups.flatMap (·.value)).getD g Ext.zero).into : E)
  point g i := (((rootPoint20 pub g).getD i Ext.zero).into : E)
  claim := rootClaimIn30 r pub s
  commit₁ := (offClaimIn (E := E) r pub s s).payload 1
  commits := (offClaimIn (E := E) r pub s s).payload
  values g := ((offValueIn s g).into : E)
  points g i := (((offPointIn s g).getD i Ext.zero).into : E)
  claim₁ := offClaimIn r pub s s
  commit₂ := (packClaimIn (E := E) 1 (Key30.level₂ r) s s).payload
  claim₂ := packClaimIn 1 (Key30.level₂ r) s s
  commit₃ := (packClaimIn (E := E) 2 (Key30.level₃ r) s s).payload
  claim₃ := packClaimIn 2 (Key30.level₃ r) s s
  commit₄ := (traceClaimIn (E := E) s 3 Key30.level₄ Key30.quarters.1).payload
  claim₄ := traceClaimIn s 3 Key30.level₄ Key30.quarters.1
  commit₅ := (traceClaimIn (E := E) s 4 Key30.level₅ Key30.quarters.2.1).payload
  claim₅ := traceClaimIn s 4 Key30.level₅ Key30.quarters.2.1
  commit₆ := (traceClaimIn (E := E) s 5 Key30.level₆ Key30.quarters.2.2.1).payload
  claim₆ := traceClaimIn s 5 Key30.level₆ Key30.quarters.2.2.1
  state := stateOf Key30.terminal (terminalMessagesIn s 7) tLast
  statement := terminalStatementIn30 pub s tLast
  partials := partialsOf Key30.terminal (terminalMessagesIn s 7) eLast
  response := zSource Key30.terminal (responseIn30 pub s)
  trace := Extract.Trace.empty 5 16384

/-- The state of the replay before the `fused.end` of the level `ℓ` of `pub.ops`. -/
abbrev fused30 (ℓ : ℕ) : Replayer :=
  stateBefore pub proof messages pub.ops (fusedIndex pub.layout ℓ)

/-- The state before the terminal: the last operation of the script. -/
abbrev terminalState30 : Replayer := stateBefore pub proof messages pub.ops (pub.ops.size - 1)

/-- The data of a wire message of the model for the replay of a proof of a row of `key30.aks`:
each claim on the state before the `fused.end` of its level (`key30_rootLink_before`,
`key30_offLink_before`, `key30_packLink_before`, `key30_traceLink_before`), and the data of the
terminal on the state before the terminal, with the last block `tLast` of `t` and the last block
`eLast` of `e`. -/
noncomputable def note30 (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree) : Key30.Note r E where
  commit := (rootClaimIn30 (E := E) r pub (fused30 pub proof messages 0)).payload
  value g := (((pub.groups.flatMap (·.value)).getD g Ext.zero).into : E)
  point g i := (((rootPoint20 pub g).getD i Ext.zero).into : E)
  claim := rootClaimIn30 r pub (fused30 pub proof messages 0)
  commit₁ := (offClaimIn (E := E) r pub (fused30 pub proof messages 0)
    (fused30 pub proof messages 1)).payload 1
  commits := (offClaimIn (E := E) r pub (fused30 pub proof messages 0)
    (fused30 pub proof messages 1)).payload
  values g := ((offValueIn (fused30 pub proof messages 0) g).into : E)
  points g i := (((offPointIn (fused30 pub proof messages 0) g).getD i Ext.zero).into : E)
  claim₁ := offClaimIn r pub (fused30 pub proof messages 0) (fused30 pub proof messages 1)
  commit₂ := (packClaimIn (E := E) 1 (Key30.level₂ r) (fused30 pub proof messages 1)
    (fused30 pub proof messages 2)).payload
  claim₂ := packClaimIn 1 (Key30.level₂ r) (fused30 pub proof messages 1)
    (fused30 pub proof messages 2)
  commit₃ := (packClaimIn (E := E) 2 (Key30.level₃ r) (fused30 pub proof messages 2)
    (fused30 pub proof messages 3)).payload
  claim₃ := packClaimIn 2 (Key30.level₃ r) (fused30 pub proof messages 2)
    (fused30 pub proof messages 3)
  commit₄ := (traceClaimIn (E := E) (fused30 pub proof messages 4) 3 Key30.level₄
    Key30.quarters.1).payload
  claim₄ := traceClaimIn (fused30 pub proof messages 4) 3 Key30.level₄ Key30.quarters.1
  commit₅ := (traceClaimIn (E := E) (fused30 pub proof messages 5) 4 Key30.level₅
    Key30.quarters.2.1).payload
  claim₅ := traceClaimIn (fused30 pub proof messages 5) 4 Key30.level₅ Key30.quarters.2.1
  commit₆ := (traceClaimIn (E := E) (fused30 pub proof messages 6) 5 Key30.level₆
    Key30.quarters.2.2.1).payload
  claim₆ := traceClaimIn (fused30 pub proof messages 6) 5 Key30.level₆ Key30.quarters.2.2.1
  state := stateOf Key30.terminal
    (terminalMessagesIn (terminalState30 pub proof messages) 7) tLast
  statement := terminalStatementIn30 pub (terminalState30 pub proof messages) tLast
  partials := partialsOf Key30.terminal
    (terminalMessagesIn (terminalState30 pub proof messages) 7) eLast
  response := zSource Key30.terminal (responseIn30 pub (terminalState30 pub proof messages))
  trace := Extract.Trace.empty 5 16384

end Note

section Tower

variable {r : Key30.Row} (member : r ∈ Key30.rows) (pub : Public) {Coord : Type}

/-- The premise of Akita Lemma 9.1 ("correct preprocessing") for the public input `pub` of a row
of `key30.aks`: the payload of the commitment rows `Public.setupRows` of the verifier setup is the
output of the Lean commitment algorithm `commit` for the setup prefix `flat30`, under the key of
the group 0 of level 1 of the replay. -/
def Registered30 (r : Key30.Row) (pub : Public) : Prop :=
  payloadOf ((Key30.level₁ r).shape 0).chain _ _ pub.setupRows =
    (commit (Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape 0))
      (flat30 pub)).1

variable [Fintype E] [DecidableEq E]

/-- The setup prefix of `tower30` as a vector of `2^23` cells: `flat30` with zeros after the cells
of the group 0 of level 1. -/
def prefix30 (r : Key30.Row) (pub : Public) : Fin (2 ^ Key30.setupVars) → Zq :=
  fun p => Shape.pad (Batch.shape (Key30.level₁ r) 0) (flat30 pub) p

/-- The matrices `A` and `B` of each group of the root of `tower30`: the views of `prefix30`, with
the compression maps of the setup prefix of the root fold of the replay. -/
noncomputable def rootKey30 (r : Key30.Row) (pub : Public) (g : Fin 3) :
    Akita.Key ((Key30.root r).shape g) :=
  ⟨Setup.shared (prefix30 r pub) ((Key30.root r).shape g).innerDegree
      ((Key30.root r).shape g).innerRank _ ((Key30.root r).shape g).innerSetupCode,
    Setup.shared (prefix30 r pub) ((Key30.root r).shape g).outerDegree
      ((Key30.root r).shape g).outerRank _ ((Key30.root r).shape g).outerSetupCode,
    PathKey.ofSetup (flatOf (setup30 r pub 0)) ((Key30.root r).shape g).chain⟩

/-- The matrix `D` of the root of `tower30`: the view of `prefix30`, with the compression maps of
the setup prefix of the root fold of the replay. -/
noncomputable def rootOpenKey30 (r : Key30.Row) (pub : Public) : (Key30.root r).OpenKey :=
  ⟨Setup.shared (prefix30 r pub) (Key30.root r).openDegree (Key30.root r).openRank _
    (Key30.root r).openSetupCode, PathKey.ofSetup (flatOf (setup30 r pub 0)) (Key30.root r).chain⟩

omit [Fintype E] [DecidableEq E] in
/-- The statement of a claim of the root with the matrices of `tower30` is the statement
`batchStatementFor` of the replay over the setup prefix `prefix30`, when the statement of the
replay is the statement of the claim (`key30_rootLink_before`). -/
theorem root30_over (r : Key30.Row) (pub : Public) (claim : (Key30.root r).Claim E)
    {points : ℕ → List Ext} {data : RhsRun → Array Fq} {source : Fin 3 → RhsSource}
    {coefficients claims : Array Ext}
    (linked : batchStatementFor (E := E) (Key30.root r) (setup30 r pub 0) points data source
        coefficients claims =
      claim.statement
        (batchStatementFor (E := E) (Key30.root r) (setup30 r pub 0) points data source
          coefficients claims).key
        (batchStatementFor (E := E) (Key30.root r) (setup30 r pub 0) points data source
          coefficients claims).openKey) :
    claim.statement (rootKey30 r pub) (rootOpenKey30 r pub) =
      (batchStatementFor (E := E) (Key30.root r) (setup30 r pub 0) points data source
        coefficients claims).over (prefix30 r pub) :=
  (congrArg (fun st : (Key30.root r).Statement E => st.over (prefix30 r pub)) linked).symm ▸ rfl

/-- The tower data `Key30.noteTower` of the replay of `pub` for the row `r`: the basis `basis20`,
the setup prefix `flat30`, the matrices `A`, `B` and `D` of the root as the views of this setup
prefix with the compression maps of the setup prefix of the root fold, the matrices `Key.ofSetup`
and `OpeningKey.ofSetup` of the setup prefix of each fold 1 to 6 of `layout30 r`, and `matrixOf`
of the setup prefix of the terminal, with the coordinates `block` to `blockL` of the fold
challenges, `total` stages and the fold challenge of the terminal at `stage`. -/
noncomputable def tower30 (block : (Key30.root r).Block → Coord)
    (block₁ : (Key30.level₁ r).Block → Coord)
    (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
    (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
    (block₄ : Fin Key30.level₄.shape.blocks → Coord)
    (block₅ : Fin Key30.level₅.shape.blocks → Coord)
    (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
    (total stage : ℕ) : Key30.Tower r member E (Key30.Wire r E) Coord total :=
  Key30.noteTower member (flat30 pub) (fun _ => basis20 E)
    (rootKey30 r pub) (rootOpenKey30 r pub) block (fun _ => basis20 E)
    (fun g => Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape g))
    ⟨Setup.shared (flatOf (setup30 r pub 1)) (Key30.level₁ r).openDegree (Key30.level₁ r).openRank _
      (Key30.level₁ r).openSetupCode,
      PathKey.ofSetup (flatOf (setup30 r pub 1)) (Key30.level₁ r).chain⟩
    block₁ (basis20 E) (Key.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).shape)
    (OpeningKey.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).opening) block₂ (basis20 E)
    (Key.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).shape)
    (OpeningKey.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).opening) block₃
    (Key.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.shape)
    (OpeningKey.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.opening) block₄
    (Key.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.shape)
    (OpeningKey.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.opening) block₅
    (Key.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.shape)
    (OpeningKey.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.opening) block₆
    (matrixOf Key30.terminal (full30 pub)) blockL total stage

variable {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}
  {total stage : ℕ}

/-- `Key30.Tower.Shared` for `tower30`: the matrices `A`, `B` and `D` of the root are the views of
its setup prefix. -/
theorem tower30_shared :
    (tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      stage).Shared :=
  ⟨fun _ => ⟨rfl, rfl⟩, rfl⟩

open NightstreamFPrime.Spec.Compression.Akita.Extract in
/-- `Key30.Tower.Drawn` for `tower30`: the coordinates of the fold challenges of each level and of
the terminal are injective, the fold challenge of the terminal is the stage 586 after the 586
stages of the two batching stages, the root and the levels 1 to 6, a stage of the transcript, and
`Key20.Kept` holds. The commitment `registry` of the tower is the commitment of `flat30` by
definition, so the premise of Akita Lemma 9.1 is not a hypothesis here (`Registered30`). -/
theorem tower30_drawn [Fintype Coord] [DecidableEq Coord] [Nonempty Coord]
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (inside : 586 < total) (kept : Key20.Kept) :
    (tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).Drawn (tower30_shared member pub) Page.read 0 := by
  have row : r = Key30.w26 ∨ r = Key30.w27 := by simpa [Key30.rows] using member
  refine ⟨injective, injective₁, ⟨flat30 pub, rfl, rfl, rfl⟩, injective₂, injective₃, injective₄,
    injective₅, injective₆, ?_, inside, injectiveL, rfl, kept⟩
  simp only [tower30, Key30.noteTower, Key30.terminalOf, Tier.finish, Tier.tensored, Tier.pinned,
    offBatch, committedTraceSq, committedTrace, liftFold, liftBatch, List.length_append,
    foldCosts_length, foldCostsSq_length, setupCosts, tensorCosts, List.length_cons,
    List.length_replicate]
  rcases row with rfl | rfl <;> decide

end Tower

section Scan

variable [Fintype E] [DecidableEq E]

omit [Degree2 E] in
/-- `offloadCheck` for two equal reductions with two equal splits of the public weight. -/
theorem offloadCheck_cast {R R' : Reduction E} (same : R = R') (b : ℕ) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (w : Table) (ν : ℕ) (flat : Table)
    (scan : SetupScan R ν flat) (scan' : SetupScan R' ν flat) (alike : HEq scan scan') :
    offloadCheck R b support bin w ν flat scan = offloadCheck R' b support bin w ν flat scan' := by
  subst same
  rw [eq_of_heq alike]

omit [Degree2 E] [DecidableEq E] in
/-- A split of the public weight of the root for a statement, moved to an equal statement, is the
same split. -/
theorem scan30_cast {r : Key30.Row} (β : ∀ g, Module.Basis (Fin ((Key30.root r).planes g)) Zq E)
    {st st' : (Key30.root r).Statement E} (same : st' = st) (challenge : (Key30.root r).Challenge)
    (μ : ℕ) (fits : (Key30.root r).cells ≤ 2 ^ μ) (base digits : ℕ)
    (room : (Key30.root r).quotientRoom digits ≤ 2 ^ μ) (batch : ℕ)
    (rowsFit : (Key30.root r).rowCount + 1 ≤ 2 ^ batch) (ν : ℕ) (flat : Table)
    (scan : SetupScan (Batch.liftedReduction β st' challenge μ fits base digits room batch
      rowsFit) ν flat) :
    HEq (same ▸ scan : SetupScan (Batch.liftedReduction β st challenge μ fits base digits room
      batch rowsFit) ν flat) scan := by
  subst same
  rfl

variable {Wire Coord : Type} {total : ℕ} {r : Key30.Row} {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E Wire Coord total) (shared : o.Shared)

omit [Degree2 E] in
/-- The split `Key30.Tower.scan` of the public weight of the root is `Batch.codeScan` for the
statement of the claim of the wire, with the block of `2^7` cells. -/
theorem scan30_heq (wire : Wire) (challenge : (Key30.root r).Challenge) :
    HEq (Key30.Tower.scan shared wire challenge)
      (Batch.codeScan o.β ((o.claim wire).statement o.key o.openKey) challenge Key30.rootVars
        (Key30.root_sized r member).1 8 Key30.quotientDigits₀ (Key30.root_sized r member).2.1
        Key30.rootBatch (Key30.root_sized r member).2.2.1 Key30.setupVars o.flat 7
        (Key30.root_blocked r member) (by decide)) := by
  unfold Key30.Tower.scan
  exact scan30_cast o.β _ challenge _ _ _ _ _ _ _ _ _ _

omit [Degree2 E] in
/-- The check of the root of the tower `o` with `Key30.Tower.Shared`, with the split
`Key30.Tower.scan`, is `offloadCheck` for the statement `stmt` over the setup prefix with the split
`Batch.codeScan` of `stmt`, when the statement of the claim of the wire is `stmt` over the setup
prefix: the form of the game of the root on the replay (`key30_root_before`). -/
theorem scan30_game (wire : Wire) (challenge : (Key30.root r).Challenge) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (w : Table) {stmt : (Key30.root r).Statement E}
    (same : (o.claim wire).statement o.key o.openKey =
      stmt.over fun p : Fin (2 ^ Key30.setupVars) => o.flat p) :
    offloadCheck (Batch.liftedReduction o.β ((o.claim wire).statement o.key o.openKey) challenge
        Key30.rootVars (Key30.root_sized r member).1 8 Key30.quotientDigits₀
        (Key30.root_sized r member).2.1 Key30.rootBatch (Key30.root_sized r member).2.2.1) 8
        support bin w Key30.setupVars o.flat (Key30.Tower.scan shared wire challenge) =
      offloadCheck (Batch.liftedReduction o.β
        (stmt.over fun p : Fin (2 ^ Key30.setupVars) => o.flat p) challenge Key30.rootVars
        (Key30.root_sized r member).1 8 Key30.quotientDigits₀ (Key30.root_sized r member).2.1
        Key30.rootBatch (Key30.root_sized r member).2.2.1) 8 support bin w Key30.setupVars o.flat
        (Batch.codeScan o.β stmt challenge Key30.rootVars (Key30.root_sized r member).1 8
          Key30.quotientDigits₀ (Key30.root_sized r member).2.1 Key30.rootBatch
          (Key30.root_sized r member).2.2.1 Key30.setupVars o.flat 7
          (Key30.root_blocked r member) (by decide)) := by
  have alike := scan30_heq o shared wire challenge
  generalize Key30.Tower.scan shared wire challenge = scan at alike ⊢
  generalize (o.claim wire).statement o.key o.openKey = st at same scan alike ⊢
  subst same
  exact offloadCheck_cast rfl _ _ _ _ _ _ _ _ alike

end Scan

end NightstreamFPrime.Spec.Compression.Akita.Replay
