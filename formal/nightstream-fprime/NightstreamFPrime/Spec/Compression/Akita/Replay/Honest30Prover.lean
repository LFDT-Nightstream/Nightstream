import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Search
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Honest

/-! The named properties of the model honest prover with the response nonce search on the table
`codeTableB30` of a row of `key30.aks` for the first-stop argument of byte-level completeness:
the wire messages, the answers, the statement at the wire message 0, the matrix of the statement
of the terminal, and the works (Akita revision `d50f700`, `VerifierTranscript::check_grind`;
ePrint 2026/1983, revision of 2026-11-23, (146), (153), Lemma 10.7, Theorem 10.9 and
Section 10.3).

- `wired30_honest`, `answered30_honest`: the wire message `j ≤ total` of the transcript
  `pointB30` of `honest30` is the message `j` of `honest30`, and its answer `j < total` is
  `reply30 j` on the state before `limitAt j` of the replay of the bytes of `honest30`.
- `stated30_honest`: the commitments, values and points of the wire message 0 (`base30`) are those
  of `note30`, from the statement hypothesis of (H).
- `matrixed30_honest`: the statement of the terminal in the wire message 586 has the matrix
  `matrixOf` of the setup of the terminal: `terminalStep` puts the matrix of the terminal of
  `tower30` there.
- `stepOk_work30`: on the bytes of wire messages with `PowFound30`, the step of each work after a
  run with no stop before it has no stop (`StepOk`). `bits30_le_57`: each work bit count is at most
  57. `work30_honest`: the field `work` of `presents30Upto_honest` for `honest30`, after a run with
  no stop before `limitAt k`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address Prefix Page wireAddress workZeros
  lastWire)

open Replayer

section Work

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)
  {wires : ℕ → Key30.Wire r E}

local notation "dataOf" =>
  bytesOf30 r pub wires (workB30 E r pub wires) fun j => Fin.val (Extract.Page.nonce (wires j))

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0 (dataOf)))

local notation "placedMsgs" => List.toArray (Encode.place pub.ops.toList 0 (dataOf))

/-- On the bytes of the honest run of the wire messages `wires` with `PowFound30`, the step of each
work has no stop after a run with no stop before it. -/
theorem stepOk_work30 (digests : ∀ bytes, (pub.digest bytes).size = 32)
    (payload : PayloadFit30 E r pub wires) (found : PowFound30 pub (placedProof) (placedMsgs))
    {c : ℕ} {site : Site} {level bits : ℕ} (at_ : pub.ops[c]? = some (.work site level bits))
    (before : (runFrom pub (placedProof) (placedMsgs) (pub.ops.zipIdx.toList.take c)
      (channelStart pub)).1 = .ok ()) :
    StepOk pub (placedProof) (placedMsgs) c := by
  intro op at'
  rw [at_] at at'
  obtain rfl := Option.some.inj at'
  exact step_work30 E r pub digests payload found at_ before

end Work

/-- Each work bit count of the opening of `key30.aks` is at most 57. -/
theorem bits30_le_57 (k : ℕ) : bits30.flatten.getD k 0 ≤ 57 := by
  rcases Nat.lt_or_ge k bits30.flatten.length with below | above
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem below]
    exact (bits30_le_word _ (List.getElem_mem below)).trans (by decide)
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none above]
    exact Nat.zero_le _

section Prover

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {r : Key30.Row}
  (member : r ∈ Key30.rows) (pub : Public) (block : (Key30.root r).Block → Coord)
  (block₁ : (Key30.level₁ r).Block → Coord) (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  (total : ℕ) {tables : Fin 3 → Table} {places : Fin 3 → List E}

local notation "searchOf" =>
  search30 E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total tables places

local notation "tableOf" =>
  codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub

local notation "proofOf" => Key30.honest30 (searchOf) (tableOf)

local notation "dataOf" =>
  bytesOf30 r pub (proofOf) (workB30 E r pub (proofOf))
    fun j => Fin.val (Extract.Page.nonce ((proofOf) j))

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0 (dataOf)))

local notation "placedMsgs" => List.toArray (Encode.place pub.ops.toList 0 (dataOf))

local notation "pointOf" =>
  pointB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member total (proofOf)

local notation "ranTo" k =>
  Prod.fst (runFrom pub (placedProof) (placedMsgs)
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

omit [Nonempty Coord] in
/-- The wire message `j ≤ total` of the transcript `pointB30` of `honest30` is the message `j` of
`honest30`. -/
theorem wired30_honest {j : ℕ} (le : j ≤ total) : (pointOf).wire j = (proofOf) j :=
  pointB30_wire E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member total _ le

omit [Nonempty Coord] in
/-- The work slot of each answer of the transcript `pointB30` of a proof has 57 zero work bits. -/
theorem pointB30_none (proof : ℕ → Key30.Wire r E) {j : ℕ} (lt : j < total)
    {reply : Option Coord → CodeSlot E}
    (answered : (pointB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member
      total proof).reply j = some reply) :
    reply none ∈ workZeros (CodeSlot E) 57 := by
  have replied : (pointB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member
      total proof).reply j = some ((tableOf) (wireAddress proof total j)) :=
    Extract.final_reply (.done proof) _ lt
  rw [replied] at answered
  obtain rfl := Option.some.inj answered
  exact codeTableB30_none E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub _

omit [Nonempty Coord] in
/-- The statement of the public input at the wire message 0 of `honest30`: its commitments, values
and points are those of `note30` of each replay, when the statement hypothesis of (H) holds. -/
theorem stated30_honest
    (stated : ∀ s : Replayer,
      (noteOf30 (E := E) r pub s (fun _ => 0) 0).commit = (base30 r pub tables places).data.commit ∧
      (noteOf30 (E := E) r pub s (fun _ => 0) 0).value = (base30 r pub tables places).data.value ∧
      (noteOf30 (E := E) r pub s (fun _ => 0) 0).point = (base30 r pub tables places).data.point)
    (proof : ByteArray) (messages : Array Message) (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree) :
    ((proofOf) 0).data.commit = (note30 (E := E) r pub proof messages tLast eLast).commit ∧
      ((proofOf) 0).data.value = (note30 (E := E) r pub proof messages tLast eLast).value ∧
      ((proofOf) 0).data.point = (note30 (E := E) r pub proof messages tLast eLast).point := by
  have zero : (proofOf) 0 = base30 r pub tables places := ite_eq_left rfl
  obtain ⟨committed, valued, placed⟩ := stated (fused30 pub proof messages 0)
  rw [zero]
  exact ⟨committed.symm, valued.symm, placed.symm⟩

/-- The answer of the stage `j < total` of the transcript `pointB30` of `honest30` is `reply30 j` on
the state before `limitAt j` of the replay of the bytes of `honest30` with the work nonces
`workB30` and its response nonces (the hypothesis `answered` of `presents30Upto_honest`). -/
theorem answered30_honest {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (small : zMax < 2 ^ 32)
    (digests : ∀ bytes, (pub.digest bytes).size = 32) (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (admitted : Key30.Admitted30 (searchOf) (tableOf)) {j : ℕ} (lt : j < total) :
    (pointOf).reply j = some (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL j
      (stateBefore pub (placedProof) (placedMsgs) pub.ops (limitAt pub.ops.toList j))) :=
  pointB30_code E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member total digests
    (payloadFit30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      layout scripted small injective injective₁ injective₂ injective₃ injective₄ injective₅
      injective₆ injectiveL inside live lengths admitted) lt

/-- The matrix of the statement of the terminal in the wire message 586 of `honest30` is the
matrix `matrixOf` of the setup of the terminal (the hypothesis `matrixed` of
`presents30Upto_honest`): the step `terminalStep` gives the statement `TerminalStatement.ofPoint`
with the matrix of the terminal of `tower30`. -/
theorem matrixed30_honest (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (admitted : Key30.Admitted30 (searchOf) (tableOf)) :
    ((proofOf) 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub) := by
  obtain ⟨noted, staged⟩ := search30_noted E member pub block block₁ block₂ block₃ block₄ block₅
    block₆ blockL total (tables := tables) (places := places) injective injective₁ injective₂
    injective₃ injective₄ injective₅ injective₆ injectiveL inside
  have worked : ∀ input : Address (Key30.Wire r E) total, (tableOf) input none ∈
      workZeros (CodeSlot E) 57 :=
    codeTableB30_none E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub
  have valued := base30_valued E pub (tables := tables) lengths
  obtain ⟨-, e₉, -, stated, -⟩ := Key30.reachL _ noted staged worked rfl valued live admitted
  obtain ⟨-, -, -, -, -, -, -, f₉, p₉⟩ :=
    Key30.early_prefixes _ noted staged worked rfl valued live admitted
  have e₉' : (Key30.early₉ (searchOf) (tableOf)).length = 586 := e₉
  have at₉ := Key30.honest30_prefix (searchOf) (tableOf) f₉ p₉
  rw [e₉'] at at₉
  rw [at₉]
  clear at₉ f₉ p₉ e₉ e₉'
  generalize Key30.early₉ (searchOf) (tableOf) = e at stated ⊢
  exact congrArg (fun st : TerminalStatement Key30.terminal E => st.matrix) stated

/-- The field `work` of `presents30Upto_honest` for `honest30`: after a run with no stop before
`limitAt k`, at each stage `j ≤ k` the work slot of the answer has the work bits of the stage
(`codeTableB30_none`), and with `PowFound30` the step of the work of the stage has no stop. -/
theorem work30_honest {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (small : zMax < 2 ^ 32)
    (digests : ∀ bytes, (pub.digest bytes).size = 32) (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (admitted : Key30.Admitted30 (searchOf) (tableOf))
    (found : PowFound30 pub (placedProof) (placedMsgs)) {k : ℕ} (ran : ranTo k) :
    ∀ j ≤ k, j < 587 → ∀ reply, (pointOf).reply j = some reply →
      (reply none ∈ workZeros (CodeSlot E) (bits30.flatten.getD j 0) ↔
        StepOk pub (placedProof) (placedMsgs) ((workIndices30 r).getD j 0)) := by
  intro j le below reply answered
  have zeros : reply none ∈ workZeros (CodeSlot E) 57 :=
    pointB30_none E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total _
      (by omega) answered
  refine ⟨fun _ => ?_, fun _ => Extract.workZeros_anti (CodeSlot E) (bits30_le_57 j) zeros⟩
  have erased := erased30 layout scripted
  have bits : (stageTable30 r).Bits pub :=
    (closed30 member).bits_of_scripted ⟨zMax, rice, layout⟩ scripted
  obtain ⟨site, level, at_⟩ := bits j below
  rw [(stageTable30 r).stageIndex_lt pub below] at at_
  have lower := limitAt30_lower member erased below
  dsimp only [stageTable30] at at_ lower
  have mono := limitAt_mono pub.ops.toList le
  have before := runFrom_take_ok pub (placedProof) (placedMsgs) _ ((workIndices30 r).getD j 0) _ ran
  rw [List.take_take, Nat.min_eq_left (by omega)] at before
  exact stepOk_work30 E r pub digests (payloadFit30_honest E member pub block block₁ block₂ block₃
    block₄ block₅ block₆ blockL total layout scripted small injective injective₁ injective₂
    injective₃ injective₄ injective₅ injective₆ injectiveL inside live lengths admitted) found at_
    before

end Prover

end NightstreamFPrime.Spec.Compression.Akita.Replay
