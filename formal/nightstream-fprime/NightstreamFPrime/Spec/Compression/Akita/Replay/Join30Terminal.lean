import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Levels
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinDrawn

/-! Theorem B of the join, direction "→", at level 6 and the terminal of a row of `key30.aks`,
and the assembly (Akita revision `d50f700`, `fold/terminal.rs`; ePrint 2026/1983, revision of
2026-11-23, Section 8.2 with (127) to (131); `Terminal.Linked` of `Extract/TraceLink.lean`,
`Terminal.Passed` of `Extract/TerminalSuffix.lean`, `Key30.Tower.accepts` of
`Key30Opening.lean`).

- `squeeze30_w26`, `squeeze30_w27`, `verifyProof_drawn30`: the fold challenges of the terminal
  group on the state before the terminal are the challenges of the sampler of the code.
- `Last30`: the last blocks `tLast` of `t` and `eLast` of `e` are those of the code: their
  digests are the digests of the proof, the response of the terminal has the bound of the
  Euclidean route, and the checks (128) to (130) hold for them (`verifyProof_key30_terminal`).
- `payload30_of_accept`, `last30_of_accept`: the payload of `z` of an accepted proof decodes, and
  last blocks with `Last30` exist.
- `presents30_level6`: the link `Terminal.Linked` from level 6 to the terminal.
- `presents30_passed`: the checks `Terminal.Passed` of the terminal.
- `presents30_accepts`: theorem B "→" for a row of `key30.aks`: on a transcript of `tower30`
  that presents the bytes of an accepted proof with the last blocks `Last30`,
  `Key30.Tower.accepts` accepts. `Registered30` is the premise of Akita Lemma 9.1.
- `verifyProof_presents30`: theorem B "→" with the last blocks of the code. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

/-- The first squeeze of the terminal group of `layout30 w26` before the terminal has the family
of the terminal. -/
theorem squeeze30_w26 : squeezeOf 7 0 ((sk30 Key30.w26).take 1877) ==
    some (layout30 Key30.w26 0 0).terminal.group := by
  decide +kernel

/-- The first squeeze of the terminal group of `layout30 w27` before the terminal has the family
of the terminal. -/
theorem squeeze30_w27 : squeezeOf 7 0 ((sk30 Key30.w27).take 1877) ==
    some (layout30 Key30.w27 0 0).terminal.group := by
  decide +kernel

/-- For an accepted proof of `layout30 r`, the fold challenges of the terminal group on the
state before the terminal are the challenges of the sampler of the code on a message (the
hypothesis `drawn` of `verifyProof_key30_terminal`). -/
theorem verifyProof_drawn30 {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public}
    {proof : ByteArray} {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    {messages : Array Message} {rest : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest)) :
    ∃ bytes, foldChallenges (layout30 r zMax rice).terminal.group bytes =
      some (drawnIn (terminalState30 pub proof messages) 7 0) := by
  obtain ⟨scripted, ends, -, -⟩ := verifyProof_script30 member layout accepted
  have scripted' := scripted
  rw [layout] at scripted'
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    rw [script_erase scripted', skeleton30]
  have size : pub.ops.size - 1 = 1877 := by rw [size_skeleton erased, skeleton30_length member]
  have first : squeezeOf 7 0 (pub.ops.zipIdx.toList.take (pub.ops.size - 1)) =
      some (layout30 r zMax rice).terminal.group := by
    rw [← squeezeOf_erase, take_erase erased, size]
    simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
    rcases member with rfl | rfl
    · exact beq_iff_eq.mp squeeze30_w26
    · exact beq_iff_eq.mp squeeze30_w27
  exact drawnIn_sampled pub proof messages 7 0 _ _ _ (by simp [channelStart]) first
    (before_of_replay pub proof messages
      (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 _)

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

/-- The last blocks `tLast` of `t` and `eLast` of `e` of the terminal of the code (the proof has
only their digests): the digests are those of the proof, the response of the terminal has
`‖z‖_2² ≤ S_max,term`, and the checks (128) to (130) of `terminalStatementIn30` hold for the clear
partials with `eLast`, the fold challenges of the code and the response. `last30_of_accept`: each
accepted proof of `layout30 r` has such last blocks. -/
def Last30 (pub : Public) (proof : ByteArray) (messages : Array Message)
    (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree) : Prop :=
  ringDigest pub.digest eLast =
      (terminalMessagesIn (terminalState30 pub proof messages) 7).eDigest ∧
    rowsDigestOf Key30.terminal pub.digest tLast =
      (terminalMessagesIn (terminalState30 pub proof messages) 7).tDigest ∧
    (Extract.Route.euclidean Key30.normTerminal.operator Key30.normTerminal.limit).Short 0
      (zSource Key30.terminal (responseIn30 pub (terminalState30 pub proof messages))) ∧
    (terminalStatementIn30 (E := E) pub (terminalState30 pub proof messages) tLast).Accepts
      (partialsOf Key30.terminal (terminalMessagesIn (terminalState30 pub proof messages) 7) eLast)
      (challenge30L pub proof messages)
      (zSource Key30.terminal (responseIn30 pub (terminalState30 pub proof messages)))

/-- The payload of `z` of an accepted proof of `layout30 r` decodes to `responseIn30`. -/
theorem payload30_of_accept {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public}
    {proof : ByteArray} {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    {messages : Array Message} {rest : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest)) :
    Golomb.decode (layout30 r zMax rice).terminal.params
        (terminalMessagesIn (terminalState30 pub proof messages) 7).payload =
      some (responseIn30 pub (terminalState30 pub proof messages)) := by
  obtain ⟨scripted, ends, -, -⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  have terminalAt : pub.ops[pub.ops.size - 1]? = some (.terminal 7) := by
    rw [frames.size]
    exact frames.last
  have stepped := (replay_step_ok pub proof messages
    (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 terminalAt).2
  rw [step_terminal_run pub proof messages _ 7 _ terminalSetup] at stepped
  rw [← layout]
  rcases found : Golomb.decode pub.layout.terminal.params
      (terminalMessagesIn (terminalState30 pub proof messages) 7).payload with _ | z
  · rw [terminalRun_decode _ _ found] at stepped
    cases stepped
  · simp [responseIn30, found]

/-- The last blocks of the terminal of an accepted proof of `layout30 r`
(`verifyProof_key30_terminal` with `verifyProof_drawn30` and `payload30_of_accept`): last blocks
with `Last30` exist. -/
theorem last30_of_accept {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public}
    {proof : ByteArray} {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    {messages : Array Message} {rest : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest)) :
    ∃ tLast eLast, Last30 (E := E) pub proof messages tLast eLast := by
  obtain ⟨scripted, ends, -, -⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  have state : terminalState30 pub proof messages =
      stateBefore pub proof messages pub.ops 1877 :=
    congrArg (stateBefore pub proof messages pub.ops) (by rw [frames.size])
  obtain ⟨bytes, drawnAt⟩ := verifyProof_drawn30 member layout accepted terminalSetup decoded
  have payload := payload30_of_accept member layout accepted terminalSetup decoded
  have fullEq : full30 pub = full := by simp [full30, terminalSetup]
  have tensor := frames.tensorL
  unfold Last30 challenge30L terminalStatementIn30
  rw [state] at drawnAt payload ⊢
  obtain ⟨short, -, -, -, -, -, eLast, tLast, eDigest, tDigest, accepts⟩ :=
    verifyProof_key30_terminal (E := E) pub proof member scripted ends terminalSetup accepted
      decoded layout tensor.at_ tensor.rounds tensor.after tensor.kept frames.last drawnAt
      payload (by decide) 0
  refine ⟨tLast, eLast, eDigest, tDigest, short, ?_⟩
  rw [fullEq]
  exact accepts

variable {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {r : Key30.Row} {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Common.open128 Common.open128_fits :
    CodeSlot E → Option (Rq Key30.level₄.shape.innerDegree))

local notation "code₅" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₅.shape.innerDegree))

local notation "code₆" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₆.shape.innerDegree))

local notation "zeroth" =>
  Extract.offBatch o.β o.key o.openKey o.claim Key30.rootVars
    (And.left (Key30.root_sized r member)) 8 Key30.quotientDigits₀
    (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) o.block (Key30.rootDecode E r)
    Extract.Page.read Key30.mass (0 + 1) Key30.setupVars o.flat (Key30.Tower.scan shared)

local notation "first" =>
  Tier.pinned (Extract.liftBatch o.β₁ o.key₁ o.openKey₁ o.claim₁ Key30.vars₁
    (And.left (Key30.level₁_sized r member)) 16 Key30.quotientDigits
    (And.left (And.right (Key30.level₁_sized r member))) Key30.batch₁
    (And.left (And.right (And.right (Key30.level₁_sized r member)))) o.block₁ (Key30.decode₁ E r)
    Extract.Page.read Key30.mass₁ (Tier.finish zeroth + 1)) (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

local notation "second" =>
  Extract.liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) o.block₂ code₂
    Extract.Page.read 51 (Tier.finish first)

local notation "third" =>
  Tier.tensored (Extract.liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃
    (Common.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Common.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) o.block₃ code₃
    Extract.Page.read 51 (Tier.finish second)) (Common.Level.tail (Key30.level₃ r))

local notation "fourth" =>
  Tier.tensored (Extract.committedTrace (fold := Key30.level₄.fold) o.key₄ o.openKey₄ o.claim₄
    Key30.level₄.vars (And.left Key30.level₄_sized) Key30.level₄.batch
    (And.left (And.right Key30.level₄_sized)) o.block₄ code₄ Extract.Page.read 31
    (Tier.finish third)) Key30.level₄.tail

local notation "fifth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₅.fold) o.key₅ o.openKey₅ o.claim₅
    Key30.level₅.vars (And.left (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))
    Key30.level₅.batch
    (And.left (And.right (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))) o.block₅ code₅
    Extract.Page.read 53 (Common.Squared.operator (Key30.norm₅ r))
    (Common.Squared.limit (Key30.norm₅ r)) (Tier.finish fourth)) Key30.level₅.tail

local notation "sixth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₆.fold) o.key₆ o.openKey₆ o.claim₆
    Key30.level₆.vars
    (And.left (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))))
    Key30.level₆.batch
    (And.left (And.right (Key30.tails_sized Key30.level₆
      (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    o.block₆ code₆ Extract.Page.read 53 Key30.norm₆.operator Key30.norm₆.limit
    (Tier.finish fifth)) Key30.level₆.tail

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- Theorem B "→" at level 6 (Akita Section 8.2): on a transcript that presents the bytes of an
accepted proof of `layout30 r`, the link `Terminal.Linked` from level 6 with the tensor reduction
of its claim to the terminal holds. `expanded`: the setup prefix of level 6 exists. -/
theorem presents30_level6 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : (pub.setupFor (fold30 r 6).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    Extract.Terminal.Linked (sixth) o.terminal
      (And.right (And.right (And.right Key30.quarters))) o.stateOf point := by
  obtain ⟨-, -, -, -, ⟨-, -, ended, -⟩, ⟨started, length, finished, foldBits, bits⟩⟩ :=
    numbers30 o shared
  have shown := presents.level₆
  rw [path30_trace r pub proof messages 6 (by decide),
    show receiver30 pub ((6 : Fin 7) : ℕ) = pub.ops.size - 1 from rfl] at shown
  rw [ended] at started length finished foldBits bits shown ⊢
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  have decodes := Tier.decodes_of_bits _ (bitsOf := fun k => bits30.flatten.getD k 0)
    shown.1 started length foldBits bits
    (fun k below reply answered => (presents.work k (by omega) reply answered).mpr (ok _))
    ((presents.nonce 6 (by decide)).mpr (ok _))
  subst tower
  have frames := verifyProof_frames30 member layout accepted
  obtain ⟨-, -, -, -, -, at5, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at5 at6
  have last : pub.ops.size - 1 = 1877 := by rw [frames.size]
  have tensorBefore : TensorFrame pub.ops 5 Key30.level₅.tail (fusedIndex pub.layout 5) 1566
      (fusedIndex pub.layout 6) := by
    rw [at5, at6]
    exact frames.tensor₆
  have tensor : TensorFrame pub.ops 6 Key30.level₆.tail (fusedIndex pub.layout 6) 1869
      (pub.ops.size - 1) := by
    rw [at6, last]
    exact frames.tensorL
  have at₆ : pub.ops[fusedIndex pub.layout 6]? =
      some (.check ⟨6, "fused.end", none⟩ (.fused 6 (fold30 r 6))) := (levels 6).at_
  have game₆ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6)) 6
      (fold30 r 6) = true := (levels 6).game
  obtain ⟨i, a, e, shape⟩ := (levels 6).shape
  have found : pub.setupFor (fold30 r 6).setupCount = some (setup30 r pub 6) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have before := (verifyProof_key30_traceLink (E := E) pub proof member scripted ends
    terminalSetup accepted decoded
    (pair := List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
    tensorBefore.at_ tensorBefore.rounds tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 6) (by decide) (setup30 r pub 6)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, tensored⟩ := verifyProof_key30_traceSq_tensored (E := E) pub
    proof member scripted ends terminalSetup accepted decoded
    (sender := List.mem_cons_of_mem _ List.mem_cons_self) at₆ (layout30_fold r zMax rice 6) shape
    game₆ found (challengeTrace pub proof messages 6 Key30.level₆) (fun _ => rfl)
    tensor.at_ tensor.rounds tensor.before tensor.after tensor.held tensor.kept 0
  obtain ⟨-, width, positionLength, long, blocksFit⟩ := key30_segments r member _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self)))
  have linked := verifyProof_terminalLink (E := E) (S := Key30.terminal) pub proof scripted ends
    terminalSetup accepted decoded tensor.at_ tensor.rounds tensor.after tensor.kept (by decide)
    width positionLength long blocksFit (full30 pub) tLast
  dsimp only at tensored linked before
  obtain ⟨-, -, runs⟩ := tensored
  obtain ⟨segments, blocks, positioned, packedLength, -⟩ := linked
  obtain ⟨-, -, -, -, vars, batched, -⟩ := layout30_trace (L := Key30.level₆) member
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
    (layout30_fold r zMax rice 6)
  have before' : traceStatementFor (E := E) Key30.level₆.opening quarter (setup30 r pub 6)
      (traceValuesIn (fused30 pub proof messages 6) 6 (fold30 r 6))
      (dataIn pub (fused30 pub proof messages 6) 6) .witness
      (rowsIn (fused30 pub proof messages 6) 6 (fold30 r 6))
      (claimsIn (fused30 pub proof messages 6) 6 (fold30 r 6)) =
      ((point.wire 492).data.claim₆).statement
        (Key.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.opening) := by
    rw [presents.reads.claim₆]
    exact before
  rw [before', trace_cast vars batched
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).1
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).2.1,
    (fold30_limits member).2] at runs
  have game := Tier.game_of_shows _ shown started runs
  refine ⟨by rw [finished]; have := presents.long; omega, decodes, _, _, _, ?θ, ?v, ?game, blocks,
    positioned, packedLength, ?statement⟩
  case game =>
    rw [segments]
    exact game
  case statement =>
    show { ((point.take 586).wire 586).data.statement with
        matrix := matrixOf Key30.terminal (full30 pub) } = _
    rw [Prefix.wire_take le_rfl, presents.reads.statement]
    show _ = Extract.TerminalStatement.ofPoint _ _ ((point.wire 493).data.state) _ _ _ _ _
    rw [presents.reads.state]
    rfl

/-- Theorem B "→" at the terminal (Akita Section 8.2, (128) to (131)): on a transcript that
presents the bytes of an accepted proof of `layout30 r` with the last blocks `Last30` of the
code, the checks `Terminal.Passed` of the terminal hold: the work bits and the fold challenges of
its fold stage, the checks (128) to (130), the bound of the response, and the response nonce. -/
theorem presents30_passed {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (last : Last30 (E := E) pub proof messages tLast eLast)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    o.terminal.Passed point := by
  obtain ⟨reply, answered, decodedAt⟩ := presents.terminal
  subst tower
  obtain ⟨scripted, ends, -, -⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  obtain ⟨-, -, short, accepts⟩ := last
  have challenged := (Extract.Terminal.fold_of_reply _ answered decodedAt).1
  have bitsEq : Extract.Terminal.foldBits (tower30 (E := E) member pub block block₁ block₂ block₃
      block₄ block₅ block₆ blockL total 586).terminal = bits30.flatten.getD 586 0 := by
    simp only [Extract.Terminal.foldBits]
    decide +kernel
  refine ⟨⟨reply, answered, ?_, fun i => ?_⟩, ?_, ?_, ?_⟩
  · rw [bitsEq]
    exact (presents.work 586 (by omega) reply answered).mpr (ok _)
  · show (Extract.Terminal.decode _ (reply (some (Extract.Terminal.block _ i)))).isSome
    rw [decodedAt i]
    rfl
  · rw [challenged]
    show ({ ((point.take 586).wire 586).data.statement with
        matrix := matrixOf Key30.terminal (full30 pub) }).Accepts
      ((point.take 586).wire 586).data.partials _ ((point.wire 587).data.response)
    rw [Prefix.wire_take le_rfl, presents.reads.statement, presents.reads.partials,
      presents.reads.response]
    exact accepts
  · show Extract.Route.Short _ _ ((point.wire 587).data.response)
    rw [presents.reads.response]
    exact short
  · exact (presents.nonce 7 (by decide)).mpr (ok _)

/-- Theorem B of the join, direction "→", for a row of `key30.aks`: on each transcript of
`tower30` that presents the bytes of an accepted proof of `layout30 r` (`Presents30`) with the
last blocks `Last30` of the terminal of the code, the verifier `Key30.Tower.accepts` of the
claims accepts. `terminalSetup` and `expanded`: the setup prefixes of the terminal and of the
folds exist. `points` and `values`: the shape of the public statement. `registered`: the premise
of Akita Lemma 9.1 ("correct preprocessing"), the payload of `Public.setupRows` is the commitment
of the setup prefix. -/
theorem presents30_accepts {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (registered : Registered30 r pub) (last : Last30 (E := E) pub proof messages tLast eLast)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : Presents30 member pub proof messages tLast eLast block block₁ block₂ block₃
      block₄ block₅ block₆ blockL point) :
    (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pub) Extract.Page.read point :=
  ⟨presents30_root _ _ pub proof messages tLast eLast layout accepted terminalSetup decoded points
      values rfl presents,
    presents30_off _ _ pub proof messages tLast eLast layout accepted terminalSetup decoded points
      values (expanded 0) registered rfl presents,
    presents30_batch _ _ pub proof messages tLast eLast layout accepted terminalSetup decoded rfl
      presents,
    presents30_level1 _ _ pub proof messages tLast eLast layout accepted terminalSetup decoded
      (expanded 1) rfl presents,
    presents30_level2 _ _ pub proof messages tLast eLast layout accepted terminalSetup decoded
      (expanded 2) rfl presents,
    presents30_level3 _ _ pub proof messages tLast eLast layout accepted terminalSetup decoded
      (expanded 3) rfl presents,
    presents30_level4 _ _ pub proof messages tLast eLast layout accepted terminalSetup decoded
      (expanded 4) rfl presents,
    presents30_level5 _ _ pub proof messages tLast eLast layout accepted terminalSetup decoded
      (expanded 5) rfl presents,
    presents30_level6 _ _ pub proof messages tLast eLast layout accepted terminalSetup decoded
      (expanded 6) rfl presents,
    presents30_passed _ _ pub proof messages tLast eLast layout accepted terminalSetup decoded
      last rfl presents⟩

/-- Theorem B "→" for a row of `key30.aks` with the last blocks of the code: an accepted proof of
`layout30 r` has last blocks `tLast`, `eLast` with `Last30` (their digests are those of the
proof, and the terminal of the code accepts with them), and for these last blocks
`Key30.Tower.accepts` of `tower30` accepts each transcript that presents the bytes
(`Presents30`). The hypotheses are the layout, the setup prefixes (facts of the seed), the decoded
messages, the shape of the public statement (`points`, `values`) and the premise `Registered30`
of Akita Lemma 9.1. -/
theorem verifyProof_presents30 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (registered : Registered30 r pub) :
    ∃ (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree),
      Last30 (E := E) pub proof messages tLast eLast ∧
        ∀ point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total,
          Presents30 member pub proof messages tLast eLast block block₁ block₂ block₃ block₄
            block₅ block₆ blockL point →
          (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
            586).accepts (tower30_shared member pub) Extract.Page.read point := by
  obtain ⟨tLast, eLast, last⟩ := last30_of_accept (E := E) member layout accepted terminalSetup
    decoded
  exact ⟨tLast, eLast, last, fun point presents => presents30_accepts pub proof messages tLast
    eLast layout accepted terminalSetup decoded expanded points values registered last presents⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
