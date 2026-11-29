import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundModel
import NightstreamFPrime.Spec.Compression.Akita.Replay.SimulateDeps
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageMapsReadings
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinStagePage
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDigest
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinConverseTerminal

/-! The instance of the interface `Model` of the game layer for `key20.aks`, and the queries of
the byte verifier `verifierRun` for this schedule (Akita revision `d50f700`; ePrint 2026/1983,
revision of 2026-11-23, Section 8.2 `[KECCAK]`, Theorem 10.17 and Lemma 10.47;
`Replay/SoundModel.lean`, `Replay/VerifierRun.lean`; `docs/akita-work/w21/design.md`, sections 2
and 5).

- `askCount20` and `digestCount20`: the skeleton of `layout20` has 473 works, each draw directly
  after a work or a draw, and one terminal. `work_bits20`: no work of a script of `layout20` has
  zero bits.
- `skeleton20_quiet`, `skeleton20_start`, `skeleton20_quietLast`: in the skeleton of `layout20`,
  no operation after the draws of a stage and before the next work, before the first work, and
  after the draws of the last stage and before the terminal, is a work or a draw.
- `verifierRun_digests20`: for an accepted proof of `layout20` and last blocks with `Last20`,
  `eInput eLast` and `tInput Key20.terminal tLast` are queries of `verifierRun`, when the digest
  oracle takes 4128 bytes.
- `page20_reideal`, `page20_withDigest`: a page reads the state before the work of its stage.
- `verifyProof_bound20_guarded`: the bound of the extraction of `tower20` with a guard in the
  event, for a prover with at most `Q` different queried keys of each stage.
- `table20`, `pages20`, `Blocks20`, `Hyp20`, `model20`: the stage table of `layout20`, its pages,
  the block maps, the hypotheses of the bound, and the instance of `Model`.
- `verifierRun_bound20`, `verifierRun_asked20`, `verifierRun_bases20`: for `layout20`,
  `verifierRun` has at most 473 queries of the sponge and 2 queries of the digest oracle, and
  for an accepted proof its queries of the sponge are the bases of the 473 stages. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address wireAddress)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Sponge (split answerOf spongeOf)
open Replayer

section Counts

/-- The skeleton of `layout20` has 473 works, and each draw is directly after a work or a
draw. -/
theorem askCount20 : Verifier.askCount sk20 false = 473 := by decide +kernel

/-- The skeleton of `layout20` has one terminal. -/
theorem digestCount20 : Verifier.digestCount sk20 = 2 := by decide +kernel

/-- No work of a script of `layout20` has zero bits. -/
theorem work_bits20 {zMax rice : ℕ} {plan : Array Run} {ops : Array Op}
    (scripted : script (layout20 zMax rice) plan = .ok ops) :
    ∀ x ∈ ops.zipIdx.toList, ∀ site level, x.1 ≠ .work site level 0 := by
  intro x member site level work
  rw [Array.toList_zipIdx] at member
  have listed : x.1 ∈ ops.toList := List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.mp member)
  have zero : 0 ∈ ops.toList.flatMap Op.bits :=
    List.mem_flatMap.mpr ⟨x.1, listed, by rw [work]; exact List.mem_singleton.mpr rfl⟩
  rw [script_bits scripted, planBits20] at zero
  exact absurd (bits20_pos 0 zero) (by decide)

/-- In the skeleton of `layout20`, the draws of the stage `k` end before the work of the stage
`k + 1`, and no operation after them and before this work is a work or a draw. -/
def quietFit20 (k : ℕ) : Bool :=
  decide (workIndices20.getD k 0 + 1 + drawCount20 k ≤ workIndices20.getD (k + 1) 0) &&
    ((sk20.take (workIndices20.getD (k + 1) 0)).drop
      (workIndices20.getD k 0 + 1 + drawCount20 k)).all fun x => !isWork x.1 && !isDraw x.1

theorem skeleton20_quiet : (List.range 472).all quietFit20 = true := by decide +kernel

/-- In the skeleton of `layout20`, no operation before the first work is a work or a draw. -/
theorem skeleton20_start :
    ((sk20.take (workIndices20.getD 0 0)).all fun x => !isWork x.1 && !isDraw x.1) = true := by
  decide +kernel

/-- In the skeleton of `layout20`, the draws of the stage 472 end before the terminal, and no
operation after them and before the terminal is a work or a draw. -/
theorem skeleton20_quietLast :
    (decide (workIndices20.getD 472 0 + 1 + drawCount20 472 ≤ 1521) &&
      ((sk20.take 1521).drop (workIndices20.getD 472 0 + 1 + drawCount20 472)).all
        fun x => !isWork x.1 && !isDraw x.1) = true := by
  decide +kernel

end Counts

section Digests

variable {L B C S D : ℕ} (pub : Public) (proof : ByteArray)
  (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) {zMax rice : ℕ}
  {messages : Array Message} {rest : ℕ}

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

/-- For an accepted proof of `layout20` and last blocks with `Last20`, the bytes that the
terminal hashes for the two last blocks are queries of the verifier, when the digest oracle takes
4128 bytes. -/
theorem verifierRun_digests20 (layout : pub.layout = layout20 zMax rice)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D) {tLast : ℕ → Rq Key20.terminal.innerDegree}
    {eLast : Rq Key20.terminal.innerDegree}
    (last : Last20 (E := E) (pub.withOracles fs hash).sealed proof messages tLast eLast) :
    Sum.inr (strOf (eInput eLast) ((size_eInput20 eLast).trans_le
        (Nat.le_trans (by decide) fits))) ∈ (verifierRun pub proof).trace fs hash ∧
      Sum.inr (strOf (tInput Key20.terminal tLast) ((size_tInput20 tLast).trans_le fits)) ∈
        (verifierRun pub proof).trace fs hash := by
  obtain ⟨-, scripted, -⟩ := replay_of_accepted pub proof fs hash accepted decoded
  rw [layout] at scripted
  obtain ⟨-, terminalAt, -⟩ := script20 scripted
  obtain ⟨setup, eBlock, tBlock, z, expanded, decodedZ, found, eAsked, tAsked⟩ :=
    verifierRun_blocks pub proof fs hash accepted decoded terminalAt
  have power : 2 ^ Nat.log 2 Key20.terminal.innerDegree = Key20.terminal.innerDegree := by
    have six : Key20.terminal.innerDegree = 2 ^ 6 := by decide
    rw [six, Nat.log_pow (by norm_num)]
  have accepts := last.2.2.2
  unfold terminalStatement20 terminalStatementIn at accepts
  have full : full20 (pub.withOracles fs hash).sealed = setup :=
    congrArg (fun o : Option (Array Fq) => o.getD #[]) expanded
  have response : response20 (pub.withOracles fs hash).sealed proof messages = z :=
    congrArg (fun o : Option (Array ℤ) => o.getD #[]) decodedZ
  rw [full, response] at accepts
  rw [layout] at found decodedZ eAsked tAsked
  obtain ⟨eSame, tSame⟩ := lastBlocks_unique Key20.terminal (E := E) (by decide) (by decide)
    power found decodedZ accepts.evaluation accepts.inner
  exact ⟨by rw [inr_strOf_congr eSame]; exact eAsked _,
    by rw [inr_strOf_congr tSame]; exact tAsked _⟩

end Digests

section Pages

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {pub : Public} {proof : ByteArray}
  {messages : Array Message} (tLast : ℕ → Rq Key20.terminal.innerDegree)
  (eLast : Rq Key20.terminal.innerDegree) {k : ℕ}

/-- A page with the answers `a'` in the sponge of the public input is the page of the public
input, when the state before the work of its stage is the state of the public input with the
answers `a'`. -/
theorem page20_reideal {a' : List Duplex.Event → ℕ → ByteArray}
    (state : stateBefore (pub.reideal (some a')) proof messages (pub.reideal (some a')).ops
        (stageIndex20 (pub.reideal (some a')) k) =
      reideal (stateBefore pub proof messages pub.ops (stageIndex20 pub k)) (some a')) :
    stagePage20 (E := E) (pub.reideal (some a')) proof messages tLast eLast k =
      stagePage20 pub proof messages tLast eLast k := by
  have note : noteOf (E := E) (pub.reideal (some a'))
      (reideal (stateBefore pub proof messages pub.ops (stageIndex20 pub k)) (some a'))
        (tBlockAt tLast k) (eBlockAt eLast k) =
      noteOf pub (stateBefore pub proof messages pub.ops (stageIndex20 pub k))
        (tBlockAt tLast k) (eBlockAt eLast k) :=
    noteOf_core pub (core_reideal _ _) _ _
  have recvs : recvs20 E (pub.reideal (some a'))
      (reideal (stateBefore pub proof messages pub.ops (stageIndex20 pub k)) (some a')) k =
      recvs20 E pub (stateBefore pub proof messages pub.ops (stageIndex20 pub k)) k :=
    recvs20_core pub E (core_reideal _ _) k
  unfold stagePage20 pageAt20 noteAt20 cellsAt20
  rw [state, note, recvs]
  rfl

/-- A page with the hash `digest` is the page of the public input, when the state before the
work of its stage does not read the hash. -/
theorem page20_withDigest {digest : ByteArray → ByteArray}
    (state : stateBefore (pub.withDigest digest) proof messages (pub.withDigest digest).ops
        (stageIndex20 (pub.withDigest digest) k) =
      stateBefore pub proof messages pub.ops (stageIndex20 pub k)) :
    stagePage20 (E := E) (pub.withDigest digest) proof messages tLast eLast k =
      stagePage20 pub proof messages tLast eLast k := by
  unfold stagePage20 pageAt20 noteAt20 cellsAt20
  rw [state]
  rfl

end Pages

section Bound

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  (block : Key20.root.Block → Coord) (block₁ : Fin Key20.level₁.shape.blocks → Coord)
  (block₂ : Fin Key20.level₂.shape.blocks → Coord) (block₃ : Fin Key20.level₃.shape.blocks → Coord)
  (block₄ : Fin Key20.level₄.shape.blocks → Coord) (block₅ : Fin Key20.level₅.shape.blocks → Coord)
  (blockL : Fin Key20.terminal.blocks → Coord)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key20.Wire E) total

attribute [local instance low] Classical.propDecidable

variable [Nonempty Coord]

/-- `verifyProof_bound20_of_staged` with a guard and with a hash for each table: the verifier
runs with the sponge `sponge table` and the hash `digest table`, the event has the property
`good` of the table, and `reads` is a hypothesis only for a table with this property. The
probability that `verifyProof` accepts, the table is good and the extractor returns no output is
at most `(Q + 1)·(317479/(1024·|E|) + 135/q²) + (Q + 1)·142/budget`, for a prover with at most `Q`
different queried keys of each stage (`Checkpoint.Protocol.Spread`). -/
theorem verifyProof_bound20_guarded (pub : Public) {zMax rice : ℕ}
    (layout : pub.layout = layout20 zMax rice) {full : Array Fq}
    (terminalSetup : pub.sealed.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 6, (pub.sealed.setupFor (fold20 ℓ).setupCount).isSome)
    (root : pub.root = root20)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injectiveL : Function.Injective blockL) (slots : 22 ≤ Fintype.card Coord)
    (inside : 472 < total) (kept : Key20.Kept)
    (sponge : (Addr → Reply) → Duplex) (digest : (Addr → Reply) → ByteArray → ByteArray)
    (bytes : (Addr → Reply) → ByteArray)
    (prover : OracleComp Addr Reply (ℕ → Key20.Wire E)) {queries : ℕ}
    (spread : (tower20 (E := E) pub.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
      472).body.protocol.Spread prover queries) {budget : ℕ} (positive : 0 < budget)
    (good : (Addr → Reply) → Prop)
    (reads : ∀ table,
      verifyProof ((pub.withSponge (sponge table)).withDigest (digest table)) (bytes table) =
        .verdict .accept → good table →
      ∃ (messages : Array Message) (rest : ℕ) (tLast : ℕ → Rq Key20.terminal.innerDegree)
        (eLast : Rq Key20.terminal.innerDegree) (answer : List Duplex.Event → ℕ → ByteArray),
        decode pub.ops (bytes table) = .ok (messages, rest) ∧
        (sponge table).ideal = some answer ∧
        Last20 (E := E) ((pub.withSponge (sponge table)).withDigest (digest table)).sealed
          (bytes table) messages tLast eLast ∧
        473 ≤ ((tower20 (E := E) pub.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
          472).body.protocol.final prover table).rest.length ∧
        (∀ k ≤ 473, ((tower20 (E := E) pub.sealed block block₁ block₂ block₃ block₄ block₅ blockL
            total 472).body.protocol.final prover table).wire k =
          stagePage20 ((pub.withSponge (sponge table)).withDigest (digest table)).sealed
            (bytes table) messages tLast eLast k) ∧
        Readings20 ((pub.withSponge (sponge table)).withDigest (digest table)).sealed
          (bytes table) messages answer block block₁ block₂ block₃ block₄ block₅ blockL
          ((tower20 (E := E) pub.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
            472).body.protocol.final prover table)) :
    𝔼 table, 𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget
          (tower20 (E := E) pub.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
            472).body.protocol.stages,
        (if verifyProof ((pub.withSponge (sponge table)).withDigest (digest table))
            (bytes table) = .verdict .accept ∧
          good table ∧
          Checkpoint.extract (tower20 (E := E) pub.sealed block block₁ block₂ block₃ block₄ block₅
            blockL total 472).body prover budget table tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (317479 / (1024 * Fintype.card E) + 135 * (1 / (fieldModulus : ℝ) ^ 2)) +
        (queries + 1) * (142 : ℕ) / budget := by
  refine le_trans (Finset.expect_le_expect fun table _ => Finset.expect_le_expect fun tape _ => ?_)
    (Key20.Tower.extraction_spread_le
      (tower20_drawn pub.sealed injective injective₁ injective₂ injective₃ injective₄ injective₅
        injectiveL inside kept) slots prover spread positive)
  by_cases event :
      verifyProof ((pub.withSponge (sponge table)).withDigest (digest table)) (bytes table) =
        .verdict .accept ∧
      good table ∧
      Checkpoint.extract (tower20 (E := E) pub.sealed block block₁ block₂ block₃ block₄ block₅
        blockL total 472).body prover budget table tape = none
  · obtain ⟨messages, rest, tLast, eLast, answer, decoded, ideal, last, long, wires, readings⟩ :=
      reads table event.1 event.2.1
    obtain ⟨points, values, -⟩ := shaped20 (pub := pub.withSponge (sponge table)) root
      ((verifyProof_accept_iff _ _).mp event.1).1
    have ran := ((verifyProof_accept_iff _ _).mp event.1).2
    have accepts := presents20_accepts
      ((pub.withSponge (sponge table)).withDigest (digest table)).sealed (bytes table)
      messages tLast eLast layout ran terminalSetup expanded decoded points values last
      (presents20_of_agrees_staged
        ((pub.withSponge (sponge table)).withDigest (digest table)).sealed (bytes table) messages
        tLast eLast layout ran terminalSetup decoded long wires
        (agrees20_of_reads_staged
          ((pub.withSponge (sponge table)).withDigest (digest table)).sealed (bytes table)
          messages tLast eLast layout ran terminalSetup expanded decoded points values ideal long
          wires readings))
    have model : (tower20 (E := E) pub.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
        472).accepts ((tower20 (E := E) pub.sealed block block₁ block₂ block₃ block₄ block₅ blockL
          total 472).body.protocol.final prover table) ∧
        Checkpoint.extract (tower20 (E := E) pub.sealed block block₁ block₂ block₃ block₄ block₅
          blockL total 472).body prover budget table tape = none := ⟨accepts, event.2.2⟩
    rw [ite_eq_left event, ite_eq_left model]
  · rw [ite_eq_right event]
    split_ifs <;> norm_num

end Bound

section Instance

attribute [local instance low] Classical.propDecidable

/-- The stage table of `layout20`: 473 stages, the last block of `t` from the page 379, and the
terminal at the level 6. -/
def table20 : Script where
  n := 473
  work k := workIndices20.getD k 0
  bits k := bits20.flatten.getD k 0
  base := layout20 0 0
  Fits layout := ∃ zMax rice, layout = layout20 zMax rice
  tFirst := 379
  depth := 6
  positive := by decide
  late := by decide
  erased := fun ⟨zMax, rice, layout⟩ scripted => by
    subst layout
    exact (script_erase scripted).trans (skeleton20 zMax rice)
  work_bits := fun ⟨_, _, layout⟩ scripted => by
    subst layout
    exact work_bits20 scripted
  askCount := askCount20
  digestCount := digestCount20
  bits_ne_zero := bits20_ne_zero
  bits_of_scripted := fun ⟨_, _, layout⟩ scripted => bits20_of_scripted layout scripted
  free := fun ⟨_, _, layout⟩ scripted => by
    subst layout
    exact fun before level => script20_free scripted before level
  quiet := fun {k} inside => by
    have fit := List.all_eq_true.mp skeleton20_quiet k
      (List.mem_range.mpr (Nat.lt_of_succ_lt_succ inside))
    unfold quietFit20 at fit
    rw [Bool.and_eq_true] at fit
    refine ⟨of_decide_eq_true fit.1, fun x member => ?_⟩
    have both := List.all_eq_true.mp fit.2 x member
    rw [Bool.and_eq_true] at both
    exact ⟨by simpa using both.1, by simpa using both.2⟩
  start := fun x member => by
    have both := List.all_eq_true.mp skeleton20_start x member
    rw [Bool.and_eq_true] at both
    exact ⟨by simpa using both.1, by simpa using both.2⟩
  quietLast := fun {k last} top size => by
    have fit := skeleton20_quietLast
    rw [Bool.and_eq_true] at fit
    rw [skeleton20_length] at size
    show workIndices20.getD k 0 + 1 + drawCount20 k ≤ last ∧
      ∀ x ∈ (sk20.take last).drop (workIndices20.getD k 0 + 1 + drawCount20 k),
        isWork x.1 = false ∧ isDraw x.1 = false
    obtain rfl : k = 472 := Nat.succ.inj top
    obtain rfl : 1521 = last := Nat.succ.inj size
    refine ⟨of_decide_eq_true fit.1, fun x member => ?_⟩
    have both := List.all_eq_true.mp fit.2 x member
    rw [Bool.and_eq_true] at both
    exact ⟨by simpa using both.1, by simpa using both.2⟩
  work_squeeze := work_squeeze20
  draw_squeeze := draw_squeeze20
  work_answer := work20_answer
  stage_unique := stage20_unique
  digest_causal := digestAt_causal
  digest_late := fun {pub} proof messages erased {j k} le =>
    ⟨fun late => (tDigestAt_terminal pub proof messages erased late).trans
        (tDigestAt_terminal pub proof messages erased (late.trans le)).symm,
      fun late => (eDigestAt_terminal pub proof messages erased late).trans
        (eDigestAt_terminal pub proof messages erased (late.trans le)).symm⟩

variable (Coord : Type) in
/-- The maps from the fold blocks of the root, of the levels 1 to 5 and of the terminal of
`key20.aks` to the coordinates of an answer. -/
structure Blocks20 where
  root : Key20.root.Block → Coord
  level₁ : Fin Key20.level₁.shape.blocks → Coord
  level₂ : Fin Key20.level₂.shape.blocks → Coord
  level₃ : Fin Key20.level₃.shape.blocks → Coord
  level₄ : Fin Key20.level₄.shape.blocks → Coord
  level₅ : Fin Key20.level₅.shape.blocks → Coord
  terminal : Fin Key20.terminal.blocks → Coord

/-- The hypotheses of the soundness bound for `key20.aks` on the public input, on the block maps
and on the count of the stages of the model. -/
structure Hyp20 {Coord : Type} [Fintype Coord] (pub : Public) (blocks : Blocks20 Coord)
    (total : ℕ) : Prop where
  terminalSetup : ∃ full, pub.sealed.setupFor pub.layout.terminal.setupCount = some full
  expanded : ∀ ℓ : Fin 6, (pub.sealed.setupFor (fold20 ℓ).setupCount).isSome
  root : pub.root = root20
  injective : Function.Injective blocks.root
  injective₁ : Function.Injective blocks.level₁
  injective₂ : Function.Injective blocks.level₂
  injective₃ : Function.Injective blocks.level₃
  injective₄ : Function.Injective blocks.level₄
  injective₅ : Function.Injective blocks.level₅
  injectiveL : Function.Injective blocks.terminal
  slots : 22 ≤ Fintype.card Coord
  inside : 472 < total
  kept : Key20.Kept

/-- The pages `stagePage20` and the last blocks `Last20` of `key20.aks`. -/
noncomputable def pages20 (E : Type) [Field E] [Algebra Zq E] [Degree2 E] : Paged where
  toScript := table20
  Wire := Key20.Wire E
  page := stagePage20 (E := E)
  page_reideal := fun tLast eLast => fun state => page20_reideal tLast eLast state
  page_withDigest := fun tLast eLast => fun state => page20_withDigest tLast eLast state
  page_congr := stagePage20_congr
  address_causal := addressAt20_causal
  address_events := addressAt20_events
  Last := Last20 (E := E)
  digests_asked := fun pub proof fs hash => fun ⟨_, _, layout⟩ accepted decoded fits => fun last =>
    verifierRun_digests20 pub proof fs hash layout accepted decoded fits last
  digest_of_last := fun ⟨_, _, layout⟩ accepted => fun last =>
    digestAt_of_last layout accepted last

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord]

/-- The instance of the interface of the game layer for `key20.aks`: the pages `stagePage20`, the
last blocks `Last20`, the stage maps `phi20`, the readings `Readings20` and the tower `tower20`
with 473 stages. -/
noncomputable def model20 : Model E Coord where
  toPaged := pages20 E
  finite := inferInstanceAs (Finite (Key20.Wire E))
  Blocks := Blocks20 Coord
  phi blocks k := phi20 blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄
    blocks.level₅ blocks.terminal k
  card_phi blocks k y := card_phi20 blocks.root blocks.level₁ blocks.level₂ blocks.level₃
    blocks.level₄ blocks.level₅ blocks.terminal k y
  Readings pub proof messages answer blocks point := Readings20 pub proof messages answer
    blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄ blocks.level₅
    blocks.terminal point
  drawBytes := drawBytes20
  squeezes := 3
  Hyp := Hyp20
  inside := fun hyp => hyp.inside
  accepts pub blocks total := (tower20 (E := E) pub blocks.root blocks.level₁ blocks.level₂
    blocks.level₃ blocks.level₄ blocks.level₅ blocks.terminal total 472).accepts
  Output pub blocks total := outputOf (tower20 (E := E) pub blocks.root blocks.level₁ blocks.level₂
    blocks.level₃ blocks.level₄ blocks.level₅ blocks.terminal total 472).body
  extract pub blocks total prover budget table tape := Checkpoint.extract
    (tower20 (E := E) pub blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄
      blocks.level₅ blocks.terminal total 472).body prover budget table tape
  eps := 317479 / (1024 * Fintype.card E) + 135 * (1 / (fieldModulus : ℝ) ^ 2)
  eps_nonneg := by positivity
  loss := 142
  last_of_accepted := @fun _ pub blocks total hyp ⟨_, _, layout⟩ sponge digest _ _ _ accepted
      decoded => by
    obtain ⟨full, terminalSetup⟩ := hyp.terminalSetup
    obtain ⟨tLast, eLast, _, last, -⟩ := verifyProof_accepts20 (E := E) (total := total)
      (pub := (pub.withSponge sponge).withDigest digest) (block := blocks.root)
      (block₁ := blocks.level₁) (block₂ := blocks.level₂) (block₃ := blocks.level₃)
      (block₄ := blocks.level₄) (block₅ := blocks.level₅) (blockL := blocks.terminal) layout
      hyp.root accepted terminalSetup hyp.expanded decoded hyp.injective hyp.injective₁
      hyp.injective₂ hyp.injective₃ hyp.injective₄ hyp.injective₅ hyp.injectiveL hyp.slots
      hyp.inside
    exact ⟨tLast, eLast, last⟩
  readings_of_coupled := @fun _ pub blocks total hyp ⟨_, _, layout⟩ _ _ _ _ _ fs hash _ _ _
      accepted decoded sizes three _ coupled => by
    obtain ⟨full, terminalSetup⟩ := hyp.terminalSetup
    exact readings20_of_coupled (pub := (pub.withOracles fs hash).sealed) layout accepted
      terminalSetup decoded fs rfl sizes three hyp.injective hyp.injective₁ hyp.injective₂
      hyp.injective₃ hyp.injective₄ hyp.injective₅ hyp.injectiveL hyp.slots coupled
  bound := @fun _ _ pub blocks total hyp ⟨_, _, layout⟩ sponge digest bytes prover _ spread _
      positive good reads => by
    obtain ⟨full, terminalSetup⟩ := hyp.terminalSetup
    exact verifyProof_bound20_guarded blocks.root blocks.level₁ blocks.level₂ blocks.level₃
      blocks.level₄ blocks.level₅ blocks.terminal pub layout terminalSetup hyp.expanded hyp.root
      hyp.injective hyp.injective₁ hyp.injective₂ hyp.injective₃ hyp.injective₄ hyp.injective₅
      hyp.injectiveL hyp.slots hyp.inside hyp.kept sponge digest bytes prover spread positive
      good reads

end Instance

section Queries

variable {L B C S D : ℕ} (pub : Public) (proof : ByteArray)
  (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) {zMax rice : ℕ}
  {messages : Array Message} {rest : ℕ}

/-- For `layout20`, the verifier has at most 473 queries of the sponge and 2 queries of the
digest oracle. -/
theorem verifierRun_bound20 (layout : pub.layout = layout20 zMax rice) :
    (verifierRun (L := L) (B := B) (C := C) (S := S) (D := D) pub proof).Bound 473 2 :=
  table20.verifierRun_bound pub proof ⟨zMax, rice, layout⟩

/-- For an accepted proof of `layout20`, the events of the sponge before the squeeze of the work
of each stage `k < 473` are the events of a base, and this base is a query of the verifier. -/
theorem verifierRun_asked20 (layout : pub.layout = layout20 zMax rice)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest)) {k : ℕ}
    (inside : k < 473) :
    ∃ base : Sponge.Base L B C,
      base.events = eventsAt20 (pub.withOracles fs hash).sealed proof messages k ∧
        Sum.inl base ∈ (verifierRun pub proof).trace fs hash :=
  table20.verifierRun_asked pub proof fs hash ⟨zMax, rice, layout⟩ accepted decoded inside

/-- For an accepted proof of `layout20`, the queries of the verifier to the sponge are the 473
bases of the events before the works of the stages, each one time. -/
theorem verifierRun_bases20 (layout : pub.layout = layout20 zMax rice)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest)) :
    ∃ bases : Fin 473 → Sponge.Base L B C,
      (∀ k : Fin 473, (bases k).events =
        eventsAt20 (pub.withOracles fs hash).sealed proof messages k) ∧
      (((verifierRun pub proof).trace fs hash).filterMap Sum.getLeft?).Perm
        (List.ofFn bases) := by
  have each : ∀ k : Fin 473, ∃ base : Sponge.Base L B C,
      base.events = eventsAt20 (pub.withOracles fs hash).sealed proof messages k ∧
        Sum.inl base ∈ (verifierRun pub proof).trace fs hash := fun k =>
    verifierRun_asked20 pub proof fs hash layout accepted decoded k.isLt
  choose bases events asked using each
  refine ⟨bases, events, ?_⟩
  obtain ⟨-, scripted, none_⟩ := replay_of_accepted pub proof fs hash accepted decoded
  have ran := (replay_none_iff _ _ _ _).mp none_
  have bits : Bits20 (pub.withOracles fs hash).sealed := bits20_of_scripted layout scripted
  have different : ∀ k k' : Fin 473, (k' : ℕ) < k → bases k ≠ bases k' := by
    intro k k' lt same
    refine stage20_not_lt bits lt k.isLt decoded decoded
      (runFrom_take_ok _ proof messages _ _ _ ran) (runFrom_take_ok _ proof messages _ _ _ ran) ?_
    rw [← events k, ← events k', same]
  have injective : Function.Injective bases := by
    intro k k' same
    rcases Nat.lt_trichotomy (k : ℕ) k' with lt | eq | gt
    · exact absurd same.symm (different k' k lt)
    · exact Fin.ext eq
    · exact absurd same (different k k' gt)
  have perm := ((List.nodup_ofFn.mpr injective).subperm fun base member => by
    obtain ⟨k, rfl⟩ := List.mem_ofFn.mp member
    exact (List.mem_filterMap (f := Sum.getLeft?)).mpr
      ⟨Sum.inl (bases k), asked k, rfl⟩).perm_of_length_le (by
      rw [List.length_ofFn]
      exact (verifierRun_bound20 pub proof layout).length_left fs hash)
  exact perm.symm

end Queries

end NightstreamFPrime.Spec.Compression.Akita.Replay
