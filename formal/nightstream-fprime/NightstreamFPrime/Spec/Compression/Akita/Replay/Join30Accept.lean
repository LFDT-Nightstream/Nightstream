import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Present
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinAccept
import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeKey30

/-! Theorem B of the join, direction "→", at the root of a row of `key30.aks` (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, Section 5.4 with (72), Section 9
with (136) and Lemma 9.1; `offLinks` of `Extract/OffTower.lean`): on a transcript that presents
the bytes of an accepted proof, the first three conjuncts of `Key30.Tower.accepts` of the tower
data `tower30` hold.

- `root30_cast`: the game of the root for the numbers `μ`, `batch` and `low` of a fold is the
  game for `Key30.rootVars`, `Key30.rootBatch` and 7.
- `path30_zero`, `zeroth30_numbers`: the path and the numbers of the root fold of the model.
- `presents30_root`: the stage 0 and the link `RootLinked` of the batching root.
- `presents30_off`: the link `Tier.Offloaded` from the root fold to the two claims of level 1.
  `Registered30` is the premise of Akita Lemma 9.1.
- `presents30_batch`: the stage 86 and the link `RootLinked` of the batching stage of the two
  claims of level 1. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

/-- A game equal to a game that runs on a path to a result runs on this path to this result. -/
theorem runs_of_eq {R : Type} {g g' : Game R} (same : g = g') {path : List Move} {result : R}
    (runs : g'.Runs path result) : g.Runs path result :=
  same ▸ runs

/-- The work bits `Root.rootBits` of the two batching stages of the model are those of `bits30`
at the stages 0 and 86. -/
theorem rootBits30 : Extract.Root.rootBits 3 = bits30.flatten.getD 0 0 ∧
    Extract.Root.rootBits 2 = bits30.flatten.getD 86 0 := by
  decide +kernel

omit [Degree2 E] in
/-- The game of the root of a row of `key30.aks` for the numbers `μ`, `batch` and `low` of a fold
is the game for `Key30.rootVars`, `Key30.rootBatch` and the block `2^7`, the numbers of
`Key30.Tower.links`. -/
theorem root30_cast {r : Key30.Row} (member : r ∈ Key30.rows) {μ batch low : ℕ}
    (vars : μ = Key30.rootVars) (batched : batch = Key30.rootBatch) (lowed : low = 7)
    {β : ∀ g, Module.Basis (Fin ((Key30.root r).planes g)) Zq E}
    {stmt : (Key30.root r).Statement E} {challenge : (Key30.root r).Challenge}
    {fits : (Key30.root r).cells ≤ 2 ^ μ}
    {room : (Key30.root r).quotientRoom Key30.quotientDigits₀ ≤ 2 ^ μ}
    {rowsFit : (Key30.root r).rowCount + 1 ≤ 2 ^ batch} {blocked : (Key30.root r).Blocked low}
    {lowShort : low ≤ μ} {support : ℕ → Prop} [DecidablePred support] {bin : Bool}
    {w flat : Table} {path : List Move} {result : Option ((List E × E) × (List E × E))}
    (runs : (offloadCheck (Batch.liftedReduction β
        (stmt.over fun p : Fin (2 ^ Key30.setupVars) => flat p) challenge μ fits 8
        Key30.quotientDigits₀ room batch rowsFit) 8 support bin w Key30.setupVars flat
        (Batch.codeScan β stmt challenge μ fits 8 Key30.quotientDigits₀ room batch rowsFit
          Key30.setupVars flat low blocked lowShort)).Runs path result) :
    (offloadCheck (Batch.liftedReduction β
        (stmt.over fun p : Fin (2 ^ Key30.setupVars) => flat p) challenge Key30.rootVars
        (Key30.root_sized r member).1 8 Key30.quotientDigits₀ (Key30.root_sized r member).2.1
        Key30.rootBatch (Key30.root_sized r member).2.2.1) 8 support bin w Key30.setupVars flat
        (Batch.codeScan β stmt challenge Key30.rootVars (Key30.root_sized r member).1 8
          Key30.quotientDigits₀ (Key30.root_sized r member).2.1 Key30.rootBatch
          (Key30.root_sized r member).2.2.1 Key30.setupVars flat 7 (Key30.root_blocked r member)
          (by decide))).Runs path result := by
  subst vars batched lowed
  exact runs

omit [Fintype E] [DecidableEq E] in
/-- The points `(ρ_S, r_2)` of the two claims of level 1 as lists of `E`. -/
theorem offPlaces30 {s : Replayer}
    (setupLength : (recordedIn s ⟨0, "stage3.point", none⟩).toList.length = Key30.setupVars)
    (varsLength : (recordedIn s ⟨0, "fused.point", none⟩).toList.length = Key30.rootVars)
    (g : Fin 2) :
    List.ofFn (fun i : Fin (![Key30.setupVars, Key30.rootVars] g) =>
      (((offPointIn s g).getD i Ext.zero).into : E)) = (offPointIn s g).map Ext.into := by
  fin_cases g
  · exact ofFn_getD_map setupLength
  · exact ofFn_getD_map varsLength

omit [Fintype E] [DecidableEq E] in
/-- The points `(ρ_S, r_2)` of the two claims of level 1 as a pair of lists of `E`. -/
theorem offPoints30 (s : Replayer) (g : Fin 2) :
    (offPointIn s g).map (Ext.into (E := E)) =
      ![(recordedIn s ⟨0, "stage3.point", none⟩).toList.map Ext.into,
        (recordedIn s ⟨0, "fused.point", none⟩).toList.map Ext.into] g := by
  fin_cases g <;> rfl

omit [Fintype E] [DecidableEq E] in
/-- The values `(s_{ρ_S}, v_W)` of the two claims of level 1 as a pair of elements of `E`. -/
theorem offValues30 (s : Replayer) :
    (fun g : Fin 2 => ((offValueIn s g).into : E)) =
      ![(firstIn s ⟨0, "stage3.prefix_evaluation", none⟩).into,
        (firstIn s ⟨0, "witness_evaluation", none⟩).into] := by
  funext g
  fin_cases g <;> rfl

omit [Fintype E] [DecidableEq E] in
/-- The commitment of the group 0 of the claim of level 1 is the payload of
`Public.setupRows`. -/
theorem offCommits30 (r : Key30.Row) (pub : Public) (s s' : Replayer) :
    (offClaimIn (E := E) r pub s s').payload 0 =
      payloadOf ((Key30.level₁ r).shape 0).chain _ _ pub.setupRows :=
  rfl

omit [Fintype E] [DecidableEq E] in
/-- The path of the root fold is the path of the offloaded fold. -/
theorem path30_zero (r : Key30.Row) (pub : Public) (proof : ByteArray)
    (messages : Array Message) :
    path30 r pub proof messages E 0 =
      offloadPathIn E pub (fused30 pub proof messages 0) 0 (fold30 r 0) (setup30 r pub 0)
        (fold30 r 0).vars (fold30 r 0).batch := by
  unfold path30
  exact ite_eq_left rfl

variable {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {r : Key30.Row} {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)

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

omit [Degree2 E] [Fintype Coord] [DecidableEq Coord] in
/-- The numbers of the root fold of the model: its fold stage 1, its 84 check stages (with the
23 rounds of Stage 3), its end 86, and its work bits are those of `bits30` at the stages 1 to
85. -/
theorem zeroth30_numbers : (zeroth).start = 1 ∧ (zeroth).costs.length = 84 ∧
    (zeroth).finish = 86 ∧ (zeroth).foldBits = bits30.flatten.getD 1 0 ∧
    ∀ index < 84, (zeroth).bits.getD index 0 = bits30.flatten.getD (1 + 1 + index) 0 := by
  have row : r = Key30.w26 ∨ r = Key30.w27 := by simpa [Key30.rows] using member
  simp only [Extract.offBatch, Tier.finish, Extract.foldCosts_length, Extract.setupCosts,
    List.length_append, List.length_replicate]
  rcases row with rfl | rfl <;> decide +kernel

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- On a transcript that presents the bytes of an accepted proof of `layout30 r`, the stage
`k < 587` has an answer, and its work slot has the work bits `bits30` of the stage. -/
theorem presents30_work {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) {k : ℕ}
    (inside : k < 587) :
    ∃ reply, point.reply k = some reply ∧
      reply none ∈ Extract.workZeros (CodeSlot E) (bits30.flatten.getD k 0) := by
  obtain ⟨scripted, ends, -, -⟩ := verifyProof_script30 member layout accepted
  have long := presents.long
  obtain ⟨⟨reply, moved⟩, found⟩ : ∃ entry, point.rest[k]? = some entry :=
    Option.isSome_iff_exists.mp (by
      rw [List.getElem?_eq_getElem (by omega)]
      rfl)
  have answered : point.reply k = some reply := by simp [Prefix.reply, found]
  exact ⟨reply, answered, (presents.work k inside reply answered).mpr
    (stepOk_of_accept scripted ends terminalSetup accepted decoded _)⟩

/-- Theorem B "→" at the batching root: on a transcript that presents the bytes of an accepted
proof of `layout30 r`, the transcript has the stage 0 and the first link `RootLinked` of
`offLinks` holds (Akita Section 5.4, (72) with `φ = 1`): the payloads, the weights `ϑ` of the
code, the target `Σ_g ϑ_g·v_g`, the segments of the point of each group and the zero work bits
of the stage 0. `points` and `values`: the shape of the public statement. -/
theorem presents30_root {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    0 < point.rest.length ∧
      Extract.RootLinked (zeroth) 0 o.commit o.value o.place
        ((Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 0
          Extract.Page.read o.value o.place).weights point) point := by
  have weighed := presents.weights
  obtain ⟨reply, answered, worked⟩ := presents30_work o shared pub proof messages tLast eLast
    layout accepted terminalSetup decoded presents (k := 0) (by decide)
  subst tower
  obtain ⟨scripted, ends, -, levels⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  have at0 : fusedIndex pub.layout 0 = 276 := by
    rw [layout]
    exact (fusedIndex30_values member zMax rice).1
  have frame : RootFrame pub.ops (fusedIndex pub.layout 0) := by
    rw [at0]
    exact frames.root
  have linked := verifyProof_key30_rootLink (E := E) pub proof member scripted ends terminalSetup
    accepted decoded (levels 0).at_ (layout30_fold r zMax rice 0) frame.weights
    (fun g => 3 + g.val) frame.pointAt frame.pointFresh frame.pointAfter frame.pointKept
    frame.openingsAt frame.openingsFresh frame.openingsAfter frame.openingsKept points values
    (setup30 r pub 0)
  refine ⟨by have := presents.long; omega, ?_, ?_, ?_, fun g => ?_, reply, answered,
    (congrArg (fun n => reply none ∈ Extract.workZeros (CodeSlot E) n) rootBits30.1).mpr worked⟩
  · show ((point.wire 1).data.claim).payload = (point.wire 0).data.commit
    rw [presents.reads.claim, presents.reads.commit]
    rfl
  · rw [weighed]
    show ((point.wire 1).data.claim).weight = _
    rw [presents.reads.claim]
    rfl
  · rw [weighed]
    show ((point.wire 1).data.claim).value = ∑ g, _ * (point.wire 0).data.value g
    rw [presents.reads.claim, presents.reads.value]
    rfl
  · obtain ⟨blocks, length, stride, degree, segments⟩ := linked.1 g
    refine ⟨_, _, _, _, blocks, length, stride, degree, ?_, ?_⟩
    · show ((point.wire 1).data.claim).point g = _
      rw [presents.reads.claim]
      rfl
    · show List.ofFn ((point.wire 0).data.point g) = _
      rw [presents.reads.place]
      show Key30.Note.place (note30 r pub proof messages tLast eLast) g = _
      rw [segments]
      exact ofFn_getD_map (by rw [Array.length_toList]; exact points g)

/-- On a transcript that presents the bytes of an accepted proof of `layout30 r`, the verifier
accepts the work slots, the fold challenges and the response nonce of the root fold. -/
theorem off30_decodes {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    Tier.Decodes (zeroth) point := by
  obtain ⟨-, length, -, foldBits, bits⟩ := zeroth30_numbers o shared
  obtain ⟨⟨reply, answered, decodedAt⟩, -⟩ := presents.level₀
  obtain ⟨scripted, ends, -, -⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  refine ⟨⟨reply, answered, ?_, fun b => ?_⟩, fun index inside other found' => ?_, ?_⟩
  · rw [foldBits]
    exact (presents.work 1 (by decide) reply answered).mpr (ok _)
  · rw [decodedAt b]
    rfl
  · rw [length] at inside
    rw [bits index inside]
    exact (presents.work (1 + 1 + index) (by omega) other found').mpr (ok _)
  · exact (presents.nonce 0 (by decide)).mpr (ok _)

/-- On a transcript that presents the bytes of an accepted proof of `layout30 r`, the game of
the checks of the offloaded root fold of the model, with the split `Key30.Tower.scan`, ends in the
recorded claims `(fused.point, witness_evaluation)` and
`(stage3.point, stage3.prefix_evaluation)` of the code. `expanded`: the setup prefix of the root
fold exists. -/
theorem off30_game {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    Tier.game (zeroth) (fun _ => 0) point = .pure (some
      (((recordedIn (fused30 pub proof messages 0) ⟨0, "fused.point", none⟩).toList.map Ext.into,
        (firstIn (fused30 pub proof messages 0) ⟨0, "witness_evaluation", none⟩).into),
        ((recordedIn (fused30 pub proof messages 0) ⟨0, "stage3.point", none⟩).toList.map
          Ext.into,
        (firstIn (fused30 pub proof messages 0) ⟨0, "stage3.prefix_evaluation", none⟩).into))) := by
  obtain ⟨⟨reply, answered, decodedAt⟩, presented⟩ := presents.level₀
  have challenged := Extract.challengeAt_of_reply _ _ _ answered decodedAt
  subst tower
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  have at0 : fusedIndex pub.layout 0 = 276 := by
    rw [layout]
    exact (fusedIndex30_values member zMax rice).1
  have frame : RootFrame pub.ops (fusedIndex pub.layout 0) := by
    rw [at0]
    exact frames.root
  have none_ := (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2
  have ran := (replay_step_ok pub proof messages none_ (levels 0).at_).1
  have found : pub.setupFor (fold30 r 0).setupCount = some (setup30 r pub 0) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have rooted := (verifyProof_key30_rootLink (E := E) pub proof member scripted ends
    terminalSetup accepted decoded (levels 0).at_ (layout30_fold r zMax rice 0) frame.weights
    (fun g => 3 + g.val) frame.pointAt frame.pointFresh frame.pointAfter frame.pointKept
    frame.openingsAt frame.openingsFresh frame.openingsAfter frame.openingsKept points values
    (setup30 r pub 0)).2
  obtain ⟨staged, stage3, runs⟩ := verifyProof_key30_root_of (E := E) r member pub proof layout
    accepted terminalSetup decoded rfl found (fun _ => basis20 E) (fun _ t => basis20_apply t)
    (fun g i => challenge30₀ r pub proof messages ⟨g, i⟩) (fun k i => by
      simp only [challenge30₀, Equiv.symm_apply_apply]) 0
    (Shape.pad (Batch.shape (Key30.level₁ r) 0) (flat30 pub))
  obtain rfl := stage3In_before pub proof (decode_aligned decoded) ran off.setup stage3
  have claimed : (point.wire 1).data.claim =
      rootClaimIn30 r pub (fused30 pub proof messages 0) := presents.reads.claim
  have same := root30_over r pub (rootClaimIn30 (E := E) r pub (fused30 pub proof messages 0))
    rooted
  rw [← claimed] at same
  have game := scan30_game
    (tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586)
    shared (point.wire 1) (fun g i => challenge30₀ r pub proof messages ⟨g, i⟩)
    ((Key30.root r).gaps Key30.quotientDigits₀).support (Key30.root r).compressed 0 same
  have casted := root30_cast member (key30Root_fields member (layout30_fold r zMax rice 0)).1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.2.1 runs
  rw [path30_zero] at presented
  refine (Extract.Tier.game_eq_pure_iff_of_runs _ 0 point presented ?_ _).mpr rfl
  unfold Tier.challenge
  rw [challenged]
  exact runs_of_eq game casted

/-- Theorem B "→" at the root fold (Akita Figure 4, steps 3 and 5, and Section 9 with (136)): on
a transcript that presents the bytes of an accepted proof of `layout30 r`, the link
`Tier.Offloaded` from the offloaded root fold to the two claims of level 1 holds: the stages,
the fold challenges and the work bits (`off30_decodes`), the game of the checks
(`off30_game`), the points and the values of the two claims, and their commitments. `expanded`:
the setup prefix of the root fold exists. `registered`: the premise of Akita Lemma 9.1, the
payload of `Public.setupRows` is the commitment of the setup prefix. -/
theorem presents30_off {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (registered : Registered30 r pub)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    Tier.Offloaded (zeroth) o.commits o.values o.places o.registry o.commit₁ point := by
  obtain ⟨-, -, finished, -, -⟩ := zeroth30_numbers o shared
  have decodes := off30_decodes o shared pub proof messages tLast eLast layout accepted
    terminalSetup decoded presents
  have game := off30_game o shared pub proof messages tLast eLast layout accepted terminalSetup
    decoded points values expanded tower presents
  subst tower
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have none_ := (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2
  have ran := (replay_step_ok pub proof messages none_ (levels 0).at_).1
  have setupLength := stage3Point_before pub proof (decode_aligned decoded) ran off.setup
  have varsLength := (fusedPoint_before pub proof (decode_aligned decoded) ran
    (levels 0).game).trans (key30Root_fields member (layout30_fold r zMax rice 0)).1
  refine ⟨by rw [finished]; have := presents.long; omega, decodes, _, _, _, _, game, ?_, ?_, ?_,
    ?_⟩
  · rw [finished]
    funext g
    show List.ofFn ((point.wire 86).data.points g) = _
    rw [presents.reads.places]
    exact (offPlaces30 setupLength varsLength g).trans (offPoints30 (E := E) _ g)
  · rw [finished]
    show (point.wire 86).data.values = _
    rw [presents.reads.values]
    exact offValues30 (E := E) _
  · rw [finished]
    show (point.wire 86).data.commits 0 = _
    rw [presents.reads.commits]
    exact (offCommits30 (E := E) r pub (fused30 pub proof messages 0)
      (fused30 pub proof messages 1)).trans registered
  · rw [finished]
    show (point.wire 86).data.commits 1 = (point.wire 2).data.commit₁
    rw [presents.reads.commits, presents.reads.commit₁]
    rfl

/-- Theorem B "→" at the batching stage of the two claims of level 1 (Akita Section 5.4, (72)
with `φ = 1`, for the claims of (136)): on a transcript that presents the bytes of an accepted
proof of `layout30 r`, the transcript has the stage 86 and the second link `RootLinked` of
`offLinks` holds: the payloads, the weights `ϑ` of level 1 of the code, the target
`ϑ_0·s_{ρ_S} + ϑ_1·v_W`, the segments of the points `ρ_S` and `r_2` and the zero work bits of
the stage 86. -/
theorem presents30_batch {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point) :
    Tier.finish zeroth < point.rest.length ∧
      Extract.RootLinked (first) (Tier.finish zeroth) o.commits o.values o.places
        ((Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total)
          (Tier.finish zeroth) Extract.Page.read o.values o.places).weights point) point := by
  obtain ⟨-, -, finished, -, -⟩ := zeroth30_numbers o shared
  have weighed := presents.weights₁
  obtain ⟨reply, answered, worked⟩ := presents30_work o shared pub proof messages tLast eLast
    layout accepted terminalSetup decoded presents (k := 86) (by decide)
  rw [finished] at weighed ⊢
  subst tower
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have frames := verifyProof_frames30 member layout accepted
  have at0 : fusedIndex pub.layout 0 = 276 := by
    rw [layout]
    exact (fusedIndex30_values member zMax rice).1
  have at1 : fusedIndex pub.layout 1 = 527 := by
    rw [layout]
    exact (fusedIndex30_values member zMax rice).2.1
  have frame : OffFrame pub.ops (fusedIndex pub.layout 0) 277 278 279
      (fusedIndex pub.layout 1) := by
    rw [at0, at1]
    exact frames.off
  have none_ := (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2
  have ran := (replay_step_ok pub proof messages none_ (levels 0).at_).1
  have setupLength := stage3Point_before pub proof (decode_aligned decoded) ran off.setup
  have varsLength := (fusedPoint_before pub proof (decode_aligned decoded) ran
    (levels 0).game).trans (key30Root_fields member (layout30_fold r zMax rice 0)).1
  have linked := verifyProof_key30_offLink (E := E) pub proof member scripted ends terminalSetup
    accepted decoded (layout30_fold r zMax rice 0) (levels 0).game off.setup frame.prefixOne
    frame.valueOne (layout30_fold r zMax rice 1) frame.weights frame.setupAt frame.pointAt
    frame.openingsAt frame.setupBefore frame.pointBefore frame.openingsBefore frame.setupAfter
    frame.pointAfter frame.openingsAfter frame.setupHeld frame.pointHeld frame.openingsHeld
    frame.setupFresh frame.pointFresh frame.openingsFresh frame.setupKept frame.pointKept
    frame.openingsKept (setup30 r pub 1)
  refine ⟨by have := presents.long; omega, ?_, ?_, ?_, fun g => ?_, reply, answered,
    (congrArg (fun n => reply none ∈ Extract.workZeros (CodeSlot E) n) rootBits30.2).mpr worked⟩
  · show ((point.wire 87).data.claim₁).payload = (point.wire 86).data.commits
    rw [presents.reads.claim₁, presents.reads.commits]
    rfl
  · rw [weighed]
    show ((point.wire 87).data.claim₁).weight = _
    rw [presents.reads.claim₁]
    rfl
  · rw [weighed]
    show ((point.wire 87).data.claim₁).value = ∑ g, _ * (point.wire 86).data.values g
    rw [presents.reads.claim₁, presents.reads.values]
    rfl
  · obtain ⟨blocks, length, stride, degree, segments⟩ := linked.1 g
    refine ⟨_, _, _, _, blocks, length, stride, degree, ?_, ?_⟩
    · show ((point.wire 87).data.claim₁).point g = _
      rw [presents.reads.claim₁]
      rfl
    · show List.ofFn ((point.wire 86).data.points g) = _
      rw [presents.reads.places, segments]
      exact offPlaces30 setupLength varsLength g

end NightstreamFPrime.Spec.Compression.Akita.Replay
