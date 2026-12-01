import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Results

/-! The results of the games of the levels 3 to 6 of a row of `key30.aks` with the tensor
reduction of their claim, on a transcript that shows the paths of the code, and the readings of
the claims of the levels 4 to 6 and of the statement of the terminal after them (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, Section 8.2 and Section 10.3).

- `Tier.TraceLinked.claim_of_game`, `Terminal.Linked.statement_of_game`: the links
  `Tier.TraceLinked` and `Terminal.Linked` with a known result of the game of the level give the
  claim of the next level and the statement of the terminal, with the stages as equations.
- `tracePoints_split`: the segments `packPoint`, `positionPoint` and `blockPoint` of a point from a
  split of the point by the lengths of the segments.
- `tensor30_result`: `tensor30_runs` with the result of the tensor check: the recorded tensor
  point `ρ`, the factor `θ` and the final claim on the last state.
- `reads30_traced₃` to `reads30_traced₅`: on a transcript that `Key30.Tower.accepts` accepts and
  that shows the path `pathAt30` of the level, the claim of the next level is the claim of
  `note30`, when its commitment and its opening payload are those of `note30` (the link
  `Tier.TraceLinked`). `reads30_terminal`: in the same way, the statement of the terminal at the
  wire message 586, when the state at the wire message 493 is the state of `note30` and the matrix
  of the statement of the wire message 586 is the matrix of the setup (the link `Terminal.Linked`
  does not read that matrix). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)

section Trace

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {S : Shape} {O : OpeningShape S} {fold : Descriptor} {S' : Shape} {O' : OpeningShape S'}
  {fold' : Descriptor} {Ring Stmt Brk Brk' Wire Coord Slot Result' Source' : Type} [Zero Ring]
  {total : ℕ} [Fintype Slot] [Fintype Coord] [DecidableEq Coord] {m : ℕ}

/-- The link `Tier.TraceLinked` with the result `(ρ, θ, v)` of the game of the level `T` gives the
claim of the next level `N` at its fold stage `a`: `TraceClaim.ofPoint` of the commitment of the
message `b` after the fold challenge of `T`, of the segments of a split of `ρ` with the lengths of
the shape of `N`, and of `θ` and `v`. -/
theorem Tier.TraceLinked.claim_of_game
    {T : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E × E)) Table}
    {N : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source'}
    {quarter : 4 * m = S'.innerDegree} {commit : Wire → S'.Payload}
    {point : Prefix Wire (Option Coord → Slot) total}
    (linked : T.TraceLinked N quarter commit point) {a b : ℕ} (started : N.start = a)
    (next : T.start + 1 = b) {ρ : List E} {θ v : E}
    (game : T.game (fun _ => 0) point = .pure (some (ρ, θ, v))) :
    ∃ block position pack openPayload, ρ = pack ++ (position ++ block) ∧
      S'.blockLength = 2 ^ position.length ∧ 2 * m = 2 ^ pack.length ∧
      N.claim (point.wire a) =
        TraceClaim.ofPoint quarter (commit (point.wire b)) openPayload block position pack θ v := by
  obtain ⟨-, -, block, position, pack, θ', v', openPayload, linkedGame, -, length, packed,
    claimed⟩ := linked
  subst started next
  have result := game.symm.trans linkedGame
  simp only [Game.pure.injEq, Option.some.injEq, Prod.mk.injEq] at result
  obtain ⟨rfl, rfl, rfl⟩ := result
  exact ⟨block, position, pack, openPayload, rfl, length, packed, claimed⟩

end Trace

namespace Terminal

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {S : Shape} {O : OpeningShape S} {fold : Descriptor} {S' : Shape}
  {Ring Stmt Brk Wire Coord Slot : Type} [Zero Ring] {total : ℕ} [Fintype Slot] [Nonempty Slot]
  [Fintype Coord] [DecidableEq Coord] {route : Route} {m : ℕ}

omit [Nonempty Slot] in
/-- The link `Terminal.Linked` with the result `(ρ, θ, v)` of the game of the last level `T` gives
the statement of the terminal: `TerminalStatement.ofPoint` of the state of the message `b` after
the fold challenge of `T`, of the segments of a split of `ρ` with the lengths of the shape of the
terminal, and of `θ` and `v`. -/
theorem Linked.statement_of_game
    {T : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E × E)) Table}
    {L : Terminal S' E Wire Coord Slot total route} {quarter : 4 * m = S'.innerDegree}
    {stateOf : Wire → Fin S'.blocks → Fin S'.innerRank → Rq S'.innerDegree}
    {point : Prefix Wire (Option Coord → Slot) total}
    (linked : Terminal.Linked T L quarter stateOf point) {b : ℕ} (next : T.start + 1 = b)
    {ρ : List E} {θ v : E} (game : T.game (fun _ => 0) point = .pure (some (ρ, θ, v))) :
    ∃ block position pack, ρ = pack ++ (position ++ block) ∧
      S'.blockLength = 2 ^ position.length ∧ 2 * m = 2 ^ pack.length ∧
      L.statement point =
        TerminalStatement.ofPoint quarter L.matrix (stateOf (point.wire b)) block position pack θ
          v := by
  obtain ⟨-, -, block, position, pack, θ', v', linkedGame, -, length, packed, stated⟩ := linked
  subst next
  have result := game.symm.trans linkedGame
  simp only [Game.pure.injEq, Option.some.injEq, Prod.mk.injEq] at result
  obtain ⟨rfl, rfl, rfl⟩ := result
  exact ⟨block, position, pack, rfl, length, packed, stated⟩

end Terminal

end NightstreamFPrime.Spec.Compression.Akita.Extract

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

section Points

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

/-- The segments `packPoint`, `positionPoint` and `blockPoint` of a point `ρ` of a shape `S` with
`d = 4·m` are the segments of a split of `ρ` with `2·m = 2^|pack|` and `M = 2^|position|`. -/
theorem tracePoints_split (S : Shape) {m : ℕ} (quarter : 4 * m = S.innerDegree) (ρ : List Ext)
    {block position pack : List E} (split : ρ.map Ext.into = pack ++ (position ++ block))
    (length : S.blockLength = 2 ^ position.length) (packed : 2 * m = 2 ^ pack.length) :
    (packPoint S ρ).map (Ext.into (E := E)) = pack ∧
      (positionPoint S ρ).map (Ext.into (E := E)) = position ∧
      (blockPoint S ρ).map (Ext.into (E := E)) = block := by
  have a : Nat.log 2 (S.innerDegree / 2) = pack.length := by
    rw [show S.innerDegree / 2 = 2 * m by omega, packed, Nat.log_pow (by norm_num)]
  have b : Nat.log 2 S.blockLength = position.length := by
    rw [length, Nat.log_pow (by norm_num)]
  have split' : ρ.map Ext.into = pack ++ ([] ++ (position ++ block)) := by
    rw [List.nil_append]
    exact split
  obtain ⟨first, -, third, fourth⟩ := segments_of_split Ext.into split'
  simp only [List.length_nil, Nat.add_zero] at third fourth
  unfold packPoint positionPoint blockPoint
  rw [a, b]
  exact ⟨first, third, fourth⟩

end Points

section Tensor

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- `tensor30_runs` with its result: after a run with no stop up to and with the `tensor.end` at
`t` of the claim of the level `level`, the tensor check of the model for the claim recorded before
`c` runs on the tensor reduction of the claim on the state before `c'` to the recorded tensor point
`ρ`, the factor `θ = mle ρ (tensorWeight r_2.tail η)` and the final claim, each on the state
before `c'`, also after a later stop. -/
theorem tensor30_result {L : Layout} (erased : pub.ops.toList.map Op.erase = skeleton L)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0) {level ν c t c' : ℕ}
    (frame : TensorFrame pub.ops level ν c t c')
    (rounds : roundsOn L ⟨level + 1, "tensor.sumcheck", none⟩ ν t c' = true)
    (through : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (t + 1))
      (channelStart pub)).1 = .ok ()) (w : Table) :
    (tensorCheck ν w
        ((recordedIn (stateBefore pub proof messages pub.ops c)
          ⟨level, "fused.point", none⟩).toList.map (Ext.into (E := E)))
        (firstIn (stateBefore pub proof messages pub.ops c)
          ⟨level, "witness_evaluation", none⟩).into).Runs
      (tensorAt E (stateBefore pub proof messages pub.ops c') level ν)
      (some ((recordedIn (stateBefore pub proof messages pub.ops c')
          ⟨level + 1, "tensor.sumcheck.point", none⟩).toList.map Ext.into,
        mle ((recordedIn (stateBefore pub proof messages pub.ops c')
          ⟨level + 1, "tensor.sumcheck.point", none⟩).toList.map Ext.into)
          (tensorWeight ((recordedIn (stateBefore pub proof messages pub.ops c')
            ⟨level, "fused.point", none⟩).toList.tail.map Ext.into)
            (firstIn (stateBefore pub proof messages pub.ops c')
              ⟨level + 1, "tensor.eta", none⟩).into),
        (firstIn (stateBefore pub proof messages pub.ops c')
          ⟨level + 1, "tensor.final_claims", none⟩).into)) := by
  obtain ⟨ranT, steppedT⟩ := before_step pub proof messages frame.at_ (Nat.lt_succ_self t)
    through
  have game := tensor_game_before pub proof messages (E := E) aligned ⟨level, "fused.point", none⟩
    ⟨level, "witness_evaluation", none⟩ frame.rounds ranT w
  obtain ⟨o, found⟩ := tensor_some_of_step pub proof messages t _ (level + 1) ν
    ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩ _ steppedT
  have passes := Option.isSome_iff_exists.mpr ⟨o, found⟩
  rw [tensorPath_full E _ _ _ _ _ _ _ _ passes, found, Option.map_some] at game
  obtain ⟨-, oPoint, oClaim⟩ := tensorRun_some found
  obtain ⟨e, shaped⟩ := roundsAt_sound frame.rounds
  obtain ⟨-, -, points⟩ := rounds_facts pub proof messages _ (channelStart_fresh pub)
    (channelStart_empty pub) _ _ ν 2 e shaped (aligned_take messages _ t _ aligned) ranT
  have pointIs : o.point = (recordedIn (stateBefore pub proof messages pub.ops t)
      ⟨level + 1, "tensor.sumcheck.point", none⟩).toList := by
    rw [oPoint]
    exact points
  rw [pointIs, oClaim] at game
  obtain ⟨kept, -⟩ := stateBefore_frees pub proof messages frame.after frame.kept
  obtain ⟨held, -⟩ := stateBefore_frees pub proof messages frame.before frame.held
  have sums := rounds_after (pub := pub) (proof := proof) (messages := messages) erased rounds ranT
  have point := (held ⟨level, "fused.point", none⟩ (by simp)).1
  have value := firstIn_congr (held ⟨level, "witness_evaluation", none⟩ (by simp)).1
  have later := (kept ⟨level, "fused.point", none⟩ (by simp [tensorKeys])).1
  have partials := (kept ⟨level + 1, "tensor.partials", none⟩ (by simp [tensorKeys])).1
  have eta := firstIn_congr (kept ⟨level + 1, "tensor.eta", none⟩ (by simp [tensorKeys])).1
  have final :=
    firstIn_congr (kept ⟨level + 1, "tensor.final_claims", none⟩ (by simp [tensorKeys])).1
  have rho := (kept ⟨level + 1, "tensor.sumcheck.point", none⟩ (by simp [tensorKeys])).1
  rw [point, value] at game
  unfold tensorAt
  rw [partials, eta, final, rho, later, point, ← sums]
  exact game

end Tensor

section Levels

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message} {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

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

local notation "pathEnd" ℓ =>
  pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ

local notation "ranThrough" c =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (c + 1))
    (channelStart pub)) = Except.ok ()

local notation "noteOf" =>
  note30 (E := E) r pub proof messages tLast eLast

include member layout scripted

/-- On a transcript that `Key30.Tower.accepts` accepts and that shows the fold challenges
`challengePack30` and the path `pathAt30` of level 3 on its last state, the claim of level 4 at the
wire message 319 is the claim of `note30`, when the claim of level 3 of the wire message 236 is
the claim of level 3 of the replay, the run has no stop up to and with the `tensor.end` of its
claim (1012), and the commitment of level 4 at the wire message 237 and the opening payload of
the claim are those of `note30`: the checks of level 3 with the tensor reduction run on this path
to the recorded tensor point, factor and final claim of the code, and the link
`Tier.TraceLinked` puts them in the claim of level 4. `expanded`: the setup prefix of level 3
exists. -/
theorem reads30_traced₃
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 3).setupCount).isSome)
    (claimed : (point.wire 236).data.claim₃ =
      packClaimIn 2 (Key30.level₃ r) (fused30 pub proof messages 2) (fused30 pub proof messages 3))
    (tensored : ranThrough 1012) (accepts : o.accepts shared Extract.Page.read point)
    (shows : Tier.Shows (third) (challengePack30 pub proof messages 3 (Key30.level₃ r))
      (pathEnd 3) 0 point)
    (committed : (point.wire 237).data.commit₄ = (noteOf).commit₄)
    (opened : (point.wire 319).data.claim₄.openPayload = (noteOf).claim₄.openPayload) :
    (point.wire 319).data.claim₄ = (noteOf).claim₄ := by
  subst tower
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, at2, at3, at4, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at2 at3 at4
  obtain ⟨-, -, -, l3, -⟩ := last30_values member
  have fused : ranThrough (fusedIndex pub.layout 3) := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 3 + 1) _ tensored
    rwa [List.take_take, Nat.min_eq_left (by rw [at3]; omega)] at cut
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 3) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have link : LinkFrame pub.ops 2 (fusedIndex pub.layout 2) 748 749 (fusedIndex pub.layout 3) := by
    rw [at2, at3]
    exact frames.pack₃
  have frame : TensorFrame pub.ops 3 (Key30.level₃ r).tail (fusedIndex pub.layout 3) 1012
      (fusedIndex pub.layout 4) := by
    rw [at3, at4]
    exact frames.tensor₄
  have levels := levels30_of member layout scripted
  have game₂ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2) = true := (levels 2).game
  have game₃ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) 3
      (fold30 r 3) = true := (levels 3).game
  have drawn₃ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) 3
      (fold30 r 3).groups = true := (levels 3).drawn
  have found : pub.setupFor (fold30 r 3).setupCount = some (setup30 r pub 3) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have packed := (key30_packLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_of_mem _ List.mem_cons_self) before (layout30_fold r zMax rice 2) game₂
    link.pointAt link.openingsAt link.pointBefore link.openingsBefore link.pointAfter
    link.openingsAfter link.pointHeld link.openingsHeld link.pointFresh link.openingsFresh
    link.pointKept link.openingsKept (layout30_fold r zMax rice 3) (setup30 r pub 3)).2.2.2.2.2
  obtain ⟨fits, room, rowsFit, runs⟩ := key30_pack_before (E := E) member pub proof aligned
    (L := Key30.level₃ r) (List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 3)
    game₃ drawn₃ before rfl found (basis E) basis_apply
    (challengePack30 pub proof messages 3 (Key30.level₃ r)) (fun _ => rfl) 0
  obtain ⟨-, -, -, -, -, vars, batched, -⟩ := layout30_pack member (L := Key30.level₃ r)
    (List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 3)
  have packed' : packStatementFor (E := E) (Key30.level₃ r).opening (setup30 r pub 3)
      (claimPointIn (fused30 pub proof messages 3) 3 0)
      (dataIn pub (fused30 pub proof messages 3) 3) .witness
      (rowsIn (fused30 pub proof messages 3) 3 (fold30 r 3))
      (claimsIn (fused30 pub proof messages 3) 3 (fold30 r 3)) =
      ((point.wire 236).data.claim₃).statement
        (Key.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).opening) := by
    rw [claimed]
    exact packed
  rw [packed', lifted_cast (β := basis E) vars batched (Key30.level₃_sized r member).1
    (Key30.level₃_sized r member).2.1 (Key30.level₃_sized r member).2.2.1] at runs
  have at_ : pub.ops[fusedIndex pub.layout 3]? =
      some (.check ⟨3, "fused.end", none⟩ (.fused 3 (fold30 r 3))) := (levels 3).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3) ++
      [(.check ⟨3, "fused.end", none⟩ (.fused 3 (fold30 r 3)), fusedIndex pub.layout 3)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at_]
    exact fused
  obtain ⟨i, a, e, shape⟩ := (levels 3).shape
  have folded : foldRunIn pub (fused30 pub proof messages 3) 3 (fold30 r 3) =
      some ((recordedIn (fused30 pub proof messages 3) ⟨3, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages 3) ⟨3, "witness_evaluation", none⟩) :=
    foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ 3 (fold30 r 3) shape stepped
  rw [folded] at runs
  have rounds := (lateChecked30_of member).2.2.2.2.2.1
  rw [l3, ← at4] at rounds
  have tensorRuns := tensor30_result E erased aligned frame rounds tensored 0
  rw [pathAt30_tensor E member layout scripted (ℓ := 3) (by decide) fused,
    show last30 r 3 = fusedIndex pub.layout 4 by rw [l3, at4]] at shows
  obtain ⟨-, -, ⟨start, -⟩, -⟩ := numbers30 _ shared
  have game := Tier.game_of_shows _ shows start (Game.runs_bind runs tensorRuns)
  obtain ⟨-, -, -, -, -, traced, -⟩ := accepts
  obtain ⟨-, -, -, start₃, start₄, -⟩ := starts30_of _ shared
  obtain ⟨blk, pos, pck, openPayload, split, length, wide, claimed'⟩ :=
    traced.claim_of_game start₄ (congrArg (· + 1) start₃) game
  obtain ⟨pckE, posE, blkE⟩ :=
    tracePoints_split Key30.level₄.shape Key30.quarters.1 _ split length wide
  have claimed'' : (point.wire 319).data.claim₄ = Extract.TraceClaim.ofPoint Key30.quarters.1
      ((point.wire 237).data.commit₄) openPayload blk pos pck _ _ := claimed'
  have openEq : openPayload = (noteOf).claim₄.openPayload := by
    rw [claimed''] at opened
    exact opened
  rw [claimed'', committed, openEq, ← pckE, ← posE, ← blkE]
  rfl

/-- On a transcript that `Key30.Tower.accepts` accepts and that shows the fold challenges
`challengeTrace` and the path `pathAt30` of level 4 on its last state, the claim of level 5 at the
wire message 398 is the claim of `note30`, when the claim of level 4 of the wire message 319 is
the claim of level 4 of the replay, the run has no stop up to and with the `tensor.end` of its
claim (1264), and the commitment of level 5 at the wire message 320 and the opening payload of
the claim are those of `note30` (the link `Tier.TraceLinked`). `expanded`: the setup prefix of
level 4 exists. -/
theorem reads30_traced₄
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 4).setupCount).isSome)
    (claimed : (point.wire 319).data.claim₄ =
      traceClaimIn (fused30 pub proof messages 4) 3 Key30.level₄ Key30.quarters.1)
    (tensored : ranThrough 1264) (accepts : o.accepts shared Extract.Page.read point)
    (shows : Tier.Shows (fourth) (challengeTrace pub proof messages 4 Key30.level₄) (pathEnd 4) 0
      point)
    (committed : (point.wire 320).data.commit₅ = (noteOf).commit₅)
    (opened : (point.wire 398).data.claim₅.openPayload = (noteOf).claim₅.openPayload) :
    (point.wire 398).data.claim₅ = (noteOf).claim₅ := by
  subst tower
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, at3, at4, at5, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at3 at4 at5
  obtain ⟨-, -, -, -, l4, -⟩ := last30_values member
  have fused : ranThrough (fusedIndex pub.layout 4) := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 4 + 1) _ tensored
    rwa [List.take_take, Nat.min_eq_left (by rw [at4]; omega)] at cut
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 4) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have tensorBefore : TensorFrame pub.ops 3 (Key30.level₃ r).tail (fusedIndex pub.layout 3) 1012
      (fusedIndex pub.layout 4) := by
    rw [at3, at4]
    exact frames.tensor₄
  have frame : TensorFrame pub.ops 4 Key30.level₄.tail (fusedIndex pub.layout 4) 1264
      (fusedIndex pub.layout 5) := by
    rw [at4, at5]
    exact frames.tensor₅
  have levels := levels30_of member layout scripted
  have game₄ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4)) 4
      (fold30 r 4) = true := (levels 4).game
  have found : pub.setupFor (fold30 r 4).setupCount = some (setup30 r pub 4) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  obtain ⟨ranT, steppedT⟩ := before_step pub proof messages tensorBefore.at_
    (by rw [at4]; decide) before
  have link := (key30_traceLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_self)
    tensorBefore.rounds ranT steppedT tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 4) (by decide) (setup30 r pub 4)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_trace_before (E := E) member pub proof aligned
    (layout30_fold r zMax rice 4) game₄ before rfl found
    (challengeTrace pub proof messages 4 Key30.level₄) (fun _ => rfl) 0
  obtain ⟨-, -, -, -, vars, batched, -⟩ := layout30_trace (L := Key30.level₄) member
    List.mem_cons_self (layout30_fold r zMax rice 4)
  have before' : traceStatementFor (E := E) Key30.level₄.opening quarter (setup30 r pub 4)
      (traceValuesIn (fused30 pub proof messages 4) 4 (fold30 r 4))
      (dataIn pub (fused30 pub proof messages 4) 4) .witness
      (rowsIn (fused30 pub proof messages 4) 4 (fold30 r 4))
      (claimsIn (fused30 pub proof messages 4) 4 (fold30 r 4)) =
      ((point.wire 319).data.claim₄).statement
        (Key.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.opening) := by
    rw [claimed]
    exact link
  rw [before', trace_cast vars batched Key30.level₄_sized.1 Key30.level₄_sized.2.1] at runs
  have at_ : pub.ops[fusedIndex pub.layout 4]? =
      some (.check ⟨4, "fused.end", none⟩ (.fused 4 (fold30 r 4))) := (levels 4).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4) ++
      [(.check ⟨4, "fused.end", none⟩ (.fused 4 (fold30 r 4)), fusedIndex pub.layout 4)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at_]
    exact fused
  obtain ⟨i, a, e, shape⟩ := (levels 4).shape
  have folded : foldRunIn pub (fused30 pub proof messages 4) 4 (fold30 r 4) =
      some ((recordedIn (fused30 pub proof messages 4) ⟨4, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages 4) ⟨4, "witness_evaluation", none⟩) :=
    foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ 4 (fold30 r 4) shape stepped
  rw [folded] at runs
  have rounds := (lateChecked30_of member).2.2.2.2.2.2.1
  rw [l4, ← at5] at rounds
  have tensorRuns := tensor30_result E erased aligned frame rounds tensored 0
  rw [pathAt30_tensor E member layout scripted (ℓ := 4) (by decide) fused,
    show last30 r 4 = fusedIndex pub.layout 5 by rw [l4, at5]] at shows
  obtain ⟨-, -, -, ⟨start, -⟩, -⟩ := numbers30 _ shared
  have game := Tier.game_of_shows _ shows start (Game.runs_bind runs tensorRuns)
  obtain ⟨-, -, -, -, -, -, traced, -⟩ := accepts
  obtain ⟨-, -, -, -, start₄, start₅, -⟩ := starts30_of _ shared
  obtain ⟨blk, pos, pck, openPayload, split, length, wide, claimed'⟩ :=
    traced.claim_of_game start₅ (congrArg (· + 1) start₄) game
  obtain ⟨pckE, posE, blkE⟩ :=
    tracePoints_split Key30.level₅.shape Key30.quarters.2.1 _ split length wide
  have claimed'' : (point.wire 398).data.claim₅ = Extract.TraceClaim.ofPoint Key30.quarters.2.1
      ((point.wire 320).data.commit₅) openPayload blk pos pck _ _ := claimed'
  have openEq : openPayload = (noteOf).claim₅.openPayload := by
    rw [claimed''] at opened
    exact opened
  rw [claimed'', committed, openEq, ← pckE, ← posE, ← blkE]
  rfl

/-- On a transcript that `Key30.Tower.accepts` accepts and that shows the fold challenges
`challengeTrace` and the path `pathAt30` of level 5 on its last state, the claim of level 6 at the
wire message 492 is the claim of `note30`, when the claim of level 5 of the wire message 398 is
the claim of level 5 of the replay, the run has no stop up to and with the `tensor.end` of its
claim (1566), and the commitment of level 6 at the wire message 399 and the opening payload of
the claim are those of `note30` (the link `Tier.TraceLinked`). `expanded`: the setup prefix of
level 5 exists. -/
theorem reads30_traced₅
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 5).setupCount).isSome)
    (claimed : (point.wire 398).data.claim₅ =
      traceClaimIn (fused30 pub proof messages 5) 4 Key30.level₅ Key30.quarters.2.1)
    (tensored : ranThrough 1566) (accepts : o.accepts shared Extract.Page.read point)
    (shows : Tier.Shows (fifth) (challengeTrace pub proof messages 5 Key30.level₅) (pathEnd 5) 0
      point)
    (committed : (point.wire 399).data.commit₆ = (noteOf).commit₆)
    (opened : (point.wire 492).data.claim₆.openPayload = (noteOf).claim₆.openPayload) :
    (point.wire 492).data.claim₆ = (noteOf).claim₆ := by
  subst tower
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, at4, at5, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at4 at5 at6
  obtain ⟨-, -, -, -, -, l5, -⟩ := last30_values member
  have fused : ranThrough (fusedIndex pub.layout 5) := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 5 + 1) _ tensored
    rwa [List.take_take, Nat.min_eq_left (by rw [at5]; omega)] at cut
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 5) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have tensorBefore : TensorFrame pub.ops 4 Key30.level₄.tail (fusedIndex pub.layout 4) 1264
      (fusedIndex pub.layout 5) := by
    rw [at4, at5]
    exact frames.tensor₅
  have frame : TensorFrame pub.ops 5 Key30.level₅.tail (fusedIndex pub.layout 5) 1566
      (fusedIndex pub.layout 6) := by
    rw [at5, at6]
    exact frames.tensor₆
  have levels := levels30_of member layout scripted
  have game₅ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5)) 5
      (fold30 r 5) = true := (levels 5).game
  have found : pub.setupFor (fold30 r 5).setupCount = some (setup30 r pub 5) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  obtain ⟨ranT, steppedT⟩ := before_step pub proof messages tensorBefore.at_
    (by rw [at5]; decide) before
  have link := (key30_traceLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_of_mem _ List.mem_cons_self)
    tensorBefore.rounds ranT steppedT tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 5) (by decide) (setup30 r pub 5)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_traceSq_before (E := E) member pub proof aligned
    (listed := List.mem_cons_self) (layout30_fold r zMax rice 5) game₅ before rfl found
    (challengeTrace pub proof messages 5 Key30.level₅) (fun _ => rfl) 0
  obtain ⟨-, -, -, -, vars, batched, -⟩ := layout30_trace (L := Key30.level₅) member
    (List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 5)
  have before' : traceStatementFor (E := E) Key30.level₅.opening quarter (setup30 r pub 5)
      (traceValuesIn (fused30 pub proof messages 5) 5 (fold30 r 5))
      (dataIn pub (fused30 pub proof messages 5) 5) .witness
      (rowsIn (fused30 pub proof messages 5) 5 (fold30 r 5))
      (claimsIn (fused30 pub proof messages 5) 5 (fold30 r 5)) =
      ((point.wire 398).data.claim₅).statement
        (Key.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.opening) := by
    rw [claimed]
    exact link
  rw [before', trace_cast vars batched (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).1
    (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)).2.1, (fold30_limits member).1] at runs
  have at_ : pub.ops[fusedIndex pub.layout 5]? =
      some (.check ⟨5, "fused.end", none⟩ (.fused 5 (fold30 r 5))) := (levels 5).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 5) ++
      [(.check ⟨5, "fused.end", none⟩ (.fused 5 (fold30 r 5)), fusedIndex pub.layout 5)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at_]
    exact fused
  obtain ⟨i, a, e, shape⟩ := (levels 5).shape
  have folded : foldRunIn pub (fused30 pub proof messages 5) 5 (fold30 r 5) =
      some ((recordedIn (fused30 pub proof messages 5) ⟨5, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages 5) ⟨5, "witness_evaluation", none⟩) :=
    foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ 5 (fold30 r 5) shape stepped
  rw [folded] at runs
  have rounds := (lateChecked30_of member).2.2.2.2.2.2.2.1
  rw [l5, ← at6] at rounds
  have tensorRuns := tensor30_result E erased aligned frame rounds tensored 0
  rw [pathAt30_tensor E member layout scripted (ℓ := 5) (by decide) fused,
    show last30 r 5 = fusedIndex pub.layout 6 by rw [l5, at6]] at shows
  obtain ⟨-, -, -, -, ⟨start, -⟩, -⟩ := numbers30 _ shared
  have game := Tier.game_of_shows _ shows start (Game.runs_bind runs tensorRuns)
  obtain ⟨-, -, -, -, -, -, -, traced, -⟩ := accepts
  obtain ⟨-, -, -, -, -, start₅, start₆, -⟩ := starts30_of _ shared
  obtain ⟨blk, pos, pck, openPayload, split, length, wide, claimed'⟩ :=
    traced.claim_of_game start₆ (congrArg (· + 1) start₅) game
  obtain ⟨pckE, posE, blkE⟩ :=
    tracePoints_split Key30.level₆.shape Key30.quarters.2.2.1 _ split length wide
  have claimed'' : (point.wire 492).data.claim₆ = Extract.TraceClaim.ofPoint Key30.quarters.2.2.1
      ((point.wire 399).data.commit₆) openPayload blk pos pck _ _ := claimed'
  have openEq : openPayload = (noteOf).claim₆.openPayload := by
    rw [claimed''] at opened
    exact opened
  rw [claimed'', committed, openEq, ← pckE, ← posE, ← blkE]
  rfl

/-- On a transcript that `Key30.Tower.accepts` accepts and that shows the fold challenges
`challengeTrace` and the path `pathAt30` of level 6 on its last state, the statement of the
terminal at the wire message 586 is the statement of `note30`, when the claim of level 6 of the
wire message 492 is the claim of level 6 of the replay, the run has no stop up to and with the
`tensor.end` of its claim (1869), and the state of the terminal at the wire message 493 is the
state of `note30`: the checks of level 6 with the tensor reduction run on this path to the
recorded tensor point, factor and final claim of the code, and the link `Terminal.Linked` puts
them in the statement (Akita Section 8.2). The statement of the terminal of the model has the
matrix `L.matrix` in place of the matrix of the wire message, so the link does not fix that
matrix: `matrixed` asks it. `expanded`: the setup prefix of level 6 exists. -/
theorem reads30_terminal
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 6).setupCount).isSome)
    (claimed : (point.wire 492).data.claim₆ =
      traceClaimIn (fused30 pub proof messages 6) 5 Key30.level₆ Key30.quarters.2.2.1)
    (tensored : ranThrough 1869) (accepts : o.accepts shared Extract.Page.read point)
    (shows : Tier.Shows (sixth) (challengeTrace pub proof messages 6 Key30.level₆) (pathEnd 6) 0
      point)
    (stated : (point.wire 493).data.state = (noteOf).state)
    (matrixed : (point.wire 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub)) :
    (point.wire 586).data.statement = (noteOf).statement := by
  subst tower
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, -, at5, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at5 at6
  obtain ⟨-, -, -, -, -, -, l6⟩ := last30_values member
  have size : pub.ops.size - 1 = 1877 := by rw [size_skeleton erased, skeleton30_length member]
  have fused : ranThrough (fusedIndex pub.layout 6) := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 6 + 1) _ tensored
    rwa [List.take_take, Nat.min_eq_left (by rw [at6]; omega)] at cut
  have before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub proof messages _ (fusedIndex pub.layout 6) _ fused
    rwa [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at cut
  have tensorBefore : TensorFrame pub.ops 5 Key30.level₅.tail (fusedIndex pub.layout 5) 1566
      (fusedIndex pub.layout 6) := by
    rw [at5, at6]
    exact frames.tensor₆
  have frame : TensorFrame pub.ops 6 Key30.level₆.tail (fusedIndex pub.layout 6) 1869
      (pub.ops.size - 1) := by
    rw [at6, size]
    exact frames.tensorL
  have levels := levels30_of member layout scripted
  have game₆ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6)) 6
      (fold30 r 6) = true := (levels 6).game
  have found : pub.setupFor (fold30 r 6).setupCount = some (setup30 r pub 6) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  obtain ⟨ranT, steppedT⟩ := before_step pub proof messages tensorBefore.at_
    (by rw [at6]; decide) before
  have link := (key30_traceLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
    tensorBefore.rounds ranT steppedT tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 6) (by decide) (setup30 r pub 6)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_traceSq_before (E := E) member pub proof aligned
    (listed := List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 6) game₆
    before rfl found (challengeTrace pub proof messages 6 Key30.level₆) (fun _ => rfl) 0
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
    rw [claimed]
    exact link
  rw [before', trace_cast vars batched
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).1
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).2.1,
    (fold30_limits member).2] at runs
  have at_ : pub.ops[fusedIndex pub.layout 6]? =
      some (.check ⟨6, "fused.end", none⟩ (.fused 6 (fold30 r 6))) := (levels 6).at_
  have stepped : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6) ++
      [(.check ⟨6, "fused.end", none⟩ (.fused 6 (fold30 r 6)), fusedIndex pub.layout 6)])
      (channelStart pub)).1 = .ok () := by
    rw [← take_succ_zipIdx pub.ops at_]
    exact fused
  obtain ⟨i, a, e, shape⟩ := (levels 6).shape
  have folded : foldRunIn pub (fused30 pub proof messages 6) 6 (fold30 r 6) =
      some ((recordedIn (fused30 pub proof messages 6) ⟨6, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages 6) ⟨6, "witness_evaluation", none⟩) :=
    foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ _ _ 6 (fold30 r 6) shape stepped
  rw [folded] at runs
  have rounds := (lateChecked30_of member).2.2.2.2.2.2.2.2
  rw [l6, ← size] at rounds
  have tensorRuns := tensor30_result E erased aligned frame rounds tensored 0
  rw [pathAt30_tensor E member layout scripted (ℓ := 6) (by decide) fused,
    show last30 r 6 = pub.ops.size - 1 by rw [l6, size]] at shows
  obtain ⟨-, -, -, -, -, ⟨start, -⟩⟩ := numbers30 _ shared
  have game := Tier.game_of_shows _ shows start (Game.runs_bind runs tensorRuns)
  obtain ⟨-, -, -, -, -, -, -, -, linked, -⟩ := accepts
  obtain ⟨-, -, -, -, -, -, start₆, -⟩ := starts30_of _ shared
  obtain ⟨blk, pos, pck, split, length, wide, stated'⟩ :=
    linked.statement_of_game (congrArg (· + 1) start₆) game
  obtain ⟨pckE, posE, blkE⟩ :=
    tracePoints_split Key30.terminal Key30.quarters.2.2.2 _ split length wide
  have stated'' : { ((point.take 586).wire 586).data.statement with
      matrix := matrixOf Key30.terminal (full30 pub) } = Extract.TerminalStatement.ofPoint
      Key30.quarters.2.2.2 (matrixOf Key30.terminal (full30 pub)) ((point.wire 493).data.state)
      blk pos pck _ _ := stated'
  rw [Prefix.wire_take le_rfl] at stated''
  have whole : (point.wire 586).data.statement =
      { (point.wire 586).data.statement with matrix := matrixOf Key30.terminal (full30 pub) } := by
    rw [← matrixed]
  rw [whole, stated'', stated, ← pckE, ← posE, ← blkE]
  rfl

end Levels

end NightstreamFPrime.Spec.Compression.Akita.Replay
