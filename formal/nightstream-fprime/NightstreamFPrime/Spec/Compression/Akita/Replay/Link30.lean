import NightstreamFPrime.Spec.Compression.Akita.Replay.Level30
import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkPack
import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkTerminal

/-! The links between the levels 1 to 6 and the terminal of a row of `key30.aks` on the replay
side (Akita revision `d50f700`; the folds of `layout30`; `Key30.Tower.links` of
`Key30Opening.lean`, `offLinks` of `Extract/OffTower.lean`).

The code has no tensor reduction before the folds of the levels 2 and 3: these levels absorb the
recorded `(fused.point, witness_evaluation)` of the level before (`Build.prefix_`). The first
tensor reduction is the one of the level 4 on the claim of the level 3. So the levels 1 and 2 have
the games of `Replay/Level30.lean` with no `tensored` form, and the level 3 has it.

- `key30_packSegments`, `key30_segments`: the numbers of `packLink_before` for the receivers 2
  and 3, and of `traceLink_before` for the receivers 4 to 6 and the terminal.
- `key30_packLink_before`, `verifyProof_key30_packLink`: `Tier.Linked` for the pairs `(1, 2)` and
  `(2, 3)`.
- `layout30_receiver`: the folds 4 to 6 of `layout30` have one group and evaluation trace.
- `verifyProof_key30_pack_tensored` (level 3), `verifyProof_key30_trace_tensored` (level 4),
  `verifyProof_key30_traceSq_tensored` (levels 5 and 6): the game of the level with the tensor
  reduction of the next level on its claim.
- `key30_traceLink_before`, `verifyProof_key30_traceLink`: `Tier.TraceLinked` for the pairs
  `(3, 4)`, `(4, 5)` and `(5, 6)`.
- `layout30_terminal`, `verifyProof_key30_terminal`: the terminal of `layout30` with
  `Terminal.Linked` and `Terminal.Passed` for the result of the level 6. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- The receivers with coefficient packing and one group of a row of `key30.aks`, with the count
`μ` of variables of the level before them: `k·h_car`, `d_car` and `M` are powers of two, `μ` has
the coordinates of `r_pack`, `r_tail` and `r_pos`, and `B ≤ 2^{|r_blk|}` (`Key30.points`). -/
theorem key30_packSegments : ∀ r ∈ Key30.rows,
    ∀ x ∈ [(Key30.level₂ r, Key30.vars₁), (Key30.level₃ r, (Key30.level₂ r).vars)],
      x.1.opening.stride = 2 ^ Nat.log 2 x.1.opening.stride ∧
      x.1.opening.carrierDegree = 2 ^ Nat.log 2 x.1.opening.carrierDegree ∧
      x.1.shape.blockLength = 2 ^ Nat.log 2 x.1.shape.blockLength ∧
      Nat.log 2 x.1.opening.stride + Nat.log 2 x.1.opening.carrierDegree +
        Nat.log 2 x.1.shape.blockLength ≤ x.2 ∧
      x.1.shape.blocks ≤ 2 ^ (x.2 - (Nat.log 2 x.1.opening.stride +
        Nat.log 2 x.1.opening.carrierDegree + Nat.log 2 x.1.shape.blockLength)) := by
  decide

/-- The receivers with evaluation trace of a row of `key30.aks` with the rounds `ν = μ − 1` of the
tensor reduction of the level before them: `4·(d/4) = d`, `2·(d/4) = 2^{log_2(d/2)}`, `M` is a
power of two, `ν` has the coordinates of `ρ_pack` and `ρ_pos`, and `B ≤ 2^{|ρ_blk|}` (Akita
Section 4.5, (40) to (42); `Key30.points`). -/
theorem key30_segments : ∀ r ∈ Key30.rows,
    ∀ x ∈ [(Key30.level₄.shape, (Key30.level₃ r).tail), (Key30.level₅.shape, Key30.level₄.tail),
        (Key30.level₆.shape, Key30.level₅.tail), (Key30.terminal, Key30.level₆.tail)],
      4 * (x.1.innerDegree / 4) = x.1.innerDegree ∧
      2 * (x.1.innerDegree / 4) = 2 ^ Nat.log 2 (x.1.innerDegree / 2) ∧
      x.1.blockLength = 2 ^ Nat.log 2 x.1.blockLength ∧
      Nat.log 2 (x.1.innerDegree / 2) + Nat.log 2 x.1.blockLength ≤ x.2 ∧
      x.1.blocks ≤ 2 ^ (x.2 - (Nat.log 2 (x.1.innerDegree / 2) + Nat.log 2 x.1.blockLength)) := by
  decide

/-- The folds 4 to 6 of `layout30 r` (the receivers `L'` after the levels `L`): one group,
evaluation trace with the rounds `L.tail` and the degree of `L'`, and the shapes of `L'`. -/
theorem layout30_receiver {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice level : ℕ}
    {L L' : Common.Level} {F : Fold}
    (pair : (level, L, L') ∈ [(3, Key30.level₃ r, Key30.level₄),
      (4, Key30.level₄, Key30.level₅), (5, Key30.level₅, Key30.level₆)])
    (fold : (layout30 r zMax rice).folds[level + 1]? = some F) :
    F.trace = some (L.tail, L'.shape.innerDegree) ∧ F.groups.length = 1 ∧
      F.fused = .trace ⟨L'.shape, L'.opening, L'.fold⟩ := by
  rw [folds30] at fold
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at pair
  rcases member with rfl | rfl <;>
    rcases pair with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
  all_goals exact ⟨foldAt_field fold Fold.trace rfl, foldAt_field fold (fun F => F.groups.length) rfl,
    foldAt_field fold Fold.fused rfl⟩

/-- The terminal of `layout30`: the shape `Key30.terminal`, the rounds `level₆.tail` of its tensor
reduction, the group of `B_term` fold coordinates of degree 64 with the filtered family
`(31, 11)`, the cap `normTerminal.limit` and the `M·δ·d` coefficients of `z`. -/
theorem layout30_terminal (r : Key30.Row) (zMax rice : ℕ) :
    (layout30 r zMax rice).terminal.shape = Key30.terminal ∧
      (layout30 r zMax rice).terminal.rounds = Key30.level₆.tail ∧
      (layout30 r zMax rice).terminal.group = ⟨Key30.terminal.blocks, 64, 64, 31, 11, true⟩ ∧
      (layout30 r zMax rice).terminal.limit = Key30.normTerminal.limit ∧
      (layout30 r zMax rice).terminal.params.count =
        Key30.terminal.blockLength * Key30.terminal.sourceDigits * Key30.terminal.innerDegree :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

section Proof

variable (pub : Public) (proof : ByteArray) {ops : Array Op}
variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

omit [Fintype E] [DecidableEq E] in
/-- `Tier.Linked` from the level `level` to the level `level + 1` (`L'`) of a row of `key30.aks`
on the replay, for the pairs `(1, 2)` and `(2, 3)`, when the run before `c'` has no stop: the
statement `packStatementFor` of the level `level + 1` is the folding statement of the claim with
the segments `(r_pack, r_tail, r_pos, r_blk)` of the recorded `r_2` of the level `level`, the
value `v_W` of the level `level` and the payload of the words `next_witness` of the level
`level`. No tensor reduction is between the two folds. -/
theorem key30_packLink_before {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    {messages : Array Message} (aligned : ReadsAligned messages ops.zipIdx.toList 0)
    {level c p o c' : ℕ} {L' : Common.Level} {G : Fold}
    (pair : (level, L') ∈ [(1, Key30.level₂ r), (2, Key30.level₃ r)])
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c') (channelStart pub)).1 =
      .ok ())
    (sender : (layout30 r zMax rice).folds[level]? = some G)
    (game : gameShape (ops.zipIdx.toList.take c) level G = true)
    (pointAt : ops[p]? = some (.absorb ⟨level + 1, "point.0", none⟩
      (.recorded [⟨level, "fused.point", none⟩])))
    (openingsAt : ops[o]? = some (.absorb ⟨level + 1, "openings", none⟩
      (.recorded [⟨level, "witness_evaluation", none⟩])))
    (pointBefore : c ≤ p) (openingsBefore : c ≤ o) (pointAfter : p + 1 ≤ c')
    (openingsAfter : o + 1 ≤ c')
    (pointHeld : frees ((ops.zipIdx.toList.take p).drop c) [⟨level, "fused.point", none⟩] [] =
      true)
    (openingsHeld : frees ((ops.zipIdx.toList.take o).drop c)
      [⟨level, "witness_evaluation", none⟩] [] = true)
    (pointFresh : frees (ops.zipIdx.toList.take p) [⟨level + 1, "point.0", none⟩] [] = true)
    (openingsFresh : frees (ops.zipIdx.toList.take o) [⟨level + 1, "openings", none⟩] [] = true)
    (pointKept : frees ((ops.zipIdx.toList.take c').drop (p + 1))
      [⟨level + 1, "point.0", none⟩] [] = true)
    (openingsKept : frees ((ops.zipIdx.toList.take c').drop (o + 1))
      [⟨level + 1, "openings", none⟩] [] = true)
    {F : Fold} (fold : (layout30 r zMax rice).folds[level + 1]? = some F) (setup : Array Fq) :
    let s := stateBefore pub proof messages ops c
    let s' := stateBefore pub proof messages ops c'
    let r2 := (recordedIn s ⟨level, "fused.point", none⟩).toList
    let a := Nat.log 2 L'.opening.stride
    let b := Nat.log 2 L'.opening.carrierDegree
    let m := Nat.log 2 L'.shape.blockLength
    let pack := (r2.take a).map (Ext.into (E := E))
    let tail := ((r2.drop a).take b).map (Ext.into (E := E))
    let position := ((r2.drop (a + b)).take m).map (Ext.into (E := E))
    let block := (r2.drop (a + b + m)).map (Ext.into (E := E))
    pack ++ (tail ++ (position ++ block)) = r2.map Ext.into ∧
      L'.shape.blocks ≤ 2 ^ block.length ∧ L'.shape.blockLength = 2 ^ position.length ∧
      L'.opening.stride = 2 ^ pack.length ∧ L'.opening.carrierDegree = 2 ^ tail.length ∧
      packStatementFor (E := E) L'.opening setup (claimPointIn s' (level + 1) 0)
          (dataIn pub s' (level + 1)) .witness (rowsIn s' (level + 1) F)
          (claimsIn s' (level + 1) F) =
        (⟨payloadOf L'.shape.chain _ _ ((s'.fields.get? ⟨level, "next_witness", none⟩).getD #[]),
          payloadOf L'.opening.chain _ _
            ((s'.fields.get? ⟨level + 1, "opening_payload", none⟩).getD #[]),
          Point.ofSegments L'.opening block position pack tail,
          (firstIn s ⟨level, "witness_evaluation", none⟩).into⟩ :
            Extract.Claim L'.opening E).statement
          (Key.ofSetup (flatOf setup) L'.shape) (OpeningKey.ofSetup (flatOf setup) L'.opening) := by
  simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at pair
  rcases pair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · obtain ⟨-, -, -, -, -, -, -, -, -, -, -, grouped, plain, -⟩ :=
      layout30_pack member (L := Key30.level₂ r) List.mem_cons_self fold
    have vars := (layout30_level1 member sender).2.2.2.2.2.1
    obtain ⟨stride, degree, length, long, blocks⟩ :=
      key30_packSegments r member _ List.mem_cons_self
    exact packLink_before (E := E) pub proof aligned before game pointAt openingsAt pointBefore
      openingsBefore pointAfter openingsAfter pointHeld openingsHeld pointFresh openingsFresh
      pointKept openingsKept plain (by rw [grouped]; rfl) (Key30.level₂ r).opening stride degree
      length (by rw [vars]; exact long) (by rw [vars]; exact blocks) setup
  · obtain ⟨-, -, -, -, -, -, -, -, -, -, -, grouped, plain, -⟩ :=
      layout30_pack member (L := Key30.level₃ r) (List.mem_cons_of_mem _ List.mem_cons_self) fold
    have vars := (layout30_pack member (L := Key30.level₂ r) List.mem_cons_self
      sender).2.2.2.2.2.1
    obtain ⟨stride, degree, length, long, blocks⟩ :=
      key30_packSegments r member _ (List.mem_cons_of_mem _ List.mem_cons_self)
    exact packLink_before (E := E) pub proof aligned before game pointAt openingsAt pointBefore
      openingsBefore pointAfter openingsAfter pointHeld openingsHeld pointFresh openingsFresh
      pointKept openingsKept plain (by rw [grouped]; rfl) (Key30.level₃ r).opening stride degree
      length (by rw [vars]; exact long) (by rw [vars]; exact blocks) setup

omit [Fintype E] [DecidableEq E] in
/-- `Tier.Linked` from the level `level` to the level `level + 1` (`L'`) of a row of `key30.aks`
on the replay, for the pairs `(1, 2)` and `(2, 3)`: when `runProof` accepts, the statement
`packStatementFor` of the level `level + 1` is the folding statement of the claim with the
segments `(r_pack, r_tail, r_pos, r_blk)` of the recorded `r_2` of the level `level`
(`Key30.points`), the value `v_W` of the level `level` and the payload of the words
`next_witness` of the level `level`. -/
theorem verifyProof_key30_packLink {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (scripted : script pub.layout pub.plan = .ok ops)
    (ends : endsFit ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {level c p o c' : ℕ}
    {L' : Common.Level} {G : Fold}
    (pair : (level, L') ∈ [(1, Key30.level₂ r), (2, Key30.level₃ r)])
    (sender : (layout30 r zMax rice).folds[level]? = some G)
    (game : gameShape (ops.zipIdx.toList.take c) level G = true)
    (pointAt : ops[p]? = some (.absorb ⟨level + 1, "point.0", none⟩
      (.recorded [⟨level, "fused.point", none⟩])))
    (openingsAt : ops[o]? = some (.absorb ⟨level + 1, "openings", none⟩
      (.recorded [⟨level, "witness_evaluation", none⟩])))
    (pointBefore : c ≤ p) (openingsBefore : c ≤ o) (pointAfter : p + 1 ≤ c')
    (openingsAfter : o + 1 ≤ c')
    (pointHeld : frees ((ops.zipIdx.toList.take p).drop c) [⟨level, "fused.point", none⟩] [] =
      true)
    (openingsHeld : frees ((ops.zipIdx.toList.take o).drop c)
      [⟨level, "witness_evaluation", none⟩] [] = true)
    (pointFresh : frees (ops.zipIdx.toList.take p) [⟨level + 1, "point.0", none⟩] [] = true)
    (openingsFresh : frees (ops.zipIdx.toList.take o) [⟨level + 1, "openings", none⟩] [] = true)
    (pointKept : frees ((ops.zipIdx.toList.take c').drop (p + 1))
      [⟨level + 1, "point.0", none⟩] [] = true)
    (openingsKept : frees ((ops.zipIdx.toList.take c').drop (o + 1))
      [⟨level + 1, "openings", none⟩] [] = true)
    {F : Fold} (fold : (layout30 r zMax rice).folds[level + 1]? = some F) (setup : Array Fq) :
    let s := stateBefore pub proof messages ops c
    let s' := stateBefore pub proof messages ops c'
    let r2 := (recordedIn s ⟨level, "fused.point", none⟩).toList
    let a := Nat.log 2 L'.opening.stride
    let b := Nat.log 2 L'.opening.carrierDegree
    let m := Nat.log 2 L'.shape.blockLength
    let pack := (r2.take a).map (Ext.into (E := E))
    let tail := ((r2.drop a).take b).map (Ext.into (E := E))
    let position := ((r2.drop (a + b)).take m).map (Ext.into (E := E))
    let block := (r2.drop (a + b + m)).map (Ext.into (E := E))
    pack ++ (tail ++ (position ++ block)) = r2.map Ext.into ∧
      L'.shape.blocks ≤ 2 ^ block.length ∧ L'.shape.blockLength = 2 ^ position.length ∧
      L'.opening.stride = 2 ^ pack.length ∧ L'.opening.carrierDegree = 2 ^ tail.length ∧
      packStatementFor (E := E) L'.opening setup (claimPointIn s' (level + 1) 0)
          (dataIn pub s' (level + 1)) .witness (rowsIn s' (level + 1) F)
          (claimsIn s' (level + 1) F) =
        (⟨payloadOf L'.shape.chain _ _ ((s'.fields.get? ⟨level, "next_witness", none⟩).getD #[]),
          payloadOf L'.opening.chain _ _
            ((s'.fields.get? ⟨level + 1, "opening_payload", none⟩).getD #[]),
          Point.ofSegments L'.opening block position pack tail,
          (firstIn s ⟨level, "witness_evaluation", none⟩).into⟩ :
            Extract.Claim L'.opening E).statement
          (Key.ofSetup (flatOf setup) L'.shape) (OpeningKey.ofSetup (flatOf setup) L'.opening) :=
  key30_packLink_before pub proof member (decode_aligned decoded) pair
    (before_of_replay pub proof messages
      (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 _)
    sender game pointAt openingsAt pointBefore openingsBefore pointAfter openingsAfter pointHeld
    openingsHeld pointFresh openingsFresh pointKept openingsKept fold setup

/-- Level 3 of a row of `key30.aks` with the tensor reduction of the level 4 on its claim
(`Tier.tensored (liftFold …) level₃.tail`, the notation `third` of `Key30Opening.lean`): when
`runProof` accepts, `foldCheck` of `liftedReduction` of the level and then `tensorCheck` run on
the path of the fold on the state before `c` and of the tensor reduction on the state before
`c'` to `(ρ, θ, ṽ)` of the recorded values on the state before `c'`. -/
theorem verifyProof_key30_pack_tensored {r : Key30.Row} (member : r ∈ Key30.rows)
    {zMax rice : ℕ} (scripted : script pub.layout pub.plan = .ok ops)
    (ends : endsFit ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {c : ℕ} {key : Key} {F : Fold}
    (at_ : ops[c]? = some (.check key (.fused 3 F)))
    (fold : (layout30 r zMax rice).folds[3]? = some F) {i a e : ℕ}
    (foldShaped : foldShape (ops.zipIdx.toList.take c) 3 F i a e = true)
    (game : gameShape (ops.zipIdx.toList.take c) 3 F = true)
    (drawShape : drawnShape (ops.zipIdx.toList.take c) 3 F.groups = true)
    {setup : Array Fq} (expanded : pub.setupFor F.setupCount = some setup)
    (β : Module.Basis (Fin (Key30.level₃ r).opening.planes) Zq E)
    (basis : ∀ t, β t = (extBasis.getD t Ext.zero).into)
    (challenge : Fin (Key30.level₃ r).shape.blocks → Rq (Key30.level₃ r).opening.carrierDegree)
    (challenged : ∀ i, challenge i = Poly.toRq _
      (((drawnIn (stateBefore pub proof messages ops c) 3 0).map fun c =>
        Poly.ofSparse (Key30.level₃ r).opening.carrierDegree (c.map fun x =>
          (x.1 / ((Key30.level₃ r).shape.innerDegree / (Key30.level₃ r).opening.carrierDegree),
            x.2))).getD i (Poly.zero (Key30.level₃ r).opening.carrierDegree)))
    {t c' : ℕ} {key' : Key}
    (tensorAt : ops[t]? = some (.check key' (.tensor 4 (Key30.level₃ r).tail
      ⟨3, "fused.point", none⟩ ⟨3, "witness_evaluation", none⟩)))
    (rounds : roundsAt (ops.zipIdx.toList.take t) ⟨4, "tensor.sumcheck", none⟩
      (Key30.level₃ r).tail 2 = true)
    (before : c ≤ t) (after : t ≤ c')
    (held : frees ((ops.zipIdx.toList.take t).drop c)
      [⟨3, "fused.point", none⟩, ⟨3, "witness_evaluation", none⟩] [] = true)
    (kept : frees ((ops.zipIdx.toList.take c').drop t) (tensorKeys 3)
      [⟨4, "tensor.sumcheck", none⟩] = true)
    (w : Table) :
    ∃ (fits : (Key30.level₃ r).opening.cells (Key30.level₃ r).fold ≤ 2 ^ F.vars)
      (room : (Key30.level₃ r).opening.quotientRoom (Key30.level₃ r).fold Key30.quotientDigits ≤
        2 ^ F.vars)
      (rowsFit : (Key30.level₃ r).opening.rowCount + 1 ≤ 2 ^ F.batch),
      let s := stateBefore pub proof messages ops c
      let s' := stateBefore pub proof messages ops c'
      let r2 := (recordedIn s' ⟨3, "fused.point", none⟩).toList
      let ρ := (recordedIn s' ⟨4, "tensor.sumcheck.point", none⟩).toList
      let η := firstIn s' ⟨4, "tensor.eta", none⟩
      let final := firstIn s' ⟨4, "tensor.final_claims", none⟩
      ρ.length = (Key30.level₃ r).tail ∧ r2.tail.length = (Key30.level₃ r).tail ∧
        ((foldCheck (liftedReduction β (packStatementFor (Key30.level₃ r).opening setup
            (claimPointIn s 3 0) (dataIn pub s 3) .witness (rowsIn s 3 F) (claimsIn s 3 F))
            challenge F.vars fits Key30.quotientDigits room F.batch rowsFit)
            (Key30.level₃ r).shape.certifiedBase
            ((Key30.level₃ r).opening.gaps (Key30.level₃ r).fold Key30.quotientDigits).support
            ((Key30.level₃ r).opening.compressed (Key30.level₃ r).fold) w).bind fun
          | none => .pure none
          | some (r2, v) => tensorCheck (Key30.level₃ r).tail w r2 v).Runs
          (foldPathIn E pub s 3 F setup F.vars F.batch ++
            tensoredPath E (Key30.level₃ r).tail
              (some (r2, firstIn s' ⟨3, "witness_evaluation", none⟩))
              ((recordedIn s' ⟨4, "tensor.partials", none⟩).getD 0 Ext.zero)
              ((recordedIn s' ⟨4, "tensor.partials", none⟩).getD 1 Ext.zero) η
              (roundsIn s' ⟨4, "tensor.sumcheck", none⟩) final)
          (some (ρ.map Ext.into,
            mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into), final.into)) := by
  obtain ⟨fits, room, rowsFit, runs⟩ := verifyProof_key30_pack member pub proof scripted ends
    terminalSetup accepted decoded (L := Key30.level₃ r)
    (List.mem_cons_of_mem _ List.mem_cons_self) at_ fold foldShaped game drawShape rfl expanded β
    basis challenge challenged w
  exact ⟨fits, room, rowsFit, verifyProof_tensored pub proof scripted ends terminalSetup accepted
    decoded tensorAt rounds before after held kept w runs⟩

/-- Level 4 of a row of `key30.aks` with the tensor reduction of the level 5 on its claim
(`Tier.tensored (committedTrace …) level₄.tail`, the notation `fourth`): when `runProof`
accepts, `foldCheck` of `traceReduction` of the level and then `tensorCheck` run to `(ρ, θ, ṽ)` of
the recorded values on the state before `c'`. -/
theorem verifyProof_key30_trace_tensored {r : Key30.Row} (member : r ∈ Key30.rows)
    {zMax rice : ℕ} (scripted : script pub.layout pub.plan = .ok ops)
    (ends : endsFit ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {c : ℕ} {key : Key} {F : Fold}
    (at_ : ops[c]? = some (.check key (.fused 4 F)))
    (fold : (layout30 r zMax rice).folds[4]? = some F) {i a e : ℕ}
    (foldShaped : foldShape (ops.zipIdx.toList.take c) 4 F i a e = true)
    (game : gameShape (ops.zipIdx.toList.take c) 4 F = true)
    {setup : Array Fq} (expanded : pub.setupFor F.setupCount = some setup)
    (challenge : Fin Key30.level₄.shape.blocks → Rq Key30.level₄.shape.innerDegree)
    (challenged : ∀ i, challenge i = Poly.toRq Key30.level₄.shape.innerDegree
      (((drawnIn (stateBefore pub proof messages ops c) 4 0).map
        (Poly.ofSparse Key30.level₄.shape.innerDegree)).getD i
          (Poly.zero Key30.level₄.shape.innerDegree)))
    {t c' : ℕ} {key' : Key}
    (tensorAt : ops[t]? = some (.check key' (.tensor 5 Key30.level₄.tail
      ⟨4, "fused.point", none⟩ ⟨4, "witness_evaluation", none⟩)))
    (rounds : roundsAt (ops.zipIdx.toList.take t) ⟨5, "tensor.sumcheck", none⟩
      Key30.level₄.tail 2 = true)
    (before : c ≤ t) (after : t ≤ c')
    (held : frees ((ops.zipIdx.toList.take t).drop c)
      [⟨4, "fused.point", none⟩, ⟨4, "witness_evaluation", none⟩] [] = true)
    (kept : frees ((ops.zipIdx.toList.take c').drop t) (tensorKeys 4)
      [⟨5, "tensor.sumcheck", none⟩] = true)
    (w : Table) :
    ∃ (quarter : 4 * (Key30.level₄.shape.innerDegree / 4) = Key30.level₄.shape.innerDegree)
      (fits : Key30.level₄.opening.cells Key30.level₄.fold ≤ 2 ^ F.vars)
      (rowsFit : Key30.level₄.opening.traceRowCount + 1 ≤ 2 ^ F.batch),
      let s := stateBefore pub proof messages ops c
      let s' := stateBefore pub proof messages ops c'
      let r2 := (recordedIn s' ⟨4, "fused.point", none⟩).toList
      let ρ := (recordedIn s' ⟨5, "tensor.sumcheck.point", none⟩).toList
      let η := firstIn s' ⟨5, "tensor.eta", none⟩
      let final := firstIn s' ⟨5, "tensor.final_claims", none⟩
      ρ.length = Key30.level₄.tail ∧ r2.tail.length = Key30.level₄.tail ∧
        ((foldCheck (traceReduction (traceStatementFor (E := E) Key30.level₄.opening quarter setup
            (traceValuesIn s 4 F) (dataIn pub s 4) .witness (rowsIn s 4 F) (claimsIn s 4 F))
            challenge F.vars fits F.batch rowsFit) Key30.level₄.shape.certifiedBase
            (Key30.level₄.opening.binarySupport Key30.level₄.fold)
            (Key30.level₄.opening.compressed Key30.level₄.fold) w).bind fun
          | none => .pure none
          | some (r2, v) => tensorCheck Key30.level₄.tail w r2 v).Runs
          (foldPathIn E pub s 4 F setup F.vars F.batch ++
            tensoredPath E Key30.level₄.tail (some (r2, firstIn s' ⟨4, "witness_evaluation", none⟩))
              ((recordedIn s' ⟨5, "tensor.partials", none⟩).getD 0 Ext.zero)
              ((recordedIn s' ⟨5, "tensor.partials", none⟩).getD 1 Ext.zero) η
              (roundsIn s' ⟨5, "tensor.sumcheck", none⟩) final)
          (some (ρ.map Ext.into,
            mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into), final.into)) := by
  obtain ⟨quarter, fits, rowsFit, runs⟩ := verifyProof_key30_trace (E := E) member pub proof scripted ends
    terminalSetup accepted decoded at_ fold foldShaped game rfl expanded challenge challenged w
  exact ⟨quarter, fits, rowsFit, verifyProof_tensored pub proof scripted ends terminalSetup
    accepted decoded tensorAt rounds before after held kept w runs⟩

/-- The levels 5 and 6 of a row of `key30.aks` (the Euclidean route) with the tensor reduction of
the next level on their claim (`Tier.tensored (committedTraceSq …) L.tail`, the notations `fifth`
and `sixth`; the tensor reduction of the level 6 is the one of the terminal): when `runProof`
accepts, `foldCheckSq` of `traceReduction` of the level and then `tensorCheck` run to `(ρ, θ, ṽ)`
of the recorded values on the state before `c'`. -/
theorem verifyProof_key30_traceSq_tensored {r : Key30.Row} (member : r ∈ Key30.rows)
    {zMax rice : ℕ} (scripted : script pub.layout pub.plan = .ok ops)
    (ends : endsFit ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {level : ℕ} {L : Common.Level}
    (sender : (level, L) ∈ [(5, Key30.level₅), (6, Key30.level₆)])
    {c : ℕ} {key : Key} {F : Fold} (at_ : ops[c]? = some (.check key (.fused level F)))
    (fold : (layout30 r zMax rice).folds[level]? = some F) {i a e : ℕ}
    (foldShaped : foldShape (ops.zipIdx.toList.take c) level F i a e = true)
    (game : gameShape (ops.zipIdx.toList.take c) level F = true)
    {setup : Array Fq} (expanded : pub.setupFor F.setupCount = some setup)
    (challenge : Fin L.shape.blocks → Rq L.shape.innerDegree)
    (challenged : ∀ i, challenge i = Poly.toRq L.shape.innerDegree
      (((drawnIn (stateBefore pub proof messages ops c) level 0).map
        (Poly.ofSparse L.shape.innerDegree)).getD i (Poly.zero L.shape.innerDegree)))
    {t c' : ℕ} {key' : Key}
    (tensorAt : ops[t]? = some (.check key' (.tensor (level + 1) L.tail
      ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩)))
    (rounds : roundsAt (ops.zipIdx.toList.take t) ⟨level + 1, "tensor.sumcheck", none⟩ L.tail 2 =
      true)
    (before : c ≤ t) (after : t ≤ c')
    (held : frees ((ops.zipIdx.toList.take t).drop c)
      [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] [] = true)
    (kept : frees ((ops.zipIdx.toList.take c').drop t) (tensorKeys level)
      [⟨level + 1, "tensor.sumcheck", none⟩] = true)
    (w : Table) :
    ∃ (quarter : 4 * (L.shape.innerDegree / 4) = L.shape.innerDegree)
      (fits : L.opening.cells L.fold ≤ 2 ^ F.vars)
      (rowsFit : L.opening.traceRowCount + 1 ≤ 2 ^ F.batch),
      let s := stateBefore pub proof messages ops c
      let s' := stateBefore pub proof messages ops c'
      let r2 := (recordedIn s' ⟨level, "fused.point", none⟩).toList
      let ρ := (recordedIn s' ⟨level + 1, "tensor.sumcheck.point", none⟩).toList
      let η := firstIn s' ⟨level + 1, "tensor.eta", none⟩
      let final := firstIn s' ⟨level + 1, "tensor.final_claims", none⟩
      ρ.length = L.tail ∧ r2.tail.length = L.tail ∧
        ((foldCheckSq (traceReduction (traceStatementFor (E := E) L.opening quarter setup
            (traceValuesIn s level F) (dataIn pub s level) .witness (rowsIn s level F)
            (claimsIn s level F)) challenge F.vars fits F.batch rowsFit) L.shape.certifiedBase
            (L.opening.binarySupport L.fold) (L.opening.compressed L.fold) F.limit
            (L.shape.normKernel L.fold) w).bind fun
          | none => .pure none
          | some (r2, v) => tensorCheck L.tail w r2 v).Runs
          (foldPathIn E pub s level F setup F.vars F.batch ++
            tensoredPath E L.tail (some (r2, firstIn s' ⟨level, "witness_evaluation", none⟩))
              ((recordedIn s' ⟨level + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
              ((recordedIn s' ⟨level + 1, "tensor.partials", none⟩).getD 1 Ext.zero) η
              (roundsIn s' ⟨level + 1, "tensor.sumcheck", none⟩) final)
          (some (ρ.map Ext.into,
            mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into), final.into)) := by
  obtain ⟨quarter, fits, rowsFit, runs⟩ := verifyProof_key30_traceSq (E := E) member pub proof scripted
    ends terminalSetup accepted decoded sender at_ fold foldShaped game rfl expanded challenge
    challenged w
  exact ⟨quarter, fits, rowsFit, verifyProof_tensored pub proof scripted ends terminalSetup
    accepted decoded tensorAt rounds before after held kept w runs⟩

/-- `Tier.TraceLinked` from the level `level` (`L`) to the level `level + 1` (`L'`) of a row of
`key30.aks` on the replay (Akita Figure 4, steps 0, 3 and 5), for the pairs `(3, 4)`, `(4, 5)` and
`(5, 6)`, when the run before the `tensor.end` at `t` and the step of `t` have no stop: on the
state before `c'` the statement `traceStatementFor` of the level `level + 1` is the folding
statement of `TraceClaim.ofPoint` for the segments `ρ = ρ_pack ++ (ρ_pos ++ ρ_blk)` of the tensor
point, the factor `θ`, the final claim `ṽ` and the payload of the words `next_witness` of the
level `level`. -/
theorem key30_traceLink_before {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    {messages : Array Message} (aligned : ReadsAligned messages ops.zipIdx.toList 0)
    {level t c' : ℕ} {key : Key} {L L' : Common.Level}
    (pair : (level, L, L') ∈ [(3, Key30.level₃ r, Key30.level₄),
      (4, Key30.level₄, Key30.level₅), (5, Key30.level₅, Key30.level₆)])
    (shape : roundsAt (ops.zipIdx.toList.take t) ⟨level + 1, "tensor.sumcheck", none⟩ L.tail 2 =
      true)
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take t) (channelStart pub)).1 =
      .ok ())
    (stepped : (((step pub proof messages t (.check key (.tensor (level + 1) L.tail
      ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩))).run).run
        (stateBefore pub proof messages ops t)).1 = .ok ())
    (after : t ≤ c')
    (kept : frees ((ops.zipIdx.toList.take c').drop t) (tensorKeys level)
      [⟨level + 1, "tensor.sumcheck", none⟩] = true)
    {F : Fold} (fold : (layout30 r zMax rice).folds[level + 1]? = some F)
    (quarter : 4 * (L'.shape.innerDegree / 4) = L'.shape.innerDegree) (setup : Array Fq) :
    let s := stateBefore pub proof messages ops c'
    let r2 := (recordedIn s ⟨level, "fused.point", none⟩).toList
    let ρ := (recordedIn s ⟨level + 1, "tensor.sumcheck.point", none⟩).toList
    let η := firstIn s ⟨level + 1, "tensor.eta", none⟩
    let pack := (packPoint L'.shape ρ).map (Ext.into (E := E))
    let position := (positionPoint L'.shape ρ).map (Ext.into (E := E))
    let block := (blockPoint L'.shape ρ).map (Ext.into (E := E))
    pack ++ (position ++ block) = ρ.map Ext.into ∧ L'.shape.blocks ≤ 2 ^ block.length ∧
      L'.shape.blockLength = 2 ^ position.length ∧
      2 * (L'.shape.innerDegree / 4) = 2 ^ pack.length ∧
      traceStatementFor (E := E) L'.opening quarter setup (traceValuesIn s (level + 1) F)
          (dataIn pub s (level + 1)) .witness (rowsIn s (level + 1) F)
          (claimsIn s (level + 1) F) =
        (Extract.TraceClaim.ofPoint quarter
          (payloadOf L'.shape.chain _ _ ((s.fields.get? ⟨level, "next_witness", none⟩).getD #[]))
          (payloadOf L'.opening.chain _ _
            ((s.fields.get? ⟨level + 1, "opening_payload", none⟩).getD #[]))
          block position pack (mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into))
          (firstIn s ⟨level + 1, "tensor.final_claims", none⟩).into).statement
          (Key.ofSetup (flatOf setup) L'.shape) (OpeningKey.ofSetup (flatOf setup) L'.opening) := by
  obtain ⟨traced, single, -⟩ := layout30_receiver member pair fold
  have numbers : 2 * (L'.shape.innerDegree / 4) = 2 ^ Nat.log 2 (L'.shape.innerDegree / 2) ∧
      L'.shape.blockLength = 2 ^ Nat.log 2 L'.shape.blockLength ∧
      Nat.log 2 (L'.shape.innerDegree / 2) + Nat.log 2 L'.shape.blockLength ≤ L.tail ∧
      L'.shape.blocks ≤
        2 ^ (L.tail - (Nat.log 2 (L'.shape.innerDegree / 2) + Nat.log 2 L'.shape.blockLength)) := by
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at pair
    rcases pair with ⟨-, rfl, rfl⟩ | ⟨-, rfl, rfl⟩ | ⟨-, rfl, rfl⟩
    · exact (key30_segments r member _ List.mem_cons_self).2
    · exact (key30_segments r member _ (List.mem_cons_of_mem _ List.mem_cons_self)).2
    · exact (key30_segments r member _
        (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).2
  obtain ⟨width, length, long, blocks⟩ := numbers
  exact traceLink_before pub proof aligned shape before stepped after kept (by rw [traced]; rfl)
    single L'.opening quarter width length long blocks setup

/-- `Tier.TraceLinked` from the level `level` (`L`) to the level `level + 1` (`L'`) of a row of
`key30.aks` on the replay (Akita Figure 4, steps 0, 3 and 5), for the pairs `(3, 4)`, `(4, 5)` and
`(5, 6)`: when `runProof` accepts, the tensor reduction of the level `level + 1` at `t` has the
rounds `L.tail`, and the fold of the level `level + 1` is the fold of `layout30`, on the state
before `c'` the statement `traceStatementFor` of the level `level + 1` is the folding statement of
`TraceClaim.ofPoint` for the segments of the tensor point, the factor `θ`, the final claim `ṽ` and
the payload of the words `next_witness` of the level `level`. -/
theorem verifyProof_key30_traceLink {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (scripted : script pub.layout pub.plan = .ok ops)
    (ends : endsFit ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {level t c' : ℕ} {key : Key}
    {L L' : Common.Level}
    (pair : (level, L, L') ∈ [(3, Key30.level₃ r, Key30.level₄),
      (4, Key30.level₄, Key30.level₅), (5, Key30.level₅, Key30.level₆)])
    (at_ : ops[t]? = some (.check key (.tensor (level + 1) L.tail ⟨level, "fused.point", none⟩
      ⟨level, "witness_evaluation", none⟩)))
    (shape : roundsAt (ops.zipIdx.toList.take t) ⟨level + 1, "tensor.sumcheck", none⟩ L.tail 2 =
      true)
    (after : t ≤ c')
    (kept : frees ((ops.zipIdx.toList.take c').drop t) (tensorKeys level)
      [⟨level + 1, "tensor.sumcheck", none⟩] = true)
    {F : Fold} (fold : (layout30 r zMax rice).folds[level + 1]? = some F)
    (quarter : 4 * (L'.shape.innerDegree / 4) = L'.shape.innerDegree) (setup : Array Fq) :
    let s := stateBefore pub proof messages ops c'
    let r2 := (recordedIn s ⟨level, "fused.point", none⟩).toList
    let ρ := (recordedIn s ⟨level + 1, "tensor.sumcheck.point", none⟩).toList
    let η := firstIn s ⟨level + 1, "tensor.eta", none⟩
    let pack := (packPoint L'.shape ρ).map (Ext.into (E := E))
    let position := (positionPoint L'.shape ρ).map (Ext.into (E := E))
    let block := (blockPoint L'.shape ρ).map (Ext.into (E := E))
    pack ++ (position ++ block) = ρ.map Ext.into ∧ L'.shape.blocks ≤ 2 ^ block.length ∧
      L'.shape.blockLength = 2 ^ position.length ∧
      2 * (L'.shape.innerDegree / 4) = 2 ^ pack.length ∧
      traceStatementFor (E := E) L'.opening quarter setup (traceValuesIn s (level + 1) F)
          (dataIn pub s (level + 1)) .witness (rowsIn s (level + 1) F)
          (claimsIn s (level + 1) F) =
        (Extract.TraceClaim.ofPoint quarter
          (payloadOf L'.shape.chain _ _ ((s.fields.get? ⟨level, "next_witness", none⟩).getD #[]))
          (payloadOf L'.opening.chain _ _
            ((s.fields.get? ⟨level + 1, "opening_payload", none⟩).getD #[]))
          block position pack (mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into))
          (firstIn s ⟨level + 1, "tensor.final_claims", none⟩).into).statement
          (Key.ofSetup (flatOf setup) L'.shape) (OpeningKey.ofSetup (flatOf setup) L'.opening) := by
  obtain ⟨before, stepped⟩ := replay_step_ok pub proof messages
    (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 at_
  exact key30_traceLink_before pub proof member (decode_aligned decoded) pair shape before stepped
    after kept fold quarter setup

/-- The terminal of a row of `key30.aks` on the replay (Akita Section 8.2, (127) to (131);
`Terminal.Linked` and `Terminal.Passed`): when `runProof` accepts with the layout `layout30 r`,
the tensor reduction of the level 7 on the claim of the level 6 at `t` and the terminal at `c'`,
for fold challenges that the sampler drew for the terminal group and a payload of `z` that
decodes: `z` has the bound `Route.Short` of the Euclidean route of the terminal
(`‖z‖_2² ≤ S_max,term`), the fold challenges are valid, the segments of the tensor point have the
lengths of `Terminal.Linked`, and the checks (128) to (130) hold for `TerminalStatement.ofPoint`
of `A_term = matrixOf` of the setup, the state of the messages with a last block `tLast` of the
digest of the proof, and the result `(ρ, θ, ṽ)` of the level 6 with its tensor reduction. -/
theorem verifyProof_key30_terminal {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (scripted : script pub.layout pub.plan = .ok ops)
    (ends : endsFit ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest))
    (layout : pub.layout = layout30 r zMax rice) {t c' : ℕ} {key : Key}
    (tensorAt : ops[t]? = some (.check key (.tensor 7 Key30.level₆.tail ⟨6, "fused.point", none⟩
      ⟨6, "witness_evaluation", none⟩)))
    (rounds : roundsAt (ops.zipIdx.toList.take t) ⟨7, "tensor.sumcheck", none⟩ Key30.level₆.tail
      2 = true)
    (after : t ≤ c')
    (kept : frees ((ops.zipIdx.toList.take c').drop t) (tensorKeys 6)
      [⟨7, "tensor.sumcheck", none⟩] = true)
    (terminalAt : ops[c']? = some (.terminal 7)) {bytes : ByteArray}
    (drawn : foldChallenges (layout30 r zMax rice).terminal.group bytes =
      some (drawnIn (stateBefore pub proof messages ops c') 7 0))
    {z : Array ℤ}
    (payload : Golomb.decode (layout30 r zMax rice).terminal.params
      (terminalMessagesIn (stateBefore pub proof messages ops c') 7).payload = some z)
    (quarter : 4 * (Key30.terminal.innerDegree / 4) = Key30.terminal.innerDegree) (bound : ℕ) :
    let s := stateBefore pub proof messages ops c'
    let r2 := (recordedIn s ⟨6, "fused.point", none⟩).toList
    let ρ := (recordedIn s ⟨7, "tensor.sumcheck.point", none⟩).toList
    let η := firstIn s ⟨7, "tensor.eta", none⟩
    let pack := (packPoint Key30.terminal ρ).map (Ext.into (E := E))
    let position := (positionPoint Key30.terminal ρ).map (Ext.into (E := E))
    let block := (blockPoint Key30.terminal ρ).map (Ext.into (E := E))
    (Extract.Route.euclidean Key30.normTerminal.operator Key30.normTerminal.limit).Short bound
        (zSource Key30.terminal z) ∧
      ((terminalChallengesIn s 7).fold.length = Key30.terminal.blocks ∧
        (terminalChallengesIn s 7).fold.all (sparseValid Key30.terminal.innerDegree) = true) ∧
      pack ++ (position ++ block) = ρ.map Ext.into ∧ Key30.terminal.blocks ≤ 2 ^ block.length ∧
      Key30.terminal.blockLength = 2 ^ position.length ∧
      2 * (Key30.terminal.innerDegree / 4) = 2 ^ pack.length ∧
      ∃ (eLast : Rq Key30.terminal.innerDegree) (tLast : ℕ → Rq Key30.terminal.innerDegree),
        ringDigest pub.digest eLast = (terminalMessagesIn s 7).eDigest ∧
        rowsDigestOf Key30.terminal pub.digest tLast = (terminalMessagesIn s 7).tDigest ∧
        (Extract.TerminalStatement.ofPoint quarter (matrixOf Key30.terminal full)
          (stateOf Key30.terminal (terminalMessagesIn s 7) tLast) block position pack
          (mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into))
          (firstIn s ⟨7, "tensor.final_claims", none⟩).into).Accepts
          (partialsOf Key30.terminal (terminalMessagesIn s 7) eLast)
          (challengesOf Key30.terminal (terminalChallengesIn s 7)) (zSource Key30.terminal z) := by
  cases pub with
  | mk layout' plan session descriptor groups slot setupRows seed setup =>
  subst layout
  obtain ⟨-, width, length, long, blocks⟩ := key30_segments r member _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self)))
  obtain ⟨small, challenges, eLast, tLast, eDigest, tDigest, accepts⟩ :=
    verifyProof_terminal_accepts (E := E) _ proof scripted ends terminalSetup accepted decoded
      terminalAt rfl 5 (by show 2 ^ (5 + 1) = Key30.terminal.innerDegree; decide) quarter
      (natCast_ne_zero_of_lt (by show 0 < 2 * (Key30.terminal.innerDegree / 4); decide)
        (by show 2 * (Key30.terminal.innerDegree / 4) < fieldModulus; decide))
      (by show 1 ≤ Key30.terminal.blocks; decide) rfl (by show 0 < 31; decide) rfl drawn payload
  obtain ⟨segments, blocked, positioned, packed, linked⟩ := verifyProof_terminalLink (E := E)
    (S := Key30.terminal) _ proof scripted ends terminalSetup accepted decoded tensorAt rounds after
    kept quarter width length long blocks full tLast
  have short : vecNormSq (zSource Key30.terminal z) ≤ Key30.normTerminal.limit := by
    rw [← responseOf_decoded Key30.terminal payload]
    exact (decoded_normSq Key30.terminal payload rfl _).mp small
  refine ⟨short, challenges, segments, blocked, positioned, packed, eLast, tLast, eDigest, tDigest,
    ?_⟩
  rw [← linked]
  exact accepts

end Proof

end NightstreamFPrime.Spec.Compression.Akita.Replay
