import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeKey30

/-! The games of the levels 1 to 6 of a row of `key30.aks` on the replay (Akita revision
`d50f700`; the folds of `layout30`, `Key30.level₁` to `Key30.level₆`; `Key30.Tower.links` of
`Key30Opening.lean`).

- `foldAt_field`: a field of the fold at a place of a list of folds is the value that the list
  computes there. `natCast_ne_zero_of_lt`: a natural number below the modulus and not zero is not
  zero in `Zq`.
- `PackGroup.fits_of_logs`: `PackGroup.Fits` from equations that the kernel decides.
- `key30Source₁`: the source of the commitment rows of each group of level 1: the setup prefix
  for the group 0 and the next witness of the root for the group 1.
- `layout30_level1`, `layout30_pack`, `layout30_trace`: the fields of the folds 1 to 6 of
  `layout30 r` that the game theorems read. Level 1 is a fold with 2 opening groups, the levels
  2 and 3 are packing levels with one group, the level 4 has evaluation trace on the coefficient
  route, and the levels 5 and 6 have evaluation trace on the Euclidean route.
- `key30_level1_before`, `key30_pack_before`, `key30_trace_before`, `key30_traceSq_before`: after
  a run without a stop before the `fused.end` of the level, the game of the specification level
  runs on the path of the code to the result of `foldRunIn` on the state before it.
- `verifyProof_key30_level1`, `verifyProof_key30_pack`, `verifyProof_key30_trace`,
  `verifyProof_key30_traceSq`: when `runProof` accepts, the same games run to acceptance with
  the recorded `(fused.point, witness_evaluation)`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

theorem foldAt_field {l : List Fold} {i : ℕ} {F : Fold} (fold : l[i]? = some F) {α : Type}
    (f : Fold → α) {x : α} (computed : l[i]?.map f = some x) : f F = x := by
  rw [fold] at computed
  exact Option.some.inj computed

theorem natCast_ne_zero_of_lt {n : ℕ} (positive : 0 < n) (small : n < fieldModulus) :
    ((n : ℕ) : Zq) ≠ 0 :=
  fun zero => absurd (Nat.le_of_dvd positive ((ZMod.natCast_eq_zero_iff _ _).mp zero))
    (not_le.mpr small)

/-- `PackGroup.Fits` from the equations `2^{log_2 d} = d` of its eight degrees and its bounds. -/
theorem PackGroup.fits_of_logs {P : PackGroup} {μ : ℕ}
    (logs : 2 ^ Nat.log 2 P.opening.carrierDegree = P.opening.carrierDegree ∧
      2 ^ Nat.log 2 P.shape.innerDegree = P.shape.innerDegree ∧
      2 ^ Nat.log 2 P.shape.outerDegree = P.shape.outerDegree ∧
      2 ^ Nat.log 2 P.opening.openDegree = P.opening.openDegree ∧
      2 ^ Nat.log 2 (firstDegree P.shape.chain) = firstDegree P.shape.chain ∧
      2 ^ Nat.log 2 (secondDegree P.shape.chain) = secondDegree P.shape.chain ∧
      2 ^ Nat.log 2 (firstDegree P.opening.chain) = firstDegree P.opening.chain ∧
      2 ^ Nat.log 2 (secondDegree P.opening.chain) = secondDegree P.opening.chain ∧
      P.opening.carrierDegree ≤ max P.opening.openDegree P.shape.innerDegree ∧
      P.shape.outerDegree ≤ max P.opening.openDegree P.shape.innerDegree ∧
      firstDegree P.shape.chain ≤ max P.opening.openDegree P.shape.innerDegree ∧
      secondDegree P.shape.chain ≤ max P.opening.openDegree P.shape.innerDegree ∧
      firstDegree P.opening.chain ≤ max P.opening.openDegree P.shape.innerDegree ∧
      secondDegree P.opening.chain ≤ max P.opening.openDegree P.shape.innerDegree ∧
      P.shape.outerDegree ∣ firstCells P.shape.chain ∧
      firstDegree P.shape.chain ∣ secondCells P.shape.chain ∧
      P.opening.openDegree ∣ firstCells P.opening.chain ∧
      firstDegree P.opening.chain ∣ secondCells P.opening.chain ∧
      max P.opening.openDegree P.shape.innerDegree ≤ 2 ^ μ) : P.Fits μ := by
  obtain ⟨a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, s, t⟩ := logs
  exact ⟨⟨_, a⟩, ⟨_, b⟩, ⟨_, c⟩, ⟨_, d⟩, ⟨_, e⟩, ⟨_, f⟩, ⟨_, g⟩, ⟨_, h⟩, i, j, k, l, m, n, o, p, q,
    s, t⟩

/-- The source of the commitment rows of the group at the place `k` of level 1 of `layout30`: the
commitment of the setup prefix for the group 0, and the next witness of the root for the
group 1 (Akita (136)). -/
def key30Source₁ (k : Fin 2) : RhsSource :=
  if (groupOrder 2 k).val = 0 then .setup else .witness

/-- The fold group of the group `g` of level 1 of a row of `layout30` (`ofBatch`). -/
def key30Group₁ (r : Key30.Row) (g : Fin 2) : FoldGroup :=
  ⟨((Key30.level₁ r).shape g).blocks, ((Key30.level₁ r).shape g).innerDegree,
    (Key30.level₁ r).carrierDegree g, (Key30.family 1 g).1, (Key30.family 1 g).2, false⟩

/-- The packing shape of level 1 of a row of `layout30` (`ofBatch`). -/
def key30Shape₁ (r : Key30.Row) : PackShape :=
  ⟨(List.finRange 2).map fun k => ⟨(groupOrder 2 k).val, (Key30.level₁ r).shape (groupOrder 2 k),
      (Key30.level₁ r).opening (groupOrder 2 k), (Key30.level₁ r).fold (groupOrder 2 k)⟩,
    ⟨(Key30.level₁ r).openDegree, (Key30.level₁ r).openRank, (Key30.level₁ r).chain⟩,
    Key30.quotientDigits⟩

/-- The fold 1 of `layout30 r`: a fold with the 2 opening groups of `Key30.level₁ r`, without
Stage 3, in the base 16. -/
theorem layout30_level1 {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ} {F : Fold}
    (fold : (layout30 r zMax rice).folds[1]? = some F) :
    F.fused = .packing (key30Shape₁ r) ∧ F.stage3 = none ∧
      (F.rhs, F.openingRow) = relation (fun k => (Key30.level₁ r).shape (groupOrder 2 k))
        (Key30.level₁ r).openRank (Key30.level₁ r).openDegree (Key30.level₁ r).chain
          key30Source₁ ∧
      2 ^ F.logBasis = 16 ∧ F.low = (Key30.level₁ r).low ∧ F.vars = Key30.vars₁ ∧
      F.batch = Key30.batch₁ ∧ F.euclidean = false ∧
      F.compressed = (Key30.level₁ r).compressed ∧
      (productStages F.logBasis).map (·.1) = rangeArities 16 ∧
      leafDegree F.logBasis = rangeLeaf 16 ∧ F.groups = (List.finRange 2).map (key30Group₁ r) ∧
      F.trace = none := by
  rw [folds30] at fold
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  all_goals exact ⟨foldAt_field fold Fold.fused rfl, foldAt_field fold Fold.stage3 rfl,
    foldAt_field fold (fun F => (F.rhs, F.openingRow)) rfl,
    foldAt_field fold (fun F => 2 ^ F.logBasis) (by decide), foldAt_field fold Fold.low rfl,
    foldAt_field fold Fold.vars rfl, foldAt_field fold Fold.batch rfl,
    foldAt_field fold Fold.euclidean rfl, foldAt_field fold Fold.compressed (by decide),
    foldAt_field fold (fun F => (productStages F.logBasis).map (·.1)) (by decide),
    foldAt_field fold (fun F => leafDegree F.logBasis) (by decide),
    foldAt_field fold Fold.groups rfl, foldAt_field fold Fold.trace rfl⟩

/-- `PackGroup.Fits` of each group of level 1 of each row. -/
theorem key30Level1_fits : ∀ r ∈ Key30.rows, ∀ k, (batchGroup (Key30.level₁ r) (fun _ => [])
    (fun _ => []) (fun _ => []) (fun _ => Ext.one) k).Fits Key30.vars₁ := by
  intro r member k
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl <;> fin_cases k <;> exact PackGroup.fits_of_logs (by decide)

/-- The folds 2 and 3 of `layout30 r` (the levels `L`): packing levels with one group, without
Stage 3 and without a tensor reduction before them. -/
theorem layout30_pack {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice level : ℕ}
    {L : Common.Level} {F : Fold}
    (listed : (level, L) ∈ [(2, Key30.level₂ r), (3, Key30.level₃ r)])
    (fold : (layout30 r zMax rice).folds[level]? = some F) :
    F.fused = .packing ⟨[⟨0, L.shape, L.opening, L.fold⟩],
        ⟨L.opening.openDegree, L.opening.openRank, L.opening.chain⟩, Key30.quotientDigits⟩ ∧
      F.stage3 = none ∧
      (F.rhs, F.openingRow) = relation (fun _ : Fin 1 => L.shape) L.opening.openRank
        L.opening.openDegree L.opening.chain (fun _ => .witness) ∧
      2 ^ F.logBasis = L.shape.certifiedBase ∧ F.low = L.opening.low ∧ F.vars = L.vars ∧
      F.batch = L.batch ∧ F.euclidean = false ∧ F.compressed = L.opening.compressed L.fold ∧
      (productStages F.logBasis).map (·.1) = rangeArities L.shape.certifiedBase ∧
      leafDegree F.logBasis = rangeLeaf L.shape.certifiedBase ∧
      F.groups = [⟨L.shape.blocks, L.shape.innerDegree, L.opening.carrierDegree,
        (Key30.family level 0).1, (Key30.family level 0).2, false⟩] ∧
      F.trace = none ∧
      L.opening.cells L.fold ≤ 2 ^ L.vars ∧
      L.opening.quotientRoom L.fold Key30.quotientDigits ≤ 2 ^ L.vars ∧
      L.opening.rowCount + 1 ≤ 2 ^ L.batch ∧
      PackGroup.Fits ⟨L.shape, L.opening, L.fold, [], [], [], Ext.one⟩ L.vars := by
  rw [folds30] at fold
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at listed
  rcases member with rfl | rfl <;> rcases listed with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  all_goals exact ⟨foldAt_field fold Fold.fused rfl, foldAt_field fold Fold.stage3 rfl,
    foldAt_field fold (fun F => (F.rhs, F.openingRow)) rfl,
    foldAt_field fold (fun F => 2 ^ F.logBasis) (by decide), foldAt_field fold Fold.low rfl,
    foldAt_field fold Fold.vars rfl, foldAt_field fold Fold.batch rfl,
    foldAt_field fold Fold.euclidean rfl, foldAt_field fold Fold.compressed (by decide),
    foldAt_field fold (fun F => (productStages F.logBasis).map (·.1)) (by decide),
    foldAt_field fold (fun F => leafDegree F.logBasis) (by decide),
    foldAt_field fold Fold.groups rfl, foldAt_field fold Fold.trace rfl, by decide, by decide,
    by decide, PackGroup.fits_of_logs (by decide)⟩

/-- The folds 4 to 6 of `layout30 r` (the levels `L` with evaluation trace): the numbers of the
game theorems `trace_game_before` and `traceSq_game_before`. The level 4 has the coefficient
route and the levels 5 and 6 the Euclidean route. -/
theorem layout30_trace {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice level : ℕ}
    {L : Common.Level} {F : Fold}
    (listed : (level, L) ∈ [(4, Key30.level₄), (5, Key30.level₅), (6, Key30.level₆)])
    (fold : (layout30 r zMax rice).folds[level]? = some F) :
    F.fused = .trace ⟨L.shape, L.opening, L.fold⟩ ∧
      (F.rhs, F.openingRow) = relation (fun _ : Fin 1 => L.shape) L.opening.openRank
        L.opening.openDegree L.opening.chain (fun _ => .witness) ∧
      2 ^ F.logBasis = L.shape.certifiedBase ∧ F.low = L.opening.low ∧ F.vars = L.vars ∧
      F.batch = L.batch ∧ F.compressed = L.opening.compressed L.fold ∧
      (productStages F.logBasis).map (·.1) = rangeArities L.shape.certifiedBase ∧
      leafDegree F.logBasis = rangeLeaf L.shape.certifiedBase ∧
      F.euclidean = decide (4 < level) ∧ F.limit < fieldModulus ∧
      ((2 * (L.shape.innerDegree / 4) : ℕ) : Zq) ≠ 0 ∧
      L.opening.cells L.fold ≤ 2 ^ L.vars ∧ L.opening.traceRowCount + 1 ≤ 2 ^ L.batch ∧
      1 ≤ rangeLeaf L.shape.certifiedBase ∧ 0 < L.fold.responseDigits ∧
      4 * (L.shape.innerDegree / 4) = L.shape.innerDegree := by
  rw [folds30] at fold
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at listed
  rcases member with rfl | rfl <;> rcases listed with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  all_goals exact ⟨foldAt_field fold Fold.fused rfl,
    foldAt_field fold (fun F => (F.rhs, F.openingRow)) rfl,
    foldAt_field fold (fun F => 2 ^ F.logBasis) (by decide), foldAt_field fold Fold.low rfl,
    foldAt_field fold Fold.vars rfl, foldAt_field fold Fold.batch rfl,
    foldAt_field fold Fold.compressed (by decide),
    foldAt_field fold (fun F => (productStages F.logBasis).map (·.1)) (by decide),
    foldAt_field fold (fun F => leafDegree F.logBasis) (by decide),
    foldAt_field fold Fold.euclidean (by decide),
    of_decide_eq_true (foldAt_field fold (fun F => decide (F.limit < fieldModulus)) (by decide)),
    natCast_ne_zero_of_lt (by decide) (by decide), by decide, by decide, by decide, by decide,
    by decide⟩

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

/-- Level 1 of a row of `key30.aks` after a run without a stop before the `fused.end` at `c` of
the fold `F` of level 1 of `layout30 r`: `foldCheck` of `Batch.liftedReduction` of the 2 groups
(the game of `Tier.pinned (liftBatch …)` of `Key30.Tower.links`) runs on the path of the code to
the result of `foldRunIn` on the state before `c`. -/
theorem key30_level1_before {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (pub : Public) (proof : ByteArray) {ops : Array Op} {messages : Array Message}
    (aligned : ReadsAligned messages ops.zipIdx.toList 0) {c : ℕ} {F : Fold}
    (fold : (layout30 r zMax rice).folds[1]? = some F)
    (game : gameShape (ops.zipIdx.toList.take c) 1 F = true)
    (drawShape : drawnShape (ops.zipIdx.toList.take c) 1 F.groups = true)
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) {s : Replayer}
    (state : stateBefore pub proof messages ops c = s) {setup : Array Fq}
    (expanded : pub.setupFor F.setupCount = some setup)
    (β : ∀ g, Module.Basis (Fin ((Key30.level₁ r).planes g)) Zq E)
    (basis : ∀ g t, β g t = (extBasis.getD t Ext.zero).into)
    (challenge : (Key30.level₁ r).Challenge)
    (challenged : ∀ k i, challenge (groupOrder 2 k) i = Poly.toRq _
      ((drawnCarrier (Key30.level₁ r) s 1 k).getD i
        (Poly.zero ((Key30.level₁ r).carrierDegree (groupOrder 2 k)))))
    (w : Table) :
    ∃ (fits : (Key30.level₁ r).cells ≤ 2 ^ F.vars)
      (room : (Key30.level₁ r).quotientRoom Key30.quotientDigits ≤ 2 ^ F.vars)
      (rowsFit : (Key30.level₁ r).rowCount + 1 ≤ 2 ^ F.batch),
      (foldCheck (Batch.liftedReduction β (batchStatementFor (Key30.level₁ r) setup
          (claimPointIn s 1) (dataIn pub s 1) key30Source₁ (rowsIn s 1 F) (claimsIn s 1 F))
          challenge F.vars fits 16 Key30.quotientDigits room F.batch rowsFit)
          16 ((Key30.level₁ r).gaps Key30.quotientDigits).support (Key30.level₁ r).compressed
          w).Runs
        (foldPathIn E pub s 1 F setup F.vars F.batch)
        ((foldRunIn pub s 1 F).map fun o => (o.1.map Ext.into, o.2.into)) := by
  obtain ⟨shaped, direct, rows, based, low, vars, batch, plain, compressed, arities, leaf, grouped,
    -⟩ := layout30_level1 member fold
  have sized := Key30.level₁_sized r member
  refine ⟨vars ▸ sized.1, vars ▸ sized.2.1, batch ▸ sized.2.2.1, ?_⟩
  exact batch_game_before pub proof aligned game drawShape before state shaped direct expanded
    key30Source₁ rows 16 based low β basis challenge challenged _ _ _ w plain compressed arities
    leaf rfl rfl rfl (fun k => by rw [vars]; exact key30Level1_fits r member k) (key30Group₁ r)
    grouped (fun _ => rfl) (fun _ => rfl) 0

/-- Level 1 of a row of `key30.aks`: when `runProof` accepts and the check `fused.end` at `c`
has the fold `F` of level 1 of `layout30 r`, `foldCheck` of `Batch.liftedReduction` of the 2
groups runs on the path of the code to acceptance with the recorded
`(fused.point, witness_evaluation)`. -/
theorem verifyProof_key30_level1 {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (pub : Public) (proof : ByteArray) {ops : Array Op}
    (scripted : script pub.layout pub.plan = .ok ops) (ends : endsFit ops.zipIdx.toList = true)
    {full : Array Fq} (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {c : ℕ} {key : Key} {F : Fold}
    (at_ : ops[c]? = some (.check key (.fused 1 F)))
    (fold : (layout30 r zMax rice).folds[1]? = some F) {i a e : ℕ}
    (shape : foldShape (ops.zipIdx.toList.take c) 1 F i a e = true)
    (game : gameShape (ops.zipIdx.toList.take c) 1 F = true)
    (drawShape : drawnShape (ops.zipIdx.toList.take c) 1 F.groups = true) {s : Replayer}
    (state : stateBefore pub proof messages ops c = s) {setup : Array Fq}
    (expanded : pub.setupFor F.setupCount = some setup)
    (β : ∀ g, Module.Basis (Fin ((Key30.level₁ r).planes g)) Zq E)
    (basis : ∀ g t, β g t = (extBasis.getD t Ext.zero).into)
    (challenge : (Key30.level₁ r).Challenge)
    (challenged : ∀ k i, challenge (groupOrder 2 k) i = Poly.toRq _
      ((drawnCarrier (Key30.level₁ r) s 1 k).getD i
        (Poly.zero ((Key30.level₁ r).carrierDegree (groupOrder 2 k)))))
    (w : Table) :
    ∃ (fits : (Key30.level₁ r).cells ≤ 2 ^ F.vars)
      (room : (Key30.level₁ r).quotientRoom Key30.quotientDigits ≤ 2 ^ F.vars)
      (rowsFit : (Key30.level₁ r).rowCount + 1 ≤ 2 ^ F.batch),
      (foldCheck (Batch.liftedReduction β (batchStatementFor (Key30.level₁ r) setup
          (claimPointIn s 1) (dataIn pub s 1) key30Source₁ (rowsIn s 1 F) (claimsIn s 1 F))
          challenge F.vars fits 16 Key30.quotientDigits room F.batch rowsFit)
          16 ((Key30.level₁ r).gaps Key30.quotientDigits).support (Key30.level₁ r).compressed
          w).Runs
        (foldPathIn E pub s 1 F setup F.vars F.batch)
        (some ((recordedIn s ⟨1, "fused.point", none⟩).toList.map Ext.into,
          (firstIn s ⟨1, "witness_evaluation", none⟩).into)) := by
  have none_ := (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2
  subst state
  obtain ⟨fits, room, rowsFit, runs⟩ := key30_level1_before (E := E) member pub proof
    (decode_aligned decoded) fold game drawShape (replay_step_ok pub proof messages none_ at_).1
    rfl expanded β basis challenge challenged w
  exact ⟨fits, room, rowsFit, runs_level pub proof messages none_ at_ shape runs⟩

/-- The levels 2 and 3 of a row of `key30.aks` after a run without a stop before the `fused.end`
at `c` of the fold `F` of the level of `layout30 r`: `foldCheck` of `liftedReduction` of the
level (the game of `liftFold`) runs on the path of the code to the result of `foldRunIn` on the
state before `c`. -/
theorem key30_pack_before {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (pub : Public) (proof : ByteArray) {ops : Array Op} {messages : Array Message}
    (aligned : ReadsAligned messages ops.zipIdx.toList 0) {c level : ℕ} {L : Common.Level}
    {F : Fold} (listed : (level, L) ∈ [(2, Key30.level₂ r), (3, Key30.level₃ r)])
    (fold : (layout30 r zMax rice).folds[level]? = some F)
    (game : gameShape (ops.zipIdx.toList.take c) level F = true)
    (drawShape : drawnShape (ops.zipIdx.toList.take c) level F.groups = true)
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) {s : Replayer}
    (state : stateBefore pub proof messages ops c = s) {setup : Array Fq}
    (expanded : pub.setupFor F.setupCount = some setup)
    (β : Module.Basis (Fin L.opening.planes) Zq E)
    (basis : ∀ t, β t = (extBasis.getD t Ext.zero).into)
    (challenge : Fin L.shape.blocks → Rq L.opening.carrierDegree)
    (challenged : ∀ i, challenge i = Poly.toRq _ (((drawnIn s level 0).map fun c =>
      Poly.ofSparse L.opening.carrierDegree (c.map fun x =>
        (x.1 / (L.shape.innerDegree / L.opening.carrierDegree), x.2))).getD i
          (Poly.zero L.opening.carrierDegree)))
    (w : Table) :
    ∃ (fits : L.opening.cells L.fold ≤ 2 ^ F.vars)
      (room : L.opening.quotientRoom L.fold Key30.quotientDigits ≤ 2 ^ F.vars)
      (rowsFit : L.opening.rowCount + 1 ≤ 2 ^ F.batch),
      (foldCheck (liftedReduction β (packStatementFor L.opening setup (claimPointIn s level 0)
          (dataIn pub s level) .witness (rowsIn s level F) (claimsIn s level F)) challenge F.vars
          fits Key30.quotientDigits room F.batch rowsFit) L.shape.certifiedBase
          (L.opening.gaps L.fold Key30.quotientDigits).support (L.opening.compressed L.fold)
          w).Runs
        (foldPathIn E pub s level F setup F.vars F.batch)
        ((foldRunIn pub s level F).map fun o => (o.1.map Ext.into, o.2.into)) := by
  obtain ⟨shaped, direct, rows, based, low, vars, batch, plain, compressed, arities, leaf, grouped,
    -, fits, room, rowsFit, numbers⟩ := layout30_pack member listed fold
  refine ⟨vars ▸ fits, vars ▸ room, batch ▸ rowsFit, ?_⟩
  exact pack_game_before pub proof aligned game drawShape before state shaped direct expanded rows
    based low β basis challenge challenged _ _ _ w plain compressed arities leaf rfl rfl rfl
    (vars ▸ numbers) _ grouped rfl rfl

/-- The levels 2 and 3 of a row of `key30.aks`: when `runProof` accepts and the check
`fused.end` at `c` has the fold `F` of the level of `layout30 r`, `foldCheck` of
`liftedReduction` of the level runs on the path of the code to acceptance with the recorded
`(fused.point, witness_evaluation)`. -/
theorem verifyProof_key30_pack {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (pub : Public) (proof : ByteArray) {ops : Array Op}
    (scripted : script pub.layout pub.plan = .ok ops) (ends : endsFit ops.zipIdx.toList = true)
    {full : Array Fq} (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {c level : ℕ} {key : Key}
    {L : Common.Level} {F : Fold}
    (listed : (level, L) ∈ [(2, Key30.level₂ r), (3, Key30.level₃ r)])
    (at_ : ops[c]? = some (.check key (.fused level F)))
    (fold : (layout30 r zMax rice).folds[level]? = some F) {i a e : ℕ}
    (shape : foldShape (ops.zipIdx.toList.take c) level F i a e = true)
    (game : gameShape (ops.zipIdx.toList.take c) level F = true)
    (drawShape : drawnShape (ops.zipIdx.toList.take c) level F.groups = true) {s : Replayer}
    (state : stateBefore pub proof messages ops c = s) {setup : Array Fq}
    (expanded : pub.setupFor F.setupCount = some setup)
    (β : Module.Basis (Fin L.opening.planes) Zq E)
    (basis : ∀ t, β t = (extBasis.getD t Ext.zero).into)
    (challenge : Fin L.shape.blocks → Rq L.opening.carrierDegree)
    (challenged : ∀ i, challenge i = Poly.toRq _ (((drawnIn s level 0).map fun c =>
      Poly.ofSparse L.opening.carrierDegree (c.map fun x =>
        (x.1 / (L.shape.innerDegree / L.opening.carrierDegree), x.2))).getD i
          (Poly.zero L.opening.carrierDegree)))
    (w : Table) :
    ∃ (fits : L.opening.cells L.fold ≤ 2 ^ F.vars)
      (room : L.opening.quotientRoom L.fold Key30.quotientDigits ≤ 2 ^ F.vars)
      (rowsFit : L.opening.rowCount + 1 ≤ 2 ^ F.batch),
      (foldCheck (liftedReduction β (packStatementFor L.opening setup (claimPointIn s level 0)
          (dataIn pub s level) .witness (rowsIn s level F) (claimsIn s level F)) challenge F.vars
          fits Key30.quotientDigits room F.batch rowsFit) L.shape.certifiedBase
          (L.opening.gaps L.fold Key30.quotientDigits).support (L.opening.compressed L.fold)
          w).Runs
        (foldPathIn E pub s level F setup F.vars F.batch)
        (some ((recordedIn s ⟨level, "fused.point", none⟩).toList.map Ext.into,
          (firstIn s ⟨level, "witness_evaluation", none⟩).into)) := by
  have none_ := (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2
  subst state
  obtain ⟨fits, room, rowsFit, runs⟩ := key30_pack_before (E := E) member pub proof
    (decode_aligned decoded) listed fold game drawShape
    (replay_step_ok pub proof messages none_ at_).1 rfl expanded β basis challenge challenged w
  exact ⟨fits, room, rowsFit, runs_level pub proof messages none_ at_ shape runs⟩

/-- Level 4 of a row of `key30.aks`, a trace level on the coefficient route, after a run without
a stop before the `fused.end` at `c` of the fold `F` of the level 4 of `layout30 r`: `foldCheck`
of `traceReduction` (the game of `committedTrace`) runs on the path of the code to the result of
`foldRunIn` on the state before `c`. -/
theorem key30_trace_before {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (pub : Public) (proof : ByteArray) {ops : Array Op} {messages : Array Message}
    (aligned : ReadsAligned messages ops.zipIdx.toList 0) {c : ℕ} {F : Fold}
    (fold : (layout30 r zMax rice).folds[4]? = some F)
    (game : gameShape (ops.zipIdx.toList.take c) 4 F = true)
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) {s : Replayer}
    (state : stateBefore pub proof messages ops c = s) {setup : Array Fq}
    (expanded : pub.setupFor F.setupCount = some setup)
    (challenge : Fin Key30.level₄.shape.blocks → Rq Key30.level₄.shape.innerDegree)
    (challenged : ∀ i, challenge i = Poly.toRq Key30.level₄.shape.innerDegree
      (((drawnIn s 4 0).map (Poly.ofSparse Key30.level₄.shape.innerDegree)).getD i
        (Poly.zero Key30.level₄.shape.innerDegree)))
    (w : Table) :
    ∃ (quarter : 4 * (Key30.level₄.shape.innerDegree / 4) = Key30.level₄.shape.innerDegree)
      (fits : Key30.level₄.opening.cells Key30.level₄.fold ≤ 2 ^ F.vars)
      (rowsFit : Key30.level₄.opening.traceRowCount + 1 ≤ 2 ^ F.batch),
      (foldCheck (traceReduction (traceStatementFor (E := E) Key30.level₄.opening quarter setup
          (traceValuesIn s 4 F) (dataIn pub s 4) .witness (rowsIn s 4 F) (claimsIn s 4 F))
          challenge F.vars fits F.batch rowsFit) Key30.level₄.shape.certifiedBase
          (Key30.level₄.opening.binarySupport Key30.level₄.fold)
          (Key30.level₄.opening.compressed Key30.level₄.fold) w).Runs
        (foldPathIn E pub s 4 F setup F.vars F.batch)
        ((foldRunIn pub s 4 F).map fun o => (o.1.map Ext.into, o.2.into)) := by
  obtain ⟨shaped, rows, based, low, vars, batch, compressed, arities, leaf, route, -, two, fits,
    rowsFit, -, -, quarter⟩ := layout30_trace (L := Key30.level₄) member List.mem_cons_self fold
  refine ⟨quarter, vars ▸ fits, batch ▸ rowsFit, ?_⟩
  exact trace_game_before pub proof messages aligned game before state shaped expanded rows based
    low quarter two challenge challenged _ _ w route compressed arities leaf

/-- Level 4 of a row of `key30.aks`, a trace level on the coefficient route: when `runProof`
accepts and the check `fused.end` at `c` has the fold `F` of the level 4 of `layout30 r`,
`foldCheck` of `traceReduction` runs on the path of the code to acceptance with the recorded
`(fused.point, witness_evaluation)`. -/
theorem verifyProof_key30_trace {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (pub : Public) (proof : ByteArray) {ops : Array Op}
    (scripted : script pub.layout pub.plan = .ok ops) (ends : endsFit ops.zipIdx.toList = true)
    {full : Array Fq} (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {c : ℕ} {key : Key} {F : Fold}
    (at_ : ops[c]? = some (.check key (.fused 4 F)))
    (fold : (layout30 r zMax rice).folds[4]? = some F) {i a e : ℕ}
    (shape : foldShape (ops.zipIdx.toList.take c) 4 F i a e = true)
    (game : gameShape (ops.zipIdx.toList.take c) 4 F = true) {s : Replayer}
    (state : stateBefore pub proof messages ops c = s) {setup : Array Fq}
    (expanded : pub.setupFor F.setupCount = some setup)
    (challenge : Fin Key30.level₄.shape.blocks → Rq Key30.level₄.shape.innerDegree)
    (challenged : ∀ i, challenge i = Poly.toRq Key30.level₄.shape.innerDegree
      (((drawnIn s 4 0).map (Poly.ofSparse Key30.level₄.shape.innerDegree)).getD i
        (Poly.zero Key30.level₄.shape.innerDegree)))
    (w : Table) :
    ∃ (quarter : 4 * (Key30.level₄.shape.innerDegree / 4) = Key30.level₄.shape.innerDegree)
      (fits : Key30.level₄.opening.cells Key30.level₄.fold ≤ 2 ^ F.vars)
      (rowsFit : Key30.level₄.opening.traceRowCount + 1 ≤ 2 ^ F.batch),
      (foldCheck (traceReduction (traceStatementFor (E := E) Key30.level₄.opening quarter setup
          (traceValuesIn s 4 F) (dataIn pub s 4) .witness (rowsIn s 4 F) (claimsIn s 4 F))
          challenge F.vars fits F.batch rowsFit) Key30.level₄.shape.certifiedBase
          (Key30.level₄.opening.binarySupport Key30.level₄.fold)
          (Key30.level₄.opening.compressed Key30.level₄.fold) w).Runs
        (foldPathIn E pub s 4 F setup F.vars F.batch)
        (some ((recordedIn s ⟨4, "fused.point", none⟩).toList.map Ext.into,
          (firstIn s ⟨4, "witness_evaluation", none⟩).into)) := by
  have none_ := (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2
  subst state
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_trace_before (E := E) member pub proof
    (decode_aligned decoded) fold game (replay_step_ok pub proof messages none_ at_).1 rfl
    expanded challenge challenged w
  exact ⟨quarter, fits, rowsFit, runs_level pub proof messages none_ at_ shape runs⟩

/-- The levels 5 and 6 of a row of `key30.aks`, trace levels on the Euclidean route, after a run
without a stop before the `fused.end` at `c` of the fold `F` of the level of `layout30 r`:
`foldCheckSq` of `traceReduction` with the norm stage (the game of `committedTraceSq`) runs on
the path of the code to the result of `foldRunIn` on the state before `c`. -/
theorem key30_traceSq_before {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (pub : Public) (proof : ByteArray) {ops : Array Op} {messages : Array Message}
    (aligned : ReadsAligned messages ops.zipIdx.toList 0) {c level : ℕ} {L : Common.Level}
    {F : Fold} (listed : (level, L) ∈ [(5, Key30.level₅), (6, Key30.level₆)])
    (fold : (layout30 r zMax rice).folds[level]? = some F)
    (game : gameShape (ops.zipIdx.toList.take c) level F = true)
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) {s : Replayer}
    (state : stateBefore pub proof messages ops c = s) {setup : Array Fq}
    (expanded : pub.setupFor F.setupCount = some setup)
    (challenge : Fin L.shape.blocks → Rq L.shape.innerDegree)
    (challenged : ∀ i, challenge i = Poly.toRq L.shape.innerDegree
      (((drawnIn s level 0).map (Poly.ofSparse L.shape.innerDegree)).getD i
        (Poly.zero L.shape.innerDegree)))
    (w : Table) :
    ∃ (quarter : 4 * (L.shape.innerDegree / 4) = L.shape.innerDegree)
      (fits : L.opening.cells L.fold ≤ 2 ^ F.vars)
      (rowsFit : L.opening.traceRowCount + 1 ≤ 2 ^ F.batch),
      (foldCheckSq (traceReduction (traceStatementFor (E := E) L.opening quarter setup
          (traceValuesIn s level F) (dataIn pub s level) .witness (rowsIn s level F)
          (claimsIn s level F)) challenge F.vars fits F.batch rowsFit) L.shape.certifiedBase
          (L.opening.binarySupport L.fold) (L.opening.compressed L.fold) F.limit
          (L.shape.normKernel L.fold) w).Runs
        (foldPathIn E pub s level F setup F.vars F.batch)
        ((foldRunIn pub s level F).map fun o => (o.1.map Ext.into, o.2.into)) := by
  have deep : 4 < level := by
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at listed
    omega
  obtain ⟨shaped, rows, -, low, vars, batch, compressed, arities, leaf, route, small, two, fits,
    rowsFit, positive, digits, quarter⟩ := layout30_trace member (List.mem_cons_of_mem _ listed)
      fold
  refine ⟨quarter, vars ▸ fits, batch ▸ rowsFit, ?_⟩
  exact traceSq_game_before pub proof messages aligned game before state shaped expanded rows low
    leaf quarter two challenge challenged _ _ w positive small digits
    (route.trans (decide_eq_true deep)) compressed arities

/-- The levels 5 and 6 of a row of `key30.aks`, trace levels on the Euclidean route: when
`runProof` accepts and the check `fused.end` at `c` has the fold `F` of the level of
`layout30 r`, `foldCheckSq` of `traceReduction` with the norm stage runs on the path of the code
to acceptance with the recorded `(fused.point, witness_evaluation)`. -/
theorem verifyProof_key30_traceSq {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (pub : Public) (proof : ByteArray) {ops : Array Op}
    (scripted : script pub.layout pub.plan = .ok ops) (ends : endsFit ops.zipIdx.toList = true)
    {full : Array Fq} (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {c level : ℕ} {key : Key}
    {L : Common.Level} {F : Fold} (listed : (level, L) ∈ [(5, Key30.level₅), (6, Key30.level₆)])
    (at_ : ops[c]? = some (.check key (.fused level F)))
    (fold : (layout30 r zMax rice).folds[level]? = some F) {i a e : ℕ}
    (shape : foldShape (ops.zipIdx.toList.take c) level F i a e = true)
    (game : gameShape (ops.zipIdx.toList.take c) level F = true) {s : Replayer}
    (state : stateBefore pub proof messages ops c = s) {setup : Array Fq}
    (expanded : pub.setupFor F.setupCount = some setup)
    (challenge : Fin L.shape.blocks → Rq L.shape.innerDegree)
    (challenged : ∀ i, challenge i = Poly.toRq L.shape.innerDegree
      (((drawnIn s level 0).map (Poly.ofSparse L.shape.innerDegree)).getD i
        (Poly.zero L.shape.innerDegree)))
    (w : Table) :
    ∃ (quarter : 4 * (L.shape.innerDegree / 4) = L.shape.innerDegree)
      (fits : L.opening.cells L.fold ≤ 2 ^ F.vars)
      (rowsFit : L.opening.traceRowCount + 1 ≤ 2 ^ F.batch),
      (foldCheckSq (traceReduction (traceStatementFor (E := E) L.opening quarter setup
          (traceValuesIn s level F) (dataIn pub s level) .witness (rowsIn s level F)
          (claimsIn s level F)) challenge F.vars fits F.batch rowsFit) L.shape.certifiedBase
          (L.opening.binarySupport L.fold) (L.opening.compressed L.fold) F.limit
          (L.shape.normKernel L.fold) w).Runs
        (foldPathIn E pub s level F setup F.vars F.batch)
        (some ((recordedIn s ⟨level, "fused.point", none⟩).toList.map Ext.into,
          (firstIn s ⟨level, "witness_evaluation", none⟩).into)) := by
  have none_ := (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2
  subst state
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_traceSq_before (E := E) member pub proof
    (decode_aligned decoded) listed fold game (replay_step_ok pub proof messages none_ at_).1 rfl
    expanded challenge challenged w
  exact ⟨quarter, fits, rowsFit, runs_level pub proof messages none_ at_ shape runs⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
