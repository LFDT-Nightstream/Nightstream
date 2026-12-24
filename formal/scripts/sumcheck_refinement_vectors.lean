import ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
import ProtogaLattice.Proofs.Compression.Verifier.SeparableProduct
import ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
import ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred

/-! # Fixed-challenge traces of the sum-check refinements -/

open Lean ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.Lane.CompressedArgument
  ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Lib

attribute [local instance] Circuit.fact_nonSquare_v1

namespace SumcheckVectors

def draw (salt i : ℕ) : E :=
  ⟨Fin.ofNat _ (i*i + 17*i + salt), Fin.ofNat _ (salt*(i+1) + 5*i*i + 3)⟩

def pair (x : E) := [x.re.val, x.im.val]
def pairs (xs : List E) := toJson (xs.map pair)
def cells (n : ℕ) (f : ℕ → E) := pairs ((List.range n).map f)

def trace {n : ℕ} (width : ℕ) (claim : E) (messagesAt : Fin n → UPoly E)
    (references : List (SumcheckProverC E n)) (r : Fin n → E)
    (key := "rounds") : IO (List (String × Json)) := do
  let mut messages := #[]
  let mut value := claim
  for i in List.finRange n do
    let pre := Fin.take i i.isLt.le r
    let p := messagesAt i
    let coeffs := (List.range width).map p.coeff
    for ref in references do
      let q := ref i pre
      unless coeffs == (List.range width).map q.coeff &&
          (p.coeffs.drop width ++ q.coeffs.drop width).all (· == 0) do
        throw <| IO.userError s!"round {i.val} disagrees with the reference"
    unless value == p.eval 0 + p.eval 1 do
      throw <| IO.userError s!"round sum mismatch at {i.val}"
    value := p.eval (r i)
    messages := messages.push (pairs coeffs)
  return [("n", toJson n), ("challenges", pairs (List.ofFn r)), ("claim", toJson (pair claim)),
    (key, .arr messages), ("final_value", toJson (pair value))]

def separable : IO Json := do
  let F := draw 7
  let form := draw 13
  let blocks := draw 23
  let r := fun i : Fin 8 => draw 31 i
  let t := separableTable 6 form blocks
  let claim := cubeSum 8 fun j => t j * F j
  let prover := separableProductRefinement F 6 2 form blocks claim (by decide) (product_truth_nil 8 ![t, F]).symm
  let dense := TExpr.prover (TableRounds.columns 8 ![t, F]) TableRounds.product
  let rounds ← trace 3 claim (prover.run r) [dense] r
  return .mkObj (rounds ++ [("l", 6), ("b", 2), ("values", cells 256 F),
    ("lanes", cells 64 (weightedLanes 6 2 F blocks)), ("form", cells 64 form),
    ("blocks", cells 4 blocks), ("witness_value", toJson (pair (mle (List.ofFn r) F)))])

namespace Main

def params (deferred : Bool) (wide := false) : Compression.Verifier.Params Base E where
  claims := 2
  shape c :=
    let slice : Slice := if deferred then ⟨64*c.val, 6⟩
      else ⟨1024*c.val, if wide || c.val == 0 then 10 else 9⟩
    { blocks := 2 ^ slice.vars, witness := slice, publicCells := 0,
      lookup := !deferred || c.val == 0, bound := 3, counts := ⟨128 + 8*c.val, 3⟩ }
  witnessVars := if deferred then 8 else 11
  spanVars := if deferred then 6 else 11
  lookups := 4
  laneVars := 0
  rows := 0
  rowVars := 0
  keyBlockVars := 6
  key _ _ _ := 0
  matrices := 0
  matrixForm _ _ _ _ _ := 0

def statement (d : Bool) (wide := false) : Statement (params d wide) := fun c =>
  ⟨fun _ _ => 0, fun _ => 0, (List.range 6).map (draw (67 + c.val)), fun _ => 0, fun _ _ => 0⟩

def tau : Fin 4 → Base := ![7, 11, 13, 17]

def challenges (d : Bool) (wide := false) : Challenges (params d wide) :=
  ((5, 7, 11, 13), fun k => draw 37 k, (fun c => draw 41 c, fun c => draw 43 c), fun i => draw 47 i)

def witness (d : Bool) (i : ℕ) : Base :=
  if d && (i % 64 ≥ 32 || i ≥ 128) then 0
  else if i ≥ 1536 then (i % 3 + 1 : ℕ)
  else tableValue 3 ((5*i + i/9 + 1) % 7)

def tables (d : Bool) (wide := false) : Fin 6 → ℕ → E :=
  let p := params d wide
  mainTables p (statement d wide) (witness d) (MainLane.inverses p (witness d) tau)
    tau (challenges d wide)

def structuredTables (wide : Bool) (k : Fin 6) : ℕ → E :=
  if k = 1 then draw 53 else tables false wide k

def layout (wide : Bool) : StructuredLayout (Fin 2) 11 (structuredTables wide) where
  blockVars := if wide then 10 else 9
  slice c := ((params false wide).shape c).witness
  beta c := (challenges false wide).beta.take ((params false wide).shape c).witness.vars
  xi := (challenges false wide).xi
  lam := (challenges false wide).lam
  fits c := by cases wide <;> fin_cases c <;> unfold Slice.Fits <;> decide
  width c := by cases wide <;> fin_cases c <;> decide
  size c := by
    rw [Challenges.beta, List.length_take, List.length_ofFn]
    cases wide <;> fin_cases c <;> rfl
  apart c d ne := by
    unfold MainLane.Apart
    cases wide <;> fin_cases c <;> fin_cases d <;> first | contradiction | decide
  check c j hj := LookupTail.lookup_place (params false wide) c rfl
    (by intro d ne _; cases wide <;> fin_cases c <;> fin_cases d <;> first | contradiction | decide)
    (fun d y => (challenges false wide).xi d *
      eqAt ((challenges false wide).beta.take ((params false wide).shape d).witness.vars) y) hj
  constant c j hj := LookupTail.lookup_place (params false wide) c rfl
    (by intro d ne _; cases wide <;> fin_cases c <;> fin_cases d <;> first | contradiction | decide)
    (fun d _ => (challenges false wide).lam d) hj
  outside j out := by
    let p := params false wide
    let ch := challenges false wide
    have miss (c : Fin p.claims) :
        ¬ ((p.shape c).witness.offset ≤ j ∧ j <
          (p.shape c).witness.offset + 2 ^ (p.shape c).witness.vars) :=
      fun h => (out c).elim (not_lt_of_ge h.1) (not_le_of_gt h.2)
    change checkTable p ch j = 0 ∧
      bTable p (MainLane.inverses p (witness false) tau) tau ch j = 0 ∧ sumTable p ch j = 0
    unfold checkTable bTable sumTable
    refine ⟨?_, ?_, ?_⟩ <;> apply Finset.sum_eq_zero <;> intro c _
    · rw [Slice.place, ite_eq_right (miss c), mul_zero]
    · rw [inverseTable]
      split
      · rename_i small
        simp only [MainLane.inverses, Nat.add_comm _ j, Nat.add_mul_mod_self_right,
          Nat.mod_eq_of_lt small, Nat.add_mul_div_right _ _ (pow_pos two_pos _),
          Nat.div_eq_of_lt small, zero_add, dite_eq_left c.isLt]
        rw [ite_eq_right (by rintro ⟨i, _, h⟩; exact miss i h), map_zero, mul_zero]
      · rw [mul_zero]
    · rw [Slice.place, ite_eq_right (miss c), mul_zero]

def initialSum (n : ℕ) (T : Fin 6 → ℕ → E) : E :=
  cubeSum n fun j => T 0 j * (T 1 j - T 2 j * T 3 j) + T 2 j * T 4 j + T 5 j * T 3 j

theorem initialSum_eq (n : ℕ) (T : Fin 6 → ℕ → E) :
    initialSum n T = combTruth n T mainComb [] := by
  simp [combTruth_nil, initialSum, mainComb]

def window (c : Fin (params true).claims) : LookupTail.Window :=
  (MainLane.window 6 4).select ((params true).shape c) (witness true)
    (if c.val = 0 then MainLane.codes 3 (witness true) else fun _ => 3)

def mainTrace (d : Bool) (wide := false) : IO Json := do
  let p := params d wide
  let ch := challenges d wide
  let T := if d then tables true else structuredTables wide
  let n := p.witnessVars
  let r := fun i : Fin n => draw 59 i
  let rounds ← if d then
      let t := tables true
      let tape := fun i : Fin 8 => draw 59 i
      let online := MainRounds.onlineAll (params true) (statement true) (witness true)
        (MainLane.inverses (params true) (witness true) tau) tau (challenges true) (List.finRange 2) window 1
      trace 4 (initialSum 8 t) (online.msgs tape)
        [fun _ pre => ⟨List.ofFn (MainRounds.cubic (MainRounds.dense t 8 (List.ofFn pre)))⟩,
         TExpr.prover (TableRounds.columns 8 t) MainRounds.expression] tape
    else
      let cols := TableRounds.columns 11 (structuredTables wide)
      let t := fun k : Fin 6 => fun j : ℕ =>
        if h : j < 2^11 then cols[k.val][j] else structuredTables wide k j
      have same : t = structuredTables wide := by
        funext k j
        simp [t, cols, TableRounds.columns]
      let l : StructuredLayout (Fin 2) 11 t := same.symm ▸ layout wide
      let claim := initialSum 11 t
      let prover := structuredMainRefinement l (by decide) claim (initialSum_eq 11 t)
      let tape := fun i : Fin 11 => draw 59 i
      trace 4 claim (prover.run tape) [TExpr.prover cols MainRounds.expression] tape
  let dict (scaled : Bool) := cells 7 fun code =>
    ∑ k : Fin 4, ch.psi k * algebraMap Base E
      ((if scaled then tau k else 1) * LookupTail.fromCode (tau k) 3 code)
  let codeCount := (List.finRange 2).foldl (fun count c =>
    let s := p.shape c
    if s.lookup then count + 2 ^ s.witness.vars else count) 0
  let slices := (List.finRange 2).map fun c =>
    let s := p.shape c
    let w := window c
    Json.mkObj ([("offset", toJson s.witness.offset), ("vars", toJson s.witness.vars),
      ("lookup", toJson s.lookup), ("xi", toJson (pair (ch.xi c))), ("lambda", toJson (pair (ch.lam c)))] ++
      if d then [("first", toJson w.first), ("count", toJson w.count)] else [])
  return .mkObj (rounds ++ [("deferred", toJson d), ("block_vars", toJson (if d then 4 else (layout wide).blockVars)),
    ("bound", 3), ("slices", toJson slices), ("beta", pairs (ch.beta.take (if d then 6 else 10))),
    ("tau", toJson (List.ofFn fun k => (tau k).val)), ("psi", pairs (List.ofFn ch.psi)),
    ("inverse", dict false), ("scaled", dict true),
    ("codes", toJson ((List.range codeCount).map (MainLane.codes 3 (witness d)))),
    ("witness", toJson ((List.range (2^n)).map fun i => (witness d i).val)),
    ("weights", toJson [cells (2^n) (T 1)]), ("witness_value", toJson (pair (mle (List.ofFn r) (T 0))))] ++
    if d then [("split", 1)] else [])

/-! ### Deferred zero-chunk tracker + structured main sum-check fixture (`n = 13`, `blockVars = 7`)

Exercises all three branches inside `deferredMainRefinement`:
* Slice 0 (`0..4095`, `vars = 12`, `split = 6 = blockVars - 1`, `2^6 = 64`): triggers binned
  `trackerBindDeferredBinned` dispatch at the split-immediately-before-join boundary, with chunks
  24..31 deferred.
* Slice 1 (`4096..6143`, `vars = 11`, `split = 5`, `2^5 = 32 < 64`): triggers direct
  `trackerBindDeferred` dispatch, with chunks 8..15 deferred.
* Slice 2 (`6144..7167`, `vars = 10`, `split = 5`): all 8 chunks deferred (empty active-index
  reduction).
* Outside (`7168..8191`, 8 chunks): chunks 56..59 active, chunks 60..63 deferred. -/

def deferredParams : Compression.Verifier.Params Base E where
  claims := 3
  shape c :=
    let slice : Slice :=
      if c.val == 0 then ⟨0, 12⟩ else if c.val == 1 then ⟨4096, 11⟩ else ⟨6144, 10⟩
    { blocks := 2 ^ slice.vars, witness := slice, publicCells := 0,
      lookup := true, bound := 3, counts := ⟨7168 + 8 * c.val, 3⟩ }
  witnessVars := 13
  spanVars := 13
  lookups := 4
  laneVars := 0
  rows := 0
  rowVars := 0
  keyBlockVars := 7
  key _ _ _ := 0
  matrices := 0
  matrixForm _ _ _ _ _ := 0

def deferredStatement : Statement deferredParams := fun c =>
  ⟨fun _ _ => 0, fun _ => 0, (List.range 7).map (draw (89 + c.val)), fun _ => 0, fun _ _ => 0⟩

def deferredChallenges : Challenges deferredParams :=
  ((5, 7, 11, 13), fun k => draw 37 k, (fun c => draw 41 c, fun c => draw 43 c), fun i => draw 47 i)

def deferredWitness (i : ℕ) : Base :=
  if (3072 ≤ i ∧ i < 4096) ∨ (5120 ≤ i ∧ i < 7168) ∨ (7680 ≤ i) then 0
  else if 7168 ≤ i then (i % 5 + 1 : ℕ)
  else tableValue 3 ((5 * i + i / 9 + 1) % 7)

def deferredTablesRaw : Fin 6 → ℕ → E :=
  mainTables deferredParams deferredStatement deferredWitness
    (MainLane.inverses deferredParams deferredWitness tau) tau deferredChallenges

def deferredTables (k : Fin 6) : ℕ → E :=
  if k = 1 then draw 53 else deferredTablesRaw k

def deferredInvConst : E :=
  ∑ k : Fin 4, deferredChallenges.psi k * algebraMap Base E (LookupTail.fromCode (tau k) 3 3)

def deferredScaledConst : E :=
  ∑ k : Fin 4, deferredChallenges.psi k * algebraMap Base E (tau k * LookupTail.fromCode (tau k) 3 3)

def deferredScaledDict (code : ℕ) : E :=
  ∑ k : Fin 4, deferredChallenges.psi k * algebraMap Base E (tau k * LookupTail.fromCode (tau k) 3 code)

def deferredSliceMask (c : Fin 3) (chunk : ℕ) : Option (E × E) :=
  if (c.val == 0 && chunk ≥ 24) || (c.val == 1 && chunk ≥ 8) || (c.val == 2) then
    some (deferredInvConst, deferredScaledConst)
  else none

def deferredOutsideMask (task : ℕ) : Bool := task ≥ 60 && task < 64

def deferredLayoutObj : DeferredLayout (Fin 3) 13 deferredTables where
  blockVars := 7
  blockPos := by decide
  slice c := (deferredParams.shape c).witness
  beta c := deferredChallenges.beta.take (deferredParams.shape c).witness.vars
  xi := deferredChallenges.xi
  lam := deferredChallenges.lam
  fits c := by fin_cases c <;> unfold Slice.Fits <;> decide
  width c := by fin_cases c <;> decide
  size c := by
    rw [Challenges.beta, List.length_take, List.length_ofFn]
    fin_cases c <;> rfl
  apart c d ne := by
    unfold MainLane.Apart
    fin_cases c <;> fin_cases d <;> first | contradiction | decide
  check c j hj := LookupTail.lookup_place deferredParams c rfl
    (by intro d ne _; fin_cases c <;> fin_cases d <;> first | contradiction | decide)
    (fun d y => deferredChallenges.xi d *
      eqAt (deferredChallenges.beta.take (deferredParams.shape d).witness.vars) y) hj
  constant c j hj := LookupTail.lookup_place deferredParams c rfl
    (by intro d ne _; fin_cases c <;> fin_cases d <;> first | contradiction | decide)
    (fun d _ => deferredChallenges.lam d) hj
  outside j out := by
    have miss (c : Fin deferredParams.claims) :
        ¬ ((deferredParams.shape c).witness.offset ≤ j ∧
          j < (deferredParams.shape c).witness.offset + 2 ^ (deferredParams.shape c).witness.vars) :=
      fun h => (out c).elim (not_lt_of_ge h.1) (not_le_of_gt h.2)
    change checkTable deferredParams deferredChallenges j = 0 ∧
      bTable deferredParams (MainLane.inverses deferredParams deferredWitness tau) tau deferredChallenges j = 0 ∧
      sumTable deferredParams deferredChallenges j = 0
    unfold checkTable bTable sumTable
    refine ⟨?_, ?_, ?_⟩ <;> apply Finset.sum_eq_zero <;> intro c _
    · rw [Slice.place, ite_eq_right (miss c), mul_zero]
    · rw [inverseTable]
      split
      · rename_i small
        simp only [MainLane.inverses, Nat.add_comm _ j, Nat.add_mul_mod_self_right,
          Nat.mod_eq_of_lt small, Nat.add_mul_div_right _ _ (pow_pos two_pos _),
          Nat.div_eq_of_lt small, zero_add, dite_eq_left c.isLt]
        rw [ite_eq_right (by rintro ⟨i, _, h⟩; exact miss i h), map_zero, mul_zero]
      · rw [mul_zero]
    · rw [Slice.place, ite_eq_right (miss c), mul_zero]
  outsideInv j out := by
    have miss (c : Fin deferredParams.claims) :
        ¬ ((deferredParams.shape c).witness.offset ≤ j ∧
          j < (deferredParams.shape c).witness.offset + 2 ^ (deferredParams.shape c).witness.vars) :=
      fun h => (out c).elim (not_lt_of_ge h.1) (not_le_of_gt h.2)
    change aTable deferredParams (MainLane.inverses deferredParams deferredWitness tau) deferredChallenges j = 0
    unfold aTable
    apply Finset.sum_eq_zero
    intro k _
    rw [inverseTable]
    split
    · rename_i small
      simp only [MainLane.inverses, Nat.add_comm _ j, Nat.add_mul_mod_self_right,
        Nat.mod_eq_of_lt small, Nat.add_mul_div_right _ _ (pow_pos two_pos _),
        Nat.div_eq_of_lt small, zero_add, dite_eq_left k.isLt]
      rw [ite_eq_right (by rintro ⟨i, _, h⟩; exact miss i h), map_zero, mul_zero]
    · rw [mul_zero]
  dictLen _ := 7
  codes c j := MainLane.codes 3 deferredWitness ((deferredParams.shape c).witness.offset + j)
  scaled _ := deferredScaledDict
  dict_eq := by
    intro c j hj
    have hSmall : (deferredParams.shape c).witness.offset + j < 2 ^ deferredParams.spanVars := by
      fin_cases c <;> simp [deferredParams] at hj ⊢ <;> omega
    have hInside : ∃ c', (deferredParams.shape c').lookup = true ∧
        (deferredParams.shape c').witness.offset ≤ (deferredParams.shape c).witness.offset + j ∧
        (deferredParams.shape c).witness.offset + j <
          (deferredParams.shape c').witness.offset + 2 ^ (deferredParams.shape c').witness.vars :=
      ⟨c, rfl, Nat.le_add_right .., Nat.add_lt_add_left hj _⟩
    have hLt7168 : (deferredParams.shape c).witness.offset + j < 7168 := by
      fin_cases c <;> simp [deferredParams] at hj ⊢ <;> omega
    have hCodeVal : ∃ v < 7, deferredWitness ((deferredParams.shape c).witness.offset + j) = tableValue 3 v := by
      unfold deferredWitness
      split_ifs with h1 h2
      · exact ⟨3, by decide, by simp [tableValue]⟩
      · omega
      · exact ⟨(5 * ((deferredParams.shape c).witness.offset + j) +
            ((deferredParams.shape c).witness.offset + j) / 9 + 1) % 7,
          Nat.mod_lt _ (by decide), rfl⟩
    obtain ⟨v, hv, hWVal⟩ := hCodeVal
    have hCodeEq : MainLane.codes 3 deferredWitness ((deferredParams.shape c).witness.offset + j) = v := by
      rw [MainLane.codes, hWVal, tableValue, sub_add_cancel,
        ZMod.val_natCast_of_lt (by have : v < 7 := hv; unfold ProtogaLattice.Params.v1Modulus; omega)]
    rw [hCodeEq, dictAt, ite_eq_left hv]
    change bTable deferredParams (MainLane.inverses deferredParams deferredWitness tau) tau
      deferredChallenges ((deferredParams.shape c).witness.offset + j) = deferredScaledDict v
    unfold bTable deferredScaledDict
    refine Finset.sum_congr rfl fun k' _ => ?_
    rw [inverseTable, ite_eq_left hSmall]
    simp only [MainLane.inverses, Nat.add_comm _ ((deferredParams.shape c).witness.offset + j),
      Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hSmall,
      Nat.add_mul_div_right _ _ (pow_pos two_pos _), Nat.div_eq_of_lt hSmall, zero_add,
      ite_eq_left hInside, hWVal]
    rw [dite_eq_left (show k'.val < deferredParams.lookups from k'.isLt)]
    change deferredChallenges.psi k' * algebraMap Base E (tau k') *
        algebraMap Base E (1 / (tau k' - tableValue 3 v)) =
      deferredChallenges.psi k' * algebraMap Base E (tau k' * LookupTail.fromCode (tau k') 3 v)
    rw [LookupTail.fromCode, ite_eq_left (by omega), map_mul]
    ring
  deferred := deferredSliceMask
  outsideDeferred := deferredOutsideMask
  deferred_slice := by
    intro c k hk zi zs hdef j hj
    have hCodeZero : ∀ k' : Fin 4, LookupTail.fromCode (tau k') 3 3 = (1 : Base) / tau k' := by
      intro k'; fin_cases k' <;> simp [LookupTail.fromCode, tableValue]
    have hIdxBound : (deferredParams.shape c).witness.offset + (k * 2 ^ 7 + j) < 2 ^ deferredParams.spanVars ∧
        deferredWitness ((deferredParams.shape c).witness.offset + (k * 2 ^ 7 + j)) = 0 ∧
        zi = deferredInvConst ∧ zs = deferredScaledConst := by
      fin_cases c
      · change k < 2 ^ (12 - 7) at hk
        simp [deferredSliceMask, deferredParams] at hdef ⊢
        obtain ⟨hcond, rfl, rfl⟩ := hdef
        refine ⟨by omega, ?_, rfl, rfl⟩
        simp only [deferredWitness]
        rw [ite_eq_left (by omega)]
      · change k < 2 ^ (11 - 7) at hk
        simp [deferredSliceMask, deferredParams] at hdef ⊢
        obtain ⟨hcond, rfl, rfl⟩ := hdef
        refine ⟨by omega, ?_, rfl, rfl⟩
        simp only [deferredWitness]
        rw [ite_eq_left (by omega)]
      · change k < 2 ^ (10 - 7) at hk
        simp [deferredSliceMask, deferredParams] at hdef ⊢
        obtain ⟨rfl, rfl⟩ := hdef
        refine ⟨by omega, ?_, rfl, rfl⟩
        simp only [deferredWitness]
        rw [ite_eq_left (by omega)]
    obtain ⟨hSmall, hW0, rfl, rfl⟩ := hIdxBound
    have hInside : ∃ c', (deferredParams.shape c').lookup = true ∧
        (deferredParams.shape c').witness.offset ≤
          (deferredParams.shape c).witness.offset + (k * 2 ^ 7 + j) ∧
        (deferredParams.shape c).witness.offset + (k * 2 ^ 7 + j) <
          (deferredParams.shape c').witness.offset + 2 ^ (deferredParams.shape c').witness.vars := by
      refine ⟨c, rfl, Nat.le_add_right .., ?_⟩
      fin_cases c <;> simp [deferredParams] at hk ⊢ <;> omega
    have hInv (k' : Fin 4) :
        inverseTable deferredParams (MainLane.inverses deferredParams deferredWitness tau) k'
          ((deferredParams.shape c).witness.offset + (k * 2 ^ 7 + j)) =
          algebraMap Base E (LookupTail.fromCode (tau k') 3 3) := by
      rw [inverseTable, ite_eq_left hSmall, hCodeZero k']
      simp only [MainLane.inverses, Nat.add_comm _ ((deferredParams.shape c).witness.offset + _),
        Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hSmall,
        Nat.add_mul_div_right _ _ (pow_pos two_pos _), Nat.div_eq_of_lt hSmall, zero_add,
        ite_eq_left hInside, hW0, sub_zero]
      rw [dite_eq_left (show k'.val < deferredParams.lookups from k'.isLt)]
      rfl
    refine ⟨?_, ?_, ?_⟩
    · change algebraMap Base E (deferredWitness _) = 0
      rw [hW0, map_zero]
    · change aTable deferredParams (MainLane.inverses deferredParams deferredWitness tau)
        deferredChallenges _ = deferredInvConst
      unfold aTable deferredInvConst
      exact Finset.sum_congr rfl fun k' _ => by rw [hInv k']
    · change bTable deferredParams (MainLane.inverses deferredParams deferredWitness tau) tau
        deferredChallenges _ = deferredScaledConst
      unfold bTable deferredScaledConst
      refine Finset.sum_congr rfl fun k' _ => ?_
      rw [hInv k', map_mul]
      ring
  deferred_outside := by
    intro task htask hdef j hj
    simp only [deferredOutsideMask, Bool.and_eq_true, decide_eq_true_eq] at hdef
    change algebraMap Base E (deferredWitness (task * 2 ^ 7 + j)) = 0
    have hW0 : deferredWitness (task * 2 ^ 7 + j) = 0 := by
      simp only [deferredWitness]
      rw [ite_eq_left (by omega)]
    rw [hW0, map_zero]
  restore p j := Compression.Lib.fold p (deferredTables 1) j
  restore_eq _ _ _ _ _ := rfl

def structuredDeferredTrace : IO Json := do
  let cols := TableRounds.columns 13 deferredTables
  let t := fun k : Fin 6 => fun j : ℕ =>
    if h : j < 2 ^ 13 then cols[k.val][j] else deferredTables k j
  have same : t = deferredTables := by
    funext k j
    simp [t, cols, TableRounds.columns]
  let dLayout : DeferredLayout (Fin 3) 13 t := same.symm ▸ deferredLayoutObj
  have hBlockN : dLayout.blockVars ≤ 13 := by
    have hAux : ∀ {T' : Fin 6 → ℕ → E} (h : deferredTables = T'),
        (h ▸ deferredLayoutObj).blockVars ≤ 13 := by
      rintro _ rfl; decide
    exact hAux same.symm
  let claim := initialSum 13 t
  let prover := deferredMainRefinement dLayout hBlockN (by decide) claim (initialSum_eq 13 t)
  let tape := fun i : Fin 13 => draw 61 i
  -- Cross-check `trackerBindDeferredDispatch` (binned on slice 0 at split = 6, `2^6 = 64`)
  -- against `trackerBind` across all 6 local rounds.
  let ch := deferredChallenges
  let codes0 : ℕ → ℕ := fun j => MainLane.codes 3 deferredWitness j
  let beta0 := ch.beta.take 12
  let c0 : Fin 3 := ⟨0, by decide⟩
  let def0 := fun c => (deferredSliceMask c0 c).map Prod.snd
  let tbl0 := fun j => dictAt 7 deferredScaledDict (codes0 j)
  let mut trD := trackerInitDeferred 6 7 beta0 (ch.xi c0) tbl0 def0
  let mut trR := trackerInit 6 beta0 (ch.xi c0) tbl0
  let mut pre : List E := []
  for i in List.finRange 6 do
    let b := (beta0.drop i.val).headD 0
    let x := tape ⟨i.val, by omega⟩
    trD := trackerBindDeferredDispatch 6 7 7 beta0 codes0 deferredScaledDict def0 pre trD b x
    trR := trackerBind 6 beta0 tbl0 pre trR b x
    unless trD.factor == trR.factor && trD.active == trR.active do
      throw <| IO.userError s!"trackerBindDeferredDispatch mismatch at round {i.val}"
    pre := pre ++ [x]
  let rounds ← trace 4 claim (prover.run tape) [TExpr.prover cols MainRounds.expression] tape
  let dict (scaled : Bool) := cells 7 fun code =>
    ∑ k : Fin 4, ch.psi k * algebraMap Base E
      ((if scaled then tau k else 1) * LookupTail.fromCode (tau k) 3 code)
  let slices := (List.finRange 3).map fun c =>
    let s := deferredParams.shape c
    let defChunks := (List.range (2 ^ (s.witness.vars - 7))).filter fun ck =>
      (deferredSliceMask c ck).isSome
    let sliceSplit := min (s.witness.vars / 2) (7 - 1)
    Json.mkObj [("offset", toJson s.witness.offset), ("vars", toJson s.witness.vars),
      ("split", toJson sliceSplit),
      ("lookup", toJson true), ("xi", toJson (pair (ch.xi c))), ("lambda", toJson (pair (ch.lam c))),
      ("deferred_chunks", toJson defChunks)]
  let outsideDef := (List.range (2 ^ (13 - 7))).filter deferredOutsideMask
  return .mkObj (rounds ++ [("deferred", toJson true), ("block_vars", toJson 7),
    ("bound", 3), ("slices", toJson slices),
    ("outside_deferred_chunks", toJson outsideDef),
    ("beta", pairs (ch.beta.take 12)),
    ("tau", toJson (List.ofFn fun k => (tau k).val)), ("psi", pairs (List.ofFn ch.psi)),
    ("inverse", dict false), ("scaled", dict true),
    ("codes", toJson ((List.range 7168).map (MainLane.codes 3 deferredWitness))),
    ("witness", toJson ((List.range 8192).map fun i => (deferredWitness i).val)),
    ("weights", toJson [cells 8192 (deferredTables 1)]),
    ("witness_value", toJson (pair (mle (List.ofFn tape) (deferredTables 0))))])

end Main

namespace Direct

open DirectFresh

def lane (j : Fin 2) := j == 0

def z (j : Fin 2) (i : ℕ) : Base :=
  if i = 0 then 1 else if lane j && i ≥ 3 then (i % 3 : ℕ) - (1 : Base) else (i + 2 : ℕ)

abbrev Row := List (ℕ × Base)

def applyRow (j : Fin 2) (row : Row) : Base :=
  (row.map fun (col, val) => val * z j col).sum

def row (j : Fin 2) (i : ℕ) : Fin 4 → Row :=
  let a : Row := [(3 + i % 13, 1)]
  let b : Row := [(3 + (5*i + 1) % 13, 1)]
  let s : Row := [(3 + (7*i + 2) % 13, (i + 2 : ℕ))]
  let c := 3 + (3*i + 4) % 13
  let target := applyRow j a * applyRow j b + applyRow j s ^ 7
  ![a, b, [(0, target - z j c), (c, 1)], s]

def T (c : Fin 2 × Option (Fin 5)) (i : ℕ) : Base :=
  let j := c.1
  let mask : Base := if lane j && i ≥ 3 && i < 16 then 1 else 0
  let m := fun k => applyRow j (row j i k)
  c.2.elim mask (if lane j then Fin.cons (mask * z j i) m else Fin.snoc m 0)

def fixture : IO Json := do
  let alpha := fun i : Fin 4 => draw 71 i
  let gamma := draw 73 0
  let beta := draw 79 0
  let r := fun i : Fin 4 => draw 83 i
  let ext := RegisteredLanes.embedTable ∘ T
  let members := List.finRange 2
  let rows := List.range 16
  for j in members do
    for i in rows do
      let v := fun l => T (j, l) i
      unless Reference.laneGate (lane j) v == 0 && Reference.powerGate (lane j) v == 0 do
        throw <| IO.userError s!"unsatisfied CCS or lane at {j.val}, {i}"
  let messages := (directFreshPhaseRefinement lane T alpha gamma beta).run r
  let rounds ← trace 9 0 messages [Reference.prover lane ext alpha gamma beta] r "full_rounds"
  let mut tails := #[]
  let mut claim := (0 : E)
  for i in List.finRange 4 do
    let pre := Fin.take i i.isLt.le r
    let tail := directFreshPhaseSend lane T alpha gamma beta (List.ofFn pre)
    let p := messages i
    unless List.ofFn tail == List.ofFn (Reference.tail lane ext alpha gamma beta (List.ofFn pre)) &&
        Lane.DirectFile.restore tail (alpha i) claim == (List.range 9).map p.coeff do
      throw <| IO.userError s!"quotient mismatch at {i.val}"
    tails := tails.push (pairs (List.ofFn tail))
    claim := p.eval (r i)
  let matrices := members.map fun j => List.ofFn fun k : Fin 4 => rows.flatMap fun i =>
    ((row j i k).filter (·.2 != 0)).map fun (col, val) => [i, col, val.val]
  let columns := members.map fun j => List.ofFn fun k : Fin 6 =>
    rows.map fun i => (T (j, Fin.cases none some k) i).val
  let values := members.map fun j =>
    let value := fun k => mle (List.ofFn r) (ext (j, some k))
    pairs ((if lane j then value 0 else 0) :: List.ofFn fun k => value (Reference.wire (lane j) k))
  return .mkObj (rounds ++ [("m", 2), ("degree", 8), ("state_width", 1),
    ("lane", toJson (members.map lane)), ("matrices", toJson matrices),
    ("assignments", toJson (members.map fun j => rows.map fun i => (z j i).val)), ("T", toJson columns),
    ("alpha", pairs (List.ofFn alpha)), ("gamma", toJson (pair gamma)), ("beta", toJson (pair beta)),
    ("quotient_tails", .arr tails), ("final_values", toJson values)])

end Direct

def theorems : List Name :=
  [``RoundMachine.run_eq_prover, ``Refinement.prefix_correct,
   ``Lane.CompressedArgument.Registered.Inputs.separableKey_file,
   ``Lane.CompressedArgument.Registered.Inputs.structuredMain_file,
   ``Compression.Verifier.trackerInitDeferred_eq,
   ``Compression.Verifier.trackerBindDeferred_eq,
   ``Compression.Verifier.trackerBindDeferredBinned_eq,
   ``Compression.Verifier.trackerBindDeferredDispatch_eq,
   ``Lane.CompressedArgument.Registered.Inputs.structuredDeferred_file,
   ``Lane.CompressedArgument.Registered.Inputs.structuredDeferred_checked,
   ``MainRounds.onlineAll_toSpec,
   ``Lane.CompressedArgument.Registered.Inputs.multiSlice_optimized_file,
   ``DirectFresh.directFreshPhase_agrees, ``DirectFresh.Joint.Registered.phase_file]

end SumcheckVectors

open SumcheckVectors

def main : IO Unit := do
  let data := Json.mkObj [
    ("schema", "pgl-vectors/sumcheck_refinement/v1"),
    ("theorems", toJson (theorems.map toString)),
    ("separable_key_product", ← separable),
    ("structured_main", ← Main.mainTrace false),
    ("structured_tiles", ← Main.mainTrace false true),
    ("structured_deferred", ← Main.structuredDeferredTrace),
    ("multi_slice_deferred", ← Main.mainTrace true),
    ("direct_fresh_phase", ← Direct.fixture)]
  let dir : System.FilePath := "../vectors/sumcheck_refinement"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "vectors.json") (data.compress ++ "\n")
