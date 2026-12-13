import NightstreamFPrime.Spec.Compression.Akita.Key20Opening
import NightstreamFPrime.Spec.Compression.Akita.Key30
import NightstreamFPrime.Spec.Compression.Akita.Rows
import NightstreamFPrime.Spec.Compression.Akita.Shapes

/-! W24 schedule fields adapted from SuperNeo #296, `68b0b0d`, tests/AkitaSchedules.lean. -/

namespace AkitaSchedules

open Lean (Json)
open NightstreamFPrime.Spec.Compression.Akita

def field (value : Json) (path : List String) : Except String Json :=
  path.foldlM (·.getObjVal? ·) value

def nat (value : Json) (path : List String) : Except String ℕ := do (← field value path).getNat?

def named {α : Type} (value : Json) (names : List (String × α)) : Except String α :=
  match names.find? (value == .str ·.1) with
  | some (_, found) => pure found
  | none => throw s!"{value} is not one of {names.map (·.1)}"

def group (value : Json) : Except String Group := do
  let method ← field value ["opening", "opening_method"]
  let route ← field value ["profile", "inner", "matrix", "security_route"]
  return {
    setup := !(← value.getObjVal? "setup_natural_len").isNull
    opening := ← (fun _ => Opening.packing) <$> method.getObjVal? "SubringCoefficientPacking" <|>
      named method [("EvaluationTrace", .trace)]
    norm := ← (fun _ => Norm.coefficient) <$> route.getObjVal? "Linf" <|>
      (fun _ => Norm.euclidean) <$> route.getObjVal? "L2" }

def level (value : Json) : Except String Level := do
  return {
    groups := (← (← (← field value ["params", "groups", "entries"]).getArr?).mapM group).toList
    compressed := ← named (← field value ["params", "payload_mode"])
      [("Compressed", true), ("Raw", false)]
    ringCheck := ← named (← field value ["params", "ring_relation_mode"])
      [("QuotientLift", RingCheck.quotientLift), ("ReducedEvaluation", .quotientFree)]
    chunks := ← nat value ["params", "witness_chunk", "num_chunks"]
    source := ← nat value ["input_witness_len"]
    target := ← nat value ["output_witness_len"] }

def row (value : Json) : Except String Row := do
  let folds ← (← field value ["schedule", "recursive_folds"]).getArr?
  return {
    levels := ← ((← field value ["schedule", "root"]) :: folds.toList).mapM level
    terminal := ← nat value ["schedule", "terminal", "input_witness_len"] }

/-- The numbers of a shape and of an opening descriptor in the fields of a group, with the widths
of `A` and `B`. -/
def numbers (S : Shape) (O : Descriptor) : List ℕ :=
  [S.innerDegree, S.outerDegree, S.blocks, S.blockLength, S.sourceBase, S.sourceDigits,
    S.innerRank, S.openingBase, S.openingDigits, S.certifiedBase, S.outerRank, S.slices,
    S.blockLength * S.sourceDigits, S.sliceLength * S.innerRank * S.ratio * S.openingDigits,
    O.challengeMass, O.responseBase, O.responseDigits]

/-- The ring degree of `A` and the numbers of its norm route in the fields of an inner matrix:
the bound of the coefficient route, or `S_max`, the count of the coordinates of the direct norm
check and the squared bound of the Euclidean route. -/
def route (inner : Json) : Except String (ℕ × List ℕ) := do
  let route ← field inner ["matrix", "security_route"]
  match route.getObjVal? "Linf" with
  | .ok linf => return (← nat linf ["ring_dimension"], [← nat linf ["coeff_linf_bound"]])
  | .error _ =>
      let l2 ← route.getObjVal? "L2"
      return (← nat l2 ["table_key", "ring_dimension"], [← nat l2 ["response_l2_sq_cap"],
        ← nat l2 ["norm_proof_shape", "Direct", "physical_response_len"],
        ← nat l2 ["table_key", "collision_l2_sq"]])

/-- The fields of a group for `numbers`, the count of its variables and the numbers of its norm
route. -/
def groupNumbers (group : Json) : Except String (List ℕ × ℕ × List ℕ) := do
  let key ← group.getObjVal? "profile"
  let outer := ["outer", "matrix", "sis_table_key"]
  let challenge := ["opening", "fold_challenge_config"]
  let (degree, norm) ← route (← key.getObjVal? "inner")
  return ([degree,
      ← nat key (outer ++ ["ring_dimension"]),
      ← nat key ["blocks", "live_blocks"],
      ← nat key ["blocks", "positions_per_block"],
      2 ^ (← nat key ["inner", "digits", "log_basis"]),
      ← nat key ["inner", "digits", "num_digits"],
      ← nat key ["inner", "matrix", "output_rank"],
      2 ^ (← nat key ["outer", "digits", "log_basis"]),
      ← nat key ["outer", "digits", "num_digits"],
      (← nat key (outer ++ ["coeff_linf_bound"])) + 1,
      ← nat key ["outer", "matrix", "output_rank"],
      ← nat key ["outer_slice_count"],
      ← nat key ["inner", "matrix", "input_width"],
      ← nat key ["outer", "matrix", "input_width"],
      (← nat group (challenge ++ ["count_pm1"])) + 2 * (← nat group (challenge ++ ["count_pm2"])),
      2 ^ (← nat group ["opening", "log_basis_open"]),
      ← nat group ["opening", "num_digits_fold"]],
    ← nat key ["group", "num_vars"], norm)

def compressed (params : Json) : Except String Bool := do
  named (← params.getObjVal? "payload_mode") [("Compressed", true), ("Raw", false)]

/-- The numbers of the Euclidean route in the fields of `route`. The file has the squared bound
`64·Γ²·S_max` of the Module-SIS instance of `A` as the next power of two. -/
def squared (norm : Key20.Squared) : List ℕ :=
  [norm.limit, 2 ^ norm.vars, 2 ^ Nat.clog 2 (64 * norm.operator ^ 2 * norm.limit)]

/-- The numbers of a group of a level: the pair `(n₁, n₂)` of its challenge family, `numbers`,
the ring degree of its fold challenges, the degree, the rank and the certified base of `D`, the
compression of the payloads of `B` and `D`, the count of variables of a table with its cells, and
the numbers of its norm route. -/
def entry (family : ℕ × ℕ) (S : Shape) (O : OpeningShape S) (fold : Descriptor)
    (norm : Option Key20.Squared) : List ℕ :=
  family.1 :: family.2 :: numbers S fold ++ [O.carrierDegree, O.openDegree, O.openRank, S.certifiedBase,
    S.chain.isSome.toNat, O.chain.isSome.toNat,
    Nat.clog 2 (S.blocks * S.blockLength * S.innerDegree)] ++
    (norm.map squared).getD [fold.innerBound S]

/-- The count of the columns of `D` for a group. -/
def columns (S : Shape) (O : OpeningShape S) : ℕ := S.blocks * O.subcolumns * S.openingDigits

/-- The count of cells of the next witness of a level with quotients: the end `quotientRoom` of
the witness of Akita (76) in the model, and then the zeros of the last alignment of the Akita code
(revision `d50f700f`, `crates/akita-params/src/witness.rs` and `witness/tail.rs`), to a multiple
of `align`. -/
def aligned (room align : ℕ) : ℕ := (room + align - 1) / align * align

/-- The least ring degree of the rows of a fold before its compression rows: the block of the
alignments of the Akita code before the compression digits, and the last alignment of a level
with one group. -/
def block {S : Shape} (O : OpeningShape S) : ℕ :=
  min (min O.carrierDegree S.innerDegree) (min S.outerDegree O.openDegree)

/-- The last alignment of a level with two groups or more in the Akita code: the largest `d_A` of
the groups. -/
def groupsAlign {n : ℕ} (B : Batch (Fin n)) : ℕ :=
  (List.finRange n).foldr (fun g most => max most (B.shape g).innerDegree) 0

/-- The numbers of a terminal in the fields of `fileTerminal`. -/
def terminalNumbers (family : ℕ × ℕ) (S : Shape) (norm : Key20.Squared) : List ℕ :=
  [family.1, family.2, S.blocks, S.blockLength, S.sourceBase, S.sourceDigits, S.innerRank,
    S.innerDegree, S.blockLength * S.sourceDigits] ++ squared norm

/-- The counts `count_pm1` and `count_pm2` of a challenge family of the file. -/
def fileFamily (config : Json) : Except String (List ℕ) := do
  return [← nat config ["count_pm1"], ← nat config ["count_pm2"]]

/-- The fields of a group of a level for `entry`. The fold challenges of a level with evaluation
trace are in the ring of `A`. -/
def fileEntry (params group : Json) : Except String (List ℕ) := do
  let (shape, vars, norm) ← groupNumbers group
  let family ← fileFamily (← field group ["opening", "fold_challenge_config"])
  let method ← field group ["opening", "opening_method"]
  let matrix := ["open_matrix", "sis_table_key"]
  let payload := (← compressed params).toNat
  return family ++ shape ++ [
    ← nat method ["SubringCoefficientPacking", "challenge_subring_dimension"] <|>
      pure (shape.headD 0),
    ← nat params (matrix ++ ["ring_dimension"]),
    ← nat params ["open_matrix", "output_rank"],
    (← nat params (matrix ++ ["coeff_linf_bound"])) + 1,
    payload, payload, vars] ++ norm

/-- The count of rows of the relation matrix of a level in the Akita code
(`relation_matrix_row_count`): for each group the consistency row, the rows of `A` and the rows
of `B` of each slice, then the rows of `D`, and at a level with compression digits two rows for
each group and two rows for `D`. -/
def fileRows (params : Json) : Except String ℕ := do
  let groups ← (← field params ["groups", "entries"]).getArr?
  let each ← groups.toList.mapM fun group => do
    return 1 + (← nat group ["profile", "inner", "matrix", "output_rank"]) +
      (← nat group ["profile", "outer_slice_count"]) *
        (← nat group ["profile", "outer", "matrix", "output_rank"])
  return each.sum + (← nat params ["open_matrix", "output_rank"]) +
    (if ← compressed params then 2 * (groups.size + 1) else 0)

/-- The fields of the levels of a schedule for `tower`. The count of variables of a level is that
of the last group of the next level, which is the group of its witness, and for the last level it
is the least count for the cells of the terminal. The count `s_rel` is the least count for the
rows and the opening row (`relation_row_index_num_vars`). -/
def fileTower (schedule : Json) : Except String (List (List (List ℕ) × List ℕ)) := do
  let folds := (← (← schedule.getObjVal? "recursive_folds").getArr?).toList
  let vars ← folds.mapM fun fold => do
    let groups ← (← field fold ["params", "groups", "entries"]).getArr?
    nat (← (groups.back?.map pure).getD (throw "no group")) ["profile", "group", "num_vars"]
  let last := Nat.clog 2 (← nat schedule ["terminal", "input_witness_len"])
  (((← schedule.getObjVal? "root") :: folds).zip (vars ++ [last])).mapM fun (level, next) => do
    let params ← level.getObjVal? "params"
    let groups ← (← field params ["groups", "entries"]).getArr?
    let rows ← fileRows params
    return (← groups.toList.mapM (fileEntry params),
      [← nat params ["open_matrix", "input_width"], ← nat level ["output_witness_len"], next,
        rows, Nat.clog 2 (rows + 1)])

/-- The fields of a terminal for `terminal`. -/
def fileTerminal (value : Json) : Except String (List ℕ) := do
  let inner ← value.getObjVal? "inner"
  let (degree, norm) ← route inner
  return (← fileFamily (← value.getObjVal? "fold_challenge_config")) ++
    [← nat value ["blocks", "live_blocks"], ← nat value ["blocks", "positions_per_block"],
    2 ^ (← nat inner ["digits", "log_basis"]), ← nat inner ["digits", "num_digits"],
    ← nat inner ["matrix", "output_rank"], degree, ← nat inner ["matrix", "input_width"]] ++ norm


end AkitaSchedules
