import ProtogaLattice.Proofs.IVC.Scheme.Key28Prover
import ProtogaLattice.Proofs.Folding.Lane.KeyCodec
import ProtogaLattice.Implementation.Export.Vectors.Common

namespace Key28Vectors

open Lean ProtogaLattice ProtogaLattice.Math ProtogaLattice.Exec ProtogaLattice.Exec.Circuit

local notation "Q" => Params.v1Modulus

def encoding (v : ℕ) : Json :=
  let ds := balDigits 7 3 23 (centre (Fin.ofNat Q v))
  let decoded := ds.foldr (fun d a => 7 * a + d) 0
  Json.mkObj [("value", toJson v), ("digits", toJson ds), ("decoded", toJson (ofInt (q := Q) decoded).val)]

def nc (w : ℤ) : ℕ :=
  (ofInt (q := Q) (w * (w^2 - 1) * (w^2 - 4) * (w^2 - 9))).val

def tags (p : Params) (hi : ℕ) (width := 1) : Json :=
  let kh := mergedKh p.bNC p.degCCS
  let tag := fun domain pat =>
    let pair := Duplex.tag (q := Q) domain p.words pat
    toJson [pair.1.val, pair.2.val]
  Json.mkObj [("words", toJson p.words), ("log_m", toJson hi),
    ("step_tag", tag domainLabel (boundedStackStepPattern width 64 p.κ 6 hi kh kh 6 3 1 4)),
    ("acc_tag", tag accDomainLabel (laneAccPattern 64 p.κ 6 hi 4 3 1))]

def reject (name : String) (fields : List (String × Json)) :=
  Json.mkObj (("name", toJson name) :: fields)

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
open ProtogaLattice.Exec.IVC
set_option maxRecDepth 10000
set_option maxHeartbeats 800000

def toy (p : Params) : Key28.Shape 16 2 4 where
  sponge := Duplex.v1
  params := p.words
  dk := ⟨[], compile 256 16 4 [], by decide⟩
  lay := spanLayoutC 4 4 64 23 9 []
  layWords := spanWords 9 []
  b := 4
  L := 64
  T := 27
  idx := binEquiv 6
  bits := Protocols.binBits (by decide : 4 + 2 ≤ 2 ^ 3)
  zw := 4
  app := chainApp.block

local notation "X" => toy (Key28.profile 2)

def stmt (Y : Key28.Shape 16 2 4) : Key28.Statement Y :=
  ⟨Duplex.bytesOfElems ([1,2,3,4] : List (Fin Q)), 0, laneInitAcc, 0, 0⟩

def honest : (X).types.Proof :=
  IVC.Key28.proof X (stmt X) 0 0

def digitProof (d : ℤ) : (X).types.Proof :=
  let π : (X).types.Proof := { (X).zeroProof with
    v1 := fun i => if i.val = 0 then ⟨ofInt d, 0⟩ else 0 }
  let ch := IVC.Key28.challenges X (stmt X) π 0
  let ct := Protocols.eqVal ch.lam (RoK.cube ((X).bits 0)) * π.v1 0
  { π with Y1 := fun i => RqC.ofFn fun j =>
      if j.val = 0 then (if i.val = 0 then ct.re else ct.im) else 0 }

def words (bs : List UInt8) := toJson ((Duplex.elemsOfBytes (q := Q) bs).map Fin.val)

def fields (π : (X).types.Proof) (a : Key28.Advice) :=
  [("proof_words", words (encodeStackProof π)), ("nonces", toJson (List.ofFn fun i => (a i 0).val))]

def rejected (name : String) (π : (X).types.Proof) (a : Key28.Advice)
    (extra : List (String × Json) := []) : IO Json := do
  unless (v2Key28FsCheck X (stmt X) (Key28.encode X π a)).isNone do
    throw (IO.userError name)
  return reject name (extra ++ fields π a)

def digitCase (name : String) (d : ℤ) : IO Json := do
  let π := digitProof d
  let a := IVC.Key28.adviceOf (IVC.Key28.chooseNonces X (stmt X) π)
  rejected name π a [("w", toJson d), ("evaluation", toJson (nc d))]

def fixture : IO (Json × List Json) := do
  let π := honest
  let a := IVC.Key28.adviceOf (IVC.Key28.chooseNonces X (stmt X) π)
  let requests := fun a : Key28.Advice => SamplerContract.requestsWith X a (stmt X) π
  let outs := requests a
  let replace := fun (pos : Fin 4) (value : Fin Q) =>
    IVC.Key28.adviceOf <| IVC.Key28.chooseNoncesWith 12 requests fun i bs =>
      if i = pos then value else IVC.Key28.nonce bs
  let bs := Key28.encode X π a
  let some U := v2Key28FsCheck X (stmt X) bs | throw (IO.userError "honest step")
  let acc := laneAccElems 2 (stmt X).acc
  let good := Json.mkObj (fields π a ++ [
    ("statement", Json.mkObj [("pp", words (stmt X).pp), ("index", toJson 0),
      ("state", toJson (List.ofFn fun j => ((stmt X).state j).val)),
      ("fresh", toJson ((vecElems (stmt X).fresh).map Fin.val))]),
    ("acc", toJson (acc.map Fin.val)),
    ("expected_next_acc", toJson ((laneAccElems 2 U).map Fin.val))])
  let seed := fun i : Fin 4 => drawBytes (outs.getD (12 + i.val) [])
  let some j := (List.finRange 4).find? fun i => q15Passes 27 (boundedNonceDraw (seed i) 256)
    | throw (IO.userError "range isolation")
  let badRange ← rejected "nonce_out_of_range" π (replace j 256)
  let some n := (List.range 256).find? fun n => !q15Passes 27 (boundedNonceDraw (seed 0) (Fin.ofNat Q n))
    | throw (IO.userError "Q15 isolation")
  let badQ ← rejected "forged_q15_challenge" π (replace 0 (Fin.ofNat Q n))
  let badAcc := laneAccElems 2 (laneInitAcc : LaneAccC (RqC Q 64) (Fq2 Q 2) 17 6 2 4 3 1 64)
  let fits := fun (ws : List (Fin Q)) => ws.length == (Key28.profile 2).laneAccElems
  unless decide (Key28.ValidProfile X) && fits acc && !fits badAcc && badAcc.length == acc.length + 64 do
    throw (IO.userError "expected one extra commitment row on the rank-16 profile")
  let ternary := { Params.v2Key28Ternary with m := 4, ℓn := 2 }
  let other := toy ternary
  unless (v2Key28FsCheck other (stmt other) bs).isNone do throw (IO.userError "profile")
  return (good, [badRange, badQ,
    reject "bad_kappa_in_acc" [("actual", toJson 17), ("acc", toJson (badAcc.map Fin.val))],
    reject "wrong_radix_profile" [("profile", tags ternary 2)],
    ← digitCase "digit_plus4_rejected" 4, ← digitCase "digit_minus4_rejected" (-4)])

def headColumn := 9

def spans : List Span := List.replicate 6 .lane ++ [.field]

def rows : List (Row Q) :=
  let v := Lin.var (q := Q)
  [Row.product (v 9) (v 13) (v 1 + v 5), Row.equal (v 10 + v 14) (v 12),
   Row.pow7 (v 13) (v 15), Row.output (v 15) (v 8), Row.equal (v 11) (v 3)]

def circuit : Key28.Shape 16 2 4 :=
  { X with
    dk := ⟨List.replicate 32 0x02, compile 256 16 4 rows, by decide⟩
    lay := spanLayoutC 4 4 64 23 headColumn spans
    layWords := spanWords headColumn spans }

abbrev Assignment := Fin 16 → Fin Q

def assignment (first : Bool) : Assignment :=
  let (a, b) : ℤ × ℤ := if first then (3, -2) else (-2, 3)
  let zs : Vector ℤ 16 := #v[1, -3, 2, -1, 128, -3, 2, -1, 128, -3, a, -1, 1, 2, b, 128]
  fun j => ofInt (zs.get j)

def proverStep : IO Json := do
  let cs := circuit.dk.cs
  let pp := circuit.pp
  let key := withTab₂ circuit.key id
  let witness := fun z : Assignment => withTab (circuit.lay.encodeLaneCBase 7 z) id
  let statement := fun i acc z w =>
    (⟨pp, i, acc, withTab (RqC.commit key w) id, cs.pubOf z⟩ : Key28.Statement circuit)
  let z₀ := assignment true
  let z := assignment false
  unless cs.satC z₀ && cs.satC z do throw (IO.userError "unsatisfied parity CCS")
  let w₀ := witness z₀
  let x₀ := statement 0 laneInitAcc z₀ w₀
  let π₀ := IVC.Key28.proof circuit x₀ 0 w₀
  let a₀ := IVC.Key28.adviceOf (IVC.Key28.chooseNonces circuit x₀ π₀)
  let some acc := v2Key28FsCheck circuit x₀ (Key28.encode circuit π₀ a₀)
    | throw (IO.userError "initial parity fold")
  let ch₀ := IVC.Key28.challenges circuit x₀ π₀ a₀
  let W := withTab (fun j => ch₀.c * w₀ j) id
  let w := witness z
  let x := statement 1 acc z w
  let π := IVC.Key28.proof circuit x W w
  let a := IVC.Key28.adviceOf (IVC.Key28.chooseNonces circuit x π)
  let some next := v2Key28FsCheck circuit x (Key28.encode circuit π a)
    | throw (IO.userError "second parity fold")
  let ch := IVC.Key28.challenges circuit x π a
  let P := laneHonestClaimsCBase 7 circuit.b circuit.lay circuit.idx circuit.bits cs x.state acc W w
  let g := (P.sc ch.α ch.βlo ch.γ).run.msgs ch.ρ 0
  let round := (List.range 9).map fun i =>
    let y := g.eval (Fq2.ofBase (Fin.ofNat Q i))
    [y.re.val, y.im.val]
  let values := fun z : Assignment => toJson (List.ofFn fun j => (z j).val)
  return Json.mkObj (fields π a ++ [
    ("log_m", toJson 2), ("seed", toJson (Export.hex circuit.dk.seed)),
    ("ccs", Export.Fs.appJson cs), ("state_width", toJson cs.w), ("head", toJson headColumn),
    ("spans", toJson (spans.map fun s => if s == .lane then "lane" else "field")),
    ("initial_z", values z₀), ("z", values z),
    ("initial_proof_words", words (encodeStackProof π₀)),
    ("initial_nonces", toJson (List.ofFn fun i => (a₀ i 0).val)),
    ("statement", Json.mkObj [("pp", words pp), ("index", toJson x.index),
      ("state", toJson (List.ofFn fun j => (x.state j).val)),
      ("fresh", toJson ((vecElems x.fresh).map Fin.val))]),
    ("acc", toJson ((laneAccElems 2 acc).map Fin.val)),
    ("acc_witness", toJson ((vecElems W).map Fin.val)),
    ("fresh_witness", toJson ((vecElems w).map Fin.val)),
    ("first_round", toJson round),
    ("expected_next_acc", toJson ((laneAccElems 2 next).map Fin.val))])

def laneDigits (width : ℕ) (v : Fin Q) : List ℤ :=
  let lay := spanLayoutC 1 1 64 width 1 [.field]
  let w := lay.encodeLaneCBase 7 (fun j => if j.val = 0 then 1 else v) 0
  (List.ofFn fun t => centre (w.coeff t)).take width

def edgeCases (width : ℕ) : List Json :=
  let reach := balReach 7 3 width
  let inputs : List ℤ := [0, 1, -1, 3, -3, reach, -reach, reach + 1, -reach - 1, ↑(Q / 2), -↑(Q / 2)]
  inputs.eraseDups.map fun input =>
    let v := ofInt (q := Q) input
    Json.mkObj [("width", toJson width), ("input", toJson (toString input)), ("value", toJson v.val),
      ("digits", toJson (laneDigits width v)), ("low_digits", toJson ((laneDigits 23 v).take width)),
      ("outside", toJson (if |centre v| > reach then 1 else 0))]

def array32 {α : Type} (xs : List α) : LaneKey.Array32 α :=
  ⟨Fin.ofNat _ xs.length, fun i => xs.get ⟨i.val, lt_of_lt_of_le i.isLt (Nat.mod_le ..)⟩⟩

def summary : LaneKey.Summary :=
  let cs := circuit.dk.cs
  let terms := cs.terms.map fun (coeff, mats) => (coeff, array32 (mats.map fun l => Fin.ofNat _ l.val))
  ⟨4, array32 terms, Fin.ofNat _ cs.w, fun l =>
    array32 (((cs.mats l).filter fun c => cs.isPub c.col).map fun c =>
      (Fin.ofNat _ c.row.val, Fin.ofNat _ c.col.val, c.val))⟩

def decodedFields (k : LaneKey.Key) : Json :=
  let terms := List.ofFn fun i =>
    let (coeff, mats) := k.summary.2.1.2 i
    Json.mkObj [("coeff", toJson coeff.val), ("mats", toJson (List.ofFn fun j => (mats.2 j).val))]
  let matrices := List.ofFn fun l =>
    let cells := k.summary.2.2.2 l
    List.ofFn fun j =>
      let (row, col, val) := cells.2 j
      Json.mkObj [("row", toJson row.val), ("col", toJson col.val), ("val", toJson val.val)]
  Json.mkObj [("kappa", toJson k.kappa.val), ("nc_b", toJson k.ncB.val),
    ("max_folds", toJson k.maxFolds.val), ("op_bound", toJson k.opBound.val),
    ("log_m", toJson k.ell1.val), ("log_cols", toJson k.ellz.val),
    ("s", toJson k.summary.1.val), ("state_width", toJson k.summary.2.2.1.val),
    ("terms", toJson terms), ("public_cells", toJson matrices),
    ("pp", toJson (List.ofFn fun i => (k.pp i).val))]

def laneKey (bound : LaneKey.U64) : LaneKey.Key :=
  ⟨16, 4, 64, bound, 2, 4, summary, circuit.ppElems⟩

def codecCase (protocol : LaneKey.Protocol) (bound : LaneKey.U64) : IO Json := do
  let bs := LaneKey.encode protocol (laneKey bound)
  let some decoded := LaneKey.decode protocol bs | throw (IO.userError "LaneKey decode")
  let compact := protocol = .compact
  unless LaneKey.encode protocol decoded == bs &&
      (LaneKey.decode (if compact then .full else .compact) bs).isNone do
    throw (IO.userError "LaneKey protocol or round trip")
  return Json.mkObj [("version", toJson (bs.getD 4 0).toNat),
    ("protocol", toJson (if compact then "compact" else "full")),
    ("hex", toJson (Export.hex bs)), ("decoded", decodedFields decoded)]

def laneKeyRejectCases : IO (List Json) := do
  let key := laneKey 27
  let full := LaneKey.encode .full key
  let cases := [
    ("bad_magic", full.set 0 0),
    ("wrong_kind", full.set 3 12),
    ("version_0", full.set 4 0),
    ("version_5", full.set 4 5),
    ("bad_op_bound_v3", LaneKey.encode .full (laneKey 42)),
    ("bad_op_bound_v4", LaneKey.encode .compact (laneKey 0)),
    ("truncated", full.dropLast),
    ("trailing_byte", full ++ [0]),
    ("non_canonical_word", full.take (full.length - 8) ++ wordBytes 8 Q),
    ("bad_kappa_0", LaneKey.encode .full { key with kappa := 0 }),
    ("bad_kappa_18", LaneKey.encode .full { key with kappa := 18 }),
    ("bad_nc_b_3", LaneKey.encode .full { key with ncB := 3 })]
  cases.mapM fun (name, bs) => do
    unless (LaneKey.decode .full bs).isNone && (LaneKey.decode .compact bs).isNone do
      throw (IO.userError name)
    return reject name [("hex", toJson (Export.hex bs))]

def theorems : List String :=
  ["ProtogaLattice.Protocols.eval_ncPoly",
   "ProtogaLattice.Exec.sum_balDigit",
   "ProtogaLattice.Exec.Septenary.septenary_balDigits",
   "ProtogaLattice.Exec.LaneLayoutC.coeff_encodeLaneCBase_lane",
   "ProtogaLattice.Exec.LaneLayoutC.decodeLaneCBase_encodeLaneCBase",
   "ProtogaLattice.Exec.LaneLayoutC.infNorm_encodeLaneCBase_le",
   "ProtogaLattice.Exec.RqC.toRq_commit",
   "ProtogaLattice.Exec.toSpec_laneScCBase",
   "ProtogaLattice.Exec.toSpec_laneHonestClaimsCBase",
   "ProtogaLattice.Exec.toLaneAcc_laneOut_honestBase",
   "ProtogaLattice.Exec.laneFsProof_msgs",
   "ProtogaLattice.Exec.Circuit.q15Passes_iff",
   "ProtogaLattice.Exec.Circuit.Key28.decode_encode",
   "ProtogaLattice.Exec.Circuit.Key28.passes_iff",
   "ProtogaLattice.Exec.Circuit.v2Key28FsVerify_bound",
   "ProtogaLattice.Exec.LaneKey.decode_encode",
   "ProtogaLattice.Exec.LaneKey.canonical",
   "ProtogaLattice.Exec.LaneKey.disjoint"]

def run : IO Unit := do
  let values := [0, 1, Q - 1, Q / 2, Q - Q / 2, 3, Q - 3, 1234567890123456789]
  let cases := (List.range 9).map fun i =>
    let w := (i : ℤ) - 4
    Json.mkObj [("w", toJson w), ("evaluation", toJson (nc w))]
  let (good, bad) ← fixture
  let keys ← [(.full, 128), (.compact, 128), (.full, 27), (.compact, 27)].mapM
    fun (p, bound) => codecCase p bound
  let file := Json.mkObj [
    ("theorems", toJson theorems),
    ("encode_lane_edge_cases", toJson ([1, 22, 23].flatMap edgeCases)),
    ("lane_key_codec_cases", toJson keys),
    ("lane_key_reject_cases", toJson (← laneKeyRejectCases)),
    ("schema", toJson "pgl-vectors/lane_fs_key28/radix7_step/v2"),
    ("radix7_encode_cases", toJson (values.map encoding)),
    ("nc_poly_cases", toJson cases),
    ("step_tags", Json.mkObj [("key28", tags Params.v2Key28 18), ("v1", tags Params.v1 19 0),
      ("toy", tags { Params.v2Key28 with m := 4, ℓn := 2 } 2)]),
    ("prover_step", ← proverStep), ("honest_step", good), ("reject_cases", toJson bad)]
  let dir : System.FilePath := "../vectors/lane_fs_key28"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "radix7_step.json") (file.pretty ++ "\n")

end Key28Vectors

def main : IO Unit := Key28Vectors.run
