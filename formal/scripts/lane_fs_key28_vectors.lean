import ProtogaLattice.Proofs.IVC.Scheme.Key28Prover
import Lean.Data.Json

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

def run : IO Unit := do
  let values := [0, 1, Q - 1, Q / 2, Q - Q / 2, 3, Q - 3, 1234567890123456789]
  let cases := (List.range 9).map fun i =>
    let w := (i : ℤ) - 4
    Json.mkObj [("w", toJson w), ("evaluation", toJson (nc w))]
  let (good, bad) ← fixture
  let file := Json.mkObj [
    ("schema", toJson "pgl-vectors/lane_fs_key28/radix7_step/v2"),
    ("radix7_encode_cases", toJson (values.map encoding)),
    ("nc_poly_cases", toJson cases),
    ("step_tags", Json.mkObj [("key28", tags Params.v2Key28 18), ("v1", tags Params.v1 19 0),
      ("toy", tags { Params.v2Key28 with m := 4, ℓn := 2 } 2)]),
    ("honest_step", good), ("reject_cases", toJson bad)]
  let dir : System.FilePath := "../vectors/lane_fs_key28"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "radix7_step.json") (file.pretty ++ "\n")

end Key28Vectors

def main : IO Unit := Key28Vectors.run
