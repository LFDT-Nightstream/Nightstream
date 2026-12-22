import ProtogaLattice.Proofs.FPrime.Key28Circuit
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

def tags (p : Params) (hi : ℕ) : Json :=
  let kh := mergedKh p.bNC p.degCCS
  let tag := fun domain pat =>
    let pair := Duplex.tag (q := Q) domain p.words pat
    toJson [pair.1.val, pair.2.val]
  Json.mkObj [("words", toJson p.words), ("log_m", toJson hi),
    ("step_tag", tag domainLabel (stackStepPattern 64 p.κ 6 hi kh kh 6 3 1 4)),
    ("acc_tag", tag accDomainLabel (laneAccPattern 64 p.κ 6 hi 4 3 1))]

def reject (name : String) (fields : List (String × Json)) :=
  Json.mkObj (("name", toJson name) :: fields)

def highNorm : IO Json := do
  let seed := List.replicate 5 (0 : Fin Q)
  let c : RqC Q 64 := challengeOfDraw (boundedNonceDraw (drawBytes seed) 1)
  let sq := eval32SqQ15 fun j => centre (c.coeff j)
  let some k := (List.finRange 32).find? fun j => sq j > (q15ThresholdSq 27 : ℤ)
    | throw (IO.userError "expected Q15 rejection")
  return reject "forged_q15_challenge" [("seed", toJson (seed.map Fin.val)), ("nonce", toJson 1),
    ("root", toJson k.val), ("square", toJson (sq k))]

def run : IO Unit := do
  let values := [0, 1, Q - 1, Q / 2, Q - Q / 2, 3, Q - 3, 1234567890123456789]
  let cases := (List.range 9).map fun i =>
    let w := (i : ℤ) - 4
    Json.mkObj [("w", toJson w), ("evaluation", toJson (nc w))]
  let bad ← highNorm
  let file := Json.mkObj [
    ("schema", toJson "pgl-vectors/lane_fs_key28/radix7_step/v1"),
    ("radix7_encode_cases", toJson (values.map encoding)),
    ("nc_poly_cases", toJson cases),
    ("step_tags", Json.mkObj [("key28", tags Params.v2Key28 18), ("v1", tags Params.v1 19),
      ("toy", tags { Params.v2Key28 with m := 4, ℓn := 2 } 2)]),
    ("reject_cases", toJson [
      reject "digit_plus4_rejected" [("w", toJson 4), ("evaluation", toJson (nc 4))],
      reject "digit_minus4_rejected" [("w", toJson (-4 : ℤ)), ("evaluation", toJson (nc (-4)))],
      reject "bad_kappa_in_acc" [("expected", toJson Params.v2Key28.κ), ("actual", toJson Params.v1.κ)],
      bad, reject "wrong_radix_profile" [("profile", tags Params.v2Key28Ternary 18)]])]
  let dir : System.FilePath := "../vectors/lane_fs_key28"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "radix7_step.json") (file.pretty ++ "\n")

end Key28Vectors

def main : IO Unit := Key28Vectors.run
