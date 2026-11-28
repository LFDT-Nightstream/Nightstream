import tests.AkitaSchedules
import tests.WasmClassicalBudget

open Lean (Json)
open AkitaSchedules

namespace AkitaQuarticLedger

def integer (j : Json) (path : List String) : Except String ℕ := do
  (← field j path).getNat?

def directBits (d a b : ℕ) : Nat :=
  (Nat.fast_choose d a * Nat.fast_choose (d-a) b).log2 + a + b

def supportBits (config route : Json) (packing : Option ℕ) : Except String ℕ := do
  let a ← integer config ["count_pm1"]
  let b ← integer config ["count_pm2"]
  match route.getObjVal? "L2" with
  | .ok euclidean =>
    let d ← integer euclidean ["table_key", "ring_dimension"]
    unless packing.isNone && [d,a,b] == [64,26,26] do throw "unknown accepted-family certificate"
    return 140
  | .error _ =>
    let d ← integer route ["Linf", "ring_dimension"]
    unless d % 8 == 0 && (packing.getD d) % 8 == 0 do throw "quartic embedding requires 4 to divide d/2"
    return directBits (packing.getD d) a b

def scaledFold (r : Json) : Except String ℕ := do
  let s ← field r ["schedule"]
  let steps ← (← field s ["recursive_folds"]).getArr?
  let mut total := 0
  for step in (← field s ["root"]) :: steps.toList do
    for g in ← (← field step ["params", "groups", "entries"]).getArr? do
      let method ← field g ["opening", "opening_method"]
      let packing := (integer method ["SubringCoefficientPacking", "challenge_subring_dimension"]).toOption
      unless packing.isSome || method == .str "EvaluationTrace" do throw "unknown decoder"
      let bits ← supportBits (← field g ["opening", "fold_challenge_config"])
        (← field g ["profile", "inner", "matrix", "security_route"]) packing
      unless bits ≤ 192 do throw "unsupported scale"
      let n ← integer g ["profile", "blocks", "live_blocks"]
      let c ← integer g ["profile", "group", "num_polynomials"]
      total := total + n*c*2^(192-bits)
  let t ← field s ["terminal"]
  let bits ← supportBits (← field t ["fold_challenge_config"]) (← field t ["inner", "matrix", "security_route"]) none
  unless bits ≤ 192 do throw "unsupported terminal scale"
  return total + (← integer t ["blocks", "live_blocks"])*2^(192-bits)

-- Akita Section 3.2 and equation (20), splitting degree two with coefficient differences at most four.
example : (2^64-59 : ℕ) % 8 = 5 ∧ 2*4^2 < (2^64-59 : ℕ) := by decide

-- Akita (195), (199), (212) and (219).
example :
    let b : ℕ := 2^128
    let q := b+2^64
    let e := (2^64-59)^4
    let fieldScale := 2^192
    let fsNum := (q+1)*(545217029888540672*e + 21940*fieldScale)
    let bindingNum := solverWork q 0 589432422942720 b b * 1966166
    let digestNum := 9*q*q
    10^6*fsNum < 29557*(fieldScale*e) ∧
    10^6*bindingNum < 1918 * (2^168 * 2^168) ∧
    10^6*digestNum < 3516*10*(2^132 * 2^132) ∧
    10^6*digestNum < 450001*10*2*(2^128 * 2^128) ∧
    29557 + 1918 + 450001 < 500000 := by decide

def parseNat (f : List String) (i : ℕ) : Except String ℕ := do
  let some n := (f[i]?).bind String.toNat? | throw s!"missing integer at column {i}"
  return n

def ledger (catalog : Json) (errors prices : List (List String)) : Except String (List String) := do
  unless (← field catalog ["family_name"]) == .str "fp64_quartic_dense_recursive" do throw "wrong challenge profile"
  let width ← match ← integer catalog ["protocol_epoch"] with
    | 6 => pure 32 | 7 => pure 33 | _ => throw "unsupported digest epoch"
  let rows ← (← field catalog ["rows"]).getArr?
  unless (← rows.toList.mapM rootVariables).mergeSort == [[30,26,26],[30,27,26]] do throw "wrong key30 profiles"
  let mut families := []
  let mut maxError : ℚ := 0
  let mut maxTree := 0
  let mut report := []
  for r in rows do
    let some w := (← rootVariables r)[1]? | throw "missing witness"
    let [widthLine] := errors.filter (fun f => f[0]? == some "digest_bytes" && f[1]? == some (toString w))
      | throw "missing runtime digest widths"
    unless (← parseNat widthLine 2) == width do throw "native digest widths disagree with the catalog epoch"
    let [proofLine] := errors.filter (fun f => f[0]? == some "proof_bytes" && f[1]? == some (toString w))
      | throw "missing native Akita proof size"
    unless (← parseNat proofLine 2) == (if width == 33 then 147686 else 147684) do
      throw "native Akita proof size changed"
    let planDigest := if w == 26 then "e7e64a8861a8b3e14078126fd54ba08c22fa6d3796338f3ce6d24425a23733d6"
      else "bbf375978c9a3dde6c683598591a79038a7538ec09c736a273f2c80fc922a3b8"
    unless errors.filter (fun f => f[0]? == some "plan" && f[1]? == some (toString w)) ==
        [["plan", toString w, planDigest]] do throw "wrong scalar challenge plan"
    let counts ← foldCoordinates r
    let tree := 2^counts.length * (counts.map (·+1)).prod
    let fold ← scaledFold r
    let [line] := errors.filter (fun f => f[0]? == some "row" && f[1]? == some (toString w))
      | throw "missing or duplicate Rust row"
    let scalar ← parseNat line 2
    unless fold == (← parseNat line 3) && tree == (← parseNat line 4) && scalar == (if w == 26 then 21940 else 21939) do
      throw "Rust replay disagrees with Lean catalog arithmetic"
    let rowDigest := if w == 26 then "7d33952c80302342afb6bd4c720fd5691d695479e9f7fa194145e3c1ea243108"
      else "2881934733b91ace08e502eace69d138a236e35dce8f1ab9ddab9fabb79b2250"
    let physical := prices.filter fun f => f[1]? == some (toString w) && f[10]? == f[11]?
    unless !physical.isEmpty && physical.length == (← parseNat line 5) do throw "matrix inventory mismatch"
    for (f, i) in physical.zipIdx do
      unless f.length == 16 && f[0]? == some rowDigest && (← parseNat f 2) == i && (← parseNat f 14) == tree &&
          (← parseNat f 15) == physical.length do throw "inconsistent matrix index or geometry"
      unless f[12]? == some "finite" || f[12]? == some "lower_bound" do throw "unpriced matrix"
      let some bits := (f[13]?).bind (fun s => (s.splitOn ".").head?.bind String.toNat?)
        | throw "price missing"
      families := bits :: families
    let error : ℚ := (fold : ℚ)/2^192 + (scalar : ℚ)/(2^64-59)^4
    maxError := max maxError error
    maxTree := max maxTree tree
    report := s!"W{w} fold={fold}/2^192 scalar={scalar}/q^4 tree={tree} matrices={physical.length}" :: report
  let b : ℕ := 2^128
  let q : ℕ := b + 2^64
  let mass := scaledPriceSum 336 families
  let [family] := errors.filter (fun f => f[0]? == some "family") | throw "missing native family sum"
  unless families.length == 116 && mass == (← parseNat family 1) && mass == 1966166 do
    throw "adaptive matrix prices differ from the replay"
  let fs := (q+1 : ℚ)*maxError
  let work := solverWork q 0 maxTree b b
  let binding : ℚ := (work*mass : ℕ)/(2:ℚ)^336
  let digest257 : ℚ := (9*q*q : ℕ)/(10*2*(2:ℚ)^256)
  let digest : ℚ := digest257/128
  let published : ℚ := ((2*(b-b*2/3)*(b*2/3) + (b*2/3)*(b*2/3-1)/2 : ℕ) : ℚ)/(2:ℚ)^256
  unless fs < 1/16 && binding < 1/16 && digest < 1/16 && fs+binding+digest < 34990/1000000 && fs+binding+digest257 < 1/2 && 1/2 < published do
    throw "combined allocation failed"
  let actual := if width == 32 then "published bound exceeds half" else "conditional bound below half"
  let combined ← if width == 33 then WasmClassicalBudget.check (fs+binding+digest) else pure []
  return report.reverse ++ [s!"{width * 8}-bit digests: {actual}, {families.length} views, mass={mass}/2^336"] ++ combined

end AkitaQuarticLedger

def readLedger (catalog replay prices : System.FilePath) : IO (Except String (List String)) := do
  let read := fun p : System.FilePath => do
    return (← IO.FS.readFile p).splitOn "\n" |>.map (·.splitOn "\t")
  let json ← IO.ofExcept <| Lean.Json.parse (← IO.FS.readFile catalog)
  return AkitaQuarticLedger.ledger json (← read replay) (← read prices)

#eval show IO Unit from do
  let dir : System.FilePath := "../../scripts/tests/fixtures/akita-quartic"
  let shipped : System.FilePath := "../../crates/ns-compress/artifacts/key30.aks"
  let prices := dir / "prices.tsv"
  let narrow := dir / "full-budget-narrow.tsv"
  let wide := dir / "full-budget-wide.tsv"
  for (catalog, replay) in [(dir / "key30.aks", narrow), (shipped, wide)] do
    for line in ← IO.ofExcept (← readLedger catalog replay prices) do IO.println line
  unless (← readLedger (dir / "key30.aks") wide prices).toOption.isNone &&
      (← readLedger shipped narrow prices).toOption.isNone do
    throw <| IO.userError "digest-width substitution passed"

def main (args : List String) : IO Unit := do
  let [catalog, replay, prices] := args | throw <| IO.userError "supply quartic key30 catalog, Rust error ledger and matrix prices"
  for line in ← IO.ofExcept (← readLedger catalog replay prices) do IO.println line
