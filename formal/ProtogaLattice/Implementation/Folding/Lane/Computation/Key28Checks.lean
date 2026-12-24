import ProtogaLattice.Implementation.Circuits.Rows.Cells
import ProtogaLattice.Implementation.Compression.Files.Key28VerifiedFile

/-!
# Pure executable checks for key28 kind-15 proof replay

Extracts the pure row-weight, named-check, radix-7 digit-weight, sparse matrix, histogram, and `passingExec` computations used by the key28 proof replay executable.
-/

namespace ProtogaLattice.Exec.IVC.Lane.Key28Checks

open ProtogaLattice.Compression
open CompressedArgument Key28File Key28Transcript
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance high] Circuit.neZero_64

local notation "Q" => ProtogaLattice.Params.v1Modulus

abbrev Named := Fin 5 → Fin 64 → E
abbrev CCS := FqCCS Q (2^24) (2^17) 4

set_option compiler.extract_closed false in
open Circuit in
@[macro_inline] def pinnedRows : List (Row Q) :=
  let B := chainApp.block
  let h8 : 4 + 4 < 2^17 := by decide
  let shape := v2Key28LaneBase h8 ScheduledFile.pinnedSeed B B.fields
  let ops := Key28.ops shape
  let columns := (Key28.slot shape).width + width ops
  assemble (rows ops) (laneZiColumn shape) columns B

open Circuit in
/-- In `linkedCCS`, `Row.shift 9` leaves only constants in columns 0–8 of the assembled rows.
The eight `linkRows` supply the public columns. -/
def publicAndConstantCCS (rs : List (Row Q)) : { cs : CCS // cs.w = 4 } :=
  let constants : List (Row Q) := rs.map fun r =>
    ⟨.ofConst r.a.const, .ofConst r.b.const, .ofConst r.c.const, .ofConst r.s.const⟩
  ⟨compileCells (2^24) (2^17) 4 (linkRows 4 ++ constants.map (Row.shift 9)), rfl⟩

local instance : Inhabited E := ⟨0⟩

def eqTable {n : ℕ} (r : Fin n → E) : Array E := (eqVec r).toArray

def eqVal (table : Array E) (i : ℕ) : E := table[i]!

def rowWeights (r : Fin 24 → E) : Array E × Array E :=
  (eqTable (fun i : Fin 12 => r (Fin.castAdd 12 i)),
   eqTable (fun i : Fin 12 => r (Fin.natAdd 12 i)))

def weightAt (tables : Array E × Array E) (y : ℕ) : E :=
  eqVal tables.1 (y % tables.1.size) * eqVal tables.2 (y / tables.1.size)

def colWeightZero {rows cols : ℕ} (cs : FqCCS Q rows cols 4) (weight : ℕ → E) (m : Fin 4) : E :=
  (cs.mats m).foldl (fun acc c =>
    if c.col.val == 0 then acc + weight c.row.val * Fq2.ofBase c.val else acc) 0

def freshValue {n z : ℕ} (b : ℕ) (cs : FqCCS Q (2^n) (2^z) 4)
    (alpha : Fin n → E) (gamma : E) (rho : Fin n → E)
    (offset : Fin 4 → E) (named : Named) : E :=
  let nc := ((rangeList b).map fun a : ℤ => named 0 0 - (a : E)).prod
  let combined := combineC (ℓn := n) (ℓz := z) cs fun m => named m.succ 0 + offset m
  Lib.eqEval (List.ofFn alpha) (List.ofFn rho) * (nc + gamma * combined)

def freshCheckFor {n z : ℕ} (b : ℕ) (cs : FqCCS Q (2^n) (2^z) 4)
    (alpha : Fin n → E) (gamma : E) (rho : Fin n → E) (value : E)
    (offset : Fin 4 → E) (named : Named) : Bool :=
  value == freshValue b cs alpha gamma rho offset named

def freshCheck (cs : CCS) (d : FreshDraws24) (value : E)
    (offset : Fin 4 → E) (named : Named) : Bool :=
  freshCheckFor 4 cs d.alpha d.gamma d.rho value offset named

def claimCheck {κ n : ℕ} (acc : LaneAccC (RqC Q 64) E κ 6 n 4 3 1 64)
    (constant : Fin 4 → E) (named : Named) : Bool :=
  let bits := ProtogaLattice.Protocols.binBits (by decide : 4 + 2 ≤ 2^3)
  let g := Compress.Lane.laneScale (ℓ₀ := 6) (ℓ₁ := n) bits acc
  let cf := laneCfOfC (binEquiv 6) (fun i => acc.r (Fin.castAdd n i)) acc.μ0 acc.K
  let mult : Fin 5 → Fin 64 → E := Fin.cases (Compress.Lane.scaleRead (ℓ₀ := 6) g)
    (fun m => stackCfC bits cf acc.lam m.succ)
  let lanes : Named := Fin.cases (named 0) fun m h =>
    named m.succ h + constant m * Fq2.ofBase (acc.u.coeff h)
  let claims := fun (l : Fin 5) (a : Fin 2) => RqC.ofFn fun h => (lanes l h).coord a
  decide ((∑ a : Fin 2, ProtogaLattice.Relations.pow acc.β a *
    ((∑ l, mulCoordC (mult l) (claims l) a) - acc.Y a)) = acc.e)

structure NamedChecks where
  running : Named → Bool
  fresh : Named → Bool
  rowWeight : ℕ → E

def namedChecks (rs : List (Circuit.Row Q)) (s : Statement) (pp : State) (part : Part s.steps)
    (d : FreshDraws24) (freshFinal : E) (runUse freshUse : Algebra.Use E) : NamedChecks :=
  let ⟨cs, hw⟩ := publicAndConstantCCS rs
  let acc := part.running
  let runWeights := rowWeights acc.r
  let freshWeights := rowWeights d.rho
  let constant := Vector.ofFn (colWeightZero cs (weightAt runWeights))
  let inputs := Fin.append part.input (key28StateHash pp s.steps s.z0 s.zn acc)
  let offset := Vector.ofFn fun m =>
    colWeightZero cs (weightAt freshWeights) m +
      pubValC (ℓn := 24) (ℓz := 17) cs (fun i => inputs (i.cast (by rw [hw]))) d.rho m
  { running := claimCheck acc constant.get
    fresh := freshCheck cs d freshFinal offset.get
    rowWeight := fun y =>
      runUse.coefficient * weightAt runWeights y + freshUse.coefficient * weightAt freshWeights y }

def digitWeights (point : Fin 18 → E) (form : ℕ → E) : Array E :=
  let blocks := eqVec point
  let lanes := Array.ofFn fun h : Fin 64 => Algebra.conjugate 64 form h
  let window := fun t => Array.ofFn fun h : Fin 64 =>
    Verifier.window 64 (7 : E) (fun j => lanes[j]!) 23 t h
  let lo := window 0
  let hi := window 1
  let spans := Circuit.chainApp.block.fields
  Array.ofFn fun c : Fin (Circuit.v2Key28LaneFirstColumn + spans.length) =>
    let (start, width) := spanPlace 23 Circuit.v2Key28LaneFirstColumn spans c
    let k := start / 64
    let h := start % 64
    if c.val ≤ 8 then 0 else
      blocks[k]! * lo[h]! + if h + width ≤ 64 then 0 else blocks[k+1]! * hi[h]!

open Circuit in
def matrixRows (rs : List (Row Q)) (first : ℕ) (digits : Array E)
    (omega : E) (rowWeight : ℕ → E) : E := Id.run do
  let eval := fun f : Lin Q => f.terms.foldl (fun total (c, v) =>
    total + Fq2.ofBase v * digits[c]!) (0 : E)
  let mut total : E := 0
  for r in rs, y in [first:first + rs.length] do
    let row := eval r.a + omega * (eval r.b + omega * (eval r.c + omega * eval r.s))
    total := total + rowWeight y * row
  return total

/-- `Verifier.matrixPass` for the shared key28 block point, applying `Row.shift 9` to the digit table. -/
def matrixPart (rs : List (Circuit.Row Q)) (point : Fin 18 → E) (form : ℕ → E)
    (omega : E) (rowWeight : ℕ → E) : E :=
  let digits := digitWeights point form
  omega ^ 17 * (matrixRows (Circuit.linkRows 4) 0 digits omega rowWeight +
    matrixRows rs 8 (digits.extract 9 digits.size) omega rowWeight)

def evalKTerm (form : ℕ → E) (omega : E) (claim : Algebra.Use E) (point : List E) (κ : ℕ := 16) : E :=
  let conjugate := Algebra.conjugate 64 (Lib.eqAt (point.take 6))
  let row := ∑ h ∈ Finset.range 64, form h * (omega ^ κ * conjugate h)
  claim.coefficient * row * Algebra.prefixEquality claim.point claim.blocks (point.drop 6)

inductive Failure where
  | lookup | blockPoint | runningClaim | freshClaim

def histogramTerm (counts : Verifier.Slice) (bound : ℕ) (rho : List E)
    (lambda : E) (psi tau : Fin 4 → E) : Except Failure E := do
  let mut total : E := 0
  for v in [0:2 * bound + 1] do
    let value : E := Verifier.tableValue bound v
    if (List.ofFn tau).contains value then throw .lookup
    let weight := -(lambda * ∑ i, psi i / (tau i - value))
    total := total + Lib.eqAt (rho.take counts.vars) v * weight
  return counts.selector rho * total

/-- Rust `compress::claimed_sum` for key28 (`κ = 16`, 5 named families). -/
def claimedSum {k span : ℕ} {st : Fin k → Statement}
    (f : File st)
    (d : Draws k (claimCount (CompressedPrefix.Statement.steps ∘ st)) span f.main.1.val f.keyRounds.1.val) : E :=
  let ns := CompressedPrefix.Statement.steps ∘ st
  let target := fun (i : Fin (claimCount ns)) =>
    let (c, running) := claimAt ns i
    let cm := if running then (f.parts c).running.cm else (f.parts c).commitment
    let rows := List.ofFn fun row : Fin 16 =>
      roundValue (fun j : Fin 64 => ⟨(cm row).coeff j, 0⟩) d.delta
    let named := List.ofFn fun family : Fin 5 => roundValue (f.named i family) d.delta
    UPoly.eval d.omega ⟨rows ++ named⟩
  UPoly.eval d.mu ⟨List.ofFn target⟩ + (List.ofFn d.psi).sum *
    (List.ofFn fun i => if (claimAt ns i).2 then d.xi i else 0).sum

abbrev twoStep (z0 zn : State) : Fin 1 → Statement := fun _ => ⟨2, z0, zn⟩

abbrev steps : Fin 1 → ℕ := fun _ => 2
def running : Fin (claimCount steps) := ⟨0, by decide⟩
def fresh : Fin (claimCount steps) := ⟨1, by decide⟩

variable {z0 zn : State} (rf : ReplayedFile (twoStep z0 zn))

def freshRounds : Option E := checkRounds (rf.file.fresh 0) (rf.draws.fresh 0).rho 0

def mainRounds (sum : E) : Option E := checkRounds rf.file.main.2 rf.draws.rho sum

def keyRounds : Option E := checkRounds rf.file.keyRounds.2 rf.draws.zeta rf.file.keyPart

def laneForm : ℕ → E :=
  Algebra.lanes 64 rf.draws.delta (Lib.eqAt ((List.ofFn rf.draws.rho).take 6))

def uses (i : Fin (claimCount steps)) : Algebra.Use E :=
  let layout := Key28Schedule.placedLayout rf.row steps
  let rho := List.ofFn rf.draws.rho
  let w := layout.witness i
  { coefficient := rf.draws.mu ^ i.val * w.selector rho
    point := (rho.take w.vars).drop 6
    blocks := 2 ^ layout.keyBlockVars }

def rowScale : E := Algebra.rowScale 4 rf.draws.omega

def keyWeight : E :=
  Algebra.weightAt 64 6 (laneForm rf) (uses rf) (List.ofFn rf.draws.zeta)

def keyExpected (scale weight : E) : E := scale * rf.file.keyValue * weight

def tauE (i : Fin 4) : E := ⟨rf.draws.tau i, 0⟩

def closedPart : Except Failure E := do
  let form := laneForm rf
  let runningRow := evalKTerm form rf.draws.omega (uses rf running) (List.ofFn (rf.file.parts 0).running.r)
  let freshRow := evalKTerm form rf.draws.omega (uses rf fresh) (List.ofFn (rf.draws.fresh 0).rho)
  let counts := (Key28Schedule.placedLayout rf.row steps).counts running
  let histogram ← histogramTerm counts ((steps 0 - 1) * 384) (List.ofFn rf.draws.rho)
    (rf.draws.lambda running) rf.draws.psi (tauE rf)
  return runningRow + freshRow + histogram

set_option compiler.extract_closed false in
def checkClaimsAndComputeMatrix (pp : State) (freshFinal : E) : Except Failure (NamedChecks × E) := do
  let runUse := uses rf running
  let freshUse := uses rf fresh
  unless runUse.point.length == 18 do throw .blockPoint
  let rs := pinnedRows
  let checks := namedChecks rs (twoStep z0 zn 0) pp (rf.file.parts 0) (rf.draws.fresh 0)
    freshFinal runUse freshUse
  unless checks.running (rf.file.named running) do throw .runningClaim
  unless checks.fresh (rf.file.named fresh) do throw .freshClaim
  let matrix := matrixPart rs (pointFn 18 runUse.point) (laneForm rf) rf.draws.omega checks.rowWeight
  return (checks, matrix)

def mainExpected (matrix closed : E) : E :=
  let layout := Key28Schedule.placedLayout rf.row steps
  let rho := List.ofFn rf.draws.rho
  let low := (rho.drop layout.spanVars).foldl (fun acc coord => acc * (1 - coord)) 1
  let w := layout.witness running
  let sel := w.selector rho
  let eq := Lib.eqEval ((List.ofFn rf.draws.beta).take w.vars) (rho.take w.vars)
  let checkTerm := rf.draws.xi running * eq * sel
  let sumTerm := rf.draws.lambda running * sel
  rf.file.mainFinal rf.draws.psi (tauE rf) low checkTerm sumTerm matrix closed

def openingRequests (key : Bytes) : Fin 3 → OpeningRequest :=
  let span := Key28Schedule.tableSpan (List.ofFn steps)
  rf.file.openings key (Algebra.rowPoint 4 rf.draws.omega) (List.ofFn rf.draws.rho)
    (List.ofFn rf.draws.zeta) rf.draws.column span (rf.row.2 - span - 2)

/-- Check a replayed two-step chain with the registered public parameters `pp`.
The caller checks the key, framing, replay and joint opening separately. -/
def passingExec (pp : State) : Bool :=
  (freshRounds rf).any fun freshFinal =>
    (mainRounds rf (claimedSum rf.file rf.draws)).any fun mainFinal =>
      (keyRounds rf).any fun keyFinal =>
        let scale := rowScale rf
        scale != 0 && keyFinal == keyExpected rf scale (keyWeight rf) &&
          (closedPart rf).toOption.any fun closed =>
            (checkClaimsAndComputeMatrix rf pp freshFinal).toOption.any fun (_, matrix) =>
              mainFinal == mainExpected rf matrix closed

end ProtogaLattice.Exec.IVC.Lane.Key28Checks
