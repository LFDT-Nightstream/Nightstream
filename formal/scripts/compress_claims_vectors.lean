import ProtogaLattice.Proofs.Folding.Lane.Key28Checks
import ProtogaLattice.Implementation.Export.Vectors.LaneFsVectors

open Lean ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open ProtogaLattice.Compression
open Export.Fs (fq2 fq2s felts rings appJson)
open Key28Checks (Named claimCheck freshCheckFor freshValue colWeightZero evalKTerm)
open CompressedArgument (E)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance high] Circuit.neZero_64

namespace ClaimsVectors

local notation "Q" => Params.v1Modulus
abbrev R := RqC Q 64
abbrev Point := Fin 8 → E
abbrev Acc (κ : ℕ) := LaneAccC R E κ 6 2 4 3 1 64
abbrev Witness := Fin 4 → R
abbrev Claims := Vector R 10

private def theorems : List Name :=
  [``Key28Checks.claimCheck_iff, ``Key28Checks.freshCheckFor_iff, ``Key28Checks.colWeightZero_eq,
   ``Compress.Lane.claimCheck_honestBase, ``Compress.Lane.freshCheck_honestBase,
   ``Compress.Lane.toLaneAcc_G_zero, ``toRq_laneValCBase, ``mulCoordC_eq,
   ``Algebra.rowPoint_spec, ``Algebra.lanes_eq_split, ``Algebra.weightAt_spec,
   ``Algebra.key_sum, ``Algebra.claim_difference, ``Verifier.sum_sub_claimed,
   ``Key28Checks.evalKTerm_eq, ``Verifier.equations_split, ``Verifier.mle_weightTable,
   ``Verifier.matrixPass_spec]

def extSeed (i : ℕ) : E := ⟨Fin.ofNat Q (i+2), Fin.ofNat Q (3*i+1)⟩
def point {n : ℕ} (seed : ℕ) (i : Fin n) := extSeed (seed + i.val)
def rowCase (n : ℕ) (ω : E) : IO Json := do
  let p := Algebra.rowPoint n ω
  let scale := Algebra.rowScale n ω
  let scaled := (List.range (2^n)).map fun i => Lib.eqAt p i * scale
  unless scale == 0 || scaled == (List.range (2^n)).map (ω ^ ·) do
    throw (IO.userError "rowPoint identity")
  return Json.mkObj [("row_vars", toJson n), ("omega", fq2 ω), ("point", fq2s p),
    ("scale", fq2 scale), ("accept", toJson (scale != 0)), ("scaled", fq2s scaled)]

structure Profile where
  rank : ℕ
  rowVars : ℕ
  radix : ℕ
  digits : ℕ
  b : ℕ

def profiles : List Profile := [⟨17,5,3,41,2⟩, ⟨16,4,7,23,4⟩]
def Profile.layout (p : Profile) := spanLayoutC 3 4 64 p.digits 7 []
def assignment : Fin 8 → Fin Q := ![1,2,3,5,7,11,13,0]
def state : Fin 2 → Fin Q := ![2,3]

def app : FqCCS Q 256 8 4 where
  w := 1
  terms := (Circuit.compileCells 256 8 1 ([] : List (Circuit.Row Q))).terms
  mats := fun m =>
    let rows := (List.finRange 4).flatMap fun i =>
      let y := Fin.ofNat 256 i.val
      (![ [⟨y,0,2⟩, ⟨y,1,1⟩, ⟨y,3,1⟩], [⟨y,0,1⟩, ⟨y,2,1⟩, ⟨y,4,1⟩],
          [⟨y,0,89⟩, ⟨y,5,1⟩], [⟨y,0,-12⟩, ⟨y,6,1⟩] ] : Fin 4 → List (FqCell Q 256 8)) m
    rows ++ if m = 0 then
      ((List.range 18).map fun i => ⟨Fin.ofNat 256 (7 + 9*i), 0, Fin.ofNat Q (i+1)⟩) ++
        [⟨193, 4, -1⟩, ⟨193, 5, 17⟩]
    else []

def keyWord (i j h : ℕ) : Fin Q := Fin.ofNat Q (5 + i*17 + j*31 + h*h + i*h)
def key {κ : ℕ} (i : Fin κ) (j : Fin 4) : R := RqC.ofFn fun h => keyWord i j h
def sampleRing (i : ℕ) : R := RqC.ofFn fun h => Fin.ofNat Q (i + 7*h.val)
def runWitness : Witness := fun j => RqC.ofFn fun h =>
  (Fin.ofNat Q ((h.val + 3*j.val) % 5)) - 2

def constant (r : Point) := colWeightZero app (Lib.eqAt (List.ofFn r))

def claims (p : Profile) (r : Point) (u : R) (w : Witness) : Claims :=
  Vector.ofFn (laneValCBase (ℓ₀ := 6) (ℓ₁ := 2) (ℓz := 3) p.radix p.layout app r u w)

def pair (x : Claims) (l : Fin 5) : Fin 2 → R := Protocols.claimOf (s := 4) (ν := 2) x.get l

def named (r : Point) (x : Claims) : Vector (Fin 64 → E) 5 :=
  let low := eqLoC (N := 64) (binEquiv 6) (fun i => r (Fin.castAdd 2 i))
  let k := Vector.ofFn (mulCoordC low (pair x 0))
  Vector.ofFn (Fin.cases (liftCoeff k.get) fun m => liftCoeff (pair x m.succ))

def namedJson (v : Named) := toJson (List.ofFn fun l => fq2s (List.ofFn (v l)))

def edit (v : Named) (l : Fin 5) (h : Fin 64) : Named :=
  Function.update v l (Function.update (v l) h (v l h + 1))

def bits := Protocols.binBits (by decide : 4 + 2 ≤ 2^3)

def accumulator (p : Profile) : Acc p.rank :=
  let a : Acc p.rank := {
    cm := RqC.commit key runWitness, r := point 4, lam := point 15, μ0 := extSeed 20
    K := fun m => point (31 + 64*m.val), Y := fun i => sampleRing (11+i.val)
    β := fun _ => sampleRing 23, e := 0, u := sampleRing 29 }
  let rows := Vector.ofFn (laneRowsCBase (ℓz := 3) p.radix p.layout (binEquiv 6) bits app a runWitness)
  { a with e := ∑ i : Fin 2, Relations.pow a.β i * rows.get i }

def checks (cases : List (String × Bool)) : IO Json := do
  for (label, accept) in cases do
    unless accept == (label == "honest") do throw (IO.userError s!"unexpected result for {label}")
  return toJson (cases.map fun (label, accept) =>
    Json.mkObj [("mutation", toJson label), ("accept", toJson accept)])

def claimCase (p : Profile) : IO Json := do
  let a := accumulator p
  let c := (Vector.ofFn (constant a.r)).get
  let x := claims p a.r 0 runWitness
  let v := (named a.r x).get
  let test := claimCheck a c
  let cases ← checks [
    ("honest", test v), ("eval_k", test (edit v 0 0)), ("eval_a", test (edit v 2 47)),
    ("x0", test (Function.update v 0 (liftCoeff (pair x 0)))),
    ("e", claimCheck { a with e := a.e + 1 } c v),
    ("u", claimCheck { a with u := a.u + 1 } c v)]
  return Json.mkObj [("kappa", toJson p.rank), ("acc", Export.LaneFs.accJson a),
    ("scale", fq2 (Compress.Lane.laneScale (ℓ₀ := 6) bits a)),
    ("constant", fq2s (List.ofFn c)), ("witness", rings (List.ofFn runWitness)),
    ("carried", rings (claims p a.r a.u runWitness).toList),
    ("at_zero", rings x.toList), ("named", namedJson v), ("checks", cases)]

def freshCase (p : Profile) : IO Json := do
  let r : Point := point 51
  let alpha : Point := point 63
  let gamma := extSeed 83
  let c := (Vector.ofFn (constant r)).get
  let offset := fun (st : Fin 2 → Fin Q) m => c m + pubValC (ℓn := 8) (ℓz := 3) app st r m
  let w := (Vector.ofFn (p.layout.encodeLaneCBase p.radix assignment)).get
  let x := claims p r 0 w
  let v := (named r x).get
  let value := freshValue (z := 3) p.b app alpha gamma r (offset state) v
  let test := freshCheckFor (z := 3) p.b app alpha gamma r
  let cases ← checks [
    ("honest", test value (offset state) v), ("value", test (value+1) (offset state) v),
    ("eval_k", test value (offset state) (edit v 0 0)),
    ("eval_a", test value (offset state) (edit v 3 0)),
    ("state", test value (offset (Function.update state 0 (state 0 + 1))) v)]
  return Json.mkObj [("kappa", toJson p.rank), ("state", felts (List.ofFn state)),
    ("alpha", fq2s (List.ofFn alpha)), ("gamma", fq2 gamma), ("rho", fq2s (List.ofFn r)),
    ("constant", fq2s (List.ofFn c)), ("witness", rings (List.ofFn w)),
    ("carried", rings (claims p r 1 w).toList),
    ("at_zero", rings x.toList), ("named", namedJson v), ("value", fq2 value), ("checks", cases)]

def relation (p : Profile) : Verifier.Factored E where
  rows := 256
  columns := 256
  ratio := p.radix
  start c := (spanPlace p.digits 7 [] c).1
  width c := (spanPlace p.digits 7 [] c).2
  entries m y := (app.mats (Fin.ofNat 4 m)).filterMap fun cell =>
    if cell.row.val == y && cell.col.val > 2 then some (cell.col.val, Fq2.ofBase cell.val)
    else none

def Profile.bound (p : Profile) := 128 * (p.b - 1)

def params (p : Profile) : Verifier.Params E E where
  claims := 3
  shape c := ⟨4, ⟨256*c.val, 8⟩, 0, c == 0, p.bound, ⟨1024, Key28Schedule.countVars p.bound⟩⟩
  witnessVars := 11
  spanVars := 8
  lookups := 4
  laneVars := 6
  rows := p.rank
  rowVars := p.rowVars
  keyBlockVars := 3
  key i j h := Fq2.ofBase (keyWord i j h)
  matrices := 4
  matrixForm _ := (relation p).matrices.form 64

def tau : Fin 4 → E := ![1009,1013,1019,1021]
def draws (p : Profile) : Verifier.Challenges (params p) :=
  ((extSeed 127, extSeed 131, extSeed 137, 0),
    point 139, (point 149, point 157), point 167)

def stmt (p : Profile) : Verifier.Statement (params p) := fun c =>
  let r : Point := point (![4,51,97] c)
  let witness := Vector.ofFn (if c.val == 0 then runWitness else
    p.layout.encodeLaneCBase p.radix assignment)
  let w := witness.get
  let cm := Vector.ofFn (RqC.commit (key (κ := p.rank)) w)
  let v := (named r (claims p r 0 w)).get
  { commitment := fun i h => if hi : i < p.rank then
      Fq2.ofBase ((cm.get ⟨i, hi⟩).coeff (Fin.ofNat 64 h)) else 0
    publicInput := fun _ => 0
    point := List.ofFn r
    evalK := fun h => v 0 (Fin.ofNat 64 h)
    evalA := fun m h => v (Fin.ofNat 4 m).succ (Fin.ofNat 64 h) }

def useJson (u : Algebra.Use E) : Json :=
  Json.mkObj [("coefficient", fq2 u.coefficient), ("point", fq2s u.point), ("blocks", toJson u.blocks)]

def values (n : ℕ) (f : ℕ → E) := fq2s ((List.range n).map f)

def keyCase (p : Profile) : IO Json := do
  let P := params p
  let ch := draws p
  let st := (Vector.ofFn (stmt p)).get
  let rho := List.ofFn (point (n := 11) 181)
  let zeta := List.ofFn (point (n := 9) 199)
  let form := Verifier.laneForm P ch rho
  let batch := Verifier.uses P ch rho
  let distinct : Fin 3 → Algebra.Use E := fun c =>
    ⟨extSeed (211 + c.val), List.ofFn (point (n := 2) (223 + 2*c.val)), 4 - c.val⟩
  let terms := fun (uses : Fin 3 → Algebra.Use E) => List.ofFn fun c =>
    evalKTerm form ch.omega (uses c) (st c).point p.rank
  let folded := Algebra.folded 64 p.rank P.key ch.omega
  let matrix := Verifier.matrixPass P (fun _ => relation p) (fun _ => 0) st ch rho
  let closed := Verifier.closedPart P st tau ch rho
  let keyPart := Verifier.keyTrue P ch rho
  let forms := Vector.ofFn fun c : Fin 3 => Vector.ofFn fun m : Fin 4 =>
    Vector.ofFn fun x : Fin 256 => P.matrixForm c (st c).point m (x.val / 64) (x.val % 64)
  let cached := { P with matrixForm := fun c _ m j h =>
    (((forms.get c).get (Fin.ofNat 4 m)).get (Fin.ofNat 256 (64*j+h))) }
  let g := (Vector.ofFn fun x : Fin 2048 => Verifier.weightTable cached st tau ch x.val)
  let total := Lib.mle rho (fun x => g.get (Fin.ofNat 2048 x))
  unless total == keyPart + matrix + closed do throw (IO.userError "weight table decomposition")
  let keyFields := fun (uses : Fin 3 → Algebra.Use E) => Json.mkObj [
    ("uses", toJson (List.ofFn fun c => useJson (uses c))),
    ("block_weights", values 4 (Algebra.blockWeight uses)),
    ("key_weight", fq2 (Algebra.weightAt 64 6 form uses zeta)),
    ("eval_k_terms", fq2s (terms uses))]
  return Json.mkObj [
    ("kappa", toJson p.rank), ("row_vars", toJson p.rowVars),
    ("key", rings (rowMajor (key (κ := p.rank)))), ("bound", toJson p.bound),
    ("omega", fq2 ch.omega), ("delta", fq2 ch.delta), ("mu", fq2 ch.mu),
    ("taus", felts (List.ofFn fun i => (tau i).re)), ("psi", fq2s (List.ofFn ch.psi)),
    ("xi", fq2s (List.ofFn ch.xi)), ("lambda", fq2s (List.ofFn ch.lam)),
    ("beta", fq2s ch.beta), ("rho", fq2s rho), ("zeta", fq2s zeta),
    ("points", toJson (List.ofFn fun c => fq2s (st c).point)),
    ("lane_form", values 64 form), ("distinct", keyFields distinct), ("batch", keyFields batch),
    ("folded", values 256 folded), ("key_part", fq2 keyPart), ("matrix_pass", fq2 matrix),
    ("closed_part", fq2 closed), ("claimed_sum", fq2 (Verifier.claimedSum P st ch : E)),
    ("g", fq2s g.toList), ("g_at_rho", fq2 total)]

def emit : IO Unit := do
  let omegas : List E := [0, 1, extSeed 3, extSeed 19, -1, 2296021864060584341,
    ⟨0,17298733141679259386⟩]
  let rows ← [4,5].flatMapM fun n => omegas.mapM (rowCase n)
  let running ← profiles.mapM claimCase
  let fresh ← profiles.mapM freshCase
  let weights ← profiles.mapM keyCase
  let data := Json.mkObj [
    ("schema", toJson "pgl-vectors/compress_claims/v1"),
    ("theorems", toJson (theorems.map toString)), ("app", appJson (ℓn := 8) (ℓz := 3) app),
    ("assignment", felts (List.ofFn assignment)), ("row_point_cases", toJson rows),
    ("claim_check_cases", toJson running), ("fresh_check_cases", toJson fresh),
    ("key_weight_cases", toJson weights)]
  let dir : System.FilePath := "../vectors/compress_claims"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "claims.json") (data.compress ++ "\n")

end ClaimsVectors

def main : IO Unit := ClaimsVectors.emit
