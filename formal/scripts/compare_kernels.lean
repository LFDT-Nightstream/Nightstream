import ProtogaLattice.Proofs.Compression.Transcript.ScheduledProver
import ProtogaLattice.Proofs.Folding.Pair
import ProtogaLattice.Proofs.Folding.Lane.FourPoint
import ProtogaLattice.Proofs.Folding.Merged.Sumcheck
import ProtogaLattice.Proofs.Folding.Range.Sumcheck
import ProtogaLattice.Proofs.Compression.Fresh.Direct.PairFile
import ProtogaLattice.Proofs.Compression.Argument.FreshRounds
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SplitFile
import ProtogaLattice.Proofs.Compression.Verifier.CachedAggregate

/-! # Compare executable prover kernels with their references on identical inputs -/

open Lean ProtogaLattice ProtogaLattice.Params ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Lib

attribute [local instance] Circuit.fact_nonSquare_v1

abbrev E := Fq2 v1Modulus 2

/-- Force the output before the second clock read. The caller checks it outside the interval. -/
@[noinline] def timed {α β : Type} (run : α → β) (input : α) : IO (Nat × β) := do
  let start ← IO.monoNanosNow
  let values := run input
  return ((← IO.monoNanosNow) - start, values)

def compareRuns {α β : Type} [BEq β] (labels : List (String × Json)) (reps : Nat)
    (t : α) (reference : α → β) (variants : List (String × (α → β))) : IO Unit := do
  let expected := reference t
  let runs := (("dense", reference) :: variants).toArray
  let mut times := Array.replicate runs.size (#[] : Array Nat)
  for r in [:reps+1] do
    for j in [:runs.size] do
      let i := (r + j) % runs.size
      if h : i < runs.size then
        let (name, run) := runs[i]
        let (elapsed, actual) ← timed run t
        unless actual == expected do throw <| IO.userError s!"{name} disagrees with dense evaluation"
        if r > 0 then times := times.modify i (·.push elapsed)
  let results := runs.zipWith (fun (name, _) samples =>
    Json.mkObj [("name", toJson name), ("median_ns", toJson (samples.qsort (· < ·))[reps / 2]!)]) times
  IO.println (Json.mkObj (labels ++ [("repetitions", toJson reps), ("results", toJson results)])).compress

def challenge (i : Nat) : E :=
  ⟨Fin.ofNat _ ((i + 3)^9), Fin.ofNat _ ((i + 13)^11)⟩

def readColumn (v : Array E) (i : Nat) : E := v[i]?.getD 0

namespace Gate

structure Inputs where
  pairs : Nat
  h : Nat → E
  a : Nat → E
  b : Nat → E
  c : Nat → E
  s : Nat → E
  plan : Split.Schedule

def synthetic (pairs stride : Nat) : Inputs :=
  let column := fun seed => Array.ofFn fun i : Fin (2 * pairs) => challenge (i.val + seed)
  let active := fun i => i % stride == 0
  let powers := column 17
  ⟨pairs, readColumn (column 3), readColumn (column 5), readColumn (column 7),
    readColumn (column 11), fun i => if active (i / 2) then readColumn powers i else 0,
    { power := active }⟩

def dense (t : Inputs) : List E :=
  (List.range 8).map (Split.denseSample t.pairs t.h t.a t.b t.c t.s)

def singlePass (t : Inputs) (plan : Split.Schedule) : List E :=
  let values := Split.prepare t.pairs t.h t.a t.b t.c t.s plan
  (List.range 8).map values.eval

def compare (t : Inputs) (reps : Nat) (source : String) : IO Unit := do
  let count := (List.range t.pairs).countP t.plan.power
  compareRuns [("kernel", "gate"), ("input", toJson source), ("pairs", toJson t.pairs),
    ("power_pairs", toJson count)] reps t dense
    [("split", fun t => singlePass t {}), ("sparse", fun t => singlePass t t.plan)]

end Gate

namespace Compact

/-- DR-035's compact package, as checked by vectors/lane_package_check.py. -/
def load (stem : String) : IO ByteArray := do
  let child ← IO.Process.spawn { cmd := "xz", args := #["-dc", s!"../vectors/lane_package_v2/{stem}.bin.xz"],
                                  stdout := .piped }
  let bytes ← child.stdout.readBinToEnd
  unless (← child.wait) == 0 && bytes.size % 8 == 0 do
    throw <| IO.userError s!"cannot read {stem}"
  return bytes

def word (b : ByteArray) (i : Nat) : Nat :=
  (b.extract (8 * i) (8 * i + 8)).toUInt64LE!.toNat

/-- The first 2^17 rows contain all used rows of the compact base step and its application.
Keep the support of the fourth matrix independent of the assignment. -/
def gates : IO Gate.Inputs := do
  let assignment ← load "assignment"
  let z := Array.ofFn fun i : Fin (assignment.size / 8) => Fin.ofNat v1Modulus (word assignment i)
  let rows := 2^17
  let mut wires := Array.replicate 4 (Array.replicate rows (0 : Fin v1Modulus))
  let mut power := Array.replicate (rows / 2) false
  for stem in ["ccs", "region"] do
    let data ← load stem
    let mut pos := 0
    if stem == "ccs" then
      let header := [2^25, 2^17, 4, 3, 1, 2, 0, 1, v1Modulus - 1, 1, 2, 1, 7] ++ List.replicate 7 3
      unless (List.range header.length).map (word data) == header do
        throw <| IO.userError "unexpected compact gate layout"
      pos := header.length
    for m in [:4] do
      let mut v := wires[m]!
      wires := wires.set! m #[]
      let cells := word data pos
      pos := pos + 1
      for _ in [:cells] do
        let i := word data pos
        let j := word data (pos + 1)
        let c := Fin.ofNat v1Modulus (word data (pos + 2))
        unless i < rows && j < z.size do throw <| IO.userError "cell outside compact workload"
        v := v.modify i (· + c * z[j]!)
        if m == 3 then power := power.set! (i / 2) true
        pos := pos + 3
      wires := wires.set! m v
    unless pos + (if stem == "ccs" then 1 else 0) == data.size / 8 do
      throw <| IO.userError s!"unexpected {stem} length"
  let #[a, b, c, s] := wires | throw <| IO.userError "expected four matrices"
  for i in [:rows] do
    unless a[i]! * b[i]! - c[i]! + s[i]! ^ 7 == 0 do throw <| IO.userError s!"invalid row {i}"
  let weights := eqVec fun i : Fin 16 => challenge (i.val + 1)
  let base := fun (v : Array (Fin v1Modulus)) (i : Nat) => (Fq2.ofBase (v[i]?.getD 0) : E)
  return ⟨rows / 2, readColumn weights.toArray, base a, base b, base c, base s,
    { power := fun i => power[i]?.getD false }⟩

end Compact

namespace Direct

def dense (n : Nat) (t : Gate.Inputs) : Vector (Vector E 9) n :=
  let alpha := List.ofFn fun i : Fin n => challenge i
  let path := List.ofFn fun i : Fin n => challenge (n + i)
  Vector.ofFn fun i =>
    let point := path.take i.val
    let suffix := alpha.drop (i.val + 1)
    let gate := Split.denseSample (2 ^ suffix.length) (eqAt suffix)
      (fold point t.a) (fold point t.b) (fold point t.c) (fold point t.s)
    let p := Split.interpolate (Vector.ofFn fun x : Fin 9 =>
      eqEval alpha (point ++ [(x.val : E)]) * gate x.val)
    Vector.ofFn fun x : Fin 9 => p.coeff x.val

def reference (n : Nat) (t : Gate.Inputs) : Vector (Vector E 9) n :=
  let T := fun j : Fin 1 × Option (Fin 5) => j.2.elim (fun _ => 0) ![t.a, t.b, t.c, t.s, fun _ => 0]
  let prover := Reference.prover (fun _ => false) T (fun i : Fin n => challenge i) 1 1
  let msgs := prover.msgs (fun i => challenge (n + i))
  Vector.ofFn fun i =>
    let p := msgs i
    Vector.ofFn fun j => p.coeff j.val

def sparse (n : Nat) (t : Gate.Inputs) : Vector (Vector E 9) n :=
  let T := fun j : Fin 1 × Option (Fin 5) => j.2.elim (fun _ => 0) ![t.a, t.b, t.c, t.s, fun _ => 0]
  Split.messages (fun _ => false) T (fun i : Fin n => challenge i) 1 1
    (fun i => challenge (n + i)) (fun _ => t.plan)

def compare (n reps : Nat) : IO Unit := do
  let t := Gate.synthetic (2 ^ (n - 1)) 8
  compareRuns [("kernel", "direct"), ("variables", toJson n)] reps t (dense n) [("reference", reference n), ("sparse", sparse n)]

end Direct

namespace Lookup

open ProtogaLattice.Compression.Verifier

def compare (n reps : Nat) : IO Unit := do
  let size := 2 ^ n
  let bits := n / 2
  let beta := List.ofFn fun i : Fin n => challenge i
  let draws := fun i : Fin n => challenge (n + i)
  let shape : Shape := ⟨1, ⟨0, n⟩, 0, true, 1, ⟨size, 2⟩⟩
  let codes := fun i => if i < size / 2 then i % 3 else 1
  let witness := fun i => (codes i : E) - 1
  let window : LookupTail.Window := ⟨bits, 0, 2 ^ (n - bits)⟩
  let tail := window.select shape witness codes
  let xi := challenge (2*n)
  let lam := challenge (2*n+1)
  let inv := fun i => challenge (2*n+2+codes i)
  let scaled := fun i => challenge (2*n+5+codes i)
  let tables : Fin 6 → Nat → E :=
    ![witness, challenge, fun i => xi * eqAt beta i, inv, scaled, fun _ => lam]
  let data := Vector.ofFn fun j : Fin 6 => Array.ofFn fun i : Fin size => tables j i
  let T := fun j : Fin 6 => readColumn data[j.val]
  let path := List.ofFn draws
  let pack := fun (f : List E → E → E) =>
    Vector.ofFn fun i : Fin n => MainRounds.cubicData (f (path.take i.val))
  let dense := fun t => pack (MainRounds.dense t n)
  let split := fun t =>
    pack (MainRounds.sample t n shape.witness tail bits beta xi lam (inv (size/2)))
  let cached := fun t =>
    MainRounds.cached t n shape.witness tail bits beta xi lam (inv (size/2)) draws
  let table := fun t =>
    let msgs := TableRounds.messages n 3 t MainRounds.expression draws
    Vector.ofFn fun i => Vector.ofFn (msgs i)
  compareRuns [("kernel", "lookup"), ("variables", toJson n),
    ("deferred_chunks", toJson tail.count)] reps T dense [("split", split), ("cached", cached), ("table", table)]

end Lookup

namespace ReplaySmoke

open ProtogaLattice.Exec.IVC.Lane

private def send (fast : Bool) (n : ℕ) : DirectFile.Fresh.Send n :=
  let t := Gate.synthetic (2^n / 2) 2
  let table := fun p : Fin 1 × Option (Fin 5) => fun i =>
    match p.2 with
    | none => t.h i
    | some j => match j.val with
      | 0 => t.a i
      | 1 => t.b i
      | 2 => t.a i * t.b i + t.s i ^ 7
      | _ => t.s i
  if fast then fun α γ β past => (Split.tail (fun _ => false) table α γ β past (fun _ => t.plan)).get
  else Reference.tail (fun _ => false) table

/-- Exercise the transcript handoff between groups with different numbers of rounds. -/
def check : IO Unit := do
  let groups := [2, 3]
  let p : DirectFile.Profile := ⟨groups, 2, 0⟩
  let empty : CompressedArgument.Blob := ⟨0, ⟨[], rfl⟩⟩
  let key : CompressedTranscript.Key := ⟨empty, empty⟩
  let f : DirectFile.File 2 p (fun _ => true) :=
    ⟨fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, ⟨empty, rfl⟩, ⟨2, fun _ _ => 0⟩, 0, empty⟩
  let st : Fin 2 → CompressedPrefix.Statement := fun _ => ⟨1, fun _ => 0, fun _ => 0⟩
  let pp : Fin 2 → CompressedPrefix.State := fun i _ => Fin.ofNat _ (i.val + 1)
  let runs := fun i => DirectFile.runWords (pp i) (st i) (f.input i)
  let named := fun (bs : List DirectFile.Batch) (i : Fin 2) (j : Fin 5) =>
    (bs[i.val]?.map fun b => DirectFile.evaluate b.rho (challenge j.val)).getD 0
  let sent := DirectFile.Fresh.fill (width := id) (send true) groups rfl named key runs f
  let bytes := DirectFile.header ++ (DirectFile.codec 2 p (fun _ => true)).encode sent
  let baseline := DirectFile.Fresh.fill (width := id) (send false) groups rfl named key runs f
  unless bytes == DirectFile.header ++ (DirectFile.codec 2 p (fun _ => true)).encode baseline do
    throw <| IO.userError "kind-17 reference and split files differ"
  let some file := DirectFile.read p (fun _ => true) st bytes
    | throw <| IO.userError "kind-17 decoding failed"
  let some d := DirectFile.replay key pp st file | throw <| IO.userError "kind-17 replay failed"
  let start := DirectFile.start p key (List.ofFn runs) []
  let z := DirectFile.Fresh.batches (width := id) (send true) start groups
  let fields := fun b : DirectFile.Batch => (b.alpha, b.gamma, b.beta, b.rho, b.value)
  let chunks := fun {n m : ℕ} (v : Fin n → Fin m → E) => List.ofFn fun i => List.ofFn (v i)
  unless z.wire.any (fun m => (List.ofFn m).any (· != 0)) &&
      chunks file.fresh == z.wire.map List.ofFn && chunks file.named == chunks (named d.fresh) &&
      d.fresh.map (·.rho.length) == groups && d.fresh.map fields == z.batches.map fields do
    throw <| IO.userError "fresh transcript disagrees with the producer"

  let weights := fun c e x => named z.batches c e + challenge x
  let claims := fun c e => cubeSum 2 fun x => challenge x * weights c e x
  let (omega,mu,s) := DirectFile.Scalar.initial claims z.state
  let main := DirectFile.Scalar.run 2 challenge weights claims s omega mu
  let value := mle (List.ofFn main.point) challenge
  let complete := {sent with named := claims, main := ⟨2,main.wire⟩, witnessValue := value}
  let encoded := DirectFile.header ++ (DirectFile.codec 2 p (fun _ => true)).encode complete
  let some decoded := DirectFile.read p (fun _ => true) st encoded
    | throw <| IO.userError "kind-17 scalar decoding failed"
  let some replay := DirectFile.replay key pp st decoded | throw <| IO.userError "scalar replay failed"
  let weight := fun x => ∑ c : Fin 2, (∑ e : Fin 5, weights c e x * omega^e.val) * mu^c.val
  unless replay.fresh.map fields == z.batches.map fields &&
      replay.omega == omega && replay.mu == mu && replay.rho == List.ofFn main.point &&
      replay.mainValue == main.value && replay.mainValue == decoded.witnessValue * mle replay.rho weight &&
      replay.mainValue != 0 do
    throw <| IO.userError "kind-17 quadratic handoff failed"

end ReplaySmoke

namespace TableSmoke

open ProtogaLattice.Exec.IVC.Lane

def check : IO Unit := do
  let taus : List E := [0,challenge 1,1]
  let draws := fun i : Fin taus.length => challenge (i.val+4)
  let point := List.ofFn draws
  let beta := challenge 8
  let digit := fun i : ℕ => ((i % 3 : ℕ) : E) - 1
  let fresh : Fin 5 → ℕ → E := ![eqAt taus,digit,challenge,digit,fun i => challenge i * digit i]
  let gates := Compress.Lane.FreshRounds.expression (s := 3) [(1,[0,1]),(-1,[2])] 2 beta
  let rounds := TableRounds.messages taus.length 8 fresh gates draws
  let y := fun i => mle point (fresh i)
  let claim := y 0 * ((y 1 + 1) * y 1 * (y 1 - 1) + beta * (y 2 * y 3 - y 4))
  unless claim != 0 && CompressedArgument.checkRounds rounds draws 0 == some claim do
    throw <| IO.userError "kind-15 fresh rounds failed"
end TableSmoke

namespace Folding

open ProtogaLattice.Relations ProtogaLattice.Protocols

/-- Diagonal constraints on ternary witnesses. Every eighth row also uses the S matrix. -/
private def gates (n : ℕ) : FqCCS v1Modulus (2 ^ n) (2 ^ n) 4 :=
  let rows := List.finRange (2 ^ n)
  let diag : List (FqCell v1Modulus (2 ^ n) (2 ^ n)) := rows.map fun i => ⟨i, i, 1⟩
  let ones : List (FqCell v1Modulus (2 ^ n) (2 ^ n)) := rows.map fun i => ⟨i, 0, 1⟩
  let powers := ones.filter fun c => c.row.val % 8 == 0
  { mats := ![diag, ones, diag ++ powers, powers], terms := LaneRounds.gateTerms v1Modulus }

/-- Compare compressed messages at the caller’s widths on a common path. -/
private def comparePath {n : ℕ} (k : ℕ) (name : String) (reps : ℕ) (width : Fin n → ℕ)
    (ref : SumcheckProverC E n) (alts : List (String × SumcheckProverC E n)) : IO Unit := do
  let path := Vector.ofFn fun i : Fin n => challenge (n + i.val)
  let messages := fun (P : SumcheckProverC E n) (ρ : Vector E n) =>
    List.ofFn fun i => List.ofFn (compress (width i) (P.msgs ρ.get i))
  unless ((messages ref path).flatten.any (· != 0)) do
    throw <| IO.userError s!"empty {name} exercise"
  compareRuns [("kernel", toJson name), ("variables", toJson n), ("ring_degree", toJson (2 ^ k : ℕ))]
    reps path (messages ref) (alts.map fun (label, p) => (label, messages p))

def compare (k m reps : Nat) : IO Unit := do
  let idx := binEquiv k
  let lay := bitLayoutC k m
  let bits : Fin 6 ↪ (Fin 3 → Bool) := binBits (by decide)
  let z := fun i : Fin (2 ^ (k + m)) => if i.val == 0 then (1 : Fin v1Modulus)
    else Fin.ofNat v1Modulus ((i.val * 17) % 3) - 1
  let v := Vector.ofFn (lay.encodeLaneC z)
  let w := v.get
  let α := fun i : Fin (k + m) => challenge i.val
  let β := fun i : Fin k => challenge (m + 20 + i.val)
  let γ := challenge (m + 30)
  let cs := gates (k + m)
  let acc : LaneAccC (RqC v1Modulus (2 ^ k)) E 17 k m 4 3 1 (2 ^ k) := laneInitAcc
  let P := laneHonestClaimsC 2 lay idx bits cs 0 acc 0 w
  let alt := fun (L : ∀ c : E, TExpr.Line (laneTExpr (ℓ₀ := k) (ℓ₁ := m) 2 cs c)) (lo : Fin k → E) =>
    let S := LaneRounds.ofLine (κ := 17) (t := 1) cs 2 lay idx bits L
    (P.replace (S 0 acc 0 w)).sc α lo γ
  let cubic := LaneRounds.fourPoint (q := v1Modulus) (ℓ₀ := k) (ℓ₁ := m) (ℓz := k + m)
    (r := 2) (by decide) 2 cs rfl
  comparePath k "lane" reps (laneDeg _ 2 cs.degree) (P.sc α β γ).run
    [("standard", (alt (fun _ => TExpr.Line.standard _) β).run),
     ("pair", (alt (fun _ => (TExpr.Line.standard _).withPair) β).run),
     ("four-point", (alt cubic β).run), ("four-point+pair", (alt (fun c => (cubic c).withPair) β).run)]
  let fresh := fun (p : SumcheckProverC E (k + m)) (ρ : Vector E (k + m)) =>
    List.ofFn fun i =>
      let message := p.msgs ρ.get i
      List.ofFn fun j : Fin 9 => message.coeff j.val
  let path := Vector.ofFn fun i : Fin (k + m) => challenge (k + m + i.val)
  compareRuns [("kernel", "fresh"), ("variables", toJson (k + m))] reps path
    (fresh (P.sc α 0 γ).run) [("four-point", fresh (alt cubic 0).run)]
  let small := gates m
  let inst : PointAccInst (RqC v1Modulus (2 ^ k)) E 17 m 10 1 := ⟨0, 0, 0, 0, 0, 0⟩
  let M := mergedHonestC 2 idx small inst 0 w
  let merged := fun (pair : Bool) =>
    let S : M.Rounds := MergedProverC.ofLine 2 idx small inst 0 w fun c =>
      let L := TExpr.Line.standard (mergedTExpr 2 small c)
      if pair then L.withPair else L
    (M.replace S).sc α β γ
  comparePath k "merged" reps (mergedDeg k m 2 small.degree) (M.sc α β γ).run
    [("standard", (merged false).run), ("pair", (merged true).run)]
  let R := ncRqHonestC (r := 2) 2 idx (binEquiv m) w
  let range := fun (pair : Bool) =>
    let S := NCRqProverC.ofLine 2 idx (binEquiv m) w fun c : E =>
      let L := TExpr.Line.standard (ncTExpr 2 c 1)
      if pair then L.withPair else L
    R.replace S
  comparePath k "range" reps (fun _ => 2 * 2) (R.sc α γ)
    [("standard", (range false).sc α γ), ("pair", (range true).sc α γ)]

end Folding

namespace ScalarBench

open ProtogaLattice.Exec.IVC.Lane.DirectFile

/-- Force all coefficients, challenges, the last value and the final duplex state. -/
def result {n : Nat} (z : Scalar.Output n) :=
  ((List.ofFn z.wire).map List.ofFn, List.ofFn z.point, z.value,
   List.ofFn z.state.block.1, List.ofFn z.state.block.2, z.state.pos)

def compare (n reps : Nat) : IO Unit := do
  let witness := fun i => Fq2.ofBase (challenge i).re
  let cols := TableRounds.columns n ![witness, fun i => challenge (i + 17)]
  let claim := cubeSum n fun i => readColumn cols[0].toArray i * readColumn cols[1].toArray i
  let state := Duplex.init (q := v1Modulus) (2, 3)
  let dense := fun t => result (Scalar.driveBy (TExpr.prover (n := n) t TableRounds.product) state claim)
  let pair := fun t => result (Scalar.driveBy (n := n)
    ((TExpr.Line.standard TableRounds.product).withPair.replace t).run state claim)
  let incremental := fun t => result (Scalar.drive n t state claim)
  compareRuns [("kernel", "scalar"), ("variables", toJson n)] reps cols dense
    [("pair", pair), ("incremental", incremental)]

end ScalarBench

namespace KeyProduct

def compare (n reps : Nat) : IO Unit := do
  let tables := TableRounds.columns n ![challenge, fun i => challenge (i + 97)]
  let point := fun i : Fin n => challenge (i.val + 201)
  let run := fun (p : SumcheckProverC E n) => Vector.ofFn fun i =>
    let msg := p.msgs point i
    Vector.ofFn fun j : Fin 3 => msg.coeff j.val
  let dense := fun t => run (TExpr.prover t TableRounds.product)
  let pair := fun t => run (((TExpr.Line.standard TableRounds.product).withPair.replace t).run)
  compareRuns [("kernel", "key"), ("variables", toJson n)] reps tables dense [("pair", pair)]

end KeyProduct


namespace Kind15Smoke

open ProtogaLattice.Exec.IVC.Lane CompressedTranscript Online
open CompressedArgument (Blob FreshDraws checkRounds)
open ProtogaLattice.Compression.Verifier.MainRounds (expression)

private def freshValue (a : E) (past : List E) : E :=
  match past with
  | [] => 0
  | r :: rs => a * r * (1 - r) * (rs.map (1 - ·)).prod

private def freshSender : Fresh := fun α γ i past =>
  let a := α 0 + γ
  if i.val = 0 then ⟨[0, a, -a]⟩ else
    let v := freshValue a (List.ofFn past)
    ⟨[v, -v]⟩

private def atPoint (t : Nat → E) (xs : List E) :=
  mle (xs.take 2) t * ((xs.drop 2).map (1 - ·)).prod

/-- Four active cells at the start of the scheduled cube. After two rounds only
the all-zero suffix contributes, so no full-size allocation is needed. -/
private def extend {k n : Nat} (T : Fin k → Nat → E) (e : TExpr E k)
    (low : SumcheckProverC E 2) : SumcheckProverC E n := fun i past =>
  if h : i.val < 2 then low ⟨i.val,h⟩ past else
    let active := Vector.ofFn fun j => #v[atPoint (T j) (List.ofFn past), 0]
    TExpr.line (n := 0) active 0 e

private def paired {k n : Nat} (T : Fin k → Nat → E) (e : TExpr E k) :
    SumcheckProverC.Replacement (extend (n := n) T e (TExpr.prover (TableRounds.columns 2 T) e)) :=
  let r := (TExpr.Line.standard e).withPair.replace (TableRounds.columns 2 T)
  ⟨⟨r.tables, extend T e r.run⟩, by
    intro i past
    simp only [extend]
    split
    · exact r.agree _ _
    · rfl⟩

private def steps : Fin 1 → Nat := fun _ => 1
private abbrev W := Weights (claimCount steps) 0

private def mainTables (w : W) : Fin 6 → Nat → E :=
  ![challenge, fun i => w.mu * challenge (i+1), fun _ => w.omega,
    fun i => w.delta + challenge i, fun i => w.psi 2 * challenge i, fun _ => w.lam ⟨0, by decide⟩]

private def mix (x : Fin 6 → E) :=
  x 0 * (x 1 - x 2 * x 3) + x 2 * x 4 + x 5 * x 3

private def keyTables (w : W) (xs : List E) : Fin 2 → Nat → E :=
  ![challenge, fun i => w.omega * xs.getD i 0]

private def keyClaim (t : Fin 2 → Nat → E) := cubeSum 2 fun i => t 0 i * t 1 i

private def p : Prover 1 (claimCount steps) 0 26 25 where
  perRun _ := freshSender
  named f _ j i := (f 0).rho (j.castLE (by decide)) + challenge i.val
  main _ w := extend (mainTables w) expression (TExpr.prover (TableRounds.columns 2 (mainTables w)) expression)
  values _ w ρ := ⟨atPoint challenge (List.ofFn ρ), w.psi, keyClaim (keyTables w (List.ofFn ρ))⟩
  key _ w ρ :=
    let T := keyTables w (List.ofFn ρ)
    extend T TableRounds.product (TExpr.prover (TableRounds.columns 2 T) TableRounds.product)
  keyValue _ ζ := atPoint challenge (List.ofFn ζ)

private def replacement : p.Change where
  perRun := p.unchanged.perRun
  main _ w := paired (mainTables w) expression
  key _ w ρ := paired (keyTables w (List.ofFn ρ)) TableRounds.product

private def empty : Blob := ⟨0,⟨[],rfl⟩⟩

private def blobs : Blobs (fun _ => true) :=
  let profiles := (CompressedProfile.catalog.lookup (26,27)).get (by decide)
  let blob := CompressedArgument.Registered.Inputs.blobOf
  ⟨blob profiles.1 0, fun tau => blob profiles.2 (fun _ => tau 0),
   fun t => (CompressedProfile.encoded_size profiles.2 (fun _ => t 0)).trans
     (CompressedProfile.encoded_size profiles.2 0).symm, fun _ => empty⟩

def check : IO Unit := do
  let st : Fin 1 → CompressedPrefix.Statement := fun _ => ⟨1,0,0⟩
  let parts : Fin 1 → CompressedPrefix.Part := fun _ => ⟨laneInitAcc,0,0⟩
  let pp : Fin 1 → CompressedPrefix.State := fun _ _ => 7
  let key : Key := ⟨empty,empty⟩
  let encode := Prover.encode blobs (show 26 < v1Modulus by decide) (show 25 < v1Modulus by decide)
    key st parts pp
  let bytes := encode (p.replace replacement)
  unless bytes == encode p do throw <| IO.userError "kind-15 paired file differs"
  let some file := CompressedVerifiedFile.read st key pp bytes
    | throw <| IO.userError "kind-15 decoding or replay failed"
  let d := file.draws
  let expected := p.transcript (steps := steps) blobs (by decide) (by decide) key.bytes (Prover.words st parts pp)
  unless d.chunks == expected.chunks do throw <| IO.userError "kind-15 transcript mismatch"
  let a := file.arg
  let f := d.fresh 0
  let fv := freshValue (f.alpha 0 + f.gamma) (List.ofFn f.rho)
  unless fv != 0 && checkRounds (a.fresh 0) f.rho 0 == some fv do
    throw <| IO.userError "kind-15 synthetic fresh rounds failed"
  let w := Prover.weights expected
  let m := mainTables w
  let ρ := List.ofFn d.rho
  let start := cubeSum 2 fun i => mix fun j => m j i
  let final := mix fun j => atPoint (m j) ρ
  unless final != 0 && checkRounds a.rounds.2 d.rho start == some final &&
      a.witnessValue == atPoint (m 0) ρ do throw <| IO.userError "kind-15 main rounds failed"
  let t := keyTables w ρ
  let ζ := List.ofFn d.zeta
  unless a.keyPart == keyClaim t && a.keyValue == atPoint (t 0) ζ && a.keyValue != 0 &&
      checkRounds a.keyRounds.2 d.zeta a.keyPart == some (a.keyValue * atPoint (t 1) ζ) do
    throw <| IO.userError "kind-15 key rounds failed"

end Kind15Smoke


def main (args : List String) : IO Unit := do
  if args == ["smoke"] then
    ReplaySmoke.check
    TableSmoke.check
    Kind15Smoke.check
    KeyProduct.compare 4 1
    Folding.compare 2 2 1
    ScalarBench.compare 3 1
    Gate.compare (Gate.synthetic 16 4) 1 "stride-4"
    Direct.compare 3 1
    Lookup.compare 4 1
    return
  let some reps := args.getLast?.bind String.toNat? | throw <| IO.userError "missing repetitions"
  unless reps % 2 == 1 do throw <| IO.userError "use an odd number of repetitions"
  let number := fun (x : String) => do
    let some n := x.toNat? | throw <| IO.userError s!"expected a natural number, got {x}"
    pure n
  match args with
  | ["key", n, _] => KeyProduct.compare (← number n) reps
  | ["folding", m, _] => Folding.compare 6 (← number m) reps
  | ["scalar", n, _] => ScalarBench.compare (← number n) reps
  | ["compact", _] => Gate.compare (← Compact.gates) reps "compact"
  | ["direct", n, _] => Direct.compare (← number n) reps
  | ["lookup", n, _] => Lookup.compare (← number n) reps
  | [pairs, stride, _] =>
    let n ← number pairs
    let k ← number stride
    unless n > 0 && k > 0 do throw <| IO.userError "use positive sizes"
    Gate.compare (Gate.synthetic n k) reps s!"stride-{k}"
  | _ => throw <| IO.userError "expected [pairs stride | direct vars | lookup vars | key vars | folding blockVars | scalar vars | compact] repetitions"
