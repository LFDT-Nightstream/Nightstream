import ProtogaLattice.Proofs.Folding.Pair
import ProtogaLattice.Proofs.Folding.Lane.FourPoint
import ProtogaLattice.Proofs.Folding.Merged.Sumcheck
import ProtogaLattice.Proofs.Folding.Range.Sumcheck
import ProtogaLattice.Proofs.Compression.Argument.LaneReuseFourPoint
import ProtogaLattice.Proofs.Compression.Fresh.Direct.ScalarRounds
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SplitFile
import ProtogaLattice.Proofs.Compression.Verifier.LookupTail
import ProtogaLattice.Proofs.Compression.Verifier.MainRounds

/-! # Small, reproducible comparisons between Lean kernels and their native ports -/

open Lean ProtogaLattice ProtogaLattice.Params ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Verifier

abbrev F := ZMod v1Modulus

def words (xs : List F) : Json := toJson (xs.map fun x => toString x.val)

def table (xs : List F) (i : Nat) : F := xs[i]?.getD 0

def direct : Json :=
  let alpha : Fin 3 → F := ![3, 5, -7]
  let h := (List.range 4).map (Compression.Lib.eqAt (List.ofFn alpha).tail)
  let a : List F := [2, 3, -5, 7, 0, 1, 9, -11]
  let b : List F := [13, 17, 19, 23, -1, 0, 4, 5]
  let c : List F := [-1, 31, 37, 41, 0, 0, 43, 47]
  let s : List F := [53, -59, 0, 61, 0, 0, -67, 0]
  let plan : Split.Schedule := { power := fun i => i != 2, boolean := fun i => i == 2 }
  let gate := Split.prepare h.length (table h) (table a) (table b) (table c) (table s) plan
  let T := fun j : Fin 1 × Option (Fin 5) => table (j.2.elim [] ![a, b, c, s, []])
  let message := Split.message (fun _ => false) T alpha 1 1 [] (fun _ => plan)
  let tail := Split.tail (fun _ => false) T alpha 1 1 [] (fun _ => plan)
  Json.mkObj [("weights", words h), ("a", words a), ("b", words b), ("c", words c),
    ("s", words s), ("samples", words ((List.range 8).map gate.eval)),
    ("alpha", words (List.ofFn alpha)), ("tail", words tail.toList), ("message", words message.toList)]

def tailVector : Json :=
  let beta : List F := (List.range 16).map fun i => (2 * i + 3 : Nat)
  let point : List F := (List.range 15).map fun i => (i * i + 17 : Nat)
  let checks : List F := [41, -13]
  let lam : F := 7
  let inv : F := -11
  let scaled : F := 23
  let rounds := (List.range beta.length).map fun r =>
    let value := LookupTail.lookupTailEval (beta.take r) (point.take r) (table beta r)
      (beta.length - r - 1) checks.length checks.sum lam inv scaled
    words [value 0, value 2, 0]
  let restored := checks.flatMap fun check => [false, true].map fun high =>
    let (e, s, a, b) := LookupTail.restore (beta.take point.length) point
      (table beta point.length) check lam inv scaled high
    words [e, s, a, b]
  Json.mkObj [("beta", words beta), ("point", words point), ("checks", words checks),
    ("constants", words [lam, inv, scaled]), ("rounds", toJson rounds), ("restored", toJson restored)]

def scaledVector : Json :=
  let beta : List F := [2, -5, 7, 11, 13, -17]
  let point : List F := [19, 23, -29, 31, 37, 43]
  let column : List F := (List.range (2 ^ beta.length)).map fun i => ((i + 3) ^ 5 % 97 : Nat)
  let xi : F := -7
  let split := beta.length / 2
  let rounds := (List.range beta.length).map fun r =>
    words ([0, 2].map fun x => Scaled.splitSample split (beta.take r) (point.take r)
      (beta.drop (r+1)) xi (table beta r) x (table column))
  let lambda : F := 13
  let bound := 2
  let code := fun i : Nat => if i < 48 then (i + 1) % 5 else bound
  let witness := fun i => tableValue bound (code i) (F := F)
  let weights := fun i : Nat => ((i + 3 : Nat) : F) ^ 3
  let tau : F := 97
  let inverse := LookupTail.fromCode tau bound
  let scaled := fun i => tau * inverse i
  let T : Fin 6 → Nat → F := ![witness, weights, fun i => xi * Compression.Lib.eqAt beta i,
    inverse ∘ code, scaled ∘ code, fun _ => lambda]
  let shape : Shape := ⟨1, ⟨0, 6⟩, 0, true, bound, ⟨64, 3⟩⟩
  let tail := LookupTail.Window.select ⟨4, 0, 4⟩ shape witness code
  let messages := MainRounds.cached T 6 shape.witness tail split beta xi lambda (inverse bound)
    (fun i : Fin 6 => table point i)
  let dict := List.range (2 * bound + 1)
  let claim := MainRounds.dense T 6 [] 0 + MainRounds.dense T 6 [] 1
  let cells := List.range 64
  Json.mkObj [("beta", words beta), ("point", words point), ("column", words column),
    ("witness", words (cells.map witness)), ("weights", words (cells.map weights)),
    ("codes", toJson (cells.map code)), ("bound", toJson bound), ("tau", toJson (toString tau.val)),
    ("inverse", words (dict.map inverse)), ("scaled", words (dict.map scaled)),
    ("lambda", toJson (toString lambda.val)),
    ("claim", toJson (toString claim.val)), ("messages", toJson (messages.toList.map fun row : Vector F 4 => _root_.words row.toList)),
    ("xi", toJson (toString xi.val)), ("split", toJson split), ("rounds", toJson rounds)]

open IVC.Lane.CompressedArgument Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

def extension (z : E) : Json := toJson [toString z.re.val, toString z.im.val]

def keyVector : Json :=
  let values := fun i : Nat => (⟨Fin.ofNat _ (i * i + 3), Fin.ofNat _ (5 * i + 7)⟩ : E)
  let form := fun i : Nat => (⟨Fin.ofNat _ (7 * i + 1), Fin.ofNat _ (i^3 + 17)⟩ : E)
  let blocks : List E := [⟨2, 3⟩, -⟨5, 7⟩, ⟨11, 13⟩]
  let weights := fun i : Nat => form (i % 64) * blocks[i / 64]?.getD 0
  let T : Fin 2 → Nat → E := ![values, weights]
  let point : Fin 8 → E := fun i => ⟨Fin.ofNat _ (19 + 2*i.val), Fin.ofNat _ (31 + i.val^2)⟩
  let msgs := TableRounds.messages 8 2 T TableRounds.product point
  let claim := cubeSum 8 fun i => values i * weights i
  let opening := mle (List.ofFn point) values
  let final := opening * mle (List.ofFn point) weights
  Json.mkObj [("values", toJson ((List.range 256).map (extension ∘ values))),
    ("form", toJson ((List.range 64).map (extension ∘ form))),
    ("blocks", toJson (blocks.map extension)), ("point", toJson (List.ofFn (extension ∘ point))),
    ("messages", toJson (List.ofFn fun i => List.ofFn (extension ∘ msgs i))),
    ("claim", extension claim), ("opening", extension opening), ("final", extension final)]

namespace ScalarVector

open ProtogaLattice.Exec.IVC.Lane.DirectFile ProtogaLattice.Compression.Lib
/-- Two runs share the same eight column weights. The second is scaled by μ. -/
def scalar : Json :=
  let tag : E := ⟨2, 3⟩
  let mu : E := ⟨-5, 7⟩
  let w : Vector (Fin v1Modulus) 16 := #v[1, -1, 0, 13, -29, 0, 0, 43, -3, 2, 5, -7, 0, 0, 0, 0]
  let g : Vector E 8 := Vector.ofFn fun i =>
    ⟨Fin.ofNat _ ((i.val + 2)^3), -Fin.ofNat _ ((i.val + 5)^2)⟩
  let witness := fun i => (Fq2.ofBase (w[i]?.getD 0) : E)
  let weights := fun i => (if i < 8 then 1 else mu) * g[i % 8]
  let claim := cubeSum 4 fun i => witness i * weights i
  let out := Scalar.drive 4 (TableRounds.columns 4 ![witness, weights])
    (Duplex.init (tag.re, tag.im)) claim
  Json.mkObj [("tag", extension tag), ("mu", extension mu), ("witness", toJson (w.toList.map fun x => toString x.val)),
    ("weights", toJson (g.toList.map extension)), ("claim", extension claim),
    ("wire", toJson (List.ofFn fun i => (List.ofFn (out.wire i)).map extension)),
    ("point", toJson ((List.ofFn out.point).map extension)), ("value", extension out.value),
    ("opening", extension (mle (List.ofFn out.point) witness))]

end ScalarVector

open IVC.Lane CompressedTranscript Protocols

def laneFreshVector : Json :=
  let z : Fin 4 → Fin v1Modulus := ![1, 2, -4, 5]
  let layout := spanLayoutC 2 2 64 41 4 []
  let witness := layout.encodeLaneC z
  let rows : List (Fin 128) := [0, 1, 7, 28, 63, 64, 127]
  let a := fun i : Fin 128 => Fin.ofNat v1Modulus (i.val + 3)
  let b := fun i : Fin 128 => Fin.ofNat v1Modulus (2*i.val + 7)
  let s := fun i : Fin 128 => Fin.ofNat v1Modulus (i.val^2 + 11)
  let c := fun i => (a i * z 1) * (b i * z 2) + (s i * z 3)^7
  let col := fun (j : Fin 4) (f : Fin 128 → Fin v1Modulus) =>
    rows.map fun i => (⟨i, j, f i⟩ : FqCell v1Modulus 128 4)
  let gates : FqCCS v1Modulus 128 4 4 := {
    mats := ![col 1 a, col 2 b, col 0 c, col 3 s]
    terms := LaneRounds.gateTerms v1Modulus
    w := 1 }
  let bits : Fin 6 ↪ (Fin 3 → Bool) := binBits (by decide)
  let alpha : Fin 7 → E := fun i => ⟨Fin.ofNat _ (2*i.val + 3), Fin.ofNat _ (5*i.val + 13)⟩
  let gamma : E := ⟨41, 17⟩
  let point : Fin 7 → E := fun i => ⟨Fin.ofNat _ (i.val + 23), Fin.ofNat _ (3*i.val + 29)⟩
  let strategy := LaneRounds.ofLine (ℓ₁ := 1) (ℓz := 2) (κ := 17) (t := 1) gates 2 layout (binEquiv 6) bits
    (LaneRounds.fourPoint (ℓ₀ := 6) (ℓ₁ := 1) (ℓz := 2) (r := 2) (by decide) 2 gates rfl)
  let sender := strategy ![z 1, z 2] laneInitAcc 0 witness alpha 0 gamma
  let msgs := Online.wire 9 sender.run point
  let column := fun f => words (rows.map fun i => toZ (f i))
  let cells := (List.finRange 2).flatMap fun k => List.ofFn fun j => toZ ((witness k).coeff j)
  Json.mkObj [("assignment", words (List.ofFn (toZ ∘ z))), ("rows", toJson (rows.map Fin.val)),
    ("a", column a), ("b", column b), ("c", column c), ("s", column s), ("witness", words cells),
    ("alpha", toJson (List.ofFn (extension ∘ alpha))), ("gamma", extension gamma),
    ("point", toJson (List.ofFn (extension ∘ point))),
    ("messages", toJson (List.ofFn fun i => List.ofFn (extension ∘ msgs i))),
    ("final", extension (roundValue (msgs 6) (point 6)))]

namespace FoldingVector

open ProtogaLattice.Relations ProtogaLattice.Protocols

/-- A = I, B reads the constant column, S copies every fourth row of A and C = A + S.
The lane assignment has ternary digits, and only row zero uses S in the two-row merged circuit. -/
private def gates (n : ℕ) : FqCCS v1Modulus (2 ^ n) (2 ^ n) 4 :=
  let rows := List.finRange (2 ^ n)
  let diag : List (FqCell v1Modulus (2 ^ n) (2 ^ n)) := rows.map fun i => ⟨i, i, 1⟩
  let ones : List (FqCell v1Modulus (2 ^ n) (2 ^ n)) := rows.map fun i => ⟨i, 0, 1⟩
  let powers := diag.filter fun c => c.row.val % 4 == 0
  { mats := ![diag, ones, diag ++ powers, powers], terms := LaneRounds.gateTerms v1Modulus }

def sample : Json :=
  let idx := binEquiv 6
  let layout := bitLayoutC 6 1
  let bits : Fin 6 ↪ (Fin 3 → Bool) := binBits (by decide)
  let z : Fin 2 → Fin v1Modulus := ![1, -4886718345]
  let w := (Vector.ofFn (encodeC (ℓz := 1) (N := 64) z)).get
  let α := fun i : Fin 7 => (⟨Fin.ofNat _ (i.val + 2), Fin.ofNat _ (5*i.val + 3)⟩ : E)
  let γ : E := ⟨13, 19⟩
  let point := fun i : Fin 7 => (⟨Fin.ofNat _ (17*i.val + 11), Fin.ofNat _ (i.val + 7)⟩ : E)
  let emit := fun (width : Fin 7 → ℕ) (P : SumcheckProverC E 7) =>
    let rounds := P.msgs point
    Json.mkObj [("messages", toJson (List.ofFn fun i =>
      List.ofFn (extension ∘ compress (width i) (rounds i)))),
      ("final", extension ((rounds 6).eval (point 6)))]
  let cs := gates 7
  let acc : LaneAccC (RqC v1Modulus 64) E 17 6 1 4 3 1 64 := laneInitAcc
  let P := laneHonestClaimsC (ℓ₁ := 1) (ℓz := 7) 2 layout idx bits cs 0 acc 0 w
  let S := LaneRounds.ofLine (ℓ₁ := 1) (ℓz := 7) (κ := 17) (t := 1) cs 2 layout idx bits fun γ =>
    (LaneRounds.fourPoint (ℓ₀ := 6) (ℓ₁ := 1) (ℓz := 7) (r := 2) (by decide) 2 cs rfl γ).withPair
  let lane := (P.replace (S 0 acc 0 w)).sc α 0 γ
  let small := gates 1
  let inst : PointAccInst (RqC v1Modulus 64) E 17 1 10 1 := ⟨0, 0, 0, 0, 0, 0⟩
  let M := mergedHonestC (s := 4) (ℓ₁ := 1) 2 idx small inst 0 w
  let S : M.Rounds := MergedProverC.ofLine (s := 4) (ℓ₁ := 1) 2 idx small inst 0 w fun c =>
    (TExpr.Line.standard (mergedTExpr (ℓ₁ := 1) 2 small c)).withPair
  let merged := (M.replace S).sc α 0 γ
  let R := ncRqHonestC (r := 2) 2 idx (binEquiv 1) w
  let S := NCRqProverC.ofLine 2 idx (binEquiv 1) w fun c : E =>
    (TExpr.Line.standard (ncTExpr 2 c 1)).withPair
  let cells := (List.finRange 2).flatMap fun k => List.ofFn fun j => toZ ((w k).coeff j)
  Json.mkObj [("assignment", words (List.ofFn (toZ ∘ z))), ("witness", words cells),
    ("alpha", toJson (List.ofFn (extension ∘ α))), ("gamma", extension γ),
    ("point", toJson (List.ofFn (extension ∘ point))),
    ("lane", emit (laneDeg 7 2 cs.degree) lane.run),
    ("merged", emit (mergedDeg 6 1 2 small.degree) merged.run),
    ("range", emit (fun _ => 4) ((R.replace S).sc α γ))]

end FoldingVector

/-- Three assignments on one setup. Row 1 checks a product of the public cells,
rows 5 and 7 add seventh powers, and the three private digits occupy columns 5–7. -/
def directBatchVector : Json :=
  let tag : E := ⟨17, 31⟩
  let z : Fin 3 → Vector (Fin v1Modulus) 8 :=
    ![#v[1, 2, 3, 6, -13, 1, 0, -1], #v[1, -5, 7, -35, 19, -1, 1, 0], #v[1, 11, -3, -33, 23, 0, -1, 1]]
  let T := fun j : Fin 3 × Option (Fin 5) => fun i : ℕ =>
    let a : E := Fq2.ofBase ((z j.1)[i]?.getD 0)
    let s := if i = 5 || i = 7 then a else 0
    let b := if i = 1 then Fq2.ofBase (z j.1)[2] else (1 : E)
    let c := if i = 1 then Fq2.ofBase (z j.1)[3] else a + s
    j.2.elim (if 5 ≤ i then 1 else 0) ![if 5 ≤ i then a else 0, a, b, c, s]
  let plan : Fin 3 → Split.Schedule := fun _ => { power := fun i => decide (2 ≤ i) }
  let (α, t) := DirectFile.Fresh.coordinates (Duplex.init (tag.re, tag.im)) 3
  let (γ, u) := DirectFile.draw t
  let (β, v) := DirectFile.draw u
  let send := fun past => (Split.tail (fun _ => true) T α γ β past plan).get
  let out := DirectFile.Fresh.produce send v #[] 0 (List.ofFn α)
  let messages := (List.range 3).map fun i =>
    Split.message (fun _ => true) T α γ β (out.rho.toList.take i) plan
  let values := List.ofFn fun j : Fin 3 => List.ofFn fun l : Fin 5 =>
    extension (mle out.rho.toList (T (j, some l)))
  Json.mkObj [("tag", extension tag), ("assignments", toJson (List.ofFn fun j => words ((z j).toList.map toZ))),
    ("alpha", toJson (List.ofFn (extension ∘ α))), ("gamma", extension γ), ("beta", extension β),
    ("messages", toJson (messages.map fun m => m.toList.map extension)),
    ("wire", toJson (out.wire.map fun m => List.ofFn (extension ∘ m))),
    ("point", toJson (out.rho.toList.map extension)), ("values", toJson values), ("final", extension out.value)]

def main : IO Unit := do
  let data := Json.mkObj [("direct", direct), ("tail", tailVector), ("scaled", scaledVector),
    ("scalar", ScalarVector.scalar), ("key", keyVector), ("fresh", laneFreshVector),
    ("folding", FoldingVector.sample), ("direct_batch", directBatchVector)]
  IO.FS.writeFile "../vectors/kernels.json" (data.pretty ++ "\n")
