import ProtogaLattice.Proofs.Compression.Akita.Recursive.Matrix.Setup
import ProtogaLattice.Implementation.Compression.Akita.Recursive.Fold
import ProtogaLattice.Implementation.Compression.Akita.Transcript.CommitmentDigest
import ProtogaLattice.Implementation.Compression.Akita.Recursive.SecondStage.Range
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Range.Power

/-! # Akita's registered level-seven terminal response and direct checks

Akita d50f700, `fold/terminal.rs`, `terminal/direct.rs`, `prepared_cache.rs`,
`akita-params/src/golomb_rice.rs`, and `fold/verify.rs::batched_verify`.
The six key30 artifacts share this terminal profile. The preceding checkpoint supplies the carried state. The extension replay computes
the prepared weights before checking this response.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalCheck

open CompressedArgument CompressedPrefix
open scoped BigOperators
local notation "Q" => Params.v1Modulus
abbrev Ring := RqC Q 64
abbrev Prefix := Fin 4 → Ring
abbrev Rows := Fin 8 → Ring
abbrev Z := Fin 256 → Ring
abbrev Matrix := Fin 8 → Fin 256 → Ring

abbrev witnessLength : Nat := 77120
abbrev openingArity : Nat := 17
abbrev eFieldElems : Nat := 256
abbrev tFieldElems : Nat := 2048
abbrev zCoordinateCount : Nat := 16384
abbrev riceLowBits : Nat := 8
abbrev zPayloadLimit : Nat := 24576
abbrev normLimit : Nat := 2417093711

def registered (row : Nat × Nat) : Bool := CompressedSchedule.rows.contains row

def readUnary : Nat → List Bool → Option (Nat × List Bool)
  | _, false :: rest => some (0, rest)
  | n+1, true :: rest => (readUnary n rest).map fun (q, tail) => (q+1,tail)
  | _, _ => none

def readRice (bits : List Bool) : Option (Int × List Bool) := do
  let (quot, rest) ← readUnary 255 bits
  let low := rest.take riceLowBits
  guard (low.length = riceLowBits)
  let u := quot * 2^riceLowBits + low.foldr (fun b n => b.toNat + 2*n) 0
  let value := if u % 2 = 0 then Int.ofNat (u / 2) else -(Int.ofNat (u / 2)) - 1
  return (value, rest.drop riceLowBits)

def readZWords : Nat → List Bool → Option (List Int × List Bool)
  | 0, bits => some ([], bits)
  | n+1, bits => do
    let (x, rest) ← readRice bits
    let (xs, tail) ← readZWords n rest
    return (x :: xs,tail)

def normSq (zs : List Int) : Nat := (zs.map fun z => z.natAbs ^ 2).sum

def payload (raw : Bytes) : Option (List Int) := do
  guard (raw.length ≤ zPayloadLimit)
  let (zs,pad) ← readZWords zCoordinateCount (AdaptiveFoldGame.seedBits raw)
  guard (pad.length < 8 ∧ pad.all (· == false) ∧ normSq zs ≤ normLimit)
  return zs

theorem payload_iff (raw : Bytes) (zs : List Int) :
    payload raw = some zs ↔ raw.length ≤ zPayloadLimit ∧ ∃ pad,
      readZWords zCoordinateCount (AdaptiveFoldGame.seedBits raw) = some (zs,pad) ∧
      pad.length < 8 ∧ pad.all (· == false) ∧ normSq zs ≤ normLimit := by
  simp [payload, Option.bind_eq_some_iff, guard, and_assoc]

def ringZ (zs : List Int) : Z :=
  let coords := zs.toArray
  fun j => RqC.ofFn fun k => ofInt (q := Q) (coords.getD (j.val*64+k.val) 0)

def bytes (r : Ring) : Bytes := RqC.encode r

def digest (canonical : Bytes) : Bytes :=
  let tag := "akita-pcs/field-digest/v8".toUTF8.toList
  AkitaCommitmentDigest.sha3_256 (tag ++ List.replicate (32 - tag.length) 0 ++ canonical)

def loadMatrixPages (pagesPerRow budget : Nat) : Option (Fin 8 → Fin (pagesPerRow*64) → Ring) := do
  let pages ← AkitaSetupPage.collect (Vector.ofFn fun i : Fin (8*pagesPerRow) =>
    AkitaSetupPage.page AkitaSetupPage.fixedSeed i.val.toUInt64 budget ⟨4096,by decide⟩)
  return fun r col => RqC.ofFn fun k =>
    let page := r.val*pagesPerRow + col.val/64
    let pageFits : page < 8*pagesPerRow := by
      have bound := Nat.mul_le_mul_right pagesPerRow (show r.val+1 ≤ 8 from r.isLt)
      have colBound : col.val/64 < pagesPerRow := (Nat.div_lt_iff_lt_mul (by decide)).mpr col.isLt
      simp only [Nat.add_mul,one_mul] at bound
      omega
    let words : Vector (Fin Q) 4096 := pages.get ⟨page,pageFits⟩
    words.get ⟨col.val%64*64+k.val,by have := k.isLt; omega⟩

/-- The 2,048 rings in the terminal NTT cache are the first 32 setup pages,
laid out as eight rows of width 256. -/
def loadMatrix (budget : Nat) : Option Matrix := loadMatrixPages 4 budget

structure Predecessor where
  row : Nat × Nat
  witnessLength : Nat
  openingPoint : List E
  setupPrefixPresent : Bool
  tPrefix : Fin 4 → Rows
  tDigest : Bytes

/-- Output of the terminal extension replay and its prepared opening point.
`packedInner` is the extension functional in the two-slot ψ encoding. -/
structure Prepared where
  state : AkitaOrdinaryChild.Cursor
  remaining : Bytes
  position : Fin 256 → Ring
  block : Fin 5 → E
  packedInner : Ring
  scale : E
  target : E

def lagrange (point : List E) (index : Nat) : E :=
  (point.zipIdx.map fun (x,i) => if index.testBit i then x else 1-x).prod

def embedScalar (v : E) : Ring :=
  RqC.ofFn fun i => if i.val = 0 then v.re else if i.val = 16 then v.im else if i.val = 48 then -v.im else 0

def packPsi (weights : Fin 32 → E) : Ring :=
  RqC.ofFn fun j =>
    let v := weights ⟨j.val % 16, by omega⟩
    let w := weights ⟨j.val % 16 + 16, by omega⟩
    match j.val / 16 with
    | 0 => v.re
    | 1 => v.im + w.im
    | 2 => w.re
    | _ => -v.im + w.im

/-- Prepare the Lagrange weights from the terminal EOR challenge before its inactive
coordinate is inserted. The EOR replay still supplies the linked scale, target and cursor. -/
def prepare (rho : List E) (scale target : E) (state : AkitaOrdinaryChild.Cursor)
    (remaining : Bytes) : Option Prepared := do
  guard (5 ≤ rho.length ∧ rho.length ≤ 16)
  let padded := rho ++ List.replicate (16-rho.length) 0
  let positions := (padded.drop 5).take 8
  let blocks := padded.drop 13
  return ⟨state,remaining,fun j => embedScalar (lagrange positions j.val),
    fun b => lagrange blocks b.val,packPsi (fun i => lagrange (padded.take 5) i.val),scale,target⟩

structure Response where
  ePrefix : Prefix
  eDigest : Bytes
  zPayload : Bytes
  challenges : Fin 5 → Ring
  lastInverse : Ring
  remaining : Bytes

def denseChallenge (xs : AkitaRecursiveGroups.Support) : Ring :=
  RqC.ofFn fun i => ofInt (q := Q) ((xs.filterMap fun (j,c) => if i.val = j then some c else none).sum)

def readBounded (raw : Bytes) : Option (Bytes × Bytes) := do
  let length := raw.take 4
  guard (length.length = 4)
  let n := wordValue length
  guard (n ≤ zPayloadLimit)
  let body := (raw.drop 4).take n
  guard (body.length = n)
  return (body,raw.drop (4+n))

/-- Read the terminal e prefix, its digest, the level-seven nonces and sparse challenges,
and the Rice frame. The cursor follows EOR and the public terminal point. -/
def readResponse (row : Nat × Nat) (p : Prepared) : Option Response := do
  let codec := (ClearProofCodec.coefficient (q := Q) (by decide)).vector eFieldElems
  let (e,raw) ← readFixed ⟨codec.width, codec.encode, codec.decode, codec.size, codec.canonical⟩ p.remaining
  let tag := raw.take 32
  guard (tag.length = 32)
  let cursor := (List.ofFn e).foldl (fun s v => s.word v.val.toUInt64) p.state
  let cursor := (List.range 4).foldl (fun s j =>
    s.word (wordValue ((tag.drop (8*j)).take 8)).toUInt64) cursor
  let fold ← AkitaRecursiveFold.readAt row 7 cursor (raw.drop 32)
  let [g] := fold.draws | none
  let fits : PLift (g.group.count = 5) ← if h : g.group.count = 5 then some ⟨h⟩ else none
  let (z,tail) ← readBounded fold.remaining
  let challenges := fun i : Fin 5 => denseChallenge (g.supports.get (i.cast fits.down.symm))
  let ePrefix := fun i : Fin 4 => RqC.ofFn fun j : Fin 64 => e ⟨i.val*64+j.val, by change i.val*64+j.val < 256; omega⟩
  return ⟨ePrefix,tag,z,challenges,AkitaTerminalPower.challengeInverse (challenges 4),tail⟩

def matVec (A : Matrix) (z : Z) (i : Fin 8) : Ring :=
  ∑ j, A i j * z j

def foldedPrefix (c : Fin 5 → Ring) (x : Prefix) : Ring :=
  ∑ b, c (Fin.castSucc b) * x b

def solve (inverse lhs rhs : Ring) : Ring :=
  inverse * (rhs - lhs)

def eTarget (p : Prepared) (z : Z) : Ring :=
  ∑ j, p.position j * z j

def eLast (p : Prepared) (r : Response) (z : Z) : Ring :=
  solve r.lastInverse (foldedPrefix r.challenges r.ePrefix) (eTarget p z)

def tLast (pre : Predecessor) (A : Matrix) (r : Response) (z : Z) (i : Fin 8) : Ring :=
  solve r.lastInverse (foldedPrefix r.challenges (fun b => pre.tPrefix b i)) (matVec A z i)

def fullE (p : Prepared) (r : Response) (z : Z) : Fin 5 → Ring :=
  Fin.lastCases (eLast p r z) r.ePrefix

def psiSlot (r : Ring) (i : Fin 16) (high : Bool) : E :=
  let a := r.coeff ⟨i.val + 16, by omega⟩
  let b := r.coeff ⟨i.val + 48, by omega⟩
  let half := Fin.ofNat Q 9223372036854775779
  if high then ⟨r.coeff ⟨i.val + 32, by omega⟩, (a + b) * half⟩
  else ⟨r.coeff ⟨i.val, by omega⟩, (a - b) * half⟩

def innerEval (left right : Ring) : E :=
  ∑ i : Fin 16, (psiSlot left i false * psiSlot right i false +
    psiSlot left i true * psiSlot right i true)

def traceEval (p : Prepared) (r : Response) (z : Z) : E :=
  p.scale * ∑ b, p.block b * innerEval (fullE p r z b) p.packedInner

def equations (pre : Predecessor) (p : Prepared) (A : Matrix) (r : Response) (zs : List Int) : Prop :=
  let z := ringZ zs
  let c := r.challenges 4
  c * r.lastInverse = 1 ∧
    foldedPrefix r.challenges r.ePrefix + c * eLast p r z = eTarget p z ∧
    (∀ i, foldedPrefix r.challenges (fun b => pre.tPrefix b i) + c * tLast pre A r z i = matVec A z i) ∧
    digest (bytes (eLast p r z)) = r.eDigest ∧
    digest ((List.ofFn (tLast pre A r z)).flatMap bytes) = pre.tDigest ∧
    traceEval p r z = p.target

/-- Direct terminal conditions after the transcript replay. The prepared point and response must come from a replay linked to the predecessor checkpoint. -/
def acceptsFrom (pre : Predecessor) (p : Prepared) (budget : Nat) (r : Response) : Prop :=
  registered pre.row = true ∧ pre.witnessLength = witnessLength ∧
    pre.setupPrefixPresent = false ∧ pre.openingPoint.length = openingArity ∧
    r.remaining = [] ∧
    ∃ A zs, loadMatrix budget = some A ∧ payload r.zPayload = some zs ∧ equations pre p A r zs

theorem acceptsFrom_checks (pre : Predecessor) (p : Prepared) (budget : Nat) (r : Response)
    (ok : acceptsFrom pre p budget r) :
    r.remaining = [] ∧ ∃ A zs pad,
      loadMatrix budget = some A ∧
      readZWords zCoordinateCount (AdaptiveFoldGame.seedBits r.zPayload) = some (zs,pad) ∧
      r.zPayload.length ≤ 24576 ∧ pad.length < 8 ∧ pad.all (· == false) ∧
      normSq zs ≤ normLimit ∧ equations pre p A r zs := by
  obtain ⟨_,_,_,_,eof,A,zs,matrix,decoded,checks⟩ := ok
  obtain ⟨size,pad,read,short,zero,norm⟩ := (payload_iff ..).mp decoded
  exact ⟨eof,A,zs,pad,matrix,read,size,short,zero,norm,checks⟩

instance decidableEquations (pre : Predecessor) (p : Prepared) (A : Matrix) (r : Response) (zs : List Int) :
    Decidable (equations pre p A r zs) := by
  unfold equations
  infer_instance

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalCheck
