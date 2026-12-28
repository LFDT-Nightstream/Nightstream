import tests.Whiteout.Transcript
import tests.Whiteout.ResidualShape

/-! # Public inputs and executable row checks for a masked create -/

namespace Whiteout.Adapter
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib CompressedPrefix

attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Run := Fin 15 → CompressedPrefix.Field
abbrev Weights := Fin 3 → Fin 5 → ℕ → E

structure Registration where
  key : ByteArray
  runs : Fin 3 → Run

structure Public where
  offsets : Fin 3 → Offset E
  lane : Fin 3 → E
  eq : Fin 2 → E
  g : E

structure Instance where
  registration : Registration
  coefficients : Public
  commitment : ByteArray
  padCommitment : ByteArray
  wire : Slots E

def Registration.domain (r : Registration) :=
  Transcript.statement 2 r.key (List.ofFn fun i => List.ofFn (r.runs i))

def Instance.trace (x : Instance) :=
  Transcript.replay x.registration.domain x.commitment x.padCommitment
    (decode x.wire) (decodeAux x.wire)

def Public.inputs (p : Public) (t : Trace) (w : Weights) : Inputs E :=
  ⟨t.wasm, t.interleaving, t.omega, t.mu, t.rho, p.offsets, p.lane, w⟩

def scale {n : ℕ} (d : Draw E n) :=
  ((List.ofFn d.alpha).zipWith (fun a x => a * x + (1-a) * (1-x)) (List.ofFn d.point)).prod

theorem scale_eq {n : ℕ} (d : Draw E n) : scale d = d.scale := by
  suffices ∀ a b : List E, (a.zipWith (fun y x => y * x + (1-y) * (1-x)) b).prod =
      eqEval a b from this _ _
  intro a
  induction a with
  | nil => intro b; cases b <;> simp [eqEval]
  | cons c cs ih => intro b; cases b <;> simp [eqEval, ih]

def Instance.rows (x : Instance) (t : Trace) :=
  Residual.build (x.coefficients.inputs t 0) x.coefficients.eq x.coefficients.g x.wire

theorem rows_eq (x : Instance) (t : Trace) (w : Weights) :
    x.rows t = Residual.build (x.coefficients.inputs t w) x.coefficients.eq x.coefficients.g x.wire := rfl

def Instance.prepare (x : Instance) : Option (Trace × Residual.Relation E) := do
  let t ← x.trace
  guard (x.coefficients.eq 0 = scale t.wasm ∧ x.coefficients.eq 1 = scale t.interleaving)
  return (t, x.rows t)

theorem prepare_iff (x : Instance) (t : Trace) (r : Residual.Relation E) :
    x.prepare = some (t,r) ↔ x.trace = some t ∧ x.coefficients.eq 0 = t.wasm.scale ∧
      x.coefficients.eq 1 = t.interleaving.scale ∧ r = x.rows t := by
  constructor
  · intro h
    unfold Instance.prepare at h
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, guard, pure, failure,
      Option.ite_none_right_eq_some, Option.some.injEq, Prod.mk.injEq, scale_eq] at h
    obtain ⟨z, hz, a, ha, he⟩ := h
    obtain ⟨rfl,rfl⟩ := he
    exact ⟨hz,ha.1.1,ha.1.2,rfl⟩
  · rintro ⟨h, h1, h2, rfl⟩
    simp [Instance.prepare, h, scale_eq, h1, h2]

theorem checked_iff {x : Instance} {t : Trace} {r : Residual.Relation E}
    (prepared : x.prepare = some (t,r)) (w : Weights)
    (hg : x.coefficients.g = (x.coefficients.inputs t w).G) (W : ℕ → E) (pads : Slots E) :
    (r.check pads = true ∧ x.wire 358 - pads 358 = mle (List.ofFn t.rho) W) ↔
      Satisfied (x.coefficients.inputs t w) W pads x.wire := by
  obtain ⟨_, hw, hi, rfl⟩ := (prepare_iff ..).mp prepared
  rw [rows_eq x t w]
  exact Residual.checked_iff _ _ _ _ _ _ hw hi hg

def takeRun (bs : Bytes) : Option (Run × Bytes) := do
  let (n, rest) ← readFixed word bs
  guard (n.val = 120)
  readFixed (word.vector 15) rest

def readHeader (bs : Bytes) : Option (Registration × Bytes) := do
  let (n, rest) ← readFixed word bs
  guard (n.val = 2580)
  let (a, rest₁) ← takeRun (rest.drop n.val)
  let (b, rest₂) ← takeRun rest₁
  let (c, rest₃) ← takeRun rest₂
  return (⟨(rest.take n.val).toByteArray, ![a,b,c]⟩, rest₃)

def readPublic (bs : Bytes) : Option (Public × Bytes) := do
  let (o, rest₁) ← readFixed ((element.vector 4).vector 3) bs
  let (l, rest₂) ← readFixed (element.vector 3) rest₁
  let (e, rest₃) ← readFixed (element.vector 2) rest₂
  let (g, rest₄) ← readFixed element rest₃
  return (⟨o,l,e,g⟩, rest₄)

def read (bs : Bytes) : Option Instance := do
  guard (bs.length = 2972 + 288 + 471 + 296 + 359 * 16)
  let (r, rest) ← readHeader bs
  let (p, fields) ← readPublic rest
  let wire ← (fixed (element.vector 359)).exact (fields.drop 767)
  return ⟨r, p, (fields.take 471).toByteArray, ((fields.drop 471).take 296).toByteArray, wire⟩

def affine (a : Residual.Affine E) :=
  element.encode a.constant ++ wordBytes 8 a.terms.length ++
    a.terms.flatMap fun (i,c) => wordBytes 8 i.val ++ element.encode c

def product (q : Residual.ProductRow E) :=
  let pairs := q.first :: q.rest
  wordBytes 8 pairs.length ++ (pairs.flatMap fun p =>
    element.encode p.masked ++ wordBytes 8 p.pad.val ++ affine p.y) ++ affine q.z

def batch {n : ℕ} (d : Draw E n) :=
  List.ofFn d.alpha ++ [d.gamma,d.beta] ++ List.ofFn d.point

def transcript (r : Registration) (t : Trace) :=
  let draws := batch t.wasm ++ batch t.interleaving ++ [t.omega,t.mu] ++ List.ofFn t.rho
  r.domain ++ t.digest ++ (draws.flatMap element.encode).toByteArray

def encode (r : Registration) (t : Trace) (rows : Residual.Relation E) :=
  transcript r t ++ (affine rows.affine ++ wordBytes 8 rows.products.length ++
    rows.products.flatMap product).toByteArray

def run (bs : Bytes) : Option ByteArray := do
  let x ← read bs
  let (t,r) ← x.prepare
  return encode x.registration t r

end Whiteout.Adapter
