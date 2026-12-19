import ProtogaLattice.Implementation.Nebula.Circuit.RowExprs
import ProtogaLattice.Implementation.Nebula.Circuit.PortApp

/-!
# The memory application's polynomial rows

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/RowList.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. The product
and close rows run once a copy for DR-033's three copies over `F`, over the 42-word carry. A
product row is `next − prod · (η − word)` (`productRow`), one product of two linear forms. A pad
slot is not gated: its write stamp is the word `wt′ = (1 − pad) · wt` (`stampRow`). Each selection
`w = s · a + (1 − s) · b` on a flag `s` is the one row `w − b − s · (a − b)`. Primality is v1's
(`Params.v1_prime`).

Owns the polynomial rows of the memory-application circuit as expressions
over the witness words: the memory rows, grouped by the spec check that names
them, and the application's rows with their local variables mapped to witness
words. Their meaning is in `RowMeaning`. It does not own the hash rows or the
circuit. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory

/-! ### Row-list algebra -/

/-- Rows grouped by the spec check that names them, in row order. A row list
joins its groups, and `RowNames` reads the names from the same groups, so each
name labels its own rows. -/
abbrev Checks := List (String × List Expr)

/-- The rows of `checks`, joined from the left. -/
def joinChecks (checks : Checks) : List Expr :=
  checks.foldl (fun rows check => rows ++ check.2) []

theorem joinChecks_length (checks : Checks) :
    (joinChecks checks).length = (checks.map fun check => check.2.length).sum := by
  have from_rows : ∀ rows : List Expr,
      (checks.foldl (fun rows check => rows ++ check.2) rows).length =
        rows.length + (checks.map fun check => check.2.length).sum := by
    induction checks with
    | nil => simp
    | cons check rest ih =>
      intro rows
      simp only [List.foldl_cons, ih, List.length_append, List.map_cons, List.sum_cons]
      omega
  rw [joinChecks, from_rows, List.length_nil, Nat.zero_add]

theorem hold_append (env : Env) (l₁ l₂ : List Expr) :
    ConstraintsHold env (l₁ ++ l₂) ↔ ConstraintsHold env l₁ ∧ ConstraintsHold env l₂ :=
  ⟨fun h => ⟨fun e m => h e (List.mem_append_left _ m), fun e m => h e (List.mem_append_right _ m)⟩,
    fun ⟨h₁, h₂⟩ e m => (List.mem_append.mp m).elim (h₁ e) (h₂ e)⟩

theorem hold_single (env : Env) (e : Expr) : ConstraintsHold env [e] ↔ e.eval env = 0 := by
  simp [ConstraintsHold]

theorem hold_flatMap {α : Type} (env : Env) (l : List α) (f : α → List Expr) :
    ConstraintsHold env (l.flatMap f) ↔ ∀ x ∈ l, ConstraintsHold env (f x) := by
  simp only [ConstraintsHold, List.mem_flatMap]
  constructor
  · intro all x member e inner
    exact all e ⟨x, member, inner⟩
  · rintro all e ⟨x, member, inner⟩
    exact all x member e inner

theorem hold_map {α : Type} (env : Env) (l : List α) (f : α → Expr) :
    ConstraintsHold env (l.map f) ↔ ∀ x ∈ l, (f x).eval env = 0 := by
  simp [ConstraintsHold]

theorem hold_finRange {n : ℕ} (env : Env) (f : Fin n → List Expr) :
    ConstraintsHold env ((List.finRange n).flatMap f) ↔ ∀ k, ConstraintsHold env (f k) := by
  rw [hold_flatMap]
  simp

theorem hold_finRange_map {n : ℕ} (env : Env) (f : Fin n → Expr) :
    ConstraintsHold env ((List.finRange n).map f) ↔ ∀ k, (f k).eval env = 0 := by
  rw [hold_map]
  simp

theorem eval_sub_eq_zero (env : Env) (a b : Expr) :
    (a - b).eval env = 0 ↔ a.eval env = b.eval env := by
  rw [Expr.eval_sub, sub_eq_zero]

/-- The bit row `x · (x − 1)`. -/
def bitRow (x : Expr) : Expr := x * (x - 1)

/-- In `F`, `x · (x − 1) = 0` exactly for the bits. -/
theorem mul_sub_one_eq_zero_iff (x : F) : x * (x - 1) = 0 ↔ IsBit x := by
  let : Fact (Nat.Prime fieldModulus) := ⟨Params.v1_prime⟩
  have key : ∀ y : ZMod fieldModulus, y * (y - 1) = 0 ↔ y = 0 ∨ y = 1 := fun y => by
    rw [mul_eq_zero, sub_eq_zero]
  exact key x

theorem bitRow_iff (env : Env) (x : Expr) : (bitRow x).eval env = 0 ↔ IsBit (x.eval env) := by
  rw [bitRow, Expr.eval_hmul, Expr.eval_sub, Expr.eval_one, mul_sub_one_eq_zero_iff]

theorem hold_bits (env : Env) (l : List Expr) :
    ConstraintsHold env (l.map bitRow) ↔ ∀ x ∈ l.map (Expr.eval env), IsBit x := by
  rw [hold_map]
  simp [bitRow_iff]

namespace Rows

variable (p : Geometry)

open _root_.ProtogaLattice.Exec.Memory.Sym (word cIn cOut eta isOpen openInverse isClose closeInverse
  idxEff isWrite isRam addrBit vrBit vwBit rtBit diffBit addr vr vw rt diff opLane scanValue scanStamp
  scanLane tsWord segWord cnt cntBefore wt globalIndex scanIndex startWord gatedWt opsProductAfter
  scanProductAfter)

/-! ### Fingerprint steps

A product row is `next − prod · f` with `f = η − word` affine in the words: one product of two
linear forms, so it lowers to one R1CS row and no fresh column. A bit chunk is affine, so a
fingerprint reads its chunks once and allocates nothing. -/

/-- A fingerprint step `next = prod · (η_c − word)` of copy `c` (rows O8, O9, S2 and S3). -/
def productRow (c : ℕ) (prod next t g v : Expr) : Expr :=
  next - prod * fingerprintE p (eta c) t g v

/-- A selection `w = s · a + (1 − s) · b` on a flag `s`, as the one row `w − b − s · (a − b)`. -/
def selectRow (s w a b : Expr) : Expr := w - b - s * (a - b)

/-! ### Bits and flags -/

def bitChecks : Checks :=
  [("O1 operation lanes",
      (List.finRange p.bOps).flatMap (fun j : Fin p.bOps => (opLane p j.val).map bitRow)),
    ("O1 diff bits", (List.finRange p.bOps).flatMap (fun j : Fin p.bOps =>
      (List.finRange p.wTs).map fun k : Fin p.wTs => bitRow (diffBit p j.val k.val))),
    ("S1 IS lanes", (List.finRange p.bScan).flatMap (fun j : Fin p.bScan =>
      (scanLane p (Words.initial p j.val 0)).map bitRow)),
    ("S1 FS lanes", (List.finRange p.bScan).flatMap (fun j : Fin p.bScan =>
      (scanLane p (Words.final p j.val 0)).map bitRow)),
    ("ts bits", (List.finRange p.wTs).map (fun k : Fin p.wTs => bitRow (word (Words.tsBits p k.val)))),
    ("segment bits", (List.finRange p.segWidth).map (fun k : Fin p.segWidth =>
      bitRow (word (Words.segBits p k.val)))),
    ("flag bits", [bitRow isOpen, bitRow isClose])]

def bitRows : List Expr := joinChecks (bitChecks p)

/-! ### Arm and open -/

def armChecks : Checks :=
  [("arm open flag", [(cIn 1 - constE (natWord p.n)) * isOpen,
      (cIn 1 - constE (natWord p.n)) * openInverse - (1 - isOpen)]),
    ("arm segment bound", [isOpen * (constE (natWord (p.sMax - 1)) - cIn 0 - segWord p)]),
    ("arm idx", [idxEff - (1 - isOpen) * cIn 1]),
    ("arm D_seen headers", (List.finRange 12).map (fun i : Fin 12 => word (Words.seenPrev i.val) -
      (isOpen * constE (headerWords p i.val) + (1 - isOpen) * cIn (26 + i.val)))),
    ("arm D_pre", (List.finRange 8).map (fun i : Fin 8 =>
      selectRow isOpen (cOut (18 + i.val)) (word (Words.proposal i.val)) (cIn (18 + i.val)))),
    ("arm eta", (List.finRange 3).map (fun i : Fin 3 =>
      selectRow isOpen (cOut (3 + i.val)) (word (Words.etaFresh i.val)) (cIn (3 + i.val)))),
    ("arm start products", (List.finRange 4).flatMap (fun s : Fin 4 =>
      (List.finRange 3).map fun c : Fin 3 =>
        startWord p s c - ((1 - isOpen) * cIn (6 + 3 * s.val + c.val) + isOpen)))]

def armRows : List Expr := joinChecks (armChecks p)

/-! ### Operation rows -/

/-- The long-list branch preserves O7's per-bit rows for arbitrary geometries.
See `PaddingZero.paddingRows_hold_iff`. -/
def paddingRows (gate : Expr) (bits : List Expr) : List Expr :=
  if bits.length < fieldModulus then [gate * Expr.sum bits]
  else bits.map (fun x => gate * x)

/-- The gated write stamp of slot `j`: `wt′_j = (1 − pad_j) · wt_j`, so a pad slot's write tuple
is the pad tuple. -/
def stampRow (j : ℕ) : Expr := gatedWt p j - (1 - Sym.pad p j) * wt p j

def slotChecks (j : Fin p.bOps) : Checks :=
  [(s!"O2 slot {j.val}", [cnt p j - (cntBefore p j + (1 - Sym.pad p j))]),
    (s!"O3 slot {j.val}", [(1 - isWrite p j) * (vw p j - vr p j)]),
    (s!"O4 slot {j.val}", [(1 - Sym.pad p j) * (wt p j - rt p j - 1 - diff p j)]),
    (s!"O5 slot {j.val}", [isWrite p j * (1 - isRam p j)]),
    (s!"O6 slot {j.val}", ((List.finRange p.addrWidth).filter (fun k : Fin p.addrWidth => p.r ≤ k.val)).map
        (fun k : Fin p.addrWidth => (1 - isRam p j) * addrBit p j k.val) ++
      ((List.finRange p.addrWidth).filter (fun k : Fin p.addrWidth => p.μ ≤ k.val)).map
        (fun k : Fin p.addrWidth => isRam p j * addrBit p j k.val)),
    (s!"O7 slot {j.val}", paddingRows (Sym.pad p j) (opLane p j).tail),
    (s!"O9 stamp slot {j.val}", [stampRow p j])] ++
  (List.finRange 3).flatMap fun c : Fin 3 =>
    [(s!"O8 slot {j.val} copy {c.val}", [productRow p c (opsProductAfter p 0 c j.val)
        (opsProductAfter p 0 c (j.val + 1)) (rt p j) (globalIndex p j) (vr p j)]),
      (s!"O9 slot {j.val} copy {c.val}", [productRow p c (opsProductAfter p 1 c j.val)
        (opsProductAfter p 1 c (j.val + 1)) (gatedWt p j) (globalIndex p j) (vw p j)])]

def slotRows (j : Fin p.bOps) : List Expr := joinChecks (slotChecks p j)

/-! ### Scan rows -/

def scanChecks (j : Fin p.bScan) : Checks :=
  (List.finRange 3).flatMap fun c : Fin 3 =>
    [(s!"S2 slot {j.val} copy {c.val}", [productRow p c (scanProductAfter p 0 c j.val)
        (scanProductAfter p 0 c (j.val + 1)) (scanStamp p (Words.initial p j 0)) (scanIndex p j)
        (scanValue (Words.initial p j 0))]),
      (s!"S3 slot {j.val} copy {c.val}", [productRow p c (scanProductAfter p 1 c j.val)
        (scanProductAfter p 1 c (j.val + 1)) (scanStamp p (Words.final p j 0)) (scanIndex p j)
        (scanValue (Words.final p j 0))])]

def scanRows (j : Fin p.bScan) : List Expr := joinChecks (scanChecks p j)

/-! ### Boundary rows and close -/

def closeChecks : Checks :=
  [("boundary ts", [cOut 2 - (cIn 2 + cntBefore p p.bOps)]),
    ("boundary ts bits", [cOut 2 - tsWord p]),
    ("boundary idx", [cOut 1 - (idxEff + 1)]),
    ("boundary products", (List.finRange 3).flatMap fun c : Fin 3 =>
      [cOut (6 + c.val) - opsProductAfter p 0 c p.bOps,
        cOut (9 + c.val) - opsProductAfter p 1 c p.bOps,
        cOut (12 + c.val) - scanProductAfter p 0 c p.bScan,
        cOut (15 + c.val) - scanProductAfter p 1 c p.bScan]),
    ("close flag", [(cOut 1 - constE (natWord p.n)) * isClose,
      (cOut 1 - constE (natWord p.n)) * closeInverse - (1 - isClose)]),
    ("close D_seen.ops = D_pre.ops",
      (List.finRange 4).map (fun i : Fin 4 => isClose * (cOut (26 + i.val) - cOut (18 + i.val)))),
    ("close D_seen.is = D_mem",
      (List.finRange 4).map (fun i : Fin 4 => isClose * (cOut (30 + i.val) - cIn (38 + i.val)))),
    ("close D_seen.fs = D_pre.fs",
      (List.finRange 4).map (fun i : Fin 4 => isClose * (cOut (34 + i.val) - cOut (22 + i.val)))),
    ("close product equation", (List.finRange 3).map fun c : Fin 3 =>
      isClose * (cOut (12 + c.val) * cOut (9 + c.val) - cOut (6 + c.val) * cOut (15 + c.val))),
    ("close seg_idx", [cOut 0 - (cIn 0 + isClose)]),
    ("close D_mem", (List.finRange 4).map (fun i : Fin 4 =>
      selectRow isClose (cOut (38 + i.val)) (cOut (22 + i.val)) (cIn (38 + i.val))))]

def closeRows : List Expr := joinChecks (closeChecks p)

/-- Every polynomial memory row. -/
def memoryRows : List Expr :=
  bitRows p ++ armRows p ++ (List.finRange p.bOps).flatMap (slotRows p) ++
    (List.finRange p.bScan).flatMap (scanRows p) ++ closeRows p

/-! ### Application rows -/

/-- The application's rows over the witness words. -/
def appRows (app : PortApp p) : List Expr :=
  app.rows.map (Expr.subst fun k => word (Words.appVar p app.toAppShape k))

/-- Every polynomial row of the memory application. -/
def polyRows (app : PortApp p) : List Expr := memoryRows p ++ appRows p app

end Rows

end ProtogaLattice.Exec.Memory
