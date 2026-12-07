import ProtogaLattice.Implementation.Nebula.Circuit.WitnessWords

/-!
# The symbolic step witness over the witness words

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/RowExprs.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. The
challenges and running products are copy-indexed for DR-033's three copies over `F`, over the
42-word carry, and the fingerprint is DR-033's `η − word` over `F` (`fingerprintE`), with no
expressions over `K`.

Owns the symbolic step witness: one expression per witness value over the
word variables of `Words` (variable `k` is witness word `k`), and the
evaluation of each against `StepWitness.ofWords`. A circuit substitutes its
witness wires for the word variables. It does not own the row list. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory

namespace Expr

@[simp] theorem eval_zero (env : Env) : (0 : Expr).eval env = 0 := rfl
@[simp] theorem eval_one (env : Env) : (1 : Expr).eval env = 1 := rfl
@[simp] theorem eval_two (env : Env) : (2 : Expr).eval env = 2 := rfl

/-- Replace each variable `k` with `wires k`. -/
def subst (wires : ℕ → Expr) : Expr → Expr
  | .var k => wires k
  | .const value => .const value
  | .add left right => .add (subst wires left) (subst wires right)
  | .mul left right => .mul (subst wires left) (subst wires right)

theorem eval_subst (wires : ℕ → Expr) (env : Env) (e : Expr) :
    (subst wires e).eval env = e.eval fun k => (wires k).eval env := by
  induction e with
  | var k => rfl
  | const value => rfl
  | add left right ihl ihr => simp [subst, Expr.eval, ihl, ihr]
  | mul left right ihl ihr => simp [subst, Expr.eval, ihl, ihr]

theorem varsSatisfy_subst (wires : ℕ → Expr) (allowed : ℕ → Prop)
    (each : ∀ k, (wires k).VarsSatisfy allowed) (e : Expr) :
    (subst wires e).VarsSatisfy allowed := by
  induction e with
  | var k => exact each k
  | const value => trivial
  | add left right ihl ihr => exact ⟨ihl, ihr⟩
  | mul left right ihl ihr => exact ⟨ihl, ihr⟩

/-- The sum of a list of expressions. -/
def sum : List Expr → Expr
  | [] => 0
  | e :: rest => e + sum rest

theorem eval_sum (env : Env) (l : List Expr) :
    (sum l).eval env = (l.map (Expr.eval env)).sum := by
  induction l with
  | nil => rfl
  | cons e rest ih => simp [sum, ih]

/-- `acc + Σ_k 2^(start + k) · b_k`. The sum nests to the left, so each bit
adds one nesting level; a package decoder reads a 63-bit chunk without deep
recursion. -/
def chunkFrom (acc : Expr) (start : ℕ) : List Expr → Expr
  | [] => acc
  | b :: bs => chunkFrom (acc + .const ((2 : F) ^ start) * b) (start + 1) bs

/-- The little-endian value of a list of bit expressions. -/
def chunk : List Expr → Expr
  | [] => 0
  | b :: bs => chunkFrom b 1 bs

theorem eval_chunkFrom (env : Env) (acc : Expr) (start : ℕ) (l : List Expr) :
    (chunkFrom acc start l).eval env =
      acc.eval env + 2 ^ start * chunkWord (l.map (Expr.eval env)) := by
  induction l generalizing acc start with
  | nil => simp [chunkFrom, chunkWord]
  | cons b bs ih =>
    rw [chunkFrom, ih]
    simp only [Expr.eval_hadd, Expr.eval_hmul, List.map_cons, chunkWord]
    change acc.eval env + 2 ^ start * b.eval env + _ = _
    rw [pow_succ, mul_add, ← add_assoc, mul_assoc]

theorem eval_chunk (env : Env) (l : List Expr) :
    (chunk l).eval env = chunkWord (l.map (Expr.eval env)) := by
  cases l with
  | nil => rfl
  | cons b bs => rw [chunk, eval_chunkFrom, pow_one]; rfl

/-- The little-endian value of a bit vector of expressions. -/
def bits {n : ℕ} (f : Fin n → Expr) : Expr := chunk (List.ofFn f)

theorem eval_bits (env : Env) {n : ℕ} (f : Fin n → Expr) :
    (bits f).eval env = bitsWord fun k => (f k).eval env := by
  rw [bits, eval_chunk, List.map_ofFn]
  rfl

/-- SuperNeo's SPEC.md section 7.4 packing of bit expressions: chunks of 63. -/
def pack (l : List Expr) : List Expr :=
  if _h : l = [] then [] else chunk (l.take 63) :: pack (l.drop 63)
termination_by l.length
decreasing_by
  have : 0 < l.length := List.length_pos_of_ne_nil _h
  simp only [List.length_drop]
  omega

theorem eval_pack (env : Env) (l : List Expr) :
    (pack l).map (Expr.eval env) = packWords (l.map (Expr.eval env)) := by
  induction l using pack.induct with
  | case1 => simp [pack, packWords]
  | case2 l nonempty ih =>
    have mapped : l.map (Expr.eval env) ≠ [] := by simpa using nonempty
    rw [pack, dite_eq_right nonempty, packWords, dite_eq_right mapped, List.map_cons, ih, eval_chunk,
      List.map_take, List.map_drop]

end Expr

/-- A field word as a constant expression. -/
def constE (x : F) : Expr := .const x

/-- The symbolic fingerprint of DR-033: `η − (v + 2^32 · t + 2^(32 + W_ts) · g)`. Every term is
affine in the words when `t`, `g` and `v` are. -/
def fingerprintE (p : Geometry) (η t g v : Expr) : Expr :=
  η - (v + constE (natWord (2 ^ 32)) * t + constE (natWord (2 ^ (32 + p.wTs))) * g)

theorem eval_fingerprintE (env : Env) (p : Geometry) (η t g v : Expr) :
    (fingerprintE p η t g v).eval env =
      fingerprintF p (η.eval env) (t.eval env) (g.eval env) (v.eval env) := by
  simp [fingerprintE, fingerprintF, constE]

namespace Sym

variable (p : Geometry)

def word (k : ℕ) : Expr := .var k

def carryWord (base : ℕ → ℕ) (k : ℕ) : Expr := if k < 42 then word (base k) else 0

def cIn (k : ℕ) : Expr := carryWord Words.carryIn k
def cOut (k : ℕ) : Expr := carryWord Words.carryOut k

def eta (c : ℕ) : Expr := cOut (3 + c)

def isOpen : Expr := word Words.isOpen
def openInverse : Expr := word Words.openInverse
def isClose : Expr := word Words.isClose
def closeInverse : Expr := word Words.closeInverse
def idxEff : Expr := word Words.idxEff

def pad (j : ℕ) : Expr := word (Words.op p j Words.opPad)
def isWrite (j : ℕ) : Expr := word (Words.op p j Words.opIsWrite)
def isRam (j : ℕ) : Expr := word (Words.op p j Words.opIsRam)
def addrBit (j k : ℕ) : Expr := word (Words.op p j (Words.opAddr k))
def vrBit (j k : ℕ) : Expr := word (Words.op p j (Words.opVr p k))
def vwBit (j k : ℕ) : Expr := word (Words.op p j (Words.opVw p k))
def rtBit (j k : ℕ) : Expr := word (Words.op p j (Words.opRt p k))
def diffBit (j k : ℕ) : Expr := word (Words.op p j (Words.opDiff p k))

def addr (j : ℕ) : Expr := Expr.bits fun k : Fin p.addrWidth => addrBit p j k
def vr (j : ℕ) : Expr := Expr.bits fun k : Fin 32 => vrBit p j k
def vw (j : ℕ) : Expr := Expr.bits fun k : Fin 32 => vwBit p j k
def rt (j : ℕ) : Expr := Expr.bits fun k : Fin p.wTs => rtBit p j k
def diff (j : ℕ) : Expr := Expr.bits fun k : Fin p.wTs => diffBit p j k

/-- The lane bits of operation slot `j`, in SuperNeo's SPEC.md section 7.2 order. -/
def opLane (j : ℕ) : List Expr :=
  [pad p j, isWrite p j, isRam p j] ++ List.ofFn (fun k : Fin p.addrWidth => addrBit p j k) ++
    List.ofFn (fun k : Fin 32 => vrBit p j k) ++ List.ofFn (fun k : Fin 32 => vwBit p j k) ++
    List.ofFn (fun k : Fin p.wTs => rtBit p j k)

/-- Word `k` of the scan slot that starts at word `base`. -/
def scanValueBit (base k : ℕ) : Expr := word (base + Words.scanValue k)
def scanStampBit (base k : ℕ) : Expr := word (base + Words.scanStamp k)
def scanValue (base : ℕ) : Expr := Expr.bits fun k : Fin 32 => scanValueBit base k
def scanStamp (base : ℕ) : Expr := Expr.bits fun k : Fin p.wTs => scanStampBit base k

def scanLane (base : ℕ) : List Expr :=
  List.ofFn (fun k : Fin 32 => scanValueBit base k) ++
    List.ofFn (fun k : Fin p.wTs => scanStampBit base k)

def tsWord : Expr := Expr.bits fun k : Fin p.wTs => word (Words.tsBits p k)
def segWord : Expr := Expr.bits fun k : Fin p.segWidth => word (Words.segBits p k)

/-- The counter `cnt_j` of slot `j` (row O2). -/
def cnt (j : ℕ) : Expr := word (Words.cnt p j)

/-- `cnt` before slot `k`: `0`, then the counter of slot `k − 1`. -/
def cntBefore (k : ℕ) : Expr := if k = 0 then 0 else cnt p (k - 1)

def wt (j : ℕ) : Expr := cIn 2 + cnt p j

def globalIndex (j : ℕ) : Expr := addr p j + isRam p j * constE (natWord p.romSize)

def scanIndex (j : ℕ) : Expr := idxEff * constE (natWord p.bScan) + constE (natWord j)

/-- Copy `copy` of start product `s` (0 RS, 1 WS, 2 IS, 3 FS). -/
def startWord (s copy : ℕ) : Expr := word (Words.start p s copy)

/-- The gated write stamp `wt′_j` of slot `j`. -/
def gatedWt (j : ℕ) : Expr := word (Words.gatedWt p j)

def opsProductAfter (pair copy k : ℕ) : Expr :=
  if k = 0 then startWord p pair copy
  else if k - 1 < p.bOps then word (Words.opsProducts p (k - 1) ((3 * pair + copy) % 6))
  else 0

def scanProductAfter (pair copy k : ℕ) : Expr :=
  if k = 0 then startWord p (2 + pair) copy
  else if k - 1 < p.bScan then word (Words.scanProducts p (k - 1) ((3 * pair + copy) % 6))
  else 0

end Sym

/-! ### Evaluation against the decoded witness -/

namespace Sym

variable (p : Geometry) (a : AppShape) (v : ℕ → F)

local notation "W" => StepWitness.ofWords p a v

omit p a in
theorem eval_carryWord (base : ℕ → ℕ) (k : ℕ) (c : Fin 42 → F)
    (same : ∀ i : Fin 42, c i = v (base i)) :
    (carryWord base k).eval v = StepWitness.carryWord c k := by
  unfold carryWord StepWitness.carryWord
  split <;> simp_all [word]

theorem eval_cIn (k : ℕ) : (cIn k).eval v = (W).cIn k :=
  eval_carryWord v _ k _ fun _ => rfl

theorem eval_cOut (k : ℕ) : (cOut k).eval v = (W).cOut k :=
  eval_carryWord v _ k _ fun _ => rfl

theorem eval_eta (c : Fin 3) : (eta c).eval v = (W).eta c := by
  rw [eta, StepWitness.eta, eval_cOut p a v]

theorem eval_addr (j : Fin p.bOps) : (addr p j).eval v = (W).addr j := by
  rw [addr, Expr.eval_bits]
  rfl

theorem eval_vr (j : Fin p.bOps) : (vr p j).eval v = (W).vr j := by
  rw [vr, Expr.eval_bits]
  rfl

theorem eval_vw (j : Fin p.bOps) : (vw p j).eval v = (W).vw j := by
  rw [vw, Expr.eval_bits]
  rfl

theorem eval_rt (j : Fin p.bOps) : (rt p j).eval v = (W).rt j := by
  rw [rt, Expr.eval_bits]
  rfl

theorem eval_diff (j : Fin p.bOps) : (diff p j).eval v = (W).diff j := by
  rw [diff, Expr.eval_bits]
  rfl

theorem eval_opLane (j : Fin p.bOps) : (opLane p j).map (Expr.eval v) = ((W).ops j).lane := by
  simp [opLane, OpSlotBits.lane, List.map_ofFn, Function.comp_def, StepWitness.ofWords,
    OpSlotBits.ofWords, pad, isWrite, isRam, addrBit, vrBit, vwBit, rtBit, word]

theorem eval_initialLane (j : Fin p.bScan) :
    (scanLane p (Words.initial p j 0)).map (Expr.eval v) = ((W).initial j).lane := by
  simp [scanLane, ScanSlotBits.lane, List.map_ofFn, Function.comp_def, StepWitness.ofWords,
    ScanSlotBits.ofWords, scanValueBit, scanStampBit, word]

theorem eval_finalLane (j : Fin p.bScan) :
    (scanLane p (Words.final p j 0)).map (Expr.eval v) = ((W).final j).lane := by
  simp [scanLane, ScanSlotBits.lane, List.map_ofFn, Function.comp_def, StepWitness.ofWords,
    ScanSlotBits.ofWords, scanValueBit, scanStampBit, word]

theorem eval_initialValue (j : Fin p.bScan) :
    (scanValue (Words.initial p j 0)).eval v = bitsWord ((W).initial j).value := by
  rw [scanValue, Expr.eval_bits]
  rfl

theorem eval_initialStamp (j : Fin p.bScan) :
    (scanStamp p (Words.initial p j 0)).eval v = bitsWord ((W).initial j).stamp := by
  rw [scanStamp, Expr.eval_bits]
  rfl

theorem eval_finalValue (j : Fin p.bScan) :
    (scanValue (Words.final p j 0)).eval v = bitsWord ((W).final j).value := by
  rw [scanValue, Expr.eval_bits]
  rfl

theorem eval_finalStamp (j : Fin p.bScan) :
    (scanStamp p (Words.final p j 0)).eval v = bitsWord ((W).final j).stamp := by
  rw [scanStamp, Expr.eval_bits]
  rfl

theorem eval_tsWord : (tsWord p).eval v = bitsWord (W).tsBits := by
  rw [tsWord, Expr.eval_bits]
  rfl

theorem eval_segWord : (segWord p).eval v = bitsWord (W).segBits := by
  rw [segWord, Expr.eval_bits]
  rfl

omit a in
theorem eval_cntBefore (k : ℕ) :
    (cntBefore p k).eval v = if k = 0 then 0 else v (Words.cnt p (k - 1)) := by
  unfold cntBefore
  split <;> rfl

theorem eval_wt (j : ℕ) : (wt p j).eval v = (W).cIn 2 + v (Words.cnt p j) := by
  simp only [wt, Expr.eval_hadd, eval_cIn p a v]
  rfl

theorem eval_globalIndex (j : Fin p.bOps) : (globalIndex p j).eval v = (W).globalIndex j := by
  simp only [globalIndex, StepWitness.globalIndex, Expr.eval_hadd, Expr.eval_hmul,
    eval_addr p a v, constE, Expr.eval_const]
  rfl

theorem eval_scanIndex (j : Fin p.bScan) : (scanIndex p j).eval v = (W).scanIndex j := by
  simp only [scanIndex, StepWitness.scanIndex, Expr.eval_hadd, Expr.eval_hmul,
    constE, Expr.eval_const]
  rfl

omit a in
theorem eval_opsProductAfter_zero (pair copy : ℕ) :
    (opsProductAfter p pair copy 0).eval v = v (Words.start p pair copy) := rfl

omit a in
theorem eval_scanProductAfter_zero (pair copy : ℕ) :
    (scanProductAfter p pair copy 0).eval v = v (Words.start p (2 + pair) copy) := rfl

theorem eval_opsProductAfter_succ (pair copy k : ℕ) :
    (opsProductAfter p pair copy (k + 1)).eval v = (W).opsProductAfter pair copy (k + 1) := by
  unfold opsProductAfter StepWitness.opsProductAfter
  rw [ite_eq_right (Nat.succ_ne_zero k), ite_eq_right (Nat.succ_ne_zero k)]
  split_ifs <;> rfl

theorem eval_scanProductAfter_succ (pair copy k : ℕ) :
    (scanProductAfter p pair copy (k + 1)).eval v = (W).scanProductAfter pair copy (k + 1) := by
  unfold scanProductAfter StepWitness.scanProductAfter
  rw [ite_eq_right (Nat.succ_ne_zero k), ite_eq_right (Nat.succ_ne_zero k)]
  split_ifs <;> rfl

end Sym

end ProtogaLattice.Exec.Memory
