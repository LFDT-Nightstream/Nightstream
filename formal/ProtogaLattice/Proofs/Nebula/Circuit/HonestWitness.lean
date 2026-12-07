import ProtogaLattice.Implementation.Nebula.Circuit.StepInvoke

/-!
# The honest witness of one memory invocation

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/HonestWitness.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. The ring is
`Fin 3 → F` for DR-033's three copies. `opsAfter` and `scanAfter` are each copy's running products
over `F` on that copy's challenge, and the witness writes them in the 42-word carry's order. The
seen digests start at carry word 26.

Owns the honest witness of one memory-application invocation: the field words that an honest prover
writes for a reachable carry, an invocation that the model's `invoke` accepts, and the application's
words. It also owns the inversion of `invoke` into the checks it makes. The row proofs (completeness
of the relation) are in `HonestRows` and `HonestStep`. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

/-! ### Field encodings -/

/-- A Boolean as a field bit. -/
def bitWord (b : Bool) : F := if b then 1 else 0

theorem bitWord_isBit (b : Bool) : IsBit (bitWord b) := by
  cases b
  · exact Or.inl rfl
  · exact Or.inr rfl

theorem toBool_bitWord (b : Bool) : toBool (bitWord b) = b := by
  cases b
  · exact StepWitness.toBool_zero
  · exact StepWitness.toBool_one

/-- The low `n` bits of `x`, little-endian. -/
def natBits (n x : ℕ) : Fin n → F := fun k => bitWord (x.testBit k)

theorem ofFn_natBits (n x : ℕ) : List.ofFn (natBits n x) = (bitsLE n x).map bitWord := by
  apply List.ext_getElem (by simp [bitsLE])
  intro k _ _
  simp [natBits, bitsLE]

theorem bitWord_bits {l : List Bool} : ∀ x ∈ l.map bitWord, IsBit x := by
  intro x member
  obtain ⟨b, -, rfl⟩ := List.mem_map.mp member
  exact bitWord_isBit b

theorem map_toBool_bitWord (l : List Bool) : (l.map bitWord).map toBool = l := by
  simp [List.map_map, Function.comp_def, toBool_bitWord]

theorem bitsNat_natBits {n x : ℕ} (small : x < 2 ^ n) : bitsNat (natBits n x) = x :=
  bitsLE_injective (bitsNat_lt _) small (by
    rw [bitsLE_bitsNat, ofFn_natBits, map_toBool_bitWord])

theorem bitsWord_natBits {n x : ℕ} (small : x < 2 ^ n) : bitsWord (natBits n x) = natWord x := by
  have bits : ∀ k, IsBit (natBits n x k) := fun _ => bitWord_isBit _
  rw [bitsWord_eq bits, bitsNat_natBits small]

/-- The field inverse, `0` at `0`. -/
def fieldInverse (x : F) : F := @Inv.inv (ZMod fieldModulus) _ x

theorem mul_fieldInverse {x : F} (nonzero : x ≠ 0) : x * fieldInverse x = 1 := by
  let : Fact (Nat.Prime fieldModulus) := ⟨Params.v1_prime⟩
  have key : ∀ y : ZMod fieldModulus, y ≠ 0 → y * y⁻¹ = 1 := fun _ h => mul_inv_cancel₀ h
  exact key x nonzero

/-- The bits of a typed operation slot, with O4 difference bits `diff`. -/
def encodeOp (p : Geometry) (s : OpSlot) (diff : ℕ) : OpSlotBits p :=
  ⟨bitWord s.pad, bitWord s.isWrite, bitWord s.isRam, natBits p.addrWidth s.addr, natBits 32 s.vr,
    natBits 32 s.vw, natBits p.wTs s.rt, natBits p.wTs diff⟩

/-- The bits of a typed scan slot. -/
def encodeScan (p : Geometry) (c : ScanSlot) : ScanSlotBits p :=
  ⟨natBits 32 c.value, natBits p.wTs c.stamp⟩

theorem lane_encodeOp (p : Geometry) (s : OpSlot) (diff : ℕ) :
    (encodeOp p s diff).lane = (s.bits p).map bitWord := by
  simp only [OpSlotBits.lane, encodeOp, OpSlot.bits, ofFn_natBits, List.map_append,
    List.map_cons, List.cons_append, List.nil_append]

theorem lane_encodeScan (p : Geometry) (c : ScanSlot) :
    (encodeScan p c).lane = (c.bits p).map bitWord := by
  simp only [ScanSlotBits.lane, encodeScan, ScanSlot.bits, ofFn_natBits, List.map_append]

theorem decode_encodeOp {p : Geometry} {s : OpSlot} (fits : s.Fits p) (diff : ℕ) :
    (encodeOp p s diff).decode = s := by
  obtain ⟨addr, vr, vw, rt⟩ := fits
  simp only [OpSlotBits.decode, encodeOp, toBool_bitWord, bitsNat_natBits addr,
    bitsNat_natBits vr, bitsNat_natBits vw, bitsNat_natBits rt]

theorem decode_encodeScan {p : Geometry} {c : ScanSlot} (fits : c.Fits p) :
    (encodeScan p c).decode = c := by
  obtain ⟨value, stamp⟩ := fits
  simp only [ScanSlotBits.decode, encodeScan, bitsNat_natBits value, bitsNat_natBits stamp]

/-! ### The invocation -/

namespace Honest

variable (p : Geometry) (c : MemoryCarry) {σ : Type} (inv : Invocation σ Digest)

/-- The carry that `step` starts from: the arm's open on a closed carry. -/
def start : MemoryCarry := if c.idx = p.n then openedCarry (setup p) c inv.proposal else c

/-- The carry after `advance`. -/
def stepped : MemoryCarry := advance (setup p) (start p c inv) inv.records

/-- The carry after the step: closed when `advance` sets `idx = N`. -/
def finished : MemoryCarry :=
  let d := stepped p c inv
  if d.idx = p.n then { d with memRoot := d.proposed.2, segIdx := d.segIdx + 1 } else d

/-- The checks that `close` makes. -/
def CloseChecks (d : MemoryCarry) : Prop :=
  d.seen.ops = d.proposed.1 ∧ d.seen.initial = d.memRoot ∧ d.seen.final = d.proposed.2 ∧
    d.products.initial * d.products.write = d.products.read * d.products.final

/-- What `invoke` checks: the segment bound of an open, the step rows, and the
close checks when the step closes. -/
structure Accepted : Prop where
  segBelow : c.idx = p.n → c.segIdx < p.sMax
  rows : StepRows p c.ts inv.records
  closes : (stepped p c inv).idx = p.n → CloseChecks (stepped p c inv)

theorem start_ts : (start p c inv).ts = c.ts := by
  unfold start
  split <;> rfl

/-- `invoke` succeeds exactly through its checks, and returns `finished`. -/
theorem accepted {c' : MemoryCarry} (accepts : invoke (setup p) c inv = some c') :
    Accepted p c inv ∧ c' = finished p c inv := by
  simp only [invoke] at accepts
  rw [show (setup p).geometry.n = p.n from rfl] at accepts
  have segBelow : c.idx = p.n → c.segIdx < p.sMax := by
    intro opens
    by_contra no
    rw [ite_eq_left opens, Protocols.Memory.openSegment,
      ite_eq_right (show ¬ c.segIdx < (setup p).geometry.sMax from no)] at accepts
    simp at accepts
  have opened : (if c.idx = p.n then Protocols.Memory.openSegment (setup p) c inv.proposal
      else some c) =
      some (start p c inv) := by
    unfold start
    by_cases opens : c.idx = p.n
    · rw [ite_eq_left opens, ite_eq_left opens, Protocols.Memory.openSegment,
        ite_eq_left (show c.segIdx < (setup p).geometry.sMax from segBelow opens)]
    · rw [ite_eq_right opens, ite_eq_right opens]
  rw [opened, Option.bind_some] at accepts
  have rows : StepRows p c.ts inv.records := by
    by_contra no
    rw [stepSegment, ite_eq_right (by rw [start_ts]; exact no)] at accepts
    simp at accepts
  rw [stepSegment, ite_eq_left (by rw [start_ts]; exact rows), Option.bind_some] at accepts
  change finishStep (setup p) (stepped p c inv) = some c' at accepts
  unfold finishStep at accepts
  by_cases closes : (stepped p c inv).idx = p.n
  · rw [ite_eq_left (show (stepped p c inv).idx = (setup p).geometry.n from closes), closeSegment]
      at accepts
    by_cases checks : CloseChecks (stepped p c inv)
    · rw [ite_eq_left (by unfold CloseChecks at checks; exact checks)] at accepts
      refine ⟨⟨segBelow, rows, fun _ => checks⟩, ?_⟩
      unfold finished
      rw [ite_eq_left closes]
      exact (Option.some.inj accepts).symm
    · rw [ite_eq_right (by unfold CloseChecks at checks; exact checks)] at accepts
      simp at accepts
  · rw [ite_eq_right (show ¬ (stepped p c inv).idx = (setup p).geometry.n from closes)] at accepts
    refine ⟨⟨segBelow, rows, fun h => absurd h closes⟩, ?_⟩
    unfold finished
    rw [ite_eq_right closes]
    exact (Option.some.inj accepts).symm

/-! ### The witness -/

/-- Operation slot `j` of the invocation's records. -/
def opSlot (j : ℕ) : OpSlot := inv.records.ops.getD j OpSlot.padSlot

/-- IS slot `j` of the invocation's records. -/
def initialSlot (j : ℕ) : ScanSlot := inv.records.initialScan.getD j ⟨0, 0⟩

/-- FS slot `j` of the invocation's records. -/
def finalSlot (j : ℕ) : ScanSlot := inv.records.finalScan.getD j ⟨0, 0⟩

/-- The write stamp of slot `j`: the entry timestamp plus the active slots up
to and including `j` (row O2). -/
def writeStamp (j : ℕ) : ℕ := c.ts + activeLength (inv.records.ops.take (j + 1))

/-- The O4 difference word of slot `j`. -/
def diff (j : ℕ) : ℕ := writeStamp c inv j - (opSlot inv j).rt - 1

/-- The challenges that an open draws (DR-033's transcript, SuperNeo's SPEC.md section 7.4). -/
def fresh : Fin 3 → F :=
  etaChallenges ⟨planDigest p, c.ts, inv.proposal.1, c.memRoot, inv.proposal.2⟩

/-- Copy `copy` of the read and write products after the first `k` operation slots (rows O8
and O9), on the copy's challenge. -/
def opsAfter (copy : Fin 3) (k : ℕ) : F × F :=
  ((start p c inv).products.read copy *
      (opsFactors p ((start p c inv).eta copy) c.ts (inv.records.ops.take k)).1,
    (start p c inv).products.write copy *
      (opsFactors p ((start p c inv).eta copy) c.ts (inv.records.ops.take k)).2)

/-- Copy `copy` of the IS and FS products after the first `k` scan slots (rows S2 and S3), on the
copy's challenge. -/
def scanAfter (copy : Fin 3) (k : ℕ) : F × F :=
  ((start p c inv).products.initial copy * scanFactor p ((start p c inv).eta copy)
      ((start p c inv).idx * p.bScan) (inv.records.initialScan.take k),
    (start p c inv).products.final copy * scanFactor p ((start p c inv).eta copy)
      ((start p c inv).idx * p.bScan) (inv.records.finalScan.take k))

/-- The honest witness of the invocation, with the application's input,
output, and private words. -/
def witness {a : AppShape} (appIn appOut : Fin a.width → F) (aux : Fin a.aux → F) :
    StepWitness p a where
  carryIn := carryVector c
  carryOut := carryVector (finished p c inv)
  proposal i :=
    if h : i.val < 4 then inv.proposal.1 ⟨i.val, h⟩ else inv.proposal.2 ⟨i.val - 4, by omega⟩
  isOpen := bitWord (decide (c.idx = p.n))
  openInverse := fieldInverse (natWord c.idx - natWord p.n)
  isClose := bitWord (decide ((stepped p c inv).idx = p.n))
  closeInverse := fieldInverse (natWord (stepped p c inv).idx - natWord p.n)
  etaFresh := fresh p c inv
  seenPrev i := carryVector (start p c inv) ⟨26 + i.val, by omega⟩
  idxEff := natWord (start p c inv).idx
  ops j := encodeOp p (opSlot inv j) (diff c inv j)
  initial j := encodeScan p (initialSlot inv j)
  final j := encodeScan p (finalSlot inv j)
  tsBits := natBits p.wTs (stepped p c inv).ts
  segBits := natBits p.segWidth (p.sMax - 1 - c.segIdx)
  opsProducts j := ![(opsAfter p c inv 0 (j + 1)).1, (opsAfter p c inv 1 (j + 1)).1,
    (opsAfter p c inv 2 (j + 1)).1, (opsAfter p c inv 0 (j + 1)).2,
    (opsAfter p c inv 1 (j + 1)).2, (opsAfter p c inv 2 (j + 1)).2]
  scanProducts j := ![(scanAfter p c inv 0 (j + 1)).1, (scanAfter p c inv 1 (j + 1)).1,
    (scanAfter p c inv 2 (j + 1)).1, (scanAfter p c inv 0 (j + 1)).2,
    (scanAfter p c inv 1 (j + 1)).2, (scanAfter p c inv 2 (j + 1)).2]
  appIn := appIn
  appOut := appOut
  aux := aux

end Honest

end ProtogaLattice.Exec.Memory
