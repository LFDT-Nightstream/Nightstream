import ProtogaLattice.Implementation.Nebula.Circuit.Carry

/-!
# One memory step's witness and the field equations its rows check

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/StepRows.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. The memory
check is DR-033's: three independent copies over `F`, so the carry has 42 words, each challenge and
running product has a copy `c ∈ {0, 1, 2}` (`eta c`, `opsProductAfter pair c`), and the product,
close and fresh-challenge equations hold for each copy. A factor is `η − word` with the tuple's
word `v + 2^32 · t + 2^(32 + W_ts) · g` (`fingerprintF`), so a product row is one product of two
linear forms. A pad slot is not gated: O7 zeroes its bits, and its write stamp is
`(1 − pad) · wt` (`gatedWt`), so both of its factors are `η`. The carry's offsets are the 42-word
layout's (`carryVector`).

Owns the witness of one invocation of a Nebula memory application and the
field equations that the memory rows check: the rows of SuperNeo's SPEC.md section 7.3, the carry
actions and the two arms of SuperNeo's SPEC.md section 7.5 and Algorithm 7, the three
record chains and the `η` transcript of section 7.4, and the input state digest. The witness also
holds the application's state words and private words; the application's
own rows (section 7.6) are in `PortApp`. Every value the relation needs is a witness
word, so validity is exactly "these equations hold". The refinement to the
typed model and the honest witness are proved elsewhere. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory

/-- The bits of one operation slot (SuperNeo's SPEC.md section 7.2), and the O4 auxiliary word. -/
structure OpSlotBits (p : Geometry) where
  pad : F
  isWrite : F
  isRam : F
  addr : Fin p.addrWidth → F
  vr : Fin 32 → F
  vw : Fin 32 → F
  rt : Fin p.wTs → F
  diff : Fin p.wTs → F

/-- The bits of one scan slot (SuperNeo's SPEC.md section 7.2). -/
structure ScanSlotBits (p : Geometry) where
  value : Fin 32 → F
  stamp : Fin p.wTs → F

/-- The lane bits of an operation slot in field order (SuperNeo's SPEC.md section 7.2). -/
def OpSlotBits.lane {p : Geometry} (slot : OpSlotBits p) : List F :=
  [slot.pad, slot.isWrite, slot.isRam] ++ List.ofFn slot.addr ++ List.ofFn slot.vr ++
    List.ofFn slot.vw ++ List.ofFn slot.rt

/-- The lane bits of a scan slot. -/
def ScanSlotBits.lane {p : Geometry} (slot : ScanSlotBits p) : List F :=
  List.ofFn slot.value ++ List.ofFn slot.stamp

/-- The word counts of an application's circuit side (SuperNeo's SPEC.md section 7.6): its state
words and its private words. -/
structure AppShape where
  width : ℕ
  aux : ℕ

/-- The witness of one invocation. Bit fields are field words that the rows
force into `{0, 1}`. The application words come last. -/
structure StepWitness (p : Geometry) (a : AppShape) where
  carryIn : Fin 42 → F
  carryOut : Fin 42 → F
  proposal : Fin 8 → F
  isOpen : F
  openInverse : F
  isClose : F
  closeInverse : F
  etaFresh : Fin 3 → F
  seenPrev : Fin 12 → F
  idxEff : F
  ops : Fin p.bOps → OpSlotBits p
  initial : Fin p.bScan → ScanSlotBits p
  final : Fin p.bScan → ScanSlotBits p
  tsBits : Fin p.wTs → F
  segBits : Fin p.segWidth → F
  opsProducts : Fin p.bOps → Fin 6 → F
  scanProducts : Fin p.bScan → Fin 6 → F
  appIn : Fin a.width → F
  appOut : Fin a.width → F
  aux : Fin a.aux → F

/-- A field word is a bit. -/
def IsBit (x : F) : Prop := x = 0 ∨ x = 1

/-- Little-endian value of a list of field bits. -/
def chunkWord : List F → F
  | [] => 0
  | b :: bs => b + 2 * chunkWord bs

/-- The little-endian value of a bit vector, in the field. -/
def bitsWord {n : ℕ} (bits : Fin n → F) : F := chunkWord (List.ofFn bits)

/-- DR-033's fingerprint over field words: `η − (v + 2^32 · t + 2^(32 + W_ts) · g)`. -/
def fingerprintF (p : Geometry) (η t g v : F) : F :=
  η - (v + natWord (2 ^ 32) * t + natWord (2 ^ (32 + p.wTs)) * g)

namespace StepWitness

variable {p : Geometry} {a : AppShape} (w : StepWitness p a)

/-! ### Carry fields -/

/-- Word `k` of a carry vector, or `0` beyond it. -/
def carryWord (v : Fin 42 → F) (k : ℕ) : F := if h : k < 42 then v ⟨k, h⟩ else 0

/-- The digest in carry words `start … start + 3`. -/
def carryDigest (v : Fin 42 → F) (start : ℕ) : Digest := fun i => carryWord v (start + i)

def cIn (k : ℕ) : F := carryWord w.carryIn k
def cOut (k : ℕ) : F := carryWord w.carryOut k

/-- The challenge of copy `c` of the output carry, the challenge that this step uses. -/
def eta (c : Fin 3) : F := w.cOut (3 + c.val)

/-- The fresh challenges of the `η` transcript, one a copy. -/
def freshEta : Fin 3 → F := w.etaFresh

/-- The proposed ops and FS roots of the step's witness. -/
def proposalDigest (start : ℕ) : Digest := fun i =>
  if h : start + i < 8 then w.proposal ⟨start + i, h⟩ else 0

/-- The chain digest that link `lane` extends: `seenPrev` words. -/
def previousDigest (start : ℕ) : Digest := fun i =>
  if h : start + i < 12 then w.seenPrev ⟨start + i, h⟩ else 0

/-! ### Slot fields -/

def pad (j : Fin p.bOps) : F := (w.ops j).pad
def isWrite (j : Fin p.bOps) : F := (w.ops j).isWrite
def isRam (j : Fin p.bOps) : F := (w.ops j).isRam
def addr (j : Fin p.bOps) : F := bitsWord (w.ops j).addr
def vr (j : Fin p.bOps) : F := bitsWord (w.ops j).vr
def vw (j : Fin p.bOps) : F := bitsWord (w.ops j).vw
def rt (j : Fin p.bOps) : F := bitsWord (w.ops j).rt
def diff (j : Fin p.bOps) : F := bitsWord (w.ops j).diff

/-- The active count of the slots before `k` (row O2): `cnt_{k−1}`. -/
def cntBefore (k : ℕ) : F := ((List.ofFn fun j => 1 - w.pad j).take k).sum

/-- `wt_j = ts + cnt_j`. -/
def wt (j : Fin p.bOps) : F := w.cIn 2 + w.cntBefore (j.val + 1)

/-- `g_j = addr_j + is_ram_j · R`. -/
def globalIndex (j : Fin p.bOps) : F := w.addr j + w.isRam j * natWord p.romSize

/-- The structural index `idx · B_scan + j` of scan slot `j`. -/
def scanIndex (j : Fin p.bScan) : F := w.idxEff * natWord p.bScan + natWord j

/-- The write stamp of slot `j`'s write tuple: `wt_j` for an active slot, `0` for a pad slot. -/
def gatedWt (j : Fin p.bOps) : F := (1 - w.pad j) * w.wt j

/-! ### Products -/

/-- The products at the start of the step: `1` after an open, the carried
products otherwise. Word `word` of the input carry. -/
def startProduct (word : ℕ) : F := w.isOpen + (1 - w.isOpen) * w.cIn word

/-- Copy `copy` of running product `pair` (0 read, 1 write) after operation slot `k − 1`;
`k = 0` is the start. -/
def opsProductAfter (pair copy : ℕ) (k : ℕ) : F :=
  if k = 0 then w.startProduct (6 + 3 * pair + copy)
  else if h : k - 1 < p.bOps then
    w.opsProducts ⟨k - 1, h⟩ ⟨(3 * pair + copy) % 6, Nat.mod_lt _ (by decide)⟩
  else 0

/-- Copy `copy` of running product `pair` (0 IS, 1 FS) after scan slot `k − 1`. -/
def scanProductAfter (pair copy : ℕ) (k : ℕ) : F :=
  if k = 0 then w.startProduct (12 + 3 * pair + copy)
  else if h : k - 1 < p.bScan then
    w.scanProducts ⟨k - 1, h⟩ ⟨(3 * pair + copy) % 6, Nat.mod_lt _ (by decide)⟩
  else 0

/-! ### Lanes -/

/-- The ops lane, slot-major. -/
def opsLaneBits : List F := (List.ofFn fun j => (w.ops j).lane).flatten

/-- An IS or FS lane, slot-major. -/
def scanLaneBits (slots : Fin p.bScan → ScanSlotBits p) : List F :=
  (List.ofFn fun j => (slots j).lane).flatten

end StepWitness

/-- SuperNeo's SPEC.md section 7.4 packing of field bits: chunks of 63, each read little-endian. -/
def packWords (bits : List F) : List F :=
  if _h : bits = [] then [] else chunkWord (bits.take 63) :: packWords (bits.drop 63)
termination_by bits.length
decreasing_by
  have : 0 < bits.length := List.length_pos_of_ne_nil _h
  simp only [List.length_drop]
  omega

/-- The four words of a Poseidon2 transcript digest over `blocks`. -/
def digestOfBlocks (blocks : List (List F)) : Digest := squeezeDigest (absorbed blocks)

/-- A chain link of SuperNeo's SPEC.md section 7.4 over field words. -/
def chainLink (lane : Lane) (index : F) (previous : Digest) (packed : List F) : Digest :=
  digestOfBlocks [textWords (chainTag lane), index :: digestWords previous, packed]

/-- The header digests that an open resets the three chains to. -/
def headerWords (p : Geometry) (i : ℕ) : F :=
  if i < 4 then hash (.header .ops (planDigest p)) ⟨i % 4, Nat.mod_lt _ (by decide)⟩
  else hash (.header .mem (planDigest p)) ⟨i % 4, Nat.mod_lt _ (by decide)⟩

/-- The polynomial equations of one memory-application invocation: the memory
rows of SuperNeo's SPEC.md section 7.3 and the carry actions with the arms of section 7.5. Indices
follow the 42-word carry order. -/
structure StepWitness.PolyRows {p : Geometry} {a : AppShape} (w : StepWitness p a) : Prop where
  -- O1, S1, and the auxiliary bits
  opsBits : ∀ j, ∀ x ∈ (w.ops j).lane, IsBit x
  diffBits : ∀ j k, IsBit ((w.ops j).diff k)
  initialBits : ∀ j, ∀ x ∈ (w.initial j).lane, IsBit x
  finalBits : ∀ j, ∀ x ∈ (w.final j).lane, IsBit x
  tsBits : ∀ k, IsBit (w.tsBits k)
  segBits : ∀ k, IsBit (w.segBits k)
  openBit : IsBit w.isOpen
  closeBit : IsBit w.isClose
  -- arm: reopen exactly when the input carry is closed
  openZero : (w.cIn 1 - natWord p.n) * w.isOpen = 0
  openTest : (w.cIn 1 - natWord p.n) * w.openInverse = 1 - w.isOpen
  -- open: S_max, then reset to the proposals, fresh challenges, headers
  segRange : w.isOpen * (natWord (p.sMax - 1) - w.cIn 0 - bitsWord w.segBits) = 0
  idxEff : w.idxEff = (1 - w.isOpen) * w.cIn 1
  seenPrev : ∀ i : Fin 12,
    w.seenPrev i = w.isOpen * headerWords p i + (1 - w.isOpen) * w.cIn (26 + i)
  proposed : ∀ i : Fin 8, w.cOut (18 + i) = w.isOpen * w.proposal i + (1 - w.isOpen) * w.cIn (18 + i)
  eta : ∀ i : Fin 3, w.cOut (3 + i) = w.isOpen * w.etaFresh i + (1 - w.isOpen) * w.cIn (3 + i)
  -- operation rows
  readKeeps : ∀ j, (1 - w.isWrite j) * (w.vw j - w.vr j) = 0
  fresh : ∀ j, (1 - w.pad j) * (w.wt j - w.rt j - 1 - w.diff j) = 0
  noRomWrite : ∀ j, w.isWrite j * (1 - w.isRam j) = 0
  romRange : ∀ j (k : Fin p.addrWidth), p.r ≤ k.val → (1 - w.isRam j) * (w.ops j).addr k = 0
  ramRange : ∀ j (k : Fin p.addrWidth), p.μ ≤ k.val → w.isRam j * (w.ops j).addr k = 0
  padZero : ∀ j, ∀ x ∈ ((w.ops j).lane).tail, w.pad j * x = 0
  readProduct : ∀ j (c : Fin 3), w.opsProductAfter 0 c (j.val + 1) =
    w.opsProductAfter 0 c j.val * fingerprintF p (w.eta c) (w.rt j) (w.globalIndex j) (w.vr j)
  writeProduct : ∀ j (c : Fin 3), w.opsProductAfter 1 c (j.val + 1) =
    w.opsProductAfter 1 c j.val * fingerprintF p (w.eta c) (w.gatedWt j) (w.globalIndex j) (w.vw j)
  -- scan rows
  initialProduct : ∀ j (c : Fin 3), w.scanProductAfter 0 c (j.val + 1) =
    w.scanProductAfter 0 c j.val * fingerprintF p (w.eta c) (bitsWord (w.initial j).stamp)
      (w.scanIndex j) (bitsWord (w.initial j).value)
  finalProduct : ∀ j (c : Fin 3), w.scanProductAfter 1 c (j.val + 1) =
    w.scanProductAfter 1 c j.val * fingerprintF p (w.eta c) (bitsWord (w.final j).stamp)
      (w.scanIndex j) (bitsWord (w.final j).value)
  -- boundary rows
  tsOut : w.cOut 2 = w.cIn 2 + w.cntBefore p.bOps
  tsRange : w.cOut 2 = bitsWord w.tsBits
  idxOut : w.cOut 1 = w.idxEff + 1
  productsOut : ∀ c : Fin 3,
    w.cOut (6 + c.val) = w.opsProductAfter 0 c p.bOps ∧
    w.cOut (9 + c.val) = w.opsProductAfter 1 c p.bOps ∧
    w.cOut (12 + c.val) = w.scanProductAfter 0 c p.bScan ∧
    w.cOut (15 + c.val) = w.scanProductAfter 1 c p.bScan
  -- close, exactly when the step sets idx = N
  closeZero : (w.cOut 1 - natWord p.n) * w.isClose = 0
  closeTest : (w.cOut 1 - natWord p.n) * w.closeInverse = 1 - w.isClose
  closeOps : ∀ i : Fin 4, w.isClose * (w.cOut (26 + i) - w.cOut (18 + i)) = 0
  closeInitial : ∀ i : Fin 4, w.isClose * (w.cOut (30 + i) - w.cIn (38 + i)) = 0
  closeFinal : ∀ i : Fin 4, w.isClose * (w.cOut (34 + i) - w.cOut (22 + i)) = 0
  closeProducts : ∀ c : Fin 3, w.isClose *
    (w.cOut (12 + c.val) * w.cOut (9 + c.val) - w.cOut (6 + c.val) * w.cOut (15 + c.val)) = 0
  segOut : w.cOut 0 = w.cIn 0 + w.isClose
  memOut : ∀ i : Fin 4,
    w.cOut (38 + i) = w.isClose * w.cOut (22 + i) + (1 - w.isClose) * w.cIn (38 + i)

/-- Every equation that the circuit of one memory-application invocation
checks, except the output state, which is the step function: the polynomial
rows, the record chains, the challenges, and the input state `zIn`. -/
structure StepWitness.RowsHold {p : Geometry} {a : AppShape} (w : StepWitness p a) (zIn : List F) : Prop
    extends w.PolyRows where
  chainOps : StepWitness.carryDigest w.carryOut 26 =
    chainLink .ops w.idxEff (w.previousDigest 0) (packWords w.opsLaneBits)
  chainInitial : StepWitness.carryDigest w.carryOut 30 =
    chainLink .mem w.idxEff (w.previousDigest 4) (packWords (StepWitness.scanLaneBits w.initial))
  chainFinal : StepWitness.carryDigest w.carryOut 34 =
    chainLink .mem w.idxEff (w.previousDigest 8) (packWords (StepWitness.scanLaneBits w.final))
  freshEta : etaChallenges ⟨planDigest p, (w.cIn 2).val, w.proposalDigest 0,
    StepWitness.carryDigest w.carryIn 38, w.proposalDigest 4⟩ = w.freshEta
  stateIn : stateWords (List.ofFn w.appIn) (List.ofFn w.carryIn) = zIn

end ProtogaLattice.Exec.Memory
