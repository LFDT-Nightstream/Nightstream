import ProtogaLattice.Implementation.Nebula.Circuit.StepRows

/-!
# The word layout of one memory step's witness

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/WitnessWords.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. With
DR-033's three copies over `F` the carry has 42 words, the fresh challenges 3, the running products
6 a slot and the start products 12, there are no factor words, and an operation slot has one gated
write stamp (`gatedWt`), so every offset after the carry moves.

Owns the word layout of a memory-application step witness: the index of
every witness field in the application's witness words, and the decoding of a
word vector into a `StepWitness`. The memory words come first; the
application's input, output, and private words follow them. The circuit reads
its witness wires and the Rust prover writes its witness vector with this
layout. It does not own any row. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory

namespace Words

variable (p : Geometry)

/-- Words of one operation slot: the lane bits of SuperNeo's SPEC.md section 7.2, then the O4
difference bits. -/
def opWords : ℕ := p.opWidth + p.wTs

def carryIn (i : ℕ) : ℕ := i
def carryOut (i : ℕ) : ℕ := 42 + i
def proposal (i : ℕ) : ℕ := 84 + i
def isOpen : ℕ := 92
def openInverse : ℕ := 93
def isClose : ℕ := 94
def closeInverse : ℕ := 95
def etaFresh (i : ℕ) : ℕ := 96 + i
def seenPrev (i : ℕ) : ℕ := 99 + i
def idxEff : ℕ := 111

/-- Word `k` of operation slot `j`. -/
def op (j k : ℕ) : ℕ := 112 + j * opWords p + k

def initialStart : ℕ := 112 + p.bOps * opWords p

/-- Word `k` of IS slot `j`. -/
def initial (j k : ℕ) : ℕ := initialStart p + j * p.scanWidth + k

def finalStart : ℕ := initialStart p + p.bScan * p.scanWidth

/-- Word `k` of FS slot `j`. -/
def final (j k : ℕ) : ℕ := finalStart p + j * p.scanWidth + k

def tsBits (k : ℕ) : ℕ := finalStart p + p.bScan * p.scanWidth + k
def segBits (k : ℕ) : ℕ := tsBits p p.wTs + k
/-- Copy `c` of the running product `pair` (0 read, 1 write) after operation slot `j`:
word `3 · pair + c` of the slot's six. -/
def opsProducts (j c : ℕ) : ℕ := segBits p p.segWidth + 6 * j + c
def scanProducts (j c : ℕ) : ℕ := opsProducts p p.bOps 0 + 6 * j + c

/-- The counter `cnt_j` of operation slot `j` (row O2). -/
def cnt (j : ℕ) : ℕ := scanProducts p p.bScan 0 + j

/-- Copy `copy` of start product `s` (0 RS, 1 WS, 2 IS, 3 FS). -/
def start (s copy : ℕ) : ℕ := cnt p p.bOps + 3 * s + copy

/-- The gated write stamp `wt′_j = (1 − pad_j) · wt_j` of operation slot `j`. -/
def gatedWt (j : ℕ) : ℕ := start p 4 0 + j

/-- The number of memory words. The application's words follow them. -/
def memoryCount : ℕ := gatedWt p p.bOps

variable (a : AppShape)

def appIn (i : ℕ) : ℕ := memoryCount p + i
def appOut (i : ℕ) : ℕ := memoryCount p + a.width + i
def aux (i : ℕ) : ℕ := memoryCount p + 2 * a.width + i

/-- The number of witness words. -/
def count : ℕ := memoryCount p + 2 * a.width + a.aux

/-! Offsets inside an operation slot and a scan slot. -/

def opPad : ℕ := 0
def opIsWrite : ℕ := 1
def opIsRam : ℕ := 2
def opAddr (k : ℕ) : ℕ := 3 + k
def opVr (k : ℕ) : ℕ := 3 + p.addrWidth + k
def opVw (k : ℕ) : ℕ := 3 + p.addrWidth + 32 + k
def opRt (k : ℕ) : ℕ := 3 + p.addrWidth + 64 + k
def opDiff (k : ℕ) : ℕ := p.opWidth + k
def scanValue (k : ℕ) : ℕ := k
def scanStamp (k : ℕ) : ℕ := 32 + k

end Words

variable {p : Geometry}

/-- The operation slot `j` of a word vector. -/
def OpSlotBits.ofWords (p : Geometry) (v : ℕ → F) (j : ℕ) : OpSlotBits p where
  pad := v (Words.op p j Words.opPad)
  isWrite := v (Words.op p j Words.opIsWrite)
  isRam := v (Words.op p j Words.opIsRam)
  addr k := v (Words.op p j (Words.opAddr k))
  vr k := v (Words.op p j (Words.opVr p k))
  vw k := v (Words.op p j (Words.opVw p k))
  rt k := v (Words.op p j (Words.opRt p k))
  diff k := v (Words.op p j (Words.opDiff p k))

/-- A scan slot of a word vector, at the slot's first word `base`. -/
def ScanSlotBits.ofWords (p : Geometry) (v : ℕ → F) (base : ℕ) : ScanSlotBits p where
  value k := v (base + Words.scanValue k)
  stamp k := v (base + Words.scanStamp k)

/-- The step witness of a word vector. -/
def StepWitness.ofWords (p : Geometry) (a : AppShape) (v : ℕ → F) : StepWitness p a where
  carryIn i := v (Words.carryIn i)
  carryOut i := v (Words.carryOut i)
  proposal i := v (Words.proposal i)
  isOpen := v Words.isOpen
  openInverse := v Words.openInverse
  isClose := v Words.isClose
  closeInverse := v Words.closeInverse
  etaFresh i := v (Words.etaFresh i)
  seenPrev i := v (Words.seenPrev i)
  idxEff := v Words.idxEff
  ops j := OpSlotBits.ofWords p v j
  initial j := ScanSlotBits.ofWords p v (Words.initial p j 0)
  final j := ScanSlotBits.ofWords p v (Words.final p j 0)
  tsBits k := v (Words.tsBits p k)
  segBits k := v (Words.segBits p k)
  opsProducts j c := v (Words.opsProducts p j c)
  scanProducts j c := v (Words.scanProducts p j c)
  appIn i := v (Words.appIn p i)
  appOut i := v (Words.appOut p a i)
  aux i := v (Words.aux p a i)

end ProtogaLattice.Exec.Memory
