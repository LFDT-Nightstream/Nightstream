import ProtogaLattice.Spec.Nebula.Memory.WholeRun

/-!
# DR-038's Route A: whole runs in segments, chained by a handoff root

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A, "What Lean must prove"
item 3. An execution runs in segments of `1 … S_max · N` steps. Each segment is DR-037's whole run with
two changes:

* It opens from the root that the previous segment handed off, not from `D_init`, and its challenge
  input carries the segment's index `k` in SuperNeo's index field (`etaInput`). The first segment opens
  from `D_init` at index `0`, so its challenge is DR-037's.
* Its timestamps restart at `0`. A scan slot hashes its value with its stamp (`ScanSlot.bits`), so
  the close also outputs the root of its final scan with every stamp zero, the handoff root
  (`handoffRoot`). The next segment's initial scan must hash to it.

`ChainAccepts` threads the segments: segment `k` opens from the root that segment `k − 1` handed off, and
the application state that segment `k − 1` ended in. The statement exposes the segment count, the
initial and final application states and the last handoff root.

The security proofs read each segment's view (`SegmentView`): its index, the scan it opened from (the
plan's images for the first segment, the previous segment's final scan without stamps after it) and its
DR-037 run view. -/

namespace ProtogaLattice.Protocols.Memory.Segmented

open WholeRun

variable {E Digest σ : Type} [CommRing E]

/-- The memory a segment hands to the next: its values, with every stamp zero. -/
def handoff (mem : Mem) : Mem := fun g => ⟨(mem g).value, 0⟩

def handoffScans (scans : List (List ScanSlot)) : List (List ScanSlot) :=
  scans.map (List.map fun c => ⟨c.value, 0⟩)

/-- The handoff root of a final scan: its root with every stamp zero. -/
def handoffRoot (ctx : Context E Digest) (final : List (List ScanSlot)) : Digest :=
  chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry (handoffScans final))

/-- The challenge input of segment `k`, opened from `root`: DR-037's with `k` in the index field and
`root` in place of `D_init`. -/
def etaInput (ctx : Context E Digest) (k : ℕ) (root : Digest) (proposal : Digest × Digest) :
    EtaInput Digest :=
  ⟨ctx.planDigest, k, proposal.1, root, proposal.2⟩

/-- The carry after segment `k` opens from `root`. It keeps `k` and `root`, which the close reads. -/
def openCarry (ctx : Context E Digest) (k : ℕ) (root : Digest) (proposal : Digest × Digest) :
    Carry E Digest :=
  ⟨0, 0, ctx.eta 0 (etaInput ctx k root proposal), 1, 1, proposal, ctx.setup.header .ops, k, root⟩

/-- The carry segment `k` starts from, opened from `root`: index, timestamp and `η` zero, the
products `1`, `root` proposed twice, the ops header, `k` and `root`. Segment `0` starts from DR-037's
start carry. -/
def startCarry (ctx : Context E Digest) (k : ℕ) (root : Digest) : Carry E Digest :=
  ⟨0, 0, 0, 1, 1, (root, root), ctx.setup.header .ops, k, root⟩

/-- The carry after segment `k` opens from `root` and takes every step of `run`. -/
noncomputable def finalCarry (ctx : Context E Digest) (k : ℕ) (root : Digest)
    (proposal : Digest × Digest) (run : List (Invocation σ)) : Option (Carry E Digest) :=
  (run.map Invocation.ops).foldlM (step ctx.setup) (openCarry ctx k root proposal)

open Classical in
/-- The close of a segment opened from `root`: DR-037's close with `root` in place of `D_init`. It
outputs the final timestamp, the final memory root and the handoff root. -/
noncomputable def close (ctx : Context E Digest) (root : Digest) (c : Carry E Digest) (scan : Scan) :
    Option (ℕ × Digest × Digest) :=
  if scan.Shaped ctx.plan.toGeometry ∧ c.seenOps = c.proposed.1 ∧
      chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry scan.initial) = root ∧
      chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry scan.final) =
        c.proposed.2 ∧
      product ctx.plan.toGeometry c.eta (chunkTuples ctx.plan.toGeometry 0 scan.initial) * c.write =
        c.read * product ctx.plan.toGeometry c.eta (chunkTuples ctx.plan.toGeometry 0 scan.final) then
    some (c.ts, c.proposed.2, handoffRoot ctx scan.final)
  else none

/-- One segment: its proposal, its steps and its scan. -/
structure Segment (σ Digest : Type) where
  proposal : Digest × Digest
  run : List (Invocation σ)
  scan : Scan

def Segment.ports (seg : Segment σ Digest) : List (List (Option PortAccess)) :=
  seg.run.map Invocation.ports

/-- The verifier's checks on segment `k`, opened from `root`: its step count, its steps and close,
which hands off `out`, and its application thread from `s` to `s'`. -/
structure SegmentAccepts (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ) (k : ℕ)
    (root : Digest) (s : σ) (seg : Segment σ Digest) (s' : σ) (out : Digest) : Prop where
  stepsRange : 1 ≤ seg.run.length ∧ seg.run.length ≤ ctx.plan.sMax * ctx.plan.n
  terminal : ∃ c ts final, finalCarry ctx k root seg.proposal seg.run = some c ∧
    close ctx root c seg.scan = some (ts, final, out)
  application : AppThread app s seg.run s'

/-- Segments from index `k`: the first opens from `root` in state `s`, each next one from the root the
previous one handed off and in the state it ended in, and the last ends in `s'` and hands off
`out`. -/
inductive ChainAccepts (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ) :
    ℕ → Digest → σ → List (Segment σ Digest) → σ → Digest → Prop
  | nil (k : ℕ) (root : Digest) (s : σ) : ChainAccepts ctx app k root s [] s root
  | cons {k : ℕ} {root mid out : Digest} {s s₁ s' : σ} {seg : Segment σ Digest}
      {rest : List (Segment σ Digest)} :
      SegmentAccepts ctx app k root s seg s₁ mid → ChainAccepts ctx app (k + 1) mid s₁ rest s' out →
      ChainAccepts ctx app k root s (seg :: rest) s' out

/-- The public statement of a chain of segments. -/
structure Statement (σ Digest : Type) where
  segments : ℕ
  initial : σ
  final : σ
  handoffRoot : Digest

/-- The verifier's checks on a chain: at least one segment, and the segments chained from `D_init` at
index `0`. -/
structure Accepts (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ)
    (stmt : Statement σ Digest) (segments : List (Segment σ Digest)) : Prop where
  count : segments.length = stmt.segments
  nonempty : 1 ≤ stmt.segments
  chain : ChainAccepts ctx app 0 ctx.initRoot stmt.initial segments stmt.final stmt.handoffRoot

/-- What an accepted chain attests: one execution from the initial state and the plan images over
every segment's ports in order, whose final memory has the statement's handoff root, and whose steps
split into the statement's count of segments of `1 … S_max · N` steps. Stamps and timestamps play
no part in an execution's values, so the execution need not restart them. -/
structure Attests (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ)
    (stmt : Statement σ Digest) (segments : List (Segment σ Digest)) : Prop where
  executes : ∃ final : Machine,
    Executes ctx.plan.toGeometry app stmt.initial (initialMachine ctx.plan)
      (segments.flatMap Segment.ports) stmt.final final ∧
    memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff final.memory) = stmt.handoffRoot
  split : (segments.map Segment.ports).length = stmt.segments ∧
    ∀ part ∈ segments.map Segment.ports, 1 ≤ part.length ∧ part.length ≤ ctx.plan.sMax * ctx.plan.n

/-! ### The segment views -/

/-- What the security proofs read about a segment: its index, the scan it opened from, and its run
view. -/
structure SegmentView (Digest : Type) where
  index : ℕ
  opening : List (List ScanSlot)
  view : View Digest

namespace SegmentView

def root (ctx : Context E Digest) (v : SegmentView Digest) : Digest :=
  chainRoot ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry v.opening)

/-- The segment's challenge. -/
def eta (ctx : Context E Digest) (v : SegmentView Digest) : E :=
  ctx.eta 0 (etaInput ctx v.index (v.root ctx) v.view.proposal)

/-- The hash inputs of the segment: the chain of the scan it opened from and its run's three
chains. -/
def inputs (ctx : Context E Digest) (v : SegmentView Digest) : List (HashInput Digest) :=
  Memory.chainInputs ctx.hash .mem ctx.planDigest (scanLanes ctx.plan.toGeometry v.opening) ++
    v.view.chainInputs ctx

end SegmentView

/-- The views of segments from index `k`, the first opened from the scan `opening` and each next one
from the previous one's final scan without stamps. -/
def views : ℕ → List (List ScanSlot) → List (Segment σ Digest) → List (SegmentView Digest)
  | _, _, [] => []
  | k, opening, seg :: rest =>
    ⟨k, opening, view seg.proposal seg.run seg.scan⟩ :: views (k + 1) (handoffScans seg.scan.final) rest

/-- The views of a chain from index `0`, the first segment opened from the plan images' scan. -/
def chainViews (ctx : Context E Digest) (segments : List (Segment σ Digest)) : List (SegmentView Digest) :=
  views 0 (scansOf ctx.plan.toGeometry (initialMemory ctx.plan)) segments

/-- A collision among a segment's own hash inputs. -/
def Collision (ctx : Context E Digest) (v : SegmentView Digest) : Prop :=
  CollisionIn ctx.hash (v.inputs ctx) (v.inputs ctx)

/-- The segment's challenge passes its product test, but its multisets are not balanced. -/
def BadChallenge (ctx : Context E Digest) (v : SegmentView Digest) : Prop :=
  ¬ (v.view.multisets ctx.plan.toGeometry).Balanced ∧
    ((v.view.multisets ctx.plan.toGeometry).withPads (runPads v.view.ops)).ProductEq
      ctx.plan.toGeometry (v.eta ctx)

end ProtogaLattice.Protocols.Memory.Segmented
