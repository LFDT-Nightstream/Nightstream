import ProtogaLattice.Implementation.Compression.Akita.Recursive.Switch
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Fork.Replay
import ProtogaLattice.Implementation.Compression.Akita.Root.Descriptor

/-!
# Grinding requests for the six registered Akita key30 rows

Akita d50f700, `akita-params/src/transcript_grinding/plan.rs`,
`GrindingPlan::canonical_bytes`, and `GrindingPlanCursor::{next,consume_run}` in
`akita-types/src/transcript_grinding/replay.rs`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaGrindingSchedule

open CompressedArgument CompressedPrefix

inductive Protocol where
  | extension | stageOne | physical | stageTwo | stageThree
  deriving DecidableEq, Repr

def Protocol.tag : Protocol → Nat
  | .extension => 0 | .stageOne => 1 | .physical => 2 | .stageTwo => 3 | .stageThree => 4

inductive Site where
  | evaluate | extension | extensionBatch | sumcheck (protocol : Protocol) (stage round : Nat)
  | response | group (index : Nat) | alpha | tau0 | tau1 | interstage (stage : Nat) | subclaim
  | norm | virtualBatch | compressionBinary | stageTwoBatch | foldWork
  deriving DecidableEq, Repr

def Site.bytes (level : Nat) (site : Site) : Bytes :=
  let single := fun (tag : UInt8) => tag :: wordBytes 4 level
  match site with
  | .evaluate => single 0 | .extension => single 1 | .extensionBatch => single 2
  | .sumcheck p s r => 3 :: [p.tag,level,s,r].flatMap (wordBytes 4)
  | .response => single 4 | .group g => single 5 ++ wordBytes 4 g
  | .alpha => single 6 | .tau0 => single 7 | .tau1 => single 8
  | .interstage s => single 9 ++ wordBytes 4 s | .subclaim => single 10
  | .norm => single 11 | .virtualBatch => single 12 | .compressionBinary => single 13
  | .stageTwoBatch => single 14 | .foldWork => single 15

structure Run where
  site : Site
  level : Nat
  loss : Nat
  bits : Nat
  nonceBits : Nat
  multiplicity : Nat
  setBits : Nat
  deriving DecidableEq, Repr

def Run.bytes (r : Run) : Bytes :=
  r.site.bytes r.level ++ wordBytes 8 r.loss ++ [r.bits.toUInt8,r.nonceBits.toUInt8] ++
  wordBytes 8 r.multiplicity ++ (if r.site = .foldWork then wordBytes 4 r.setBits else [])

def work (site : Site) (level loss order setBits : Nat) : Run :=
  let bits := Nat.clog 2 ((loss * 2^128 + order - 1) / order)
  ⟨site,level,loss,bits,if bits = 0 then 0 else bits+7,1,setBits⟩

def fieldWork (site : Site) (level loss : Nat) := work site level loss (Params.v1Modulus^2) 0

def rounds (p : Protocol) (lv stage count deg : Nat) :=
  (List.range count).map fun i => fieldWork (.sumcheck p stage i) lv deg

def foldWork (level : Nat) (counts : List Nat) (setBits : Nat) :=
  work .foldWork level counts.sum (2^setBits) setBits

def fold (lv : Nat) (counts : List Nat) (setBits : Nat) :=
  [⟨.response,lv,0,0,12,1,0⟩,foldWork lv counts setBits] ++
    counts.zipIdx.map (fun (n,i) => ⟨.group i,lv,0,0,0,n+1,0⟩)

def extension (lv arity : Nat) := fieldWork .extension lv 1 :: rounds .extension lv 0 (arity-1) 2

def range (lv vars : Nat) (arities : List Nat) (physical : Bool) : List Run := Id.run do
  let mut children := 1
  let mut out := []
  for (a,s) in arities.zipIdx do
    children := children*a
    out := out ++ rounds .stageOne lv s vars (a+1) ++ [fieldWork (.interstage s) lv (max 1 (children-1))]
  if physical then
    return out ++ [fieldWork .norm lv 1] ++ rounds .physical lv 0 vars 5 ++ [fieldWork .virtualBatch lv 1]
  return out ++ rounds .stageOne lv arities.length vars 5

structure Layer where
  counts : List Nat
  setBits : Nat
  ambient : Nat
  tau0 : Nat
  tau1 : Nat
  products : List Nat
  physical : Bool
  eorArity : Option Nat
  compressed : Bool

def Layer.runs (g : Layer) (lv : Nat) :=
  (g.eorArity.map (extension lv)).getD [] ++
  (if g.counts.length > 1 then [fieldWork .evaluate lv g.counts.length] else []) ++
  fold lv g.counts g.setBits ++ [fieldWork .alpha lv (2*g.ambient-1),fieldWork .tau0 lv g.tau0,fieldWork .tau1 lv g.tau1] ++
  range lv g.tau0 g.products g.physical ++
  (if g.compressed then [fieldWork .compressionBinary lv 1] else []) ++
  [fieldWork .stageTwoBatch lv 1] ++ rounds .stageTwo lv 0 g.tau0 3

def rangeArities (row : Nat × Nat) (lv : Nat) : List Nat :=
  match lv with
  | 1 | 2 => if row.2 = 29 then [] else [2]
  | 3 => if row.2 = 29 then [4] else [2]
  | 4 => [4]
  | _ => [2,4]

def shellBits (g : AkitaRecursiveGroups.Group) :=
  if g.shell.policy.isSome then 128 else g.shell.width

def foldPrice (groups : List AkitaRecursiveGroups.Group) : Option Nat := do
  let g ← groups.head?
  let bits := shellBits g
  return (foldWork 0 (groups.map (·.count)) bits).bits

def recursive (row : Nat × Nat) (lv prev : Nat) (g : AkitaRecursiveFold.Level) (sw : AkitaRecursiveSwitch.Shape) : Option Layer := do
  let group ← g.groups.head?
  let extensionOpening := lv ≥ 4 || (lv = 3 && row.2 ≥ 29) || (lv = 2 && row = (30,30))
  let selective := group.shell.policy.isSome
  let bits := shellBits group
  let ambient := (g.groups.map (·.ambientDimension)).foldl max 0
  return ⟨g.groups.map (·.count),bits,ambient,sw.tau0Vars,sw.tau1Vars,rangeArities row lv,selective,
    if extensionOpening then some prev else none,lv ≤ 4⟩

def build (row : Nat × Nat) : Option (List Run) := do
  let (w,v) ← CompressedProfile.catalog.lookup row
  let root ← AkitaRingSwitch.shape row
  let (slot,_) ← AkitaStageThree.schedule.lookup row
  let folds ← AkitaRecursiveFold.schedule row
  let switches ← AkitaRecursiveSwitch.shapes row
  guard (switches.length = 6 ∧ folds.length = switches.length+1)
  let key := CompressedProfile.key30
  let opening : Layer := ⟨[key.geometry.blocks,w.geometry.blocks,v.geometry.blocks],129,
    max key.inner.dimension (max w.inner.dimension v.inner.dimension),root.tau0Vars,root.tau1Vars,[],false,none,true⟩
  let mut entries := opening.runs 0 ++ rounds .stageThree 0 0 slot.rounds 2
  let mut prev := root.tau0Vars
  for ((g,sw),i) in (folds.dropLast.zip switches).zipIdx do
    let layer ← recursive row (i+1) prev g sw
    entries := entries ++ layer.runs (i+1)
    prev := layer.tau0
  let terminal ← folds.getLast?
  return entries ++ extension 7 prev ++ fold 7 (terminal.groups.map (·.count)) 128

def bytes (runs : List Run) : Bytes :=
  "akita/grinding-plan/v1".toUTF8.data.toList ++ wordBytes 2 5 ++ wordBytes 2 128 ++
    [7,57,8,0,12] ++ wordBytes 4 4096 ++ wordBytes 2 5 ++ wordBytes 2 2 ++
    [1] ++ wordBytes 4 64 ++ wordBytes 4 2 ++ wordBytes 16 Params.v1Modulus ++
    wordBytes 4 runs.length ++ runs.flatMap Run.bytes

theorem work_bits_le (site : Site) (level loss order setBits b : Nat) (positive : 0 < order) :
    (work site level loss order setBits).bits ≤ b ↔ loss * 2^128 ≤ order * 2^b := by
  change Nat.clog 2 _ ≤ b ↔ _
  rw [Nat.clog_le_iff_le_pow (by decide : 1 < 2), ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul positive,
    Nat.succ_mul, Nat.mul_comm (2 ^ b) order]
  omega

def Run.terminal (r : Run) : Option AkitaTerminalReplay.Run :=
  match r.site with
  | .extension => some (.extensionPoint r.level r.bits r.nonceBits)
  | .sumcheck .extension s j => some (.sumcheck r.level s j r.loss r.bits r.nonceBits)
  | .response => some (.foldResponse r.level r.nonceBits)
  | .foldWork => some (.foldWork r.level r.bits r.nonceBits)
  | .group i => some (.foldGroup r.level i r.multiplicity)
  | _ => none

theorem terminal_rounds (n : Nat) :
    (extension 7 (n+1) ++ fold 7 [5] 128).mapM Run.terminal =
    some (AkitaTerminalReplay.terminalPlan n) := by
  have openingQuery : (fieldWork .extension 7 1).terminal = some (.extensionPoint 7 1 8) := by rfl
  have roundQuery (i : Nat) : (fieldWork (.sumcheck .extension 0 i) 7 2).terminal =
      some (.sumcheck 7 0 i 2 2 9) := by rfl
  have groupSuffix : (fold 7 [5] 128).mapM Run.terminal = some [.foldResponse 7 12,.foldWork 7 3 10,.foldGroup 7 0 6] := by decide
  have turn (is : List Nat) :
      is.mapM (fun i => (fieldWork (.sumcheck .extension 0 i) 7 2).terminal) =
        some (is.map fun i => AkitaTerminalReplay.Run.sumcheck 7 0 i 2 2 9) := by
    induction is with
    | nil => rfl
    | cons i rest ih => simp only [roundQuery] at ih ⊢; simp [List.mapM_cons,ih]
  simp [extension,rounds, List.mapM_append,List.mapM_map,Function.comp_def,
    turn,openingQuery,groupSuffix,AkitaTerminalReplay.terminalPlan]

inductive Request where
  | query (level : Nat) (site : Site) (bits nonceBits : Nat)
  | group (level index multiplicity : Nat)
  deriving DecidableEq, Repr

def Run.requests (r : Run) : List Request :=
  match r.site with
  | .group i => [.group r.level i r.multiplicity]
  | site => List.replicate r.multiplicity (.query r.level site r.bits r.nonceBits)

structure Cursor where
  remaining : List Run
  offset : Nat
  deriving DecidableEq, Repr

def Site.isGroup : Site → Bool
  | .group _ => true
  | _ => false

def Cursor.read (c : Cursor) (request : Request) : Option Cursor := do
  let r :: rest := c.remaining | none
  match request with
  | .query lv site b n =>
    guard (lv = r.level ∧ site = r.site ∧ b = r.bits ∧ n = r.nonceBits ∧ c.offset < r.multiplicity ∧ site.isGroup = false)
    if c.offset+1 = r.multiplicity then some ⟨rest,0⟩ else some ⟨c.remaining,c.offset+1⟩
  | .group lv i m =>
    guard (c.offset = 0 ∧ r.site = .group i ∧ lv = r.level ∧ r.bits = 0 ∧ r.nonceBits = 0 ∧ m = r.multiplicity)
    return ⟨rest,0⟩

def Cursor.requests (c : Cursor) : List Request :=
  match c.remaining with
  | [] => []
  | r :: rs => r.requests.drop c.offset ++ rs.flatMap Run.requests

theorem reads_group {c next : Cursor} {lv i m : Nat} (ok : c.read (.group lv i m) = some next) :
    c.requests = .group lv i m :: next.requests := by
  rcases c with ⟨rs,offset⟩
  cases rs with
  | nil => simp [Cursor.read] at ok
  | cons r rs =>
    simp only [Cursor.read, guard] at ok
    split at ok <;> simp_all
    subst next
    rcases r with ⟨s,l,loss,b,n,count,p⟩
    simp_all [Cursor.requests,Run.requests]
    cases rs <;> simp [Run.requests]

theorem Cursor.at_start (rs : List Run) : (Cursor.mk rs 0).requests = rs.flatMap Run.requests := by
  cases rs <;> simp [Cursor.requests]

theorem Run.singles (r : Run) (h : r.site.isGroup = false) :
    r.requests = List.replicate r.multiplicity (.query r.level r.site r.bits r.nonceBits) := by
  cases r with
  | mk s lv loss bits nonce mult setBits => cases s <;> simp_all [Site.isGroup,Run.requests]

theorem reads_query {c next : Cursor} {lv b n : Nat} {site : Site}
    (ok : c.read (.query lv site b n) = some next) :
    c.requests = .query lv site b n :: next.requests := by
  rcases c with ⟨rs,offset⟩
  cases rs with
  | nil => simp [Cursor.read] at ok
  | cons r rs =>
    simp only [Cursor.read,guard] at ok
    split at ok
    next h =>
      obtain ⟨rfl,rfl,rfl,rfl,room,single⟩ := h
      simp only [pure] at ok
      split at ok
      next last =>
        cases Option.some.inj ok
        rw [Cursor.at_start]
        simp [Cursor.requests,Run.singles r single,List.drop_replicate,← last]
      next more =>
        cases Option.some.inj ok
        have len : r.multiplicity - offset = (r.multiplicity - (offset+1)) + 1 := by omega
        simp [Cursor.requests,Run.singles r single,List.drop_replicate,len,List.replicate_succ]
    next h => simp at ok

theorem Cursor.read_sound {c next : Cursor} {req : Request} (ok : c.read req = some next) :
    c.requests = req :: next.requests := by
  cases req with
  | query => exact reads_query ok
  | group => exact reads_group ok

theorem replay_sound (events : List Request) (c next : Cursor)
    (accepted : events.foldlM Cursor.read c = some next) :
    c.requests = events ++ next.requests := by
  induction events generalizing c with
  | nil => simp_all
  | cons req rest ih =>
    obtain ⟨after,step,tail⟩ := Option.bind_eq_some_iff.mp accepted
    rw [Cursor.read_sound step,ih after tail,List.cons_append]

/-- Check a supplied grinding trace against the plan digest in the registered root
descriptor. Files and transcript challenges have separate verifiers. -/
def checkTrace (row : Nat × Nat) (events : List Request) : Bool := Id.run do
  let some digests := AkitaRootDescriptor.catalog.lookup row | return false
  let some runs := build row | return false
  if AkitaCommitmentDigest.sha3_256 (bytes runs) != (wordBytes 32 digests.grindingPlan.toNat).reverse then
    return false
  return events.foldlM Cursor.read ⟨runs,0⟩ == some ⟨[],0⟩

theorem checked_trace (row : Nat × Nat) (events : List Request) (h : checkTrace row events = true) :
    ∃ digests runs, AkitaRootDescriptor.catalog.lookup row = some digests ∧ build row = some runs ∧
      AkitaCommitmentDigest.sha3_256 (bytes runs) = (wordBytes 32 digests.grindingPlan.toNat).reverse ∧
      events = runs.flatMap Run.requests := by
  unfold checkTrace at h
  dsimp only [Id.run] at h
  split at h <;> try contradiction
  rename_i d hd
  split at h <;> try contradiction
  rename_i rs hr
  split at h <;> try contradiction
  rename_i digest
  have read : events.foldlM Cursor.read ⟨rs,0⟩ = some ⟨[],0⟩ := by
    change (_ == _) = true at h
    exact beq_iff_eq.mp h
  have exactRequests := replay_sound events _ _ read
  refine ⟨d,rs,hd,hr,?_,?_⟩
  · simpa using digest
  · simpa only [Cursor.at_start,List.flatMap_nil,List.append_nil] using exactRequests.symm

open AkitaRecursiveFold

theorem selected_fold_price (row : Nat × Nat) (levels : List Level) (l : Level)
    (selected : schedule row = some levels) (mem : l ∈ levels) :
    foldPrice l.groups = some l.workBits := by
  have all : levels.all (fun level => foldPrice level.groups == some level.workBits) = true := by
    unfold schedule at selected
    split at selected <;> first | (cases selected; decide) | contradiction
  exact beq_iff_eq.mp (List.all_eq_true.mp all l mem)

theorem checked_fold_work (row : Nat × Nat) (i : Nat) (start : AkitaOrdinaryChild.Cursor)
    (raw : CompressedArgument.Bytes) (out : Checkpoint) (accepted : readAt row (i+1) start raw = some out) :
    ∃ bits, foldPrice (out.draws.map Drawn.group) = some bits ∧
      AkitaRingSwitch.workPasses bits (afterWork start out.responseNonce out.workNonce) = true ∧
      raw = AkitaFoldResponseNonce.leb 3 out.responseNonce.val ++ (AkitaFoldResponseNonce.leb 3 out.workNonce ++ out.remaining) := by
  obtain ⟨levels,l,h,idx,shape,wire,pass⟩ := selected_response row i start raw out accepted
  exact ⟨l.workBits,shape ▸ selected_fold_price _ _ _ h (List.mem_of_getElem? idx),pass,wire⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaGrindingSchedule
