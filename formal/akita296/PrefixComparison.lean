import CreateExtraction
import DirectProofBytes
import ProtogaLattice.Proofs.Compression.Fresh.Direct.RunFrame

/-! Specialization of the W24 prefix and checkpoint to the DR-037 registration at e8d281f2. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.SixLane

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.WholeRunCreate ProtogaLattice.Exec.IVC.DirectFresh.WholeRun
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
open scoped BigOperators

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable def ofWholeRun (r : WholeRun.Registered) : Registration where
  k := 6
  frame := r.create.frame
  profile := r.profile
  header := r.header
  start := fun i => (r.create.statements r.checked i).z0
  finish := fun i => (r.create.statements r.checked i).zn
  aligned := r.aligned
  good := r.create.Good r.checked
  pieces := r.create.statementPieces r.checked
  groups := r.groups
  split := r.small.split
  degree := r.small.degree
  arity := r.arity
  size := r.small.density
  width := by decide
  packed := WholeRun.SmallDirect.packed _ _ _ r.layout
  support := r.support

open DirectBytes

theorem runHeader {raw : ByteArray} {groups : ℕ}
    {roundCounts : Fin groups → ℕ} {degrees : Degrees groups} (C : Create) (m : C.Checked)
    (a : Argument raw (fun c => ((WholeRun.lanes C).lane c).dk.cs.w) roundCounts degrees)
    (c : Fin 6) (j : Fin ((WholeRun.lanes C).lane c).dk.cs.w) :
    (WholeRun.header C m a.inputs c).state (Fin.castAdd _ j) = a.inputs c j ∧
    (WholeRun.header C m a.inputs c).z0 = (C.statements m c).z0 ∧
    (WholeRun.header C m a.inputs c).zn = (C.statements m c).zn :=
  Argument.runHeader (WholeRun.lanes C) (fun i => (C.statements m i).z0)
    (fun i => (C.statements m i).zn) a c j

noncomputable abbrev adapt {Wire : Type} (registered : Wire → Registered) :=
  fun w => ofWholeRun (registered w)

open Early (game scalarClaim prefixMoves)

noncomputable abbrev prefixGame (r : Registered) (W : Table) :=
  jointGame r.batches r.small.split.group r.weights
    (fun i => algebraMap (ZMod Memory.fieldModulus) E (W i)) r.profile.wVars

open Classical in
noncomputable def publicGame (r : Registered) (place : List E) (value : E) : ProtogaLattice.Compression.Game Bool :=
  let B := r.batches
  let A := r.weights
  (collect r.groups (freshPart B A 0 r.profile.wVars)).bind fun
    | none => .pure false
    | some results => .recv _ fun named =>
      if ∀ g, (results g).2.2.2.2 = IVC.DirectFresh.terminal (B g) (results g) named then
        (scalarClaim r.profile.wVars (scalarWeights B r.small.split.group A results) named place value).bind fun final =>
          .pure final.isSome
      else .pure false

theorem publicGame_eq (r : Registered) (place : List E) (value : E) :
    Early.publicGame (ofWholeRun r) place value = publicGame r place value := by
  unfold Early.publicGame publicGame
  dsimp only
  congr 1
  funext x
  cases x <;> rfl

section Replay

variable {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}

def PublicRun (draws : ℕ) (read : Reader Wire) (registered : Wire → Registered)
    (value : Wire → Fin 1 → E) (place : Wire → Fin 1 → List E)
    (p : Prefix Wire (Option Coord → Slot) total) : Prop :=
  position read
      (game (publicGame (registered (p.wire 0)) (place (p.wire draws) 0) (value (p.wire draws) 0)))
    (p.wire 0) (prefixMoves draws p) = .pure true

theorem publicRun_iff (draws : ℕ) (read : Reader Wire) (registered : Wire → Registered)
    (value : Wire → Fin 1 → E) (place : Wire → Fin 1 → List E)
    (p : Prefix Wire (Option Coord → Slot) total) :
    Early.PublicRun draws read (adapt registered) value place p ↔
      PublicRun draws read registered value place p := by
  simp only [Early.PublicRun, PublicRun, adapt, publicGame_eq]

theorem position_of_public {draws : ℕ} {read : Reader Wire} {registered : Wire → Registered}
    {key : (g : Fin 1) → Key (root.shape g)} {commit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Slot) total} {o : Option root.Weak}
    (ran : PublicRun draws read registered value place p)
    (opened : OpensAt draws commit value place key (fun _ => 31) p o) :
    position read (game (prefixGame (registered (p.wire 0)) (Batch.tablesOf o 0))) (p.wire 0)
        (prefixMoves draws p) = .pure true :=
  Early.position_of_public (registered := adapt registered)
    ((publicRun_iff ..).mpr ran) opened

open Early.Transcript (BatchTrace Round roundPath checkWire check)
open NightstreamFPrime.Spec.Compression.Game (Move)
open ProtogaLattice.Compression.Lib (mle)

structure Data (r : Registered) where
  fresh : (g : Fin r.groups) → BatchTrace (r.batches g).n (r.batches g).d
  named : Fin 6 → Fin 5 → E
  ω : E
  μ : E
  main : List (Round E 2)
  mainLength : main.length = r.profile.wVars

namespace Data

variable {r : Registered} (t : Data r)

noncomputable def path : List Move :=
  (List.ofFn (fun g => (t.fresh g).path)).flatten ++
    .recv t.named :: .draw t.ω :: .draw t.μ :: roundPath t.main

noncomputable def result (last : Fin r.groups → E) : BatchResults r.batches :=
  fun g => (t.fresh g).out (last g)

def point := t.main.map Prod.snd

noncomputable def weight (last : Fin r.groups → E) :=
  mle t.point (combinedG (scalarWeights r.batches r.small.split.group r.weights (t.result last))
    t.ω t.μ)

def Checked (value : E) : Prop :=
  ∃ last : Fin r.groups → E,
    (∀ g, checkWire (t.fresh g).wireRows 0 = some (last g)) ∧
    (∀ g, last g = IVC.DirectFresh.terminal (r.batches g) (t.result last g) t.named) ∧
    check t.main (combinedClaim t.named t.ω t.μ) = some (value * t.weight last)

def current (r : Registered) : Data r ≃ Early.Transcript.Data (ofWholeRun r) where
  toFun u := ⟨u.fresh, u.named, u.ω, u.μ, u.main, u.mainLength⟩
  invFun u := ⟨u.fresh, u.named, u.ω, u.μ, u.main, u.mainLength⟩
  left_inv _ := rfl
  right_inv _ := rfl

theorem checked_iff (v : E) : (current r t).Checked v ↔ t.Checked v := Iff.rfl

theorem point_eq : (current r t).point = t.point := rfl

theorem path_eq : (current r t).path = t.path := rfl

theorem runs {value : E} (ok : t.Checked value) :
    (game (publicGame r t.point value)).Runs t.path true := by
  rw [← publicGame_eq]
  exact (current r t).runs ok

end Data

theorem publicRun_of_checked {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord]
    {total draws : ℕ} {read : Reader Wire} {registered : Wire → Registered}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Replay.CodeSlot E) total} (t : Data (registered (p.wire 0)))
    (ok : t.Checked (value (p.wire draws) 0)) (placed : place (p.wire draws) 0 = t.point)
    (decoded : Presents read (p.wire 0) (prefixMoves draws p) t.path
      (game (publicGame (registered (p.wire 0)) t.point (value (p.wire draws) 0)))) :
    PublicRun draws read registered value place p :=
  (publicRun_iff ..).mp (Early.Transcript.publicRun_of_checked (Data.current _ t) ok placed
    (by simpa only [adapt, publicGame_eq, Data.path_eq, Data.point_eq] using decoded))

def PresentedPrefix {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
    (draws : ℕ) (read : Reader Wire) (registered : Wire → Registered)
    (value : Wire → Fin 1 → E) (place : Wire → Fin 1 → List E)
    (p : Prefix Wire (Option Coord → Replay.CodeSlot E) total) : Prop :=
  ∃ t : Data (registered (p.wire 0)), t.Checked (value (p.wire draws) 0) ∧
    place (p.wire draws) 0 = t.point ∧ Presents read (p.wire 0) (prefixMoves draws p) t.path
      (game (publicGame (registered (p.wire 0)) t.point (value (p.wire draws) 0)))

theorem presented_iff (draws : ℕ) (read : Reader Wire) (registered : Wire → Registered)
    (value : Wire → Fin 1 → E) (place : Wire → Fin 1 → List E)
    (p : Prefix Wire (Option Coord → Slot) total) :
    Early.Transcript.PresentedPrefix draws read (adapt registered) value place p ↔
      PresentedPrefix draws read registered value place p := by
  simp only [Early.Transcript.PresentedPrefix, PresentedPrefix, adapt, publicGame_eq]
  constructor
  · rintro ⟨t, ok⟩
    exact ⟨(Data.current _).symm t, ok⟩
  · rintro ⟨t, ok⟩
    exact ⟨Data.current _ t, ok⟩

theorem presented_publicRun {draws : ℕ} {read : Reader Wire} {registered : Wire → Registered}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Slot) total}
    (presented : PresentedPrefix draws read registered value place p) :
    PublicRun draws read registered value place p :=
  (publicRun_iff ..).mp ((presented_iff ..).mpr presented).publicRun

section Bytes

variable {raw : ByteArray}

noncomputable def transcript {widths : Widths 6} (r : Registered) {degrees : Degrees r.groups}
    (a : Argument raw widths (fun g => (r.batches g).n) degrees)
    (draws : Draws (fun g => (r.batches g).n)) (wide : r.profile.wVars = 24) : Data r where
  fresh g :=
    { α := draws.alpha g
      γ := draws.gamma g
      β := draws.beta g
      wireRows := List.ofFn fun i : Fin (r.batches g).n =>
        { degree := (degrees g).val
          fits := by
            have eight : (r.batches g).d = 8 := r.small.degree g
            have := (degrees g).isLt
            omega
          coeff := a.fresh g i
          challenge := draws.fresh g i }
      count := List.length_ofFn }
  named := a.named
  ω := draws.omega
  μ := draws.mu
  main := List.ofFn fun i : Fin 24 => (a.main i, draws.main i)
  mainLength := List.length_ofFn.trans wide.symm

theorem transcript_eq {widths : Widths 6} (r : Registered) {degrees : Degrees r.groups}
    (a : Argument raw widths (fun g => (r.batches g).n) degrees)
    (draws : Draws (fun g => (r.batches g).n)) (wide : r.profile.wVars = 24) :
    Argument.transcript (ofWholeRun r) a draws wide = Data.current r (transcript r a draws wide) :=
  rfl

theorem scalarPoint {widths : Widths 6} (r : Registered) {degrees : Degrees r.groups}
    (a : Argument raw widths (fun g => (r.batches g).n) degrees)
    (draws : Draws (fun g => (r.batches g).n)) (wide : r.profile.wVars = 24) :
    (transcript r a draws wide).point = List.ofFn draws.main :=
  Argument.scalarPoint (ofWholeRun r) a draws wide

theorem presented {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total count : ℕ}
    {widths : Widths 6} {read : Reader Wire} {registered : Wire → Registered}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Replay.CodeSlot E) total}
    {degrees : Degrees (registered (p.wire 0)).groups}
    (a : Argument raw widths (fun g => ((registered (p.wire 0)).batches g).n) degrees)
    (draws : Draws (fun g => ((registered (p.wire 0)).batches g).n))
    (wide : (registered (p.wire 0)).profile.wVars = 24)
    (ok : (transcript (registered (p.wire 0)) a draws wide).Checked a.value)
    (pointAt : place (p.wire count) 0 = List.ofFn draws.main)
    (valueAt : value (p.wire count) 0 = a.value)
    (decoded : Presents read (p.wire 0) (Early.prefixMoves count p)
      (transcript (registered (p.wire 0)) a draws wide).path
      (Early.game (publicGame (registered (p.wire 0)) (List.ofFn draws.main) a.value))) :
    PresentedPrefix count read registered value place p :=
  (presented_iff ..).mp (Argument.presented a draws wide ok pointAt valueAt
    (by simpa only [adapt, publicGame_eq, transcript_eq, Data.path_eq] using decoded))

end Bytes
end Replay

def ClearedRows (r : Registered) (W : Table) :=
  ProtogaLattice.Exec.IVC.HeterogeneousFresh.Joined
    (fun c => ((lanes r.create).lane c).scheme) (r.create.Good r.checked)
    (r.profile.evidence r.create.frame.read r.header W)

def drawCount (r : Registered) : ℕ :=
  (∑ g, (r.small.split.n g + 3)) + (r.profile.wVars + 2)

attribute [local instance low] Classical.propDecidable

section Suffix

variable {Wire Coord : Type} [Fintype Coord] [Nonempty Coord] [DecidableEq Coord] {total draws : ℕ}
local notation "ε" => 32 / (Fintype.card E : ℝ)

noncomputable def segment (draws : ℕ) (read : Reader Wire) (registered : Wire → Registered) :
    Segment Wire Coord Slot Bool Table total where
  start := 0
  costs := List.replicate draws ε
  bits := List.replicate draws 0
  read := read
  check point W := game (prefixGame (registered (point.wire 0)) W)
  passes _ _ ok := ok = true
  test point W := ClearedRows (registered (point.wire 0)) W

omit [Fintype Coord] [Nonempty Coord] [DecidableEq Coord] in
theorem segment_finish (read : Reader Wire) (registered : Wire → Registered) :
    (segment (Coord := Coord) (total := total) draws read registered).finish = draws :=
  Early.segment_finish read (adapt registered)

omit [Nonempty Coord] in
theorem segment_game (read : Reader Wire) (registered : Wire → Registered)
    (point : Prefix Wire (Option Coord → Slot) total) (W : Table) :
    (segment (Coord := Coord) (total := total) draws read registered).game W point =
      position read (game (prefixGame (registered ((point.take 0).wire 0)) W)) (point.wire 0)
        (prefixMoves draws point) :=
  Early.segment_game read (adapt registered) point W

variable {Inner BreakT CandT KeyT : Type} (read : Reader Wire) (registered : Wire → Registered)
  {accept : (Prefix Wire (Option Coord → Slot) total) → Prop}
  {later : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total) (Option Coord) Slot (ℕ → Wire)
    Inner BreakT CandT KeyT (Option root.Weak)}
  {key : (g : Fin 1) → Key (root.shape g)} (openKey : root.OpenKey)
  {commit initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload}
  {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E} {error : ℝ} {loops tree : ℕ}

local notation "G" => (segment (Coord := Coord) (total := total) draws read registered)
local notation "source" => (fun o : Option root.Weak => Batch.tablesOf o 0)
local notation "Open" => (OpensAt draws commit value place key (fun _ => 31))

def RegisteredWitness (registered : Wire → Registered)
    (key : (g : Fin 1) → Key (root.shape g))
    (initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload)
    (point : Prefix Wire (Option Coord → Slot) total) (o : Option root.Weak) : Prop :=
  Decommits key (fun _ => 31) (fun _ => True) (initialCommit (point.wire 0)) o ∧
    ClearedRows (registered (point.wire 0)) (source o)

variable (embed : root.LevelBreak key openKey
  (fun g => 2 * (2 * 31) * (root.fold g).sourceBound (root.shape g)) → BreakT)

local notation "whole" =>
  Segment.over G accept later (fun inner => source (Structure.witness later inner))
    (fun x y => embed (Batch.collide key openKey _ (Structure.witness later x) (Structure.witness later y)))
    (RegisteredWitness registered key initialCommit)

theorem suffix (nonzero : 0 < draws)
    (enough : ∀ w g, (registered w).small.split.n g ≤ Fintype.card Coord)
    (count : ∀ w, drawCount (registered w) ≤ draws) (fits : draws ≤ total)
    (bound : ∀ p, accept p → commit (p.wire draws) = initialCommit (p.wire 0))
    (ran : ∀ p, accept p → PublicRun draws read registered value place p)
    (embedded : ∀ solution, solution.isSome → later.breaks (embed solution))
    (suffixW : Tier.Suffix accept draws Open later error loops tree) :
    Tier.Suffix accept 0 (RegisteredWitness registered key initialCommit) whole
      (draws * ε + error) (1 + loops) (2 * tree) :=
  Early.suffix read (adapt registered) openKey embed nonzero enough count fits bound
    (fun p a => (publicRun_iff ..).mpr (ran p a)) embedded suffixW

theorem extraction [Finite Wire] (nonzero : 0 < draws)
    (enough : ∀ w g, (registered w).small.split.n g ≤ Fintype.card Coord)
    (count : ∀ w, drawCount (registered w) ≤ draws) (fits : draws ≤ total)
    (bound : ∀ p, accept p → commit (p.wire draws) = initialCommit (p.wire 0))
    (ran : ∀ p, accept p → PublicRun draws read registered value place p)
    (embedded : ∀ solution, solution.isSome → later.breaks (embed solution))
    (suffixW : Tier.Suffix accept draws Open later error loops tree)
    (prover : NightstreamFPrime.Spec.RandomOracle.OracleComp (Address Wire total)
      (Option Coord → Slot) (ℕ → Wire))
    {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (∀ table tape, ∀ out ∈ NightstreamFPrime.Spec.Checkpoint.extract whole prover budget table tape,
      accept ((Structure.protocol whole).final prover table) ∧
        Sum.elim (fun cert => RegisteredWitness registered key initialCommit
          ((Structure.protocol whole).input prover table 0) (later.witness cert))
          later.breaks out) ∧
    (𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget (Structure.protocol whole).stages,
      if accept ((Structure.protocol whole).final prover table) ∧
        NightstreamFPrime.Spec.Checkpoint.extract whole prover budget table tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (draws * ε + error) + (queries + 1) * (1 + loops : ℕ) / budget :=
  Early.extraction read (adapt registered) openKey embed nonzero enough count fits bound
    (fun p a => (publicRun_iff ..).mpr (ran p a)) embedded suffixW prover bounded positive

end Suffix

variable {Wire Coord Inner BreakT CandT KeyT : Type} {total : ℕ}
  [Fintype Coord] [DecidableEq Coord]

structure CertifiedCreate (draws : ℕ)
    (accept : Prefix Wire (Option Coord → Slot) total → Prop)
    (registered : Wire → Registered) (key : (g : Fin 1) → Key (root.shape g))
    (initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload) (error : ℝ) where
  checkpoint : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total)
    (Option Coord) Slot (ℕ → Wire) Inner BreakT CandT KeyT (Option root.Weak)
  checked : Tier.Suffix accept 0 (RegisteredWitness registered key initialCommit) checkpoint
    (draws * (32 / (Fintype.card E : ℝ)) + error) 268 452985716736

def CertifiedCreate.adapted {draws : ℕ}
    {accept : Prefix Wire (Option Coord → Slot) total → Prop} {registered : Wire → Registered}
    {key : (g : Fin 1) → Key (root.shape g)} {initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {error : ℝ} (row : CertifiedCreate (Inner := Inner) (BreakT := BreakT) (CandT := CandT) (KeyT := KeyT)
      draws accept registered key initialCommit error) :
    Fresh24.CertifiedCreate (Inner := Inner) (BreakT := BreakT) (CandT := CandT) (KeyT := KeyT)
      draws accept (adapt registered) key initialCommit error :=
  ⟨row.checkpoint, row.checked⟩

theorem CertifiedCreate.extraction [Finite Wire] {draws : ℕ}
    {accept : Prefix Wire (Option Coord → Slot) total → Prop} {registered : Wire → Registered}
    {key : (g : Fin 1) → Key (root.shape g)} {initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {error : ℝ} (row : CertifiedCreate (Inner := Inner) (BreakT := BreakT) (CandT := CandT) (KeyT := KeyT)
      draws accept registered key initialCommit error)
    (prover : NightstreamFPrime.Spec.RandomOracle.OracleComp (Address Wire total)
      (Option Coord → Slot) (ℕ → Wire))
    {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (∀ table tape, ∀ out ∈ NightstreamFPrime.Spec.Checkpoint.extract row.checkpoint prover budget table tape,
      accept (row.checkpoint.protocol.final prover table) ∧
        Sum.elim (fun cert => RegisteredWitness registered key initialCommit
          (row.checkpoint.protocol.input prover table 0) (row.checkpoint.witness cert))
          row.checkpoint.breaks out) ∧
    (𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget row.checkpoint.protocol.stages,
      if accept (row.checkpoint.protocol.final prover table) ∧
        NightstreamFPrime.Spec.Checkpoint.extract row.checkpoint prover budget table tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (draws * (32 / (Fintype.card E : ℝ)) + error) + (queries + 1) * 268 / budget :=
  row.adapted.extraction prover bounded positive

theorem CertifiedCreate.indexedMiss [Finite Wire] {draws : ℕ}
    {accept : Prefix Wire (Option Coord → Slot) total → Prop} {registered : Wire → Registered}
    {key : (g : Fin 1) → Key (root.shape g)} {initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {error : ℝ} (row : CertifiedCreate (Inner := Inner) (BreakT := BreakT) (CandT := CandT) (KeyT := KeyT)
      draws accept registered key initialCommit error)
    (prover : NightstreamFPrime.Spec.RandomOracle.OracleComp (Address Wire total × Option Coord)
      Slot (ℕ → Wire)) {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (𝔼 table : Address Wire total × Option Coord → Slot,
      𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget row.checkpoint.protocol.stages,
      if accept (row.checkpoint.protocol.path (prover.run table) (Function.curry table)
          row.checkpoint.protocol.stages) ∧
        NightstreamFPrime.Spec.Checkpoint.extract row.checkpoint (IndexedQueries.grouped prover) budget
          (Function.curry table) tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (draws * (32 / (Fintype.card E : ℝ)) + error) + (queries + 1) * 268 / budget :=
  row.adapted.indexedMiss prover bounded positive

noncomputable def createExtractor {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord]
    [Nonempty Coord] {total : ℕ} :=
  fun {read : Reader Wire} {accept : Prefix Wire (Option Coord → Slot) total → Prop}
    {β key openKey claim block flat scan β₁ key₁ openKey₁ claim₁ block₁ registry reference
      β₂ key₂ openKey₂ claim₂ block₂ key₃ openKey₃ claim₃ block₃ key₄ openKey₄ claim₄ block₄
      key₅ openKey₅ claim₅ block₅ L commit value place commits values places commit₁ commit₂
      commit₃ commit₄ commit₅ stateOf}
    {draws : ℕ}
    (slots : 24 ≤ Fintype.card Coord) injective injective₁ injective₂ injective₃ injective₄
    injective₅ pinned next inside injectiveL terminalDecoder linked
    (registered : Wire → Registered) initialCommit (nonzero : 0 < draws)
    (enough : ∀ w g, (registered w).small.split.n g ≤ Fintype.card Coord)
    (count : ∀ w, drawCount (registered w) ≤ draws) (fits : draws ≤ total) bound
    (presented : ∀ p, accept p →
      PresentedPrefix draws read registered value place p) =>
  let row := Fresh24.createExtractor (draws := draws) (read := read) (accept := accept) (β := β)
    (key := key) (openKey := openKey) (claim := claim) (block := block) (flat := flat) (scan := scan)
    (β₁ := β₁) (key₁ := key₁) (openKey₁ := openKey₁) (claim₁ := claim₁) (block₁ := block₁)
    (registry := registry) (reference := reference) (β₂ := β₂) (key₂ := key₂) (openKey₂ := openKey₂)
    (claim₂ := claim₂) (block₂ := block₂) (key₃ := key₃) (openKey₃ := openKey₃) (claim₃ := claim₃)
    (block₃ := block₃) (key₄ := key₄) (openKey₄ := openKey₄) (claim₄ := claim₄) (block₄ := block₄)
    (key₅ := key₅) (openKey₅ := openKey₅) (claim₅ := claim₅) (block₅ := block₅)
    (L := L) (commit := commit) (value := value) (place := place) (commits := commits)
    (values := values) (places := places) (commit₁ := commit₁) (commit₂ := commit₂)
    (commit₃ := commit₃) (commit₄ := commit₄) (commit₅ := commit₅) (stateOf := stateOf)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ pinned next inside
    injectiveL terminalDecoder linked
    (adapt registered) initialCommit nonzero enough count fits bound
    (fun p a => (presented_iff ..).mpr (presented p a))
  CertifiedCreate.mk (registered := registered) row.checkpoint row.checked

#audit_axioms publicGame_eq
#audit_axioms publicRun_iff
#audit_axioms Data.checked_iff
#audit_axioms Data.point_eq
#audit_axioms Data.path_eq
#audit_axioms Data.runs
#audit_axioms transcript_eq
#audit_axioms presented_iff
#audit_axioms presented_publicRun
#audit_axioms segment_finish
#audit_axioms segment_game
#audit_axioms runHeader
#audit_axioms position_of_public
#audit_axioms publicRun_of_checked
#audit_axioms scalarPoint
#audit_axioms presented
#audit_axioms suffix
#audit_axioms extraction
#audit_axioms CertifiedCreate.indexedMiss
#audit_axioms CertifiedCreate.extraction
#audit_axioms createExtractor
end ProtogaLattice.Akita.Fresh24.SixLane
