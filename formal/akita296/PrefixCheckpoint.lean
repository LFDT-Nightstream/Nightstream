import PrefixReplay

/-! # The witness checkpoint before the direct-fresh batches

Akita Definition 10.16 and Theorem 10.45, via SuperNeo #296's
`Extract.Segment.suffix_before` at 68b0b0d. The two continuations of the early commitment may
reach different opening points. Distinct certified tables then yield a W24 binding break. -/

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24

open ProtogaLattice.Compression.Akita
open ProtogaLattice.Compression.Akita.Extract
open ProtogaLattice.Compression.Checkpoint
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 ProtogaLattice.Exec.Memory.fieldModulus 2
local notation "PG" => ProtogaLattice.Compression.Game
local notation "NG" => ProtogaLattice.Compression.Game

local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
attribute [local instance low] Classical.propDecidable

namespace Early
open Polynomial
open scoped BigOperators

private theorem avoids {α : Type} {g : PG α} {p : α → Prop} (h : g.Avoids p) :
    (game g).Avoids p := by
  induction g with
  | pure => exact h
  | recv _ _ ih => exact fun m => ih m (h m)
  | draw _ _ _ ih => exact fun c hc => ih c (h c hc)

def Fits {α : Type} (Reply : Type) [Fintype Reply] : PG α → ℕ → Prop
  | .pure _, _ => True
  | @ProtogaLattice.Compression.Game.recv _ _ _ next, n => ∀ m, Fits Reply (next m) n
  | @ProtogaLattice.Compression.Game.draw _ C _ _ _ next, n => 0 < n ∧ (∃ decode : Reply → C, Fair decode) ∧ ∀ c, Fits Reply (next c) (n - 1)

private theorem fits_mono {α Reply : Type} [Fintype Reply] {g : PG α} {n k : ℕ}
    (h : Fits Reply g n) (le : n ≤ k) : Fits Reply g k := by
  induction g generalizing n k with
  | pure => trivial
  | recv _ _ ih => exact fun m => ih m (h m) le
  | draw _ _ _ ih => exact ⟨h.1.trans_le le, h.2.1,
      fun c => ih c (h.2.2 c) (Nat.sub_le_sub_right le _)⟩

private theorem fits_bind {α β Reply : Type} [Fintype Reply] {g : PG α} {f : α → PG β}
    {n k : ℕ} (h : Fits Reply g n) (after : ∀ a, Fits Reply (f a) k) :
    Fits Reply (ProtogaLattice.Compression.Game.bind g f) (n + k) := by
  induction g generalizing n with
  | pure a => exact fits_mono (after a) (Nat.le_add_left ..)
  | recv _ _ ih => exact fun m => ih m (h m)
  | draw _ _ _ ih =>
    refine ⟨lt_of_lt_of_le h.1 (Nat.le_add_right ..), h.2.1, fun c => ?_⟩
    simpa only [Nat.sub_add_comm h.1] using ih c (h.2.2 c)

private theorem staged {α Reply : Type} [Fintype Reply] {g : PG α} {n : ℕ} {ε : ℝ}
    (h : Fits Reply g n) (density : g.DensityLe ε) :
    Staged Reply (game g) (List.replicate n ε) := by
  induction g generalizing n with
  | pure => trivial
  | recv _ _ ih => exact fun m => ih m (h m) (density m)
  | draw _ _ _ ih =>
    cases n with
    | zero => exact (Nat.not_lt_zero _ h.1).elim
    | succ n =>
      rw [List.replicate_succ]
      exact stagedTo_draw h.2.1 density.1 fun c => ih c (h.2.2 c) (density.2 c)

private theorem sumcheck_fits {K Reply : Type} [Field K] [Fintype K] [DecidableEq K] [Fintype Reply]
    (scalar : ∃ decode : Reply → K, Fair decode) (d : ℕ) (round : List K → K[X])
    (n : ℕ) (point : List K) (claim : K) :
    Fits Reply (ProtogaLattice.Compression.Game.sumcheck d round n point claim) n := by
  induction n generalizing point claim with
  | zero => trivial
  | succ n ih =>
    intro message
    dsimp only
    split
    · exact ⟨Nat.succ_pos _, scalar, fun _ => ih _ _⟩
    · trivial

private theorem batch_fits {K Reply : Type} [Field K] [Fintype K] [DecidableEq K] [Fintype Reply]
    {n d m : ℕ} (scalar : ∃ decode : Reply → K, Fair decode)
    (vector : ∃ decode : Reply → Fin n → K, Fair decode) (H F : Fin m → ℕ → K)
    (round : (Fin n → K) → K → K → List K → K[X]) :
    Fits Reply (batchedFreshGame n d m H F round) (n + 3) := by
  refine ⟨by omega, vector, fun _ => ⟨by omega, scalar, fun _ => ⟨by omega, scalar, fun _ => ?_⟩⟩⟩
  exact fits_bind (k := 0) (sumcheck_fits scalar ..) fun _ => trivial

private theorem main_fits {K Reply : Type} [Field K] [Fintype K] [DecidableEq K] [Fintype Reply]
    (scalar : ∃ decode : Reply → K, Fair decode) (w k e : ℕ) (W : ℕ → K)
    (G : Fin k → Fin e → ℕ → K) (v : Fin k → Fin e → K) :
    Fits Reply (scalarMainGame w k e W G v) (w + 2) := by
  refine ⟨by omega, scalar, fun _ => ⟨by omega, scalar, fun _ => ?_⟩⟩
  exact fits_bind (k := 0) (sumcheck_fits scalar ..) fun result => by cases result <;> trivial

private theorem directDensity (r : Registration) (W : Table) :
    (prefixGame r W).DensityLe (32 / (Fintype.card E : ℝ)) := by
  have pos : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  refine jointGame_densityLe _ _ _ _ r.batchDegree ?_ ?_ ?_
  · intro g
    change 1 ≤ r.split.d g
    rw [r.degree]
    decide
  · intro g
    apply div_le_div_of_nonneg_right _ pos.le
    change ((r.split.n g + r.split.d g + r.split.m g : ℕ) : ℝ) ≤ 32
    rw [r.degree]
    exact_mod_cast r.size g
  · exact div_le_div_of_nonneg_right (by exact_mod_cast r.width) pos.le

/-- The direct assignment gives witnesses with the registered joint property, or a lane's
state hash collision. -/
def ClearedRows (r : Registration) (W : Table) :=
  ProtogaLattice.Exec.IVC.HeterogeneousFresh.Joined
    (fun i => (r.frame.lane i).scheme) r.good
    (r.profile.evidence r.frame.read r.header W)

theorem clearedRows_ofJoint (j : Joint.Registered 32) (W : Table) :
    ClearedRows (.ofJoint j) W ↔ j.Extracted W := Iff.rfl

private theorem directAvoids (r : Registration) (W : Table) :
    (game (prefixGame r W)).Avoids fun ok => ok = true → ClearedRows r W := by
  apply avoids
  refine (jointGame_avoids r.batches r.split.group r.weights (RegisteredLanes.embedTable W)
    r.batchDegree r.split.routes).mono fun _ clear ok => ?_
  exact r.frame.toRegistered.joined_of_cleared r.profile r.frame.read r.header r.batches
    r.split.group r.weights r.good r.frame.circuitSound
    (RegisteredLanes.rowBinding _ _ _ _ r.packed r.support) r.aligned r.pieces W (clear ok)

private theorem credit_replicate (n : ℕ) (cost : ℝ) :
    (credit (List.replicate n cost) (List.replicate n 0)).sum = n * cost := by
  induction n with
  | zero => simp [credit]
  | succ n ih =>
    simp only [List.replicate_succ, credit, List.zipWith_cons_cons, List.sum_cons, pow_zero,
      div_one] at ih ⊢
    rw [ih]
    push_cast
    ring

private theorem collect_fits {k : ℕ} {α : Fin k → Type} {Reply : Type} [Fintype Reply]
    (g : (i : Fin k) → PG (Option (α i))) (cost : Fin k → ℕ)
    (each : ∀ i, Fits Reply (g i) (cost i)) :
    Fits Reply (collect k g) (∑ i, cost i) := by
  induction k with
  | zero => trivial
  | succ k ih =>
    rw [Fin.sum_univ_succ]
    apply fits_bind (each 0)
    rintro (_ | x)
    · trivial
    dsimp only
    apply fits_bind (k := 0)
      (ih (fun c => g c.succ) (fun c => cost c.succ) (fun c => each c.succ))
    rintro (_ | y)
    · trivial
    · trivial

variable {Wire Coord : Type} [Fintype Coord] [Nonempty Coord] [DecidableEq Coord]
local notation "Slot" => Replay.CodeSlot E
local notation "Reply" => Coord → Slot
local notation "ε" => 32 / (Fintype.card E : ℝ)

/-- The draws of the direct verifier: each batch's `n` round challenges with its three scalars,
and the main sum-check's `wVars` rounds with its two scalars. -/
def drawCount (r : Registration) : ℕ :=
  (∑ g, (r.split.n g + 3)) + (r.profile.wVars + 2)

private theorem prefixFits (r : Registration) (W : Table) {draws : ℕ}
    (enough : ∀ g, r.split.n g ≤ Fintype.card Coord) (count : drawCount r ≤ draws) :
    Fits Reply (prefixGame r W) draws := by
  have scalar := exists_fair_field (Coord := Coord) («Slot» := Slot) («E» := E)
  refine fits_mono ?_ count
  unfold prefixGame jointGame drawCount
  apply fits_bind
  · exact collect_fits _ (fun g => r.split.n g + 3) fun g =>
      batch_fits scalar
        (exists_fair_fields (Coord := Coord) («Slot» := Slot) («E» := E) (enough g)) _ _ _
  · rintro (_ | o)
    · trivial
    intro v
    dsimp only
    split
    · exact fits_bind (k := 0) (main_fits scalar ..) fun _ => trivial
    · trivial

variable {total draws : ℕ}

noncomputable def segment (draws : ℕ) (read : Reader Wire) (registered : Wire → Registration) :
    Segment Wire Coord Slot Bool Table total where
  start := 0
  costs := List.replicate draws ε
  bits := List.replicate draws 0
  read := read
  check point W := game (prefixGame (registered (point.wire 0)) W)
  passes _ _ ok := ok = true
  test point W := ClearedRows (registered (point.wire 0)) W

omit [Fintype Coord] [Nonempty Coord] [DecidableEq Coord] in
theorem segment_finish (read : Reader Wire) (registered : Wire → Registration) :
    (segment (Coord := Coord) (total := total) draws read registered).finish = draws := by
  show 0 + (List.replicate draws ε).length = draws
  simp only [List.length_replicate, Nat.zero_add]

omit [Nonempty Coord] in
theorem segment_game (read : Reader Wire) (registered : Wire → Registration)
    (point : Prefix Wire (Option Coord → Slot) total) (W : Table) :
    (segment (Coord := Coord) (total := total) draws read registered).game W point =
      position read (game (prefixGame (registered ((point.take 0).wire 0)) W)) (point.wire 0)
        (prefixMoves draws point) := by
  show position read (game (prefixGame (registered ((point.take 0).wire 0)) W)) (point.wire 0)
      (((point.rest.take
        (segment (Coord := Coord) (total := total) draws read registered).finish).drop 0).map
          fun move => (view move.1, move.2)) = _
  rw [segment_finish]
  rfl

private theorem valid (read : Reader Wire) (registered : Wire → Registration) (positive : 0 < draws)
    (enough : ∀ w g, (registered w).split.n g ≤ Fintype.card Coord)
    (count : ∀ w, drawCount (registered w) ≤ draws) :
    (segment (Coord := Coord) (total := total) draws read registered).Valid where
  sound point W failed := (directAvoids _ _).mono fun _ good passed => failed (good passed)
  staged point W := staged (prefixFits _ _ (enough _) (count _)) (directDensity _ _)
  nonnegative := by intro cost h; have := List.eq_of_mem_replicate h; subst cost; positivity
  draws := by
    show List.replicate draws ε ≠ []
    simp only [ne_eq, List.replicate_eq_nil_iff]
    omega
  aligned := by
    show (List.replicate draws (0 : ℕ)).length = (List.replicate draws ε).length
    simp only [List.length_replicate]

variable {Inner BreakT CandT KeyT : Type} (read : Reader Wire) (registered : Wire → Registration)
  {accept : (Prefix Wire (Option Coord → Slot) total) → Prop}
  {later : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total) (Option Coord) Slot (ℕ → Wire)
    Inner BreakT CandT KeyT (Option root.Weak)}
  {key : (g : Fin 1) → Key (root.shape g)} (openKey : root.OpenKey)
  {commit initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload}
  {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E} {error : ℝ} {loops tree : ℕ}

local notation "G" => (segment (Coord := Coord) (total := total) draws read registered)
local notation "source" => (fun o : Option root.Weak => Batch.tablesOf o 0)
local notation "Open" => (OpensAt draws commit value place key (fun _ => 31))
local notation "Bound" => (fun point : Prefix Wire (Option Coord → Slot) total => Decommits key (fun _ => 31) (fun _ => True)
    (initialCommit (Prefix.wire point 0)))

def RegisteredWitness (registered : Wire → Registration)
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

/-- A checkpoint at the wire carrying the W commitment precedes every direct-verifier draw.
An accepted transcript supplies the same payload to its Akita opening. Replaying the sum-checks
with a table satisfying the terminal opening equation must produce acceptance. -/
theorem suffix (nonzero : 0 < draws)
    (enough : ∀ w g, (registered w).split.n g ≤ Fintype.card Coord)
    (count : ∀ w, drawCount (registered w) ≤ draws) (fits : draws ≤ total)
    (bound : ∀ p, accept p → commit (p.wire draws) = initialCommit (p.wire 0))
    (ran : ∀ p, accept p → PublicRun draws read registered value place p)
    (embedded : ∀ solution, solution.isSome → later.breaks (embed solution))
    (suffixW : Tier.Suffix accept draws Open later error loops tree) :
    Tier.Suffix accept 0 (RegisteredWitness registered key initialCommit) whole
      (draws * ε + error) (1 + loops) (2 * tree) := by
  have finish : (segment (Coord := Coord) (total := total) draws read registered).finish = draws :=
    segment_finish read registered
  have suffixAt : Tier.Suffix accept
      (segment (Coord := Coord) (total := total) draws read registered).finish Open later error
      loops tree := by rw [finish]; exact suffixW
  have fitsAt : (segment (Coord := Coord) (total := total) draws read registered).finish ≤ total := by
    rw [finish]; exact fits
  have early (point : Prefix Wire (Option Coord → Slot) total) (o : Option root.Weak) (accepted : accept point)
      (opened : Open point o) : Bound point o := by
    obtain ⟨⟨ω, rfl, cert⟩, _⟩ := opened
    refine ⟨ω, rfl, fun g _ => ?_⟩
    rw [← bound point accepted]
    exact cert g
  have joined := Segment.suffix_before G (valid read registered nonzero enough count) suffixAt
    fitsAt source
    (fun x y => embed (Batch.collide key openKey _ x y)) (RegisteredWitness registered key initialCommit)
    (fun point o pair => by
      change Bound (point.take 0) o ∧ ClearedRows (registered ((point.take 0).wire 0)) (source o)
      simpa only [RegisteredWitness, Prefix.wire_take le_rfl] using pair)
    (fun point o accepted opened good => by
      refine ⟨early point o accepted opened, ?_⟩
      change ClearedRows (registered ((point.take 0).wire 0)) (source o) at good
      simpa only [Prefix.wire_take le_rfl] using good)
    (fun point o accepted opened => by
      refine ⟨⟨true, ?_, rfl⟩, Compose.worked_none (by
        show List.replicate draws (0 : ℕ) = List.replicate (List.replicate draws ε).length 0
        rw [List.length_replicate]) point⟩
      rw [segment_game]
      simpa only [Prefix.wire_take le_rfl] using position_of_public (ran point accepted) opened)
    (fun point other o o' a b opened opened' same different => by
      have left := early point o a opened
      have right := early other o' b opened'
      have eq : point.wire 0 = other.wire 0 := by
        have same' : point.take 0 = other.take 0 := same
        simpa only [Prefix.wire_take le_rfl] using congrArg (fun p : Prefix Wire (Option Coord → Slot) total => p.wire 0) same'
      dsimp only at left right
      rw [← eq] at right
      exact embedded _ (left.collide_isSome openKey right (g := 0) trivial different))
  have charge : (credit (Segment.costs G) (Segment.bits G)).sum = draws * ε := by
    show (credit (List.replicate draws ε) (List.replicate draws 0)).sum = _
    exact credit_replicate draws ε
  rw [charge] at joined
  exact joined

/-- Theorem 10.17 for the prefix and the W24 tower at the stage after the direct draws,
including the additional fork. The first certificate opens the initial W commitment and clears the
registered rows. -/
theorem extraction [Finite Wire] (nonzero : 0 < draws)
    (enough : ∀ w g, (registered w).split.n g ≤ Fintype.card Coord)
    (count : ∀ w, drawCount (registered w) ≤ draws) (fits : draws ≤ total)
    (bound : ∀ p, accept p → commit (p.wire draws) = initialCommit (p.wire 0))
    (ran : ∀ p, accept p → PublicRun draws read registered value place p)
    (embedded : ∀ solution, solution.isSome → later.breaks (embed solution))
    (suffixW : Tier.Suffix accept draws Open later error loops tree)
    (prover : ProtogaLattice.RoK.OracleComp (Address Wire total)
      (Option Coord → Slot) (ℕ → Wire))
    {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (∀ table tape, ∀ out ∈ ProtogaLattice.Compression.Checkpoint.extract whole prover budget table tape,
      accept ((Structure.protocol whole).final prover table) ∧
        Sum.elim (fun cert => RegisteredWitness registered key initialCommit
          ((Structure.protocol whole).input prover table 0) (later.witness cert))
          later.breaks out) ∧
    (𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget (Structure.protocol whole).stages,
      if accept ((Structure.protocol whole).final prover table) ∧
        ProtogaLattice.Compression.Checkpoint.extract whole prover budget table tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (draws * ε + error) + (queries + 1) * (1 + loops : ℕ) / budget := by
  have cert := suffix read registered openKey embed nonzero enough count fits bound ran embedded
    suffixW
  exact ⟨fun table tape out result => cert.extract_sound rfl prover budget table tape out result,
    cert.extraction_le rfl prover bounded positive⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Early.clearedRows_ofJoint
#audit_axioms ProtogaLattice.Akita.Fresh24.Early.suffix
#audit_axioms ProtogaLattice.Akita.Fresh24.Early.extraction
end Early
end ProtogaLattice.Akita.Fresh24
