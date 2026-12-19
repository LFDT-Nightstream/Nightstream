import W22Prefix

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.W22.Early

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open Exec Exec.IVC.DirectFresh
open Fresh24.Early
open private SixLane.collect_fits SixLane.credit_replicate from PrefixCheckpoint

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
attribute [local instance low] Classical.propDecidable

def ClearedRows (r : Descriptor) (W : Table) :=
  Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.wVars

theorem directAvoids (r : Descriptor) (W : Table) :
    (game (prefixGame r W)).Avoids fun ok => ok = true → ClearedRows r W :=
  avoids (jointGame_avoids r.batches r.split.group r.weights (RegisteredLanes.embedTable W)
    r.batchDegree r.routes)

theorem directDensity (r : Descriptor) (W : Table) :
    (prefixGame r W).DensityLe (32 / (Fintype.card E : ℝ)) := by
  have pos : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  apply jointGame_densityLe _ _ _ _ r.batchDegree
  · intro g
    rw [r.degree g]
    decide
  · intro g
    apply div_le_div_of_nonneg_right _ pos.le
    rw [r.degree g]
    exact_mod_cast r.size g
  · exact div_le_div_of_nonneg_right (by exact_mod_cast r.width) pos.le

theorem Shape.count {r : Descriptor} (h : Shape r) :
    (∑ g, (r.split.n g + 3)) + (r.wVars + 2) = 71 := by
  have costs : List.ofFn (fun g => r.split.n g + 3) =
      (List.ofFn r.split.n).map (· + 3) := by rw [List.map_ofFn]; rfl
  rw [← List.sum_ofFn, costs, h.widths, h.witness]
  rfl

theorem Shape.width {r : Descriptor} (h : Shape r) (g : Fin r.groups) : r.split.n g ≤ 21 := by
  have mem : r.split.n g ∈ List.ofFn r.split.n := List.mem_ofFn.mpr ⟨g, rfl⟩
  rw [h.widths] at mem
  simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
  omega

variable {Wire Coord : Type} [Fintype Coord] [Nonempty Coord] [DecidableEq Coord]
local notation "Slot" => Replay.CodeSlot E
local notation "Reply" => Coord → Slot
local notation "ε" => 32 / (Fintype.card E : ℝ)

theorem prefixFits (r : Descriptor) (W : Table) (shape : Shape r)
    (enough : 21 ≤ Fintype.card Coord) : Fits Reply (prefixGame r W) 71 := by
  have scalar := exists_fair_field (Coord := Coord) («Slot» := Slot) («E» := E)
  rw [← shape.count]
  unfold prefixGame jointGame
  apply fits_bind
  · refine SixLane.collect_fits _ (fun g => r.split.n g + 3) fun g => ?_
    rw [← r.rounds g]
    exact batch_fits scalar
      (exists_fair_fields (Coord := Coord) («Slot» := Slot) («E» := E)
        ((r.rounds g).le.trans ((shape.width g).trans enough))) _ _ _
  · rintro (_ | o)
    · trivial
    intro v
    dsimp only
    split
    · exact fits_bind (k := 0) (main_fits scalar ..) fun _ => trivial
    · trivial

variable {total : ℕ}

noncomputable def segment (read : Reader Wire) (registered : Wire → Descriptor) :
    Segment Wire Coord Slot Bool Table total where
  start := 0
  costs := List.replicate 71 ε
  bits := List.replicate 71 0
  read := read
  check point W := game (prefixGame (registered (point.wire 0)) W)
  passes _ _ ok := ok = true
  test point W := ClearedRows (registered (point.wire 0)) W

omit [Fintype Coord] [Nonempty Coord] [DecidableEq Coord] in
theorem segment_finish (read : Reader Wire) (registered : Wire → Descriptor) :
    (segment (Coord := Coord) (total := total) read registered).finish = 71 := by
  show 0 + (List.replicate 71 ε).length = 71
  simp only [List.length_replicate, Nat.zero_add]

omit [Nonempty Coord] in
theorem segment_game (read : Reader Wire) (registered : Wire → Descriptor)
    (point : Prefix Wire (Option Coord → Slot) total) (W : Table) :
    (segment (Coord := Coord) (total := total) read registered).game W point =
      position read (game (prefixGame (registered ((point.take 0).wire 0)) W)) (point.wire 0)
        (SixLane.prefixMoves 71 point) := by
  show position read (game (prefixGame (registered ((point.take 0).wire 0)) W)) (point.wire 0)
      (((point.rest.take
        (segment (Coord := Coord) (total := total) read registered).finish).drop 0).map
          fun move => (view move.1, move.2)) = _
  rw [segment_finish]
  rfl

theorem valid (read : Reader Wire) (registered : Wire → Descriptor)
    (shape : ∀ w, Shape (registered w)) (enough : 21 ≤ Fintype.card Coord) :
    (segment (Coord := Coord) (total := total) read registered).Valid where
  sound point W failed := (directAvoids _ _).mono fun _ good passed => failed (good passed)
  staged point W := staged (prefixFits _ _ (shape _) enough) (directDensity _ _)
  nonnegative := by intro cost h; have := List.eq_of_mem_replicate h; subst cost; positivity
  draws := by
    show List.replicate 71 ε ≠ []
    simp only [ne_eq, List.replicate_eq_nil_iff]
    omega
  aligned := by
    show (List.replicate 71 (0 : ℕ)).length = (List.replicate 71 ε).length
    simp only [List.length_replicate]

variable {B : Batch (Fin 1)} {Inner BreakT CandT KeyT : Type} (read : Reader Wire) (registered : Wire → Descriptor)
  {accept : (Prefix Wire (Option Coord → Slot) total) → Prop}
  {later : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total) (Option Coord) Slot (ℕ → Wire)
    Inner BreakT CandT KeyT (Option B.Weak)}
  {key : (g : Fin 1) → Key (B.shape g)} (openKey : B.OpenKey)
  {commit initialCommit : Wire → (g : Fin 1) → (B.shape g).Payload}
  {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E} {error : ℝ} {loops tree : ℕ}

local notation "G" => (segment (Coord := Coord) (total := total) read registered)
local notation "source" => (fun o : Option B.Weak => Batch.tablesOf o 0)
local notation "Open" => (OpensAt 71 commit value place key (fun _ => 51))
local notation "Bound" => (fun point : Prefix Wire (Option Coord → Slot) total => Decommits key (fun _ => 51) (fun _ => True)
    (initialCommit (Prefix.wire point 0)))

def RegisteredWitness (registered : Wire → Descriptor)
    (key : (g : Fin 1) → Key (B.shape g))
    (initialCommit : Wire → (g : Fin 1) → (B.shape g).Payload)
    (point : Prefix Wire (Option Coord → Slot) total) (o : Option B.Weak) : Prop :=
  Decommits key (fun _ => 51) (fun _ => True) (initialCommit (point.wire 0)) o ∧
    ClearedRows (registered (point.wire 0)) (source o)

omit [Fintype Coord] [Nonempty Coord] [DecidableEq Coord] in
theorem RegisteredWitness.extracted
    {registered : Wire → Descriptor}
    {point : Prefix Wire (Option Coord → Slot) total} {o : Option B.Weak}
    (h : RegisteredWitness registered key initialCommit point o)
    {r : Registered} (same : registered (point.wire 0) = describe r) :
    r.Extracted (Batch.tablesOf o 0) := by
  have clear := h.2
  rw [same] at clear
  exact r.extracted _ clear

variable (embed : B.LevelBreak key openKey
  (fun g => 2 * (2 * 51) * (B.fold g).sourceBound (B.shape g)) → BreakT)

local notation "whole" =>
  Segment.over G accept later (fun inner => source (Structure.witness later inner))
    (fun x y => embed (Batch.collide key openKey _ (Structure.witness later x) (Structure.witness later y)))
    (RegisteredWitness registered key initialCommit)

theorem suffix
    (shape : ∀ w, Shape (registered w)) (enough : 21 ≤ Fintype.card Coord) (fits : 71 ≤ total)
    (bound : ∀ p, accept p → commit (p.wire 71) = initialCommit (p.wire 0))
    (ran : ∀ p, accept p → PresentedPrefix read registered value place p)
    (embedded : ∀ solution, solution.isSome → later.breaks (embed solution))
    (suffixW : Tier.Suffix accept 71 Open later error loops tree) :
    Tier.Suffix accept 0 (RegisteredWitness registered key initialCommit) whole
      (71 * ε + error) (1 + loops) (2 * tree) := by
  have finish : (segment (Coord := Coord) (total := total) read registered).finish = 71 :=
    segment_finish read registered
  have suffixAt : Tier.Suffix accept
      (segment (Coord := Coord) (total := total) read registered).finish Open later error
      loops tree := by rw [finish]; exact suffixW
  have fitsAt : (segment (Coord := Coord) (total := total) read registered).finish ≤ total := by
    rw [finish]; exact fits
  have early (point : Prefix Wire (Option Coord → Slot) total) (o : Option B.Weak) (accepted : accept point)
      (opened : Open point o) : Bound point o := by
    obtain ⟨⟨ω, rfl, cert⟩, _⟩ := opened
    refine ⟨ω, rfl, fun g _ => ?_⟩
    rw [← bound point accepted]
    exact cert g
  have joined := Segment.suffix_before G (valid read registered shape enough) suffixAt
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
        show List.replicate 71 (0 : ℕ) = List.replicate (List.replicate 71 ε).length 0
        rw [List.length_replicate]) point⟩
      rw [segment_game]
      simpa only [Prefix.wire_take le_rfl] using position_of_presented (ran point accepted) opened)
    (fun point other o o' a b opened opened' same different => by
      have left := early point o a opened
      have right := early other o' b opened'
      have eq : point.wire 0 = other.wire 0 := by
        have same' : point.take 0 = other.take 0 := same
        simpa only [Prefix.wire_take le_rfl] using congrArg (fun p : Prefix Wire (Option Coord → Slot) total => p.wire 0) same'
      dsimp only at left right
      rw [← eq] at right
      exact embedded _ (left.collide_isSome openKey right (g := 0) trivial different))
  have charge : (credit (Segment.costs G) (Segment.bits G)).sum = 71 * ε := by
    show (credit (List.replicate 71 ε) (List.replicate 71 0)).sum = _
    exact SixLane.credit_replicate 71 ε
  rw [charge] at joined
  exact joined

end ProtogaLattice.Akita.W22.Early

#audit_axioms ProtogaLattice.Akita.W22.Early.ClearedRows
#audit_axioms ProtogaLattice.Akita.W22.Early.directAvoids
#audit_axioms ProtogaLattice.Akita.W22.Early.directDensity
#audit_axioms ProtogaLattice.Akita.W22.Early.Shape.count
#audit_axioms ProtogaLattice.Akita.W22.Early.Shape.width
#audit_axioms ProtogaLattice.Akita.W22.Early.prefixFits
#audit_axioms ProtogaLattice.Akita.W22.Early.segment
#audit_axioms ProtogaLattice.Akita.W22.Early.segment_finish
#audit_axioms ProtogaLattice.Akita.W22.Early.segment_game
#audit_axioms ProtogaLattice.Akita.W22.Early.valid
#audit_axioms ProtogaLattice.Akita.W22.Early.RegisteredWitness
#audit_axioms ProtogaLattice.Akita.W22.Early.RegisteredWitness.extracted
#audit_axioms ProtogaLattice.Akita.W22.Early.suffix
