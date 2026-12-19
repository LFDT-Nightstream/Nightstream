import W24ReportGuard

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Meter
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Addr Point Coord Slot Proof Cert Break Cand Key Witness : Type}
  [DecidableEq Addr] [DecidableEq Point] [DecidableEq Coord]
  (p : Prices) (c : Structure Addr Point Coord Slot Proof Cert Break Cand Key Witness)
  (prover : OracleComp Addr (Coord → Slot) Proof) {budget depth level queries : ℕ}

local notation "Table" => (Addr → Coord → Slot)
local notation "Out" => Option (Cert ⊕ Break)
local notation "TapeD" => Tape Addr Coord Slot budget depth
local notation "Sample" => (Table × TapeD)
local notation "Trials" => Loops Addr Coord Slot budget TapeD
local notation "FlatChild" => node c prover budget depth (level + 1)
local notation "Tally" => nodeRuns c prover budget depth (level + 1)

def combine (level : ℕ) (coords : List Coord) (table : Table) (anchor : Point)
    (reference : Cert) (cache : Coord → Option (Sample × (Cert ⊕ Break))) : Out :=
  if ∃ i ∈ coords, (cache i).elim True fun hit =>
      c.key level i (hit.1.1 (c.protocol.address anchor) i) =
        c.key level i (table (c.protocol.address anchor) i) then none
  else
    match coords.findSome? fun i => breakOf ((cache i).map Prod.snd) with
    | some broken => some (.inr broken)
    | none => some (c.combine level reference fun i => certOr reference ((cache i).map Prod.snd))

def hit {α β : Type} (f : α → Option β) (tape : Fin budget → α) :=
  (firstPass (fun x => (f x).isSome) budget tape).bind fun x => (f x).map (fun y => (x, y))

theorem hit_value {α β : Type} (f : α → Option β) (tape : Fin budget → α) :
    (hit f tape).map Prod.snd =
      (firstPass (fun x => (f x).isSome) budget tape).bind f := by
  unfold hit
  cases firstPass (fun x => (f x).isSome) budget tape with
  | none => rfl
  | some x => simp

theorem hit_test {α β : Type} (f : α → Option β) (tape : Fin budget → α) (test : α → Prop) :
    (hit f tape).elim True (fun pair => test pair.1) =
      (firstPass (fun x => (f x).isSome) budget tape).elim True test := by
  unfold hit
  cases eq : firstPass (fun x => (f x).isSome) budget tape with
  | none => rfl
  | some x =>
    have h : (f x).isSome := firstPass_pass (pass := fun x => (f x).isSome) eq
    obtain ⟨y,hy⟩ := Option.isSome_iff_exists.mp h
    simp [hy]

private theorem find_eq {α β : Type} {f g : α → Option β} (xs : List α)
    (eq : ∀ x ∈ xs, f x = g x) : xs.findSome? f = xs.findSome? g := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.findSome?_cons, eq x List.mem_cons_self,
      ih (fun a ha => eq a (List.mem_cons_of_mem x ha))]

def cacheAt (level : ℕ) (coords : List Coord) (table : Table) (loops : Trials) (i : Coord) :=
  if i ∈ coords then hit
    (indexedTry c prover level (node c prover budget depth (level + 1)) table
      (c.protocol.input prover table level) i) (loops (some i))
  else none

theorem combine_eq (locality : Local c) {coords : List Coord} (kind : c.kind level = .indexed coords)
    (table : Table) (loops : Trials) (ref : Cert) :
    combine c level coords table (c.protocol.input prover table level) ref
      (cacheAt c prover level coords table loops) =
      indexedCombine c prover level coords budget FlatChild table ref loops := by
  let anchor := c.protocol.input prover table level
  have values : ∀ i ∈ coords, (cacheAt c prover level coords table loops i).map Prod.snd =
      indexedChild c prover level budget FlatChild table anchor i (loops (some i)) := by
    intro i hi
    rw [cacheAt, ite_eq_left hi, hit_value]
    rfl
  have fails : (∃ i ∈ coords, (cacheAt c prover level coords table loops i).elim True fun z =>
      c.key level i (z.1.1 (c.protocol.address anchor) i) =
        c.key level i (table (c.protocol.address anchor) i)) =
      (∃ i ∈ coords, indexedFails c prover level budget FlatChild table anchor i (loops (some i))) := by
    apply propext
    refine exists_congr fun i => and_congr_right fun hi => ?_
    rw [cacheAt, ite_eq_left hi, hit_test _ _ (fun t : Sample => c.key level i
      (t.1 (c.protocol.address anchor) i) = c.key level i (table (c.protocol.address anchor) i))]
    rfl
  unfold combine indexedCombine
  refine if_congr (Iff.of_eq fails) rfl ?_
  have chosen := find_eq (f := fun i => breakOf ((cacheAt c prover level coords table loops i).map Prod.snd))
    (g := fun i => breakOf (indexedChild c prover level budget FlatChild table anchor i
      (loops (some i)))) coords (fun i hi => congrArg breakOf (values i hi))
  dsimp only [anchor] at chosen
  rw [chosen]
  cases coords.findSome? (fun i => breakOf (indexedChild c prover level budget FlatChild table
    (c.protocol.input prover table level) i (loops (some i)))) with
  | some => rfl
  | none => exact congrArg some (locality level coords kind ref _ _
      fun i hi => congrArg (certOr ref) (values i hi))

def indexed (level : ℕ) (coords : List Coord) (table : Table) (anchor : Point)
    (child : Child Addr Coord Slot Point Cert Break budget depth)
    (loops : Trials) (ref : Cert) : Steps Out :=
  let trial := fun (i : Coord) (sample : Sample) =>
    guard p c prover level anchor child
      (fun _ => setSlot table (c.protocol.address anchor) i (sample.1 (c.protocol.address anchor) i))
      sample.2
  (Steps.collect (fun i => Steps.search (trial i) budget (loops (some i))) none coords).bind
    fun cache => Steps.paid p.indexed (fun _ => combine c level coords table anchor ref cache)

def loopRuns (level : ℕ) (table : Table) (loops : Trials) (i : Coord) : ℕ :=
  let anchor := c.protocol.input prover table level
  loopCost (fun sample =>
    (indexedTry c prover level (node c prover budget depth (level + 1)) table anchor i sample).isSome)
    (fun sample => guardedRuns c prover level anchor (nodeRuns c prover budget depth (level + 1))
      (setSlot table (c.protocol.address anchor) i (sample.1 (c.protocol.address anchor) i))
      sample.2) budget (loops (some i))

theorem loop_pos (positive : 0 < budget) (table : Table) (loops : Trials) (i : Coord) :
    0 < loopRuns c prover level table loops i := by
  cases budget with
  | zero => omega
  | succ b =>
    unfold loopRuns
    rw [loopCost]
    apply Nat.add_pos_left
    unfold guardedRuns
    split
    · exact runs_pos _ _ _ _ _
    · exact Nat.zero_lt_one

private theorem sum_cost {α : Type} (r : α → ℕ) (positive : ∀ i, 0 < r i) (k : ℕ) (xs : List α) :
    (xs.map (fun i => k * r i + 1)).sum ≤ (k + 1) * (xs.map r).sum := by
  induction xs with
  | nil => simp
  | cons i xs ih =>
    rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons, Nat.mul_add, Nat.add_mul,
      Nat.one_mul]
    exact Nat.add_le_add (Nat.add_le_add_left (positive i) _) ih

theorem indexed_within (bounded : prover.QueryBound queries) (inside : level ≤ c.protocol.stages)
    (positive : 0 < budget) (locality : Local c) {coords : List Coord}
    (kind : c.kind level = .indexed coords)
    {child : Child Addr Coord Slot Point Cert Break budget depth}
    (ih : ChildSpec p c prover queries (level + 1) child)
    (table : Table) (loops : Trials) (ref : Cert) :
    (indexed p c prover level coords table (c.protocol.input prover table level) child loops ref).Within
      (indexedCombine c prover level coords budget FlatChild table ref loops)
      ((p.rate queries c.protocol.stages depth + 1) *
        (coords.map (loopRuns c prover level table loops)).sum + (p.indexed + 1)) := by
  let anchor := c.protocol.input prover table level
  let fresh := fun (i : Coord) (s : Sample) (_ : Unit) =>
    setSlot table (c.protocol.address anchor) i (s.1 (c.protocol.address anchor) i)
  let trial := fun i (s : Sample) => guard p c prover level anchor child (fresh i s) s.2
  have h : ∀ i, (Steps.search (trial i) budget (loops (some i))).Within
      (hit (indexedTry c prover level FlatChild table anchor i) (loops (some i)))
      (p.rate queries c.protocol.stages depth * loopRuns c prover level table loops i) := by
    intro i
    exact Steps.search_within (value := indexedTry c prover level FlatChild table anchor i)
      (runs := fun s => guardedRuns c prover level anchor Tally (fresh i s ()) s.2)
      (fun s => guard_within p c prover bounded inside ih anchor (fresh i s) s.2) _ _
  have cache := (Steps.collect_within h none coords).mono
    (sum_cost _ (loop_pos c prover positive table loops) _ coords)
  unfold indexed
  refine cache.bind ?_
  rw [← combine_eq c prover locality kind table loops ref]
  exact Steps.paid_within _ _

end
end ProtogaLattice.Akita.Fresh24.W24.Meter
