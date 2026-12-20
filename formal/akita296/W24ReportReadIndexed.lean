import W24ReportRead

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Lazy
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Checkpoint
open Probe (Reads)
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {A P C V Proof Cert Break Cand Key Witness K : Type}
  [DecidableEq A] [DecidableEq P] [Fintype C] [DecidableEq C] [Nonempty V]
  (c : Structure A P C V Proof Cert Break Cand Key Witness)
  (prover : OracleComp A (C → V) Proof) {b d level q : ℕ} (σ : K → V)

local notation "Names" => (A → C → K)
local notation "Table" => (A → C → V)
local notation "Out" => Option (Cert ⊕ Break)
local notation "Labels" => Tape A C K b d
local notation "Actual" => Tape A C V b d
local notation "FlatChild" => node c prover b d (level + 1)
local notation "Tally" => nodeRuns c prover b d (level + 1)
local notation "R" => volume C q c.protocol.stages
local notation "Entry" => Option ((V × V) × (Cert ⊕ Break))

def tagged (level : ℕ) (anchor : P) (child : Child A P C K V Cert Break b d)
    (names : Names) (i : C) (s : Names × Labels) : OracleComp K V Entry :=
  let a := c.protocol.address anchor
  .query (s.1 a i) fun new =>
    .query (names a i) fun old =>
      Probe.bind (guard c prover level anchor child (setSlot names a i (s.1 a i)) s.2)
        fun out => .done (out.map (fun z => ((new, old), z)))

def merge (level : ℕ) (coords : List C) (ref : Cert) (cache : C → Entry) : Out :=
  if ∃ i ∈ coords, (cache i).elim True fun z => c.key level i z.1.1 = c.key level i z.1.2 then none
  else
    match coords.findSome? fun i => breakOf ((cache i).map Prod.snd) with
    | some broken => some (.inr broken)
    | none => some (c.combine level ref fun i => certOr ref ((cache i).map Prod.snd))

def indexed (level : ℕ) (coords : List C) (anchor : P) (child : Child A P C K V Cert Break b d)
    (names : Names) (loops : Loops A C K b Labels) (ref : Cert) : OracleComp K V Out :=
  Probe.bind (Probe.gather
    (fun i => Probe.search (tagged c prover level anchor child names i) b (loops (some i)))
    none coords) (fun cache => .done (merge c level coords ref cache))

omit [Nonempty V] in
private theorem tagged_search {α β γ δ : Type} (f : γ → Option β)
    (tag : γ → δ) (decode : α → γ) (trial : α → OracleComp K V (Option (δ × β)))
    (runs : γ → ℕ) (k : ℕ) (h : ∀ a, Reads σ (trial a)
      ((f (decode a)).map (fun z => (tag (decode a), z))) (k * runs (decode a)))
    (tape : Fin b → α) :
    Reads σ (Probe.search trial b tape)
      ((Meter.hit f (decode ∘ tape)).map (fun pair => (tag pair.1, pair.2)))
      (k * loopCost (fun s => (f s).isSome) runs b (decode ∘ tape)) := by
  let val := fun s => (f s).map (fun z => (tag s, z))
  have got := Probe.search_reads (value := val) (decode := decode) (cost := runs) h b tape
  have test : (fun s => (val s).isSome = true) = fun s => (f s).isSome = true := by
    funext s
    unfold val
    cases f s <;> rfl
  rw [test] at got
  unfold Meter.hit
  generalize he : firstPass (fun s => (f s).isSome = true) b (decode ∘ tape) = w at got ⊢
  cases w with
  | none => exact got
  | some s => simpa [val, Function.comp_def] using got

def tag (a : A) (i : C) (table : Table) (s : Table × Actual) := (s.1 a i, table a i)

omit [DecidableEq A] [DecidableEq P] [Fintype C] [DecidableEq C] [Nonempty V] in
private theorem merge_eq (level : ℕ) (coords : List C) (anchor : P) (table : Table)
    (ref : Cert) (cache : C → Option ((Table × Actual) × (Cert ⊕ Break))) :
    merge c level coords ref (fun i => (cache i).map fun pair =>
      (tag (c.protocol.address anchor) i table pair.1, pair.2)) =
    Meter.combine c level coords table anchor ref cache := by
  unfold merge Meter.combine
  refine if_congr (exists_congr fun i => and_congr_right fun _ => ?_) rfl ?_
  · dsimp only
    cases cache i <;> rfl
  · simp only [Option.map_map, Function.comp_def]
    cases coords.findSome? (fun i => breakOf ((cache i).map Prod.snd)) <;> rfl

theorem indexed_reads (bounded : prover.QueryBound q) (inside : level ≤ c.protocol.stages)
    (locality : Meter.Local c) {coords : List C} (kind : c.kind level = .indexed coords)
    {child : Child A P C K V Cert Break b d} (ih : Spec c prover σ q (level + 1) child)
    (names : Names) (loops : Loops A C K b Labels) (ref : Cert) :
    Reads σ (indexed c prover level coords (c.protocol.input prover (fill σ names) level)
      child names loops ref)
      (indexedCombine c prover level coords b FlatChild (fill σ names) ref (fun i => sample σ ∘ loops i))
      (R * (coords.map (Meter.loopRuns c prover level (fill σ names)
        (fun i => sample σ ∘ loops i))).sum) := by
  let anchor := c.protocol.input prover (fill σ names) level
  let a := c.protocol.address anchor
  let runs := fun i (s : Table × Actual) => guardedRuns c prover level anchor Tally
    (setSlot (fill σ names) a i (s.1 a i)) s.2
  let trial := fun i => indexedTry c prover level FlatChild (fill σ names) anchor i
  have each (i : C) (s : Names × Labels) :
      Reads σ (tagged c prover level anchor child names i s)
        ((trial i (sample σ s)).map fun z => (tag a i (fill σ names) (sample σ s), z))
        (R * runs i (sample σ s)) := by
    have h := guard_reads c prover σ bounded inside ih anchor (setSlot names a i (s.1 a i)) s.2
    rw [fill_slot] at h
    have pos : 0 < runs i (sample σ s) := by
      unfold runs guardedRuns
      split
      · exact Meter.runs_pos _ _ _ _ _
      · exact Nat.zero_lt_one
    have enough : 2 ≤ R * runs i (sample σ s) :=
      (show 2 ≤ R by unfold volume; omega).trans (by simpa using Nat.mul_le_mul_left (R) pos)
    refine Reads.mono (n := R * runs i (sample σ s) - 2 + 1 + 1)
      (Probe.ask (Probe.ask (h.bind (m := 0) ?_))) (by omega)
    exact Probe.done _ _
  let f := fun i => Meter.hit (trial i) (sample σ ∘ loops (some i))
  have all := Probe.gather_reads (fun i => tagged_search σ (trial i)
    (tag a i (fill σ names)) (sample σ) _ (runs i) (R) (each i) (loops (some i))) none coords
  let full := fun i => sample σ ∘ loops i
  let cache := Meter.cacheAt c prover level coords (fill σ names) full
  have eq : (fun i => if i ∈ coords then (f i).map fun pair =>
      (tag a i (fill σ names) pair.1, pair.2) else none) =
      (fun i => (cache i).map fun pair => (tag a i (fill σ names) pair.1, pair.2)) := by
    funext i
    by_cases mem : i ∈ coords
    · simp only [cache, Meter.cacheAt, mem, ite_true]; rfl
    · simp [cache, Meter.cacheAt, mem]
  refine Reads.mono (all.bind (m := 0) ?_) ?_
  · rw [eq, ← Meter.combine_eq c prover locality kind]
    exact ⟨merge_eq c level coords anchor (fill σ names) ref cache, le_rfl⟩
  · rw [List.sum_map_mul_left]
    exact le_rfl

end
end ProtogaLattice.Akita.Fresh24.W24.Lazy
