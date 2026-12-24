import PGLApplication
import ProtogaLattice.Implementation.Circuits.Rows.Cells
import ProtogaLattice.Proofs.Nebula.Memory.Unified

/-!
# Core CCS and Nebula bridge for `PGLApplication`

Connects normalized frontend application descriptions (`PGLApplication.Description` with
`d.oneColumn = 0`, matching the Rust Nebula adapter's column-0 constant convention) to core
`formal/`:

* `Description.compileCCS`, `Description.padAssignment`, `Description.restrictAssignment`:
  compile `d`'s constraint rows via core `ProtogaLattice.Exec.Circuit.compileCells` into an
  executable `FqCCS` (matching `ProtogaLattice.Exec.Circuit.compile` via `compileCCS_eq_compile`
  and column widening via `compileCCS_padCols`). Callers must supply `d.constraints.length ≤ n`
  and `d.columnCount ≤ M` because `compileCells` and `padAssignment` silently truncate rows or
  columns past `n` or `M`.
* `Description.sat_iff_compileCCS_satC`, `Description.checkSat_iff_compileCCS_satC`,
  `Description.sat_iff_fieldCCS_sat`, `Description.sat_restrictAssignment_of_compileCCS`, and
  `Description.sat_restrictAssignment_of_fieldCCS`: bidirectional satisfaction equivalence for
  canonical zero-padded witnesses, plus reverse soundness restricting arbitrary satisfying CCS
  witnesses `z : Fin M → F` back to `d.Assignment` whenever every constraint row depends only on
  columns `< d.columnCount` (`Row.DependsBelow d.columnCount`).
* `Description.HasCanonicalStateLayout`, `Description.inOf_compileCCS_eq_stateIn`,
  `Description.outOf_compileCCS_eq_stateOut`, and `Description.stateOut_eq_stateIn_iff_ccs`:
  connect the compiled CCS public-state projections (`FqCCS.inOf`, `FqCCS.outOf`) directly to
  `d.stateIn`, `d.stateOut`, and step-to-step continuity.
* `Description.boundedEvents_of_unifiedRun`, `Description.agrees_of_unifiedRun`,
  `Description.validRun_finalMemory_unique`, `Description.validRun_iff_compileCCS_and_replay`,
  `Description.validRun_of_unifiedRun_fieldCCS`, and `Description.validRun_to_canonical_ccs_and_state`:
  derive 32-bit event bounds, deterministic `finalMemory?` replay, `MemoryTrace.Agrees` with the
  final Nebula machine, and full `Description.ValidRun` directly from a core Nebula `Unified.Run`
  and ideal `FieldCCS.Sat` (without assuming an independent memory replay hypothesis). As
  documented on `Description.ValidRun`, selector Booleanity, address bounds, and declared
  column-width obligations remain explicit side conditions carried by applications/backends.
-/

namespace PGLApplication.Description

open ProtogaLattice
open ProtogaLattice.Exec
open ProtogaLattice.Exec.Circuit
open ProtogaLattice.Math
open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace

/-- The untagged `Row` list underlying `d.constraints`. -/
def rows (d : Description) : List (Row Params.v1Modulus) :=
  d.constraints.map TaggedRow.row

/-- The flattened continuity links `(outCol, inCol)` of `d`. -/
def continuityLinks (d : Description) : List (Nat × Nat) :=
  d.continuity.flatMap ContinuityGroup.links

/-- The public state width `w` determined by `d`'s continuity links. -/
def stateWidth (d : Description) : Nat :=
  d.continuityLinks.length

/-- Canonical DR-014 state layout: constant `1` at column `0`, input state at columns
`1, …, d.stateWidth`, and output state at columns `d.stateWidth + 1, …, 2 * d.stateWidth`, all
within `d.columnCount`. -/
def HasCanonicalStateLayout (d : Description) : Prop :=
  d.oneColumn = 0 ∧
  d.stateWidth + d.stateWidth < d.columnCount ∧
  ∀ (i : Fin d.stateWidth),
    (d.continuityLinks[i.val]'i.isLt).2 = 1 + i.val ∧
    (d.continuityLinks[i.val]'i.isLt).1 = 1 + d.stateWidth + i.val

/-- The executable `FqCCS` obtained by compiling `d`'s rows via core `compileCells`. Rows at index
`≥ n` and terms on columns `≥ M` are omitted by `compileCells`; theorems below require
`d.constraints.length ≤ n` and `d.columnCount ≤ M`. -/
def compileCCS (d : Description) (n M w : Nat) : FqCCS Params.v1Modulus n M 4 :=
  compileCells n M w d.rows

theorem compileCCS_eq_compile (d : Description) (n M w : Nat) :
    d.compileCCS n M w = compile n M w d.rows :=
  (compile_eq n M w d.rows).symm

/-- Zero-pad an application witness from `Fin d.columnCount` to `Fin M`. Columns at index `≥ M` are
dropped if `M < d.columnCount`; theorems below require `d.columnCount ≤ M`. -/
def padAssignment (d : Description) (M : Nat) (w : d.Assignment) : Fin M → F :=
  fun i => d.env w i.val

/-- Restrict an arbitrary `M`-column CCS assignment back to `d.Assignment` when
`d.columnCount ≤ M`. -/
def restrictAssignment (d : Description) {M : Nat} (hCol : d.columnCount ≤ M)
    (z : Fin M → F) : d.Assignment :=
  fun i => z ⟨i.val, lt_of_lt_of_le i.isLt hCol⟩

/-- Lift a zero-padded witness on `2^ℓz` columns to the hypercube assignment used by
`FieldCCS.Sat`. -/
def specAssignment (d : Description) (ℓz : Nat) (w : d.Assignment) :
    (Fin ℓz → Bool) → ZMod Params.v1Modulus :=
  fun b => toZ (d.padAssignment (2 ^ ℓz) w (binEquiv ℓz b))

theorem zAt_padAssignment (d : Description) {M : Nat} (hCol : d.columnCount ≤ M)
    (w : d.Assignment) :
    Poseidon2.zAt (d.padAssignment M w) = d.env w := by
  funext i
  simp only [Poseidon2.zAt, padAssignment, env]
  by_cases hi : i < d.columnCount
  · have hM : i < M := lt_of_lt_of_le hi hCol
    simp [hi, hM]
  · by_cases hM : i < M <;> simp [hi, hM]

theorem env_restrictAssignment_eq_zAt (d : Description) {M : Nat} (hCol : d.columnCount ≤ M)
    (z : Fin M → F) {i : Nat} (hi : i < d.columnCount) :
    d.env (d.restrictAssignment hCol z) i = Poseidon2.zAt z i := by
  have hM : i < M := lt_of_lt_of_le hi hCol
  simp [env, restrictAssignment, Poseidon2.zAt, hi, hM]

theorem compileCCS_padCols (d : Description) {n M M' : Nat} (hM : M ≤ M') (hPos : 0 < M)
    (w : Nat) (hDep : ∀ r ∈ d.rows, r.DependsBelow M) :
    d.compileCCS n M' w = (d.compileCCS n M w).padCols hM :=
  compileCells_padCols hM hPos w d.rows hDep

/-! ## Satisfaction equivalences (executable `FqCCS.satC` and ideal `FieldCCS.Sat`) -/

/-- When `d.oneColumn = 0` and the circuit fits in `n × M`, application satisfaction `d.Sat w` is
equivalent to column `0` holding `1` and the zero-padded witness satisfying core `compileCCS.satC`. -/
theorem sat_iff_compileCCS_satC (d : Description) {n M : Nat} (wState : Nat)
    (hOne : d.oneColumn = 0) (hCol : d.columnCount ≤ M) (hRow : d.constraints.length ≤ n)
    (w : d.Assignment) :
    d.Sat w ↔
      Poseidon2.zAt (d.padAssignment M w) 0 = 1 ∧
      (d.compileCCS n M wState).satC (d.padAssignment M w) = true := by
  have hz : Poseidon2.zAt (d.padAssignment M w) = d.env w := d.zAt_padAssignment hCol w
  have hlen : d.rows.length ≤ n := by simpa [rows] using hRow
  constructor
  · intro ⟨h1, hrows⟩
    have h0 : Poseidon2.zAt (d.padAssignment M w) 0 = 1 := by
      rw [hz, ← hOne]
      exact h1
    refine ⟨h0, ?_⟩
    rw [compileCCS_eq_compile, satC_compile_iff _ wState d.rows h0 hlen, hz]
    exact hrows
  · intro ⟨h0, hsat⟩
    rw [compileCCS_eq_compile, satC_compile_iff _ wState d.rows h0 hlen, hz] at hsat
    refine ⟨?_, hsat⟩
    rw [hOne, ← hz]
    exact h0

theorem checkSat_iff_compileCCS_satC (d : Description) {n M : Nat} (wState : Nat)
    (hOne : d.oneColumn = 0) (hCol : d.columnCount ≤ M) (hRow : d.constraints.length ≤ n)
    (w : d.Assignment) :
    d.checkSat w = true ↔
      Poseidon2.zAt (d.padAssignment M w) 0 = 1 ∧
      (d.compileCCS n M wState).satC (d.padAssignment M w) = true :=
  (d.checkSat_eq_true_iff w).trans (d.sat_iff_compileCCS_satC wState hOne hCol hRow w)

/-- At power-of-two dimensions `2^ℓn × 2^ℓz`, `d.Sat w` is equivalent to column `0` holding `1`
and the zero-padded assignment satisfying the ideal `FieldCCS.Sat` specification of `compileCCS`. -/
theorem sat_iff_fieldCCS_sat (d : Description) {ℓn ℓz : Nat} (wState : Nat)
    (hOne : d.oneColumn = 0) (hCol : d.columnCount ≤ 2 ^ ℓz)
    (hRow : d.constraints.length ≤ 2 ^ ℓn) (w : d.Assignment) :
    d.Sat w ↔
      Poseidon2.zAt (d.padAssignment (2 ^ ℓz) w) 0 = 1 ∧
      (d.compileCCS (2 ^ ℓn) (2 ^ ℓz) wState).toSpec.Sat (d.specAssignment ℓz w) := by
  rw [d.sat_iff_compileCCS_satC wState hOne hCol hRow w,
    FqCCS.satC_iff (d.compileCCS (2 ^ ℓn) (2 ^ ℓz) wState) (d.padAssignment (2 ^ ℓz) w)]
  rfl

attribute [local semireducible] Row.DependsBelow in
/-- Reverse soundness for arbitrary CCS assignments: when every constraint row of `d` depends only
on declared columns `< d.columnCount`, any `z : Fin M → F` with `zAt z 0 = 1` that satisfies
`d.compileCCS` restricts to a valid `d.Assignment` satisfying `d.Sat`. -/
theorem sat_restrictAssignment_of_compileCCS (d : Description) {n M : Nat} (wState : Nat)
    (hOne : d.oneColumn = 0) (hCol : d.columnCount ≤ M) (hRow : d.constraints.length ≤ n)
    (hPos : 0 < d.columnCount) (hDep : ∀ r ∈ d.rows, r.DependsBelow d.columnCount)
    (z : Fin M → F) (h0 : Poseidon2.zAt z 0 = 1)
    (hsat : (d.compileCCS n M wState).satC z = true) :
    d.Sat (d.restrictAssignment hCol z) := by
  have hlen : d.rows.length ≤ n := by simpa [rows] using hRow
  rw [compileCCS_eq_compile, satC_compile_iff z wState d.rows h0 hlen] at hsat
  refine ⟨?_, ?_⟩
  · rw [hOne, d.env_restrictAssignment_eq_zAt hCol z hPos]
    exact h0
  · intro r hr
    have hHold : r.Holds (Poseidon2.zAt z) := hsat r hr
    have hAgree : ∀ i < d.columnCount, d.env (d.restrictAssignment hCol z) i = Poseidon2.zAt z i :=
      fun i hi => d.env_restrictAssignment_eq_zAt hCol z hi
    have hrDep := hDep r hr
    exact (Row.holds_congr (hrDep.1 _ _ hAgree) (hrDep.2.1 _ _ hAgree)
      (hrDep.2.2.1 _ _ hAgree) (hrDep.2.2.2 _ _ hAgree)).mpr hHold

/-- Power-of-two ideal `FieldCCS.Sat` counterpart of `sat_restrictAssignment_of_compileCCS`. -/
theorem sat_restrictAssignment_of_fieldCCS (d : Description) {ℓn ℓz : Nat} (wState : Nat)
    (hOne : d.oneColumn = 0) (hCol : d.columnCount ≤ 2 ^ ℓz)
    (hRow : d.constraints.length ≤ 2 ^ ℓn) (hPos : 0 < d.columnCount)
    (hDep : ∀ r ∈ d.rows, r.DependsBelow d.columnCount)
    (z : Fin (2 ^ ℓz) → F) (h0 : Poseidon2.zAt z 0 = 1)
    (hsat : (d.compileCCS (2 ^ ℓn) (2 ^ ℓz) wState).toSpec.Sat
      (fun b => toZ (z (binEquiv ℓz b)))) :
    d.Sat (d.restrictAssignment hCol z) :=
  d.sat_restrictAssignment_of_compileCCS wState hOne hCol hRow hPos hDep z h0
    ((FqCCS.satC_iff (d.compileCCS (2 ^ ℓn) (2 ^ ℓz) wState) z).mpr hsat)

/-! ## Public state (`FqCCS.inOf` / `FqCCS.outOf`) correspondence -/

/-- Under `HasCanonicalStateLayout`, the compiled CCS input-state projection `inOf` recovers
`d.stateIn` verbatim. -/
theorem inOf_compileCCS_eq_stateIn (d : Description) {n M : Nat}
    (hLayout : d.HasCanonicalStateLayout) (hCol : d.columnCount ≤ M) (w : d.Assignment) :
    List.ofFn ((d.compileCCS n M d.stateWidth).inOf (d.padAssignment M w)) = d.stateIn w := by
  apply List.ext_getElem
  · simp [stateIn, continuityLinks, stateWidth, compileCCS, compileCells]
  · intro i h1 h2
    have hi : i < d.stateWidth := by
      simpa [compileCCS, compileCells] using h1
    have hltM : i + 1 < M := by
      have := hLayout.2.1
      omega
    have hLink : (d.continuityLinks[i]'hi).2 = 1 + i := (hLayout.2.2 ⟨i, hi⟩).1
    simp only [List.getElem_ofFn, FqCCS.inOf, FqCCS.pubOf, compileCCS, compileCells,
      Fin.val_castAdd, dite_eq_left hltM, padAssignment, stateIn, List.getElem_map]
    exact congrArg (d.env w) (by change i + 1 = (d.continuityLinks[i]'hi).2; omega)

/-- Under `HasCanonicalStateLayout`, the compiled CCS output-state projection `outOf` recovers
`d.stateOut` verbatim. -/
theorem outOf_compileCCS_eq_stateOut (d : Description) {n M : Nat}
    (hLayout : d.HasCanonicalStateLayout) (hCol : d.columnCount ≤ M) (w : d.Assignment) :
    List.ofFn ((d.compileCCS n M d.stateWidth).outOf (d.padAssignment M w)) = d.stateOut w := by
  apply List.ext_getElem
  · simp [stateOut, continuityLinks, stateWidth, compileCCS, compileCells]
  · intro i h1 h2
    have hi : i < d.stateWidth := by
      simpa [compileCCS, compileCells] using h1
    have hltM : d.stateWidth + i + 1 < M := by
      have := hLayout.2.1
      omega
    have hLink : (d.continuityLinks[i]'hi).1 = 1 + d.stateWidth + i := (hLayout.2.2 ⟨i, hi⟩).2
    simp only [List.getElem_ofFn, FqCCS.outOf, FqCCS.pubOf, compileCCS, compileCells,
      Fin.val_natAdd, dite_eq_left hltM, padAssignment, stateOut, List.getElem_map]
    exact congrArg (d.env w) (by change d.stateWidth + i + 1 = (d.continuityLinks[i]'hi).1; omega)

/-- Under `HasCanonicalStateLayout`, frontend state continuity `d.stateOut a = d.stateIn b` is
equivalent to compiled CCS public-state chaining `outOf (pad a) = inOf (pad b)`. -/
theorem stateOut_eq_stateIn_iff_ccs (d : Description) {n M : Nat}
    (hLayout : d.HasCanonicalStateLayout) (hCol : d.columnCount ≤ M) (a b : d.Assignment) :
    d.stateOut a = d.stateIn b ↔
      (d.compileCCS n M d.stateWidth).outOf (d.padAssignment M a) =
      (d.compileCCS n M d.stateWidth).inOf (d.padAssignment M b) := by
  rw [← d.outOf_compileCCS_eq_stateOut (n := n) hLayout hCol a,
    ← d.inOf_compileCCS_eq_stateIn (n := n) hLayout hCol b]
  exact ⟨fun h => List.ofFn_injective h, fun h => congrArg List.ofFn h⟩

/-! ## Core Nebula `Unified.Run` and `ValidRun` bridge -/

/-- A core Nebula `Unified.Run` whose reordered events bind to `d`'s memory catalog supplies the
32-bit `BoundedEvents` obligation on every step of `trace`. -/
theorem boundedEvents_of_unifiedRun {d : Description} {trace : List d.Assignment}
    {p : Geometry} {σ : Type} {app : Application p σ} {s s' : σ} {m m' : Machine}
    {steps : List (List (Option PortAccess))} {b : Binding} {order : List Event}
    (run : Unified.Run p app.Step s m steps s' m')
    (reorders : Reorders (eventsForTrace d.catalog (trace.map d.memoryWitness)) order)
    (bound : List.Forall₂ (b.Binds d.catalog) order
      (steps.flatMap fun ports => ports.filterMap id)) :
    ∀ w ∈ trace, BoundedEvents (d.events w) :=
  boundedEvents_of_executes ((Unified.run_iff_executes app).mp run) reorders bound

/-- A core Nebula `Unified.Run` from `initialMachine p` whose reordered active ports bind `d`'s
events derives deterministic `finalMemory?` replay, `Replay`, and `Agrees` between the resulting
frontend memory state and `final.memory`. -/
theorem agrees_of_unifiedRun {d : Description} {p : Plan} {σ : Type}
    {app : Application p.toGeometry σ} {s s' : σ} {final : Machine}
    {steps : List (List (Option PortAccess))} {initial : MemoryState}
    {trace : List d.Assignment} {b : Binding} {order : List Event}
    (run : Unified.Run p.toGeometry app.Step s (initialMachine p) steps s' final)
    (disjoint : b.Disjoint d.catalog)
    (inRange : ∀ e ∈ eventsForTrace d.catalog (trace.map d.memoryWitness),
      b.InRange e.memory e.address)
    (start : b.Initial d.catalog p initial)
    (reorders : Reorders (eventsForTrace d.catalog (trace.map d.memoryWitness)) order)
    (bound : List.Forall₂ (b.Binds d.catalog) order
      (steps.flatMap fun ports => ports.filterMap id)) :
    ∃ state,
      d.finalMemory? initial trace = some state ∧
      Replay initial (eventsForTrace d.catalog (trace.map d.memoryWitness)) state ∧
      Agrees p.toGeometry d.catalog b state final.memory := by
  obtain ⟨state, hRep, hAgrees⟩ :=
    agrees_of_executes ((Unified.run_iff_executes app).mp run) disjoint inRange start reorders bound
  exact ⟨state, replay?_eq_some_iff.mpr hRep, hRep, hAgrees⟩

/-- `Description.ValidRun` uniquely determines the final memory state via `finalMemory?`. -/
theorem validRun_finalMemory_unique {d : Description} {input output : List F}
    {initial final₁ final₂ : MemoryState} {trace : List d.Assignment}
    (h₁ : d.ValidRun input output initial final₁ trace)
    (h₂ : d.ValidRun input output initial final₂ trace) :
    final₁ = final₂ := by
  have hm₁ : d.finalMemory? initial trace = some final₁ := (validRun_iff_finalMemory?.mp h₁).2
  have hm₂ : d.finalMemory? initial trace = some final₂ := (validRun_iff_finalMemory?.mp h₂).2
  exact Option.some.inj (hm₁.symm.trans hm₂)

/-- `Description.ValidRun` expressed directly in terms of core compiled `FqCCS.satC` and
deterministic `finalMemory?` replay. -/
theorem validRun_iff_compileCCS_and_replay (d : Description) {n M : Nat} (wState : Nat)
    (hOne : d.oneColumn = 0) (hCol : d.columnCount ≤ M) (hRow : d.constraints.length ≤ n)
    {input output : List F} {initial final : MemoryState} {trace : List d.Assignment} :
    d.ValidRun input output initial final trace ↔
      trace.head?.map d.stateIn = some input ∧
      trace.getLast?.map d.stateOut = some output ∧
      (∀ w ∈ trace,
        Poseidon2.zAt (d.padAssignment M w) 0 = 1 ∧
        (d.compileCCS n M wState).satC (d.padAssignment M w) = true ∧
        BoundedEvents (d.events w)) ∧
      trace.IsChain (fun a b => d.stateOut a = d.stateIn b) ∧
      d.finalMemory? initial trace = some final := by
  simp only [ValidRun, finalMemory?, replay?_eq_some_iff,
    d.sat_iff_compileCCS_satC wState hOne hCol hRow, and_assoc]

/-- Assemble `Description.ValidRun` together with `finalMemory?` replay and `Agrees` directly from
ideal `FieldCCS.Sat` on every step, canonical CCS public-state continuity, and a bound core Nebula
`Unified.Run` from `initialMachine p` (deriving memory replay instead of assuming it). -/
theorem validRun_of_unifiedRun_fieldCCS (d : Description) {ℓn ℓz : Nat}
    (hLayout : d.HasCanonicalStateLayout) (hCol : d.columnCount ≤ 2 ^ ℓz)
    (hRow : d.constraints.length ≤ 2 ^ ℓn)
    {input output : List F} {initial : MemoryState} {trace : List d.Assignment}
    {p : Plan} {σ : Type} {app : Application p.toGeometry σ} {s s' : σ} {final : Machine}
    {steps : List (List (Option PortAccess))} {b : Binding} {order : List Event}
    (hIn : trace.head?.map
      (fun w => List.ofFn ((d.compileCCS (2 ^ ℓn) (2 ^ ℓz) d.stateWidth).inOf
        (d.padAssignment (2 ^ ℓz) w))) = some input)
    (hOut : trace.getLast?.map
      (fun w => List.ofFn ((d.compileCCS (2 ^ ℓn) (2 ^ ℓz) d.stateWidth).outOf
        (d.padAssignment (2 ^ ℓz) w))) = some output)
    (hSteps : ∀ w ∈ trace,
      Poseidon2.zAt (d.padAssignment (2 ^ ℓz) w) 0 = 1 ∧
      (d.compileCCS (2 ^ ℓn) (2 ^ ℓz) d.stateWidth).toSpec.Sat (d.specAssignment ℓz w))
    (hChain : trace.IsChain fun a b =>
      (d.compileCCS (2 ^ ℓn) (2 ^ ℓz) d.stateWidth).outOf (d.padAssignment (2 ^ ℓz) a) =
      (d.compileCCS (2 ^ ℓn) (2 ^ ℓz) d.stateWidth).inOf (d.padAssignment (2 ^ ℓz) b))
    (run : Unified.Run p.toGeometry app.Step s (initialMachine p) steps s' final)
    (disjoint : b.Disjoint d.catalog)
    (inRange : ∀ e ∈ eventsForTrace d.catalog (trace.map d.memoryWitness),
      b.InRange e.memory e.address)
    (start : b.Initial d.catalog p initial)
    (reorders : Reorders (eventsForTrace d.catalog (trace.map d.memoryWitness)) order)
    (bound : List.Forall₂ (b.Binds d.catalog) order
      (steps.flatMap fun ports => ports.filterMap id)) :
    ∃ state,
      d.ValidRun input output initial state trace ∧
      d.finalMemory? initial trace = some state ∧
      Agrees p.toGeometry d.catalog b state final.memory := by
  have hBounded := boundedEvents_of_unifiedRun run reorders bound
  obtain ⟨state, hFin, hRep, hAgrees⟩ :=
    agrees_of_unifiedRun run disjoint inRange start reorders bound
  have hIn' : trace.head?.map d.stateIn = some input := by
    have hfun : (fun w => List.ofFn ((d.compileCCS (2 ^ ℓn) (2 ^ ℓz) d.stateWidth).inOf
        (d.padAssignment (2 ^ ℓz) w))) = d.stateIn :=
      funext fun w => d.inOf_compileCCS_eq_stateIn hLayout hCol w
    simpa [hfun] using hIn
  have hOut' : trace.getLast?.map d.stateOut = some output := by
    have hfun : (fun w => List.ofFn ((d.compileCCS (2 ^ ℓn) (2 ^ ℓz) d.stateWidth).outOf
        (d.padAssignment (2 ^ ℓz) w))) = d.stateOut :=
      funext fun w => d.outOf_compileCCS_eq_stateOut hLayout hCol w
    simpa [hfun] using hOut
  have hChain' : trace.IsChain (fun a b => d.stateOut a = d.stateIn b) :=
    hChain.imp fun a b hab => (d.stateOut_eq_stateIn_iff_ccs (n := 2 ^ ℓn) hLayout hCol a b).mpr hab
  refine ⟨state, ⟨hIn', hOut', fun w hw => ?_, hChain', hRep⟩, hFin, hAgrees⟩
  exact ⟨(d.sat_iff_fieldCCS_sat d.stateWidth hLayout.1 hCol hRow w).mpr (hSteps w hw),
    hBounded w hw⟩

/-- Every valid application run with canonical state layout projects to ideal `FieldCCS.Sat` on
each step, matching compiled CCS `inOf`/`outOf` public-state projections and chaining, and
deterministic `finalMemory?` replay. -/
theorem validRun_to_canonical_ccs_and_state (d : Description) {ℓn ℓz : Nat}
    (hLayout : d.HasCanonicalStateLayout) (hCol : d.columnCount ≤ 2 ^ ℓz)
    (hRow : d.constraints.length ≤ 2 ^ ℓn)
    {input output : List F} {initial final : MemoryState} {trace : List d.Assignment}
    (hRun : d.ValidRun input output initial final trace) :
    let cs := d.compileCCS (2 ^ ℓn) (2 ^ ℓz) d.stateWidth
    (∀ w ∈ trace,
      Poseidon2.zAt (d.padAssignment (2 ^ ℓz) w) 0 = 1 ∧
      cs.toSpec.Sat (d.specAssignment ℓz w) ∧
      List.ofFn (cs.inOf (d.padAssignment (2 ^ ℓz) w)) = d.stateIn w ∧
      List.ofFn (cs.outOf (d.padAssignment (2 ^ ℓz) w)) = d.stateOut w) ∧
    trace.IsChain (fun a b =>
      cs.outOf (d.padAssignment (2 ^ ℓz) a) = cs.inOf (d.padAssignment (2 ^ ℓz) b)) ∧
    d.finalMemory? initial trace = some final := by
  refine ⟨fun w hw => ?_, ?_, (validRun_iff_finalMemory?.mp hRun).2⟩
  · have hsat := (d.sat_iff_fieldCCS_sat d.stateWidth hLayout.1 hCol hRow w).mp
      (hRun.2.2.1 w hw).1
    exact ⟨hsat.1, hsat.2, d.inOf_compileCCS_eq_stateIn hLayout hCol w,
      d.outOf_compileCCS_eq_stateOut hLayout hCol w⟩
  · exact hRun.2.2.2.1.imp fun a b hab =>
      (d.stateOut_eq_stateIn_iff_ccs (n := 2 ^ ℓn) hLayout hCol a b).mp hab

end PGLApplication.Description
