import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# The circuit framework's first gadgets: bits, tests, selection, decomposition, the sampler of `C`

DR-018 (`paper/decisions/DR-018-recursive-verifier.md`), Phases 3a to 3e. Each `def … : Prop` states one
gadget's meaning both ways, and the `theorem` after it proves it from the library
(`Implementation.Circuits.Gadgets.Field`, `Implementation.Circuits.Assembly.Canonical`).

* `BitGadget`: the row `x · x = x` holds exactly when `x` is a bit.
* `IsZeroGadget`: the zero test's rows give `1` when `x = 0` and `0` otherwise, and the prover's
  hint `x^(q−2)` makes them hold, in 2 rows over 2 columns.
* `SelectGadget`: the selection's row gives `y + b (x − y)`, and the prover's value makes it hold.
* `Canonical64`: over v1's prime `2^64 − 59`, the decomposition's 67 rows make its 64 columns bits
  whose number, `Σ 2^i b_i`, is `x`'s canonical value, and the prover's bits, product and inverse
  hint make every row hold, over 66 columns.
* `AndThenSequence`: two formal circuits in sequence keep both meanings and both rows.
* `CondEqGadget` (3b): `b · (x − y) = 0` holds exactly when `b = 0` or `x = y`.
* `DrawSampler` (DR-023): over v1's prime, a challenge of `C` from five squeezed elements in 850
  rows over 838 columns, exactly `challengeOfDraw` of their values, each coefficient in a column
  of its own. A `#guard` runs the prover on the five elements that `fold/delta` reads in
  `tests/Exec/ExecDuplex.lean`'s run: every row holds and the coefficients are those of a Python
  transcription of DR-023's decoder, not Lean's.
* `EMulGadget` (3c): the product in `E`, Karatsuba's 3 products one row each (DR-032), 3 rows,
  equal to `Fq2.mul`.
* `SpongeHash` (3c): DR-008's duplex sponge as a hash, with Poseidon2's formal circuit at each
  permutation call, equal to `Duplex.hash Duplex.v1`.
* `HornerGadget` (3d): `UPoly.eval` over `E` by Horner's rule, `3 (k − 1)` rows for `k`
  coefficients.
* `RoundChain` (3d): the sum-check rounds, each round's polynomial recovered from its message and
  claim at its challenge, up to `roundClaim`'s last claim, `3` rows per element of the messages.
* `EqGadget` (3d): `eq(α, ρ)` over `E`, equal to `eqVal`, `3 (2ℓ − 1)` rows for `ℓ` coordinates.
* `RingMulGadget` (3d): products in `R_q = F_q[X]/(X^N + 1)`, equal to `RqC`'s product, in
  `2N − 1` rows over `2N − 1` columns, one row at each of `2N − 1` points. At v1's ring and prime
  that is 127 rows.
* `EqTableGadget` (3e): the `eq` table over `{0,1}^n`, equal to `eqVec`, in `3 (2^n − 1)` rows.
* `FoldStep` (3e): DR-001's fold at `d = 1`, equal to `pointInst (execVerifier …)`'s folded
  instance. The stacked step's check and fold are `tests/Exec/ExecStackVerifier.lean`'s.
-/

namespace ProtogaLattice.Tests.ExecGadgets

open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit

/-- The row `x · x = x` holds exactly when `x` is a bit, over a prime `q`, for `x` depending only on the columns below the start. -/
def BitGadget : Prop :=
  ∀ (q : ℕ) [NeZero q] [Fact q.Prime] (x : Lin q) (n : ℕ) (env : Env q), x.DependsBelow n →
    (RowsHold env (rows ((bitCircuit x).main.ops n)) ↔ x.eval env = 0 ∨ x.eval env = 1)

theorem bitGadget : BitGadget := by
  intro q _ _ x n env hx
  have ha : (bitCircuit x).Assumptions n := bitCircuit_assumptions hx
  exact ⟨fun h => (bitCircuit x).sound n env ha h, fun h => ((bitCircuit x).complete n env ha h).2⟩

/-- The zero test, for `x` depending only on the columns below its start: its rows give `1` exactly when
`x = 0`; the prover's assignment makes them hold and changes only its 2 columns; and it has 2
rows. -/
def IsZeroGadget : Prop :=
  ∀ (q : ℕ) [NeZero q] [Fact q.Prime] (x : Lin q) (n : ℕ), x.DependsBelow n →
    (∀ env : Env q, RowsHold env (rows ((isZero x).ops n)) →
      ((isZero x).output n).eval env = if x.eval env = 0 then 1 else 0) ∧
    (∀ env : Env q, AgreesOutside env (fill ((isZero x).ops n) env) n 2 ∧
      RowsHold (fill ((isZero x).ops n) env) (rows ((isZero x).ops n))) ∧
    (rows ((isZero x).ops n)).length = 2

theorem isZeroGadget : IsZeroGadget := by
  intro q _ _ x n hx
  refine ⟨fun env h => (isZeroCircuit x).sound n env hx h, fun env => ?_, by rw [rows_isZero]; rfl⟩
  have := (isZeroCircuit x).complete n env hx trivial
  rw [show (isZeroCircuit x).main = isZero x from rfl, width_isZero] at this
  exact this

/-- The selection, for forms depending only on the columns below its start. Its row gives
`y + b (x − y)`, so `x` when `b = 1` and `y` when `b = 0`. The prover's assignment makes it hold and
changes only its 1 column. -/
def SelectGadget : Prop :=
  ∀ (q : ℕ) [NeZero q] (b x y : Lin q) (n : ℕ), b.DependsBelow n → x.DependsBelow n → y.DependsBelow n →
    (∀ env : Env q, RowsHold env (rows ((select b x y).ops n)) →
      ((select b x y).output n).eval env = y.eval env + b.eval env * (x.eval env - y.eval env)) ∧
    ∀ env : Env q, AgreesOutside env (fill ((select b x y).ops n) env) n 1 ∧
      RowsHold (fill ((select b x y).ops n) env) (rows ((select b x y).ops n))

theorem selectGadget : SelectGadget := by
  intro q _ b x y n hb hx hy
  refine ⟨fun env h => (selectCircuit b x y).sound n env ⟨hb, hx, hy⟩ h, fun env => ?_⟩
  have := (selectCircuit b x y).complete n env ⟨hb, hx, hy⟩ trivial
  rw [show (selectCircuit b x y).main = select b x y from rfl, width_select] at this
  exact this

/-- Over v1's prime `2^64 − 59`, for `x` depending only on the columns below `n`: the
decomposition's rows make its 64 columns bits whose number `Σ_{i<64} 2^i b_i` is `x`'s canonical
value, so no value at least `q` passes; the prover's assignment makes every row hold and changes only
its 66 columns; and it has 67 rows. -/
def Canonical64 : Prop :=
  ∀ (x : Lin Params.v1Modulus) (n : ℕ), x.DependsBelow n →
    (∀ env, RowsHold env (rows ((canonical x).ops n)) →
      (∀ i < 64, env (n + i) = 0 ∨ env (n + i) = 1) ∧
        (x.eval env).val = wsum (2 ^ ·) env n 64) ∧
    (∀ env, AgreesOutside env (fill ((canonical x).ops n) env) n 66 ∧
      RowsHold (fill ((canonical x).ops n) env) (rows ((canonical x).ops n))) ∧
    (rows ((canonical x).ops n)).length = 67

theorem canonical64 : Canonical64 := by
  intro x n hx
  refine ⟨fun env h => (canonicalCircuit x).sound n env hx h, fun env => ?_, ?_⟩
  · have := (canonicalCircuit x).complete n env hx trivial
    rw [show (canonicalCircuit x).main = canonical x from rfl, width_canonical] at this
    exact this
  · rw [rows_canonical, canonRows, List.length_append, List.length_map, List.length_range]
    rfl

/-- Two formal circuits in sequence: the rows imply both meanings, and from an assignment that meets
both preconditions the prover's assignment makes both circuits' rows hold. -/
def AndThenSequence : Prop :=
  ∀ (q : ℕ) [NeZero q] (α β : Type) (c₁ : FormalCircuit q α) (c₂ : α → FormalCircuit q β) (n : ℕ)
    (env : Env q), (c₁.andThen c₂).Assumptions n →
    (RowsHold env (rows ((c₁.andThen c₂).main.ops n)) →
      c₁.Spec n env ∧ (c₂ (c₁.main.output n)).Spec (c₁.main.next n) env) ∧
    ((c₁.andThen c₂).Pre n env →
      RowsHold (fill ((c₁.andThen c₂).main.ops n) env) (rows ((c₁.andThen c₂).main.ops n)))

theorem andThenSequence : AndThenSequence :=
  fun _ _ _ _ c₁ c₂ n env ha =>
    ⟨(c₁.andThen c₂).sound n env ha, fun hp => ((c₁.andThen c₂).complete n env ha hp).2⟩

/-- `b · (x − y) = 0` holds exactly when `b = 0` or `x = y`, over a prime `q`, for forms depending only on the columns below the start. -/
def CondEqGadget : Prop :=
  ∀ (q : ℕ) [NeZero q] [Fact q.Prime] (b x y : Lin q) (n : ℕ) (env : Env q), b.DependsBelow n →
    x.DependsBelow n → y.DependsBelow n →
    (RowsHold env (rows ((condEqCircuit b x y).main.ops n)) ↔ b.eval env = 0 ∨ x.eval env = y.eval env)

theorem condEqGadget : CondEqGadget := by
  intro q _ _ b x y n env hb hx hy
  have ha : (condEqCircuit b x y).Assumptions n := condEqCircuit_assumptions hb hx hy
  refine ⟨fun h => (condEqCircuit b x y).sound n env ha h, fun h => ?_⟩
  exact ((condEqCircuit b x y).complete n env ha h).2

/-- A challenge of `C` from five squeezed elements `xs`, over v1's prime, for elements depending
only on the columns below `n`: its rows give `challengeOfDraw` of the elements' values, each
coefficient one column; the prover's assignment, from any assignment, makes every row hold and
changes only its 838 columns; and it has 850 rows. -/
def DrawSampler : Prop :=
  ∀ (xs : Fin 5 → Lin Params.v1Modulus) (n : ℕ), (∀ k, (xs k).DependsBelow n) →
    (∀ env, RowsHold env (rows ((drawFC xs).main.ops n)) →
      RqC.ofFn (fun h => ((drawFC xs).main.output n h).eval env) =
        challengeOfDraw fun k => (xs k).eval env) ∧
    (∀ env, AgreesOutside env (fill ((drawFC xs).main.ops n) env) n 838 ∧
      RowsHold (fill ((drawFC xs).main.ops n) env) (rows ((drawFC xs).main.ops n))) ∧
    (rows ((drawFC xs).main.ops n)).length = 850 ∧
    (drawFC xs).main.output n = fun h : Fin 64 => Lin.var (n + 330 + h)

theorem drawSampler : DrawSampler := by
  intro xs n hx
  have ha := (drawFC_assumptions hx).1
  refine ⟨fun env h => drawFC_sound xs n env ((drawFC xs).sound n env ha h), fun env => ?_,
    (drawFC_sized xs n).2, drawFC_output xs n⟩
  have := (drawFC xs).complete n env ha (drawFC_noPre xs n env)
  rw [(drawFC_sized xs n).1] at this
  exact this

/-- For five squeezed forms that depend only on earlier columns, the compact gadget yields
DR-023's coefficients and its prover fills its 616 columns to satisfy its 628 rows. -/
def CompactDrawSampler : Prop :=
  ∀ (xs : Fin 5 → Lin Params.v1Modulus) (n : ℕ), (∀ k, (xs k).DependsBelow n) →
    let draw := CompactSampler.drawFC xs
    draw.Sized 616 628 ∧
    (∀ env, RowsHold env (rows (draw.main.ops n)) →
      RqC.ofFn (fun i => (draw.main.output n i).eval env) = challengeOfDraw fun k => (xs k).eval env) ∧
    (∀ env, AgreesOutside env (fill (draw.main.ops n) env) n 616 ∧
      RowsHold (fill (draw.main.ops n) env) (rows (draw.main.ops n)))

theorem compactDrawSampler : CompactDrawSampler := by
  intro xs n hx
  have h := (CompactSampler.drawFC_assumptions hx).1
  have size := CompactSampler.drawFC_sized xs
  refine ⟨size, fun env rows => CompactSampler.drawFC_sound xs n env ((CompactSampler.drawFC xs).sound n env h rows),
    fun env => ?_⟩
  have result := (CompactSampler.drawFC xs).complete n env h trivial
  rwa [(size n).1] at result

/-- The sampler on the five elements that `fold/delta` reads in `tests/Exec/ExecDuplex.lean`'s run:
whether every row holds on the prover's assignment, and the coefficients' columns, centred. -/
def drawRun : Bool × List ℤ :=
  let xs : List (Fin Params.v1Modulus) := [13028717810956088984, 13426064954031025087,
    1208447686855719768, 5154268599813971759, 15555860762050598457].map (Fin.ofNat _)
  let (ls, z) := Export.Circuit.load (xs.mapM Export.Circuit.ld)
  let c := drawFC fun k => ls.getD k 0
  let ops := c.main.ops z.size
  let w := Export.Circuit.fillArr ops z
  ((rows ops).all (Export.Circuit.rowHolds w), (List.ofFn (c.main.output z.size)).map fun f =>
    let v := (Export.Circuit.evalArr w f).val
    if v ≤ 2 then (v : ℤ) else (v : ℤ) - Params.v1Modulus)

#guard drawRun == (true, [2, 1, 2, 0, 1, 2, 1, -1, -2, -2, -2, 2, -1, 0, -1, 1, -1, 2, 0, -1, 2, 1,
  1, 0, -1, 0, 1, -2, 1, 2, 0, -1, 2, -2, -1, 2, 1, -1, 0, -2, 2, 1, -1, -1, 2, 0, 2, -1, -1, 1, -1,
  -1, 2, 0, 0, 1, -2, 2, 0, 0, -2, -2, 0, 2])

/-- The product in `E`, for factors depending only on the columns below `n`: its rows give
`Fq2.mul` of the factors' values; the prover's assignment makes them hold and changes only its 3
columns; and it has 3 rows, one for each of Karatsuba's 3 products. -/
def EMulGadget : Prop :=
  ∀ (q r : ℕ) [NeZero q] [Fact (Odd q)] (x y : ELin q) (n : ℕ), x.DependsBelow n →
    y.DependsBelow n →
    (∀ env : Env q, RowsHold env (rows ((eMul r x y).ops n)) →
      (((eMul r x y).output n).eval env : Fq2 q r) = Fq2.mul (x.eval env) (y.eval env)) ∧
    (∀ env : Env q, AgreesOutside env (fill ((eMul r x y).ops n) env) n 3 ∧
      RowsHold (fill ((eMul r x y).ops n) env) (rows ((eMul r x y).ops n))) ∧
    (rows ((eMul r x y).ops n)).length = 3

theorem eMulGadget : EMulGadget := by
  intro q r _ _ x y n hx hy
  refine ⟨fun env h => (eMulCircuit r x y).sound n env ⟨hx, hy⟩ h, fun env => ?_, by
    rw [rows_eMul]; rfl⟩
  have := (eMulCircuit r x y).complete n env ⟨hx, hy⟩ trivial
  rw [show (eMulCircuit r x y).main = eMul r x y from rfl, width_eMul] at this
  exact this

/-- DR-008's duplex sponge as a hash, for absorbed forms that depend only on the columns below `n`,
under any tag: its rows give `Duplex.hash Duplex.v1 tag` of the absorbed values, each permutation
call being Poseidon2's formal circuit; and the prover's assignment makes every row hold and changes
only its own columns. The accumulator digest and the state hash are this hash. -/
def SpongeHash : Prop :=
  ∀ (q : ℕ) [NeZero q] (tag : Fin q × Fin q) (xs : List (Lin q)) (k n : ℕ),
    (∀ x ∈ xs, x.DependsBelow n) →
    (∀ env : Env q, RowsHold env (rows ((hashFC (rootForms tag) xs k).main.ops n)) →
      ((hashFC (rootForms tag) xs k).main.output n).map (·.eval env) =
        Duplex.hash Duplex.v1 tag (xs.map (·.eval env)) k) ∧
    ∀ env : Env q,
      AgreesOutside env (fill ((hashFC (rootForms tag) xs k).main.ops n) env) n
          (width ((hashFC (rootForms tag) xs k).main.ops n)) ∧
        RowsHold (fill ((hashFC (rootForms tag) xs k).main.ops n) env)
          (rows ((hashFC (rootForms tag) xs k).main.ops n))

theorem spongeHash : SpongeHash :=
  fun _ _ tag xs k n hx =>
    ⟨fun env h => hash_rows_sound tag xs k n env hx h, fun env => hash_complete tag xs k n env hx⟩

/-- Horner's rule over `E`, for a point and coefficients that depend only on the columns below `n`:
its rows give `UPoly.eval` at the point of the coefficients' values; the prover's assignment makes
every row hold and changes only its own columns; and `k` coefficients take `3 (k − 1)` rows. -/
def HornerGadget : Prop :=
  ∀ (q r : ℕ) [NeZero q] [Fact (Odd q)] (x : ELin q) (as : List (ELin q)) (n : ℕ),
    x.DependsBelow n →
    (∀ a ∈ as, a.DependsBelow n) →
    (∀ env : Env q, RowsHold env (rows ((hornerFC r x as).main.ops n)) →
      (((hornerFC r x as).main.output n).eval env : Fq2 q r) =
        UPoly.eval (x.eval env) ⟨as.map (·.eval env)⟩) ∧
    (∀ env : Env q,
      AgreesOutside env (fill ((hornerFC r x as).main.ops n) env) n
          (width ((hornerFC r x as).main.ops n)) ∧
        RowsHold (fill ((hornerFC r x as).main.ops n) env) (rows ((hornerFC r x as).main.ops n))) ∧
    (rows ((hornerFC r x as).main.ops n)).length = 3 * (as.length - 1)

theorem hornerGadget : HornerGadget := by
  intro q r _ _ x as n hx ha
  have hA := (hornerFC_assumptions r x as n hx ha).1
  exact ⟨fun env h => hornerFC_sound r x as n env ((hornerFC r x as).sound n env hA h),
    fun env => (hornerFC r x as).complete n env hA (hornerFC_pre r x as n env),
    hornerFC_rows_length r x as n⟩

/-- The sum-check rounds over `E`, for messages `ms`, challenges `ρ` and a claimed sum `c₀` that
depend only on the columns below `n`: the rows give `roundClaim`'s last claim, each round's
polynomial recovered from its message and the claim so far and evaluated at its challenge, as the
merged verifier computes it; the prover's assignment makes every row hold and changes only its own
columns; and the rounds take `3` rows per element of their messages. -/
def RoundChain : Prop :=
  ∀ (q r ℓ : ℕ) [NeZero q] [Fact (Odd q)] (ms : Fin ℓ → List (ELin q)) (ρ : Fin ℓ → ELin q)
    (c₀ : ELin q) (n : ℕ), c₀.DependsBelow n → (∀ i, (∀ a ∈ ms i, a.DependsBelow n) ∧ (ρ i).DependsBelow n) →
    (∀ env : Env q, RowsHold env (rows ((chainFC r c₀ (List.ofFn fun i => (ms i, ρ i))).main.ops n)) →
      (((chainFC r c₀ (List.ofFn fun i => (ms i, ρ i))).main.output n).eval env : Fq2 q r) =
        roundClaim (fun i => (ms i).map (·.eval env)) (fun i => (ρ i).eval env) (c₀.eval env) ℓ
          le_rfl) ∧
    (∀ env : Env q,
      AgreesOutside env (fill ((chainFC r c₀ (List.ofFn fun i => (ms i, ρ i))).main.ops n) env) n
          (width ((chainFC r c₀ (List.ofFn fun i => (ms i, ρ i))).main.ops n)) ∧
        RowsHold (fill ((chainFC r c₀ (List.ofFn fun i => (ms i, ρ i))).main.ops n) env)
          (rows ((chainFC r c₀ (List.ofFn fun i => (ms i, ρ i))).main.ops n))) ∧
    (rows ((chainFC r c₀ (List.ofFn fun i => (ms i, ρ i))).main.ops n)).length =
      3 * ∑ i, (ms i).length

theorem roundChain : RoundChain := by
  intro q r ℓ _ _ ms ρ c₀ n hc hr
  have hA := (chainFC_assumptions r (List.ofFn fun i => (ms i, ρ i)) c₀ n hc fun p hp => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hp
    exact hr i).1
  refine ⟨fun env h => chain_sound r ms ρ c₀ n env ((chainFC r c₀ _).sound n env hA h),
    fun env => (chainFC r c₀ _).complete n env hA (chainFC_pre r _ c₀ n env), ?_⟩
  simp only [chainFC_rows_length, List.map_ofFn, List.sum_ofFn, Function.comp_def]

/-- `eq` over `E`, over a prime `q` and a non-square `r`, for coordinates that depend only on the
columns below `n`: the rows give `eqVal` of the coordinates' values; the prover's assignment makes
every row hold and changes only its own columns; and `ℓ` coordinates take `3 (2ℓ − 1)` rows. -/
def EqGadget : Prop :=
  ∀ (q r ℓ : ℕ) [NeZero q] [Fact (Odd q)] [Fact q.Prime] [Fact (NonSquare q r)]
    (α ρ : Fin ℓ → ELin q) (n : ℕ),
    (∀ j, (α j).DependsBelow n ∧ (ρ j).DependsBelow n) →
    (∀ env : Env q, RowsHold env (rows ((eqFC r (List.ofFn fun j => (α j, ρ j))).main.ops n)) →
      (((eqFC r (List.ofFn fun j => (α j, ρ j))).main.output n).eval env : Fq2 q r) =
        Protocols.eqVal (fun j => (α j).eval env) (fun j => (ρ j).eval env)) ∧
    (∀ env : Env q,
      AgreesOutside env (fill ((eqFC r (List.ofFn fun j => (α j, ρ j))).main.ops n) env) n
          (width ((eqFC r (List.ofFn fun j => (α j, ρ j))).main.ops n)) ∧
        RowsHold (fill ((eqFC r (List.ofFn fun j => (α j, ρ j))).main.ops n) env)
          (rows ((eqFC r (List.ofFn fun j => (α j, ρ j))).main.ops n))) ∧
    (rows ((eqFC r (List.ofFn fun j => (α j, ρ j))).main.ops n)).length = 3 * (2 * ℓ - 1)

theorem eqGadget : EqGadget := by
  intro q r ℓ _ _ _ _ α ρ n hd
  have hA := (eqFC_assumptions r (List.ofFn fun j => (α j, ρ j)) n fun p hp => by
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
    exact hd j).1
  refine ⟨fun env h => eq_sound r α ρ n env ((eqFC r _).sound n env hA h),
    fun env => (eqFC r _).complete n env hA (eqFC_pre r _ n env), ?_⟩
  rw [eqFC_rows_length, List.length_ofFn]

/-- The product in `R_q = F_q[X]/(X^N + 1)`, over a prime `q > 2N`, for factors whose coefficients
depend only on the columns below `n`: its rows give `RqC`'s negacyclic product of the factors'
values; the prover's assignment makes them hold and changes only its `2N − 1` columns; and it has
`2N − 1` rows, one at each of `2N − 1` points. At v1's ring, `N = 64`, over v1's prime, the bound
holds and that is 127 rows. -/
def RingMulGadget : Prop :=
  (∀ (q N : ℕ) [NeZero q] [Fact q.Prime] [NeZero N] (x y : RLin q N) (n : ℕ), 2 * N < q →
    (∀ i, (x i).DependsBelow n) → (∀ i, (y i).DependsBelow n) →
    (∀ env : Env q, RowsHold env (rows ((ringMul x y).ops n)) →
      ((ringMul x y).output n).eval env = x.eval env * y.eval env) ∧
    (∀ env : Env q, AgreesOutside env (fill ((ringMul x y).ops n) env) n (2 * N - 1) ∧
      RowsHold (fill ((ringMul x y).ops n) env) (rows ((ringMul x y).ops n))) ∧
    (rows ((ringMul x y).ops n)).length = 2 * N - 1) ∧
  2 * 64 < Params.v1Modulus ∧ 2 * 64 - 1 = 127

theorem ringMulGadget : RingMulGadget := by
  refine ⟨fun q N _ _ _ x y n hq hx hy => ?_, by norm_num [Params.v1Modulus], rfl⟩
  refine ⟨fun env h => (ringMulCircuit hq x y).sound n env ⟨hx, hy⟩ h, fun env => ?_, ?_⟩
  · have := (ringMulCircuit hq x y).complete n env ⟨hx, hy⟩ trivial
    rw [show (ringMulCircuit hq x y).main = ringMul x y from rfl, width_ringMul] at this
    exact this
  · rw [rows_ringMul, length_ringMulRows]

/-- The `eq` table over `{0,1}^n`, for a point that depends only on the columns below `k`: its rows
give `eqVec`, the table `x ↦ ∏_j (α_j if x_j, else 1 − α_j)` low bit first; the prover's assignment
makes them hold and changes only its own columns; and it has `3 (2^n − 1)` rows. -/
def EqTableGadget : Prop :=
  ∀ (q r n : ℕ) [NeZero q] [Fact (Odd q)] (α : Fin n → ELin q) (k : ℕ),
    (∀ j, (α j).DependsBelow k) →
    (∀ env : Env q, RowsHold env (rows ((eqVecFC r n α).main.ops k)) →
      ((eqVecFC r n α).main.output k).map (fun p => (p.eval env : Fq2 q r)) =
        (eqVec fun j => ((α j).eval env : Fq2 q r)).toList) ∧
    (∀ env : Env q,
      AgreesOutside env (fill ((eqVecFC r n α).main.ops k) env) k (width ((eqVecFC r n α).main.ops k)) ∧
        RowsHold (fill ((eqVecFC r n α).main.ops k) env) (rows ((eqVecFC r n α).main.ops k))) ∧
    (rows ((eqVecFC r n α).main.ops k)).length = 3 * (2 ^ n - 1)

theorem eqTableGadget : EqTableGadget := by
  intro q r n _ _ α k hα
  have hA := (eqVecFC_assumptions r n α k hα).1
  exact ⟨fun env h => eqVecFC_sound r n α k env ((eqVecFC r n α).sound k env hA h),
    fun env => (eqVecFC r n α).complete k env hA (eqVecFC_pre r n α k env),
    eqVecFC_rows_length r n α k⟩

/-- DR-001's fold at `d = 1` as a circuit, over a prime `q > 2μ` and a non-square `r`, for
inputs that depend only on the columns below `m`: its rows give the folded instance
`pointInst (execVerifier 1 (pointFoldInput …) δ α F 0 c) r'_hi`; the prover's assignment makes
them hold and changes only its own columns; and its result depends only on the columns below its
end, for the state hash. -/
def FoldStep : Prop :=
  ∀ (q r μ κ n t ℓ₁ : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ]
    (hq : 2 * μ < q) (cm₀ cm₁ : Fin κ → RLin q μ) (u₀ : RLin q μ) (Y₀ Y₁ : Fin n → RLin q μ)
    (σ δ α c : RLin q μ) (F : Fin t → RLin q μ) (rh : Fin ℓ₁ → ELin q) (m : ℕ),
    (∀ i, (cm₀ i).DependsBelow m) → (∀ i, (cm₁ i).DependsBelow m) → u₀.DependsBelow m →
    (∀ i, (Y₀ i).DependsBelow m) → (∀ i, (Y₁ i).DependsBelow m) → σ.DependsBelow m →
    δ.DependsBelow m → α.DependsBelow m → c.DependsBelow m → (∀ i, (F i).DependsBelow m) →
    (∀ j, (rh j).DependsBelow m) →
    let C := foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh
    (∀ env : Env q, RowsHold env (rows (C.main.ops m)) →
      accEval r (C.main.output m) env =
        Protocols.pointInst (execVerifier 1 (Protocols.pointFoldInput t (fun i => (cm₀ i).eval env)
          (fun i => (cm₁ i).eval env) (u₀.eval env) (fun i => (Y₀ i).eval env)
          (fun i => (Y₁ i).eval env) (σ.eval env)) (δ.eval env) (α.eval env)
          (fun i => (F i).eval env) Fin.elim0 (c.eval env)) fun j => ((rh j).eval env : Fq2 q r)) ∧
    (∀ env : Env q, AgreesOutside env (fill (C.main.ops m) env) m (width (C.main.ops m)) ∧
      RowsHold (fill (C.main.ops m) env) (rows (C.main.ops m))) ∧
    AccDepends (C.main.output m) (C.main.next m)

theorem foldStep : FoldStep := by
  intro q r μ κ n t ℓ₁ _ _ _ _ hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh m hcm₀ hcm₁ hu₀ hY₀ hY₁ hσ hδ hα hc
    hF hrh
  obtain ⟨hA, hD⟩ := foldFC_assumptions hq hcm₀ hcm₁ hu₀ hY₀ hY₁ hσ hδ hα hc hF hrh
  exact ⟨fun env h => foldFC_sound hq r cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh m env
      ((foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh).sound m env hA h),
    fun env => (foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh).complete m env hA
      (foldFC_noPre hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh m env), hD⟩

#audit_axioms ProtogaLattice.Tests.ExecGadgets.bitGadget
#audit_axioms ProtogaLattice.Tests.ExecGadgets.isZeroGadget
#audit_axioms ProtogaLattice.Tests.ExecGadgets.selectGadget
#audit_axioms ProtogaLattice.Tests.ExecGadgets.canonical64
#audit_axioms ProtogaLattice.Tests.ExecGadgets.andThenSequence
#audit_axioms ProtogaLattice.Tests.ExecGadgets.condEqGadget
#audit_axioms ProtogaLattice.Tests.ExecGadgets.drawSampler
#audit_axioms ProtogaLattice.Tests.ExecGadgets.compactDrawSampler
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.drawFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.drawFC_output
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.drawFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.drawFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.fill_wide
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.noSquareNegFive
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.quinary_complete
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.quinary_roots
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.quinary_sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.rows_wide
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.ternary_complete
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.ternary_roots
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.ternary_sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.wideFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.wideRows_depends
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.wide_complete
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.wide_sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactSampler.width_wide
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerGates.assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerGates.noPre
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerGates.sound
#audit_axioms ProtogaLattice.Exec.Circuit.checkRows_of_filled_digits
#audit_axioms ProtogaLattice.Exec.Circuit.decode_of_digit_bounds
#audit_axioms ProtogaLattice.Tests.ExecGadgets.eMulGadget
#audit_axioms ProtogaLattice.Tests.ExecGadgets.spongeHash
#audit_axioms ProtogaLattice.Tests.ExecGadgets.hornerGadget
#audit_axioms ProtogaLattice.Tests.ExecGadgets.roundChain
#audit_axioms ProtogaLattice.Tests.ExecGadgets.eqGadget
#audit_axioms ProtogaLattice.Tests.ExecGadgets.ringMulGadget
#audit_axioms ProtogaLattice.Tests.ExecGadgets.eqTableGadget
#audit_axioms ProtogaLattice.Tests.ExecGadgets.foldStep

-- The library's theorems that the targets rest on.
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.fill_andThenMain
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.next_andThenMain
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.rows_andThenMain
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.width_andThenMain
#audit_axioms ProtogaLattice.Exec.Circuit.Q_eq
#audit_axioms ProtogaLattice.Exec.Circuit.Q_val
#audit_axioms ProtogaLattice.Exec.Circuit.canonRows_depends
#audit_axioms ProtogaLattice.Exec.Circuit.agreesOutside_batch
#audit_axioms ProtogaLattice.Exec.Circuit.dependsBelow_weighted
#audit_axioms ProtogaLattice.Exec.Circuit.canonical_complete
#audit_axioms ProtogaLattice.Exec.Circuit.canonical_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eq_of_toZ_natCast
#audit_axioms ProtogaLattice.Exec.Circuit.fill_batch
#audit_axioms ProtogaLattice.Exec.Circuit.Recipe.values_exprs
#audit_axioms ProtogaLattice.Exec.Circuit.fill_canonical
#audit_axioms ProtogaLattice.Exec.Circuit.canonExprs_eval
#audit_axioms ProtogaLattice.Exec.Circuit.ofNat_bitOf_lt
#audit_axioms ProtogaLattice.Exec.Circuit.fill_isZero
#audit_axioms ProtogaLattice.Exec.Circuit.fill_nonZero
#audit_axioms ProtogaLattice.Exec.Circuit.rows_nonZero
#audit_axioms ProtogaLattice.Exec.Circuit.width_nonZero
#audit_axioms ProtogaLattice.Exec.Circuit.fill_select
#audit_axioms ProtogaLattice.Exec.Circuit.maxTop_val
#audit_axioms ProtogaLattice.Exec.Circuit.mul_eq_zero_fin
#audit_axioms ProtogaLattice.Exec.Circuit.mul_pow_sub_two
#audit_axioms ProtogaLattice.Exec.Circuit.inverse_hint
#audit_axioms ProtogaLattice.Exec.Circuit.next_batch
#audit_axioms ProtogaLattice.Exec.Circuit.permAt_local
#audit_axioms ProtogaLattice.Exec.Circuit.perm_depends
#audit_axioms ProtogaLattice.Exec.Circuit.rowsHold_congr
#audit_axioms ProtogaLattice.Exec.Circuit.Row.DependsBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.local_rows
#audit_axioms ProtogaLattice.Exec.Circuit.Row.holds_congr
#audit_axioms ProtogaLattice.Exec.Circuit.Row.equal_holds
#audit_axioms ProtogaLattice.Exec.Circuit.Row.output_holds
#audit_axioms ProtogaLattice.Exec.Circuit.Row.bit_holds
#audit_axioms ProtogaLattice.Exec.Circuit.Row.zeroProduct_holds
#audit_axioms ProtogaLattice.Exec.Circuit.Row.holds_bilinear
#audit_axioms ProtogaLattice.Exec.Circuit.Row.product_holds
#audit_axioms ProtogaLattice.Exec.Circuit.Row.pow7_holds
#audit_axioms ProtogaLattice.Exec.Circuit.Row.inverse_holds
#audit_axioms ProtogaLattice.Exec.Circuit.Row.equal_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.Row.bit_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.Row.zeroProduct_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.Row.product_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.Row.pow7_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.Row.inverse_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.bitCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.eqCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.condEqCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.rows_batch
#audit_axioms ProtogaLattice.Exec.Circuit.rows_canonical
#audit_axioms ProtogaLattice.Exec.Circuit.rows_isZero
#audit_axioms ProtogaLattice.Exec.Circuit.rows_map_row
#audit_axioms ProtogaLattice.Exec.Circuit.rows_select
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_eval_weighted
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_pow
#audit_axioms ProtogaLattice.Exec.Circuit.val_le_one
#audit_axioms ProtogaLattice.Exec.Circuit.val_ofNat_small
#audit_axioms ProtogaLattice.Exec.Circuit.width_batch
#audit_axioms ProtogaLattice.Exec.Circuit.width_canonical
#audit_axioms ProtogaLattice.Exec.Circuit.width_isZero
#audit_axioms ProtogaLattice.Exec.Circuit.width_select
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_digits
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_le
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_lt_pow
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_succ

#audit_axioms ProtogaLattice.Exec.Circuit.natEq_of_cast
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_eq_val
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_pow_add
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_add
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_mul
#audit_axioms ProtogaLattice.Exec.Circuit.val_eq_of_toZ
#audit_axioms ProtogaLattice.Exec.Circuit.dsum_succ
#audit_axioms ProtogaLattice.Exec.Circuit.dsum_digits
#audit_axioms ProtogaLattice.Exec.Circuit.dsum_lt
#audit_axioms ProtogaLattice.Exec.Circuit.dsum_digit
#audit_axioms ProtogaLattice.Exec.Circuit.foldl_divPow
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_eval_lsum
#audit_axioms ProtogaLattice.Exec.Circuit.lval_append
#audit_axioms ProtogaLattice.Exec.Circuit.lval_flatMap
#audit_axioms ProtogaLattice.Exec.Circuit.lval_le
#audit_axioms ProtogaLattice.Exec.Circuit.lval_reduce
#audit_axioms ProtogaLattice.Exec.Circuit.length_reduce
#audit_axioms ProtogaLattice.Exec.Circuit.mem_reduce
#audit_axioms ProtogaLattice.Exec.Circuit.lsum_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.modulus_lt
#audit_axioms ProtogaLattice.Exec.Circuit.modulus_pos
#audit_axioms ProtogaLattice.Exec.Circuit.modEq_modulusProd
#audit_axioms ProtogaLattice.Exec.Circuit.rows_witnessBatches
#audit_axioms ProtogaLattice.Exec.Circuit.rows_wide
#audit_axioms ProtogaLattice.Exec.Circuit.width_wide
#audit_axioms ProtogaLattice.Exec.Circuit.fill_wide
#audit_axioms ProtogaLattice.Exec.Circuit.val_le_of_toZ
#audit_axioms ProtogaLattice.Exec.Circuit.quinary_sound
#audit_axioms ProtogaLattice.Exec.Circuit.ternary_sound
#audit_axioms ProtogaLattice.Exec.Circuit.length_drawTerms
#audit_axioms ProtogaLattice.Exec.Circuit.length_resultTerms
#audit_axioms ProtogaLattice.Exec.Circuit.length_checkTerms
#audit_axioms ProtogaLattice.Exec.Circuit.lval_reduce_le
#audit_axioms ProtogaLattice.Exec.Circuit.dvd_lval_checkTerms
#audit_axioms ProtogaLattice.Exec.Circuit.check_sound
#audit_axioms ProtogaLattice.Exec.Circuit.lval_drawTerms
#audit_axioms ProtogaLattice.Exec.Circuit.lval_resultTerms
#audit_axioms ProtogaLattice.Exec.Circuit.lval_checkTerms
#audit_axioms ProtogaLattice.Exec.Circuit.ofInt_sub_two
#audit_axioms ProtogaLattice.Exec.Circuit.wide_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eval_drawExpr
#audit_axioms ProtogaLattice.Exec.Circuit.drawNat_eq
#audit_axioms ProtogaLattice.Exec.Circuit.drawNat_lt
#audit_axioms ProtogaLattice.Exec.Circuit.lval_drawTerms_eq
#audit_axioms ProtogaLattice.Exec.Circuit.lval_congr
#audit_axioms ProtogaLattice.Exec.Circuit.quinary_complete
#audit_axioms ProtogaLattice.Exec.Circuit.ternary_complete
#audit_axioms ProtogaLattice.Exec.Circuit.check_complete
#audit_axioms ProtogaLattice.Exec.Circuit.eval_coeffExpr
#audit_axioms ProtogaLattice.Exec.Circuit.eval_checkExprs
#audit_axioms ProtogaLattice.Exec.Circuit.dependsBelow_var_add_const
#audit_axioms ProtogaLattice.Exec.Circuit.drawTerms_depends
#audit_axioms ProtogaLattice.Exec.Circuit.resultTerms_depends
#audit_axioms ProtogaLattice.Exec.Circuit.checkTerms_depends
#audit_axioms ProtogaLattice.Exec.Circuit.checkGap_depends
#audit_axioms ProtogaLattice.Exec.Circuit.wideRows_depends
#audit_axioms ProtogaLattice.Exec.Circuit.quot_lt
#audit_axioms ProtogaLattice.Exec.Circuit.wide_complete
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_congr
#audit_axioms ProtogaLattice.Exec.Circuit.canonSpec_congr
#audit_axioms ProtogaLattice.Exec.Circuit.drawChain_pre
#audit_axioms ProtogaLattice.Exec.Circuit.drawFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.drawFC_main
#audit_axioms ProtogaLattice.Exec.Circuit.canonicalCircuit_next
#audit_axioms ProtogaLattice.Exec.Circuit.canonicalCircuit_output
#audit_axioms ProtogaLattice.Exec.Circuit.drawFC_output
#audit_axioms ProtogaLattice.Exec.Circuit.drawFC_next
#audit_axioms ProtogaLattice.Exec.Circuit.drawFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.drawFC_assumptions

#audit_axioms ProtogaLattice.Exec.Circuit.ELin.eval_add
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.andThen_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.andThen_next
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.andThen_output
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.andThen_pre
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.andThen_spec
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.mapOut_next
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.mapOut_ops
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.mapOut_output
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.DependsBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.DependsBelow.sub
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.dependsBelow_ofConst
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.dependsBelow_of_terms
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.dependsBelow_var
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.dependsBelow_zero
#audit_axioms ProtogaLattice.Exec.Circuit.StateDepends.addAt
#audit_axioms ProtogaLattice.Exec.Circuit.StateDepends.blockList
#audit_axioms ProtogaLattice.Exec.Circuit.StateDepends.mono
#audit_axioms ProtogaLattice.Exec.Circuit.StateDepends.readAt
#audit_axioms ProtogaLattice.Exec.Circuit.StateDepends.readAt_fst
#audit_axioms ProtogaLattice.Exec.Circuit.absorbFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.absorbFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.absorbFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.blockList_eval
#audit_axioms ProtogaLattice.Exec.Circuit.blockOf_eval
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.DependsBelow.add
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.DependsBelow.neg
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.DependsBelow.smul
#audit_axioms ProtogaLattice.Exec.Circuit.eMulRows_depends
#audit_axioms ProtogaLattice.Exec.Circuit.eMul_sound
#audit_axioms ProtogaLattice.Exec.Circuit.evalState_addAt
#audit_axioms ProtogaLattice.Exec.Circuit.evalState_readAt
#audit_axioms ProtogaLattice.Exec.Circuit.fill_eMul
#audit_axioms ProtogaLattice.Exec.Circuit.eMulExprs_eval
#audit_axioms ProtogaLattice.Exec.Circuit.hashFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.hashFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.hashFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.hash_complete
#audit_axioms ProtogaLattice.Exec.Circuit.hash_eq
#audit_axioms ProtogaLattice.Exec.Circuit.hash_rows_sound
#audit_axioms ProtogaLattice.Exec.Circuit.init_depends
#audit_axioms ProtogaLattice.Exec.Circuit.length_blockList
#audit_axioms ProtogaLattice.Exec.Circuit.permBlockFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.permBlockFC_output_depends
#audit_axioms ProtogaLattice.Exec.Circuit.permBlockFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.permBlockFC_spec
#audit_axioms ProtogaLattice.Exec.Circuit.permBlockFC_state
#audit_axioms ProtogaLattice.Exec.Circuit.rows_eMul
#audit_axioms ProtogaLattice.Exec.Circuit.run_absorb
#audit_axioms ProtogaLattice.Exec.Circuit.run_absorbOne
#audit_axioms ProtogaLattice.Exec.Circuit.run_squeeze
#audit_axioms ProtogaLattice.Exec.Circuit.run_squeezeOne
#audit_axioms ProtogaLattice.Exec.Circuit.squeezeFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.squeezeFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.squeezeFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.width_eMul

#audit_axioms ProtogaLattice.Exec.Circuit.ELin.DependsBelow.add
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.DependsBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.DependsBelow.sub
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.dependsBelow_one
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.dependsBelow_zero
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.eval_one
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.eval_sub
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.eval_zero
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.le_next
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.rows_andThen
#audit_axioms ProtogaLattice.Exec.Circuit.chainFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.chainFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.chainFC_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.chainFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.chain_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eMulCircuit_next
#audit_axioms ProtogaLattice.Exec.Circuit.eMulCircuit_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.eMul_output_depends
#audit_axioms ProtogaLattice.Exec.Circuit.eqFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.eqFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.eqFC_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.eqFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eq_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eval_eqFactor
#audit_axioms ProtogaLattice.Exec.Circuit.eval_foldr_add
#audit_axioms ProtogaLattice.Exec.Circuit.eval_roundForms
#audit_axioms ProtogaLattice.Exec.Circuit.foldr_add_depends
#audit_axioms ProtogaLattice.Exec.Circuit.hornerFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.hornerFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.hornerFC_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.hornerFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.length_roundForms
#audit_axioms ProtogaLattice.Exec.Circuit.roundClaim_eq_foldl
#audit_axioms ProtogaLattice.Exec.Circuit.roundForms_depends

#audit_axioms ProtogaLattice.Exec.Circuit.aeval_polyOf
#audit_axioms ProtogaLattice.Exec.Circuit.aeval_polyOf_reduce
#audit_axioms ProtogaLattice.Exec.Circuit.coeff_polyOf
#audit_axioms ProtogaLattice.Exec.Circuit.coeff_polyOf_mul
#audit_axioms ProtogaLattice.Exec.Circuit.eval_polyOf
#audit_axioms ProtogaLattice.Exec.Circuit.fill_ringMul
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulExprs_eval
#audit_axioms ProtogaLattice.Exec.Circuit.linSum_depends
#audit_axioms ProtogaLattice.Exec.Circuit.natDegree_polyOf_le
#audit_axioms ProtogaLattice.Exec.Circuit.polyOf_mul_eq
#audit_axioms ProtogaLattice.Exec.Circuit.polyOf_ringMulValues
#audit_axioms ProtogaLattice.Exec.Circuit.powForm_depends
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulRows_depends
#audit_axioms ProtogaLattice.Exec.Circuit.ringMul_complete
#audit_axioms ProtogaLattice.Exec.Circuit.ringMul_output_depends
#audit_axioms ProtogaLattice.Exec.Circuit.ringMul_sound
#audit_axioms ProtogaLattice.Exec.Circuit.rows_ringMul
#audit_axioms ProtogaLattice.Exec.Circuit.toRq_eval
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_eval_linSum
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_eval_powForm
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_eval_prodAt
#audit_axioms ProtogaLattice.Exec.Circuit.width_ringMul
#audit_axioms ProtogaLattice.Exec.Circuit.length_ringMulRows
#audit_axioms ProtogaLattice.Exec.Circuit.fill_ringMul_coeff

#audit_axioms ProtogaLattice.Exec.Circuit.ELin.DependsBelow.cmul
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.DependsBelow.conj
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.DependsBelow.smul
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.dependsBelow_ofInt
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.eval_cmul
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.eval_conj
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.eval_coord
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.eval_ofInt
#audit_axioms ProtogaLattice.Exec.Circuit.ELin.eval_smul
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.andThen_assume
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.andThen_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.andThen_prop
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.andThen_value
#audit_axioms ProtogaLattice.Exec.Circuit.RLin.DependsBelow.add
#audit_axioms ProtogaLattice.Exec.Circuit.RLin.DependsBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.RLin.dependsBelow_one
#audit_axioms ProtogaLattice.Exec.Circuit.RLin.dependsBelow_sum
#audit_axioms ProtogaLattice.Exec.Circuit.RLin.dependsBelow_zero
#audit_axioms ProtogaLattice.Exec.Circuit.RLin.eval_add
#audit_axioms ProtogaLattice.Exec.Circuit.RLin.eval_one
#audit_axioms ProtogaLattice.Exec.Circuit.RLin.eval_sum
#audit_axioms ProtogaLattice.Exec.Circuit.RLin.eval_zero
#audit_axioms ProtogaLattice.Exec.Circuit.RLin.getD_depends
#audit_axioms ProtogaLattice.Exec.Circuit.andThen_eval
#audit_axioms ProtogaLattice.Exec.Circuit.combine_sound
#audit_axioms ProtogaLattice.Exec.Circuit.ctFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.ctFC_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.ctFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.ctPairs_depends
#audit_axioms ProtogaLattice.Exec.Circuit.dot3FC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.dot3FC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.dot3FC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.dotFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.dotFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.dotFC_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.dotFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eMulCircuit_assume
#audit_axioms ProtogaLattice.Exec.Circuit.eTildeFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.eTildeFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.eTildeFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.condEqECircuit_spec
#audit_axioms ProtogaLattice.Exec.Circuit.eqLoEltL_depends
#audit_axioms ProtogaLattice.Exec.Circuit.eqVecFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.eqVecFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.eqVecFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.eqVecFC_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.eqVecFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eval_claimValL
#audit_axioms ProtogaLattice.Exec.Circuit.eval_eqLoEltL
#audit_axioms ProtogaLattice.Exec.Circuit.eval_getD_of_map
#audit_axioms ProtogaLattice.Exec.Circuit.eval_getElem_of_map
#audit_axioms ProtogaLattice.Exec.Circuit.eval_pubAtL
#audit_axioms ProtogaLattice.Exec.Circuit.eval_tabEntry
#audit_axioms ProtogaLattice.Exec.Circuit.eval_thetaL
#audit_axioms ProtogaLattice.Exec.Circuit.getD_depends
#audit_axioms ProtogaLattice.Exec.Circuit.getElem_of_map_eq
#audit_axioms ProtogaLattice.Exec.Circuit.kTildeFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.kTildeFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.listFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.listFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.listFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.listFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.mulEachFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.mulEachFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.mulEachFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.mulEachFC_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.mulEachFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.ncFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.ncFC_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.ncFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.powTabFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.powTabFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.powTabFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.powTabFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.pow_zero_index
#audit_axioms ProtogaLattice.Exec.Circuit.prodFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.prodFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.prodFC_rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.prodFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.pubCellsFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.pubCellsFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.pubCellsFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.pubValFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulCircuit_assume
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulCircuit_next
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulEach_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulEach_length
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulEach_pre
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulEach_sound
#audit_axioms ProtogaLattice.Exec.Circuit.termsFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.termsFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.termsFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.thetaL_depends

#audit_axioms ProtogaLattice.Exec.Circuit.RLin.getD_zero_depends
#audit_axioms ProtogaLattice.Exec.Circuit.ctFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.eMulCircuit_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.eval_getD_rlin
#audit_axioms ProtogaLattice.Exec.Circuit.foldFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.foldFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.foldFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.listFC_noPre_ofFn
#audit_axioms ProtogaLattice.Exec.Circuit.powChainFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.powChainFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.powChainFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulCircuit_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.sqChainFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.sqChainFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.sqChainFC_sound

-- Export.CircuitVectors: v1's bound for its products, and the theorems its files name
#audit_axioms ProtogaLattice.Export.Circuit.hq

open Lean Elab Command in
run_cmd do
  let env ← getEnv
  for n in Export.Circuit.allTheorems do
    unless env.contains n.toName do
      throwError m!"circuit vector files name {n}, which does not exist"

end ProtogaLattice.Tests.ExecGadgets
