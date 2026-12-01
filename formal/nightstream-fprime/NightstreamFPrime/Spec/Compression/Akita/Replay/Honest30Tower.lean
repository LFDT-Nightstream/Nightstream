import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Table

/-! The transcript of a prover of `tower30` on the table `T_code` names its wire messages and its
answers (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Theorem 10.9 and
Section 10.3; `Key30.noteTower_accepts` of `Key30Accept.lean`).

- `point30 … proof`: the transcript of the prover `.done proof` of `tower30` on `T_code`.
  `point30_wire`, `point30_reply`: its wire message `k ≤ total` is `proof k`, and its answer
  `k < total` is `T_code` at the address of the messages `0 … k` of the proof. `point30_code`: with
  `Fit30` of the family of the proof, this answer is `reply30 k` on the state of the replay of the
  bytes of the proof (causality, `codeTable30_wireAddress`). These facts hold for each proof, so
  for each form of the response admission.
- `TowerFit30`: the fit conditions `Key30.Fit` (Akita Definition 10.5) for the keys and the
  decoders of `tower30`. `towerFit30_zero`: they hold for the zero tables when the setup prefix
  `flat30` is 0 (`Key30.fit_zero`).
- `exists_point30` (form A of the response admission): `Key30.noteTower_accepts` at `T_code`. With
  `TowerFit30`, a proof exists whose first message has the commitments, the points and the values
  of the tables, and `Key30.Tower.accepts` of `tower30` accepts `point30` of it. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib (mle)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address Prefix Page wireAddress)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {r : Key30.Row} (member : r ∈ Key30.rows)
  (pub : Public) (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  (total : ℕ) (work : ℕ → ℕ) (respond : ℕ → Key30.Wire r E → ℕ)

local notation "towerOf" =>
  tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

local notation "tableOf" =>
  codeTable30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub work respond

/-- The transcript of the prover `.done proof` of `tower30` on the table `T_code`. -/
noncomputable def point30 (proof : ℕ → Key30.Wire r E) :
    Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total :=
  ((towerOf).body (tower30_shared member pub) Page.read 0
    ((towerOf).accepts (tower30_shared member pub) Page.read)).protocol.final (.done proof)
      (tableOf)

/-- The wire message `k ≤ total` of `point30` is the message `k` of the proof. -/
theorem point30_wire (proof : ℕ → Key30.Wire r E) {k : ℕ} (le : k ≤ total) :
    (point30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total work respond
      proof).wire k = proof k :=
  Extract.final_wire (.done proof) _ le

/-- The answer `k < total` of `point30` is `T_code` at the address of the messages `0 … k` of the
proof. -/
theorem point30_reply (proof : ℕ → Key30.Wire r E) {k : ℕ} (lt : k < total) :
    (point30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total work respond
      proof).reply k = some ((tableOf) (wireAddress proof total k)) :=
  Extract.final_reply (.done proof) _ lt

/-- Causality on `point30`: when the family of the proof with the nonces `work` and `respond` has
`Fit30`, the answer `k < total` of `point30` is `reply30 k` on the state before `limitAt k` of the
replay of the bytes of the proof. -/
theorem point30_code {proof : ℕ → Key30.Wire r E}
    (fit : Fit30 r pub proof work fun j => respond j (proof j)) {k : ℕ} (lt : k < total) :
    (point30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total work respond
      proof).reply k = some (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
        (bytesState30 E r pub proof work (fun j => respond j (proof j))
          (limitAt pub.ops.toList k))) := by
  rw [point30_reply member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total work
    respond proof lt, codeTable30_wireAddress E r block block₁ block₂ block₃ block₄ block₅ block₆
    blockL pub work respond fit (Nat.le_of_lt lt)]

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Common.open128 Common.open128_fits :
    CodeSlot E → Option (Rq Key30.level₄.shape.innerDegree))

local notation "code₅" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₅.shape.innerDegree))

local notation "code₆" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₆.shape.innerDegree))

local notation "codeL" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.terminal.innerDegree))

omit [DecidableEq Coord] in
variable (E) in
/-- The fit conditions `Key30.Fit` of the honest prover (Akita Definition 10.5) for the keys of
`tower30`: the setup prefix `flat30`, the matrices of the root and of each fold 1 to 6 from the
setup prefix of the layout, and the decoders of the code. -/
def TowerFit30 (tables : Fin 3 → Table) : Prop :=
  Key30.Fit member (flat30 pub) (fun _ => basis E) (rootKey30 r pub) (rootOpenKey30 r pub)
    (Key30.rootDecode E r) (fun _ => basis E)
    (fun g => Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape g))
    ⟨Setup.shared (flatOf (setup30 r pub 1)) (Key30.level₁ r).openDegree (Key30.level₁ r).openRank _
      (Key30.level₁ r).openSetupCode,
      PathKey.ofSetup (flatOf (setup30 r pub 1)) (Key30.level₁ r).chain⟩
    (Key30.decode₁ E r) (basis E) (Key.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).shape)
    (OpeningKey.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).opening) code₂ (basis E)
    (Key.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).shape)
    (OpeningKey.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).opening) code₃
    (Key.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.shape)
    (OpeningKey.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.opening) code₄
    (Key.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.shape)
    (OpeningKey.ofSetup (flatOf (setup30 r pub 5)) Key30.level₅.opening) code₅
    (Key.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.shape)
    (OpeningKey.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.opening) code₆ codeL tables

omit [Fintype E] [DecidableEq E] [DecidableEq Coord] in
/-- `TowerFit30` holds for the zero tables when the setup prefix `flat30` of the public input is 0
(`Key30.fit_zero`). -/
theorem towerFit30_zero (zero : flat30 pub = 0) : TowerFit30 E member pub fun _ => 0 := by
  unfold TowerFit30
  rw [zero]
  exact Key30.fit_zero member _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

/-- `Key30.noteTower_accepts` at `T_code` (form A of the response admission): with injective
coordinates, the terminal at a stage of the transcript (`586 < total`), the tables with `live` and
the points with `lengths`, and the fit conditions `TowerFit30`, a proof exists whose first message
has the commitments of the tables, the points and the values of the tables at the points, and
`Key30.Tower.accepts` of `tower30` accepts its transcript `point30` on `T_code`. `point30_wire`,
`point30_reply` and `point30_code` name the wire messages and the answers of this transcript. -/
theorem exists_point30 [Nonempty Coord] (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total) {tables : Fin 3 → Table}
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    {places : Fin 3 → List E} (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (fit : TowerFit30 E member pub tables) :
    ∃ proof : ℕ → Key30.Wire r E,
      (proof 0).data.commit = (fun g => (commit (rootKey30 r pub g) (tables g)).1) ∧
      (proof 0).data.place = places ∧
      (proof 0).data.value = (fun g => mle (places g) (lifted E (tables g))) ∧
      (towerOf).accepts (tower30_shared member pub) Page.read
        (point30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total work
          respond proof) := by
  have drawn := tower30_drawn (E := E) member pub injective injective₁ injective₂ injective₃
    injective₄ injective₅ injective₆ injectiveL inside
  obtain ⟨-, proof, -, committed, placed, valued, holds⟩ := Key30.noteTower_accepts member _ _ _ _
    block _ _ _ block₁ _ _ _ block₂ _ _ _ block₃ _ _ block₄ _ _ block₅ _ _ block₆ _ blockL
    (tower30_shared member pub) ⟨drawn.injective, drawn.injective₁, drawn.injective₂,
      drawn.injective₃, drawn.injective₄, drawn.injective₅, drawn.injective₆, drawn.next,
      drawn.inside, drawn.injectiveL, drawn.decodeL⟩ (tableOf)
    (codeTable30_none E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub work respond)
    live lengths fit
  exact ⟨proof, committed, placed, valued, holds⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
