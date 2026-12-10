import ProtogaLattice.Proofs.Folding.Lane.Chain

/-!
# DR-038's chain with one slot per circuit, extraction backwards over its folds

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A, "What Lean must prove"
item 2, with DR-020's slots: one accumulator per circuit. It is DR-030's run
(`Proofs.Folding.Lane.Chain`) with `k` accumulators. Every circuit's CCS has the type of `F'`'s,
`FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s`, over one key, layout and front end, since one setup serves them
all. A node names the slot it folds into, and the other slots pass through it unchanged.

* `SlotTree`: a deterministic prover over a chain with `Ls i` folds into slot `i`. A node names its
  slot `j` and carries what a `LaneTree` node carries.
* `SlotChain`: what a chain fixes, a `LaneChain` with a CCS for each slot. `SlotChain.slot j` is
  slot `j`'s run.
* `slotNext`: the instances a child receives, slot `j`'s replaced by `laneNext`'s.
* `slotExt`: the extractor. At a node of slot `j` it rewinds slot `j` as `laneExt` does, and takes
  every other slot's witness from the child at the rewinding choice's first tuple.
* `SlotChain.extract`: by induction on the tree, every node's collisions are `0` or solutions of
  `MSIS_{6Tγ}` for its slot's children's bound `γ = γ_max + L' T (b − 1)`, with `L'` folds into
  its slot below it. If every collision is `0`, every slot's extracted witness is in `LaneAccRel`
  with bound `γ_max + L_i T (b − 1)` for `L_i` folds into slot `i`, and every fresh opening is
  valid.

A refresh is not a node of this tree. Its fold and extractor are not proved (DR-038, item 1).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

universe u v

/-- A deterministic prover over a chain of `k` slots with `Ls i` folds into slot `i`. A `fold` node
names its slot `j` and carries the fresh commitment `cm_1`, its public values `x`, the front end's
prover `fe` and DR-001's messages `F` and `G`, and its children are the continuations at each tuple
`((π, σ), δ, α_f, c)`. A `leaf` is every slot's final witness. -/
inductive SlotTree (q : ℕ) (R : Type u) (E : Type v) [CommRing R] [CommRing E]
    (k κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t : ℕ) : (Fin k → ℕ) → Type (max u v)
  | leaf (w : Fin k → Fin m → R) : SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t 0
  | fold {Ls : Fin k → ℕ} (j : Fin k) (cm1 : Fin κ → R) (x : (Fin ℓz → Bool) → ZMod q)
      (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν)
      (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
      (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
      (next : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t Ls) :
      SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t (Function.update Ls j (Ls j + 1))

/-- What a chain of `k` slots fixes: `LaneChain`'s fields with a CCS for each slot, every one of
`F'`'s shape. -/
structure SlotChain (q : ℕ) (R : Type u) (E : Type v) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] [Fact q.Prime] (k D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ : ℕ) where
  cr : CoeffRep q R D
  ctw : CtTwist E D
  idx : (Fin ℓ₀ → Bool) ≃ Fin M
  bE : Module.Basis (Fin ν) (ZMod q) E
  rt : RingTwist cr
  pos : (Fin ℓ₁ → Bool) ≃ Fin m
  lay : Layout q ℓz m D
  bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)
  N : NormModel R
  A : Matrix (Fin κ) (Fin m) R
  cs : Fin k → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s
  P : Finset (Fin ℓz → Bool)
  b : ℕ
  S : Finset E
  grid : Finset R
  γmax : ℕ

section Slots

variable {q : ℕ} [Fact q.Prime] {R : Type u} {E : Type v} [CommRing R] [Algebra (ZMod q) R]
  [Field E] [Algebra (ZMod q) E] {k D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t : ℕ}

/-- Slot `j`'s run: the chain's fields with slot `j`'s CCS. -/
def SlotChain.slot (C : SlotChain q R E k D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ) (j : Fin k) :
    LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ :=
  ⟨C.cr, C.ctw, C.idx, C.bE, C.rt, C.pos, C.lay, C.bits, C.N, C.A, C.cs j, C.P, C.b, C.S, C.grid,
    C.γmax⟩

/-- The instances a child of a node of slot `j` receives at `y`: slot `j`'s is `laneNext`'s, and
every other slot's is unchanged. -/
noncomputable def slotNext (C : SlotChain q R E k D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (insts : Fin k → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (j : Fin k) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Fin k → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t :=
  Function.update insts j (laneNext (C.slot j) (insts j) cm1 fe F G y)

/-- The first tuple of a rewinding choice, `((π, σ), δ, α_f, c)`. -/
def StackPick.first (p : StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ :=
  (p.τ, p.δ, p.α, p.c)

/-- The extractor, from a strategy giving the rewinding choice at each node as a function of the
tuples sent before it (latest first). At a node of slot `j` it returns slot `j`'s
`w̄_0 = W(c) − c (c − c')⁻¹(W(c) − W(c'))` for the slot-`j` witnesses `W` it returns for the
children, and every other slot's witness of the child at the choice's first tuple. -/
noncomputable def slotExt (C : SlotChain q R E k D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    {Ls : Fin k → ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      (Fin k → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
      SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t Ls → Fin k → Fin m → R
  | _, _, _, .leaf w => w
  | _, h, insts, .fold j cm1 _ fe F G next =>
      Function.update
        (slotExt C st ((st h).first :: h) (slotNext C insts j cm1 fe F G (st h).first)
          (next (st h).first))
        j
        (bindExtract (stackNodeProver fe F G fun y =>
            slotExt C st (y :: h) (slotNext C insts j cm1 fe F G y) (next y) j)
          (st h).τ (st h).δ (st h).α (st h).c (st h).c' 0)

namespace SlotChain

variable (C : SlotChain q R E k D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)

/-- Every challenge of `y = ((π, σ), δ, α_f, c)` lies in its grid, as in `LaneChain.Leaf`. -/
def Leaf (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  y.1.1 ∈ mergedPaths C.S ℓ₀ (ℓ₀ + ℓ₁) ×ˢ Fintype.piFinset (fun _ : Fin ℓ₂ => C.S) ∧
    y.1.2 ∈ C.grid ∧ y.2.1 ∈ C.grid ∧ y.2.2.1 ∈ C.grid ∧ y.2.2.2 ∈ C.grid

/-- The verifier accepts the tree on every branch of the grids: at each node of slot `j` the front
end accepts the path against slot `j`'s CCS and accumulator and `G` passes DR-001's checks at
degree `1`, and at the leaf every slot's witness is in `LaneAccRel` with bound `γ_max`. -/
def Accepts : {Ls : Fin k → ℕ} → (Fin k → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
    SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t Ls → Prop
  | _, insts, .leaf w => ∀ i,
      LaneAccRel C.bE C.rt C.pos C.lay C.N C.A ((C.cs i).priv C.P) C.γmax (insts i) (w i)
  | _, insts, .fold j cm1 x fe F G next => ∀ y, C.Leaf y →
      fe.LaneAccepts C.cr C.ctw C.idx C.bE C.rt C.bits C.b (C.cs j) C.P x (insts j) y.1.1 ∧
        hfoldChecks 1 (G y.1 y.2.1 y.2.2.1) ∧ Accepts (slotNext C insts j cm1 fe F G y) (next y)

/-- Every collision of the tree is `0`: at each node of slot `j`, `bindCollision` of the node's
prover on slot `j`'s witnesses at every leaf of the grids. -/
def AllZero (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    {Ls : Fin k → ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      (Fin k → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
      SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t Ls → Prop
  | _, _, _, .leaf _ => True
  | _, h, insts, .fold j cm1 _ fe F G next => ∀ y, C.Leaf y →
      bindCollision (stackNodeProver fe F G fun y' =>
          slotExt C st (y' :: h) (slotNext C insts j cm1 fe F G y') (next y') j)
        (st h).τ (st h).δ (st h).α (st h).c (st h).c' y = 0 ∧
      AllZero st (y :: h) (slotNext C insts j cm1 fe F G y) (next y)

/-- At every node whose subtrees have only zero collisions, every collision of the node is `0` or
a solution of `MSIS_{β L}`, for a node of slot `j` with `L` folds into slot `j` below it. -/
def CollOK (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
    (β : ℕ → ℕ) : {Ls : Fin k → ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      (Fin k → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
      SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t Ls → Prop
  | _, _, _, .leaf _ => True
  | _, h, insts, .fold (Ls := Ls) j cm1 _ fe F G next =>
      ((∀ y, C.Leaf y → C.AllZero st (y :: h) (slotNext C insts j cm1 fe F G y) (next y)) →
        ∀ y, C.Leaf y →
          bindCollision (stackNodeProver fe F G fun y' =>
              slotExt C st (y' :: h) (slotNext C insts j cm1 fe F G y') (next y') j)
            (st h).τ (st h).δ (st h).α (st h).c (st h).c' y = 0 ∨
          IsMSISSolution C.N C.A (β (Ls j)) (bindCollision (stackNodeProver fe F G fun y' =>
              slotExt C st (y' :: h) (slotNext C insts j cm1 fe F G y') (next y') j)
            (st h).τ (st h).δ (st h).α (st h).c (st h).c' y)) ∧
      ∀ y, C.Leaf y → CollOK st β (y :: h) (slotNext C insts j cm1 fe F G y) (next y)

/-- The fresh opening `w̄_1` of every node of slot `j`, on every branch, is in `CCSFreshRelLane`
for slot `j`'s CCS with bound `b − 1` for the node's commitment and public values. -/
def FreshOK (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    {Ls : Fin k → ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      (Fin k → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
      SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t Ls → Prop
  | _, _, _, .leaf _ => True
  | _, h, insts, .fold j cm1 x fe F G next =>
      CCSFreshRelLane C.cr C.N C.A C.lay (C.cs j) C.P x (C.b - 1) cm1
        (bindExtract (stackNodeProver fe F G fun y =>
            slotExt C st (y :: h) (slotNext C insts j cm1 fe F G y) (next y) j)
          (st h).τ (st h).δ (st h).α (st h).c (st h).c' 1) ∧
      ∀ y, C.Leaf y → FreshOK st (y :: h) (slotNext C insts j cm1 fe F G y) (next y)

/-- A strategy is valid: every choice lies in the grids, with `c ≠ c'`. -/
def ValidStrategy
    (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  ∀ h, (st h).τ.1 ∈ mergedPaths C.S ℓ₀ (ℓ₀ + ℓ₁) ×ˢ Fintype.piFinset (fun _ : Fin ℓ₂ => C.S) ∧
    (st h).τ.2 ∈ C.grid ∧ (st h).δ ∈ C.grid ∧ (st h).α ∈ C.grid ∧ (st h).c ∈ C.grid ∧
    (st h).c' ∈ C.grid ∧ (st h).c ≠ (st h).c'

theorem lt_update_succ {Ls : Fin k → ℕ} {i j : Fin k} {n : ℕ} (hn : n < Ls i) :
    n < Function.update Ls j (Ls j + 1) i := by
  by_cases hij : i = j
  · subst hij
    rw [Function.update_self]
    omega
  · rw [Function.update_of_ne hij]
    exact hn

/-- A larger bound function keeps `CollOK`, at the nodes of a tree with `Ls i` folds into slot
`i`. -/
theorem CollOK.mono
    {st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂}
    {β β' : ℕ → ℕ} :
    ∀ {Ls : Fin k → ℕ} (tr : SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t Ls) (h) (insts),
      (∀ i, ∀ n < Ls i, β n ≤ β' n) → C.CollOK st β h insts tr → C.CollOK st β' h insts tr := by
  intro Ls tr
  induction tr with
  | leaf w => exact fun _ _ _ _ => trivial
  | fold j cm1 x fe F G next ih =>
    rename_i Ls
    intro h insts hβ hok
    simp only [CollOK] at hok ⊢
    refine ⟨fun hz y hy => (hok.1 hz y hy).imp_right fun hs =>
      ⟨hs.1, hs.2.1, hs.2.2.trans (hβ j (Ls j) (by rw [Function.update_self]; omega))⟩,
      fun y hy => ih y (y :: h) _ (fun i n hn => hβ i n (lt_update_succ hn)) (hok.2 y hy)⟩

/-- Extraction backwards over a chain of `k` slots on the lane cube, under `LaneChain.extract`'s
hypotheses with every slot's CCS of degree below `|S| − 1`. For every tree with `Ls i` folds into
slot `i` that the verifier accepts from the instances `insts`, by induction on the tree:

* `CollOK`: at every node whose subtrees have only zero collisions, every collision of the node is
  `0` or a solution of `MSIS_{6Tγ}`, with `γ = γ_max + L' T (b − 1)` the bound of the children's
  witnesses of the node's slot, for `L'` folds into that slot below the node;
* if every collision is `0`, every slot's extracted witness is in `LaneAccRel` for its CCS at its
  input's carried point and multipliers with bound `γ_max + L_i T (b − 1)`, and every fresh
  opening is valid (`FreshOK`). -/
theorem extract (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid)
    (hS3 : 3 ≤ #C.S) (hSd : ∀ j, max (2 * C.b) ((C.cs j).degree + 1) < #C.S)
    {st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂}
    (hst : C.ValidStrategy st) :
    ∀ {Ls : Fin k → ℕ} (tr : SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t Ls) (h)
      (insts : Fin k → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t), C.Accepts insts tr →
      C.CollOK st (fun j => 6 * Ch.T * (C.γmax + j * Ch.T * (C.b - 1))) h insts tr ∧
        (C.AllZero st h insts tr →
          (∀ i, LaneAccRel C.bE C.rt C.pos C.lay C.N C.A ((C.cs i).priv C.P)
              (C.γmax + Ls i * Ch.T * (C.b - 1)) (insts i) (slotExt C st h insts tr i)) ∧
            C.FreshOK st h insts tr) := by
  intro Ls tr
  induction tr with
  | leaf w =>
    intro h insts hA
    simp only [Accepts] at hA
    simp only [CollOK, AllZero, FreshOK, slotExt, Pi.zero_apply, zero_mul, add_zero]
    exact ⟨trivial, fun _ => ⟨hA, trivial⟩⟩
  | fold j cm1 x fe F G next ih =>
    rename_i Ls
    intro h insts hA
    simp only [Accepts] at hA
    have hch := fun y (hy : C.Leaf y) =>
      ih y (y :: h) (slotNext C insts j cm1 fe F G y) (hA y hy).2.2
    obtain ⟨hτ, hσ₀, hδ, hα₀, hc, hc', hne⟩ := hst h
    have hy₀ : C.Leaf (st h).first := ⟨hτ, hσ₀, hδ, hα₀, hc⟩
    have key := fun (hz : ∀ y, C.Leaf y →
        C.AllZero st (y :: h) (slotNext C insts j cm1 fe F G y) (next y)) =>
      (C.slot j).extract_fold hN hb hDM hn Ch hgrid hσ hα hS3 (hSd j)
        (W := fun y => slotExt C st (y :: h) (slotNext C insts j cm1 fe F G y) (next y) j)
        (fun y hy => ⟨(hA y hy).1, (hA y hy).2.1⟩)
        (fun y hy => by
          have hrel := ((hch y hy).2 (hz y hy)).1 j
          simp only [slotNext, Function.update_self] at hrel
          exact hrel)
        (show C.Leaf ((st h).τ, (st h).δ, (st h).α, (st h).c) from hy₀)
        (show C.Leaf ((st h).τ, (st h).δ, (st h).α, (st h).c') from ⟨hτ, hσ₀, hδ, hα₀, hc'⟩) hne
    simp only [CollOK, AllZero, FreshOK, slotExt]
    refine ⟨⟨fun hz y hy => (key hz).1 y hy, fun y hy => (hch y hy).1⟩, fun hzero => ?_⟩
    have hz := fun y hy => (hzero y hy).2
    obtain ⟨hfr, hacc⟩ := (key hz).2 fun y hy => (hzero y hy).1
    refine ⟨fun i => ?_, hfr, fun y hy => ((hch y hy).2 (hz y hy)).2⟩
    by_cases hij : i = j
    · subst hij
      simp only [Function.update_self]
      exact hacc.mono (le_of_eq (by simp only [SlotChain.slot]; ring))
    · have hrel := ((hch _ hy₀).2 (hz _ hy₀)).1 i
      simp only [slotNext, Function.update_of_ne hij] at hrel ⊢
      exact hrel

end SlotChain

end Slots

end ProtogaLattice.Protocols
