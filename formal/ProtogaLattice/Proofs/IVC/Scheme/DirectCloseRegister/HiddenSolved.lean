import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenMerged
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.PointGroups
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolved

/-!
# The register with committed points whose message leaves out two values of each kind

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13. In
`hiddenSplit` a kind's lanes of leaf tables are read by the ends of its two sums alone, and by
no row of the batch. The bundled sum ends in the product of the two leaf values of `τ` with
the CCS's combination, and the evaluation claim in the product of the two leaf values of `α`
with the word's value less `µ`'s. So the last check is affine in the two coordinates of the
first leaf value of `τ` and of the word's value less `µ`'s, at any other values, and
`hiddenSolved` is the register whose message leaves them out (`DirectCloseCoin.Solved`): the
main sum-check binds their combination with the last check's coefficients as one form of the
table.

* `tauLane`, `leafFree`, `leafFree_plain`, `leafFree_word`, `leafFree_tau`, `leafFree_last`:
  **the values left out.**
* `SolvedNamed`, `solvedNamed`, `solvedNamed_of`: the message and its values.
* `sum_lane`, `hiddenEnd_affine`, `hiddenFull_terminal_affine`: **each sum's end and the
  batch's terminal value are affine in the values left out.**
* `hiddenSolved`, `hiddenSolved_lossless`: **the register**, and its encodings lose nothing.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation
open ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

section Free

/-- **The lanes that name the leaf tables of a kind's `τ`**: the first of each kind's three
lanes that name the tables of its sums. -/
def tauLane : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Bool :=
  Fin.append (fun _ => false)
    (Fin.append (fun _ : Fin 2 => false) (Fin.append ![true, false, false] ![true, false, false]))

theorem tauLane_inner (c : Fin (8 + (3 + 2))) : tauLane (Fin.castAdd (2 + (3 + 3)) c) = false :=
  Fin.append_left _ _ c

theorem tauLane_tie (t : Fin 2) :
    tauLane (Fin.natAdd (8 + (3 + 2)) (Fin.castAdd (3 + 3) t)) = false := by
  unfold tauLane
  rw [Fin.append_right, Fin.append_left]

theorem tauLane_leaf (kind : CircuitKind) (t : Fin 3) :
    tauLane (leafLane kind t) = decide (t = 0) := by
  unfold tauLane leafLane
  rw [Fin.append_right, Fin.append_right]
  cases kind
  · simp only [leafIndex, Fin.append_left]
    fin_cases t <;> rfl
  · simp only [leafIndex, Fin.append_right]
    fin_cases t <;> rfl

/-- **The values that the message leaves out**: the first two values of each lane of the leaf
tables of `τ`, and of each lane of a word and its `µ`. -/
def leafFree (c : Fin (8 + (3 + 2) + (2 + (3 + 3)))) (e : Fin 4) : Bool :=
  (muLane c || tauLane c) && Fin.addCases (m := 2) (n := 2) (motive := fun _ => Bool)
    (fun _ => true) (fun _ => false) e

theorem leafFree_plain {c : Fin (8 + (3 + 2) + (2 + (3 + 3)))} (plain : muLane c = false)
    (other : tauLane c = false) (e : Fin 4) : leafFree c e = false := by
  rw [leafFree, plain, other]
  rfl

theorem leafFree_word (kind : CircuitKind) (e : Fin 2) :
    leafFree (leafLane kind 2) (Fin.castAdd 2 e) = true := by
  rw [leafFree, muLane_leaf, Fin.addCases_left]
  rfl

theorem leafFree_tau (kind : CircuitKind) (e : Fin 2) :
    leafFree (leafLane kind 0) (Fin.castAdd 2 e) = true := by
  rw [leafFree, tauLane_leaf, Fin.addCases_left]
  simp

theorem leafFree_last (c : Fin (8 + (3 + 2) + (2 + (3 + 3)))) (e : Fin 2) :
    leafFree c (Fin.natAdd 2 e) = false := by
  rw [leafFree, Fin.addCases_right, Bool.and_false]

end Free

variable {r : ℕ} [Fact (NonSquare Q r)]

/-- **The named values that a message holds when it leaves out two values of each kind**:
those of `MergedNamed` with, for each hosted kind, the two coordinates of the second leaf value
of `τ` and the four values of the leaf tables of `α`. -/
abbrev SolvedNamed (r a : ℕ) : Type :=
  AccNamed r a × ((Fin 3 → Fq2 Q r) × (Fin a → Fin 2 → Fq2 Q r)) ×
    ((Fin 2 → Fin 4 → Fq2 Q r) × (Fin a → Fin 2 → Fq2 Q r) × (Fin a → Fin 4 → Fq2 Q r))

/-- **The values of a message**, lane by lane, with zero at the values left out. -/
def solvedNamed {a : ℕ} (msg : SolvedNamed r a) :
    Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → Fq2 Q r :=
  mergedNamed (msg.1, msg.2.1, (msg.2.2.1,
    (fun k => ![Fin.append (fun _ : Fin 2 => 0) (msg.2.2.2.1 k), msg.2.2.2.2 k]),
    fun _ _ => 0))

omit [Fact (NonSquare Q r)] in
/-- **The message holds the values of a message of `MergedNamed`** outside the values left
out. -/
theorem solvedNamed_of {a : ℕ} (msg : MergedNamed r a)
    (c : Fin (8 + (3 + 2) + (2 + (3 + 3)))) (e : Fin 4) (out : leafFree c e = false) :
    solvedNamed (msg.1, msg.2.1, (msg.2.2.1,
      (fun k e => msg.2.2.2.1 k 0 (Fin.natAdd 2 e)), fun k => msg.2.2.2.1 k 1)) c e =
      mergedNamed msg c e := by
  have leaves : ∀ (kind : CircuitKind) (t : Fin 3) (e : Fin (2 + 2)),
      leafFree (leafLane kind t) e = false →
      solvedNamed (r := r) (msg.1, msg.2.1, (msg.2.2.1,
        (fun k e => msg.2.2.2.1 k 0 (Fin.natAdd 2 e)), fun k => msg.2.2.2.1 k 1))
          (leafLane kind t) e =
        mergedNamed msg (leafLane kind t) e := by
    intro kind t e out
    unfold solvedNamed mergedNamed
    simp only [sharedNamed_leaf]
    rcases (by decide : ∀ t : Fin 3, t = 0 ∨ t = 1 ∨ t = 2) t with rfl | rfl | rfl
    · induction e using Fin.addCases with
      | left e =>
        rw [leafFree_tau] at out
        exact Bool.noConfusion out
      | right e =>
        unfold leafNamed mergedShared
        split_ifs
        · exact Fin.append_right (m := 2) (n := 2) (fun _ => (0 : Fq2 Q r))
            (fun e => msg.2.2.2.1 _ 0 (Fin.natAdd 2 e)) e
        · rfl
    · unfold leafNamed mergedShared
      split_ifs <;> rfl
    · induction e using Fin.addCases with
      | left e =>
        rw [leafFree_word] at out
        exact Bool.noConfusion out
      | right e =>
        unfold leafNamed mergedShared
        split_ifs
        · exact (Fin.append_right (m := 2) (n := 2) (fun _ => (0 : Fq2 Q r)) (fun _ => 0) e).trans
            (Fin.append_right (m := 2) (n := 2) (msg.2.2.2.2 _) (fun _ => 0) e).symm
        · rfl
  induction c using Fin.addCases with
  | left c =>
    unfold solvedNamed mergedNamed sharedNamed hiddenNamed
    simp only [Fin.append_left]
    rfl
  | right t =>
    induction t using Fin.addCases with
    | left t =>
      unfold solvedNamed mergedNamed sharedNamed hiddenNamed
      simp only [Fin.append_left, Fin.append_right]
      rfl
    | right u =>
      induction u using Fin.addCases with
      | left t => exact leaves .light t e out
      | right t => exact leaves .refresh t e out

/-- **A combination of the values left out with coefficients on one lane** is the combination
of that lane's first two values. -/
theorem sum_lane {M : Type} [AddCommGroup M] [Module (Fq2 Q r) M]
    (lane : Fin (8 + (3 + 2) + (2 + (3 + 3))))
    (inside : ∀ e : Fin 2, leafFree lane (Fin.castAdd 2 e) = true)
    (v : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → Fq2 Q r) (m : Fin 2 → M) :
    (∑ p : Fin (8 + (3 + 2) + (2 + (3 + 3))) × Fin 4,
      if leafFree p.1 p.2 then v p.1 p.2 • (if p.1 = lane then
        Fin.addCases (m := 2) (n := 2) (motive := fun _ => M) m (fun _ => 0) p.2 else 0)
      else 0) = ∑ e : Fin 2, v lane (Fin.castAdd 2 e) • m e := by
  rw [Fintype.sum_prod_type, Finset.sum_eq_single lane]
  · refine (Fin.sum_univ_add (a := 2) (b := 2) _).trans ?_
    simp only [inside, leafFree_last, ite_true, Fin.addCases_left, Bool.false_eq_true,
      ite_false, Finset.sum_const_zero, add_zero]
  · intro c _ other
    refine Finset.sum_eq_zero fun e _ => ?_
    simp only [other, ite_false, smul_zero, ite_self]
  · exact fun out => absurd (Finset.mem_univ _) out

variable {M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (cap pq : ℕ) (Ds : CircuitKind → SpotDecider (ZMod Q) 4)
  (hq : ∀ kind, (Ds kind).queries = pq)
  (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐄" => Fq2 Q r
local notation "𝐇" => hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2
local notation "𝐔" => fullWeights G Ms lays words Z S hold cap pq Ds hq hT hT2
local notation "𝐏" => hiddenTies G Ms lays words Z S hold cap pq Ds hq hT hT2
local notation "𝐊" => hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2

/-- **The batch's terminal value is affine in the values left out**: it reads none of them. -/
theorem hiddenFull_terminal_affine [CloseMode Z.acc] (a fbase pbase base index lo hi tbase : ℕ)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (o : BatchedFreshOut 𝐄 (𝐇 a fbase pbase base index lo hi tbase V).n) :
    AffineIn (fun v => terminal (𝐇 a fbase pbase base index lo hi tbase V) o v) leafFree :=
  AffineIn.of_blind fun v u same =>
    Extension.ties_terminal_leaves _ Fq2.root (3 + 3)
      (tieRoot (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)) (3 + 1) o v u
      (fun c => funext fun e => same _ e (leafFree_plain (muLane_inner c) (tauLane_inner c) e))
      (fun t => funext fun e => same _ e (leafFree_plain (muLane_tie t) (tauLane_tie t) e))

variable {cap pq Ds hq} {hT hT2}

/-- **Each sum's end is affine in the values left out.** A bundled sum ends in the first leaf
value of `τ`, whose two coordinates are left out, times the second and the CCS's combination,
and an evaluation claim in the product of the two leaf values of `α` times the word's value
less `µ`'s, whose two coordinates are left out. -/
theorem hiddenEnd_affine (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (i : Fin (2 + 2))
    (at' : List 𝐄) :
    AffineIn (fun v => hiddenEnd G Ms lays words Z S hold Ds V i at' v) leafFree := by
  have spread : ∀ (R N : Fq4 Q r) (w b : Fin 2 → Fq4 Q r),
      (∑ e, w e * b e) * R * N = ∑ e, w e * (b e * R * N) := by
    intro R N w b
    rw [Finset.sum_mul, Finset.sum_mul]
    exact Finset.sum_congr rfl fun e _ => by ring
  have rearrange : ∀ (P N : Fq4 Q r) (w b : Fin 2 → Fq4 Q r),
      P * (∑ e, w e * b e - N) = P * -N + ∑ e, w e * (P * b e) := by
    intro P N w b
    rw [mul_sub, Finset.mul_sum, mul_neg, sub_eq_add_neg, add_comm]
    congr 1
    exact Finset.sum_congr rfl fun e _ => by ring
  unfold hiddenEnd
  induction i using Fin.addCases with
  | left k =>
    simp only [Fin.append_left]
    refine AffineIn.of_linear (fun u p => if p.1 = leafLane (kindAt k.val) 0 then
      Fin.addCases (m := 2) (n := 2) (motive := fun _ => Fq4 Q r)
        (fun e => (V.accs (kindAt k.val)).elim 0 fun _ =>
          (Fq4.towerBasis (q := Q) (r := r)) e *
          (∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (u (leafLane (kindAt k.val) 0) (Fin.natAdd 2 e)) *
            (Fq4.towerBasis (q := Q) (r := r)) e) *
          MvPolynomial.eval (fun o : Option (Fin 4) => o.elim
              (∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (u (towerLane (kindAt k.val)) (Fin.natAdd 2 e)) *
                (Fq4.towerBasis (q := Q) (r := r)) e)
              fun l => algebraMap 𝐄 (Fq4 Q r)
                  (rowExt ((𝐗).cs (kindAt k.val)) l (at'.take (ℓ₀ + ℓ₁))
                    ⟨0, Nat.two_pow_pos ℓz⟩) +
                ∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (u (matrixLane (kindAt k.val) e) l) *
                  (Fq4.towerBasis (q := Q) (r := r)) e)
            (((𝐗).cs (kindAt k.val)).cubedComb (K := Fq4 Q r) 3)) (fun _ => 0) p.2 else 0)
      fun v => ?_
    have first : ∀ e : Fin 2,
        DirectFresh.hold leafFree v (leafLane (kindAt k.val) 0) (Fin.castAdd 2 e) = 0 :=
      fun e => hold_in v (leafFree_tau _ e)
    have second : ∀ e : Fin 2,
        DirectFresh.hold leafFree v (leafLane (kindAt k.val) 0) (Fin.natAdd 2 e) =
          v (leafLane (kindAt k.val) 0) (Fin.natAdd 2 e) :=
      fun e => hold_out v (leafFree_last _ e)
    have tower : ∀ e : Fin 4, DirectFresh.hold leafFree v (towerLane (kindAt k.val)) e =
        v (towerLane (kindAt k.val)) e :=
      fun e => hold_out v (leafFree_plain (muLane_inner _) (tauLane_inner _) e)
    have matrix : ∀ (b : Fin 2) (e : Fin 4),
        DirectFresh.hold leafFree v (matrixLane (kindAt k.val) b) e =
          v (matrixLane (kindAt k.val) b) e :=
      fun b e => hold_out v (leafFree_plain (muLane_inner _) (tauLane_inner _) e)
    rw [sum_lane _ (leafFree_tau _)]
    unfold hiddenBundleEnd
    cases V.accs (kindAt k.val) with
    | none => simp only [Option.elim_none, smul_zero, Finset.sum_const_zero, add_zero]
    | some acc =>
      simp only [Option.elim_some, first, second, tower, matrix, map_zero, zero_mul,
        Finset.sum_const_zero, Algebra.smul_def, zero_add]
      exact spread _ _ _ _
  | right k =>
    simp only [Fin.append_right]
    refine AffineIn.of_linear (fun u p => if p.1 = leafLane (kindAt k.val) 2 then
      Fin.addCases (m := 2) (n := 2) (motive := fun _ => Fq4 Q r)
        (fun e => (V.accs (kindAt k.val)).elim 0 fun _ =>
          (∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (u (leafLane (kindAt k.val) 1) (Fin.castAdd 2 e)) *
            (Fq4.towerBasis (q := Q) (r := r)) e) *
          (∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (u (leafLane (kindAt k.val) 1) (Fin.natAdd 2 e)) *
            (Fq4.towerBasis (q := Q) (r := r)) e) *
          (Fq4.towerBasis (q := Q) (r := r)) e) (fun _ => 0) p.2 else 0) fun v => ?_
    have leaf : ∀ e : Fin 4, DirectFresh.hold leafFree v (leafLane (kindAt k.val) 1) e =
        v (leafLane (kindAt k.val) 1) e :=
      fun e => hold_out v (leafFree_plain ((muLane_leaf _ 1).trans (by decide))
        ((tauLane_leaf _ 1).trans (by decide)) e)
    have word : ∀ e : Fin 2,
        DirectFresh.hold leafFree v (leafLane (kindAt k.val) 2) (Fin.castAdd 2 e) = 0 :=
      fun e => hold_in v (leafFree_word _ e)
    have mu : ∀ e : Fin 2,
        DirectFresh.hold leafFree v (leafLane (kindAt k.val) 2) (Fin.natAdd 2 e) =
          v (leafLane (kindAt k.val) 2) (Fin.natAdd 2 e) :=
      fun e => hold_out v (leafFree_last _ e)
    rw [sum_lane _ (leafFree_word _)]
    unfold hiddenEvalEnd
    cases V.accs (kindAt k.val) with
    | none => simp only [Option.elim_none, smul_zero, Finset.sum_const_zero, add_zero]
    | some acc =>
      simp only [Option.elim_some, leaf, word, mu, map_zero, zero_mul, Finset.sum_const_zero,
        Algebra.smul_def, zero_sub]
      exact rearrange _ _ _ _

/-- **The register with committed points whose message leaves out two values of each kind**:
`hiddenSplit` with the message `SolvedNamed` and the two committed tables `pointGroups`. The
main sum-check takes the combination of the values left out at the first of them. -/
noncomputable def hiddenSolved [mode : CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (few : a ≤ 2) :
    (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long
      g evaluates two).Solved where
  split := hiddenSplit G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube few
  groups := pointGroups G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates two
  free := leafFree
  pivot := (leafLane .light 2, Fin.castAdd 2 0)
  inside := leafFree_word .light 0
  Sent := SolvedNamed r a
  sent_nonempty := ⟨0⟩
  sent _ msg := solvedNamed msg
  affine V ζ α γ β ρ claim mix :=
    ((hiddenFull_terminal_affine G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
      index lo hi tbase V.hide (α, γ, β, ρ, claim)).add
      (DirectCloseCoin.Sided.finish_affine (hiddenMerged G Ms lays words Z S hold (Ds := Ds)
        (hq := hq) sizes hidden trees hX hc hν hQ hleaves hS long g evaluates two short cube ycube
        few) V ζ ρ
        (fun i => hiddenEnd_affine G Ms lays words Z S hold V.hide i ρ) mix)).affineOn
  names := (hiddenMerged_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden
    trees hX hc hν hQ hleaves hS long g evaluates two short cube ycube few).names

/-- **The register's encodings lose nothing.** -/
theorem hiddenSolved_lossless [mode : CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (few : a ≤ 2) :
    (hiddenSolved G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube few).Lossless := by
  refine ⟨hiddenSplit_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees
    hX hc hν hQ hleaves hS long g evaluates two short cube ycube few,
    fun pl f point m batch' at' => ?_⟩
  obtain ⟨msg, holds⟩ := (hiddenMerged_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq)
    sizes hidden trees hX hc hν hQ hleaves hS long g evaluates two short cube ycube few).names
    pl f point m batch' at'
  exact ⟨(msg.1, msg.2.1, (msg.2.2.1,
    (fun k e => msg.2.2.2.1 k 0 (Fin.natAdd 2 e)), fun k => msg.2.2.2.1 k 1)), fun c e out =>
    (solvedNamed_of msg c e out).trans (congrFun (congrFun holds c) e)⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep
