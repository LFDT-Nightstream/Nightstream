import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenMerged
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolved

/-!
# The register with committed points whose message leaves out each word's value less its `µ`

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13. In
`hiddenSplit` the two coordinates of each word's value less its `µ`'s are read by the
evaluation claim's end alone, as one factor of a product with two named leaf values, and by no
row of the batch. So the last check is affine in them, and `hiddenSolved` is the register
whose message leaves them out (`DirectCloseCoin.Solved`): the main sum-check binds their
combination with the last check's coefficients as one form of the table.

* `muFree`, `muFree_plain`, `muFree_word`, `muFree_mu`: **the values left out.**
* `SolvedNamed`, `solvedNamed`, `solvedNamed_of`: the message and its values.
* `sum_word`, `hiddenEnd_affine`, `hiddenFull_terminal_affine`: **each sum's end and the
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

/-- **The values that the message leaves out**: the first two values of each lane of a word
and its `µ`. -/
def muFree (c : Fin (8 + (3 + 2) + (2 + (3 + 3)))) (e : Fin 4) : Bool :=
  muLane c && Fin.addCases (m := 2) (n := 2) (motive := fun _ => Bool) (fun _ => true)
    (fun _ => false) e

theorem muFree_plain {c : Fin (8 + (3 + 2) + (2 + (3 + 3)))} (plain : muLane c = false)
    (e : Fin 4) : muFree c e = false := by
  rw [muFree, plain, Bool.false_and]

theorem muFree_word (kind : CircuitKind) (e : Fin 2) :
    muFree (leafLane kind 2) (Fin.castAdd 2 e) = true := by
  rw [muFree, muLane_leaf, Fin.addCases_left]
  rfl

theorem muFree_mu (c : Fin (8 + (3 + 2) + (2 + (3 + 3)))) (e : Fin 2) :
    muFree c (Fin.natAdd 2 e) = false := by
  rw [muFree, Fin.addCases_right, Bool.and_false]

end Free

variable {r : ℕ} [Fact (NonSquare Q r)]

/-- **The named values that a message holds when it leaves out each word's value less its
`µ`**: those of `MergedNamed` without them. -/
abbrev SolvedNamed (r a : ℕ) : Type :=
  AccNamed r a × ((Fin 3 → Fq2 Q r) × (Fin a → Fin 2 → Fq2 Q r)) ×
    ((Fin 2 → Fin 4 → Fq2 Q r) × (Fin a → Fin 2 → Fin 4 → Fq2 Q r))

/-- **The values of a message**, lane by lane, with zero at the values left out. -/
def solvedNamed {a : ℕ} (msg : SolvedNamed r a) :
    Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → Fq2 Q r :=
  mergedNamed (msg.1, msg.2.1, (msg.2.2.1, msg.2.2.2, fun _ _ => 0))

omit [Fact (NonSquare Q r)] in
/-- **The message holds the values of a message of `MergedNamed`** outside the values left
out. -/
theorem solvedNamed_of {a : ℕ} (msg : MergedNamed r a)
    (c : Fin (8 + (3 + 2) + (2 + (3 + 3)))) (e : Fin 4) (out : muFree c e = false) :
    solvedNamed (msg.1, msg.2.1, (msg.2.2.1, msg.2.2.2.1)) c e = mergedNamed msg c e := by
  have leaves : ∀ (kind : CircuitKind) (t : Fin 3) (e : Fin (2 + 2)),
      muFree (leafLane kind t) e = false →
      solvedNamed (r := r) (msg.1, msg.2.1, (msg.2.2.1, msg.2.2.2.1)) (leafLane kind t) e =
        mergedNamed msg (leafLane kind t) e := by
    intro kind t e out
    unfold solvedNamed mergedNamed
    simp only [sharedNamed_leaf]
    rcases (by decide : ∀ t : Fin 3, t = 0 ∨ t = 1 ∨ t = 2) t with rfl | rfl | rfl
    · unfold leafNamed mergedShared
      split_ifs <;> rfl
    · unfold leafNamed mergedShared
      split_ifs <;> rfl
    · induction e using Fin.addCases with
      | left e =>
        rw [muFree_word] at out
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

/-- **A combination of the values left out with coefficients on one kind's lane** is the
combination of that kind's two values. -/
theorem sum_word {M : Type} [AddCommGroup M] [Module (Fq2 Q r) M] (kind : CircuitKind)
    (v : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → Fq2 Q r) (m : Fin 2 → M) :
    (∑ p : Fin (8 + (3 + 2) + (2 + (3 + 3))) × Fin 4,
      if muFree p.1 p.2 then v p.1 p.2 • (if p.1 = leafLane kind 2 then
        Fin.addCases (m := 2) (n := 2) (motive := fun _ => M) m (fun _ => 0) p.2 else 0)
      else 0) = ∑ e : Fin 2, v (leafLane kind 2) (Fin.castAdd 2 e) • m e := by
  rw [Fintype.sum_prod_type, Finset.sum_eq_single (leafLane kind 2)]
  · refine (Fin.sum_univ_add (a := 2) (b := 2) _).trans ?_
    simp only [muFree_word, muFree_mu, ite_true, Fin.addCases_left, Bool.false_eq_true,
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
    AffineIn (fun v => terminal (𝐇 a fbase pbase base index lo hi tbase V) o v) muFree :=
  AffineIn.of_blind fun v u same =>
    Extension.ties_terminal_leaves _ Fq2.root (3 + 3)
      (tieRoot (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)) (3 + 1) o v u
      (fun c => funext fun e => same _ e (muFree_plain (muLane_inner c) e))
      (fun t => funext fun e => same _ e (muFree_plain (muLane_tie t) e))

variable {cap pq Ds hq} {hT hT2}

/-- **Each sum's end is affine in the values left out.** A bundled sum reads none of them, and
an evaluation claim ends in the product of two leaf values times the word's value less `µ`'s,
whose two coordinates they are. -/
theorem hiddenEnd_affine (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (i : Fin (2 + 2))
    (at' : List 𝐄) :
    AffineIn (fun v => hiddenEnd G Ms lays words Z S hold Ds V i at' v) muFree := by
  unfold hiddenEnd
  induction i using Fin.addCases with
  | left k =>
    simp only [Fin.append_left]
    refine AffineIn.of_blind fun v u same => ?_
    have leaf : ∀ (kind : CircuitKind) (e : Fin 4),
        v (leafLane kind 0) e = u (leafLane kind 0) e :=
      fun kind e => same _ e (muFree_plain ((muLane_leaf kind 0).trans (by decide)) e)
    have tower : ∀ (kind : CircuitKind) (e : Fin 4), v (towerLane kind) e = u (towerLane kind) e :=
      fun kind e => same _ e (muFree_plain (muLane_inner _) e)
    have matrix : ∀ (kind : CircuitKind) (b : Fin 2) (e : Fin 4),
        v (matrixLane kind b) e = u (matrixLane kind b) e :=
      fun kind b e => same _ e (muFree_plain (muLane_inner _) e)
    unfold hiddenBundleEnd
    simp only [leaf, tower, matrix]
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
    have leaf : ∀ e : Fin 4, DirectFresh.hold muFree v (leafLane (kindAt k.val) 1) e =
        v (leafLane (kindAt k.val) 1) e :=
      fun e => hold_out v (muFree_plain ((muLane_leaf _ 1).trans (by decide)) e)
    have word : ∀ e : Fin 2,
        DirectFresh.hold muFree v (leafLane (kindAt k.val) 2) (Fin.castAdd 2 e) = 0 :=
      fun e => hold_in v (muFree_word _ e)
    have mu : ∀ e : Fin 2, DirectFresh.hold muFree v (leafLane (kindAt k.val) 2) (Fin.natAdd 2 e) =
        v (leafLane (kindAt k.val) 2) (Fin.natAdd 2 e) :=
      fun e => hold_out v (muFree_mu _ e)
    have rearrange : ∀ (P N : Fq4 Q r) (w b : Fin 2 → Fq4 Q r),
        P * (∑ e, w e * b e - N) = P * -N + ∑ e, w e * (P * b e) := by
      intro P N w b
      rw [mul_sub, Finset.mul_sum, mul_neg, sub_eq_add_neg, add_comm]
      congr 1
      exact Finset.sum_congr rfl fun e _ => by ring
    rw [sum_word]
    unfold hiddenEvalEnd
    cases V.accs (kindAt k.val) with
    | none => simp only [Option.elim_none, smul_zero, Finset.sum_const_zero, add_zero]
    | some acc =>
      simp only [Option.elim_some, leaf, word, mu, map_zero, zero_mul, Finset.sum_const_zero,
        Algebra.smul_def, zero_sub]
      exact rearrange _ _ _ _

/-- **The register with committed points whose message leaves out each word's value less its
`µ`**: `hiddenSplit` with the message `SolvedNamed`. The main sum-check takes the combination
of the values left out at the first of them. -/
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
  free := muFree
  pivot := (leafLane .light 2, Fin.castAdd 2 0)
  inside := muFree_word .light 0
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
  exact ⟨(msg.1, msg.2.1, (msg.2.2.1, msg.2.2.2.1)), fun c e out =>
    (solvedNamed_of msg c e out).trans (congrFun (congrFun holds c) e)⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep
