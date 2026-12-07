import ProtogaLattice.Proofs.Folding.V1.Chain
import ProtogaLattice.Foundations.Norms.BasisDigits

/-!
# Schedules with DR-004's repaired boot

Decision record: `paper/decisions/DR-004-boot-composition.md`, items 1–5; DR-002's schedules
(`Spec.Folding.V1.Schedule`). Paper: Section 1.2 (lines 106–107), Figure 3 (lines 640–715) and
Theorem 3 (line 719) of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

The repaired boot runs PGL-Boot as before and then:

1. splits each digit `w_j` into `s` sub-digits `w_{j,i}` of base `B_s` and norm at most `B_d`
   (the prover's map `sDigits`), and sends their commitments `t_{j,i} = A w_{j,i}`, digit by
   digit (`subDigitList`); the verifier checks that there are `(k + 1)s` of them and that
   `∑_{i<s} B_s^i t_{j,i} = t_j` (`recombine`);
2. right after the boot, folds each sub-digit's range claim into the accumulator: the range proof
   `V_d` runs on `t_{j,i}` along a path `ρ`, and DR-001's fold with `k = 1` folds the fresh instance
   `(t_{j,i}, x_RP(ρ))` with witness `w_{j,i}`.

The model extends P3's (`Scheme`, `AccState`, `Step`): `RScheme` adds `s`, `B_s`, `B_d`, the
sub-digit map and `V_d` with its honest prover; `RState` adds the sub-digits still to fold; `RStep`
has P3's fold and boot and the sub-digit fold `dfold`. `RScheme.step`, `RScheme.checks`,
`RScheme.run` and `RScheme.Accepts` are P3's, with the boot's sub-digit commitments and
recombination check and the sub-digit folds added. `RFoldsWithin` is the shape of a repaired
schedule: after each boot come its `(k + 1)s` sub-digit folds, and no more than `L` folds run in a
row. `repair` turns a P3 schedule and the challenges of the sub-digit folds into one.

DR-004's norm budget is `RepairBudget`: `(2Tk + 1)(b − 1) + (k + 1)s T B_d + L T B ≤ γ_max` and
`γ_max + 1 ≤ b^{k+1}`. A boot outputs bound `(2Tk + 1)(b − 1)`, each sub-digit fold adds `T B_d`,
and each fold `T B`. `RScheme.run_complete` proves, by induction on the schedule, that every
accumulator of the run lies in the homogenized relation with slack `1` and its tracked bound, that
bound is at most `γ_max`, every pending sub-digit opens its commitment with norm at most `B_d`,
and every check passes. Over a generic ring the digit maps are hypotheses
(`Scheme.DigitsCorrect`, `RScheme.SubDigitsCorrect`); over v1's ring they exist when
`γ_max + 1 ≤ b^{k+1}`, `0 < B_s ≤ 2B_d + 1` and `b − 1 ≤ B_d ∑_{i<s} B_s^i`
(`Foundations.Norms.BasisDigits`), and `RScheme.run_complete_nega` discharges them.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

universe u v

/-! ## Sub-digits -/

section SubDigits

variable {R : Type u} [CommRing R] {k : ℕ}

/-- The sub-digits `sd j i` as one list, digit by digit: entry `j s + i` is sub-digit `i` of digit
`j`, the order `recombine` reads. -/
def subDigitList {M : Type*} (s : ℕ) (sd : Fin (k + 1) → Fin s → M) : List M :=
  List.ofFn fun p : Fin ((k + 1) * s) => sd (finProdFinEquiv.symm p).1 (finProdFinEquiv.symm p).2

theorem length_subDigitList {M : Type*} (s : ℕ) (sd : Fin (k + 1) → Fin s → M) :
    (subDigitList s sd).length = (k + 1) * s :=
  List.length_ofFn

theorem getD_subDigitList {M : Type*} {s : ℕ} (sd : Fin (k + 1) → Fin s → M) (d : M)
    (j : Fin (k + 1)) (i : Fin s) : (subDigitList s sd).getD ((j : ℕ) * s + i) d = sd j i := by
  have hp : (j : ℕ) * s + i < (k + 1) * s := by
    calc (j : ℕ) * s + i < (j : ℕ) * s + s := Nat.add_lt_add_left i.isLt _
      _ = ((j : ℕ) + 1) * s := by ring
      _ ≤ (k + 1) * s := Nat.mul_le_mul_right _ j.isLt
  have he : (⟨(j : ℕ) * s + i, hp⟩ : Fin ((k + 1) * s)) = finProdFinEquiv (j, i) :=
    Fin.ext (by rw [finProdFinEquiv_apply_val]; ring)
  rw [subDigitList, List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left hp, Option.getD_some,
    he, Equiv.symm_apply_apply]

theorem mem_subDigitList {M : Type*} {s : ℕ} {sd : Fin (k + 1) → Fin s → M} {x : M}
    (h : x ∈ subDigitList s sd) : ∃ j i, sd j i = x := by
  obtain ⟨p, hp⟩ := List.mem_ofFn.mp h
  exact ⟨_, _, hp⟩

theorem map_subDigitList {M M' : Type*} {s : ℕ} (sd : Fin (k + 1) → Fin s → M) (g : M → M') :
    (subDigitList s sd).map g = subDigitList s fun j i => g (sd j i) :=
  List.map_ofFn

/-- `recombine` of the sub-digit list is `∑_{i<s} B_s^i sd_{j,i}`. -/
theorem recombine_subDigitList {M : Type*} [AddCommMonoid M] [Module R M] (Bs : ℕ) {s : ℕ}
    (sd : Fin (k + 1) → Fin s → M) (j : Fin (k + 1)) :
    recombine (R := R) Bs s (subDigitList s sd) j = ∑ i : Fin s, (Bs : R) ^ (i : ℕ) • sd j i := by
  simp only [recombine, getD_subDigitList]

/-- The honest recombination check: commitments `A w_{j,i}` to sub-digits with
`∑_{i<s} B_s^i w_{j,i} = w_j` recombine into `A w_j`. -/
theorem recombine_commit {κ m : ℕ} (A : Matrix (Fin κ) (Fin m) R) (Bs : ℕ) {s : ℕ}
    {ws : Fin (k + 1) → Fin m → R} {sd : Fin (k + 1) → Fin s → Fin m → R}
    (h : ∀ j, ∑ i : Fin s, (Bs : R) ^ (i : ℕ) • sd j i = ws j) (j : Fin (k + 1)) :
    recombine (R := R) Bs s (subDigitList s fun j i => A *ᵥ sd j i) j = A *ᵥ ws j := by
  rw [recombine_subDigitList, ← h j, mulVec_sum_smul]

variable {m : ℕ}

/-- `ws` are `s` sub-digits of `w` of base `B_s` with norm at most `B_d`. -/
def IsSubDigits {s : ℕ} (N : NormModel R) (Bs Bd : ℕ) (w : Fin m → R) (ws : Fin s → Fin m → R) :
    Prop :=
  ∑ i : Fin s, (Bs : R) ^ (i : ℕ) • ws i = w ∧ ∀ i, N.vecNorm (ws i) ≤ Bd

/-- A sub-digit map that finds sub-digits whenever they exist, by choice. -/
noncomputable def subDigitsOf {s : ℕ} (N : NormModel R) (Bs Bd : ℕ) (w : Fin m → R) :
    Fin s → Fin m → R := by
  classical
  exact if h : ∃ ws : Fin s → Fin m → R, IsSubDigits N Bs Bd w ws then h.choose else 0

theorem isSubDigits_subDigitsOf {s : ℕ} {N : NormModel R} {Bs Bd : ℕ} {w : Fin m → R}
    (h : ∃ ws : Fin s → Fin m → R, IsSubDigits N Bs Bd w ws) :
    IsSubDigits N Bs Bd w (subDigitsOf N Bs Bd w : Fin s → Fin m → R) := by
  unfold subDigitsOf
  split
  · rename_i h'
    exact h'.choose_spec
  · contradiction

end SubDigits

/-! ## The repaired schedule -/

/-- What DR-004 adds to a scheme: `s` sub-digits per digit, of base `B_s` and norm bound `B_d`,
the prover's sub-digit map, and the range proof `V_d` on each sub-digit with its honest prover. -/
structure RScheme (R : Type u) [CommRing R] (κ m mRP n k : ℕ) (Path Prover : Type v) (nD : ℕ)
    extends Scheme R κ m mRP n k where
  s : ℕ
  Bs : ℕ
  Bd : ℕ
  sDigits : (Fin m → R) → Fin s → Fin m → R
  Vd : RangeVerifier R κ m mRP nD Path Prover
  hd : (Fin κ → R) → (Fin m → R) → Prover

/-- An accumulator of a repaired run: P3's accumulator and the sub-digits still to fold, each a
commitment with the prover's opening. -/
structure RState (R : Type u) (κ m mRP t : ℕ) extends AccState R κ m mRP t where
  pend : List ((Fin κ → R) × (Fin m → R))

/-- One step of a repaired schedule: P3's fold and boot, or the next sub-digit fold, with the
range proof's path `ρ` and DR-001's challenges `δ, α, c`. -/
inductive RStep (R : Type u) (κ m mRP k : ℕ) (Path : Type v) : Type (max u v)
  | fold (fresh : FoldInst R κ mRP) (w : Fin m → R) (δ α c : R)
  | boot (y : Fin k → R)
  | dfold (ρ : Path) (δ α c : R)

/-- DR-004's norm budget for schedules that boot at least every `L` folds, with `k + 1` digits of
`s` sub-digits each: `(2Tk + 1)(b − 1) + (k + 1)s T B_d + L T B ≤ γ_max` and
`γ_max + 1 ≤ b^{k+1}`. -/
def RepairBudget (T B b k L s Bd γmax : ℕ) : Prop :=
  (2 * T * k + 1) * (b - 1) + (k + 1) * s * (T * Bd) + L * T * B ≤ γmax ∧ γmax + 1 ≤ b ^ (k + 1)

variable {R : Type u} [CommRing R] {κ m mRP n t k : ℕ} {Path Prover : Type v} {nD : ℕ}

/-- `RFoldsWithin L np j p l`: starting `j` folds after the last boot with `p` sub-digits pending,
the repaired schedule `l` folds the `np` sub-digits of each boot right after it, folds or boots only
when none is pending, and never runs more than `L` folds in a row. -/
def RFoldsWithin (L np : ℕ) : ℕ → ℕ → List (RStep R κ m mRP k Path) → Prop
  | _, _, [] => True
  | j, p, .fold .. :: l => p = 0 ∧ j + 1 ≤ L ∧ RFoldsWithin L np (j + 1) 0 l
  | _, p, .boot _ :: l => p = 0 ∧ RFoldsWithin L np 0 np l
  | j, p, .dfold .. :: l => 0 < p ∧ RFoldsWithin L np j (p - 1) l

/-- DR-004's run of a P3 schedule: each boot, the `i`-th, is followed by its `np` sub-digit folds,
the `j`-th at the path and challenges `dch i j`. -/
def repair (np : ℕ) (dch : ℕ → Fin np → Path × R × R × R) :
    ℕ → List (Step R κ m mRP k) → List (RStep R κ m mRP k Path)
  | _, [] => []
  | i, .fold fresh w δ α c :: l => .fold fresh w δ α c :: repair np dch i l
  | i, .boot y :: l => .boot y ::
      (List.ofFn fun j => RStep.dfold (dch i j).1 (dch i j).2.1 (dch i j).2.2.1 (dch i j).2.2.2) ++
        repair np dch (i + 1) l

omit [CommRing R] in
theorem rFoldsWithin_dfolds {L np j : ℕ} {l : List (RStep R κ m mRP k Path)}
    (hl : RFoldsWithin L np j 0 l) :
    ∀ (p : ℕ) (g : Fin p → Path × R × R × R),
      RFoldsWithin L np j p ((List.ofFn fun i => RStep.dfold (g i).1 (g i).2.1 (g i).2.2.1
        (g i).2.2.2) ++ l)
  | 0, _ => hl
  | p + 1, g => by
    rw [List.ofFn_succ, List.cons_append]
    exact ⟨Nat.succ_pos p, rFoldsWithin_dfolds hl p fun i => g i.succ⟩

omit [CommRing R] in
/-- A P3 schedule that never folds more than `L` times in a row gives a repaired schedule of the
right shape. -/
theorem rFoldsWithin_repair {L np : ℕ} (dch : ℕ → Fin np → Path × R × R × R) :
    ∀ (l : List (Step R κ m mRP k)) (i j : ℕ), FoldsWithin L j l →
      RFoldsWithin L np j 0 (repair np dch i l)
  | [], _, _, _ => trivial
  | .fold .. :: l, i, j, hl => ⟨rfl, hl.1, rFoldsWithin_repair dch l i (j + 1) hl.2⟩
  | .boot _ :: l, i, _, hl =>
    ⟨rfl, rFoldsWithin_dfolds (rFoldsWithin_repair dch l (i + 1) 0 hl) np (dch i)⟩

namespace RScheme

variable (S : RScheme R κ m mRP n k Path Prover nD)

/-- The prover's sub-digits of the digits of `w`: `w_{j,i} = sDigits (wDigits w j) i`. -/
def subDigits (w : Fin m → R) : Fin (k + 1) → Fin S.s → Fin m → R :=
  fun j i => S.sDigits (S.wDigits w j) i

/-- The sub-digits a boot of `w` leaves pending, digit by digit: `(A w_{j,i}, w_{j,i})`. -/
def subPend (w : Fin m → R) : List ((Fin κ → R) × (Fin m → R)) :=
  subDigitList S.s fun j i => (S.A *ᵥ S.subDigits w j i, S.subDigits w j i)

/-- DR-001's input for folding the sub-digit claim `(t, x_RP(ρ))` into `a`. -/
def dfoldInput (a : AccState R κ m mRP t) (cm : Fin κ → R) (wd : Fin m → R) (ρ : Path) :
    HFoldInput R κ mRP t 1 :=
  ⟨a.inst, fun _ => ⟨cm, S.Vd.xRP cm (S.hd cm wd) ρ⟩⟩

/-- DR-001's honest prover folding the sub-digit `wd` with commitment `cm` into `a`. -/
noncomputable def dfoldProver (a : AccState R κ m mRP t) (cm : Fin κ → R) (wd : Fin m → R)
    (ρ : Path) : HFoldProver R m t 1 :=
  hfoldHonest S.d S.f (S.dfoldInput a cm wd ρ) (Fin.cons a.w fun _ => wd)

/-- The accumulator after folding the sub-digit `wd` with commitment `cm` into `a`, with tracked
bound `γ + T B_d`. -/
noncomputable def dfoldAcc (a : AccState R κ m mRP t) (cm : Fin κ → R) (wd : Fin m → R)
    (ρ : Path) (δ α c : R) : AccState R κ m mRP t :=
  ⟨hfoldVerifier (S.dfoldInput a cm wd ρ) δ α ((S.dfoldProver a cm wd ρ).F δ)
      ((S.dfoldProver a cm wd ρ).G δ α) fun _ => c,
    ((S.dfoldProver a cm wd ρ).out δ α fun _ => c).w, a.bound + S.T * S.Bd⟩

/-- One step of the repaired run. A fold is P3's. A boot is P3's, and leaves the sub-digits of the
witness's digits pending. A sub-digit fold folds the first pending sub-digit. -/
noncomputable def step (st : RState R κ m mRP t) : RStep R κ m mRP k Path → RState R κ m mRP t
  | .fold fresh w δ α c => ⟨S.toScheme.step st.toAccState (.fold fresh w δ α c), st.pend⟩
  | .boot y => ⟨S.toScheme.step st.toAccState (.boot y), S.subPend st.w⟩
  | .dfold ρ δ α c =>
    match st.pend with
    | [] => st
    | (cm, wd) :: rest => ⟨S.dfoldAcc st.toAccState cm wd ρ δ α c, rest⟩

/-- The verifier's check at one step. A fold's is P3's. A boot's is Figure 3's three checks, and
that the `(k + 1)s` sub-digit commitments recombine into the digit commitments. A sub-digit fold's
is `V_d`'s acceptance on the first pending commitment and DR-001's checks; with nothing pending it
fails. -/
def checks (st : RState R κ m mRP t) : RStep R κ m mRP k Path → Prop
  | .fold fresh w δ α c => S.toScheme.checks st.toAccState (.fold fresh w δ α c)
  | .boot y => S.toScheme.checks st.toAccState (.boot y) ∧
      ((S.subPend st.w).map Prod.fst).length = (k + 1) * S.s ∧
      ∀ j : Fin (k + 1), recombine (R := R) S.Bs S.s ((S.subPend st.w).map Prod.fst) j =
        (S.bootMsg st.toAccState).cms j
  | .dfold ρ δ α _ =>
    match st.pend with
    | [] => False
    | (cm, wd) :: _ => S.Vd.accepts cm (S.hd cm wd) ρ ∧
        hfoldChecks S.d ((S.dfoldProver st.toAccState cm wd ρ).G δ α)

/-- The accumulators of a repaired run, the initial one first. -/
noncomputable def run (st : RState R κ m mRP t) (l : List (RStep R κ m mRP k Path)) :
    List (RState R κ m mRP t) :=
  l.scanl S.step st

/-- Every check of the repaired run passes. -/
def Accepts : RState R κ m mRP t → List (RStep R κ m mRP k Path) → Prop
  | _, [] => True
  | st, x :: l => S.checks st x ∧ Accepts (S.step st x) l

/-- `st` lies in the homogenized relation with slack `1` and its tracked bound, and every pending
sub-digit opens its commitment with norm at most `B_d`. -/
def Valid (N : NormModel R) (st : RState R κ m mRP t) : Prop :=
  S.toScheme.Valid N st.toAccState ∧ ∀ x ∈ st.pend, S.A *ᵥ x.2 = x.1 ∧ N.vecNorm x.2 ≤ S.Bd

/-- A step's inputs are honest: P3's for folds and boots, and a challenge `c ∈ C` for a sub-digit
fold. The range proof's path is arbitrary. -/
def Honest (N : NormModel R) (Ch : ChallengeSet N) : RStep R κ m mRP k Path → Prop
  | .fold fresh w δ α c => S.toScheme.Honest N Ch (.fold fresh w δ α c)
  | .boot y => S.toScheme.Honest N Ch (.boot y)
  | .dfold _ _ _ c => c ∈ Ch.C

/-- The sub-digit map is correct: it splits every digit of norm at most `b − 1` into `s`
sub-digits of base `B_s` with norm at most `B_d`. -/
def SubDigitsCorrect (N : NormModel R) : Prop :=
  ∀ w : Fin m → R, N.vecNorm w ≤ S.b - 1 →
    ∑ i : Fin S.s, (S.Bs : R) ^ (i : ℕ) • S.sDigits w i = w ∧ ∀ i, N.vecNorm (S.sDigits w i) ≤ S.Bd

/-- The tracked bound right after a boot and its sub-digit folds,
`(2Tk + 1)(b − 1) + (k + 1)s T B_d`. -/
def repairBound : ℕ := S.bootBound + (k + 1) * S.s * (S.T * S.Bd)

section Generic

variable {N : NormModel R} (Ch : ChallengeSet N)

/-- A sub-digit fold from a valid accumulator with a pending sub-digit that opens its commitment
with norm at most `B_d`, at a challenge `c ∈ C`, with `V_d` complete into `Ξ^fold_f`: the check
passes and the output is valid with bound `γ + T B_d`. -/
theorem dfoldAcc_complete (hT : Ch.T ≤ S.T) (hdeg : ∀ i, (S.f i).totalDegree ≤ S.d)
    (hVd : S.Vd.CompleteFor S.hd N S.A ![] S.f S.Bd) {a : AccState R κ m mRP t}
    (ha : S.toScheme.Valid N a) {cm : Fin κ → R} {wd : Fin m → R}
    (hwd : S.A *ᵥ wd = cm ∧ N.vecNorm wd ≤ S.Bd) (ρ : Path) (δ α : R) {c : R} (hc : c ∈ Ch.C) :
    S.Vd.accepts cm (S.hd cm wd) ρ ∧ hfoldChecks S.d ((S.dfoldProver a cm wd ρ).G δ α) ∧
      S.toScheme.Valid N (S.dfoldAcc a cm wd ρ δ α c) := by
  obtain ⟨hacc, hfr⟩ := hVd cm wd ⟨hwd.1, hwd.2, fun i => i.elim0⟩ ρ
  obtain ⟨hchk, hout⟩ := hfold_complete Ch hdeg (inp := S.dfoldInput a cm wd ρ)
    (ws := Fin.cons a.w fun _ => wd) ha (fun _ => hfr) δ α
  refine ⟨hacc, hchk, hAccRel_mono ?_ (hout _ fun _ => hc)⟩
  show a.bound + 1 * Ch.T * S.Bd ≤ a.bound + S.T * S.Bd
  rw [one_mul]
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ hT) _

/-- A repaired boot from a valid accumulator whose bound is at most `γ`, with digit maps correct up
to `γ`, a correct sub-digit map and challenges from `C`: the checks pass, including the
recombination check, the output is valid with bound `γ_boot`, and every pending sub-digit opens its
commitment with norm at most `B_d`. -/
theorem step_boot_complete (hT1 : 1 ≤ Ch.T) (hT : Ch.T ≤ S.T) (hf0 : ∀ i, eval 0 (S.f i) = 0)
    {γ : ℕ} (hdig : S.DigitsCorrect N γ) (hsub : S.SubDigitsCorrect N)
    {st : RState R κ m mRP t} (hs : S.toScheme.Valid N st.toAccState) (hb : st.bound ≤ γ)
    {y : Fin k → R} (hy : ∀ j, y j ∈ Ch.C) :
    S.checks st (.boot y) ∧ S.Valid N (S.step st (.boot y)) ∧
      (S.step st (.boot y)).pend.length = (k + 1) * S.s ∧
      (S.step st (.boot y)).bound = S.bootBound := by
  have hw : N.vecNorm st.w ≤ γ := by
    have h : N.vecNorm ((1 : R) • st.w) ≤ st.bound := hs.2.2.1
    rw [one_smul] at h
    exact h.trans hb
  obtain ⟨hws, hnorm⟩ := hdig.1 st.w hw
  obtain ⟨hchk, hval⟩ := S.toScheme.step_boot_complete Ch hT1 hT hf0 hdig hs hb hy
  have hsd : ∀ j, ∑ i : Fin S.s, (S.Bs : R) ^ (i : ℕ) • S.subDigits st.w j i = S.wDigits st.w j ∧
      ∀ i, N.vecNorm (S.subDigits st.w j i) ≤ S.Bd := fun j => hsub _ (hnorm j)
  have hmap : (S.subPend st.w).map Prod.fst =
      subDigitList S.s fun j i => S.A *ᵥ S.subDigits st.w j i := by
    rw [subPend, map_subDigitList]
  refine ⟨⟨hchk, ?_, fun j => ?_⟩, ⟨hval, fun x hx => ?_⟩, ?_, rfl⟩
  · rw [List.length_map]
    exact length_subDigitList _ _
  · rw [hmap, recombine_commit S.A S.Bs fun j => (hsd j).1]
    rfl
  · change x ∈ S.subPend st.w at hx
    obtain ⟨j, i, rfl⟩ := mem_subDigitList hx
    exact ⟨rfl, (hsd j).2 i⟩
  · show (S.subPend st.w).length = _
    exact length_subDigitList _ _

/-- The induction behind `run_complete`, from an accumulator `j` folds after the last boot with `p`
sub-digits pending. The invariant is `γ + p T B_d ≤ γ_boot + (k + 1)s T B_d + j T B`. -/
theorem run_complete_from (hT1 : 1 ≤ Ch.T) (hT : Ch.T ≤ S.T)
    (hdeg : ∀ i, (S.f i).totalDegree ≤ S.d) (hf0 : ∀ i, eval 0 (S.f i) = 0)
    (hVd : S.Vd.CompleteFor S.hd N S.A ![] S.f S.Bd) {L γmax : ℕ}
    (hbudget : S.repairBound + L * S.T * S.B ≤ γmax) (hdig : S.DigitsCorrect N γmax)
    (hsub : S.SubDigitsCorrect N) :
    ∀ (l : List (RStep R κ m mRP k Path)) (st : RState R κ m mRP t) (j p : ℕ),
      RFoldsWithin L ((k + 1) * S.s) j p l → (∀ x ∈ l, S.Honest N Ch x) → j ≤ L →
      S.Valid N st → st.pend.length = p →
      st.bound + p * (S.T * S.Bd) ≤ S.repairBound + j * S.T * S.B →
      (∀ st' ∈ S.run st l, S.Valid N st' ∧ st'.bound ≤ γmax) ∧ S.Accepts st l := by
  have hmax : ∀ (st : RState R κ m mRP t) (j p : ℕ), j ≤ L →
      st.bound + p * (S.T * S.Bd) ≤ S.repairBound + j * S.T * S.B → st.bound ≤ γmax :=
    fun st j p hj hb => by
      have : j * S.T * S.B ≤ L * S.T * S.B := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hj)
      omega
  intro l
  induction l with
  | nil =>
    intro st j p _ _ hj hs _ hb
    refine ⟨fun st' hst' => ?_, trivial⟩
    rw [run, List.scanl_nil, List.mem_singleton] at hst'
    rw [hst']
    exact ⟨hs, hmax st j p hj hb⟩
  | cons x l ih =>
    intro st j p hl hh hj hs hp hb
    have hx : S.Honest N Ch x := hh x List.mem_cons_self
    have key : ∃ j' p', S.checks st x ∧ S.Valid N (S.step st x) ∧
        RFoldsWithin L ((k + 1) * S.s) j' p' l ∧ j' ≤ L ∧ (S.step st x).pend.length = p' ∧
        (S.step st x).bound + p' * (S.T * S.Bd) ≤ S.repairBound + j' * S.T * S.B := by
      cases x with
      | fold fresh w δ α c =>
        obtain ⟨rfl, hj', hl'⟩ := hl
        obtain ⟨hchk, hval⟩ := S.toScheme.step_fold_complete Ch hT hdeg hs.1 hx
        refine ⟨j + 1, 0, hchk, ⟨hval, hs.2⟩, hl', hj', hp, ?_⟩
        · show st.bound + S.T * S.B + 0 * (S.T * S.Bd) ≤ S.repairBound + (j + 1) * S.T * S.B
          have : (j + 1) * S.T * S.B = j * S.T * S.B + S.T * S.B := by ring
          omega
      | boot y =>
        obtain ⟨rfl, hl'⟩ := hl
        obtain ⟨hchk, hval, hlen, hbd⟩ :=
          S.step_boot_complete Ch hT1 hT hf0 hdig hsub hs.1 (hmax st j 0 hj hb) hx
        refine ⟨0, (k + 1) * S.s, hchk, hval, hl', Nat.zero_le _, hlen, ?_⟩
        rw [hbd, repairBound]
        omega
      | dfold ρ δ α c =>
        obtain ⟨hp0, hl'⟩ := hl
        obtain ⟨a, pend⟩ := st
        cases pend with
        | nil =>
          change ([] : List ((Fin κ → R) × (Fin m → R))).length = p at hp
          simp only [List.length_nil] at hp
          omega
        | cons x rest =>
          obtain ⟨cm, wd⟩ := x
          obtain ⟨hchk1, hchk2, hval⟩ := S.dfoldAcc_complete Ch hT hdeg hVd hs.1
            (hs.2 (cm, wd) List.mem_cons_self) ρ δ α hx
          refine ⟨j, p - 1, ⟨hchk1, hchk2⟩, ⟨hval, fun x' hx' => hs.2 x'
            (List.mem_cons_of_mem _ hx')⟩, hl', hj, ?_, ?_⟩
          · simp only [List.length_cons] at hp
            show rest.length = p - 1
            omega
          · have hb' : a.bound + p * (S.T * S.Bd) ≤ S.repairBound + j * S.T * S.B := hb
            have hpX : p * (S.T * S.Bd) = (p - 1) * (S.T * S.Bd) + S.T * S.Bd := by
              rw [← Nat.succ_mul]
              congr 1
              omega
            show a.bound + S.T * S.Bd + (p - 1) * (S.T * S.Bd) ≤ S.repairBound + j * S.T * S.B
            omega
    obtain ⟨j', p', hchk, hval, hl', hj', hp', hb'⟩ := key
    obtain ⟨hall, hacc⟩ := ih (S.step st x) j' p' hl'
      (fun x' h => hh x' (List.mem_cons_of_mem _ h)) hj' hval hp' hb'
    refine ⟨fun st' hst' => ?_, hchk, hacc⟩
    rw [run, List.scanl_cons, List.mem_cons] at hst'
    rcases hst' with h | hst'
    · rw [h]
      exact ⟨hs, hmax st j p hj hb⟩
    · exact hall st' hst'

/-- Completeness of a repaired run. Let `1 ≤ T_C ≤ T`, `deg f_i ≤ d`, `f(0) = 0`, `V_d` complete
for sub-digit claims into `Ξ^fold_f`, `(2Tk + 1)(b − 1) + (k + 1)s T B_d + L T B ≤ γ_max`, digit
maps correct up to `γ_max` and a correct sub-digit map. Start from a valid accumulator with nothing
pending and bound at most `(2Tk + 1)(b − 1) + (k + 1)s T B_d`, and run a repaired schedule
(`RFoldsWithin`) with honest inputs. Then every accumulator of the run is valid, with tracked bound
at most `γ_max`, and every check passes. -/
theorem run_complete (hT1 : 1 ≤ Ch.T) (hT : Ch.T ≤ S.T)
    (hdeg : ∀ i, (S.f i).totalDegree ≤ S.d) (hf0 : ∀ i, eval 0 (S.f i) = 0)
    (hVd : S.Vd.CompleteFor S.hd N S.A ![] S.f S.Bd) {L γmax : ℕ}
    (hbudget : S.repairBound + L * S.T * S.B ≤ γmax) (hdig : S.DigitsCorrect N γmax)
    (hsub : S.SubDigitsCorrect N) {st₀ : RState R κ m mRP t} (h₀ : S.Valid N st₀)
    (hp₀ : st₀.pend = []) (hb₀ : st₀.bound ≤ S.repairBound) {l : List (RStep R κ m mRP k Path)}
    (hl : RFoldsWithin L ((k + 1) * S.s) 0 0 l) (hh : ∀ x ∈ l, S.Honest N Ch x) :
    (∀ st ∈ S.run st₀ l, S.Valid N st ∧ st.bound ≤ γmax) ∧ S.Accepts st₀ l :=
  S.run_complete_from Ch hT1 hT hdeg hf0 hVd hbudget hdig hsub l st₀ 0 0 hl hh (Nat.zero_le L) h₀
    (by rw [hp₀]; rfl) (by omega)

end Generic

section Nega

variable {q N : ℕ} [Fact (1 < q)] [NeZero N]

/-- Over `ℤ_q[X]/(X^N + 1)`, a sub-digit map that finds balanced sub-digits whenever they exist is
correct when `0 < B_s ≤ 2B_d + 1` and `b − 1 ≤ B_d ∑_{i<s} B_s^i`
(`exists_vec_balancedDigits_basis`). -/
theorem subDigitsCorrect_nega (S : RScheme (NegaQ q N) κ m mRP n k Path Prover nD)
    (hBs0 : 0 < S.Bs) (hBs : S.Bs ≤ 2 * S.Bd + 1)
    (hBd : S.b - 1 ≤ S.Bd * ∑ i ∈ range S.s, S.Bs ^ i)
    (hsd : ∀ (w : Fin m → NegaQ q N) (ws : Fin S.s → Fin m → NegaQ q N),
      ∑ i : Fin S.s, (S.Bs : NegaQ q N) ^ (i : ℕ) • ws i = w →
      (∀ i, (negaNorm q N).vecNorm (ws i) ≤ S.Bd) →
      ∑ i : Fin S.s, (S.Bs : NegaQ q N) ^ (i : ℕ) • S.sDigits w i = w ∧
        ∀ i, (negaNorm q N).vecNorm (S.sDigits w i) ≤ S.Bd) :
    S.SubDigitsCorrect (negaNorm q N) := fun w hw => by
  obtain ⟨ws, hws, hn⟩ :=
    exists_vec_balancedDigits_basis (b := Nega.basis (ZMod q) N) hBs0 hBs hw hBd
  exact hsd w ws hws hn

/-- Completeness of a repaired run over `ℤ_q[X]/(X^N + 1)` with the challenges `[−a, a]^N`
(`T_C = Na`), under DR-004's budget for the scheme's `T ≥ Na`, given that every nonzero element
with `‖·‖_∞ ≤ 2a` is a unit and `a ≥ 1`. The digit hypotheses are those of `digitsCorrect_nega`
and `subDigitsCorrect_nega`. -/
theorem run_complete_nega (a : ℕ) (ha : 1 ≤ a)
    (hunit : ∀ y : NegaQ q N, y ≠ 0 → negaInfNorm y ≤ 2 * a → IsUnit y)
    (S : RScheme (NegaQ q N) κ m mRP n k Path Prover nD) (hT : N * a ≤ S.T)
    (hdeg : ∀ i, (S.f i).totalDegree ≤ S.d) (hf0 : ∀ i, eval 0 (S.f i) = 0)
    (hVd : S.Vd.CompleteFor S.hd (negaNorm q N) S.A ![] S.f S.Bd) {L γmax : ℕ}
    (hbud : RepairBudget S.T S.B S.b k L S.s S.Bd γmax) (hBs0 : 0 < S.Bs)
    (hBs : S.Bs ≤ 2 * S.Bd + 1) (hBd : S.b - 1 ≤ S.Bd * ∑ i ∈ range S.s, S.Bs ^ i)
    (hw : ∀ (w : Fin m → NegaQ q N) (ws : Fin (k + 1) → Fin m → NegaQ q N),
      IsDigits (negaNorm q N) S.b w ws → IsDigits (negaNorm q N) S.b w (S.wDigits w))
    (hx : ∀ x, ∑ j : Fin (k + 1), (S.b : NegaQ q N) ^ (j : ℕ) • S.xDigits x j = x)
    (hsd : ∀ (w : Fin m → NegaQ q N) (ws : Fin S.s → Fin m → NegaQ q N),
      ∑ i : Fin S.s, (S.Bs : NegaQ q N) ^ (i : ℕ) • ws i = w →
      (∀ i, (negaNorm q N).vecNorm (ws i) ≤ S.Bd) →
      ∑ i : Fin S.s, (S.Bs : NegaQ q N) ^ (i : ℕ) • S.sDigits w i = w ∧
        ∀ i, (negaNorm q N).vecNorm (S.sDigits w i) ≤ S.Bd)
    {st₀ : RState (NegaQ q N) κ m mRP t} (h₀ : S.Valid (negaNorm q N) st₀)
    (hp₀ : st₀.pend = []) (hb₀ : st₀.bound ≤ S.repairBound)
    {l : List (RStep (NegaQ q N) κ m mRP k Path)} (hl : RFoldsWithin L ((k + 1) * S.s) 0 0 l)
    (hh : ∀ x ∈ l, S.Honest (negaNorm q N) (negaChallengeSet a hunit) x) :
    (∀ st ∈ S.run st₀ l, S.Valid (negaNorm q N) st ∧ st.bound ≤ γmax) ∧ S.Accepts st₀ l := by
  have hN : 1 ≤ (negaChallengeSet a hunit).T := by
    show 1 ≤ N * a
    have := NeZero.pos N
    nlinarith
  refine S.run_complete (negaChallengeSet a hunit) hN hT hdeg hf0 hVd ?_
    (S.toScheme.digitsCorrect_nega hbud.2 hw hx) (S.subDigitsCorrect_nega hBs0 hBs hBd hsd) h₀
    hp₀ hb₀ hl hh
  have h := hbud.1
  simp only [repairBound, Scheme.bootBound]
  omega

end Nega

end RScheme

end ProtogaLattice.Protocols
