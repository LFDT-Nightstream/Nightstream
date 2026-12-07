import ProtogaLattice.Implementation.Folding.V1.RepairedSchedule

/-!
# The honest prover's tree over a schedule

Decision record: `paper/decisions/DR-004-boot-composition.md`, Verification ("that the honest
prover's tree satisfies `Chain.Accepts`"). `Chain.extract` (`Proofs.Folding.V1.Chain`) assumes a tree of
transcripts that the verifier accepts on every branch of the grids. This file builds the honest
prover's tree and proves that the verifier accepts it, so the theorem's premises can hold.

`Chain.honestTree` builds the tree over a shape `l : List Kind` from an accumulator `(inst; w)`,
fresh inputs `(t, w)` in the order the fold nodes use them, and the pending sub-digits. A fold
node runs the fresh range proof's honest prover and DR-001's honest prover on the next fresh input
(`(0, 0)` once they run out); a digit fold does the same with `V_d` on the next pending
sub-digit. A boot runs PGL-Boot's honest prover on the prover's digits of `w`, and a repaired boot
also commits to the sub-digits of each digit and leaves them pending. Each child continues from the
verifier's output at its challenge with the honest output witness.

`Chain.Plan` is the shape condition: nothing pending at a fold, boot or leaf, `(k + 1)s` pending
after a repaired boot, one consumed by each digit fold, and at most `L` folds in a row
(`plan_repairKinds`: every schedule under `repairKinds` has it).

`Chain.honestTree_accepts`: for range proofs complete into the chain's fold system, digit maps and
a sub-digit map that are correct, honest fresh inputs and DR-004's budget
`(2Tk + 1)(b − 1) + (k + 1)s T B_d + L T B ≤ γ_max`, the honest tree of every shape with
`Chain.Plan` is accepted. The bound invariant is the one of `RScheme.run_complete_from`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

universe u v

variable {R : Type u} [CommRing R] {κ m mRP n t k : ℕ} {Path Prover : Type v} {nV nD : ℕ}

namespace Chain

/-- The shape of an honest run, with `j` folds since the last boot and `p` sub-digits pending:
nothing pending at a fold, a boot or the leaf, `np` pending after a repaired boot, one consumed by
each digit fold, and at most `L` folds in a row. -/
def Plan (L np : ℕ) : List Kind → ℕ → ℕ → Prop
  | [], _, p => p = 0
  | .fold :: l, j, p => p = 0 ∧ j + 1 ≤ L ∧ Plan L np l (j + 1) 0
  | .boot :: l, _, p => p = 0 ∧ Plan L np l 0 0
  | .bootRP :: l, _, p => p = 0 ∧ Plan L np l 0 np
  | .dfold :: l, j, p => 0 < p ∧ Plan L np l j (p - 1)

theorem plan_replicate_dfold {L np j : ℕ} {l : List Kind} (hl : Plan L np l j 0) :
    ∀ p : ℕ, Plan L np (List.replicate p .dfold ++ l) j p
  | 0 => hl
  | p + 1 => ⟨Nat.succ_pos p, plan_replicate_dfold hl p⟩

omit [CommRing R] in
/-- Every schedule that never folds more than `L` times in a row has, under DR-004
(`repairKinds`), the shape of an honest run. -/
theorem plan_repairKinds {L s : ℕ} :
    ∀ (l : List (Step R κ m mRP k)) (j : ℕ), FoldsWithin L j l →
      Plan L ((k + 1) * s) (repairKinds s l) j 0
  | [], _, _ => rfl
  | .fold .. :: l, j, hl => ⟨rfl, hl.1, plan_repairKinds l (j + 1) hl.2⟩
  | .boot _ :: l, _, hl => ⟨rfl, plan_replicate_dfold (plan_repairKinds l 0 hl) _⟩

variable (C : Chain R κ m mRP n k Path Prover nV nD)

/-- DR-001's honest prover at a fold node with range proof `V`: it folds the fresh instance
`(t, x_RP(t, P, ρ))` with witness `w_f` into `(inst; w)`. -/
noncomputable def foldHonestAt {nR : ℕ} (V : RangeVerifier R κ m mRP nR Path Prover)
    (inst : HAccInst R κ mRP t) (cm : Fin κ → R) (rp : Prover) (w wf : Fin m → R)
    (ρ : Fin 1 → Path) : HFoldProver R m t 1 :=
  hfoldHonest C.S.d C.S.f (stepFoldInput V ⟨inst, fun _ => cm⟩ (fun _ => rp) ρ)
    (Fin.cons w fun _ => wf)

/-- PGL-Boot's honest message on `(inst; w)`, from the prover's digits of `w` and the verifier's
digits of `x_RP`. -/
noncomputable def bootHonestMsg (inst : HAccInst R κ mRP t) (w : Fin m → R) : BootMsg R κ k :=
  bootHonest C.S.A inst.β (fun i => homogAt C.S.d inst.u (C.S.f i)) (C.S.xDigits inst.x)
    (C.S.wDigits w)

/-- The sub-digits a repaired boot of `w` leaves pending, digit by digit: `(A w_{j,i}, w_{j,i})`
with `w_{j,i} = sDig (wDigits w j) i`. -/
noncomputable def subPendOf (sDig : (Fin m → R) → Fin C.s → Fin m → R) (w : Fin m → R) :
    List ((Fin κ → R) × (Fin m → R)) :=
  subDigitList C.s fun j i => (C.S.A *ᵥ sDig (C.S.wDigits w j) i, sDig (C.S.wDigits w j) i)

/-- The honest prover's tree of shape `l` from the accumulator `(inst; w)`, with fresh inputs `fr`
for the fold nodes and pending sub-digits `pend` for the digit fold nodes, both consumed in order.
`honV` and `honD` are the honest provers of the range proofs `V` and `V_d`, and `sDig` is the
prover's sub-digit map. -/
noncomputable def honestTree (honV honD : (Fin κ → R) → (Fin m → R) → Prover)
    (sDig : (Fin m → R) → Fin C.s → Fin m → R) :
    (l : List Kind) → List ((Fin κ → R) × (Fin m → R)) → List ((Fin κ → R) × (Fin m → R)) →
      HAccInst R κ mRP t → (Fin m → R) → Tree R κ m mRP t k Path Prover l
  | [], _, _, _, w => .leaf ⟨w, 1⟩
  | .fold :: l, fr, pend, inst, w =>
    .fold (fr.headD (0, 0)).1 (honV (fr.headD (0, 0)).1 (fr.headD (0, 0)).2)
      (fun ρ => (C.foldHonestAt C.V inst (fr.headD (0, 0)).1
        (honV (fr.headD (0, 0)).1 (fr.headD (0, 0)).2) w (fr.headD (0, 0)).2 ρ).F)
      (fun ρ => (C.foldHonestAt C.V inst (fr.headD (0, 0)).1
        (honV (fr.headD (0, 0)).1 (fr.headD (0, 0)).2) w (fr.headD (0, 0)).2 ρ).G)
      fun ρ δ α c => honestTree honV honD sDig l fr.tail pend
        (foldNext C.V inst (fr.headD (0, 0)).1 (honV (fr.headD (0, 0)).1 (fr.headD (0, 0)).2)
          (fun ρ => (C.foldHonestAt C.V inst (fr.headD (0, 0)).1
            (honV (fr.headD (0, 0)).1 (fr.headD (0, 0)).2) w (fr.headD (0, 0)).2 ρ).F)
          (fun ρ => (C.foldHonestAt C.V inst (fr.headD (0, 0)).1
            (honV (fr.headD (0, 0)).1 (fr.headD (0, 0)).2) w (fr.headD (0, 0)).2 ρ).G) ρ δ α c)
        ((C.foldHonestAt C.V inst (fr.headD (0, 0)).1
          (honV (fr.headD (0, 0)).1 (fr.headD (0, 0)).2) w (fr.headD (0, 0)).2 ρ).out δ α c).w
  | .boot :: l, fr, pend, inst, w =>
    .boot (C.bootHonestMsg inst w) fun y => honestTree honV honD sDig l fr pend
      (C.bootNext inst (C.bootHonestMsg inst w) y) (fig2Comb (fig2Point y) (C.S.wDigits w))
  | .bootRP :: l, fr, _, inst, w =>
    .bootRP (C.bootHonestMsg inst w) ((C.subPendOf sDig w).map Prod.fst) fun y =>
      honestTree honV honD sDig l fr (C.subPendOf sDig w)
        (C.bootNext inst (C.bootHonestMsg inst w) y) (fig2Comb (fig2Point y) (C.S.wDigits w))
  | .dfold :: l, fr, pend, inst, w =>
    .dfold (honD (pend.headD (0, 0)).1 (pend.headD (0, 0)).2)
      (fun ρ => (C.foldHonestAt C.Vd inst (pend.headD (0, 0)).1
        (honD (pend.headD (0, 0)).1 (pend.headD (0, 0)).2) w (pend.headD (0, 0)).2 ρ).F)
      (fun ρ => (C.foldHonestAt C.Vd inst (pend.headD (0, 0)).1
        (honD (pend.headD (0, 0)).1 (pend.headD (0, 0)).2) w (pend.headD (0, 0)).2 ρ).G)
      fun ρ δ α c => honestTree honV honD sDig l fr pend.tail
        (foldNext C.Vd inst (pend.headD (0, 0)).1
          (honD (pend.headD (0, 0)).1 (pend.headD (0, 0)).2)
          (fun ρ => (C.foldHonestAt C.Vd inst (pend.headD (0, 0)).1
            (honD (pend.headD (0, 0)).1 (pend.headD (0, 0)).2) w (pend.headD (0, 0)).2 ρ).F)
          (fun ρ => (C.foldHonestAt C.Vd inst (pend.headD (0, 0)).1
            (honD (pend.headD (0, 0)).1 (pend.headD (0, 0)).2) w (pend.headD (0, 0)).2 ρ).G)
          ρ δ α c)
        ((C.foldHonestAt C.Vd inst (pend.headD (0, 0)).1
          (honD (pend.headD (0, 0)).1 (pend.headD (0, 0)).2) w (pend.headD (0, 0)).2 ρ).out
          δ α c).w

/-- A fold node of the honest tree from a valid accumulator with bound `γ` and a fresh input
`(t, w_f)` that the range proof `V` accepts into `Ξ^fold_f` with bound `B'`: at every path and
every `c ∈ C`, the range proof accepts, DR-001's checks pass, and the output is valid with bound
`γ + T B'`. -/
theorem foldHonestAt_complete {nR : ℕ} (Ch : ChallengeSet C.N) (hT : Ch.T ≤ C.S.T)
    (hdeg : ∀ i, (C.S.f i).totalDegree ≤ C.S.d) {V : RangeVerifier R κ m mRP nR Path Prover}
    {inst : HAccInst R κ mRP t} {w : Fin m → R} {γ : ℕ}
    (hacc : HAccRel C.N C.S.A C.S.f C.S.d γ 1 inst ⟨w, 1⟩) {cm : Fin κ → R} {rp : Prover}
    {wf : Fin m → R} {B' : ℕ} (ρ : Fin 1 → Path)
    (hfr : V.accepts cm rp (ρ 0) ∧
      FoldRel C.N C.S.A C.S.f B' 1 ⟨cm, V.xRP cm rp (ρ 0)⟩ ⟨wf, 1⟩) (δ α : R) {c : Fin 1 → R}
    (hc : ∀ j, c j ∈ Ch.C) :
    hfoldChecks C.S.d ((C.foldHonestAt V inst cm rp w wf ρ).G δ α) ∧
      HAccRel C.N C.S.A C.S.f C.S.d (γ + C.S.T * B') 1
        (foldNext V inst cm rp (fun ρ => (C.foldHonestAt V inst cm rp w wf ρ).F)
          (fun ρ => (C.foldHonestAt V inst cm rp w wf ρ).G) ρ δ α c)
        ⟨((C.foldHonestAt V inst cm rp w wf ρ).out δ α c).w, 1⟩ := by
  obtain ⟨hchk, hout⟩ := hfold_complete Ch hdeg
    (inp := stepFoldInput V ⟨inst, fun _ => cm⟩ (fun _ => rp) ρ) (ws := Fin.cons w fun _ => wf)
    hacc (fun j => by rw [Fin.fin_one_eq_zero j]; exact hfr.2) δ α
  refine ⟨hchk, hAccRel_mono ?_ (hout c hc)⟩
  show γ + 1 * Ch.T * B' ≤ γ + C.S.T * B'
  rw [one_mul]
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ hT) _

/-- A boot node of the honest tree from a valid accumulator of norm at most `γ_max`, with digit
maps correct up to `γ_max`: Figure 3's checks pass, and at every `y ∈ C^k` the output is valid with
bound `γ_boot = (2Tk + 1)(b − 1)`. -/
theorem bootHonestMsg_complete (Ch : ChallengeSet C.N) (hT1 : 1 ≤ Ch.T) (hT : Ch.T ≤ C.S.T)
    (hf0 : ∀ i, eval 0 (C.S.f i) = 0) (hdig : C.S.DigitsCorrect C.N C.γmax)
    {inst : HAccInst R κ mRP t} {w : Fin m → R} {γ : ℕ}
    (hacc : HAccRel C.N C.S.A C.S.f C.S.d γ 1 inst ⟨w, 1⟩) (hγ : γ ≤ C.γmax) :
    bootChecks C.S.d (C.S.b : R) inst.toAccInst (C.bootHonestMsg inst w) ∧
      (∀ j, C.N.vecNorm (C.S.wDigits w j) ≤ C.S.b - 1) ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
        HAccRel C.N C.S.A C.S.f C.S.d ((2 * C.S.T * k + 1) * (C.S.b - 1)) 1
          (C.bootNext inst (C.bootHonestMsg inst w) y) ⟨fig2Comb (fig2Point y) (C.S.wDigits w), 1⟩ := by
  have hw : C.N.vecNorm w ≤ C.γmax := by
    have h : C.N.vecNorm ((1 : R) • w) ≤ γ := hacc.2.2.1
    rw [one_smul] at h
    exact h.trans hγ
  obtain ⟨hws, hnorm⟩ := hdig.1 w hw
  obtain ⟨hchk, hout⟩ := hboot_complete Ch hT1 hf0 hacc (hdig.2 inst.x) hws hnorm
  refine ⟨hchk, hnorm, fun y hy => hAccRel_mono ?_ (hout y hy)⟩
  exact Nat.mul_le_mul_right _
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ hT)) _)

/-- The honest tree is accepted. Let the chain's grid lie in `C` with `1 ≤ T_C ≤ T`,
`deg f_i ≤ d` and `f(0) = 0` for its fold system, let the fresh range proof `V` be complete for
`Ξ_{f',n',B}` and `V_d` for sub-digit claims (`A w = t`, `‖w‖ ≤ B_d`), both into `Ξ^fold` of the
fold system, with `f'(0) = 0`; let the digit maps be correct up to `γ_max` and the sub-digit map
split every digit of norm at most `b − 1` into sub-digits of norm at most `B_d`; and let
`(2Tk + 1)(b − 1) + (k + 1)s T B_d + L T B ≤ γ_max`. Then for every shape with `Plan`, honest fresh
inputs, pending sub-digits that open their commitments with norm at most `B_d`, and a valid
accumulator with the run's bound invariant, the verifier accepts the honest tree. -/
theorem honestTree_accepts (Ch : ChallengeSet C.N) (hSC : C.grid ⊆ Ch.C) (hT1 : 1 ≤ Ch.T)
    (hT : Ch.T ≤ C.S.T) (hdeg : ∀ i, (C.S.f i).totalDegree ≤ C.S.d)
    (hf0 : ∀ i, eval 0 (C.S.f i) = 0) {n' : ℕ} {f' : Fin n' → MvPolynomial (Fin m) R}
    (hf'0 : ∀ i, eval 0 (f' i) = 0) {honV honD : (Fin κ → R) → (Fin m → R) → Prover}
    (hV : C.V.CompleteFor honV C.N C.S.A f' C.S.f C.S.B)
    (hVd : C.Vd.CompleteFor honD C.N C.S.A ![] C.S.f C.Bd) {L : ℕ}
    (hbudget : (2 * C.S.T * k + 1) * (C.S.b - 1) + (k + 1) * C.s * (C.S.T * C.Bd) +
      L * C.S.T * C.S.B ≤ C.γmax)
    (hdig : C.S.DigitsCorrect C.N C.γmax) {sDig : (Fin m → R) → Fin C.s → Fin m → R}
    (hsub : ∀ w : Fin m → R, C.N.vecNorm w ≤ C.S.b - 1 →
      ∑ i : Fin C.s, (C.Bs : R) ^ (i : ℕ) • sDig w i = w ∧ ∀ i, C.N.vecNorm (sDig w i) ≤ C.Bd) :
    ∀ (l : List Kind) (j p : ℕ) (fr pend : List ((Fin κ → R) × (Fin m → R)))
      (inst : HAccInst R κ mRP t) (w : Fin m → R) (γ : ℕ),
      Plan L ((k + 1) * C.s) l j p → j ≤ L → pend.length = p →
      (∀ x ∈ fr, FreshRel C.N C.S.A f' C.S.B x.1 x.2) →
      (∀ x ∈ pend, C.S.A *ᵥ x.2 = x.1 ∧ C.N.vecNorm x.2 ≤ C.Bd) →
      HAccRel C.N C.S.A C.S.f C.S.d γ 1 inst ⟨w, 1⟩ →
      γ + p * (C.S.T * C.Bd) ≤ (2 * C.S.T * k + 1) * (C.S.b - 1) +
        (k + 1) * C.s * (C.S.T * C.Bd) + j * C.S.T * C.S.B →
      C.Accepts (pend.map Prod.fst) inst (C.honestTree honV honD sDig l fr pend inst w) := by
  have hmax : ∀ (j p γ : ℕ), j ≤ L →
      γ + p * (C.S.T * C.Bd) ≤ (2 * C.S.T * k + 1) * (C.S.b - 1) +
        (k + 1) * C.s * (C.S.T * C.Bd) + j * C.S.T * C.S.B → γ ≤ C.γmax := fun j p γ hj hb => by
    have : j * C.S.T * C.S.B ≤ L * C.S.T * C.S.B :=
      Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hj)
    omega
  have hfr0 : FreshRel C.N C.S.A f' C.S.B 0 0 :=
    ⟨Matrix.mulVec_zero _, C.N.vecNorm_le_iff.mpr fun i => by simp [C.N.norm_zero], hf'0⟩
  have hhead : ∀ fr : List ((Fin κ → R) × (Fin m → R)),
      (∀ x ∈ fr, FreshRel C.N C.S.A f' C.S.B x.1 x.2) →
      FreshRel C.N C.S.A f' C.S.B (fr.headD (0, 0)).1 (fr.headD (0, 0)).2 := fun fr hfr => by
    cases fr with
    | nil => exact hfr0
    | cons x _ => exact hfr x List.mem_cons_self
  have htail : ∀ fr : List ((Fin κ → R) × (Fin m → R)),
      (∀ x ∈ fr, FreshRel C.N C.S.A f' C.S.B x.1 x.2) →
      ∀ x ∈ fr.tail, FreshRel C.N C.S.A f' C.S.B x.1 x.2 := fun fr hfr x hx =>
    hfr x (List.mem_of_mem_tail hx)
  intro l
  induction l with
  | nil =>
    intro j p fr pend inst w γ hl hj hp _ _ hacc hb
    have hp0 : pend = [] := List.length_eq_zero_iff.mp (hp.trans hl)
    subst hp0
    exact ⟨rfl, rfl, hAccRel_mono (hmax j p γ hj hb) hacc⟩
  | cons x l ih =>
    intro j p fr pend inst w γ hl hj hp hfr hpend hacc hb
    cases x with
    | fold =>
      obtain ⟨rfl, hj', hl'⟩ := hl
      have hp0 : pend = [] := List.length_eq_zero_iff.mp hp
      subst hp0
      refine ⟨rfl, fun ρ hρ δ _ α _ c hc => ?_⟩
      have hc' : ∀ j, c j ∈ Ch.C := fun j => hSC (hc j)
      obtain ⟨hacc1, hfold⟩ := hV _ _ (hhead fr hfr) (ρ 0)
      obtain ⟨hchk, hval⟩ := C.foldHonestAt_complete Ch hT hdeg hacc ρ ⟨hacc1, hfold⟩ δ α hc'
      refine ⟨fun i => by rw [Fin.fin_one_eq_zero i]; exact hacc1, hchk, ?_⟩
      refine ih (j + 1) 0 fr.tail [] _ _ _ hl' hj' rfl (htail fr hfr) (fun _ h => absurd h
        List.not_mem_nil) hval ?_
      have : (j + 1) * C.S.T * C.S.B = j * C.S.T * C.S.B + C.S.T * C.S.B := by ring
      omega
    | boot =>
      obtain ⟨rfl, hl'⟩ := hl
      have hp0 : pend = [] := List.length_eq_zero_iff.mp hp
      subst hp0
      obtain ⟨hchk, -, hout⟩ := C.bootHonestMsg_complete Ch hT1 hT hf0 hdig hacc
        (hmax j 0 γ hj hb)
      refine ⟨rfl, hchk, fun y hy => ?_⟩
      refine ih 0 0 fr [] _ _ _ hl' (Nat.zero_le _) rfl hfr (fun _ h => absurd h List.not_mem_nil)
        (hout y fun j => hSC (hy j)) ?_
      omega
    | bootRP =>
      obtain ⟨rfl, hl'⟩ := hl
      have hp0 : pend = [] := List.length_eq_zero_iff.mp hp
      subst hp0
      obtain ⟨hchk, hnorm, hout⟩ := C.bootHonestMsg_complete Ch hT1 hT hf0 hdig hacc
        (hmax j 0 γ hj hb)
      have hsd := fun j => hsub _ (hnorm j)
      have hmap : (C.subPendOf sDig w).map Prod.fst =
          subDigitList C.s fun j i => C.S.A *ᵥ sDig (C.S.wDigits w j) i := by
        rw [subPendOf, map_subDigitList]
      refine ⟨rfl, hchk, ?_, fun j => ?_, fun y hy => ?_⟩
      · rw [List.length_map]
        exact length_subDigitList _ _
      · rw [hmap, recombine_commit C.S.A C.Bs fun j => (hsd j).1]
        rfl
      · refine ih 0 ((k + 1) * C.s) fr (C.subPendOf sDig w) _ _ _ hl' (Nat.zero_le _)
          (length_subDigitList _ _) hfr (fun x hx => ?_) (hout y fun j => hSC (hy j)) ?_
        · obtain ⟨j, i, rfl⟩ := mem_subDigitList hx
          exact ⟨rfl, (hsd j).2 i⟩
        · omega
    | dfold =>
      obtain ⟨hp0, hl'⟩ := hl
      cases pend with
      | nil => simp only [List.length_nil] at hp; omega
      | cons x rest =>
        simp only [List.length_cons] at hp
        refine fun ρ hρ δ _ α _ c hc => ?_
        have hc' : ∀ j, c j ∈ Ch.C := fun j => hSC (hc j)
        obtain ⟨hxA, hxn⟩ := hpend x List.mem_cons_self
        obtain ⟨hacc1, hfold⟩ := hVd x.1 x.2 ⟨hxA, hxn, fun i => i.elim0⟩ (ρ 0)
        obtain ⟨hchk, hval⟩ := C.foldHonestAt_complete Ch hT hdeg hacc ρ ⟨hacc1, hfold⟩ δ α hc'
        refine ⟨fun i => by rw [Fin.fin_one_eq_zero i]; exact hacc1, hchk, ?_⟩
        refine ih j (p - 1) fr rest _ _ _ hl' hj (by omega) hfr
          (fun x' hx' => hpend x' (List.mem_cons_of_mem _ hx')) hval ?_
        have hpX : p * (C.S.T * C.Bd) = (p - 1) * (C.S.T * C.Bd) + C.S.T * C.Bd := by
          rw [← Nat.succ_mul]
          congr 1
          omega
        omega

end Chain

end ProtogaLattice.Protocols
