import ProtogaLattice.Implementation.Circuits.Stack.Transcript
import ProtogaLattice.Implementation.Folding.Stack.Computation.StepSpec
import ProtogaLattice.Implementation.Circuits.Gadgets.Range
import ProtogaLattice.Implementation.Circuits.Gadgets.Gadgets
import ProtogaLattice.Spec.IVC.Scheme.StackV1

/-!
# `F'`'s scalings, its guard and its state forms

Decision records: `paper/decisions/DR-027-stacked-claims.md`, the plan's unit B1, and
`paper/decisions/DR-018-recursive-verifier.md`, Phases 4c-ii and 9b. The gadgets of DR-027's
one-slot `F'` that `F'` on the lane cube (`Proofs.FPrime.Transition`) is built from. DR-030's unit H6e
deleted the stacked `F'` on the position cube that first used them.

* `rScaleNFC`, `vecScaleNFC`, `eVecScaleFC`: `e · y` for a bit `e` on a ring element of `N`
  coefficients, a vector of them, and a vector of `E`, one row a field element.
* `iterGuardFC k i`: the zero test of `i`, then the guard `e · (i − 1) < 2^k` for
  `e = 1 − [i = 0]`, in `k + 4` rows. For `L = 2^k` it is the verifier's cap on the fold index
  `i − 1`, and with `2^k + 1 < q` it keeps `i + 1` below `q`.
* `stateForms`: the state hash's input as forms: the key, the iteration, `z_0`, `z` and the
  accumulator digest's forms.
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Relations

local notation "Q" => Params.v1Modulus

/-! ## The scaling circuits -/

section ScaleCircuit

variable {r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

/-- `e · y` on every coefficient of a ring element of `N` coefficients, one row each. -/
def rScaleNFC (e : Lin Q) (y : RLin Q N) : FormalCircuit Q (RLin Q N) :=
  forFC 0 fun j : Fin N => selectCircuit e (y j) 0

theorem rScaleNFC_sound (e : Lin Q) (y : RLin Q N) {m : ℕ} {env : Env Q}
    (h : (rScaleNFC e y).Spec m env) :
    ((rScaleNFC e y).main.output m).eval env = RqC.scale (e.eval env) (y.eval env) := by
  have hj := forFC_sound 0 _ (·.eval env) (fun j => e.eval env * (y j).eval env)
    (fun _ _ hs => selectZero_spec hs) h
  rw [RLin.eval, RqC.scale]
  refine congrArg RqC.ofFn (funext fun j => ?_)
  rw [rScaleNFC, hj j, RLin.eval, RqC.coeff_ofFn]

theorem rScaleNFC_assumptions {e : Lin Q} {y : RLin Q N} {m : ℕ} (he : e.DependsBelow m)
    (hy : y.DependsBelow m) :
    (rScaleNFC e y).Assumptions m ∧
      RLin.DependsBelow ((rScaleNFC e y).main.output m) ((rScaleNFC e y).main.next m) :=
  forFC_assumptions 0 _ (fun a m => Lin.DependsBelow a m) (fun _ _ _ h hm => h.mono hm)
    Lin.dependsBelow_zero fun j _ hm => selectZero_assumptions (he.mono hm) ((hy j).mono hm)

theorem rScaleNFC_noPre (e : Lin Q) (y : RLin Q N) : (rScaleNFC e y).NoPre :=
  forFC_noPre 0 _ fun _ _ _ => trivial

/-- `e · v` on a vector of ring elements of `N` coefficients. -/
def vecScaleNFC {k : ℕ} (e : Lin Q) (v : Fin k → RLin Q N) : FormalCircuit Q (Fin k → RLin Q N) :=
  forFC RLin.zero fun i => rScaleNFC e (v i)

theorem vecScaleNFC_sound {k : ℕ} (e : Lin Q) (v : Fin k → RLin Q N) {m : ℕ} {env : Env Q}
    (h : (vecScaleNFC e v).Spec m env) (i : Fin k) :
    ((vecScaleNFC e v).main.output m i).eval env = RqC.scale (e.eval env) ((v i).eval env) :=
  forFC_sound RLin.zero _ (·.eval env) (fun i => RqC.scale (e.eval env) ((v i).eval env))
    (fun i _ hs => rScaleNFC_sound e (v i) hs) h i

theorem vecScaleNFC_assumptions {k : ℕ} {e : Lin Q} {v : Fin k → RLin Q N} {m : ℕ}
    (he : e.DependsBelow m) (hv : ∀ i, (v i).DependsBelow m) :
    (vecScaleNFC e v).Assumptions m ∧
      ∀ i, ((vecScaleNFC e v).main.output m i).DependsBelow ((vecScaleNFC e v).main.next m) :=
  forFC_assumptions RLin.zero _ (fun a m => RLin.DependsBelow a m) (fun _ _ _ h hm => h.mono hm)
    RLin.dependsBelow_zero fun i _ hm => rScaleNFC_assumptions (he.mono hm) ((hv i).mono hm)

theorem vecScaleNFC_noPre {k : ℕ} (e : Lin Q) (v : Fin k → RLin Q N) : (vecScaleNFC e v).NoPre :=
  forFC_noPre RLin.zero _ fun i => rScaleNFC_noPre e (v i)

theorem eVecScaleFC_sound {k : ℕ} (e : Lin Q) (v : Fin k → ELin Q) {m : ℕ} {env : Env Q}
    (h : (eVecScaleFC e v).Spec m env) (i : Fin k) :
    (((eVecScaleFC e v).main.output m i).eval env : Fq2 Q r) =
      Fq2.scale (e.eval env) ((v i).eval env) :=
  forFC_sound ELin.zero _ (fun x : ELin Q => (x.eval env : Fq2 Q r))
    (fun i => Fq2.scale (e.eval env) ((v i).eval env)) (fun i _ hs => eScaleFC_sound e (v i) hs)
    h i

theorem eVecScaleFC_noPre {k : ℕ} (e : Lin Q) (v : Fin k → ELin Q) : (eVecScaleFC e v).NoPre :=
  forFC_noPre ELin.zero _ fun i => eScaleFC_noPre e (v i)

end ScaleCircuit

/-! ## The guard on the fold index -/

section Guard

variable (k : ℕ) (hk : 2 ^ k + 1 < Q)

/-- The guard on the iteration `i`: the zero test of `i`, `e · (i − 1)` for `e = 1 − [i = 0]`, and
the range check `e · (i − 1) < 2^k`. Its result is the zero test's. -/
def iterGuardFC (i : Lin Q) : FormalCircuit Q (Lin Q) :=
  (isZeroCircuit i).andThen fun zf =>
  (selectCircuit (Lin.ofConst 1 - zf) (i - Lin.ofConst 1) 0).andThen fun ed =>
  (rangeCircuit ed k (Nat.lt_of_succ_lt hk)).mapOut fun _ => zf

/-- `(i − 1).val = i.val − 1` in `F_q` for `i ≠ 0`. -/
theorem val_sub_one_Q {a : Fin Q} (ha : a ≠ 0) : (a - 1).val = a.val - 1 := by
  rw [(Fin.coe_sub_iff_le).mpr (by
    rw [Fin.le_def, val_one_Q]
    exact Nat.pos_of_ne_zero fun h => ha (Fin.ext h)), val_one_Q]

/-- The guard's rows: its result is the zero test of `i`, and for `i ≠ 0`, `i − 1 < 2^k`. -/
theorem iterGuardFC_sound (i : Lin Q) {m : ℕ} {env : Env Q}
    (h : (iterGuardFC k hk i).Spec m env) :
    ((iterGuardFC k hk i).main.output m).eval env = (if i.eval env = 0 then 1 else 0) ∧
      (i.eval env ≠ 0 → (i.eval env).val - 1 < 2 ^ k) := by
  unfold iterGuardFC at h ⊢
  obtain ⟨h1, h2, h3⟩ := h
  have hz : ((isZeroCircuit i).main.output m).eval env = if i.eval env = 0 then 1 else 0 := h1
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  clear h1
  generalize (isZeroCircuit i).main.output m = zf at *
  generalize (isZeroCircuit i).main.next m = m₁ at *
  have hed := selectZero_spec h2
  clear h2
  generalize (selectCircuit (Lin.ofConst 1 - zf) (i - Lin.ofConst 1) 0).main.output m₁ = ed at *
  have hrng : (ed.eval env).val < 2 ^ k := h3
  refine ⟨hz, fun hi0 => ?_⟩
  rw [hed, Lin.eval_sub, Lin.eval_ofConst, hz, ite_eq_right hi0, sub_zero, one_mul, Lin.eval_sub,
    Lin.eval_ofConst, val_sub_one_Q hi0] at hrng
  exact hrng

/-- The guard's assumptions hold for `i` depending only on the columns below its start, and its
result depends only on the columns below its end. -/
theorem iterGuardFC_assumptions {i : Lin Q} {m : ℕ} (hi : i.DependsBelow m) :
    (iterGuardFC k hk i).Assumptions m ∧
      ((iterGuardFC k hk i).main.output m).DependsBelow ((iterGuardFC k hk i).main.next m) := by
  have hz1 : ((isZeroCircuit i).main.output m).DependsBelow ((isZeroCircuit i).main.next m) :=
    Lin.dependsBelow_var (show m + 1 < m + 2 by omega)
  have hsel := selectZero_assumptions ((Lin.dependsBelow_ofConst 1 _).sub hz1)
    ((hi.sub (Lin.dependsBelow_ofConst 1 _)).mono ((isZeroCircuit i).le_next m))
  unfold iterGuardFC
  refine ⟨⟨hi, hsel.1, hsel.2⟩, ?_⟩
  simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
    FormalCircuit.mapOut_next]
  exact hz1.mono (by le_nexts)

/-- The guard's precondition holds when `i − 1 < 2^k` for `i ≠ 0`. -/
theorem iterGuardFC_pre {i : Lin Q} {m : ℕ} (hi : i.DependsBelow m) (env : Env Q)
    (hrange : i.eval env ≠ 0 → (i.eval env).val - 1 < 2 ^ k) : (iterGuardFC k hk i).Pre m env := by
  have hA := (iterGuardFC_assumptions k hk hi).1
  unfold iterGuardFC at hA ⊢
  refine FormalCircuit.andThen_pre_of hA.1 trivial fun E₁ hs₁ hag₁ => ?_
  have hz₁ : ((isZeroCircuit i).main.output m).eval E₁ = if i.eval env = 0 then 1 else 0 := by
    rw [← hi _ _ hag₁]
    exact hs₁
  have hzD : ((isZeroCircuit i).main.output m).DependsBelow ((isZeroCircuit i).main.next m) :=
    Lin.dependsBelow_var (show m + 1 < m + 2 by omega)
  have hA₁ := hA.2
  have hm₁ := (isZeroCircuit i).le_next m
  clear hA hs₁
  generalize (isZeroCircuit i).main.output m = zf at *
  generalize (isZeroCircuit i).main.next m = m₁ at *
  refine FormalCircuit.andThen_pre_of hA₁.1 trivial fun E₂ hs₂ hag₂ => ?_
  have hz₂ : zf.eval E₂ = if i.eval env = 0 then 1 else 0 := (hzD _ _ hag₂).trans hz₁
  have hed := selectZero_spec hs₂
  have hE₂ : ∀ j < m, E₂ j = env j := agree_trans (agree_le hag₂ hm₁) hag₁
  generalize (selectCircuit (Lin.ofConst 1 - zf) (i - Lin.ofConst 1) 0).main.output m₁ = ed at *
  show (ed.eval E₂).val < 2 ^ k
  rw [hed, Lin.eval_sub, Lin.eval_ofConst, hz₂, Lin.eval_sub, Lin.eval_ofConst, hi _ _ hE₂]
  by_cases hi0 : i.eval env = 0
  · rw [ite_eq_left hi0, sub_self, zero_mul, Fin.val_zero]
    exact Nat.two_pow_pos k
  · rw [ite_eq_right hi0, sub_zero, one_mul, val_sub_one_Q hi0]
    exact hrange hi0

end Guard

/-! ## `F'` -/

section FPrime

open ProtogaLattice.Exec.IVC

/-- The state hash's input as forms: the key, the iteration, `z_0`, `z` and the forms of the
accumulator's digest. -/
def stateForms {zw : ℕ} (key : Fin 4 → Lin Q) (i : Lin Q) (z0 z : Fin zw → Lin Q)
    (dig : List (Lin Q)) : List (Lin Q) :=
  List.ofFn key ++ [i] ++ List.ofFn z0 ++ List.ofFn z ++ dig

theorem stateForms_depends {zw : ℕ} {key : Fin 4 → Lin Q} {i : Lin Q} {z0 z : Fin zw → Lin Q}
    {dig : List (Lin Q)} {n : ℕ} (hkey : ∀ j, (key j).DependsBelow n) (hi : i.DependsBelow n)
    (hz0 : ∀ j, (z0 j).DependsBelow n) (hz : ∀ j, (z j).DependsBelow n)
    (hdig : ∀ f ∈ dig, f.DependsBelow n) :
    ∀ f ∈ stateForms key i z0 z dig, f.DependsBelow n := by
  intro f hf
  simp only [stateForms, List.mem_append, List.mem_ofFn, List.mem_singleton] at hf
  rcases hf with (((⟨j, rfl⟩ | rfl) | ⟨j, rfl⟩) | ⟨j, rfl⟩) | hf
  · exact hkey j
  · exact hi
  · exact hz0 j
  · exact hz j
  · exact hdig f hf

theorem LStackProof.DependsBelow.mono {N ℓ₀ ℓ₁ kl kh J t : ℕ} {π : LStackProof Q N ℓ₀ ℓ₁ kl kh J t}
    {m m' : ℕ} (h : π.DependsBelow m) (hm : m ≤ m') : π.DependsBelow m' :=
  ⟨fun j k => (h.1 j k).mono hm, fun j k => (h.2.1 j k).mono hm, fun k => (h.2.2.1 k).mono hm,
    fun k => (h.2.2.2.1 k).mono hm, fun c => (h.2.2.2.2.1 c).mono hm,
    fun c => (h.2.2.2.2.2.1 c).mono hm, fun i => (h.2.2.2.2.2.2 i).mono hm⟩

end FPrime

end ProtogaLattice.Exec.Circuit
