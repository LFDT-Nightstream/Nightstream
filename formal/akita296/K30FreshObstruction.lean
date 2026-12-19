import K30FreshCurve

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Arithmetic.FullHint

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC

attribute [local instance] Circuit.fact_nonSquare_v1

variable {Root Proof K : Type} {m : ℕ} (encode : Point Root Proof ↪ Cube m) (C : Test Root Proof)

private theorem modulusBits {n : ℕ} (bound : Params.v1Modulus ^ n ≤ 2 ^ m) : 63 * n ≤ m := by
  have lo := Nat.pow_le_pow_left (show 2 ^ 63 ≤ Params.v1Modulus by decide) n
  rw [← pow_mul] at lo
  exact (Nat.pow_le_pow_iff_right (a := 2) (by decide)).mp (lo.trans bound)

include encode C in
private theorem pointBits : 133056 ≤ m := by
  let f : (Fin 17 → Fin 64 → F) × Values → Cube m := fun p =>
    encode ((fun i => (Nega.cf F 64).symm (p.1 i), C.commit 0 (Fresh.encode 0)),
      0, p.2, C.prove 0 (Fresh.encode 0) 0)
  have hi : Function.Injective f := by
    intro p q eq
    have h := encode.injective eq
    apply Prod.ext
    · funext i
      apply (Nega.cf F 64).symm.injective
      exact congrFun (congrArg (fun p => p.1.1) h) i
    · exact congrArg (fun p => p.2.2.1) h
  have bound := Nat.card_le_card_of_injective _ hi
  have cb : Nat.card Bool = 2 := by simp
  have cf : Nat.card F = Params.v1Modulus := by rw [Nat.card_eq_fintype_card, ZMod.card]
  simp only [Cube, Values, Samples, Nat.card_prod, Nat.card_fun, Nat.card_fin, cb, cf,
    ← pow_mul, ← pow_add] at bound
  exact modulusBits bound

private theorem tritCapacity {a b n : ℕ} (size : a ^ n ≤ 3 ^ b) (le : 2 ^ 21 ≤ a) :
    21 * n ≤ 2 * b := by
  have top := Nat.pow_le_pow_left (show 3 ≤ 2 ^ 2 by decide) b
  have bot := Nat.pow_le_pow_left le n
  rw [← pow_mul] at top bot
  exact (Nat.pow_le_pow_iff_right (a := 2) (by decide)).mp (bot.trans (size.trans top))

private theorem cancelNodeValues {a b n : ℕ} (ha : 0 < a) (hn : 17 ≤ n)
    (size : a ^ n ≤ a ^ 17 * 3 ^ b) : a ^ (n - 17) ≤ 3 ^ b := by
  apply Nat.le_of_mul_le_mul_left _ (pow_pos ha 17)
  rwa [← pow_add, Nat.add_sub_of_le hn]

variable [Field K] [Finite K]

variable (nodes : Fin 17 ↪ K) (samples : Fin (32 * m + 1) ↪ K)

local notation "curveAddress" => (embed K ∘ encode)

include C in
private theorem checkedTooLarge (prior : Curve.State K m) (qs : Fin 16 → Point Root Proof)
    (good : Curve.Hint K m) (ok : Curve.checks curveAddress nodes samples prior qs good)
    (write : {h // Curve.checks curveAddress nodes samples prior qs h} → Fin (2 ^ 25) → Fin 3) :
    ¬Function.Injective write := by
  classical
  intro inj
  let nodeValues := fun h : Curve.Hint K m => fun i => (Curve.fit samples h).eval (nodes i)
  let representative := Function.invFun nodeValues
  have nodeValues_rep (h) : nodeValues (representative (nodeValues h)) = nodeValues h :=
    Function.invFun_eq ⟨h, rfl⟩
  let shift := fun h => h - representative (nodeValues h) + good
  have valid (h) : Curve.checks curveAddress nodes samples prior qs (shift h) := by
    intro i
    have eq := congrFun (nodeValues_rep h) i
    simp only [nodeValues, Curve.fit] at eq
    simp only [shift, nodeValues, Curve.fit, map_add, map_sub, Polynomial.eval_add,
      Polynomial.eval_sub, eq, sub_self, zero_add]
    exact ok i
  let f := fun h => (nodeValues h, write ⟨shift h, valid h⟩)
  have recover : Function.Injective f := by
    intro x y eq
    have e : nodeValues x = nodeValues y := congrArg Prod.fst eq
    have d : shift x = shift y := congrArg Subtype.val (inj (congrArg Prod.snd eq))
    simp only [shift, e, add_left_inj, sub_left_inj] at d
    exact d
  have size := Nat.card_le_card_of_injective _ recover
  simp only [Curve.Hint, Nat.card_prod, Nat.card_fun, Nat.card_fin] at size
  have lo := pointBits encode C
  have hk := Nat.card_le_card_of_injective samples samples.injective
  rw [Nat.card_fin] at hk
  have bad := tritCapacity (cancelNodeValues (by omega) (by omega) size) (by omega)
  omega

private abbrev ShortWitness :=
  {w : Fin (2 ^ 19) → RqC Params.v1Modulus 64 // ∀ i, (w i).infNorm ≤ 1}

private noncomputable def trits (w : ShortWitness) : Fin (2 ^ 25) → Fin 3 := fun i =>
  let p := (@finProdFinEquiv Height Width).symm i
  let x := grid (fun j => RqC.toRq (w.val j)) p.1 p.2
  if x = 0 then 0 else if x = 1 then 1 else 2

private theorem trits_injective : Function.Injective trits := by
  have tern (w : ShortWitness) : ∀ i j, Code.ternary (grid (fun j => RqC.toRq (w.val j)) i j) := by
    apply (short_grid _).mp
    rw [NormModel.vecNorm_le_iff]
    intro i
    rw [negaNorm_norm, ← RqC.infNorm_eq_negaInfNorm]
    exact w.property i
  intro a b eq
  apply Subtype.ext
  have hg : grid (fun j => RqC.toRq (a.val j)) = grid (fun j => RqC.toRq (b.val j)) := by
    funext i j
    have e := congrFun eq (@finProdFinEquiv Height Width (i, j))
    simp only [trits, Equiv.symm_apply_apply] at e
    have ta := tern a i j
    have tb := tern b i j
    generalize grid (fun j => RqC.toRq (a.val j)) i j = x at ta e ⊢
    generalize grid (fun j => RqC.toRq (b.val j)) i j = y at tb e ⊢
    rcases ta with rfl | rfl | rfl <;> rcases tb with rfl | rfl | rfl <;> revert e <;> decide
  have e := congrArg flatten hg
  rw [flatten_grid, flatten_grid] at e
  funext j
  exact RqC.toRq_injective (congrFun e j)

include C in
private theorem impossibleReadback (prior : Curve.State K m) (qs : Fin 16 → Point Root Proof)
    (good : Curve.Hint K m) (ok : Curve.checks curveAddress nodes samples prior qs good)
    (read : ShortWitness → Curve.Hint K m)
    (complete : ∀ h, Curve.checks curveAddress nodes samples prior qs h → ∃ w, read w = h) :
    False := by
  classical
  let f : {h // Curve.checks curveAddress nodes samples prior qs h} → ShortWitness :=
    fun h => Classical.choose (complete h.val h.property)
  apply checkedTooLarge encode C nodes samples prior qs good ok (trits ∘ f)
  apply trits_injective.comp
  intro x y e
  apply Subtype.ext
  exact (Classical.choose_spec (complete x.val x.property)).symm.trans
    ((congrArg read e).trans (Classical.choose_spec (complete y.val y.property)))

variable (challenge : Curve.State K m → (Fin 16 → Point Root Proof) → Curve.Hint K m → K)
  (view : Oracle Root Proof → Wire K m → K)
  (valid : ∀ h p, view h ((embed K ∘ encode) p) = 1 ↔ h p = 0)
  (low : ∀ h, AlongCurves m (view h))

local notation "fullAccumulator" =>
  (Curve.accumulator (embed K ∘ encode) nodes samples challenge view valid low)

theorem cannotRegister (a : Application) (seed : List UInt8)
    (digest : Digest fullAccumulator C a seed) (parse : Decoder fullAccumulator C a seed)
    (oracle : Oracle Root Proof)
    (inp : Input (augmented fullAccumulator C a seed))
    (out : Output (augmented fullAccumulator C a seed))
    (pos : 0 < inp.iteration)
    (step : (scheme fullAccumulator C a seed digest oracle).Transition inp out)
    (complete : ∀ i o, i.iteration = inp.iteration →
      (scheme fullAccumulator C a seed digest oracle).Transition i o →
      ∃ v w, (relation fullAccumulator C a seed digest parse oracle).fresh v w ∧ parse w = (i, o)) :
    False := by
  classical
  let g := gate fullAccumulator C a seed oracle
  obtain ⟨v, z, _, prev, ver, qs, replayed, upd⟩ :=
    (Deferred.positive_iff g (a.scheme seed) digest inp out pos).mp step
  change Curve.update curveAddress nodes samples challenge inp.running.2 qs inp.proof.2.2 =
    some out.runningNext.2 at upd
  unfold Curve.update at upd
  split at upd
  · rename_i len
    split at upd
    · rename_i checked
      apply impossibleReadback encode C nodes samples inp.running.2 (Curve.batch qs len)
        inp.proof.2.2 checked (fun w => (parse w.val).1.proof.2.2)
      intro h pass
      let i := { inp with proof := (inp.proof.1, inp.proof.2.1, h) }
      let b := Curve.output curveAddress nodes samples challenge inp.running.2 (Curve.batch qs len) h
      let o' := { out with runningNext := (out.runningNext.1, b) }
      let o := { o' with x := digest (i.next o') }
      have ok : (scheme fullAccumulator C a seed digest oracle).Transition i o := by
        apply (Deferred.positive_iff g (a.scheme seed) digest i o pos).mpr
        refine ⟨v, z, rfl, prev, ver, qs, replayed, ?_⟩
        change Curve.update curveAddress nodes samples challenge inp.running.2 qs h = some b
        unfold Curve.update
        rw [dite_eq_left len, ite_eq_left pass]
      obtain ⟨_, w, hw, eq⟩ := complete i o rfl ok
      exact ⟨⟨w, hw.1.2.1⟩, congrArg (fun p => p.1.proof.2.2) eq⟩
    · contradiction
  · contradiction

end ProtogaLattice.Akita.K30.Fresh.Arithmetic.FullHint

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.FullHint.cannotRegister
