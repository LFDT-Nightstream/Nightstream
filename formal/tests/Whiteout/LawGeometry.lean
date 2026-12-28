import tests.Whiteout.LawSalt
import tests.Whiteout.LawHash

/-! # Outer, residual and joint pad image bounds for direct create -/

namespace Whiteout.LawGeometry
open ProtogaLattice.Math ProtogaLattice.Params Whiteout.Privacy
noncomputable section

run_cmd do
  let law := Lean.mkPrivateNameCore `tests.Whiteout.PrivateLaw `Whiteout.PrivateLaw
  let salt := Lean.mkPrivateNameCore `tests.Whiteout.LawSalt `Whiteout.LawSalt
  let lhl := Lean.mkPrivateNameCore `tests.Whiteout.LawHash `Whiteout.LawHash
  let decls : List Lean.OpenDecl := [.simple salt [], .simple lhl [`collision], .simple law [],
    .explicit `saltHash (salt ++ `hash)]
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := decls ++ s.openDecls }

attribute [local instance] finiteRing

private abbrev Out (m : ℕ) := Fin m → ZMod v1Modulus

variable {rows cols d bits e m n : ℕ} [NeZero d]

private def project (p : Fin m ↪ Fin rows × Fin d) : (Fin rows → R d) →+ Out m where
  toFun v i := Nega.cf (ZMod v1Modulus) d (v (p i).1) (p i).2
  map_zero' := by funext i; simp
  map_add' x y := by funext i; simp

private theorem project_onto (p : Fin m ↪ Fin rows × Fin d) :
    Function.Surjective (project p) := by
  intro y
  let z := Function.extend p y 0
  refine ⟨fun r => (Nega.cf (ZMod v1Modulus) d).symm (fun i => z (r, i)), ?_⟩
  funext i
  simp only [project, AddMonoidHom.coe_mk, ZeroHom.coe_mk, LinearEquiv.apply_symm_apply]
  exact p.injective.extend_apply y 0 i

private theorem margin (m n : ℕ) :
    Real.sqrt ((v1Modulus : ℝ) ^ m / 2 ^ (64 * m + n * 2)) / 2 ≤ 1 / 2 ^ (n + 1) := by
  have q : (v1Modulus : ℝ) ≤ 2 ^ 64 := by
    exact_mod_cast (show v1Modulus ≤ 2 ^ 64 by decide)
  rw [pow_succ, ← div_div]
  apply div_le_div_of_nonneg_right _ (by norm_num)
  apply Real.sqrt_le_iff.mpr
  refine ⟨by positivity, ?_⟩
  rw [pow_add, pow_mul, pow_mul, div_pow, one_pow, ← div_div]
  apply div_le_div_of_nonneg_right _ (by positivity)
  rw [div_le_iff₀ (by positivity), one_mul]
  exact pow_le_pow_left₀ (by positivity) q m

private theorem bound (p : Fin m ↪ Fin rows × Fin d)
    (hd : d = 2 ^ (e + 1)) (he : 1 ≤ e) (hb : bits ≤ 8)
    (entropy : bits * d * cols = 64 * m + n * 2) :
    average (fun k : Key rows cols d => deficit
      (Game.uniform fun s : Salt cols d bits => Game.pure (saltHash (project p) k s))
      (Game.uniform Game.pure)) ≤ 1 / 2 ^ (n + 1) := by
  refine (leftover (saltHash (project p)) ?_).trans ?_
  · let _ : DecidableEq (Out m) := fun x y => Classical.propDecidable (x = y)
    exact collision hd he hb (project p) (project_onto p)
  · simp only [Out, Salt, Fintype.card_fun, Fintype.card_fin, ZMod.card, Nat.cast_pow,
      Nat.cast_ofNat, ← pow_mul, entropy]
    exact margin m n

private def coordinates (rows d : ℕ) : Fin (rows * d) ↪ Fin rows × Fin d :=
  finProdFinEquiv.symm.toEmbedding

-- akita-zk-common/src/pad_commit/setup.rs:103–141,301–305 and pad_commit/matrix.rs:60–66.
private def padPositions : Fin 1408 ↪ Fin (7 * 256) where
  toFun i := ⟨if i.val < 1280 then i.val else 1280 + 4 * (i.val - 1280), by split <;> omega⟩
  inj' := by
    intro i j eq
    rw [Fin.ext_iff] at eq ⊢
    dsimp at eq
    split_ifs at eq <;> omega

-- live/adapter/src/support/dense-2-256.json, direct create with cut 2.
private def outerHash : Key 1 23 128 → Salt 23 128 3 → Out 128 :=
  saltHash (project (coordinates 1 128))

private def residualHash : Key 5 81 256 → Salt 81 256 4 → Out 1280 :=
  saltHash (project (coordinates 5 256))

private def padHash : Key 7 89 256 → Salt 89 256 4 → Out 1408 :=
  saltHash (project (padPositions.trans (coordinates 7 256)))

private theorem outerBound :
    average (fun k => deficit (Game.uniform fun s => Game.pure (outerHash k s))
      (Game.uniform Game.pure)) ≤ 1 / (2 : ℝ) ^ 321 :=
  bound (cols := 23) (bits := 3) (e := 6) (n := 320) (coordinates 1 128)
    rfl (by decide) (by decide) rfl

private theorem residualBound :
    average (fun k => deficit (Game.uniform fun s => Game.pure (residualHash k s))
      (Game.uniform Game.pure)) ≤ 1 / (2 : ℝ) ^ 513 :=
  bound (cols := 81) (bits := 4) (e := 7) (n := 512) (coordinates 5 256)
    rfl (by decide) (by decide) rfl

private theorem padBound :
    average (fun k => deficit (Game.uniform fun s => Game.pure (padHash k s))
      (Game.uniform Game.pure)) ≤ 1 / (2 : ℝ) ^ 513 :=
  bound (cols := 89) (bits := 4) (e := 7) (n := 512) (padPositions.trans (coordinates 7 256))
    rfl (by decide) (by decide) rfl

end
end Whiteout.LawGeometry
