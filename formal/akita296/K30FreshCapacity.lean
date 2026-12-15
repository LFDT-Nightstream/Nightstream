import K30FreshReadings

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Arithmetic.Capacity

open Exec Math
attribute [local instance] Circuit.fact_nonSquare_v1

variable {α β γ : Type} {n m : ℕ}

private def join (left : α ↪ (Fin n → γ)) (right : β ↪ (Fin m → γ)) :
    α × β ↪ (Fin (n + m) → γ) where
  toFun x := Fin.append (left x.1) (right x.2)
  inj' := by
    intro x y h
    apply Prod.ext
    · apply left.injective
      funext i
      simpa only [Fin.append_left] using congrFun h (Fin.castAdd m i)
    · apply right.injective
      funext i
      simpa only [Fin.append_right] using congrFun h (Fin.natAdd n i)

private def pad (fill : α) (h : n ≤ m) : (Fin n → α) ↪ (Fin m → α) where
  toFun f i := if hi : i.val < n then f ⟨i.val, hi⟩ else fill
  inj' := by
    intro x y eq
    funext i
    simpa only [Fin.val_castLE, dite_eq_left i.isLt] using congrFun eq (Fin.castLE h i)

private def rows (n m : ℕ) (α : Type) : (Fin (n * m) → α) ≃ (Fin n → Fin m → α) where
  toFun f i j := f (finProdFinEquiv (i, j))
  invFun g k := Function.uncurry g (finProdFinEquiv.symm k)
  left_inv f := by funext k; exact congrArg f ((@finProdFinEquiv n m).apply_symm_apply k)
  right_inv g := by funext i j; simp

private def block : Cube 11 ↪ (Fin 7 → Fin 3) :=
  finTwoEquiv.symm.toEmbedding.arrowCongrRight.trans
    (finFunctionFinEquiv.toEmbedding.trans
      ((Fin.castLEEmb (show 2 ^ 11 ≤ 3 ^ 7 by decide)).trans
        finFunctionFinEquiv.symm.toEmbedding))

private def residue : Fin 3 ↪ Fin Params.v1Modulus where
  toFun i := if i = 2 then -1 else ⟨i.val, i.isLt.trans_le (by decide)⟩
  inj' := by intro i j; fin_cases i <;> fin_cases j <;> decide

private theorem short (i : Fin 3) : cabs (toZ (residue i)) ≤ 1 := by
  fin_cases i <;> decide

abbrev W := {w : Fin (2 ^ 19) → RqC Params.v1Modulus 64 // ∀ i, (w i).infNorm ≤ 1}

private def store : (Fin (2 ^ 19 * 64) → Fin 3) ↪ W where
  toFun f := ⟨fun i => RqC.ofFn fun j => residue (f (finProdFinEquiv (i, j))), by
    intro i
    rw [RqC.infNorm_eq, RqC.zcoeff_ofFn]
    exact Finset.sup_le fun j _ => short _⟩
  inj' := by
    intro x y eq
    apply (rows (2 ^ 19) 64 (Fin 3)).injective
    funext i j
    apply residue.injective
    simpa only [RqC.coeff_ofFn, rows, Equiv.coe_fn_mk] using congrArg (fun w : W => (w.val i).coeff j) eq

variable {Root Proof K : Type} [Field K] {nodes : Fin 17 ↪ K} {samples : Fin (32 * m + 1) ↪ K}

private def stateParts : Curve.State K m ↪ Cube 1 × (Fin m → K) × K where
  toFun s := (fun _ => s.isSome, s.getD (fun _ => 0, 0))
  inj' := by
    intro s t eq
    have tag := congrFun (congrArg Prod.fst eq) 0
    cases s <;> cases t <;> simp_all

private def state (fieldBits : K ↪ Cube 128) :
    Curve.State K m ↪ Cube (1 + (m * 128 + 128)) :=
  stateParts.trans (join (.refl _) (join
    (fieldBits.arrowCongrRight.trans (rows m 128 Bool).symm.toEmbedding) fieldBits))

private def receipt (V : Image) (encode : Point Root Proof ↪ Cube m) :
    Receipt Root Proof ↪ Cube (16 * m) :=
  let parts : Receipt Root Proof ↪ (Fin 16 → Point Root Proof) := {
    toFun := points V
    inj' := by
      intro r s eq
      have root : r.root = s.root := congrArg (fun p => p.1.2) (congrFun eq 0)
      have replies : r.replies = s.replies := funext fun i => congrArg Prod.snd (congrFun eq i)
      cases r
      cases s
      simp_all
  }
  parts.trans (encode.arrowCongrRight.trans (rows 16 m Bool).symm.toEmbedding)

private def certificate (P : Seal K m nodes samples) (fieldBits : K ↪ Cube 128)
    (rootBits : P.Root ↪ Cube (2 ^ 16)) (linkBits : P.Link ↪ Cube (2 ^ 16)) :
    P.Certificate ↪ Cube (2 ^ 16 + (2 ^ 16 + (128 + 2 ^ 16))) :=
  let parts : P.Certificate ↪ P.Root × P.Link × K × P.Link := {
    toFun := fun c => (c.root, c.fixed, c.value, c.opening)
    inj' := by rintro ⟨_, _, _, _⟩ ⟨_, _, _, _⟩; simp
  }
  parts.trans (join rootBits (join linkBits (join fieldBits linkBits)))

def packAt (V : Image) (P : Seal K m nodes samples) (encode : Point Root Proof ↪ Cube m)
    (fieldBits : K ↪ Cube 128) (rootBits : P.Root ↪ Cube (2 ^ 16))
    (linkBits : P.Link ↪ Cube (2 ^ 16)) (small : m ≤ 3 * 2 ^ 16) :
    ((Curve.State K m × Receipt Root Proof × P.Certificate) × (Fin (12000000) → Fin 3)) ↪ W :=
  let bits := join (state fieldBits) (join (receipt V encode) (certificate P fieldBits rootBits linkBits))
  let blocks := (2 ^ 19 * 64 - 12000000) / 7
  let padded := bits.trans (pad false (m := blocks * 11) (by unfold blocks; omega))
  let chunks := padded.trans (rows blocks 11 Bool).toEmbedding
  let trits := chunks.trans (block.arrowCongrRight.trans (rows blocks 7 (Fin 3)).symm.toEmbedding)
  (join trits (.refl _)).trans ((pad 0 (by unfold blocks; decide)).trans store)

noncomputable def pack (P : Seal K m nodes samples) (encode : Point Root Proof ↪ Cube m)
    (fieldBits : K ↪ Cube 128) (rootBits : P.Root ↪ Cube (2 ^ 16))
    (linkBits : P.Link ↪ Cube (2 ^ 16)) (small : m ≤ 3 * 2 ^ 16) :
    ((Curve.State K m × Receipt Root Proof × P.Certificate) × (Fin (12000000) → Fin 3)) ↪ W :=
  packAt 0 P encode fieldBits rootBits linkBits small

end ProtogaLattice.Akita.K30.Fresh.Arithmetic.Capacity

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Capacity.W
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Capacity.packAt
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Capacity.pack
