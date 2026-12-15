import K30FreshReadings

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Arithmetic.Fields

open Exec Exec.Circuit Exec.IVC.AdaptiveFoldGame Protocols.IVC
attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

private def trits : Fin Q ↪ (Fin 50 → Fin 3) :=
  (Fin.castLEEmb (show Q ≤ 3 ^ 50 by decide)).trans finFunctionFinEquiv.symm.toEmbedding

variable (a : Application) (seed : List UInt8)

private def columns (i : Input (a.lane seed).types) : Env Q :=
  (laneInSlot (a.lane seed)).coord (laneInputVals (a.lane seed) i 0 0 0)

private theorem width : (laneInSlot (a.lane seed)).width = 3843 :=
  laneInSlot_width_v1 a.room seed a.block a.spans

def encode (i : Input (a.lane seed).types) (k : Fin 2000000) : Fin 3 :=
  let p := (@finProdFinEquiv 40000 50).symm k
  if p.1.val < 3843 then trits (columns a seed i p.1.val) p.2 else 0

theorem injective (i j : Input (a.lane seed).types)
    (hi : i.iteration + 1 < Q) (hj : j.iteration + 1 < Q)
    (w : i.witness = j.witness) (eq : encode a seed i = encode a seed j) : i = j := by
  have same : ∀ c < (laneInSlot (a.lane seed)).width, columns a seed i c = columns a seed j c := by
    rw [width]
    intro c hc
    apply trits.injective
    funext d
    let row : Fin 40000 := ⟨c, by omega⟩
    simpa only [encode, Equiv.symm_apply_apply, row, ite_eq_left hc] using
      congrFun eq (finProdFinEquiv (row, d))
  have left := (laneInputForms_eval (a.lane seed) i 0 0 0 (columns a seed i)
    (fun _ _ => rfl) (Nat.lt_of_succ_lt hi)).1
  have right := (laneInputForms_eval (a.lane seed) j 0 0 0 (columns a seed i)
    same (Nat.lt_of_succ_lt hj)).1
  rw [w] at left
  exact left.symm.trans right

end ProtogaLattice.Akita.K30.Fresh.Arithmetic.Fields

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Fields.encode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Fields.injective
