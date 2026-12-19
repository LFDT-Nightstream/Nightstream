import ProtogaLattice.Proofs.Compression.Batch.Protocol
import ProtogaLattice.Proofs.Compression.Batch.Trace

/-! # Fixed-width fields, products and indexed arrays for the affine batch header -/

namespace ProtogaLattice.RoK.Batch

structure BitCodec (α : Type) (size : ℕ) where
  write : α → Fin size → Bool
  read : (Fin size → Bool) → α
  roundtrip : Function.LeftInverse read write

namespace BitCodec

variable {α β ι : Type} {a b n : ℕ}

def map (c : BitCodec β b) (into : α → β) (back : β → α) (ok : Function.LeftInverse back into) :
    BitCodec α b where
  write x := c.write (into x)
  read v := back (c.read v)
  roundtrip x := (congrArg back (c.roundtrip (into x))).trans (ok x)

def pad (c : BitCodec α a) (le : a ≤ b) : BitCodec α b where
  write x i := if h : i.val < a then c.write x ⟨i.val,h⟩ else false
  read v := c.read (fun i => v (Fin.castLE le i))
  roundtrip x := by
    simp only [Fin.val_castLE,Fin.isLt,↓reduceDIte,Fin.eta]
    exact c.roundtrip x

def pair (c : BitCodec α a) (d : BitCodec β b) : BitCodec (α × β) (a+b) where
  write z := Fin.append (c.write z.1) (d.write z.2)
  read v := (c.read (fun i => v (Fin.castAdd b i)),d.read (fun j => v (Fin.natAdd a j)))
  roundtrip z := by
    simp only [Fin.append_left,Fin.append_right]
    exact Prod.ext (c.roundtrip z.1) (d.roundtrip z.2)

def dependent {t : ι → Type} (order : ι ≃ Fin n) (c : ∀ i, BitCodec (t i) a) :
    BitCodec ((i : ι) → t i) (n*a) where
  write f j :=
    let p := finProdFinEquiv.symm j
    let i := order.symm p.1
    (c i).write (f i) p.2
  read v i := (c i).read (fun j => v (finProdFinEquiv (order i,j)))
  roundtrip f := by
    funext i
    refine Eq.trans (congrArg (c i).read ?_) ((c i).roundtrip (f i))
    funext j
    let g (k : ι) (u : Fin a) := (c k).write (f k) u
    change g (order.symm (finProdFinEquiv.symm (finProdFinEquiv (order i,j))).1)
      (finProdFinEquiv.symm (finProdFinEquiv (order i,j))).2 = g i j
    rw [Equiv.symm_apply_apply,Equiv.symm_apply_apply]

def array (c : BitCodec α a) (n : ℕ) : BitCodec (Fin n → α) (n*a) :=
  dependent (t := fun _ => α) (Equiv.refl _) (fun _ => c)

def binary (n : ℕ) : (Fin n → Bool) ≃ Fin (2^n) :=
  ((Equiv.refl _).arrowCongr finTwoEquiv.symm).trans finFunctionFinEquiv

def fin (n : ℕ) : BitCodec (Fin (2^n)) n :=
  ⟨(binary n).symm,binary n,(binary n).apply_symm_apply⟩

def bounded [NeZero a] (h : a ≤ 2^n) : BitCodec (Fin a) n :=
  (fin n).map (Fin.castLE h) (fun i => Fin.ofNat a i.val) fun i =>
    Fin.ext (Nat.mod_eq_of_lt i.isLt)

end BitCodec
end ProtogaLattice.RoK.Batch
