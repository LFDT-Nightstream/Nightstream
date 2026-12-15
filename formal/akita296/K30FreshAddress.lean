import K30FreshMask
import K30FreshEvidence

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Arithmetic.Address

open Exec Math

structure Codec (α : Type) (n : ℕ) where
  encode : α ↪ Cube n
  decode : Cube n → Option α
  decode_iff (i : Cube n) (p : α) : decode i = some p ↔ encode p = i

variable {α β : Type} {m n : ℕ}

private def codec (write : α → Cube n) (read : Cube n → Option α)
    (exactRead : ∀ i p, read i = some p ↔ write p = i) : Codec α n where
  encode := ⟨write, fun {p q} h => Option.some.inj
    (((exactRead _ p).mpr h).symm.trans ((exactRead _ q).mpr rfl))⟩
  decode := read
  decode_iff := exactRead

private def reindex (e : α ≃ β) (c : Codec β n) : Codec α n :=
  codec (fun a => c.encode (e a)) (fun i => (c.decode i).map e.symm) (by
    intro i a
    simp only [Option.map_eq_some_iff, e.symm_apply_eq, c.decode_iff, exists_eq_right])

private def splitBits (m n : ℕ) : Cube (m + n) ≃ Cube m × Cube n :=
  (finSumFinEquiv.symm.arrowCongr (Equiv.refl Bool)).trans
    (Equiv.sumArrowEquivProdArrow _ _ _)

private def pair (a : Codec α m) (b : Codec β n) : Codec (α × β) (m + n) :=
  let e := splitBits m n
  codec (fun p => e.symm (a.encode p.1, b.encode p.2))
    (fun i => (a.decode (e i).1).bind fun x => (b.decode (e i).2).map (x, ·)) (by
      rintro i ⟨x, y⟩
      simp only [Option.bind_eq_some_iff, Option.map_eq_some_iff,
        a.decode_iff, b.decode_iff, e.symm_apply_eq, Prod.ext_iff]
      simp)

private def collect (v : Fin m → Option α) : Option (Fin m → α) :=
  if h : ∀ j, (v j).isSome then some (fun j => (v j).get (h j)) else none

private theorem collect_iff (v : Fin m → Option α) (p : Fin m → α) :
    collect v = some p ↔ ∀ j, v j = some (p j) := by
  unfold collect
  split
  · rename_i h
    rw [Option.some.injEq, funext_iff]
    exact forall_congr' fun j => by rw [← Option.some_inj, Option.some_get]
  · rename_i h
    exact iff_of_false (by simp) (fun hv => h fun j => by simp [hv j])

private def vector (m : ℕ) (a : Codec α n) : Codec (Fin m → α) (m * n) :=
  let e : Cube (m * n) ≃ (Fin m → Cube n) :=
    (finProdFinEquiv.symm.arrowCongr (Equiv.refl Bool)).trans (Equiv.curry _ _ _)
  codec (fun p => e.symm (fun j => a.encode (p j)))
    (fun i => collect fun j => a.decode (e i j)) (by
      intro i p
      simp only [collect_iff, a.decode_iff, e.symm_apply_eq, funext_iff])

private def digits (n : ℕ) : Fin (2 ^ n) ≃ Cube n :=
  finFunctionFinEquiv.symm.trans ((Equiv.refl (Fin n)).arrowCongr finTwoEquiv)

private def bounded (h : m ≤ 2 ^ n) : Codec (Fin m) n :=
  let e := digits n
  codec (fun x => e (x.castLE h))
    (fun i => if lt : (e.symm i).val < m then some ⟨_, lt⟩ else none) (by
      intro i p
      rw [← e.eq_symm_apply]
      split
      · simp only [Option.some.injEq, Fin.ext_iff, Fin.val_castLE, eq_comm]
      · rename_i bad
        exact iff_of_false (by simp) (fun eq => bad (by rw [← eq]; exact p.isLt)))

private def padding (n : ℕ) : Codec Unit n :=
  codec (fun _ _ => false) (fun i => if ∀ j, i j = false then some () else none) (by
    rintro i ⟨⟩
    conv_rhs => rw [eq_comm, funext_iff]
    split
    · exact iff_of_true rfl (by assumption)
    · exact iff_of_false (by simp) (by assumption))

private def byte : Codec UInt8 8 :=
  reindex ⟨UInt8.toFin, UInt8.ofFin, fun _ => rfl, fun _ => rfl⟩ (bounded (by decide))

private def scope : Codec Scope 258 :=
  pair (vector 32 byte) (bounded (n := 2) (by decide))

private def residue : Codec (Fin Memory.fieldModulus) 64 :=
  bounded (by decide)

def fieldBits : Fq2 Memory.fieldModulus 2 ↪ Cube 128 :=
  (reindex (α := Fq2 Memory.fieldModulus 2)
    ⟨fun x => (x.re, x.im), fun x => ⟨x.1, x.2⟩, fun _ => rfl, fun _ => rfl⟩
    (pair residue residue)).encode

private def scalar : Codec F 64 :=
  reindex (ZMod.finEquiv Params.v1Modulus).toEquiv.symm residue

private noncomputable def image : Codec Image 69632 :=
  vector 17 (reindex (Nega.cf F 64).toEquiv (vector 64 scalar))

private def samples : Codec Samples 32768 := vector Height scalar

variable {Root Proof Link : Type}

private noncomputable def ticketWith {width : ℕ} (root : Codec Root 4096)
    (proof : Codec Proof 16384) (link : Codec Link width) (unused : ℕ) :=
  let header := pair image (pair scope (pair root (pair root link)))
  let reply := pair scalar (pair (pair samples samples) (pair proof proof))
  let padded := pair (pair header reply) (padding unused)
  reindex (Equiv.prodPUnit _).symm padded

noncomputable def ticket (root : Codec Root 4096) (proof : Codec Proof 16384)
    (link : Codec Link 16384) :
    Codec (PCS.Input Root Proof Link) (3 * 2 ^ 16) :=
  ticketWith root proof link 3774

noncomputable def nonceTicket (root : Codec Root 4096) (proof : Codec Proof 16384)
    (link : Codec Link 16384) :
    Codec (PCS.Input Root Proof (Fin (2 ^ 64) × Link)) (3 * 2 ^ 16) :=
  ticketWith root proof (pair (bounded (m := 2 ^ 64) (n := 64) le_rfl) link) 3710

end ProtogaLattice.Akita.K30.Fresh.Arithmetic.Address

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Address.Codec
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Address.Codec.encode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Address.Codec.decode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Address.Codec.decode_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Address.fieldBits
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Address.ticket
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Address.nonceTicket
