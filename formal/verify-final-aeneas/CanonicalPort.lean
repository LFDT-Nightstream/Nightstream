import PortRows
import NightstreamFPrime.Export.BoundedDepth.ReferenceBlock

open compiler_delivery
open Aeneas Aeneas.Std
open nightstream_fprime.bounded_depth.expand
open NightstreamFPrime.Spec
open NightstreamFPrime.Export.BoundedDepth
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.CanonicalPort

private abbrev Form := ReferenceBlock.Form

private def indicator (key col : Nat) : F := if col = key then 1 else 0

private theorem member {out : Form} (sort : out.Pairwise fun a b => a.1 < b.1)
    (nonzero : ∀ e ∈ out, e.2 ≠ 0) (k : Nat) (v : F) :
    (k,v) ∈ out ↔ v ≠ 0 ∧ v = ReferenceSbox.dot out (indicator k) := by
  induction out with
  | nil => simp [ReferenceSbox.dot]
  | cons head tail ih =>
    obtain ⟨c,w⟩ := head
    obtain ⟨lower, sort⟩ := List.pairwise_cons.mp sort
    have tailNZ : ∀ e ∈ tail, e.2 ≠ 0 := fun e he => nonzero _ (List.mem_cons_of_mem _ he)
    have headNZ := nonzero _ List.mem_cons_self
    by_cases eq : c = k
    · subst c
      have missing : (k,v) ∉ tail := fun h => Nat.lt_irrefl k (lower _ h)
      have zero : ReferenceSbox.dot tail (indicator k) = 0 := by
        apply List.sum_eq_zero
        intro term h
        obtain ⟨⟨l,u⟩, member, rfl⟩ := List.mem_map.mp h
        have ne : l ≠ k := Nat.ne_of_gt (lower _ member)
        simp [indicator,ne]
      change (k,v) ∈ (k,w) :: tail ↔ v ≠ 0 ∧
        v = w * indicator k k + ReferenceSbox.dot tail (indicator k)
      simp [missing,zero,indicator]
      rintro rfl
      exact headNZ
    · change (k,v) ∈ (c,w) :: tail ↔ v ≠ 0 ∧
        v = w * indicator k c + ReferenceSbox.dot tail (indicator k)
      simpa [indicator,eq,Ne.symm eq] using ih sort tailNZ

private theorem unique {source out : Form} (sort : out.Pairwise fun a b => a.1 < b.1)
    (nonzero : ∀ e ∈ out, e.2 ≠ 0)
    (equal : ∀ w, ReferenceSbox.dot out w = ReferenceSbox.dot source w) :
    out = ReferenceBlock.normalize source := by
  have sort' := ReferenceBlock.normalize_sorted source
  have nodup {xs : Form} (h : xs.Pairwise fun a b => a.1 < b.1) : xs.Nodup :=
    h.imp fun {a b} lt same => (Nat.ne_of_lt lt) (congrArg Prod.fst same)
  apply List.Perm.eq_of_pairwise (fun a b _ _ h k => (Nat.lt_asymm h k).elim) sort sort'
  apply (List.perm_ext_iff_of_nodup (nodup sort) (nodup sort')).2
  rintro ⟨k,v⟩
  rw [member sort nonzero, ReferenceBlock.normalize_mem, equal]
  rfl

def input (xs : List (Usize × U64)) : Form :=
  xs.map fun (col,v) => (col.val,(v.val : F))

def appended (before after : Builder) : Form :=
  (((after.rows.columns.val.drop before.rows.columns.val.length).zip
    (after.rows.coefficients.val.drop before.rows.coefficients.val.length)).map
    fun (c,v) => (c.val,(v.val : F)))

theorem finishPort {b result : Builder} (size : b.rows.columns.val.length = b.rows.coefficients.val.length)
    (valid : ∀ e ∈ b.port.val, e.1.val < 2^32 ∧ e.2.val < fieldModulus)
    (run : Builder.end_port b = .ok result) :
    appended b result = ReferenceBlock.normalize (input b.port.val) := by
  obtain ⟨data,cols,vals,sort,canon⟩ := PortRows.finishPortCanonical size valid run
  obtain ⟨cc,vv,colRun,valRun,_,weighted⟩ := PortRows.finishPortStorage size valid run
  have cEq : cc = data.map Prod.fst := List.append_cancel_left (colRun.symm.trans cols)
  have vEq : vv = data.map Prod.snd := List.append_cancel_left (valRun.symm.trans vals)
  have out : appended b result = data.map (fun t => (t.1.val,(t.2.val : F))) := by
    simp [appended, cols, vals, List.zip_map']
  rw [out]
  apply unique
  · simpa [List.pairwise_map] using sort
  · intro t h
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp h
    obtain ⟨nz,small⟩ := canon x hx
    intro zero
    have val := congrArg Fin.val zero
    change x.2.val % fieldModulus = 0 at val
    exact nz ((Nat.mod_eq_of_lt small).symm.trans val)
  · intro w
    simpa [input, ReferenceSbox.dot, PortRows.suffix, PortRows.input, cEq,vEq,
      List.zip_map',List.map_map,Function.comp_def,mul_comm] using weighted w

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound,
    ``compiler_delivery.std.collections.hash.map.HashMap, ``compiler_delivery.std.hash.random.RandomState]
  let deps ← liftCoreM <| collectAxioms ``finishPort
  let extra := deps.toList.filter fun dep => !allowed.contains dep
  unless extra.isEmpty do throwError "finishPort has unexpected axiom dependencies {extra}"

end Nightstream.CanonicalPort
