import DeliverySource
import SortPort

open compiler_delivery
open Aeneas Aeneas.Std Result ControlFlow
open CompressionTrace nightstream_fprime bounded_depth.expand

namespace Nightstream.CompilerStorage

private theorem scan {body : Usize → Result (ControlFlow Usize Usize)} {limit : Usize}
    (checked : Usize → Prop)
    (tick : ∀ i r, body i = .ok r → match r with
      | .done j => j = i
      | .cont j => j.val = i.val + 1 ∧ checked i)
    (run : loop body 0#usize = .ok limit) : ∀ i : Usize, i.val < limit.val → checked i := by
  apply PortSort.loopOfSuccess body
    (fun j => ∀ i : Usize, i.val < j.val → checked i)
    (fun j => ∀ i : Usize, i.val < j.val → checked i) _ 0#usize limit (by simp) run
  intro i r prev step
  have h := tick i r step
  cases r with
  | done j => exact h ▸ prev
  | cont j =>
    intro k hk
    obtain ⟨advance, cell⟩ := h
    by_cases past : k.val < i.val
    · exact prev k past
    · have e : k = i := UScalar.eq_of_val_eq (by omega)
      exact e ▸ cell

private theorem readCell {α : Type} {s : Slice α} {i : Usize} {a : α}
    (h : s.index_usize i = .ok a) : s.val[i.val]? = some a := by
  unfold Slice.index_usize at h
  cases eq : s.val[i.val]? <;> simp_all

private theorem cells {a c : Slice U32} {b d : Slice U64} {last : Usize}
    (run : same_port_loop a b c d a.len 0#usize = .ok last) :
    ∀ i : Usize, i.val < last.val → a.val[i.val]? = c.val[i.val]? ∧ b.val[i.val]? = d.val[i.val]? := by
  refine scan (fun i => a.val[i.val]? = c.val[i.val]? ∧ b.val[i.val]? = d.val[i.val]?) ?_ run
  intro i outcome step
  change same_port_loop.body a b c d a.len i = .ok outcome at step
  unfold same_port_loop.body at step
  split at step
  · rename_i inside
    obtain ⟨ac, ha, step⟩ := returned step
    obtain ⟨cc, hc, step⟩ := returned step
    split at step
    · cases Result.ok.injEq.mp step
      rfl
    · rename_i cols
      obtain ⟨bc, hb, step⟩ := returned step
      simp only [neo_math.field.Fq.canonical_word, bind_ok] at step
      obtain ⟨dc, hd, step⟩ := returned step
      split at step
      · cases Result.ok.injEq.mp step
        rfl
      · rename_i vals
        simp only [lift, bind_ok] at step
        cases Result.ok.injEq.mp step
        have cEq : ac = cc := UScalar.eq_of_val_eq (by simpa using cols)
        have vEq : bc = dc := UScalar.eq_of_val_eq (by simpa using vals)
        exact ⟨sliceNextIndex a i inside, by rw [readCell ha, readCell hc, cEq],
          by rw [readCell hb, readCell hd, vEq]⟩
  · cases Result.ok.injEq.mp step
    rfl

private theorem wordsEq {α : Type} {a b : Slice α} (sameSize : a.val.length = b.val.length)
    (same : ∀ i : Usize, i.val < a.val.length → a.val[i.val]? = b.val[i.val]?) : a = b := by
  apply (Slice.eq_iff a b).2
  apply List.ext_getElem?
  intro i
  by_cases room : i < a.val.length
  · let j := Usize.ofNatCore i (by rw [← UScalar.size]; exact Nat.lt_trans room a.len.hSize)
    simpa [j, Usize.ofNatCore_val_eq] using same j (by simpa [j, Usize.ofNatCore_val_eq] using room)
  · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]

theorem samePort {left right : Slice U32 × Slice U64}
    (run : same_port left right = .ok true) : left = right := by
  obtain ⟨a,b⟩ := left
  obtain ⟨c,d⟩ := right
  change (if a.len != c.len then .ok false else if a.len != b.len then .ok false else
    if a.len != d.len then .ok false else do
      let last ← same_port_loop a b c d a.len 0#usize
      Result.ok (decide (last = a.len))) = .ok true at run
  split at run
  · cases Result.ok.injEq.mp run
  rename_i sizeC
  split at run
  · cases Result.ok.injEq.mp run
  rename_i sizeB
  split at run
  · cases Result.ok.injEq.mp run
  rename_i sizeD
  obtain ⟨last, loopRun, finish⟩ := returned run
  have eq : last = a.len := by simpa using (Result.ok.injEq.mp finish)
  subst last
  have cc : a.val.length = c.val.length := by simpa [Slice.len] using sizeC
  have bb : a.val.length = b.val.length := by simpa [Slice.len] using sizeB
  have dd : a.val.length = d.val.length := by simpa [Slice.len] using sizeD
  have checked := cells loopRun
  have cols : a = c := wordsEq cc fun i hi => (checked i hi).1
  have values : b = d := wordsEq (bb.symm.trans dd) fun i hi =>
    (checked i (by change i.val < a.val.length; rwa [bb])).2
  exact Prod.ext cols values

def readPort (r : PlanRows) (i : Usize) : Result (Slice U32 × Slice U64) :=
  match r.shared_ports with
  | none => offset_port i r.offsets.deref r.columns.deref r.coefficients.deref
  | some (ps,_) => shared_port i ps r.columns.deref r.coefficients.deref

def portCount (r : PlanRows) : Nat :=
  match r.shared_ports with
  | none => r.offsets.val.length - 1
  | some (ps, _) => ps.val.length

private def install (source : PlanRows) (s : SharedRows) : PlanRows :=
  { source with
    offsets := alloc.vec.Vec.new Usize
    columns := s.columns
    coefficients := s.coefficients
    shared_ports := some (s.ports, source.columns.len) }

private theorem onePort {source : PlanRows} {shared : SharedRows} {i : Usize}
    (unshared : source.shared_ports = none) (checked : same_port_at i source shared = .ok true) :
    readPort source i = readPort (install source shared) i := by
  unfold same_port_at at checked
  obtain ⟨old, original, checked⟩ := CompressionTrace.returned checked
  obtain ⟨new, candidate, checked⟩ := CompressionTrace.returned checked
  have equal := samePort checked
  simp only [readPort, unshared, install]
  rw [original, candidate, equal]

private theorem ports {source : PlanRows} {shared : SharedRows} {limit : Usize}
    (unshared : source.shared_ports = none) (checked : same_ports limit source shared = .ok true) :
    ∀ i : Usize, i.val < limit.val → readPort source i = readPort (install source shared) i := by
  unfold same_ports at checked
  obtain ⟨stop, walked, complete⟩ := returned checked
  have last : stop = limit := by simpa using Result.ok.injEq.mp complete
  subst stop
  refine scan (fun i => readPort source i = readPort (install source shared) i) ?_ walked
  intro i outcome step
  change same_ports_loop.body limit source shared i = .ok outcome at step
  unfold same_ports_loop.body at step
  split at step
  · rename_i room
    obtain ⟨ok, test, step⟩ := returned step
    cases ok with
    | false =>
      cases Result.ok.injEq.mp step
      rfl
    | true =>
      simp only [↓reduceIte, lift, bind_ok] at step
      cases Result.ok.injEq.mp step
      refine ⟨?_,onePort unshared test⟩
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      · rfl
      · have cap := limit.hSize
        change i.val < limit.val at room
        change i.val + 1 < _
        omega
  · cases Result.ok.injEq.mp step
    rfl

structure Preserves (source result : PlanRows) : Prop where
  ordinary : result.ordinary = source.ordinary
  pieces : result.piece_ranges = source.piece_ranges
  rings : result.rings = source.rings
  count : portCount result = portCount source
  port : ∀ i : Usize, i.val < portCount source → readPort result i = readPort source i

private theorem unchanged (r : PlanRows) : Preserves r r :=
  ⟨rfl,rfl,rfl,rfl,fun _ _ => rfl⟩

theorem compacted {source result : PlanRows}
    (run : PlanRows.shrink_to_fit source = .ok result) : Preserves source result := by
  unfold PlanRows.shrink_to_fit at run
  obtain ⟨proposal, _, run⟩ := returned run
  cases proposal with
  | none =>
    cases Result.ok.injEq.mp run
    exact unchanged _
  | some shared =>
    cases src : source.shared_ports with
    | some s =>
      simp only [src, core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, bind_ok] at run
      rw [← src] at run
      cases Result.ok.injEq.mp run
      exact unchanged _
    | none =>
      simp only [src, core.option.Option.is_none, Option.isNone_none, ↓reduceIte, alloc.vec.Vec.is_empty,
        lift, bind_ok] at run
      split at run
      · simp only [bind_ok, ← src] at run
        cases Result.ok.injEq.mp run
        exact unchanged _
      rename_i nonempty
      split at run
      · rename_i length
        obtain ⟨fields,chosen,run⟩ := returned run
        obtain ⟨matchResult, check, chosen⟩ := returned chosen
        cases matchResult with
        | false =>
          cases Result.ok.injEq.mp chosen
          rw [← src] at run
          cases Result.ok.injEq.mp run
          exact unchanged _
        | true =>
          cases Result.ok.injEq.mp chosen
          cases Result.ok.injEq.mp run
          have positive : 0 < source.offsets.val.length := by
            change ¬ decide (source.offsets.val.length = 0) = true at nonempty
            simpa using (Nat.pos_of_ne_zero (by simpa using nonempty) : 0 < source.offsets.val.length)
          have size : shared.ports.val.length = source.offsets.val.length - 1 := by
            have sizes := congrArg UScalar.val length
            rw [Usize.wrapping_sub_val_eq] at sizes
            have bound := source.offsets.len.hSize
            change source.offsets.val.length < UScalar.size .Usize at bound
            change (source.offsets.val.length + (UScalar.size .Usize - 1)) % _ = shared.ports.val.length at sizes
            rw [show source.offsets.val.length + (UScalar.size .Usize - 1) =
              source.offsets.val.length - 1 + UScalar.size .Usize by omega,
              Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)] at sizes
            exact sizes.symm
          refine ⟨rfl,rfl,rfl,?_,?_⟩
          · simpa only [portCount,src] using size
          · intro i hi
            have bound : i.val < shared.ports.val.length := by simpa only [size,portCount,src] using hi
            exact (ports src check i bound).symm
      · simp only [bind_ok, ← src] at run
        cases Result.ok.injEq.mp run
        exact unchanged _

open Lean Elab Command in
run_cmd do
  let base := [``propext, ``Classical.choice, ``Quot.sound]
  for (thm, external) in [(``samePort, []), (``compacted, [``PlanRows.sharing_plan])] do
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter fun dep => !(base ++ external).contains dep
    unless extra.isEmpty do throwError "{thm} has unexpected axiom dependencies {extra}"

end Nightstream.CompilerStorage
