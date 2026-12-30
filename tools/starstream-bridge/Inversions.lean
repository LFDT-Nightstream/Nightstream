import Headers

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace
open Circuit (RowsHold)

namespace JointBridge.Ports

open private Pin Line Equation Values gate writes fired switches witness from BindingModel
open private activeLine activeLine_eq_bit from Headers

private def Ordered (cat : List MemorySpec) (z : Values) (slots : List (List Nat)) : Prop :=
  slots.Pairwise fun earlier later => ∀ i ∈ earlier, ∀ j ∈ later,
    ∀ e ∈ rankEvent cat (witness z) i, ∀ f ∈ rankEvent cat (witness z) j,
      e.Dependent f → i ≤ j

variable {cat : List MemorySpec} {z : Values} {pin : Nat → Pin}

private def obstructs (pin : Nat → Pin) (j i : Nat) : Bool :=
  decide (j < i) && (pin i).1 == (pin j).1 && (writes (pin i) || writes (pin j))

private theorem active_gate (p : Pin) (z : Values) :
    active (witness z) (.when (gate p)) = fired z p := by
  apply Bool.eq_iff_iff.mpr
  simp [active, witness, fired, Fin.ext_iff, Nat.mod_eq_of_lt (show 1 < Memory.fieldModulus by decide)]

private theorem ordered_pair_iff {i j : Nat}
    (hi : (rankedPorts cat)[i]? = some (pin i) ∧ (pin i).2.activation = .when (gate (pin i)))
    (hj : (rankedPorts cat)[j]? = some (pin j) ∧ (pin j).2.activation = .when (gate (pin j))) :
    (∀ e ∈ rankEvent cat (witness z) i, ∀ f ∈ rankEvent cat (witness z) j,
      e.Dependent f → i ≤ j) ↔
      fired z (pin j) → obstructs pin j i → ¬ fired z (pin i) := by
  simp only [rankEvent, hi.1, hj.1, Option.bind_some, portEvent, hi.2, hj.2, active_gate]
  cases fi : fired z (pin i) <;> cases fj : fired z (pin j) <;> simp
  cases ki : (pin i).2.portKind <;> cases kj : (pin j).2.portKind <;>
    simp [obstructs, writes, ki, kj, Event.Dependent, Event.isWrite, Event.memory] <;> grind

private def inversionRow (pin : Nat → Pin) (j : Nat) (rs : List Nat) : List Equation :=
  if rs.isEmpty then [] else [.product (.var (gate (pin j))) (activeLine pin rs) 0]

private def scanInversions (pin : Nat → Pin) (prior : List Nat) : List (List Nat) → List Equation
  | [] => []
  | slot :: rest =>
    (slot.flatMap fun j => inversionRow pin j (prior.filter (obstructs pin j))) ++
      scanInversions pin (prior ++ slot) rest

private def inversionRows (pin : Nat → Pin) (slots : List (List Nat)) : List Equation :=
  scanInversions pin [] slots

private theorem inversionRow_iff {j : Nat} {rs : List Nat}
    (bit : z (gate (pin j)) = 0 ∨ z (gate (pin j)) = 1)
    (bits : switches z pin rs) (bound : rs.length < Params.v1Modulus) :
    RowsHold z (inversionRow pin j rs) ↔
      (fired z (pin j) → ∀ i ∈ rs, ¬ fired z (pin i)) := by
  have count := activeLine_eq_bit bits bound false
  change (activeLine pin rs).eval z = 0 ↔ (rs.filter fun i => fired z (pin i)).length = 0 at count
  rw [List.length_eq_zero_iff, List.filter_eq_nil_iff] at count
  cases rs with
  | nil => simp [inversionRow]
  | cons i rs =>
    rcases bit with h | h <;>
      simp [inversionRow, Circuit.Row.product_holds, h, fired, count]

private theorem scanInversions_iff {slots : List (List Nat)} {prior : List Nat}
    (bits : switches z pin (prior ++ slots.flatten))
    (bound : (prior ++ slots.flatten).length < Params.v1Modulus)
    (pins : ∀ i ∈ prior ++ slots.flatten, (rankedPorts cat)[i]? = some (pin i) ∧
      (pin i).2.activation = .when (gate (pin i))) :
    RowsHold z (scanInversions pin prior slots) ↔ Ordered cat z (prior :: slots) := by
  induction slots generalizing prior with
  | nil => simp [scanInversions, Ordered]
  | cons slot rest ih =>
    rw [List.flatten_cons, ← List.append_assoc] at bits bound pins
    rw [scanInversions, Circuit.rowsHold_append, ih bits bound pins]
    have here : RowsHold z (slot.flatMap fun j =>
        inversionRow pin j (prior.filter (obstructs pin j))) ↔
        ∀ i ∈ prior, ∀ j ∈ slot, ∀ e ∈ rankEvent cat (witness z) i,
          ∀ f ∈ rankEvent cat (witness z) j, e.Dependent f → i ≤ j := by
      rw [RowsHold, List.forall_mem_flatMap]
      simp only [switches, List.forall_mem_append] at bits pins
      have small : prior.length < Params.v1Modulus := by
        simp only [List.length_append] at bound
        omega
      have holds (j : Nat) (hj : j ∈ slot) :=
        inversionRow_iff (bits.1.2 j hj)
          (fun i hi => bits.1.1 i (List.mem_filter.mp hi).1)
          (lt_of_le_of_lt (List.length_filter_le (obstructs pin j) prior) small)
      constructor
      · intro h i hi j hj
        exact (ordered_pair_iff (pins.1.1 i hi) (pins.1.2 j hj)).mpr fun firedJ inv =>
          (holds j hj).mp (h j hj) firedJ i (List.mem_filter.mpr ⟨hi, inv⟩)
      · intro h j hj
        apply (holds j hj).mpr
        intro firedJ i hi
        obtain ⟨hi, inv⟩ := List.mem_filter.mp hi
        exact (ordered_pair_iff (pins.1.1 i hi) (pins.1.2 j hj)).mp (h i hi j hj) firedJ inv
    rw [here]
    simp only [Ordered, List.pairwise_cons, List.forall_mem_cons, List.forall_mem_append, forall_and]
    tauto

private theorem inversions_iff {slots : List (List Nat)} (bits : switches z pin slots.flatten)
    (bound : slots.flatten.length < Params.v1Modulus)
    (pins : ∀ i ∈ slots.flatten, (rankedPorts cat)[i]? = some (pin i) ∧
      (pin i).2.activation = .when (gate (pin i))) :
    RowsHold z (inversionRows pin slots) ↔ Ordered cat z slots := by
  simpa [inversionRows, Ordered, List.pairwise_cons] using
    (scanInversions_iff (cat := cat) (z := z) (prior := []) (slots := slots) (pin := pin)
      bits bound pins)

#print axioms inversions_iff

end JointBridge.Ports
