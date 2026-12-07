import ProtogaLattice.Spec.IVC.Compiler.CCS

/-!
# Sparse output size of the HyperNova Definition 12 structure encoder
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS

open Circuit LaneBlockCompiler

theorem flatMap_bound {α β : Type} (xs : List α) (f : α → List β) (b : ℕ)
    (h : ∀ x ∈ xs, (f x).length ≤ b) : (xs.flatMap f).length ≤ b * xs.length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have head := h x (List.mem_cons_self ..)
    have tail := ih fun y hy => h y (List.mem_cons_of_mem _ hy)
    simp only [List.flatMap_cons, List.length_append, List.length_cons, Nat.mul_add, Nat.mul_one]
    omega

theorem cells_bound {n M : ℕ} (f : Lin Params.v1Modulus) (i : Fin n) :
    (f.cells (M := M) i).length ≤ f.terms.length + 1 := by
  unfold Lin.cells
  apply (List.length_filterMap_le _ _).trans
  unfold Lin.cols
  apply (List.length_filterMap_le _ _).trans
  rw [List.length_mergeSort]
  simpa only [List.length_cons, List.length_map] using (List.dedup_sublist (0 :: f.terms.map Prod.fst)).length_le

def component (l : Fin 4) (r : Row Params.v1Modulus) : Lin Params.v1Modulus :=
  ![r.a,r.b,r.c,r.s] l

theorem terms_bound (p : Program) (r : Row Params.v1Modulus) (hr : r ∈ (block p).rows) (l : Fin 4) :
    (component l r).terms.length ≤ 3 := by
  rcases List.mem_append.mp hr with hg | ho
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hg
    change (component l (gateRow (4 + p.advice) j.val p.gates[j])).terms.length ≤ 3
    cases p.gates[j] <;> fin_cases l <;> exact of_decide_eq_true rfl
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp ho
    fin_cases l <;> exact of_decide_eq_true rfl

theorem arithmetic_cells (p : Program) (l : Fin 4) :
    ((arithmetic p).mats l).length ≤ 4 * (p.gates.length + 4) := by
  have eq : (arithmetic p).mats l = linRows 0 ((block p).rows.map (component l)) := by
    fin_cases l <;> rfl
  rw [eq, linRows, ← block_rows]
  have h := flatMap_bound (((block p).rows.map (component l)).zipIdx 0)
    (fun (x : Lin Params.v1Modulus × ℕ) => if h : x.2 < rows p then
      x.1.cells (M := columns p) ⟨x.2,h⟩ else []) 4
  simp only [List.length_zipIdx, List.length_map] at h
  apply h
  rintro ⟨f,i⟩ hf
  obtain ⟨r,hr,rfl⟩ := List.mem_map.mp (List.fst_mem_of_mem_zipIdx hf)
  split
  · exact (cells_bound (component l r) _).trans (Nat.succ_le_succ (terms_bound p r hr l))
  · simp

theorem system_cells (p : Program) (l : Fin 4) :
    ((system p).mats l).length ≤ 4 * (p.gates.length + 4) + (if l = 0 then p.words.length else 0) := by
  have h := arithmetic_cells p l
  by_cases hl : l = 0
  · subst l; simpa only [system, ite_true, List.length_append, List.length_ofFn, add_le_add_iff_right] using h
  · simpa only [system, ite_eq_right hl, Nat.add_zero] using h

theorem structure_words_bound (p : Source) :
    (ccsWords (shape p).ccs).length ≤ 57 * p.val.gates.length + 235 := by
  let C := (system p.val)
  let matrixWords (l : Fin 4) := (C.mats l).length ::
    (C.mats l).flatMap (fun c => [c.row.val, c.col.val, c.val.val])
  have sizes (l : Fin 4) : (matrixWords l).length ≤
      1 + 3 * (4 * (p.val.gates.length + 4) + if l = 0 then p.val.words.length else 0) := by
    have h := flatMap_bound (C.mats l) (fun c => [c.row.val,c.col.val,c.val.val]) 3
      (fun _ _ => le_rfl)
    have m : (C.mats l).length ≤ _ := system_cells p.val l
    change _ + 1 ≤ _
    omega
  have m0 := sizes 0
  have m1 := sizes 1
  have m2 := sizes 2
  have m3 := sizes 3
  simp only [ite_true, ite_eq_right (by decide : (1 : Fin 4) ≠ 0),
    ite_eq_right (by decide : (2 : Fin 4) ≠ 0), ite_eq_right (by decide : (3 : Fin 4) ≠ 0),
    Nat.add_zero] at m0 m1 m2 m3
  have words := words_fit p.val
  unfold start rows at words
  change ([_ ,_ ,4,3] ++ _ ++ (List.finRange 4).flatMap matrixWords ++ [4]).length ≤ _
  rw [show List.finRange 4 = [0,1,2,3] from rfl]
  simp only [List.length_append, List.flatMap_cons, List.flatMap_nil, List.length_cons, List.length_nil]
  change 4 + 16 + ((matrixWords 0).length + ((matrixWords 1).length +
    ((matrixWords 2).length + ((matrixWords 3).length + 0)))) + 1 ≤ _
  omega

theorem word_magnitude (p : Source) (w : ℕ) (hw : w ∈ ccsWords (shape p).ccs) :
    w < Params.v1Modulus + p.val.advice + 16 * p.val.gates.length + 64 := by
  let C := system p.val
  have qpos : 8 < Params.v1Modulus := by decide
  change w ∈ [rows p.val, columns p.val, 4, 3] ++
    ([(1, [0,1]),(-1,[2]),(1,[3,3,3,3,3,3,3])] : List (F × List (Fin 4))).flatMap
      (fun t => t.1.val :: t.2.length :: t.2.map Fin.val) ++
    (List.finRange 4).flatMap (fun l => (C.mats l).length ::
      (C.mats l).flatMap fun c => [c.row.val,c.col.val,c.val.val]) ++ [4] at hw
  simp only [List.mem_append] at hw
  rcases hw with ((hh | ht) | hm) | hl
  · simp only [List.mem_cons, List.not_mem_nil, or_false, rows, columns_eq] at hh
    omega
  · obtain ⟨⟨v,ls⟩, he, h⟩ := List.mem_flatMap.mp ht
    simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at he
    simp only [List.mem_cons, List.mem_map] at h
    rcases h with rfl | rfl | ⟨i,_,rfl⟩
    · have := v.isLt; omega
    · rcases he with ⟨_,rfl⟩ | ⟨_,rfl⟩ | ⟨_,rfl⟩ <;> simp only [List.length_cons, List.length_nil] <;> omega
    · have := i.isLt; omega
  · obtain ⟨l, _, h⟩ := List.mem_flatMap.mp hm
    rcases List.mem_cons.mp h with rfl | hc
    · have m := system_cells p.val l
      have words := words_fit p.val
      unfold rows start at words
      change ((system p.val).mats l).length < _
      split at m <;> omega
    · obtain ⟨c, _, h⟩ := List.mem_flatMap.mp hc
      simp only [List.mem_cons, List.not_mem_nil, or_false] at h
      have row := c.row.isLt
      have col := c.col.isLt
      have val := c.val.isLt
      unfold rows at row
      change c.col.val < 9 + (p.val.advice + p.val.gates.length) at col
      omega
  · simp only [List.mem_singleton] at hl
    omega

theorem gates_le_words (p : Program) : p.gates.length ≤ p.words.length := by
  have h (gs : List Gate) : gs.length ≤ (gs.flatMap Gate.words).length := by
    induction gs with
    | nil => rfl
    | cons g gs ih =>
      cases g <;> simp only [List.flatMap_cons, Gate.words, List.length_append, List.length_cons,
        List.length_nil] <;> omega
  have := h p.gates
  simp only [Program.words, List.length_cons, List.length_append]
  omega

theorem words_le_bits (ws : List ℕ) : ws.length ≤ (bits ws).length := by
  induction ws with
  | nil => rfl
  | cons x xs ih =>
    change _ ≤ (_ ++ [44] ++ bits xs).length
    simp only [List.length_cons, List.length_append]
    omega

theorem structure_bytes_bound (p : Source) :
    let n := (bits p.val.words).length
    (shapeBytes (shape p)).length ≤ (n + 67) * (57 * n + 235) := by
  let n := (bits p.val.words).length
  have gn : p.val.gates.length ≤ n := (gates_le_words p.val).trans (words_le_bits _)
  have sub := (List.singleton_sublist.mpr (show p.val.advice ∈ p.val.words by
    unfold Program.words; simp)).flatMap (fun k => (Nat.toDigits 2 k).map (fun c => c.toNat.toUInt8) ++ [44])
  have an := sub.length_le
  change (bits [p.val.advice]).length ≤ n at an
  simp only [bits, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.length_append,
    List.length_map, List.length_singleton] at an
  have a := (Nat.length_toDigits_le_iff (n := p.val.advice) (by decide : 1 < 2) (by omega : 0 < n)).mp (by omega)
  have powN := Nat.lt_two_pow_self (n := n)
  have q : Params.v1Modulus < 2^64 := by decide
  have bounded (w : ℕ) (hw : w ∈ ccsWords (shape p).ccs) :
      (Nat.toDigits 2 w).length ≤ n + 66 := by
    apply (Nat.length_toDigits_le_iff (by decide : 1 < 2) (by omega)).mpr
    have h := word_magnitude p w hw
    rw [pow_add]
    norm_num at q ⊢
    omega
  have b := flatMap_bound (ccsWords (shape p).ccs)
    (fun k => (Nat.toDigits 2 k).map (fun c => c.toNat.toUInt8) ++ [44]) (n+67)
    (fun k hk => by simp only [List.length_append,List.length_map,List.length_singleton]; have := bounded k hk; omega)
  exact b.trans (Nat.mul_le_mul_left _ ((structure_words_bound p).trans (by omega)))

theorem word_sublist {n M : ℕ} (cs : List (FqCell Params.v1Modulus n M)) :
    (cs.map readWord).Sublist (cs.flatMap fun c => [c.row.val,c.col.val,c.val.val]) := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    have h : [readWord c].Sublist [c.row.val,c.col.val,c.val.val] := by
      apply List.singleton_sublist.mpr
      unfold readWord
      split <;> simp
    exact h.append ih

theorem shapeWords_sublist (S : Shape) : (shapeWords S).Sublist (ccsWords S.ccs) := by
  let words (l : Fin 4) := (S.ccs.mats l).length :: (S.ccs.mats l).flatMap (fun c => [c.row.val,c.col.val,c.val.val])
  have first : (shapeWords S).Sublist (words 0) :=
    ((List.filter_sublist.map readWord).trans (word_sublist (S.ccs.mats 0))).cons _
  have all : (shapeWords S).Sublist ((List.finRange 4).flatMap words) := by
    change (shapeWords S).Sublist (words 0 ++ _)
    exact first.trans (List.sublist_append_left _ _)
  exact (all.trans (List.sublist_append_right _ _)).trans (List.sublist_append_left _ _)

theorem readShape_spec (S : Shape) (p : Source) (h : readShape S = some p) :
    shapeWords S = p.val.words ∧ columns p.val = S.cols ∧ rows p.val = S.rows := by
  simp only [readShape, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨a, ha, h⟩ := h
  split at h
  · cases h
    exact ⟨(Program.readSource_canonical _ _).mp ha, by assumption⟩
  · contradiction

theorem readShape_bytes_bound (S : Shape) :
    (optionalBytes (fun p : Source => bits p.val.words) (readShape S)).length ≤ (shapeBytes S).length + 1 := by
  cases h : readShape S with
  | none => change 1 ≤ _ + 1; omega
  | some p =>
    have sub := (shapeWords_sublist S).flatMap (fun n => (Nat.toDigits 2 n).map (fun c => c.toNat.toUInt8) ++ [44])
    rw [(readShape_spec S p h).1] at sub
    exact Nat.succ_le_succ sub.length_le

theorem field_bytes_bound {n : ℕ} (v : Fin n → F) : (bits (fieldWords v)).length ≤ 65*n := by
  have h (a : F) : (Nat.toDigits 2 a.val).length ≤ 64 :=
    (Nat.length_toDigits_le_iff (by decide : 1 < 2) (by decide : 0 < 64)).mpr
      (a.isLt.trans (by decide : Params.v1Modulus < 2^64))
  have b := flatMap_bound (fieldWords v) (fun k => (Nat.toDigits 2 k).map (fun c => c.toNat.toUInt8) ++ [44]) 65
    (fun k hk => by
      obtain ⟨a,_,rfl⟩ := List.mem_map.mp hk
      simp only [List.length_append,List.length_map,List.length_singleton]
      exact Nat.succ_le_succ (h a))
  simpa only [bits,fieldWords, List.length_map, List.length_ofFn] using b

theorem bits_append (a b : List ℕ) : bits (a ++ b) = bits a ++ bits b := List.flatMap_append

theorem encode_bytes_bound (t : Trace) :
    let n := (traceBytes t).length
    (encodedBytes (encode t)).length ≤ (n + 67) * (57*n + 235) + 65*(17 + 2*n) := by
  let n := (traceBytes t).length
  let p := t.program.val
  have prog : (bits p.words).length ≤ n := by
    dsimp [n, traceBytes,p]
    simp only [bits_append, List.length_append]; omega
  have gates := (gates_le_words p).trans ((words_le_bits _).trans prog)
  have adv : p.advice ≤ n := by
    have h := words_le_bits (fieldWords t.w)
    simp only [fieldWords,List.length_map,List.length_ofFn] at h
    change t.program.val.advice ≤ (bits (fieldWords t.w)).length at h
    dsimp [n, traceBytes,p]
    simp only [bits_append, List.length_append]; omega
  have shapeBound := structure_bytes_bound t.program
  change _ ≤ ((bits p.words).length + 67) * (57*(bits p.words).length + 235) at shapeBound
  have sm : (shapeBytes (shape t.program)).length ≤ (n+67)*(57*n+235) :=
    shapeBound.trans (Nat.mul_le_mul (by omega) (by omega))
  have inst := field_bytes_bound (encode t).instanceWords
  have assignment := field_bytes_bound (encode t).assignment
  change _ ≤ 65 * (9 + (p.advice + p.gates.length)) at assignment
  change (shapeBytes (shape t.program) ++ bits (_ ++ _)).length ≤ (n+67)*(57*n+235)+65*(17+2*n)
  rw [bits_append, List.length_append, List.length_append]
  omega

theorem readTrace_bytes_bound (e : Encoded) :
    (optionalBytes traceBytes (readTrace e)).length ≤ 65 * (encodedBytes e).length + 1 := by
  cases h : readShape e.shape with
  | none => simp [readTrace, h, optionalBytes]
  | some p =>
    let xy : Public := (fun j => e.instanceWords (j.castAdd 4), fun j => e.instanceWords (Fin.natAdd 4 j))
    have hxy : readPublic e.instanceWords = some xy := rfl
    have spec := readShape_spec e.shape p h
    have sub := (shapeWords_sublist e.shape).flatMap (fun k => (Nat.toDigits 2 k).map (fun c => c.toNat.toUInt8) ++ [44])
    rw [spec.1] at sub
    have prog : (bits p.val.words).length ≤ (shapeBytes e.shape).length := sub.length_le
    have cols : 9 + (p.val.advice + p.val.gates.length) = e.shape.cols := spec.2.1
    have data := words_le_bits (fieldWords e.assignment)
    simp only [fieldWords, List.length_map, List.length_ofFn] at data
    change e.shape.cols ≤ (bits (fieldWords e.assignment)).length at data
    have bx := field_bytes_bound xy.1
    have by' := field_bytes_bound xy.2
    have bw := field_bytes_bound (adviceAt e p)
    simp only [readTrace, h, hxy, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
      optionalBytes, traceBytes, encodedBytes, bits_append, List.length_cons, List.length_append]
    omega

/-- With the four remaining machine bounds, this same encoder meets every clause of
HyperNova Definition 12 for the v1 source language. -/
theorem compatible_of_machines
    (writeTrace : polytime traceBytes encodedBytes encode)
    (parseTrace : polytime encodedBytes (optionalBytes traceBytes) readTrace)
    (writeShape : polytime (fun p : Source => bits p.val.words) shapeBytes shape)
    (parseShape : polytime shapeBytes (optionalBytes (fun p : Source => bits p.val.words)) readShape) :
    ∃ E : Encoding, CircuitEncoding E ∧ PartialEncodings E ∧ monotone_constraints E := by
  refine ⟨encoding, ⟨encode_valid, readTrace_valid, readTrace_encode, writeTrace, parseTrace⟩, ?_, monotone⟩
  exact ⟨fun _ => ⟨rfl, rfl⟩, readShape_shape, readPublic_packPublic, writeShape, parseShape,
    packPublic_polytime, readPublic_polytime⟩

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS
