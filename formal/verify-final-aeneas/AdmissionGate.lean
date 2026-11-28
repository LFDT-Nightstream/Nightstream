import NightstreamFPrime.Export.BoundedDepth.FinalVerifier

open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Spec.Compression.Rust NightstreamFPrime.Spec.Compression.Verifier
open NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Folding.Schedule (productionLightFoldCap)
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier

namespace Nightstream.AdmissionGate

private theorem placeAllBound (reqs : List (ℕ × ℕ)) (m k cursor : ℕ)
    (start : cursor ≤ k * 2^m) (vars : ∀ t ∈ reqs, t.2 ≤ m) :
    (placeAll cursor reqs).2 ≤ (k + reqs.length) * 2^m := by
  induction reqs generalizing k cursor with
  | nil => simpa [placeAll] using start
  | cons head tail ih =>
    have small := vars head (by simp)
    have aligned : 2 ^ head.2 ∣ k * 2^m :=
      dvd_mul_of_dvd_right (pow_dvd_pow 2 small) k
    have below : nextMultiple cursor (2 ^ head.2) ≤ k * 2 ^ m := by
      rw [← nextMultiple_self (pow_pos two_pos head.2) aligned]
      simp only [nextMultiple]
      exact Nat.mul_le_mul_right _ (Nat.div_le_div_right (by omega))
    have b : 2 ^ head.2 ≤ 2 ^ m := Nat.pow_le_pow_right two_pos small
    have next : (place cursor head.2).2 ≤ (k+1)*2^m := by
      rw [Nat.add_mul, Nat.one_mul]
      exact Nat.add_le_add below b
    have tailBound := ih (k+1) _ next (fun t mem => vars t (by simp [mem]))
    simpa only [placeAll, List.length_cons, show k+1+tail.length = k+(tail.length+1) by omega] using tailBound

private def bothClaims (x y z a b : ℕ) : List Rust.Claim :=
  [⟨x, some a⟩, ⟨y, some b⟩, ⟨z, none⟩]

private theorem bothLayout (x y z a b : ℕ) (hx : 0 < x ∧ x ≤ 2^19) (hy : 0 < y ∧ y ≤ 2^19)
    (hz : 0 < z ∧ z ≤ 2^19) (ha : 2*a+1 ≤ 20737) (hb : 2*b+1 ≤ 20737) :
    ∃ l, layoutNew (bothClaims x y z a b) (2^19) = .ok l ∧ runBits (l.counts 320 4) = 118 := by
  let claims := bothClaims x y z a b
  have bounds (i : ℕ) (hi : i < claims.length) : witnessVarsOf claims i ≤ 25 := by
    change i < 3 at hi
    have wid (blocks : ℕ) (hs : blocks ≤ 2^19) : varsFor blocks + laneVars ≤ 25 := by
      have h : varsFor blocks ≤ 19 := Nat.clog_le_of_le_pow hs
      unfold laneVars; omega
    interval_cases i
    · exact wid x hx.2
    · exact wid y hy.2
    · exact wid z hz.2
  have phase (tbl : Bool) (cursor k : ℕ) (start : cursor ≤ k * 2^25) :
      (placeAll cursor ((groupOrder claims tbl).map fun i => (i, witnessVarsOf claims i))).2 ≤
        (k+(groupOrder claims tbl).length) * 2^25 := by
    rw [← List.length_map (f := fun i => (i, witnessVarsOf claims i))]
    apply placeAllBound _ _ _ _ start
    intro t mem
    obtain ⟨i, member, rfl⟩ := List.mem_map.mp mem
    exact bounds i (mem_groupOrder.mp member).1
  have numTables : (groupOrder claims true).length = 2 := by
    simp [groupOrder, claims, bothClaims, List.range_succ]
    split <;> rfl
  have numOther : (groupOrder claims false).length = 1 := by
    simp [groupOrder, claims, bothClaims, List.range_succ]
  have span : (tableSlices claims).2 ≤ 2*2^25 := by
    simpa only [tableSlices, numTables, Nat.zero_add] using phase true 0 0 (by decide)
  have endW : (otherSlices claims).2 ≤ 3*2^25 := by
    simpa only [otherSlices, numOther] using phase false _ 2 span
  have ts : countRequests claims = [(0,varsFor (2*a+1)), (1,varsFor (2*b+1))] := by
    rfl
  have size (t : ℕ) (ht : 2*t+1 ≤ 20737) : 2 ^ varsFor (2*t+1) ≤ 32768 :=
    Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.clog_le_of_le_pow (b := 2) (y := 15) (by omega))
  have bound (x v : ℕ) : (place x v).2 < x + 2 * 2 ^ v := by
    have h := nextMultiple_lt x (pow_pos two_pos v)
    change nextMultiple x (2 ^ v) + 2 ^ v < _
    omega
  have endC : (countSlices claims).2 ≤ 2^27 := by
    simp only [countSlices, ts, placeAll]
    have first := bound (otherSlices claims).2 (varsFor (2*a+1))
    have second := bound (place (otherSlices claims).2 (varsFor (2*a+1))).2 (varsFor (2*b+1))
    have := size a ha
    have := size b hb
    omega
  have fits : rowFits claims (27,26) = true := by
    have w : varsFor (countSlices claims).2 ≤ 27 := Nat.clog_le_of_le_pow endC
    have v : varsFor (tableSlices claims).2 ≤ 26 := Nat.clog_le_of_le_pow span
    simp only [rowFits, w, v, decide_true, Bool.and_self]
  obtain ⟨row, found⟩ := Option.isSome_iff_exists.mp
    (List.find?_isSome.mpr ⟨(27,26), by simp, fits⟩ :
      (([(26,26), (27,26)] : List (ℕ × ℕ)).find? (rowFits claims)).isSome)
  have member := List.mem_of_find?_eq_some found
  let schedule : Schedule := ⟨30,[(26,26),(27,26)]⟩
  refine ⟨assemble claims schedule row, ?_, ?_⟩
  · change layoutNew claims _ = _
    unfold layoutNew
    have scheduleFound : schedules.find? (fun s => s.blocks == 2^19) = some schedule := rfl
    rw [scheduleFound]
    have empty : claims.any (fun c => c.blocks == 0) = false := by
      simp [claims, bothClaims, hx.1.ne', hy.1.ne', hz.1.ne']
    have above : claims.any (fun c => 2^19 < c.blocks) = false := by
      simpa [claims, bothClaims] using And.intro hx.2 (And.intro hy.2 hz.2)
    have tbl : claims.any (fun x => x.table.isSome) = true := rfl
    have wide : claims.any (fun x => x.table.any fun t => 65535 < 2*t+1) = false := by
      simp [claims, bothClaims]; omega
    simp only [empty, above, tbl, wide, Bool.false_eq_true, Bool.not_true, ite_false]
    exact (by rw [found] : (match [(26,26),(27,26)].find? (rowFits claims) with
      | none => .error .noRow
      | some r => .ok (assemble claims schedule r)) = (.ok _ : Except LayoutError Placed))
  · have vars (i : ℕ) (hi : i < 3) : (cellOf claims i).witness.vars = witnessVarsOf claims i :=
      (cellOf_witness (claims := claims) hi).1
    have tables : ((assemble claims schedule row).counts 320 4).tables = [(witnessVarsOf claims 0,a),(witnessVarsOf claims 1,b)] := by
      have n : claims.length = 3 := rfl
      simp only [Placed.counts, assemble, n, List.range_succ, List.range_zero, List.nil_append]
      change [((cellOf claims 0).witness.vars,a),((cellOf claims 1).witness.vars,b)] = _
      rw [vars 0 (by decide), vars 1 (by decide)]
    have tableBounds : ((assemble claims schedule row).counts 320 4).tablesFit = true := by
      have small (n : ℕ) (h : 2*n+1 ≤ 20737) : (2^25 + (2*n+1))^2 ≤ fieldOrder :=
        (Nat.pow_le_pow_left (Nat.add_le_add_left h _) 2).trans (by decide)
      simp only [RunCounts.tablesFit, tables, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true,
        decide_eq_true_eq]
      have fit (i : ℕ) (hi : i < claims.length) (t : ℕ) (ht : 2*t+1 ≤ 20737) :
          (2 ^ witnessVarsOf claims i + (2*t+1))^2 ≤ fieldOrder :=
        (Nat.pow_le_pow_left (Nat.add_le_add_right (Nat.pow_le_pow_right two_pos (bounds i hi)) _) 2).trans (small t ht)
      exact ⟨fit 0 (by change 0 < 3; decide) _ ha, fit 1 (by change 1 < 3; decide) _ hb⟩
    rw [runBits, ite_eq_left tableBounds, runCount, tables]
    simp only [RunCounts.extensionTerms, Placed.counts, assemble, List.length_map, List.length_range,
      List.length_cons, List.length_nil, claims, bothClaims, schedule, laneVars, rowVars]
    simp only [List.mem_cons, List.not_mem_nil, or_false] at member
    rcases member with rfl | rfl <;> decide

open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint

private theorem gateAt {mode : Mode} {logicalWidth : ℕ}
    {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}
    {setup : Setup mode logicalWidth publicFits} {claims : Claims logicalWidth publicFits} {l : Placed}
    (key : keyBlocksFor setup.keyWidth = some setup.keyBlocks)
    (placed : setup.placed claims = .ok l) (bits : runBits (l.counts 320 4) = 118)
    (cells : ∀ i, 320 ≤ ringDegree * setup.blocks (which mode claims i)) :
    setup.Gate claims ↔ setup.minimum ≤ 118 := by
  constructor
  · rintro ⟨_, ⟨actual, accepted, minimum⟩, _⟩
    rw [placed] at accepted
    cases accepted
    simpa only [bits] using minimum
  · exact fun minimum => ⟨key, ⟨l, placed, bits ▸ minimum⟩, cells⟩

theorem key30Gate_iff {mode : Mode} {logicalWidth : ℕ}
    {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}
    (setup : Setup mode logicalWidth publicFits) (claims : Claims logicalWidth publicFits)
    (widths : ∀ i : Fin mode.slots, 5 ≤ setup.blocks i.val ∧ setup.blocks i.val ≤ 2^19)
    (large : 2^9 < setup.keyWidth)
    (key : setup.keyBlocks = 2^19)
    (pc : 1 ≤ claims.pc ∧ claims.pc ≤ 2) (light : mode = .light → claims.pc = 1)
    (depth : ∀ i, slotDepths mode claims i ≤ productionLightFoldCap) :
    setup.Gate claims ↔ setup.minimum ≤ 118 := by
  have sized : keyBlocksFor setup.keyWidth = some setup.keyBlocks := by
    rw [key, keyBlocksFor_eq_light]
    refine ⟨large, ?_⟩
    cases mode with
    | light => exact (widths (0 : Fin 1)).2
    | both => exact max_le (widths (0 : Fin 2)).2 (widths (1 : Fin 2)).2
  cases mode with
  | light =>
    have one := light rfl
    have width := widths (0 : Fin 1)
    have d : (claims.running 0).2 ≤ productionLightFoldCap := depth (0 : Fin 1)
    obtain ⟨l, ok⟩ := layoutNew_light (blocks := setup.blocks 0) (by change 5 ≤ setup.blocks 0 ∧ _ at width; omega) width.2 d
    apply gateAt (l := l)
    · exact sized
    · rwa [placed_light setup one, key]
    · simpa only [show (2^19 : ℕ) ≠ 2^9 by decide, ite_false] using layoutNew_light_runBits ok d
    · intro i
      rw [which_light one]
      exact Nat.mul_le_mul_left 64 width.1
  | both =>
    let idx : Fin 2 := ⟨claims.pc - 1, by omega⟩
    let a := productionGlobalParams.accumulatorBound (claims.running 0).2
    let b := productionGlobalParams.accumulatorBound (claims.running 1).2
    have positive (i : Fin 2) : 0 < setup.blocks i.val ∧ setup.blocks i.val ≤ 2^19 :=
      ⟨lt_of_lt_of_le (by decide : 0 < 5) (widths i).1, (widths i).2⟩
    have input : Rust.claimsOf (fun c => (setup.rows (which .both claims c)).matrices) (slotDepths .both claims) =
        bothClaims (setup.blocks 0) (setup.blocks 1) (setup.blocks idx.val) a b := by
      change ([⟨setup.blocks 0, some a⟩, ⟨setup.blocks 1, some b⟩, ⟨setup.blocks idx.val, none⟩] : List Rust.Claim) = _
      rfl
    obtain ⟨l, laid, bits⟩ := bothLayout (setup.blocks 0) (setup.blocks 1) (setup.blocks idx.val) a b
      (positive (0 : Fin 2)) (positive (1 : Fin 2)) (positive idx) (slot_table_le (depth (0 : Fin 2))) (slot_table_le (depth (1 : Fin 2)))
    apply gateAt (l := l)
    · exact sized
    · simpa only [Setup.placed, input, key] using laid
    · exact bits
    · intro i
      have small : which .both claims i < 2 := by
        by_cases h : i.val < 2
        · rw [which, ite_eq_left (show i.val < Mode.both.slots from h)]
          exact h
        · rw [which, ite_eq_right (show ¬ i.val < Mode.both.slots from h)]
          omega
      let j : Fin 2 := ⟨which .both claims i, small⟩
      change 320 ≤ ringDegree * setup.blocks j.val
      exact Nat.mul_le_mul_left 64 (widths j).1

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``key30Gate_iff
  let extra := deps.toList.filter (fun d => !([``propext, ``Classical.choice, ``Quot.sound].contains d))
  unless extra.isEmpty do throwError "Unexpected assumptions in key30 gate: {extra}"

end Nightstream.AdmissionGate
