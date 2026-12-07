import ProtogaLattice.Proofs.Compression.Akita.Terminal.Transcript.Absorption

/-!
# Inverse-query loss for the accepted Akita terminal nonce pair

Akita d50f700 absorbs the work nonces into lanes seven and eight before the terminal draw.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalNoncePair

open AkitaTerminalNonceInputs AkitaTerminalNonceSupport AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding
  AkitaTerminalAbsorption AkitaTerminalFileFork AkitaTerminalCheck AkitaAbsorbedWords AkitaOrdinaryChild RoK
  CompressedArgument Finset AkitaTerminalCheckpointSearch AkitaTerminalSuffixOracle AkitaTerminalReplay

def TaggedPair (x : State) := ∃ n : Nonces,
  rows x.1 7 = byteWord n.1.val.toUInt64 ∧ rows x.1 8 = byteWord n.2.val.toUInt64

theorem at_seven (c : Cursor) (n : Nonces) (size : c.state.size=25) (lane : c.lane=7) :
    TaggedPair (input c n) := by
  rw [direct_input c (by omega)]
  refine ⟨n,?_,?_⟩ <;> rw [word_at] <;>
    simp [lane,size,Array.set!]

theorem before_pair (c : Cursor) (v w : UInt64) (lane : ((c.word v).word w).lane=9) : c.lane=7 := by
  by_cases a : c.lane=17
  · simp [Cursor.word,a] at lane
  by_cases b : c.lane+1=17
  · simp [Cursor.word,a,b] at lane
  simpa [Cursor.word,a,b] using lane

theorem checked_pair (u : Record) (b : Boundary) (a : OracleRun Bytes) (p : World) (x : State) (r : Response)
    (ok : Checked u b a p x r) : TaggedPair x := by
  let bodyWords := components (point u.data.rho) ++ (List.ofFn u.header.e).map scalar ++ lanes u.header.digest
  let c := bodyWords.foldl Cursor.word u.data.recv
  have shape := (aligned_trace _ _ bodyWords bodyWords ok.layout.1 ok.layout.1 rfl rfl).1
  rw [absorb,cursor_fold] at shape
  have h : Shape c := shape
  have lane := (checked_size u b a p x r ok).2.2
  rw [Record.trace,absorb,cursor_fold] at lane
  change ((bodyWords ++ [u.header.nonces.1.val.toUInt64,u.header.nonces.2.val.toUInt64]).foldl Cursor.word u.data.recv).lane=9 at lane
  simp only [List.foldl_append,List.foldl_cons,List.foldl_nil] at lane
  change ((c.word u.header.nonces.1.val.toUInt64).word u.header.nonces.2.val.toUInt64).lane=9 at lane
  have start := before_pair c _ _ lane
  rw [←ok.cursor]
  change TaggedPair (stateBytes (((bodyWords ++ [u.header.nonces.1.val.toUInt64,u.header.nonces.2.val.toUInt64]).foldl Cursor.word u.data.recv).state))
  exact (by simpa only [List.foldl_append,List.foldl_cons,List.foldl_nil,input,c] using at_seven c u.header.nonces h.1 start)

abbrev Rest := Fin 15 → AkitaTerminalNonceInputs.Block

def assemblePair (p : Nonces × Rest × Capacity) : State :=
  (rows.symm ((7 : Fin 17).insertNth (α := fun _ => AkitaTerminalNonceInputs.Block) (byteWord p.1.1.val.toUInt64)
    ((7 : Fin 16).insertNth (α := fun _ => AkitaTerminalNonceInputs.Block) (byteWord p.1.2.val.toUInt64) p.2.1)),p.2.2)

open Classical in
noncomputable def targets := univ.filter TaggedPair

theorem target_iff (x : State) : x ∈ targets ↔ TaggedPair x := by
  classical
  simp [targets]

attribute [local irreducible] targets

theorem target_count : targets.card ≤ 2^1494 := by
  classical
  apply (image_bound targets assemblePair _).trans_eq
  swap
  · intro s mem
    have tagged : TaggedPair s := (target_iff s).mp mem
    obtain ⟨n,first,second⟩ := tagged
    let rest := fun i => rows s.1 ((7 : Fin 17).succAbove i)
    have seven : rest 7 = byteWord n.2.val.toUInt64 := second
    refine ⟨⟨n,fun i => rest ((7 : Fin 16).succAbove i),s.2⟩,Prod.ext ?_ rfl⟩
    apply rows.injective
    change rows (rows.symm _) = _
    rw [rows.apply_symm_apply,←first,←seven]
    exact congrArg ((7 : Fin 17).insertNth (α := fun _ => AkitaTerminalNonceInputs.Block) (rows s.1 7))
      ((Fin.insertNthEquiv (fun _ : Fin 16 => AkitaTerminalNonceInputs.Block) 7).apply_symm_apply rest) |>.trans
      ((Fin.insertNthEquiv (fun _ : Fin 17 => AkitaTerminalNonceInputs.Block) 7).apply_symm_apply (rows s.1))
  have byte : Fintype.card UInt8 = 2^8 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp,fun v => ⟨UInt8.ofFin v,rfl⟩⟩)
  simp only [Nonces,Rest,AkitaTerminalNonceInputs.Block,Capacity,Fintype.card_prod,Fintype.card_fun,Fintype.card_fin,byte,← pow_mul]
  rw [show 4096=2^12 by decide,show 1024=2^10 by decide,← pow_add,← pow_add,← pow_add]

open AkitaTerminalCheckpointCoverage AkitaTerminalPoolOracle AkitaTerminalObservedGroup RoK.PermutationVisits

theorem verifier_first (entry : Entrance) (runs : List Run) (offset budget : ℕ) (p : World)
    (x : State) (r : Response) (accepted : (oracleVerify entry runs offset budget).run (PermQuery.answer p) = some (x,r)) :
    SelectedCheckpoint.First x (oracleVerify entry runs offset budget) p = some true := by
  cases parsed : preflight entry runs offset with
  | none => simp only [oracleVerify,parsed,OracleComp.run,reduceCtorEq] at accepted
  | some data =>
    obtain ⟨prepared,h⟩ := data
    rw [receipt_law _ _ _ _ _ _ _ parsed] at accepted
    obtain ⟨_,_,same⟩ := Option.map_eq_some_iff.mp accepted
    cases same
    simp only [oracleVerify,parsed,SelectedCheckpoint.first_bind]
    change (if _ = _ then some true else _).or _ = some true
    simp

theorem file_prior (b : Boundary) (a : OracleRun Bytes) (Q : ℕ) (bounded : a.QueryBound Q) (n : ℕ) :
    mass (S := State) [] (fun p (_ : Tape n) => Prior (submit b a) report [] p) ≤
      permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q * mass (S := State) [] (fun _ (_ : Tape n) => True) := by
  apply le_trans _ (AkitaTerminalInverseCoverage.inverse_visits_bound a targets _ target_count Q bounded n)
  apply PermutationVisits.mono
  rintro p old _ ⟨c,valid,past | first⟩
  · exact (List.not_mem_nil past).elim
  · have pass := ((authenticated ..).mp valid).1
    obtain ⟨⟨x,r⟩,accepted,same⟩ := Option.map_eq_some_iff.mp pass
    cases same
    obtain ⟨u,check⟩ := submitted_record b a p x r accepted
    apply SelectedCheckpoint.inverse_hit targets x a [] p old (by simp) ((target_iff _).mpr (checked_pair _ _ _ _ _ _ check))
    rw [submit,OracleComp.run_bind] at accepted
    rw [submit,SelectedCheckpoint.first_bind,verifier_first _ _ _ _ _ _ _ accepted] at first
    cases chosen : SelectedCheckpoint.First x a p <;> simp_all

theorem checkpoint_loss (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n k : ℕ) (positive : 0 < k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) :
    let calls := Q+38
    mass [] (Lost key base n (runFile b a) []) ≤
      (permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q + (calls+38)*capLoss (calls+38) +
        (calls+38)*loss n k) * mass (S := State) [] (fun _ (_ : Tape n) => True) := by
  have raw := authenticated_loss (submit b a) report base n k positive [] (Q+38) (submit_bound b a Q bounded)
    (by change 0+(Q+38+38)+38 ≤ 2^1088; omega)
  simp only [dom,List.map_nil,List.toFinset_nil,card_empty,zero_add] at raw
  dsimp only
  apply raw.trans ((add_le_add_left (file_prior b a Q bounded n) _).trans_eq ?_)
  rw [←add_mul,←add_assoc]

open AkitaTerminalFileSearch in
theorem search_loss (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n k : ℕ) (positive : 0 < k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) :
    let calls := Q+38
    mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome = true ∧
      ¬Certified b a p ((extract b a base n t).run (PermQuery.answer p))) ≤
      (permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q + (calls+38)*capLoss (calls+38) +
        (calls+38)*loss n k) * mass (S := State) [] (fun _ (_ : Tape n) => True) := by
  apply le_trans _ (checkpoint_loss b a base n k positive Q bounded room)
  apply PermutationVisits.mono
  rintro p _ t ⟨valid,failed⟩
  refine ⟨?_,fun recovered => failed (certified b a base n Q bounded t p recovered)⟩
  rw [report_eq]
  simpa only [key,report,Option.isSome_map] using valid

theorem inverse_floor (Q : ℕ) (room : Q ≤ 2^1600) :
    (Q : ℚ) / 2^106 ≤ permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q := by
  unfold permEscapeSum
  calc
    (Q : ℚ) / 2^106 = ∑ _j ∈ range Q, (1 / 2^106 : ℚ) := by simp [div_eq_mul_inv]
    _ ≤ _ := by
      apply sum_le_sum
      intro j hj
      have below : j < 2^1600 := (mem_range.mp hj).trans_le room
      have positive : (0 : ℚ) < ((2^1600 - j : ℕ) : ℚ) := by exact_mod_cast Nat.sub_pos_of_lt below
      have atMost : ((2^1600 - j : ℕ) : ℚ) ≤ (2^1600 : ℕ) := by exact_mod_cast Nat.sub_le _ _
      simp only [Nat.sub_zero, Nat.cast_pow, Nat.cast_ofNat]
      calc
        (1 / 2^106 : ℚ) = 2^1494 / 2^1600 := by
          rw [show (1600 : ℕ) = 1494 + 106 by decide, pow_add]
          field_simp
        _ ≤ _ := div_le_div_of_nonneg_left (by positivity) positive (by exact_mod_cast atMost)

open AkitaTerminalCheckpointCoverage in
theorem coefficient_floor (Q n k : ℕ) (room : Q ≤ 2^1600) :
    let calls := Q+38
    (Q : ℚ) / 2^106 ≤ permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q +
      (calls+38)*capLoss (calls+38) + (calls+38)*loss n k := by
  dsimp only
  apply (inverse_floor Q room).trans
  apply le_add_of_le_of_nonneg
  · apply le_add_of_nonneg_right
    unfold capLoss
    positivity
  · unfold AkitaTerminalCheckpointSearch.loss
    positivity

open AkitaTerminalCheckpointCoverage in
theorem query_ceiling_of_loss_bound (Q n k : ℕ) (ε : ℚ) (room : Q ≤ 2^1600)
    (bound : let calls := Q+38
      permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q +
        (calls+38)*capLoss (calls+38) + (calls+38)*loss n k ≤ ε) : (Q : ℚ) ≤ ε * 2^106 :=
  (div_le_iff₀ (by positivity : (0 : ℚ) < 2^106)).mp ((coefficient_floor Q n k room).trans bound)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalNoncePair
