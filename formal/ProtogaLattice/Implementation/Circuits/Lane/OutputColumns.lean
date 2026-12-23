import ProtogaLattice.Proofs.FPrime.V1

/-!
# The output columns holding the recursive successor accumulator
-/

namespace ProtogaLattice.Exec.Circuit.FreshOutputFields
local notation "Q" => Params.v1Modulus

theorem for_output {k width : ℕ} {α : Type} (d : α) (f : Fin k → FormalCircuit Q α) (slot : ℕ → α)
    (next : ∀ i m, (f i).main.next m = m+width) (out : ∀ i m, (f i).main.output m = slot m) (m : ℕ) :
    (forFC d f).main.output m = fun i => slot (m+width*i.val) := by
  have read (cs : List (FormalCircuit Q α)) (start : ℕ)
      (ok : ∀ c ∈ cs, ∀ n, c.main.next n = n+width ∧ c.main.output n = slot n) :
      (listFC cs).main.output start = List.ofFn (fun i : Fin cs.length => slot (start+width*i.val)) := by
    induction cs generalizing start with
    | nil => rfl
    | cons c cs ih =>
      rw [listFC,FormalCircuit.andThen_output,FormalCircuit.mapOut_output,
        (ok c (by simp) start).1,(ok c (by simp) start).2,ih _ (fun c h => ok c (by simp [h]))]
      rw [List.ofFn_succ]
      simp [Nat.mul_add,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]
  have h := read (List.ofFn f) m (fun c hc n => by
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hc; exact ⟨next _ n,out _ n⟩)
  funext i
  rw [forFC,FormalCircuit.mapOut_output,h]
  rw [List.getD_eq_getElem _ _ (by simp),List.getElem_ofFn]

theorem ring_output (e : Lin Q) (v : RLin Q 64) (m : ℕ) :
    (rScaleNFC e v).main.output m = rSlot.forms m := by
  exact for_output 0 (fun j : Fin 64 => selectCircuit e (v j) 0) Lin.var
    (width:=1) (fun _ _ => rfl) (fun _ _ => rfl) m |>.trans (by simp [rSlot])

theorem scale_vector {α : Type} {k width rows : ℕ} (d : α) (f : Fin k → FormalCircuit Q α) (slot : ℕ → α)
    (sized : ∀ i, (f i).Sized width rows) (out : ∀ i m, (f i).main.output m = slot m) (m : ℕ) :
    (forFC d f).main.output m = fun i => slot (m+width*i.val) :=
  for_output d f slot (fun i n => (sized i).next n) out m

theorem ring_vec_output {k : ℕ} (e : Lin Q) (v : Fin k → RLin Q 64) (m : ℕ) :
    (vecScaleNFC e v).main.output m = (rSlot.vec k).forms m :=
  scale_vector RLin.zero _ rSlot.forms (fun i => rScaleNFC_sized e (v i)) (fun i => ring_output e (v i)) m

theorem ext_output (r : ℕ) (e : Lin Q) (v : ELin Q) (m : ℕ) :
    (eScaleFC e v).main.output m = (eSlot r).forms m := rfl

theorem ext_vec_output (r : ℕ) {k : ℕ} (e : Lin Q) (v : Fin k → ELin Q) (m : ℕ) :
    (eVecScaleFC e v).main.output m = ((eSlot r).vec k).forms m :=
  scale_vector ELin.zero _ (eSlot r).forms (fun i => eScaleFC_sized e (v i)) (fun i => ext_output r e (v i)) m

theorem ext_mat_output (r : ℕ) {k n : ℕ} (e : Lin Q) (v : Fin k → Fin n → ELin Q) (m : ℕ) :
    (eMatScaleFC e v).main.output m = (((eSlot r).vec n).vec k).forms m :=
  scale_vector _ _ ((eSlot r).vec n).forms (fun i => eVecScaleFC_sized e (v i)) (fun i => ext_vec_output r e (v i)) m

theorem acc_output (r κ lo hi s l2 t : ℕ) (e : Lin Q)
    (v : LaneAccC (RLin Q 64) (ELin Q) κ lo hi s l2 t 64) (m : ℕ) :
    (laneAccScaleFC e v).main.output m = (laneAccSlot r κ lo hi s l2 t).forms m := by
  simp only [laneAccScaleFC,FormalCircuit.andThen_output,FormalCircuit.mapOut_output,
    (vecScaleNFC_sized _ _).next,(eVecScaleFC_sized _ _).next,(eScaleFC_sized _ _).next,
    (eMatScaleFC_sized _ _).next,(rScaleNFC_sized _ _).next,ring_vec_output,
    ext_vec_output r,ext_mat_output r,ext_output r,ring_output,Nat.mul_one]
  rfl

open ProtogaLattice.Exec.IVC

variable {r M lz : ℕ} [Fact (NonSquare Q r)] (X : LaneIVC Q r 64 M 17 6 19 lz 4 3 1)
  (inp : LaneFInput X)

theorem last_block {α β γ : Type} (dig : FormalCircuit Q α) (verify : α → FormalCircuit Q β)
    (scale : β → FormalCircuit Q γ) (slot : ℕ → γ) (width : ℕ)
    (outputs : ∀ v n, (scale v).main.output n = slot n) (ends : ∀ v n, (scale v).main.next n = n+width)
    (m : ℕ) :
    let circuit := dig.andThen fun d => (verify d).andThen fun v => (scale v).mapOut (d,·)
    ∃ start, (circuit.main.output m).2 = slot start ∧ circuit.main.next m = start+width := by
  dsimp only
  simp only [FormalCircuit.andThen_output,FormalCircuit.mapOut_output,FormalCircuit.andThen_next,FormalCircuit.mapOut_next]
  exact ⟨_,outputs _ _,ends _ _⟩

theorem fold_block (zf : Lin Q) (m : ℕ) :
    ∃ start, ((laneFoldStepFC X le_rfl inp zf).main.output m).2 = (laneAccSlot r 17 6 19 4 3 1).forms start ∧
      (laneFoldStepFC X le_rfl inp zf).main.next m = start+1978 :=
  last_block (laneAccDigestFC X.params inp.U)
    (fun d => laneVerifierFC .products r X.idx X.bits X.params X.b X.dk.cs le_rfl (Lin.ofConst 1 - zf) inp.stmt d inp.π)
    (laneAccScaleFC (Lin.ofConst 1 - zf)) _ 1978 (acc_output r 17 6 19 4 3 1 _) (fun v => (laneAccScaleFC_sized _ v).next) m

omit [Fact (NonSquare Q r)] in
theorem hash_forms (zf : Lin Q) (dig : List (Lin Q)) (U : LaneAccC (RLin Q 64) (ELin Q) 17 6 19 4 3 1 64)
    (m : ℕ) : ((laneHashesFC X inp zf dig U).main.output m).U = U ∧
      ((laneHashesFC X inp zf dig U).main.output m).zNext = inp.zNext := by
  simp only [laneHashesFC,FormalCircuit.andThen_output,FormalCircuit.mapOut_output,and_self]

theorem block_before_tail {G D A R Z : Type} (guard : FormalCircuit Q G)
    (fold : G → FormalCircuit Q (D × A)) (tail : G → D → A → FormalCircuit Q R)
    (slot : ℕ → A) (getAcc : R → A) (getState : R → Z) (state : Z) (width extra : ℕ)
    (block : ∀ g n, ∃ start, ((fold g).main.output n).2 = slot start ∧ (fold g).main.next n = start+width)
    (pass : ∀ g d v n, getAcc ((tail g d v).main.output n) = v ∧ getState ((tail g d v).main.output n) = state)
    (size : ∀ g n, let p := (fold g).main.output n; ∀ m, (tail g p.1 p.2).main.next m = m+extra) (m : ℕ) :
    let circuit := guard.andThen fun g => (fold g).andThen fun p => tail g p.1 p.2
    ∃ start, getAcc (circuit.main.output m) = slot start ∧ getState (circuit.main.output m) = state ∧
      circuit.main.next m = start+width+extra := by
  dsimp only
  simp only [FormalCircuit.andThen_output,FormalCircuit.andThen_next]
  let g := guard.main.output m
  let n := guard.main.next m
  obtain ⟨start,forms,stop⟩ := block g n
  obtain ⟨acc,z⟩ := pass g ((fold g).main.output n).1 ((fold g).main.output n).2 ((fold g).main.next n)
  exact ⟨start,acc.trans forms,z,(size g n _).trans (congrArg (·+extra) stop)⟩

theorem output_block (m : ℕ) (w : X.dk.cs.w = 4) (zw : X.zw = 4) :
    ∃ start, ((laneFPrimeFC X le_rfl 6 v1_hk inp).main.output m).U = (laneAccSlot r 17 6 19 4 3 1).forms start ∧
      ((laneFPrimeFC X le_rfl 6 v1_hk inp).main.output m).zNext = inp.zNext ∧
      (laneFPrimeFC X le_rfl 6 v1_hk inp).main.next m =
        start+1978+(stateHashSize 4 4+(laneDigestSize 64 17 6 19 4 3 1+stateHashSize 4 4)) := by
  refine block_before_tail (iterGuardFC 6 v1_hk inp.iter) (laneFoldStepFC X le_rfl inp) (laneHashesFC X inp)
    _ (fun o => o.U) (fun o => o.zNext) inp.zNext 1978 _ (fold_block X inp) (hash_forms X inp) ?_ m
  intro g n
  dsimp only
  intro j
  have size := (laneHashesFC_sized X inp g _ (laneFoldStepFC_length X le_rfl inp g n) ((laneFoldStepFC X le_rfl inp g).main.output n).2).next j
  simpa only [w,zw] using size

section

variable {κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ} (Y : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ lz s ℓ₂ t)
  (input : LaneFInput Y)

theorem fold_block_of (zf : Lin Q) (m : ℕ) :
    ∃ start, ((laneFoldStepFC Y le_rfl input zf).main.output m).2 = (laneAccSlot r κ ℓ₀ ℓ₁ s ℓ₂ t).forms start ∧
      (laneFoldStepFC Y le_rfl input zf).main.next m = start + laneAccLen 64 κ ℓ₀ ℓ₁ s ℓ₂ t :=
  last_block (laneAccDigestFC Y.params input.U)
    (fun d => laneVerifierFC .products r Y.idx Y.bits Y.params Y.b Y.dk.cs le_rfl (Lin.ofConst 1 - zf) input.stmt d input.π)
    (laneAccScaleFC (Lin.ofConst 1 - zf)) _ (laneAccLen 64 κ ℓ₀ ℓ₁ s ℓ₂ t)
    (acc_output r κ ℓ₀ ℓ₁ s ℓ₂ t _) (fun v => (laneAccScaleFC_sized _ v).next) m

omit [Fact (NonSquare Q r)] in
theorem hash_forms_of (zf : Lin Q) (dig : List (Lin Q)) (U : LaneAccC (RLin Q 64) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t 64)
    (m : ℕ) : ((laneHashesFC Y input zf dig U).main.output m).U = U ∧
      ((laneHashesFC Y input zf dig U).main.output m).zNext = input.zNext := by
  simp only [laneHashesFC,FormalCircuit.andThen_output,FormalCircuit.mapOut_output,and_self]

theorem output_block_of (k : ℕ) (hk : 2 ^ k + 1 < Q) (m : ℕ) :
    ∃ start, ((laneFPrimeFC Y le_rfl k hk input).main.output m).U = (laneAccSlot r κ ℓ₀ ℓ₁ s ℓ₂ t).forms start ∧
      ((laneFPrimeFC Y le_rfl k hk input).main.output m).zNext = input.zNext ∧
      (laneFPrimeFC Y le_rfl k hk input).main.next m =
        start + laneAccLen 64 κ ℓ₀ ℓ₁ s ℓ₂ t +
          (stateHashSize Y.zw Y.dk.cs.w + (laneDigestSize 64 κ ℓ₀ ℓ₁ s ℓ₂ t + stateHashSize Y.zw Y.dk.cs.w)) := by
  refine block_before_tail (iterGuardFC k hk input.iter) (laneFoldStepFC Y le_rfl input) (laneHashesFC Y input)
    _ (fun o => o.U) (fun o => o.zNext) input.zNext (laneAccLen 64 κ ℓ₀ ℓ₁ s ℓ₂ t) _
    (fold_block_of Y input) (hash_forms_of Y input) ?_ m
  intro g n
  dsimp only
  intro j
  exact (laneHashesFC_sized Y input g _ (laneFoldStepFC_length Y le_rfl input g n)
    ((laneFoldStepFC Y le_rfl input g).main.output n).2).next j

end

end ProtogaLattice.Exec.Circuit.FreshOutputFields
