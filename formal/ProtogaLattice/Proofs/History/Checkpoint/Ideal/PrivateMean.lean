import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Fresh

/-! # Expected bit cost under a private completion including interrupted packets -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {S C α β : Type} [Fintype C] [Nonempty C] {m M w : ℕ} (u v : ℕ)
  (pay : α → ℝ)

noncomputable def bill (P : Plan S α) (p : Equiv.Perm S) : ℝ :=
  (P.ideal ⟨0,0,v,u⟩ p : ℝ) + pay (P.erase.run p)

variable [DecidableEq S] [Fintype S] (codec : Fin M ≃ S) (fit : M ≤ 2^w) (d : ℕ)
  (pos : ∀ a, 0 ≤ pay a)

include fit in
theorem packet_upper (h : Hist S) (g : Unused h → ℝ) (lo : ∀ y, 0 ≤ g y) :
    (𝔼 bits : Packet w d, score g (sample codec h d bits)) ≤ 𝔼 y, g y := by
  have fits : Fintype.card S ≤ 2^w :=
    ((Fintype.card_congr codec.symm).trans (Fintype.card_fin _)).le.trans fit
  rw [packet_mean codec h fit]
  exact mul_le_of_le_one_left (expect_nonneg fun y _ => lo y)
    (sub_le_self _ (pow_nonneg (reject_range fits h).1 d))

include fit pos in
theorem private_fresh (a : Demand C S α m) {h : Hist S} (base : Completion h) (f L : ℕ)
    (k : Option (α × ℕ) → Source C (Packet w d) β)
    (stop : (k none).mean u v = 0) (done : ∀ x r, (k (some (x,r))).mean u v ≤ pay x) :
    ((stream (Demand.privateRows codec d a h f L)).bind k).mean u v ≤
      𝔼 t, 𝔼 p : Completion h, freshBill u v (h.map Prod.fst).toFinset pay (a.supply t) p.val := by
  induction a generalizing h f L with
  | pure x =>
    let : Nonempty (Completion h) := ⟨base⟩
    simp only [Demand.privateRows,stream,bind,Demand.supply,freshBill,Plan.retries,Plan.erase,RoK.OracleComp.run,
      RoK.OracleComp.trace,List.map_nil,fresh,List.toFinset_nil,empty_sdiff,Finset.card_empty,
      mul_zero,zero_add,Nat.cast_zero,Fintype.expect_const]
    exact done x L
  | read next ih =>
    let : Nonempty (Completion h) := ⟨base⟩
    rw [Demand.privateRows,stream,bind,mean_coin,Retry.mean_step]
    conv_lhs => rw [← Fintype.expect_const (ι := C) (u:ℝ),← expect_add_distrib]
    refine expect_le_expect fun c _ => ?_
    refine (add_le_add (le_refl (u:ℝ)) (ih c base f L)).trans_eq ?_
    simp only [freshBill,Demand.supply,Plan.retries,Plan.erase,Nat.mul_succ,Nat.cast_add,
      add_comm _ (u:ℝ),← add_assoc,expect_add_distrib,
      Fintype.expect_const]
  | ask x next ih =>
    let : Nonempty (Completion h) := ⟨base⟩
    have lo (known : Finset S) (a : Plan S α) (p : Equiv.Perm S) : 0 ≤ freshBill u v known pay a p :=
      add_nonneg (Nat.cast_nonneg _) (pos _)
    cases L with
    | zero =>
      rw [Demand.privateRows,stream,bind,stop]
      exact expect_nonneg fun _ _ => expect_nonneg fun _ _ => lo _ _ _
    | succ L =>
      let prior := (h.map Prod.fst).toFinset
      have eq (t : Retry.Tape C _) (p : Completion h) :
          freshBill u v prior pay ((Demand.ask x next).supply t) p.val =
            (if x ∈ h.map Prod.fst then 0 else (v:ℝ)) +
              freshBill u v (insert x prior) pay ((next (p.val x)).supply t) p.val := by
        simp only [freshBill,Demand.supply,Plan.retries,Plan.erase,RoK.OracleComp.run,
          RoK.OracleComp.trace,List.map_cons,fresh_cons]
        by_cases hx : x ∈ h.map Prod.fst <;> simp [prior,hx,mul_add,add_assoc]
      change _ ≤ 𝔼 t, 𝔼 p : Completion h, freshBill u v prior pay ((Demand.ask x next).supply t) p.val
      simp only [eq,expect_add_distrib,Fintype.expect_const]
      rw [Demand.privateRows.eq_def]
      dsimp only
      by_cases seen : x ∈ h.map Prod.fst
      · have mem : x ∈ prior := List.mem_toFinset.mpr seen
        rw [lookup_hit x seen base,ite_eq_left seen,zero_add,insert_eq_of_mem mem]
        refine (ih _ base f L).trans_eq ?_
        refine expect_congr rfl fun _ _ => expect_congr rfl fun p _ => ?_
        rw [Option.some.inj ((lookup_hit x seen p).symm.trans (lookup_hit x seen base))]
      rw [(lookup_miss x h).mpr seen,ite_eq_right seen]
      cases f with
      | zero =>
        change (k none).mean u v ≤ _
        rw [stop]
        exact add_nonneg (Nat.cast_nonneg _) (expect_nonneg fun _ _ => expect_nonneg fun _ _ => lo _ _ _)
      | succ f =>
        let g (y : Unused h) :=
          ((stream (Demand.privateRows (w := w) codec d (next y.val) ((x,y.val)::h) f L)).bind k).mean u v
        refine le_trans (b := v + 𝔼 bits : Packet w d, score g (sample codec h d bits)) ?_ ?_
        · dsimp only
          rw [stream,bind,mean_packet]
          refine le_of_eq (congrArg ((v:ℝ) + ·) (expect_congr rfl fun bits _ => ?_))
          cases sample codec h d bits with
          | none => exact stop
          | some => rfl
        refine add_le_add le_rfl ((packet_upper codec fit d h g (fun _ => mean_nonneg ..)).trans ?_)
        have avg (t : Retry.Tape C _) := deferred seen base
          (fun y p => freshBill u v (insert x prior) pay ((next y).supply t) p)
        simp_rw [avg]
        rw [expect_comm (κ := Unused h)]
        refine expect_le_expect fun y _ => ?_
        simpa only [List.map_cons,List.toFinset_cons] using
          ih y.val ((CheckpointFullOutput.split seen y) base).1 f L

omit [Fintype S] in
theorem freshBill_le (seen : Finset S) (P : Plan S α) (p : Equiv.Perm S) :
    freshBill u v seen pay P p ≤ bill u v pay P p := by
  rw [bill,Plan.ideal_eq,freshBill,zero_add]
  refine add_le_add (Nat.cast_le.mpr (Nat.add_le_add_right (Nat.mul_le_mul_left _ ?_) _)) le_rfl
  exact (fresh_le _ _).trans_eq (List.length_map ..)

include fit pos in
theorem private_mean (a : Demand C S α m) {h : Hist S} (base : Completion h) (f L : ℕ)
    (k : Option (α × ℕ) → Source C (Packet w d) β)
    (stop : (k none).mean u v = 0) (done : ∀ x r, (k (some (x,r))).mean u v ≤ pay x) :
    ((stream (Demand.privateRows codec d a h f L)).bind k).mean u v ≤
      𝔼 t, 𝔼 p : Completion h, bill u v pay (a.supply t) p.val := by
  refine (private_fresh u v pay codec fit d pos a base f L k stop done).trans ?_
  exact expect_le_expect fun _ _ => expect_le_expect fun _ _ => freshBill_le ..

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
