import ProtogaLattice.Implementation.Compression.Akita.Terminal.Observation.Group
import ProtogaLattice.Proofs.Security.Oracle.SelectedCheckpoint

/-!
# Rewinding the forward query selected by an adaptive run’s accepted output
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalCheckpointSearch

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalForkFamily
  AkitaTerminalForkTrials AkitaTerminalObservedGroup RoK RoK.PermutationVisits Finset

abbrev OracleRun (α : Type*) := Program State α

def checkpoint {α : Type*} (select : α → Option State) (x : State) (k : State → OracleRun α) : Verifier :=
  (OracleComp.query (.inl x) k).bind fun file => .pure (decide (select file = some x))

def atForward {α : Type*} (select : α → Option State) (base : Tuple) (n : ℕ) : Test State α (Tape n)
  | .inr _,_,_,_,_ => False
  | .inl x,k,h,p,t => ∃ w : GoodWorld h x, w.val = p ∧ Failed base (checkpoint select x k) n (w,t)

noncomputable def loss (n k : ℕ) : ℚ :=
  (5*k*(2^131)^n + alphabet.card*(5*(2^131-k)^n) : ℕ) / ((alphabet.card * (2^131)^n : ℕ) : ℚ)

theorem denominator (base : Tuple) (n : ℕ) : 0 < alphabet.card * (2^131)^n := by
  have live : alphabet.Nonempty := ⟨ring (base.get 0),mem_image.mpr ⟨_,mem_univ _,rfl⟩⟩
  exact Nat.mul_pos (card_pos.mpr live) (pow_pos (by decide) _)

theorem all_tapes (h : AkitaTerminalPoolOrbit.History) (n : ℕ) :
    mass h (fun _ (_ : Tape n) => True) = (Nat.card {p : World // Agrees p h} : ℚ) * ((2^131 : ℕ) : ℚ)^n := by
  simp only [mass,PermutationCheckpoint.worlds,and_true,sum_const,nsmul_eq_mul]
  rw [mul_comm]
  congr 1
  simp [Tape,Word,AkitaSharedPool.Code]
  rfl

open scoped Classical in
theorem forward_count {α : Type*} (select : α → Option State) (base : Tuple) (n k : ℕ) (positive : 0 < k)
    (x : State) (next : State → OracleRun α) (h : AkitaTerminalPoolOrbit.History)
    (Q : ℕ) (bounded : (checkpoint select x next).QueryBound Q) :
    mass h (atForward select base n (.inl x) next h) ≤ loss n k * mass h (fun _ (_ : Tape n) => True) := by
  classical
  let verify := checkpoint select x next
  let G := GoodWorld h x
  let A := {z : World × Tape n // Agrees z.1 h ∧ atForward select base n (.inl x) next h z.1 z.2}
  let B := {z : G × Tape n // Failed base verify n z}
  let f (z : A) : B := ⟨(z.property.2.choose,z.val.2),z.property.2.choose_spec.2⟩
  have inject : Function.Injective f := by
    intro u v eqn
    apply Subtype.ext
    apply Prod.ext
    · exact u.property.2.choose_spec.1.symm.trans
        ((congrArg (fun b : B => b.val.1.val) eqn).trans v.property.2.choose_spec.1)
    · exact congrArg (fun b : B => b.val.2) eqn
  have worlds : Nat.card G ≤ Nat.card {p : World // Agrees p h} :=
    Nat.card_le_card_of_injective (fun w : G => (⟨w.val,w.property.1⟩ : {p : World // Agrees p h}))
      (fun _ _ eqn => Subtype.ext (congrArg (fun z : {p : World // Agrees p h} => z.val) eqn))
  let numerator := 5*k*(2^131)^n + alphabet.card*(5*(2^131-k)^n)
  have count : alphabet.card * Nat.card A ≤ Nat.card {p : World // Agrees p h} * numerator :=
    (Nat.mul_le_mul_left _ (Nat.card_le_card_of_injective f inject)).trans
      ((group_failure h x base verify Q bounded n k positive).trans (Nat.mul_le_mul_right _ worlds))
  rw [mass_count,all_tapes,loss]
  change (Nat.card A : ℚ) ≤ (numerator : ℚ) / ((alphabet.card * (2^131)^n : ℕ) : ℚ) * _
  rw [div_mul_eq_mul_div,le_div_iff₀ (by exact_mod_cast denominator base n),Nat.cast_mul,Nat.cast_pow]
  have bound : (alphabet.card : ℚ) * Nat.card A ≤ (Nat.card {p : World // Agrees p h} : ℚ) * numerator := by exact_mod_cast count
  nlinarith only [mul_le_mul_of_nonneg_right bound (show (0:ℚ) ≤ ((2^131 : ℕ) : ℚ)^n by positivity)]

theorem checkpoint_run {α : Type*} (select : α → Option State) (x : State) (next : State → OracleRun α) (p : World) :
    (checkpoint select x next).runCount (PermQuery.answer p) =
      ((OracleComp.query (.inl x) next).runCount (PermQuery.answer p)).map (fun file => decide (select file = some x)) id := by
  rw [checkpoint,OracleSearch.bind_count]
  cases (OracleComp.query (.inl x) next).runCount (PermQuery.answer p)
  simp [OracleComp.runCount]

theorem query_visits {α : Type*} (select : α → Option State) (base : Tuple) (n k : ℕ) (positive : 0 < k)
    (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History) (Q : ℕ) (bounded : a.QueryBound Q) :
    mass h (visits (atForward select base n) a h) ≤ Q * loss n k * mass h (fun _ (_ : Tape n) => True) := by
  have nonneg : 0 ≤ loss n k := by unfold loss; positivity
  apply total _ _ nonneg ((dom h).card+Q) _ a h Q bounded le_rfl
  intro t next old m bound _
  cases t with
  | inr y =>
    simp only [atForward,mass,PermutationCheckpoint.worlds,and_false,Nat.card_eq_fintype_card,Fintype.card_subtype,
      filter_false,card_empty,Nat.cast_zero,sum_const_zero]
    exact mul_nonneg nonneg (sum_nonneg fun _ _ => Nat.cast_nonneg _)
  | inl x =>
    apply forward_count select base n k positive x next old (m+1)
    unfold checkpoint
    change ((OracleComp.query (.inl x) next).bind _).QueryBound ((m+1)+0)
    apply OracleComp.QueryBound.bind bound (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro v _
    exact .pure _ 0

def Chosen {α : Type*} (select : α → Option State) (base : Tuple) (n : ℕ)
    (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History) (p : World) (tape : Tape n) : Prop :=
  ∃ file x, ∃ site : SelectedCheckpoint.Site State α,
    (SelectedCheckpoint.replay select a h).run (PermQuery.answer p) = (file,some (x,.found site)) ∧
      atForward select base n (.inl x) site.next site.before p tape

theorem visited {α : Type*} (select : α → Option State) (base : Tuple) (n : ℕ)
    (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History) (p : World) (tape : Tape n)
    (failed : Chosen select base n a h p tape) : visits (atForward select base n) a h p tape := by
  obtain ⟨file,x,site,output,bad⟩ := failed
  rw [SelectedCheckpoint.replay_result] at output
  have found := congrArg Prod.snd output
  dsimp only at found
  cases picked : select (a.run (PermQuery.answer p)) with
  | none => simp [picked] at found
  | some y =>
    simp only [picked,Option.map_some,Option.some.injEq,Prod.mk.injEq] at found
    obtain ⟨rfl,ok⟩ := found
    unfold SelectedCheckpoint.inspect at ok
    split at ok
    next => contradiction
    next => exact SelectedCheckpoint.found_visit _ _ _ _ _ _ _ ok bad

theorem selected_failure {α : Type*} (select : α → Option State) (base : Tuple) (n k : ℕ) (positive : 0 < k)
    (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History) (Q : ℕ) (bounded : a.QueryBound Q) :
    (SelectedCheckpoint.replay select a h).QueryBound (Q+Q) ∧
      mass h (Chosen select base n a h) ≤ Q * loss n k * mass h (fun _ (_ : Tape n) => True) := by
  refine ⟨SelectedCheckpoint.replay_budget select a h Q bounded,le_trans ?_ (query_visits select base n k positive a h Q bounded)⟩
  exact PermutationVisits.mono _ _ _ (fun p _ t => visited select base n a h p t)

open SelectedCheckpoint (Site)

def AtSite {α : Type*} (select : α → Option State) (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History)
    (p : World) (x : State) (site : Site State α) :=
  (SelectedCheckpoint.replay select a h).run (PermQuery.answer p) = (a.run (PermQuery.answer p),some (x,.found site))

theorem at_site {α : Type*} (select : α → Option State) (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History)
    (p : World) (old : Agrees p h) (x : State) (site : Site State α) (atSite : AtSite select a h p x site) :
    select (a.run (PermQuery.answer p)) = some x ∧ Agrees p site.before ∧ x ∉ site.before.map Prod.fst ∧
      ∀ q : World, Agrees q site.before →
        a.run (PermQuery.answer q) = (site.next (q x)).run (PermQuery.answer q) := by
  unfold AtSite at atSite
  rw [SelectedCheckpoint.replay_result] at atSite
  have found := congrArg Prod.snd atSite
  dsimp only at found
  cases picked : select (a.run (PermQuery.answer p)) with
  | none => simp [picked] at found
  | some y =>
    simp only [picked,Option.map_some,Option.some.injEq,Prod.mk.injEq] at found
    obtain ⟨rfl,ok⟩ := found
    unfold SelectedCheckpoint.inspect at ok
    split at ok
    next => contradiction
    next free =>
      obtain ⟨before,fresh,resume⟩ := SelectedCheckpoint.located _ _ _ _ old free site ok
      exact ⟨rfl,before,fresh,fun q consistent => (resume q consistent).1⟩

theorem output_count {T F α : Type*} (a : OracleComp T F α) (O : T → F) : (a.runCount O).1 = a.run O := by
  induction a with
  | pure => rfl
  | query t k ih => exact ih (O t)

theorem selected_again {α : Type*} (select : α → Option State) (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History)
    (p : World) (old : Agrees p h) (x : State) (site : Site State α) (atSite : AtSite select a h p x site)
    (w : GoodWorld site.before x) :
    AkitaTerminalForkTrials.accepted (checkpoint select x site.next) w = true ↔ select (a.run (PermQuery.answer w.val)) = some x := by
  have resumed := (at_site select a h p old x site atSite).2.2.2 w.val w.property.1
  unfold AkitaTerminalForkTrials.accepted
  rw [checkpoint_run,Prod.map_fst,output_count,resumed,decide_eq_true_eq]
  rfl

def Available {α : Type*} (select : α → Option State) (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History)
    (p : World) := ∃ x site, AtSite select a h p x site ∧ ∃ w : GoodWorld site.before x, w.val = p

def Uncovered {α : Type*} (select : α → Option State) (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History)
    (p : World) := (select (a.run (PermQuery.answer p))).isSome = true ∧ ¬ Available select a h p

def Recovered {α : Type*} (select : α → Option State) (base : Tuple) (n : ℕ) (a : OracleRun α)
    (h : AkitaTerminalPoolOrbit.History) (p : World) (t : Tape n) :=
  ∃ x site, AtSite select a h p x site ∧ ∃ w : GoodWorld site.before x, w.val = p ∧ ¬ Miss base (checkpoint select x site.next) n w t

def Lost {α : Type*} (select : α → Option State) (base : Tuple) (n : ℕ) (a : OracleRun α)
    (h : AkitaTerminalPoolOrbit.History) (p : World) (t : Tape n) :=
  (select (a.run (PermQuery.answer p))).isSome = true ∧ ¬ Recovered select base n a h p t

theorem loss_split {α : Type*} (select : α → Option State) (base : Tuple) (n : ℕ) (a : OracleRun α)
    (h : AkitaTerminalPoolOrbit.History) (p : World) (old : Agrees p h) (t : Tape n)
    (lost : Lost select base n a h p t) :
    Uncovered select a h p ∨ Chosen select base n a h p t := by
  classical
  by_cases covered : Available select a h p
  · obtain ⟨x,s,site,w,rfl⟩ := covered
    have miss : Miss base (checkpoint select x s.next) n w t :=
      Classical.byContradiction fun no => lost.2 ⟨x,s,site,w,rfl,no⟩
    have live := (selected_again select a h w.val old x s site w).mpr (at_site select a h w.val old x s site).1
    exact Or.inr ⟨_,x,s,site,w,rfl,live,miss⟩
  · exact Or.inl ⟨lost.1,covered⟩

theorem recovery_loss {α : Type*} (select : α → Option State) (base : Tuple) (n k : ℕ) (positive : 0 < k)
    (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History) (Q : ℕ) (bounded : a.QueryBound Q) :
    mass h (Lost select base n a h) ≤ mass h (fun p (_ : Tape n) => Uncovered select a h p) +
      Q * loss n k * mass h (fun _ (_ : Tape n) => True) := by
  let prior := fun p (_ : Tape n) => Uncovered select a h p
  have inc : mass h (Lost select base n a h) ≤ mass h (fun p t => prior p t ∨ Chosen select base n a h p t) := by
    exact PermutationVisits.mono _ _ _ (fun p old t => loss_split select base n a h p old t)
  exact (inc.trans (subadd h prior _)).trans (add_le_add_right (selected_failure select base n k positive a h Q bounded).2 _)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalCheckpointSearch
