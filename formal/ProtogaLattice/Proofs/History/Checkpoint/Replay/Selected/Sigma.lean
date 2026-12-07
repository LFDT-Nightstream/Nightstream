import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Ring

import ProtogaLattice.Proofs.History.Checkpoint.Replay.Terminal.Sigma
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Selected.Sumcheck

/-! # Evidence at the selected stacking challenge -/

namespace ProtogaLattice.Exec.IVC.CheckpointSelectedSigma
open LaneCost Protocols.IVC CheckpointDeciderLine CheckpointOriginalInitial CheckpointTerminalSigma
  CheckpointPermutation CheckpointRoundOrder AdaptiveFoldGame.HistoryFoldCollision
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus candidateRow equation sigmaSite

open CheckpointFullOutput in
private theorem ring_mean (z : CheckpointRingFork.R × CheckpointRingFork.R) (h : Hist Block) (ref : Completion h)
    (x : Block) (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16) :
    (𝔼 q : Completion h, CheckpointFullRetry.flag (CheckpointPairRing.ringRoot z (q.val x))) ≤
      CheckpointPairRing.affineLoss h.length := by
  let anchor : Unused h := ⟨ref.val x,current_unused fresh ref⟩
  let _ : Nonempty (Reference x anchor.val h) := ⟨(split fresh anchor ref).1⟩
  rw [independent fresh anchor]
  simp only [show ∀ r : Reference x anchor.val h, ∀ y : Unused h, ((split fresh anchor).symm (r,y)).val x = y.val
    from fun _ _ => replace_at ..,Fintype.expect_const]
  exact CheckpointPairRing.ring_mass z h _ le_rfl room

private theorem root_of_masked_row (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (side : Bool) (nz : candidateRow k f p side ≠ 0) (same : candidateRow k f p = candidateRow k g q)
    (addr : sigmaSite k g q = sigmaSite k f p) (masked : ¬(equation k g q).Nonzero) :
    let row := candidateRow k f p side
    CheckpointPairRing.ringRoot (row 0,row 1) (q (sigmaSite k f p)) = true := by
  intro row
  have vanishes := zero_equation_sigma k g q masked side
  change candidateRow k g q side 0 + (verifierChallenges k g q).σ.toRq * candidateRow k g q side 1 = 0 at vanishes
  rw [←same,physical_sigma,addr] at vanishes
  apply decide_eq_true
  refine ⟨?_,vanishes⟩
  intro zero
  apply nz
  funext i
  fin_cases i
  · exact congrArg Prod.fst zero
  · exact congrArg Prod.snd zero

section
open CheckpointOriginalChallenge CheckpointOriginalSite CheckpointFullOutput Finset
private theorem sample_sigma_rate (k : KeyInput) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (depth : f.folds < 64) (side : Bool) (nz : candidateRow k f p side ≠ 0)
    (h : Hist Block) {T : Type} [Fintype T] (sample : T → Completion h) (loss : ℝ)
    (left : ∀ e ∈ (calls k f p).trace p, e ∈ h)
    (rate : let row := candidateRow k f p side; (𝔼 t, CheckpointFullRetry.flag
      (CheckpointPairRing.ringRoot (row 0,row 1) ((sample t).val (sigmaSite k f p)))) ≤ loss) :
    (𝔼 t, let q := sample t; if ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running) (log : Hist Block),
      evalWithAnswerFn (answers q.val) (CheckpointSetupFold.compute k g) = some u ∧
      (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness ∧
      fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧
      sigmaSite k g q.val = sigmaSite k f p ∧
      RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} log ∧
      (∀ e ∈ h, e ∈ log) ∧ (∀ e ∈ (calls k g q.val).trace q.val, e ∈ log) ∧
      ¬ Report k f.witness g.witness ∧ ¬(equation k g q.val).Nonzero then (1:ℝ) else 0) ≤ loss := by
  have anchor := inner_bounded k f f p computed opened rfl
  apply le_trans _ rate
  apply Finset.expect_le_expect
  intro t _
  generalize sample t = q
  dsimp only
  split
  next hit =>
    obtain ⟨g,u,log,computed,opened,st,addr,unique,sub,right,quiet,masked⟩ := hit
    have saved := (zero_fresh_bounded k f _ _ _ _ zero anchor (inner_bounded k f g q.val computed opened st)).resolve_right quiet
    have idx : g.folds = f.folds := congrArg (fun s => s.index) st
    have same := physical_rows k f g p q.val depth (idx ▸ depth) st.symm saved log unique
      (fun e he => sub e (left e he)) right addr.symm (fun e he => q.property e (left e he))
    rw [root_of_masked_row k f g p q.val side nz same addr masked]
    exact le_rfl
  next => exact CheckpointFullRetry.flag_lo _

theorem inner_sigma_rate (k : KeyInput) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (depth : f.folds < 64) (side : Bool) (nz : candidateRow k f p side ≠ 0)
    (h : Hist Block) (ref : Completion h) (free : sigmaSite k f p ∉ h.map Prod.fst)
    (room : h.length < Params.v1Modulus^16) (left : ∀ e ∈ (calls k f p).trace p, e ∈ h) :
    (𝔼 q : Completion h, if ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running) (log : Hist Block),
      evalWithAnswerFn (answers q.val) (CheckpointSetupFold.compute k g) = some u ∧
      (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness ∧
      fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧
      sigmaSite k g q.val = sigmaSite k f p ∧
      RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} log ∧
      (∀ e ∈ h, e ∈ log) ∧ (∀ e ∈ (calls k g q.val).trace q.val, e ∈ log) ∧
      ¬ Report k f.witness g.witness ∧ ¬(equation k g q.val).Nonzero then (1:ℝ) else 0) ≤
      CheckpointPairRing.affineLoss h.length := by
  let row := candidateRow k f p side
  exact sample_sigma_rate k f p computed opened zero depth side nz h id _ left (ring_mean (row 0,row 1) h ref _ free room)

attribute [local irreducible] blockCodec draw proposal CheckpointPairRing.ringRoot in
set_option maxRecDepth 8192 in
theorem finite_sigma_rate (k : KeyInput) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (depth : f.folds < 64) (side : Bool) (nz : candidateRow k f p side ≠ 0)
    (h : Hist Block) (ref : Completion h) (free : sigmaSite k f p ∉ h.map Prod.fst)
    (room : h.length < Params.v1Modulus^16) (slack : ℕ) (left : ∀ e ∈ (calls k f p).trace p, e ∈ h) :
    let available : Nonempty (Unused h) := ⟨⟨ref.val (sigmaSite k f p),current_unused free ref⟩⟩
    let sample := fun bits => proposal blockCodec h free available ref (draw blockCodec h available slack bits)
    (𝔼 bits, let q := sample bits; if ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running) (log : Hist Block),
      evalWithAnswerFn (answers q.val) (CheckpointSetupFold.compute k g) = some u ∧
      (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness ∧
      fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧
      sigmaSite k g q.val = sigmaSite k f p ∧
      RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} log ∧
      (∀ e ∈ h, e ∈ log) ∧ (∀ e ∈ (calls k g q.val).trace q.val, e ∈ log) ∧
      ¬ Report k f.witness g.witness ∧ ¬(equation k g q.val).Nonzero then (1:ℝ) else 0) ≤ CheckpointPairRing.affineLoss h.length + 1/2^slack := by
  intro available sample
  apply sample_sigma_rate k f p computed opened zero depth side nz h sample _ left
  let row := candidateRow k f p side
  let score b := CheckpointFullRetry.flag (CheckpointPairRing.ringRoot (row 0,row 1) b)
  change (𝔼 bits, score ((sample bits).val (sigmaSite k f p))) ≤ _
  exact proposal_output_mean_le blockCodec h free available ref slack score
    (fun _ => CheckpointFullRetry.flag_lo _) (fun _ => CheckpointFullRetry.flag_hi _)
    (CheckpointPairRing.ring_mass (row 0,row 1) h _ le_rfl room)

end

open CheckpointFullOutput Finset in
theorem capacity_mean {α : Type} (k : KeyInput) (history : Hist Block) (ref : Completion history)
    (B : RoK.OracleComp (RoK.PermQuery Block) Block α) (n : ℕ) (calls : B.QueryBound n) :
    let roots : Finset (Fin Duplex.capacity → Fin Params.v1Modulus) := {Duplex.rootOf (tag k.app (List.ofFn k.seed))}
    let esc := RoK.PermEscapes (RoK.capEsc roots) B history
    (𝔼 q : Completion history, @ite ℝ (esc q.val) (Classical.propDecidable _) 1 0) ≤
      (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (RoK.dom history).card n : ℚ) := by
  intro roots esc
  apply le_trans (CheckpointPresetRetry.mass_indicator history esc).le
  have pos : 0 < #{q : Equiv.Perm Block | RoK.Agrees q history} :=
    card_pos.mpr ⟨ref.val,mem_filter.mpr ⟨mem_univ _,ref.property⟩⟩
  have cost := RoK.card_permEscapes_le_of_agrees (RoK.capEsc roots) (fun i => (2*i+1+1)*Params.v1Modulus^12)
    (fun m t _ => (by simpa [roots] using RoK.card_capEsc_le roots m t))
    calls history
  have bound := (Rat.cast_le (K := ℝ)).mpr ((div_le_iff₀ (by exact_mod_cast pos)).mpr cost)
  push_cast at bound
  convert! bound using 1
  congr 2
  apply congrArg Finset.card
  ext v
  simp only [Finset.mem_filter,esc]

open CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery Finset in
theorem selected_sigma (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (sigmaSite k f p.val) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (side : Bool) (nonzero : candidateRow k f p.val side ≠ 0) :
    let x := sigmaSite k f p.val
    (𝔼 q : Completion cp.before, if ∃ g,
      let bytes := (cp.next (q.val x)).run (answer q.val)
      readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q.val = true ∧
      sigmaSite k g q.val = x ∧ fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∧
      f.witness = g.witness ∧ ¬(equation k g q.val).Nonzero then (1:ℝ) else 0) ≤
      CheckpointPairRing.affineLoss cp.before.length +
      (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (RoK.dom cp.before).card (queries+allowance) : ℚ) := by
  intro x
  let history := cp.before
  let roots : Finset (Fin Duplex.capacity → Fin Params.v1Modulus) := {Duplex.rootOf (tag k.app (List.ofFn k.seed))}
  let B := CheckpointOriginalFoldTrace.program k.seed A allowance
  let esc := RoK.PermEscapes (RoK.capEsc roots) B history
  let _ (v : Equiv.Perm Block) : Decidable (esc v) := Classical.propDecidable _

  let row := candidateRow k f p.val side
  let z := (row 0,row 1)
  have orig := CheckpointSelectedSumcheck.checked_trace k f h A allowance total p.val _ x
    (through_query k f p.val).sublist read pass
  have left := orig.2.2 ordered cp found
  unfold RoK.SelectedCheckpoint.inspect at found
  split at found
  · contradiction
  next fresh =>
    have site := RoK.SelectedCheckpoint.located x A h p.val p.property fresh cp found
    have affine := ring_mean z history ⟨p.val,site.1⟩ x site.2.1 room
    have cap := capacity_mean k history ⟨p.val,site.1⟩ B _ (CheckpointOriginalFoldTrace.calls k.seed A queries allowance budget)
    apply le_trans _ (add_le_add affine cap)
    rw [←Finset.expect_add_distrib]
    apply Finset.expect_le_expect
    intro q _
    split
    next hit =>
      obtain ⟨g,rd,ok,addr,st,saved,vanish⟩ := hit
      rw [←(site.2.2 q.val q.property).1] at rd ok
      by_cases bad : esc q.val
      · rw [ite_eq_left bad]
        linarith [CheckpointFullRetry.flag_lo (CheckpointPairRing.ringRoot z (q.val x))]
      · rw [ite_eq_right bad,add_zero]
        have alt := CheckpointSelectedSumcheck.checked_trace k g history A allowance total q.val _ _
          (through_query k g q.val).sublist rd ok
        have clean := fun hit => bad ((RoK.permEscapes_iff_traceEscapes _ _ _ _).mpr hit)
        have joined := RoK.chainsUnique_known (σ := q.val) (fun _ he => RoK.OracleComp.eq_of_mem_trace (A := B) he)
          q.property unique clean
        have same := physical_rows k f g p.val q.val orig.1 alt.1 st saved _ joined
          (fun e he => RoK.mem_known.mpr (.inl (left e he))) alt.2.1 addr.symm (fun e he => q.property e (left e he))
        have win := root_of_masked_row k f g p.val q.val side nonzero same addr vanish
        rw [win]; exact le_rfl
    next => exact add_nonneg (CheckpointFullRetry.flag_lo _) (by split <;> norm_num)

def Matches (k : KeyInput) (f g : FoldClaim k.lane.types) (bytes : List Bool) (x : Block)
    (q : Equiv.Perm Block) (allowance total : ℕ) : Prop :=
  readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true ∧
  sigmaSite k g q = x ∧ fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g

open CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery Finset in
attribute [local irreducible] readFold CheckpointOriginalVerifier.inspect in
set_option maxRecDepth 8192 in

theorem selected_evidence (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (zero : f.fresh.1 = 0) (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (sigmaSite k f p.val) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (side : Bool) (nonzero : candidateRow k f p.val side ≠ 0) :
    let x := sigmaSite k f p.val
    let matched := fun (q : Completion cp.before) g => Matches k f g ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total
    (𝔼 q, if ∃ g, matched q g ∧ (Report k f.witness g.witness ∨ (equation k g q.val).Nonzero) then (0:ℝ) else 1) ≤
      (𝔼 q, if ∃ g, matched q g then (0:ℝ) else 1) +
        (CheckpointPairRing.affineLoss cp.before.length +
          (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
            (RoK.dom cp.before).card (queries+allowance) : ℚ)) := by
  intro x matched
  have cost := selected_sigma k f h A queries allowance total budget p read pass ordered cp found unique room side nonzero
  have anchor := matching_return k f f _ allowance total p.val read pass rfl
  apply le_trans _ (add_le_add_right cost _)
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro q _
  split
  next => split <;> split <;> norm_num
  next absent =>
    by_cases any : ∃ g, matched q g
    · obtain ⟨g,m⟩ := any
      have witness := matching_witness k f g f.witness zero allowance _ _ p.val anchor _ allowance total q.val m.1 m.2.1 m.2.2.2.symm
      rcases witness with saved | report
      · have hidden := fun live => absent ⟨g,m,Or.inr live⟩
        rw [ite_eq_left (show ∃ g, matched q g from ⟨g,m⟩),ite_eq_left (Exists.intro g ⟨m.1,m.2.1,m.2.2.1,m.2.2.2,saved,hidden⟩)]
        norm_num
      · exact (absent ⟨g,m,Or.inl report⟩).elim
    · rw [ite_eq_right any]
      split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointSelectedSigma
