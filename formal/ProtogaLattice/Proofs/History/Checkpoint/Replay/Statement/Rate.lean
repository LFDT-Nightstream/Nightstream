import ProtogaLattice.Proofs.History.Checkpoint.Replay.Terminal.Statement

/-! # Reading discrepancies on the original statement -/

namespace ProtogaLattice.Exec.IVC.CheckpointStatementRate
open AdaptiveFoldGame.Kind14History LaneCost Protocols.IVC CheckpointDeciderLine CheckpointOriginalInitial CheckpointPermutation
  AdaptiveFoldGame.HistoryFoldCollision CheckpointFullOutput CheckpointOriginalFoldTrace
  CheckpointTerminalStatement RoK RoK.PermQuery Finset
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus readFold CheckpointOriginalVerifier.inspect sigmaSite checkDigest

def Physical (k : KeyInput) (g : FoldClaim k.lane.types) (bytes : List Bool) (x : Block) (q : Equiv.Perm Block)
    (allowance total : ℕ) : Prop :=
  readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true ∧ sigmaSite k g q = x

noncomputable def located (k : KeyInput) (f : FoldClaim k.lane.types) (x : Block)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (queries allowance total : ℕ) : ℝ × ℝ :=
  let returned := fun (q : Completion cp.before) g =>
    Physical k g ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total
  let evidence := fun (q : Completion cp.before) (g : FoldClaim k.lane.types) =>
    fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∨
    (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = true
  ((𝔼 q, if ∃ g, returned q g ∧ evidence q g then (0:ℝ) else 1),
    (𝔼 q, if ∃ g, returned q g then (0:ℝ) else 1) +
      (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) (dom cp.before).card (queries+allowance) : ℚ))

noncomputable def original (h : Hist Block) (z : Seed) (A : Producer) (queries allowance total : ℕ)
    (p : Completion h) : ℝ × ℝ :=
  let bytes := A.run (answer p.val)
  match readFold z bytes with
  | none => (0,0)
  | some ⟨k,f⟩ =>
    if (CheckpointOriginalVerifier.inspect z bytes allowance total).run p.val then
      let x := sigmaSite k f p.val
      match (SelectedCheckpoint.inspect x A h).run (answer p.val) with
      | .found cp =>
        if ¬ Unordered h z A allowance p.val ∧ ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn z))} cp.before then
          located k f x cp queries allowance total
        else (1,1)
      | _ => (1,1)
    else (0,0)


set_option maxRecDepth 8192 in
private theorem pointwise (h : Hist Block) (z : Seed) (A : Producer) (queries allowance total : ℕ)
    (budget : A.QueryBound queries) (p : Completion h) :
    let s := original h z A queries allowance total p
    s.1 - s.2 ≤ if CheckpointOriginalDigest.Changed .running h z A allowance p.val then (1:ℝ) else 0 := by
  dsimp only [original]
  have nonneg : 0 ≤ (if CheckpointOriginalDigest.Changed .running h z A allowance p.val then (1:ℝ) else 0) := by split <;> norm_num
  split
  next => simpa only [sub_self] using nonneg
  next k f rd =>
    have seed := readFold_seed rd
    subst z
    split
    next pass =>
      split
      next cp found =>
        split
        next good =>
          have base := selected k f h A queries allowance total budget p rd pass good.1 cp found good.2
          unfold located
          dsimp only
          rw [sub_le_iff_le_add,add_left_comm]
          apply le_trans _ (add_le_add_right base _)
          rw [←expect_add_distrib]
          apply expect_le_expect
          intro q _
          split
          next => split <;> split <;> norm_num
          next failed =>
            split
            next hit =>
              obtain ⟨g,m⟩ := hit
              have no := fun ok => failed ⟨g,m,ok⟩
              rw [ite_eq_left]
              · norm_num
              · exact ⟨g,m.1,m.2.1,m.2.2,fun eq => no (.inl eq),Bool.eq_false_iff.mpr (fun yes => no (.inr yes))⟩
            next => split <;> norm_num
        next => simpa only [sub_self] using nonneg
      next => simpa only [sub_self] using nonneg
    next => simpa only [sub_self] using nonneg

theorem rate (h : Hist Block) (ref : Completion h) (z : Seed) (A : Producer) (queries allowance total : ℕ)
    (budget : A.QueryBound queries) :
    let s := original h z A queries allowance total
    let P := (dom h).card
    let M := Fintype.card Block
    let n := queries + allowance
    (𝔼 p, (s p).1) ≤ (𝔼 p, (s p).2) + ((permEscapeSum (fun i => (2*i+1+CheckpointOriginalDigest.roots.card)*Params.v1Modulus^12) M P n +
      permEscapeSum (fun i => (i+1)*Params.v1Modulus^12) M P n : ℚ) : ℝ) := by
  intro s P M n
  rw [add_comm,←sub_le_iff_le_add,←expect_sub_distrib]
  apply (expect_le_expect (fun p _ => pointwise h z A queries allowance total budget p)).trans
  rw [CheckpointPresetRetry.mass_indicator]
  have bound := CheckpointOriginalDigest.rate .running h ref.val ref.property z A queries allowance budget
  dsimp only at bound
  simpa only [Rat.cast_div,Rat.cast_natCast] using (Rat.cast_le (K := ℝ)).mpr bound

open AdaptiveFoldGame AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile CheckpointOriginalStack CheckpointStatementVisit

noncomputable def originalReadings (app : Application) (z : Seed) (A : Producer) (h : Hist Block)
    (queries allowance total trials : ℕ) (p : Completion h) : ℝ × ℝ :=
  let bs := A.run (answer p.val)
  match readFold z bs with
  | none => (0,0)
  | some ⟨k,f⟩ =>
    if k.app = app ∧ (CheckpointOriginalVerifier.inspect z bs allowance total).run p.val = true ∧
       f.fresh.1 = 0 ∧ ReadingMismatch k f p.val then
      match (SelectedCheckpoint.inspect (stackingState k f p.val).block A h).run (answer p.val) with
      | .found cp =>
        if (∀ src, ¬ CheckpointOriginalDigest.Changed src h z A allowance p.val) ∧ ¬ Unordered h z A allowance p.val ∧
            ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn z))} cp.before ∧ cp.before.length < Params.v1Modulus^16 then
          stackingAt k f p.val cp queries allowance total trials
        else (1,1)
      | _ => (1,0)
    else (0,0)

theorem original_reading_rate (app : Application) (z : Seed) (A : Producer) (h : Hist Block) (ref : Completion h)
    (queries allowance total trials : ℕ) (budget : A.QueryBound queries) (room : h.length+queries < Params.v1Modulus^5) :
    let run := originalReadings app z A h queries allowance total trials
    let choose := address .stacking (fun a => decide (a = app)) z allowance total
    (𝔼 p, (run p).1) ≤ (𝔼 p, unavailable choose A h p) + queries/((trials:ℝ)+1) + (𝔼 p, (run p).2) := by
  intro run choose
  apply le_trans _ (add_le_add ((physical .stacking (fun a => decide (a = app)) z A h ref queries allowance total trials budget room).1) le_rfl)
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro p _
  have nn : 0 ≤ CheckpointStatementVisit.selected choose A h trials false p := by
    unfold CheckpointStatementVisit.selected
    split
    · rfl
    · split
      next cp eq =>
        simp only [Bool.false_eq_true,ite_false]
        apply expect_nonneg
        intro bits _
        cases (sample choose _ cp trials bits).1 <;> simp [Retry.miss]
      next => norm_num
  dsimp only [run,originalReadings]
  split
  next => simpa only [add_zero] using nn
  next k f rd =>
    have seed := readFold_seed rd
    subst z
    split
    next yes =>
      obtain ⟨appEq,pass,zero,wrong⟩ := yes
      subst app
      let x := (stackingState k f p.val).block
      have addr : choose (A.run (answer p.val)) p.val = some x := (address_iff ..).mpr ⟨k,f,rd,by simp,pass,rfl⟩
      split
      next cp found =>
        split
        next gates =>
          have localRate := selected_stacking_rows k f h A queries allowance total trials budget p rd pass gates.1 zero wrong gates.2.1 cp found gates.2.2.1 gates.2.2.2
          have orig := found
          unfold SelectedCheckpoint.inspect at orig
          split at orig
          · cases orig
          next fresh =>
            let _ : Nonempty (Completion cp.before) := ⟨⟨p.val,(SelectedCheckpoint.located x A h p.val p.property fresh cp orig).1⟩⟩
            let accept := fun q : Completion cp.before => CheckpointStatementVisit.accepts choose x cp.next cp.before q.val
            have exhausted : (𝔼 coins, Retry.miss (fun _ => false) (Retry.search accept trials coins).1) = (Retry.rejects accept)^trials := by
              rw [Retry.failure]; simp [Retry.badMass,Retry.miss]
            simpa only [CheckpointStatementVisit.selected,addr,found,Bool.false_eq_true,ite_false,sample,exhausted,choose,x,accept] using localRate
        next => linarith
      next absent =>
        unfold CheckpointStatementVisit.selected
        dsimp only [choose] at addr
        rw [addr]
        cases ret : (SelectedCheckpoint.inspect x A h).run (answer p.val) with
        | found cp => exact (absent cp ret).elim
        | absent | inverse | previous => simp [ret]
    next => simpa only [add_zero] using nn
end ProtogaLattice.Exec.IVC.CheckpointStatementRate
