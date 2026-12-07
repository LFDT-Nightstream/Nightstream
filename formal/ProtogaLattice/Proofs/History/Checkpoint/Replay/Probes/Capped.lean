import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Agreement
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Full.Trial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.StageCharge

/-! # Checked binding reports for discrepancies at a capped pair’s selected query -/

namespace ProtogaLattice.Exec.IVC.CheckpointCappedProbe
open CheckpointFinalBlock CheckpointBlockMatch CheckpointBlockLeaf AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockWork CheckpointBlockVisit
  CheckpointPairCertificate CheckpointPairProgram CheckpointReplayResidual CheckpointPermutation
  CheckpointReplayMatch CheckpointPhysicalReport CheckpointFullOutput CheckpointBlockExposure RoK.SelectedCheckpoint
  CheckpointNestedBlock Finset Fintype
open scoped Classical BigOperators

structure Probe (F V W S : Type) where
  input : F → W → S
  rejects : W → V → S → Bool

variable (a : Application) (seed : List UInt8) (probe : Probe (File a seed) (Reading a seed) World Block) (A : Producer a seed) (slack n L : ℕ)
  (tape : Retry.Tape (Coin slack) n) (x : Block) (h : Hist Block)

noncomputable abbrev address (v : Reading a seed) (p : World) := probe.input v.original.1 p

noncomputable def child (p : World) : Option (Reading a seed) :=
  ((attemptPair a seed A slack n L tape).run p).filter fun v => decide (
    Clean a seed (guardedRun a seed A) p ∧
    probe.rejects p v (p (address a seed probe v p)) = true ∧
    ∃ s : Site Block (Option (Row a seed)), (inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s ∧ s.before = h)

def Stable : Prop :=
  ∀ (p q : World) (v u : Reading a seed), (attemptPair a seed A slack n L tape).run p = some v →
    (attemptPair a seed A slack n L tape).run q = some u →
    Clean a seed (guardedRun a seed A) p → Clean a seed (guardedRun a seed A) q →
    ∀ s, (inspect (address a seed probe v p) (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s →
      RoK.Agrees q s.before → address a seed probe v p = address a seed probe u q →
      (∀ y, probe.rejects p v y = probe.rejects q u y) ∨
        ∃ b, report a seed v u = some b ∧ checkBytes a seed b = true

def Located : Prop :=
  ∀ (p : World) (v : Reading a seed), (attemptPair a seed A slack n L tape).run p = some v → Clean a seed (guardedRun a seed A) p →
    ∃ s, (inspect (address a seed probe v p) (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s

def Rare (N : ℕ) (rate : ℝ) : Prop :=
  ∀ (p : World) (v : Reading a seed) (h : Hist Block), h.length ≤ N →
    (𝔼 y : Unused h, CheckpointFullRetry.flag (probe.rejects p v y.val)) ≤ rate

variable {x h} (fresh : x ∉ h.map Prod.fst)

noncomputable abbrev trial :=
  CheckpointFullTrial.run (address a seed probe) probe.rejects fresh (child a seed probe A slack n L tape x h)

noncomputable def wire (p : CheckpointFullOutput.Completion h) (k padding : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin padding) k) :=
  (trial a seed probe A slack n L tape fresh p k padding bits).bind fun r => report a seed r.1 r.2.2

theorem produces (stable : Stable a seed probe A slack n L tape) (p : CheckpointFullOutput.Completion h) (k padding : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin padding) k)
    (v u : Reading a seed) (q : World) (hit : trial a seed probe A slack n L tape fresh p k padding bits = some (v,q,u)) :
    ∃ b, wire a seed probe A slack n L tape fresh p k padding bits = some b ∧ checkBytes a seed b = true := by
  obtain ⟨one,two,old,new,agree,noRoot⟩ := CheckpointFullTrial.run_result (address a seed probe) probe.rejects
    fresh _ p k padding bits v u q hit
  simp only [child,Option.filter_eq_some_iff,decide_eq_true_eq] at one two
  obtain ⟨hv,clean,cross,s,site,rfl⟩ := one
  obtain ⟨hu,cleanQ,_⟩ := two
  rw [←old] at site
  rcases stable p.val q v u hv hu clean cleanQ s site agree (old.trans new.symm) with eqn | ⟨b,rep,ok⟩
  · rw [←eqn,←old,cross] at noRoot
    contradiction
  · exact ⟨b,by simp only [wire,hit,Option.bind_some,rep],ok⟩

theorem original_loss (stable : Stable a seed probe A slack n L tape) (p₀ : CheckpointFullOutput.Completion h) (k padding N : ℕ) (size : h.length ≤ N)
    (rate : ℝ) (nonneg : 0 ≤ rate) (rare : Rare a seed probe N rate) :
    (𝔼 p : CheckpointFullOutput.Completion h, win (CheckpointFullTrial.readAt (address a seed probe) x
      (child a seed probe A slack n L tape x h) p.val)) -
      (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, win (wire a seed probe A slack n L tape fresh p k padding bits)) ≤
      1/((k:ℝ)+1) + k*(1/2^padding) + rate := by
  have pass := CheckpointFullTrial.fixed_rate (address a seed probe) probe.rejects fresh
    (child a seed probe A slack n L tape x h) p₀ k padding rate nonneg
    (fun q v _ => rare q.val v h size)
  have same (p : CheckpointFullOutput.Completion h) (bits) :
      win (wire a seed probe A slack n L tape fresh p k padding bits) = win (trial a seed probe A slack n L tape fresh p k padding bits) := by
    cases result : trial a seed probe A slack n L tape fresh p k padding bits with
    | none => simp only [wire,result,Option.bind_none]; rfl
    | some t =>
      obtain ⟨b,hit,_⟩ := produces a seed probe A slack n L tape fresh stable p k padding bits t.1 t.2.2 t.2.1 result
      rw [hit]; rfl
  simp_rw [same]
  exact pass

open CheckpointStageCharge

noncomputable def reached : Meter a seed := fun x _ h _ _ p =>
  win (CheckpointFullTrial.readAt (address a seed probe) x (child a seed probe A slack n L tape x h) p.val)

noncomputable def reports (k padding : ℕ) : Meter a seed := fun _ _ _ fresh _ p =>
  𝔼 bits, win (wire a seed probe A slack n L tape fresh p k padding bits)

theorem reports_le (k padding : ℕ) (x cont h fresh fits p) :
    reports a seed probe A slack n L tape k padding x cont h fresh fits p ≤
      reached a seed probe A slack n L tape x cont h fresh fits p := by
  apply expect_le univ_nonempty
  intro bits _
  cases res : trial a seed probe A slack n L tape fresh p k padding bits with
  | none =>
    simp only [wire,res,Option.bind_none,win,Option.isSome_none,Bool.false_eq_true,ite_false,reached]
    split <;> norm_num
  | some t =>
    obtain ⟨one,_,old,_⟩ := CheckpointFullTrial.run_result (address a seed probe) probe.rejects
      fresh _ p k padding bits _ _ _ res
    have yes := (CheckpointFullTrial.accepted (address a seed probe) x _ p.val t.1).mpr ⟨one,old⟩
    simp only [reached,yes,win,Option.isSome_some,ite_true]
    split <;> norm_num

noncomputable def crossing (p : World) : ℝ :=
  if ∃ v, (attemptPair a seed A slack n L tape).run p = some v ∧ Clean a seed (guardedRun a seed A) p ∧
    probe.rejects p v (p (address a seed probe v p)) = true then 1 else 0

theorem crossing_le_reached (located : Located a seed probe A slack n L tape) (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) (p : World) :
    crossing a seed probe A slack n L tape p ≤ measured a seed (probe.input) A
      (reached a seed probe A slack n L tape) p := by
  unfold crossing
  split
  next yes =>
    obtain ⟨v,hv,clean,cross⟩ := yes
    have raw := (support a seed p A slack n tape v (uncapped a seed A slack n L p tape v hv)).2.2.2.1
    obtain ⟨s,site⟩ := located p v hv clean
    let x := address a seed probe v p
    change (inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s at site
    have ⟨agree,fresh,_⟩ := RoK.SelectedCheckpoint.located x (scanProgram a seed A) [] p
      (by simp [RoK.Agrees]) (by simp) s (by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site)
    have len := found_length x (checkedProgram a seed A) [] p s N (mixed_bound a seed _ N budget)
      (by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site)
    simp only [List.length_nil,zero_add] at len
    have fits := len.trans_lt room
    have live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5 := ⟨agree,fresh,fits⟩
    have hit : child a seed probe A slack n L tape x s.before p = some v := by
      apply Option.filter_eq_some_iff.mpr
      exact ⟨hv,decide_eq_true ⟨clean,cross,s,site,rfl⟩⟩
    have atX := (CheckpointFullTrial.accepted (address a seed probe) x _ p v).mpr ⟨hit,rfl⟩
    unfold measured
    change ¬ escape a seed A p at clean
    simp only [raw,ite_eq_right clean,←show x = probe.input v.original.1 p from rfl,
      site,dite_eq_left live,reached,atX,win,Option.isSome_some,ite_true,le_refl]
  next =>
    unfold measured
    dsimp only
    cases (scanProgram a seed A).run (RoK.PermQuery.answer p) with
    | none => exact le_rfl
    | some row =>
      dsimp only
      split
      · exact le_rfl
      · split
        next s =>
          split
          · unfold reached win; split <;> norm_num
          · exact le_rfl
        exact le_rfl

theorem adaptive (stable : Stable a seed probe A slack n L tape) (located : Located a seed probe A slack n L tape) (k padding N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) (rate : ℝ) (nonneg : 0 ≤ rate) (rare : Rare a seed probe N rate) :
    (𝔼 p : World, crossing a seed probe A slack n L tape p) ≤
      N*(1/((k:ℝ)+1) + k*(1/2^padding) + rate) +
      𝔼 p, measured a seed (probe.input) A (reports a seed probe A slack n L tape k padding) p := by
  let before := reached a seed probe A slack n L tape
  let after := reports a seed probe A slack n L tape k padding
  have bound := retained a seed (probe.input) A before after _ (fun _ => rfl)
    (reports_le a seed probe A slack n L tape k padding) _ (by positivity)
    N budget room (fun x _ h fresh _ live size => original_loss a seed probe A slack n L tape fresh stable live.some k padding N size rate nonneg rare)
  have le := Finset.expect_le_expect (s := univ) (fun p _ => crossing_le_reached a seed probe A slack n L tape located N budget room p)
  dsimp only [before,after] at bound
  linarith only [bound,le]

end ProtogaLattice.Exec.IVC.CheckpointCappedProbe
