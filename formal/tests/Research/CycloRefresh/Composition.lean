import tests.Research.CycloRefresh.Chain
import tests.Research.CycloRefresh.Transfer

/-! # Application history and error bounds for paired reset transcripts -/

namespace ProtogaLattice.Research.CycloRefresh
open ProtogaLattice.Protocols.IVC Finset Function Classical
set_option maxRecDepth 8000
set_option maxHeartbeats 1200000
noncomputable section

variable {T : Types} {m κ r : ℕ} (S : Scheme T) (rel : Relations T)
  (A : Matrix (Fin κ) (Fin m) R) (registered : Header T κ → Vec m → Prop)

structure Statement (T : Types) where
  initial : T.State
  target : T.State
  steps : ℕ

def Statement.Valid (s : Statement T) (ws : List T.Witness) : Prop :=
  ws.length = s.steps ∧ S.ValidRun s.initial ws ∧ ws.foldl S.step s.initial = s.target

structure Evidence (T : Types) (m κ : ℕ) where
  start : Cursor T m κ
  tail : List (Row T)
  first : Header T κ → Vec m → List (Row T)
  step : Header T κ → Vec m → Reset T m κ

abbrev Site (r : ℕ) := Fin r × Fin 11

structure Experiment (T : Types) (m κ r : ℕ) (Transcript : Type) where
  run : (Site r → R) → Transcript
  accepts : Transcript → Prop
  claim : Transcript → Statement T
  decode : Transcript → (Site r → Transcript) → Evidence T m κ

namespace Experiment
variable {Transcript : Type} (e : Experiment T m κ r Transcript) (D : Finset R)

abbrev Trial (r : ℕ) (D : Finset R) := Replay.Window (Site r) R (#D)

def acceptsTape (x : Site r → R) := e.accepts (e.run x)

def mate (w : Trial r D) (i : Site r) := Replay.select D e.acceptsTape w i

def data (w : Trial r D) : Evidence T m κ :=
  e.decode (e.run w.1) (fun i => e.run (update w.1 i (e.mate D w i)))

def atEpoch (x : Site r → R) (j : ℕ) : Coins :=
  if h : j < r then fun i => x (⟨j, h⟩, i) else fun _ => 0

def reader (w : Trial r D) : Reader T m κ :=
  ⟨(e.data D w).first, (e.data D w).step, atEpoch w.1, atEpoch (e.mate D w)⟩

def extract (w : Trial r D) : List T.Witness :=
  witnesses rel (gather (e.reader D w) r (e.data D w).start (e.data D w).tail)

def TerminalOK (w : Trial r D) : Prop :=
  let d := e.data D w
  let s := e.claim (e.run w.1)
  Ready A registered s.initial r d.start ∧ d.tail.length < 64 ∧
  s.steps = 65 + 64 * r + d.tail.length ∧ rowsOK rel d.start.head.tip d.tail s.target

def Fault (w : Trial r D) (i : Fin (r + 2)) : Prop :=
  if i.val = r + 1 then ¬ e.TerminalOK rel A registered D w
  else ∃ c, Reached (e.reader D w) r (e.data D w).start i.val c ∧
    Ready A registered (e.claim (e.run w.1)).initial i.val c ∧
    ¬ LocalOK rel A registered (e.reader D w) i.val c

def Paired (w : Trial r D) : Prop := Replay.paired D e.acceptsTape w

theorem paired_replays (inside : D ⊆ C) {w : Trial r D}
    (mem : w ∈ Replay.trials D (Site r)) (ok : e.Paired D w) :
    (e.reader D w).Distinct r ∧
    ∀ i, e.acceptsTape (update w.1 i (e.mate D w i)) := by
  have orig : w.1 ∈ Replay.tapes (Site r) D := (mem_product.mp mem).1
  rw [Replay.tapes, Fintype.mem_piFinset] at orig
  have sel := Replay.selected D e.acceptsTape mem ok.1 ok.2
  refine ⟨?_, fun i => (sel i).2.2.1⟩
  intro j lt i
  simp only [reader, atEpoch, dite_eq_left lt]
  exact ⟨inside (orig _), inside (sel _).1, (sel _).2.1⟩

theorem reconstruct (sound : S.CircuitSound rel) (inside : D ⊆ C) {w : Trial r D}
    (mem : w ∈ Replay.trials D (Site r)) (ok : e.Paired D w)
    (clean : ∀ i, ¬ e.Fault rel A registered D w i) :
    (e.claim (e.run w.1)).Valid S (e.extract rel D w) := by
  have terminal : e.TerminalOK rel A registered D w := by
    have h := clean ⟨r + 1, by omega⟩
    simpa [Fault] using h
  have checks : ∀ i c, Reached (e.reader D w) r (e.data D w).start i c →
      Ready A registered (e.claim (e.run w.1)).initial i c →
      LocalOK rel A registered (e.reader D w) i c := by
    intro i c reached ready
    have le := Reached.le _ reached
    by_contra bad
    apply clean ⟨i, by omega⟩
    rw [Fault, ite_eq_right (show i ≠ r + 1 by omega)]
    exact ⟨c, reached, ready, bad⟩
  have result := gather_sound rel A registered _ _ (e.paired_replays D inside mem ok).1
    checks .root terminal.1 terminal.2.2.2
  refine ⟨?_, rows_sound S rel sound result.2⟩
  rw [extract, witnesses, List.length_map, result.1, terminal.2.2.1]

def bad (w : Trial r D) :=
  e.acceptsTape w.1 ∧ (Replay.failed D e.acceptsTape w ∨
    ¬(e.claim (e.run w.1)).Valid S (e.extract rel D w))

def charges (i : Fin (r + 2)) :=
  {w ∈ Replay.trials D (Site r) | e.Paired D w ∧ e.Fault rel A registered D w i}

theorem charge_union (sound : S.CircuitSound rel) (inside : D ⊆ C) (pos : 0 < #D) :
    let Ω := Replay.trials D (Site r)
    #{w ∈ Ω | e.bad S rel D w} * #D ≤
      #Ω * (11 * r) + #(univ.biUnion (e.charges rel A registered D)) * #D := by
  intro Ω
  let missed := {w ∈ Ω | Replay.failed D e.acceptsTape w}
  have incl : {w ∈ Ω | e.bad S rel D w} ⊆
      missed ∪ univ.biUnion (e.charges rel A registered D) := by
    intro w hw
    obtain ⟨mem, pass, invalid⟩ := mem_filter.mp hw
    by_cases h : Replay.failed D e.acceptsTape w
    · exact mem_union_left _ (mem_filter.mpr ⟨mem, h⟩)
    have ok : e.Paired D w := ⟨pass, h⟩
    have someFault : ∃ i, e.Fault rel A registered D w i := by
      by_contra! clean
      exact (invalid.resolve_left h) (e.reconstruct S rel A registered D sound inside mem ok clean)
    obtain ⟨i, fault⟩ := someFault
    exact mem_union_right _ (mem_biUnion.mpr ⟨i, mem_univ _, mem_filter.mpr ⟨mem, ok, fault⟩⟩)
  have count := (card_le_card incl).trans (card_union_le _ _)
  have bound := Nat.mul_le_mul_right (#D) count
  rw [add_mul] at bound
  refine bound.trans (Nat.add_le_add ?_ le_rfl)
  have miss := (Replay.schedule D e.acceptsTape pos).1
  simpa only [Site, Fintype.card_prod, Fintype.card_fin, mul_comm r 11] using miss

theorem composition (sound : S.CircuitSound rel) (inside : D ⊆ C) (pos : 0 < #D) :
    let Ω := Replay.trials D (Site r)
    #{w ∈ Ω | e.bad S rel D w} * #D ≤
      #Ω * (11 * r) + (∑ i, #(e.charges rel A registered D i)) * #D := by
  intro Ω
  exact (e.charge_union S rel A registered D sound inside pos).trans
    (Nat.add_le_add le_rfl (Nat.mul_le_mul_right _ card_biUnion_le))

variable (defect : Transcript → Prop)

def contaminated (w : Trial r D) :=
  Replay.tainted D e.acceptsTape (fun x => defect (e.run x)) w

def residual (i : Fin (r + 2)) :=
  {w ∈ e.charges rel A registered D i | ¬ e.contaminated D defect w}

theorem flat_reduction (sound : S.CircuitSound rel) (inside : D ⊆ C) (pos : 0 < #D) :
    let Ω := Replay.trials D (Site r)
    let single := #{w ∈ Ω | e.acceptsTape w.1 ∧ defect (e.run w.1)}
    let joint := ∑ i, #(e.residual rel A registered D defect i)
    #{w ∈ Ω | e.bad S rel D w} * #D ≤
      #Ω * (11 * r) + ((1 + 11 * r) * single + joint) * #D := by
  intro Ω single joint
  let dirty := {w ∈ Ω | e.Paired D w ∧ e.contaminated D defect w}
  have single_count : #dirty ≤ (1 + 11 * r) * single := by
    have h := Replay.bundle D e.acceptsTape (fun x => defect (e.run x))
    rw [show Fintype.card (Site r) = 11 * r by simp [Site, mul_comm]] at h
    exact h
  have incl : univ.biUnion (e.charges rel A registered D) ⊆
      dirty ∪ univ.biUnion (e.residual rel A registered D defect) := by
    intro w hw
    obtain ⟨i, hi, mem⟩ := mem_biUnion.mp hw
    obtain ⟨trial, paired, _⟩ := mem_filter.mp mem
    by_cases h : e.contaminated D defect w
    · exact mem_union_left _ (mem_filter.mpr ⟨trial, paired, h⟩)
    exact mem_union_right _ (mem_biUnion.mpr ⟨i, hi, mem_filter.mpr ⟨mem, h⟩⟩)
  refine (e.charge_union S rel A registered D sound inside pos).trans
    (Nat.add_le_add le_rfl (Nat.mul_le_mul_right _ ?_))
  exact (card_le_card incl).trans ((card_union_le _ _).trans
    (Nat.add_le_add single_count card_biUnion_le))

end Experiment
end
end ProtogaLattice.Research.CycloRefresh
