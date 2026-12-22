import ProtogaLattice.Proofs.IVC.Scheme.Key28Compression
import ProtogaLattice.Proofs.IVC.Scheme.Key28Scheme
import ProtogaLattice.Proofs.IVC.Scheme.SplitTransfer

/-! # Rank-16 compressed verification and reverse extraction -/

namespace ProtogaLattice.Exec.IVC

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC Circuit
  ProtogaLattice.Compression.Game Lane

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 20000
set_option maxHeartbeats 1000000

namespace Key28

variable {n : ℕ} (Y : Shape n)

abbrev Result (batch : ℕ) := Option (Option (Outcome (lanes Y batch)))

variable {batch : ℕ} (c : Fin batch)

def accepted (cfg : Config batch) (wire : CompressedArgument.Bytes) (k : ℕ) (U : Y.types.Running) (u : Y.types.Fresh)
    (res : Result Y batch) : Prop :=
  ∃ o, res = some (some o) ∧ Gate Y cfg wire o.1 ∧ Bound Y cfg wire ∧
    (o.1 c).steps = k ∧ (o.1 c).running = U ∧ (o.1 c).fresh = u

def claimOf : Result Y batch → Claim (types Y) (Result Y batch)
  | some (some o) =>
    let p := o.1 c
    ⟨p.steps, p.z0, p.zn, some ⟨p.running, p.fresh, (Y.zeroProof, 0), some (some o)⟩⟩
  | _ => ⟨0, (fun _ => 0), (fun _ => 0), none⟩

def FalseHistory (res : Result Y batch) : Prop :=
  ∃ o, res = some (some o) ∧ ¬ ∃ ws : List Y.types.Witness, ws.length = (o.1 c).steps ∧
    (scheme Y).ValidRun (o.1 c).z0 ws ∧ ws.foldl Y.F (o.1 c).z0 = (o.1 c).zn

variable (G : RadixCompressSetup 7 (lanes Y batch))

noncomputable def extractOf : ℕ → Y.types.Running → Y.types.Fresh → Result Y batch →
    Y.types.RunningWitness × Y.types.FreshWitness :=
  fun _ _ _ res => match res with
  | some (some o) => (G.runningWitness o c, G.freshWitness o c)
  | _ => (0, 0)

noncomputable def adversary (st : Strategy (Result Y batch)) (queries : ℕ) :
    Adversary (types Y) (Result Y batch) :=
  Adversary.ofGame st (restore G.game queries []) (claimOf Y c)

theorem adversary_steps (hl : Y.L = 64) (st : Strategy (Result Y batch)) (queries : ℕ) :
    ∀ t, ((adversary Y c G st queries).claim t).steps ≤ 63 + 1 := by
  intro t
  have hres := play_ends st _ (restore_ends G.game G.game_ends queries []) t
  change (claimOf Y c (play st (restore G.game queries []) t)).steps ≤ _
  generalize play st (restore G.game queries []) t = res at hres
  match res, hres with
  | some (some o), hres => exact ((hres _ rfl _ rfl).1.2 c).2.1.trans hl.le
  | some none, _ | none, _ => exact Nat.zero_le _

/-- Opening-knowledge transfer paired with stage admission for the simulated ideal strategy.
Includes `OpeningKnowledge` explicitly so `STATUS.md` counts the `Akita` opening hypothesis. -/
def AdmittedOpeningKnowledge {α : Type} {Real : Type*} (ideal : ProtogaLattice.Compression.Game α)
    (winsOf : Real → ℝ) (event : Option α → Prop) (admitted : Strategy (Option α) → Prop)
    (queries : ℕ) (ε : ℝ) : Prop :=
  OpeningKnowledge ideal winsOf event queries ε ∧
    ∀ real, ∃ st : Strategy (Option α),
      winsOf real ≤ prob st (restore ideal queries []) event + ε ∧ admitted st

end Key28

variable {n : ℕ} (h8 : 4 + 4 < 2 ^ n) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
  {batch : ℕ} (c : Fin batch) (cfg : Key28.Config batch) (wire : CompressedArgument.Bytes)
local notation "X" => v2Key28LaneIVC h8 seed B spans
local notation "S" => v2Key28LaneScheme h8 seed B spans
local notation "R" => v2Key28LaneRelations h8 seed B spans
local notation "G" => Key28.setup X cfg wire rfl
local notation "T" => Key28.types X
local notation "D" => Key28.Result X batch
local notation "accept" => Key28.accepted X c cfg wire
local notation "extract" => Key28.extractOf X c G

theorem key28_clear {o : Outcome (Key28.lanes X batch)} (h : (G).Clear o) :
    (S).AcceptsSplit (fun k U u p => (R).running (k - 1) U ((extract) k U u p).1 ∧
      (R).fresh u ((extract) k U u p).2) (Key28.claimOf X c (some (some o))) := by
  obtain ⟨pre, hd, hf⟩ := h c
  have bound : Key28.runningBound X (stepsOf o.1) c ≤ 24576 := by
    have hs : (o.1 c).steps ≤ 64 := pre.2.1
    change ((o.1 c).steps - 1) * 128 * (4 - 1) ≤ 24576
    omega
  have hr := (laneDecideBase_iff 7 _ _ _ _ _ _ _ _).mp hd
  exact ⟨pre.1, pre.2.2.1, ⟨hr.1, Key28.running_bound _ _ bound _ hr.2.1, hr.2.2⟩, hf⟩


theorem key28_decider (st : Strategy D) (queries : ℕ)
    (ready : Key28.ReadyLayout X cfg wire rfl) :
    DeciderSoundSplit S R accept extract (Key28.adversary X c G st queries) (queries * (1 / 2 ^ 120)) := by
  have prem := Key28.premises X cfg wire rfl rfl rfl rfl ready
  refine (deciderSoundSplit_ofGame st (restore (G).game queries []) (Key28.claimOf X c)
    (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o → (G).Clear o) fun res _ hno => ?_).mono
    ((G).sound prem st queries)
  intro hall
  match res, hno with
  | some (some o), hno => exact hno (key28_clear h8 seed B spans c cfg wire (hall _ rfl o rfl))
  | some none, hno | none, hno => exact hno ⟨rfl, rfl⟩

open Classical in
def Key28Transfer : Prop :=
  Key28.ReadyLayout X cfg wire rfl →
  ∀ {Admitted : NifsAdversary T → Prop} {StageAdmitted : Stage T D → Prop}
    {Efficient : (a : NifsAdversary T) → NifsExtractor a → Prop} {ε : ℝ},
    Assumption1 S R Admitted Efficient ε → Closed S R Admitted StageAdmitted Efficient →
    ∀ (queries : ℕ) (opening : ℝ) {Real : Type} (wins : Real → ℝ),
    Key28.AdmittedOpeningKnowledge (G).game wins (Key28.FalseHistory X c)
      (fun sim => StageAdmitted ((Key28.adversary X c G sim queries).stageSplit S R extract))
      queries opening →
    ∀ real : Real, ∃ sim : Strategy D,
      ∃ ch : Chain S R ((Key28.adversary X c G sim queries).stageSplit S R extract) 63,
        ch.Efficient Efficient ∧
        ((ch.last.failuresOf S R ((S).AcceptsSplit accept)).card : ℝ) ≤
          (63 * ε + queries * (1 / 2 ^ 120)) * Fintype.card ch.last.Tape ∧
        wins real ≤ 63 * ε + queries * (1 / 2 ^ 120) + opening +
          ((univ.filter fun d : ch.last.Tape =>
            (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
              ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
            Fintype.card ch.last.Tape

theorem key28_transfer (hc : (S).CircuitSound R) : Key28Transfer h8 seed B spans c cfg wire := by
  classical
  intro ready Admitted StageAdmitted Efficient ε ha hcl q opening Real wins knowledge real
  obtain ⟨sim, hop, hs⟩ := knowledge.2 real
  obtain ⟨ch, hch, hfail⟩ := Scheme.knowledgeSoundSplit S R ha hc hcl
    (Key28.adversary X c G sim q) 63 (key28_decider h8 seed B spans c cfg wire sim q ready)
    hs (Key28.adversary_steps X c G rfl sim q)
  simp only [Nat.cast_ofNat] at hfail
  refine ⟨sim, ch, hch, hfail, ?_⟩
  have transfer := Chain.split_transfer sim (restore (G).game q []) (Key28.claimOf X c)
    ch ((S).AcceptsSplit accept) (Key28.FalseHistory X c) hfail fun t bad => by
      obtain ⟨o, ho, hno⟩ := bad
      have ends := play_ends sim _ (restore_ends (G).game (G).game_ends q []) t
      rw [ho] at ends ⊢
      obtain ⟨⟨gate, pre⟩, -, -⟩ := ends (some o) rfl o rfl
      exact ⟨⟨(pre c).1, (pre c).2.2.1, o, rfl, gate,
        Key28.gate_bound X cfg wire gate, rfl, rfl, rfl⟩, fun ⟨ws, hws⟩ => hno ⟨ws, hws⟩⟩
  rw [add_right_comm]
  exact hop.trans (add_le_add transfer le_rfl)

def Key28CompressedKnowledge : Prop :=
  ∀ {k : ℕ} (i : Fin k) (config : Key28.Config k) (proof : CompressedArgument.Bytes),
    Key28Transfer h8 seed B spans i config proof

theorem v2Key28Lane_knowledgeSound_compressed (fits : V2Key28LaneFits h8 B spans) :
    Key28CompressedKnowledge h8 seed B spans :=
  fun i config proof => key28_transfer h8 seed B spans i config proof
    (v2Key28Lane_circuitSound h8 seed B spans fits)

end ProtogaLattice.Exec.IVC
