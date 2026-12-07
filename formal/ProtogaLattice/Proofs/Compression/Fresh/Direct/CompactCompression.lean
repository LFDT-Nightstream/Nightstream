import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactLane
import ProtogaLattice.Proofs.IVC.Verifier.FinalKnowledge

/-!
# Compression and extraction for compact folding histories
-/

namespace ProtogaLattice.Exec.IVC.CompactLane.Compression

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Exec.Compress
open IVC.Lane (CompressSetup RunProof Outcome Result)
open Exec.CompactLane (project lift)
local notation "Qm" => Params.v1Modulus
variable {r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ} [Fact (NonSquare Qm r)]
  {X : Fin k → LaneIVC Qm r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}

def compactLink : IVC.Lane.StateLinks X :=
  fun c p => p.running = lift (project p.running) ∧
    (compactScheme (X c)).out p.fresh =
      compactStateHash (X c) ⟨(X c).ppElems, p.steps, p.z0, p.zn, project p.running⟩

def accepted (c : Fin k) : ℕ → (compactTypes (X c)).Running → (compactTypes (X c)).Fresh → Result X → Prop :=
  fun _ _ _ res => ∃ o, res = some (some o)

def claimOf (c : Fin k) : Result X → Claim (compactTypes (X c)) (Result X)
  | some (some o) =>
    let p := o.1 c
    ⟨p.steps, p.z0, p.zn, some ⟨project p.running, p.fresh, (X c).zeroProof, some (some o)⟩⟩
  | _ => ⟨0, 0, 0, none⟩

def FalseHistory (c : Fin k) (res : Result X) : Prop :=
  ∃ o, res = some (some o) ∧ ¬ ∃ ws : List (compactTypes (X c)).Witness, ws.length = (o.1 c).steps ∧
    (compactScheme (X c)).ValidRun (o.1 c).z0 ws ∧ ws.foldl (compactScheme (X c)).step (o.1 c).z0 = (o.1 c).zn


variable (S : CompressSetup X)

noncomputable def extractOf (c : Fin k) : ℕ → (compactTypes (X c)).Running → (compactTypes (X c)).Fresh → Result X →
    (compactTypes (X c)).RunningWitness × (compactTypes (X c)).FreshWitness :=
  fun _ _ _ res => match res with
    | some (some o) => (S.runningWitness o c, S.freshWitness o c)
    | _ => (0, 0)

noncomputable def adversary (st : Strategy (Result X)) (Q : ℕ) (c : Fin k) :
    Adversary (compactTypes (X c)) (Result X) :=
  Adversary.ofGame st (restore (S.game compactLink) Q []) (claimOf c)

theorem adversary_steps (st : Strategy (Result X)) (Q : ℕ) (c : Fin k) :
    ∀ t, ((adversary S st Q c).claim t).steps ≤ ((X c).L - 1) + 1 := by
  intro t
  have hres := play_ends st _ (restore_ends (S.game compactLink) (S.game_ends compactLink) Q []) t
  change (claimOf c (play st (restore (S.game compactLink) Q []) t)).steps ≤ _
  generalize play st (restore (S.game compactLink) Q []) t = res at hres
  match res, hres with
  | some (some o), hres =>
    obtain ⟨pre, -, -⟩ := hres (some o) rfl o rfl
    have := (pre c).2.1
    change (o.1 c).steps ≤ _
    omega
  | some none, _ => exact Nat.zero_le _
  | none, _ => exact Nat.zero_le _

variable {S}

theorem accepts_extract {c : Fin k} (lay : Layout (X c)) (γ : ℕ → ℕ)
    (hγ : ∀ j ≤ (X c).L, j * (X c).T * ((X c).b - 1) ≤ γ j) (βf β : ℕ) (hβf : (X c).b - 1 ≤ βf)
    {o : Outcome X} (h : S.Clear o compactLink) :
    (compactScheme (X c)).AcceptsSplit (fun n U u p => (relations (X c) lay γ βf β).running (n - 1) U
        (extractOf S c n U u p).1 ∧ (relations (X c) lay γ βf β).fresh u (extractOf S c n U u p).2)
      (claimOf c (some (some o))) := by
  obtain ⟨pre, hd, commit, norm, sat⟩ := h c
  refine ⟨pre.1, pre.2.2.1.2, ?_, commit, fun j => (norm j).trans hβf, sat⟩
  change laneDecide _ _ _ _ _ _ (lift (project (o.1 c).running)) _ = true
  rw [Exec.CompactLane.decide_lift_project]
  exact laneDecide_mono _ _ _ _ _ (hγ _ (by have := pre.2.1; change (o.1 c).steps - 1 ≤ _; omega))
    hd

variable (S)

theorem deciderSound {ε' : ℝ} (prem : S.Premises ε') (c : Fin k) (lay : Layout (X c))
    (γ : ℕ → ℕ) (hγ : ∀ j ≤ (X c).L, j * (X c).T * ((X c).b - 1) ≤ γ j) (βf β : ℕ)
    (hβf : (X c).b - 1 ≤ βf) (st : Strategy (Result X)) (Q : ℕ) :
    DeciderSoundSplit (compactScheme (X c)) (relations (X c) lay γ βf β) (accepted c) (extractOf S c)
      (adversary S st Q c) (Q * ε') := by
  refine (deciderSoundSplit_ofGame st (restore (S.game compactLink) Q []) (claimOf c)
    (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o → S.Clear o compactLink) fun res hacc hno => ?_).mono
    (S.sound prem st Q compactLink)
  intro hall
  match res, hacc, hno with
  | some (some o), _, hno => exact hno (accepts_extract lay γ hγ βf β hβf (hall _ rfl o rfl))
  | some none, _, hno => exact hno ⟨rfl, rfl⟩
  | none, _, hno => exact hno ⟨rfl, rfl⟩

theorem knowledgeSound {ε' : ℝ} (prem : S.Premises ε') (c : Fin k) (lay : Layout (X c))
    (hF : FPrimeSound (X c) lay) (γ : ℕ → ℕ)
    (hγ : ∀ j ≤ (X c).L, j * (X c).T * ((X c).b - 1) ≤ γ j) (βf β : ℕ) (hβf : (X c).b - 1 ≤ βf)
    {Admitted : NifsAdversary (compactTypes (X c)) → Prop} {StageAdmitted : Stage (compactTypes (X c)) (Result X) → Prop}
    {Efficient : (A : NifsAdversary (compactTypes (X c))) → NifsExtractor A → Prop} {ε : ℝ}
    (hA : Assumption1 (compactScheme (X c)) (relations (X c) lay γ βf β) Admitted Efficient ε)
    (hcl : Closed (compactScheme (X c)) (relations (X c) lay γ βf β) Admitted StageAdmitted Efficient)
    (st : Strategy (Result X)) (Q : ℕ)
    (hs : StageAdmitted ((adversary S st Q c).stageSplit (compactScheme (X c)) (relations (X c) lay γ βf β)
      (extractOf S c))) :
    ∃ ch : Chain (compactScheme (X c)) (relations (X c) lay γ βf β)
        ((adversary S st Q c).stageSplit (compactScheme (X c)) (relations (X c) lay γ βf β) (extractOf S c))
        ((X c).L - 1),
      ch.Efficient Efficient ∧
        ((ch.last.failuresOf (compactScheme (X c)) (relations (X c) lay γ βf β)
          ((compactScheme (X c)).AcceptsSplit (accepted c))).card : ℝ) ≤
          ((((X c).L - 1 : ℕ) : ℝ) * ε + Q * ε') * Fintype.card ch.last.Tape :=
  Scheme.knowledgeSoundSplit _ _ hA (circuitSound (X c) lay γ βf β hF) hcl _ _
    (deciderSound S prem c lay γ hγ βf β hβf st Q) hs (adversary_steps S st Q c)

open Classical in
theorem knowledgeSound_real {ε' : ℝ} (prem : S.Premises ε') (c : Fin k) (lay : Layout (X c))
    (hF : FPrimeSound (X c) lay) (γ : ℕ → ℕ)
    (hγ : ∀ j ≤ (X c).L, j * (X c).T * ((X c).b - 1) ≤ γ j) (βf β : ℕ) (hβf : (X c).b - 1 ≤ βf)
    {Admitted : NifsAdversary (compactTypes (X c)) → Prop} {StageAdmitted : Stage (compactTypes (X c)) (Result X) → Prop}
    {Efficient : (A : NifsAdversary (compactTypes (X c))) → NifsExtractor A → Prop} {ε : ℝ}
    (hA : Assumption1 (compactScheme (X c)) (relations (X c) lay γ βf β) Admitted Efficient ε)
    (hcl : Closed (compactScheme (X c)) (relations (X c) lay γ βf β) Admitted StageAdmitted Efficient)
    (st : Strategy (Result X)) (Q : ℕ)
    (hs : StageAdmitted ((adversary S st Q c).stageSplit (compactScheme (X c)) (relations (X c) lay γ βf β)
      (extractOf S c)))
    (history εAkita : ℝ)
    (akita : history ≤ prob st (restore (S.game compactLink) Q []) (FalseHistory c) + εAkita) :
    ∃ ch : Chain (compactScheme (X c)) (relations (X c) lay γ βf β)
        ((adversary S st Q c).stageSplit (compactScheme (X c)) (relations (X c) lay γ βf β) (extractOf S c))
        ((X c).L - 1),
      ch.Efficient Efficient ∧
        history ≤ (((X c).L - 1 : ℕ) : ℝ) * ε + Q * ε' + εAkita +
          ((univ.filter fun d : ch.last.Tape =>
            (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
              ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
            Fintype.card ch.last.Tape := by
  classical
  obtain ⟨ch, hch, hfail⟩ := knowledgeSound S prem c lay hF γ hγ βf β hβf hA hcl st Q hs
  refine ⟨ch, hch, ?_⟩
  obtain ⟨p, hp⟩ : ∃ p : Claim (compactTypes (X c)) (Result X) → Prop, p = fun cl =>
      (compactScheme (X c)).AcceptsSplit (accepted c) cl ∧
        ¬ ∃ ws, (Extraction.history ws).Valid (compactScheme (X c)) (relations (X c) lay γ βf β) cl :=
    ⟨_, rfl⟩
  have hends := play_ends st _ (restore_ends (S.game compactLink) (S.game_ends compactLink) Q [])
  have hc : (univ.filter fun t : Draws st (restore (S.game compactLink) Q []) =>
      FalseHistory c (play st (restore (S.game compactLink) Q []) t)) ⊆
      univ.filter fun t : (adversary S st Q c).Tape => p ((adversary S st Q c).claim t) :=
    fun t ht => by
      obtain ⟨-, o, ho, hno⟩ := mem_filter.mp ht
      refine mem_filter.mpr ⟨mem_univ _, ?_⟩
      change p (claimOf c (play st (restore (S.game compactLink) Q []) t))
      have hchk := hends t
      rw [ho] at hchk ⊢
      obtain ⟨pre, -, -⟩ := hchk (some o) rfl o rfl
      rw [hp]
      exact ⟨⟨(pre c).1, (pre c).2.2.1.2, o, rfl⟩, fun ⟨ws, hws⟩ => hno ⟨ws, hws⟩⟩
  have hprob : prob st (restore (S.game compactLink) Q []) (FalseHistory c) *
      Fintype.card (adversary S st Q c).Tape ≤
      ((univ.filter fun t => p ((adversary S st Q c).claim t)).card : ℝ) :=
    calc _ = _ := (card_filter_play st (restore (S.game compactLink) Q []) (FalseHistory c)).symm
      _ ≤ _ := by exact_mod_cast card_le_card hc
  have hlast : ((univ.filter fun d => p (ch.last.claim d)).card : ℝ) *
      Fintype.card (adversary S st Q c).Tape =
      ((univ.filter fun t => p ((adversary S st Q c).claim t)).card : ℝ) *
        Fintype.card ch.last.Tape :=
    ch.card_claim p
  have hun : ((univ.filter fun d => p (ch.last.claim d)).card : ℝ) ≤
      ((ch.last.failuresOf (compactScheme (X c)) (relations (X c) lay γ βf β)
        ((compactScheme (X c)).AcceptsSplit (accepted c))).card : ℝ) +
        ((univ.filter fun d : ch.last.Tape =>
          (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
            ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) := by
    exact_mod_cast card_unreached_le (S := (compactScheme (X c))) (R := relations (X c) lay γ βf β)
      (acc := (compactScheme (X c)).AcceptsSplit (accepted c)) ch.last p fun cl h => by rw [hp] at h; exact h
  have hA0 : (0 : ℝ) < Fintype.card (adversary S st Q c).Tape := by
    exact_mod_cast Fintype.card_pos
  have hL0 : (0 : ℝ) < Fintype.card ch.last.Tape := by exact_mod_cast Fintype.card_pos
  have key : prob st (restore (S.game compactLink) Q []) (FalseHistory c) * Fintype.card ch.last.Tape ≤
      ((univ.filter fun d => p (ch.last.claim d)).card : ℝ) := by
    refine le_of_mul_le_mul_right ?_ hA0
    calc prob st (restore (S.game compactLink) Q []) (FalseHistory c) * Fintype.card ch.last.Tape *
          Fintype.card (adversary S st Q c).Tape
        = prob st (restore (S.game compactLink) Q []) (FalseHistory c) *
            Fintype.card (adversary S st Q c).Tape * Fintype.card ch.last.Tape := by ring
      _ ≤ ((univ.filter fun t => p ((adversary S st Q c).claim t)).card : ℝ) *
            Fintype.card ch.last.Tape :=
          mul_le_mul_of_nonneg_right hprob (Nat.cast_nonneg _)
      _ = _ := hlast.symm
  have hdiv : prob st (restore (S.game compactLink) Q []) (FalseHistory c) ≤
      (((X c).L - 1 : ℕ) : ℝ) * ε + Q * ε' +
      ((univ.filter fun d : ch.last.Tape =>
        (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
          ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
        Fintype.card ch.last.Tape := by
    rw [← sub_le_iff_le_add', le_div_iff₀ hL0]
    nlinarith
  linarith

end ProtogaLattice.Exec.IVC.CompactLane.Compression
