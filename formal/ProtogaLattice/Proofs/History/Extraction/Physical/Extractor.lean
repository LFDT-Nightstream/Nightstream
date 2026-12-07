import ProtogaLattice.Proofs.History.Extraction.Physical.Packing
import ProtogaLattice.Proofs.History.Extraction.Physical.Admission
import ProtogaLattice.Proofs.History.Extraction.Chain.Time

/-! # A budgeted witness-history reader on the adaptive experiment's private coins -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryExtractor

open Protocols.IVC PhysicalBitProgram PhysicalRecursiveStage CompactRecursiveChain
open HistoryChainExperiment HistoryChainLoss InitialHistoryRecord AdaptiveChildStage
open PhysicalHistoryPacking (pack pack_total pack_valid pack_injective)

variable {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)

noncomputable def select (bs : List Bool) := (pack_total ch bs).choose

theorem selected (bs : List Bool) :
    (pack ch).eval bs = ch.finalState.enc.encode (select ch bs) := (pack_total ch bs).choose_spec

noncomputable def run (emit : Record → List Bool) : Run (fun _ => privateWidth ch) :=
  PhysicalHistoryAdmission.run (select ch) (emit ∘ ch.finalState.record) (privateWidth ch)

noncomputable def width := 513 + a 256 + 2*privateWidth ch + n

noncomputable def profile (p : MachineProfile) : MachineProfile :=
  PhysicalHistoryAdmission.profile p (pack ch).cost (width ch) (privateWidth ch)
    (Polynomial.C (p.time.eval (width ch) * 2^(256 + a 256)))

theorem admitted (emit : Record → List Bool) {p : MachineProfile}
    (m : TapeMachine p ch.finalState.enc raw (emit ∘ ch.finalState.record)) :
    (profile ch p).Admits (fun _ => privateWidth ch) (run ch emit) := by
  classical
  have fits (t) : (ch.finalState.enc.encode t).length ≤ width ch := (HistoryChainTime.tape_length ch t).le
  apply PhysicalHistoryAdmission.admitted m (pack ch) (select ch) (selected ch) (width ch) _ fits
  intro x
  let f (v : Coins (privateWidth ch)) := select ch (x ++ List.ofFn v)
  have inj : Function.Injective f := fun v w h => pack_injective ch x <|
    (selected ch _).trans ((congrArg ch.finalState.enc.encode h).trans (selected ch _).symm)
  have total := m.expected _ fits
  rw [Fintype.card_congr (flatten ch), Fintype.card_prod, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin,
    ← Nat.mul_assoc] at total
  change _ ≤ _ * Fintype.card (Root a) * _ at total
  rw [HistoryChainTime.root_count] at total
  rw [Polynomial.eval_C]
  refine le_trans ?_ total
  calc
    ∑ v, m.steps (f v) = ∑ t ∈ Finset.univ.image f, m.steps t := (Finset.sum_image inj.injOn).symm
    _ ≤ ∑ t, m.steps t := Finset.sum_le_sum_of_subset (Finset.subset_univ _)

theorem same_advantage (emit : Record → List Bool) (A : Run a) (event : Event) :
    advantage 32 event A (run ch emit) = advantage 32 event A (extract emit ch) := by
  rw [mean_advantage,mean_advantage]
  apply congrArg mass
  funext t
  have eqn := StageTapeExtent.encode_injective ch.finalState.enc
    ((selected ch _).symm.trans (pack_valid ch t.1 t.2))
  have replay := extract_replay emit ch t.1 t.2
  rw [coin_bytes] at replay
  change extract emit ch (rootFrame t.1) t.2 = _ at replay
  change event _ _ (emit (ch.finalState.record (select ch _))) = event _ _ _
  rw [eqn,replay]

/-- A finite-tape producer for the final records yields an admitted reader of witness histories
on every bitstring input. On the actual setup and adversary tapes its loss is at most the first-opening
failure mass plus the probability of reached, valid evidence from accepted claims. -/
theorem reader (A : Run a) (base : Wire) (setup : ∀ u, (claim u).1.seed = u.1)
    (decoded : ∀ u, decodedStatement (PhysicalHistoryOutput.wire base) (claim u) (attackOutput A u))
    {p : MachineProfile} (m : TapeMachine p ch.finalState.enc raw (bits ∘ ch.finalState.record)) :
    let eligible := fun u => accepted n (claim u)
    let E := run ch PhysicalHistoryOutput.output
    (profile ch (PhysicalHistoryOutput.profile p)).Admits (fun _ => privateWidth ch) E ∧
      advantage 32 (missingHistory (PhysicalHistoryOutput.wire base) n) A E ≤
        firstFailureSum ch eligible +
        mass (fun t => eligible (origin ch t) ∧ PhysicalHistoryOutput.Evidence (ch.finalState.record t)) := by
  obtain ⟨read⟩ := PhysicalHistoryOutput.producer m
  refine ⟨admitted ch _ read, ?_⟩
  rw [same_advantage]
  exact adaptive_history_reader_loss A base claim setup decoded ch

/-- Starting with canonical clear-claim bytes, run the initial fold check, every opening
machine, and the witness reader within one admitted extractor's resource profile. -/
theorem from_clear_claim : ∃ (rootControl stepControl : ℕ) (rootTime stepTime : Polynomial ℕ),
    ∀ {a : ℕ → ℕ} (A : Run a) (base : Wire) (claim : Root a → Input)
      (_ : ∀ u, (claim u).1.seed = u.1)
      (_ : ∀ u, decodedStatement (PhysicalHistoryOutput.wire base) (claim u) (attackOutput A u))
      (p : MachineProfile) (w : Polynomial ℕ)
      (_ : ∀ t, (source (claim t)).length ≤ w.eval ((rootEncoding a).encode t).length)
      (_ : TapeMachine p (rootEncoding a) raw (source ∘ claim))
      {n : ℕ} (ch : ExperimentChain claim n),
      let initial := AdaptiveUpdateStage.boundedProfile p w rootControl rootTime
      let initialWidth := (Polynomial.X + 1 + rootTime * Polynomial.C rootControl).comp w
      let final := ch.finalProfile initial initialWidth stepControl stepTime
      let E := run ch PhysicalHistoryOutput.output
      (profile ch (PhysicalHistoryOutput.profile final)).Admits (fun _ => privateWidth ch) E ∧
        advantage 32 (missingHistory (PhysicalHistoryOutput.wire base) n) A E ≤
          firstFailureSum ch (fun u => accepted n (claim u)) +
          mass (fun t => accepted n (claim (origin ch t)) ∧ PhysicalHistoryOutput.Evidence (ch.finalState.record t)) := by
  obtain ⟨rc,sc,rt,st,build⟩ := InitialHistoryChain.from_clear_claim
  refine ⟨rc,sc,rt,st,?_⟩
  intro a A base claim setup decoded p w sized produce n ch
  obtain ⟨final⟩ := build (rootEncoding a) claim p w sized produce ch
  exact reader ch A base setup decoded final

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryExtractor
