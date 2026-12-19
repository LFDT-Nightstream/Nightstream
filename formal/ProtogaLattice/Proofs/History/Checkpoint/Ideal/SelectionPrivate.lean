import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionCredit

/-! # Debit the private selection on both cache hits and newly sampled replies -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointFullOutput (blockCodec)
open CheckpointNestedBlock (Coin)
open CheckpointPermutation (Block)
open Lazy
open Lazy.Clock (Reader Agrees debit bitReserve)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 12288

open RoK (OracleComp)
open CheckpointFullOutput (Hist)
open Lazy.Clock (serve debit_agrees packet_agrees)
open Lazy.Source (stream packetBits)
section
variable {C S X α β : Type} {m M u w : ℕ} (cc : Word u ≃ C)
  (codec : Fin M ≃ S) (fit : M ≤ 2^w) (d : ℕ)
  (k : Option (α × ℕ) → Reader β) (after : X → Demand C S α m)

def privateSelection : OracleComp S S (X × ℕ) → Cache S → ℕ → ℕ → Reader β
  | .pure (x,cost),c,f,L => debit cost fun _ => serve cc codec fit d k (after x) c f L
  | .query _ _,_,_,0 => k none
  | .query x next,c,f,L+1 =>
    let hit := c.answers.read (Cache.path codec fit x)
    debit hit.2 fun _ =>
      match hit.1 with
      | some y => privateSelection (next y) c f L
      | none =>
        match f with
        | 0 => k none
        | g+1 => Clock.draw (packetBits w d) fun bits =>
          let proposal := Cache.scan codec c d bits
          debit proposal.2 fun _ =>
            match proposal.1 with
            | none => k none
            | some y =>
              let saved := Cache.save codec fit c x y
              debit saved.2 fun _ => privateSelection (next y) saved.1 g L

end

variable {C S X α β : Type} {m M u : ℕ} (cc : Word u ≃ C)
  (codec : Fin M ≃ S) (fit : M ≤ 2^1024) (d : ℕ)
  (k : Option (α × ℕ) → Reader β) (after : X → Demand C S α m)

variable [DecidableEq S]
local notation "pc" => packetBits 1024 d

theorem private_selection (s : Option (α × ℕ) → Source C (Packet 1024 d) β)
    (base : ℕ)
    (done : ∀ x h c, Cache.Matches codec fit c h → ∀ f L i, base + 6413*L ≤ i →
      Agrees cc pc (serve cc codec fit d k (after x) c f L)
        ((stream (Demand.privateRows codec d (after x) h f L)).bind s) i)
    (fail : ∀ i, Agrees cc pc (k none) (s none) i)
    (P : OracleComp S S (X × ℕ)) (h : Hist S) (c : Cache S) (ok : Cache.Matches codec fit c h)
    (f L i credit : ℕ) (fund : Funded Prod.snd P credit) (room : base + 6413*L + credit ≤ i) :
    Agrees cc pc (privateSelection cc codec fit d k after P c f L)
      ((stream (Demand.privateRows codec d (Demand.thenDo (Prod.fst <$> P) after) h f L)).bind s) i := by
  induction P generalizing h c f L i credit with
  | pure x =>
    obtain ⟨x,cost⟩ := x
    change cost ≤ credit at fund
    rw [privateSelection]
    exact debit_agrees cc pc (by omega) (done x h c ok f L _ (by omega))
  | query x next ih =>
    rw [Funded] at fund
    cases L with
    | zero => exact fail _
    | succ L =>
      have read := Cache.read_cost codec fit c.answers x
      change Agrees _ _ _ ((stream (Demand.privateRows codec d
        (.ask x (fun y => Demand.thenDo (Prod.fst <$> next y) after)) h f (L+1))).bind s) _
      rw [privateSelection.eq_def,Demand.privateRows.eq_def]
      dsimp only
      refine debit_agrees _ _ (by omega) ?_
      rw [ok.answer]
      cases lookup x h with
      | some y => exact ih y h c ok f L _ _ (fund _) (by omega)
      | none =>
        cases f with
        | zero => exact fail _
        | succ f =>
          simp only [stream,Source.bind]
          refine packet_agrees _ _ (extra := d*(1024+1) + d*(4*(1024+1))) ?_ fun bits => ?_
          · rw [Nat.mul_div_cancel_left _ (by decide : 0 < 1024)]
            omega
          obtain ⟨eq,le⟩ := Cache.scan_le codec fit c ok d bits
          dsimp only at eq le ⊢
          refine debit_agrees _ _ (by omega) ?_
          rw [eq]
          cases prop : sample codec h d bits with
          | none => exact fail _
          | some y =>
            have positive : 0 < d := by
              by_contra! bad
              have zero : d = 0 := by omega
              subst d
              simp [sample] at prop
            have saves := Nat.le_mul_of_pos_left (4*(1024+1)) positive
            simp only [Option.map_some]
            refine debit_agrees _ _ (by rw [Cache.save_cost]; omega) ?_
            exact ih y.val _ _ (Cache.save_matches codec fit ok x y.val) f L _ _ (fund _)
              (by rw [Cache.save_cost]; omega)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
