import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ClockReader
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CachedSample

/-! # Private requests against an evolving forward and used-image cache -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Clock
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput
open Source (stream packetBits)

variable {C S α β : Type} {m M w u : ℕ} (cc : Word u ≃ C)
  (codec : Fin M ≃ S) (fit : M ≤ 2^w) (d : ℕ)

def serve (k : Option (α × ℕ) → Reader β) :
    {m : ℕ} → Demand C S α m → Cache S → ℕ → ℕ → Reader β
  | _,.pure x,_,_,L => k (some (x,L))
  | _,.read next,c,f,L => draw cc fun x => serve k (next x) c f L
  | _,.ask _ _,_,_,0 => k none
  | _,.ask x next,c,f,L+1 =>
    let hit := c.answers.read (Cache.path codec fit x)
    debit hit.2 fun _ =>
      match hit.1 with
      | some y => serve k (next y) c f L
      | none =>
        match f with
        | 0 => k none
        | g+1 => draw (packetBits w d) fun bits =>
          let proposal := Cache.scan codec c d bits
          debit proposal.2 fun _ =>
            match proposal.1 with
            | none => k none
            | some y =>
              let saved := Cache.save codec fit c x y
              debit saved.2 fun _ => serve k (next y) saved.1 g L

variable [DecidableEq S]
local notation "pc" => packetBits w d
local notation "rate" => (w+1)

theorem serve_at_rate (width : w = 1024) (unit : ℕ) (covers : w+1 ≤ unit) (k : Option (α × ℕ) → Reader β)
    (s : Option (α × ℕ) → Source C (Packet w d) β)
    (base : ℕ) (done : ∀ x r i, base + unit*r ≤ i → Agrees cc pc (k (some (x,r))) (s (some (x,r))) i)
    (fail : ∀ i, Agrees cc pc (k none) (s none) i)
    (a : Demand C S α m) (h : Hist S) (c : Cache S) (ok : Cache.Matches codec fit c h)
    (f L i : ℕ) (room : base + unit*L ≤ i) :
    Agrees cc pc (serve cc codec fit d k a c f L)
      ((stream (Demand.privateRows codec d a h f L)).bind s) i := by
  induction a generalizing h c f L i with
  | pure x => exact done x L i room
  | read next ih =>
    simp only [serve,Demand.privateRows,stream,Source.bind]
    exact coin_agrees _ _ fun x => ih x h c ok f L i room
  | ask x next ih =>
    cases L with
    | zero => exact fail i
    | succ L =>
      rw [Nat.mul_succ] at room
      have read := Cache.read_cost codec fit c.answers x
      rw [serve.eq_def,Demand.privateRows.eq_def]
      dsimp only
      refine debit_agrees _ _ (by omega) ?_
      rw [ok.answer]
      cases lookup x h with
      | some y => exact ih y h c ok f L _ (by omega)
      | none =>
        cases f with
        | zero => exact fail _
        | succ f =>
          simp only [stream,Source.bind]
          refine packet_agrees _ _ (extra := d*(w+1) + d*(4*(w+1))) ?_ fun bits => ?_
          · subst w
            rw [Nat.mul_div_cancel_left _ (by decide : 0 < 1024)]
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
            have saves := Nat.le_mul_of_pos_left (4*(w+1)) positive
            simp only [Option.map_some]
            refine debit_agrees _ _ (by rw [Cache.save_cost]; omega) ?_
            exact ih y.val _ _ (Cache.save_matches codec fit ok x y.val) f L _
              (by rw [Cache.save_cost]; omega)

theorem serve_agrees (width : w = 1024) (k : Option (α × ℕ) → Reader β)
    (s : Option (α × ℕ) → Source C (Packet w d) β)
    (base : ℕ) (done : ∀ x r i, base + rate*r ≤ i → Agrees cc pc (k (some (x,r))) (s (some (x,r))) i)
    (fail : ∀ i, Agrees cc pc (k none) (s none) i)
    (a : Demand C S α m) (h : Hist S) (c : Cache S) (ok : Cache.Matches codec fit c h)
    (f L i : ℕ) (room : base + rate*L ≤ i) :
    Agrees cc pc (serve cc codec fit d k a c f L)
      ((stream (Demand.privateRows codec d a h f L)).bind s) i :=
  serve_at_rate cc codec fit d width (w+1) le_rfl k s base done fail a h c ok f L i room

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Clock
