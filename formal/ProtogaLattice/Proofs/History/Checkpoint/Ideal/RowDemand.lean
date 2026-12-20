import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCut
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BitCursor

/-! # Public and private request handlers with remaining forward queries -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

variable {C S α D : Type} {m M w : ℕ}

def publicRows (p : S → S) : {m : ℕ} → Demand C S α m → ℕ →
    Supply C D (Option (α × ℕ)) m 0
  | _,.pure a,L => .done (some (a,L))
  | _,.read next,L => .coin fun c => publicRows p (next c) L
  | _,.ask _ _,0 => .done none
  | _,.ask x next,L+1 => publicRows p (next (p x)) L

theorem public_value (p : S → S) (a : Demand C S α m) (L u v : ℕ) (b : Retry.Tape C m) :
    ((publicRows (D := D) p a L).run u v b ()).1 =
      let r := (a.supply b).erase
      if (r.trace p).length ≤ L then some (r.run p,L-(r.trace p).length) else none := by
  induction a generalizing L with
  | pure => simp [publicRows,Supply.run,supply,Plan.erase]
  | read next ih =>
    obtain ⟨c,b⟩ := b
    exact ih c L b
  | ask x next ih =>
    cases L with
    | zero => simp [publicRows,Supply.run,supply,Plan.erase,RoK.OracleComp.trace]
    | succ L =>
      simpa only [publicRows,supply,Plan.erase,RoK.OracleComp.trace,RoK.OracleComp.run,
        List.length_cons,Nat.succ_le_succ_iff,Nat.succ_sub_succ_eq_sub] using ih (p x) L b

variable [DecidableEq S] (codec : Fin M ≃ S) (d : ℕ)

def privateRows : {m : ℕ} → Demand C S α m → Hist S → (f L : ℕ) →
    Supply C (Packet w d) (Option (α × ℕ)) m f
  | _,.pure a,_,_,L => .done (some (a,L))
  | _,.read next,h,f,L => .coin fun c => privateRows (next c) h f L
  | _,.ask _ _,_,_,0 => .done none
  | _,.ask x next,h,f,L+1 =>
    match lookup x h with
    | some y => privateRows (next y) h f L
    | none =>
      match f with
      | 0 => .done none
      | f+1 => .packet fun bits =>
        match sample codec h d bits with
        | none => .done none
        | some y => privateRows (next y.val) ((x,y.val)::h) f L

theorem private_value (a : Demand C S α m) (h : Hist S) (f L u v : ℕ)
    (b : Retry.Tape C m) (t : Tape w d f) :
    ((privateRows codec d a h f L).run u v b t).1 =
      (runRows codec d (a.supply b).erase h f t L).map (fun z => (z.1,L-z.2)) := by
  induction a generalizing h f L with
  | pure => simp [privateRows,Supply.run,supply,Plan.erase,runRows]
  | read next ih =>
    obtain ⟨c,b⟩ := b
    exact ih c h f L b t
  | ask x next ih =>
    cases L with
    | zero => simp [privateRows,Supply.run,supply,Plan.erase,runRows]
    | succ L =>
      rw [privateRows.eq_def,supply,Plan.erase,runRows.eq_def]
      dsimp only
      cases lookup x h with
      | some y =>
        simp only [ih,Option.map_map,Function.comp_def,Nat.succ_sub_succ_eq_sub]
      | none =>
        cases f with
        | zero => rfl
        | succ f =>
          obtain ⟨bits,t⟩ := t
          simp only [Supply.run]
          cases sample codec h d bits with
          | none => rfl
          | some y =>
            simp only [Option.bind_some,ih,Option.map_map,Function.comp_def,Nat.succ_sub_succ_eq_sub]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
