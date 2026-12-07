import ProtogaLattice.Proofs.Compression.Akita.Extension.Permutation
import ProtogaLattice.Proofs.Security.Oracle.SelectedCheckpoint

/-! # Count terminal input-output pairs first discovered in either direction
The nonce input menu follows Akita d50f700, `akita-sumcheck/src/proof_stream.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaExtensionDiscovery
open AkitaExtensionPermutation AkitaTerminalNonceInputs AkitaTerminalPoolOrbit RoK RoK.PermQuery Finset

noncomputable def forward (predict : State → Option Pick) (x : State) : Finset State :=
  ((predict x).map fun pick => targets pick.site.bits pick.roots).getD ∅

noncomputable def watched (predict : State → Option Pick) (_ : History) : PermQuery State → Finset State
  | .inl x => forward predict x
  | .inr _ => menu

def Revealed {α : Type} (predict : State → Option Pick) (a : OracleComp (PermQuery State) State α)
    (h : History) (p : Equiv.Perm State) : Prop :=
  ∃ x, x ∉ h.map Prod.fst ∧ x ∈ menu ∧ p x ∈ forward predict x ∧ (SelectedCheckpoint.First x a p).isSome

attribute [local irreducible] menu forward

theorem discovery {α : Type} (predict : State → Option Pick) (a : OracleComp (PermQuery State) State α)
    (h : History) (p : Equiv.Perm State) (old : Agrees p h) (hit : Revealed predict a h p) :
    PermEscapes (watched predict) a h p := by
  obtain ⟨x,fresh,tag,target,seen⟩ := hit
  induction a generalizing h with
  | pure => contradiction
  | query t next ih =>
    cases t with
    | inl y =>
      by_cases eqn : y=x
      · subst y; exact Or.inl ⟨fresh,target⟩
      · simp only [SelectedCheckpoint.First,ite_eq_right eqn] at seen
        exact Or.inr (ih _ _ ((agrees_reveal_cons (t := .inl y)).mpr ⟨old,rfl⟩)
          (by simp [reveal,fresh,Ne.symm eqn]) seen)
    | inr y =>
      by_cases eqn : p.symm y=x
      · refine Or.inl ⟨?_,by change p.symm y ∈ menu; rwa [eqn]⟩
        intro known
        obtain ⟨v,hv,value⟩ := List.mem_map.mp known
        have src := p.symm_apply_eq.mpr ((old v hv).trans value).symm
        exact fresh (List.mem_map.mpr ⟨v,hv,src.symm.trans eqn⟩)
      · simp only [SelectedCheckpoint.First,ite_eq_right eqn] at seen
        exact Or.inr (ih _ _ ((agrees_reveal_cons (t := .inr y)).mpr ⟨old,rfl⟩)
          (by simp [reveal,answer,fresh,Ne.symm eqn]) seen)

def count := max (AkitaExtensionSampler.hitCount 2 3) (17*2^1546)

theorem watch_count (predict : State → Option Pick) (h : History) (q : PermQuery State) :
    (watched predict h q).card ≤ count := by
  cases q with
  | inr => exact tag_count.trans (le_max_right ..)
  | inl x =>
    apply le_trans _ (le_max_left ..)
    cases chosen : predict x with
    | none => simp [watched,forward,chosen]
    | some p =>
      simp only [watched,forward,chosen,Option.map_some,Option.getD_some]
      rw [target_card _ (by cases p.site <;> decide)]
      exact price p

attribute [local irreducible] Revealed watched count

open Classical in
noncomputable def revealedCount {α : Type} (predict : State → Option Pick) (a : OracleComp (PermQuery State) State α)
    (h : History) := #{p : Equiv.Perm State | Agrees p h ∧ Revealed predict a h p}

theorem filter_count {W : Type} [Fintype W] {P R : W → Prop} [DecidablePred P] [DecidablePred R]
    (included : ∀ w, P w → R w) : (#{w | P w} : ℚ) ≤ #{w | R w} := by
  apply Nat.cast_le.mpr
  apply card_le_card
  intro w member
  simp only [mem_filter,mem_univ,true_and] at member ⊢
  exact included w member

theorem bounded {α : Type} (predict : State → Option Pick) (a : OracleComp (PermQuery State) State α)
    (h : History) (Q : Nat) (budget : a.QueryBound Q) :
    (revealedCount predict a h : ℚ) ≤
      permEscapeSum (fun _ => count) (2^1600) (dom h).card Q * #{p : Equiv.Perm State | Agrees p h} := by
  classical
  unfold revealedCount
  have esc := card_permEscapes_le_of_agrees (watched predict) (fun _ => count)
    (fun hist q _ => watch_count predict hist q) budget h
  rw [state_dimensions.2] at esc
  exact (filter_count (fun p both => ⟨both.1,discovery predict a h p both.1 both.2⟩)).trans esc

theorem discovery_bound {α : Type} (predict : State → Option Pick) (a : OracleComp (PermQuery State) State α)
    (h : History) (Q : Nat) (budget : a.QueryBound Q) (room : (dom h).card + Q ≤ 2^1600) :
    (revealedCount predict a h : ℚ) ≤
      ((Q : ℚ) * count / ((2^1600-(dom h).card-Q+1 : Nat) : ℚ)) * #{p : Equiv.Perm State | Agrees p h} :=
  (bounded predict a h Q budget).trans (mul_le_mul_of_nonneg_right
    (AkitaExtensionSampler.constant_fraction count _ Q room) (Nat.cast_nonneg _))

end ProtogaLattice.Exec.IVC.Lane.AkitaExtensionDiscovery
