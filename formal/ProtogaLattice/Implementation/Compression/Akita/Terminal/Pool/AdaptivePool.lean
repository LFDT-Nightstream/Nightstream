import ProtogaLattice.Proofs.Transcript.Duplex.PermutationCheckpoint
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Grinding

/-!
# Terminal nonce grinding after adaptive queries to the ideal permutation

Akita §10.3. A prefix can query the permutation in either direction and use the replies to
choose the nonce menu and target tuples. Repeated-input wins are counted on those same worlds.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalAdaptivePool

open RoK RoK.PermutationCheckpoint AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding Finset
open AkitaTerminalPool (alphabet)

structure Plan (limit targets : ℕ) where
  cursor : AkitaOrdinaryChild.Cursor
  direct : cursor.lane+2 ≤ 17
  choices : Finset AkitaTerminalNonceSupport.Nonces
  choices_le : choices.card ≤ limit
  wanted : Finset Tuple
  wanted_le : wanted.card ≤ targets

def Won {limit targets : ℕ} (v : Plan limit targets) (h : AkitaTerminalPoolOrbit.History) (p : World) :=
  ∃ n ∈ v.choices, Hit h (input v.cursor n) v.wanted p

def Prior {limit targets : ℕ} (v : Plan limit targets) (h : AkitaTerminalPoolOrbit.History) (p : World) :=
  ∃ n ∈ v.choices, input v.cursor n ∈ dom h ∧ Hit h (input v.cursor n) v.wanted p

def New {limit targets : ℕ} (v : Plan limit targets) (h : AkitaTerminalPoolOrbit.History) (p : World) :=
  ∃ n ∈ v.choices, input v.cursor n ∉ dom h ∧ Hit h (input v.cursor n) v.wanted p

noncomputable def rate (limit targets d : ℕ) : ℚ :=
  limit * ((targets:ℚ)/(alphabet.card:ℚ)^5 + ((1444+76*d:ℕ):ℚ)/(2^512-1:ℕ))

theorem new_count {limit targets d : ℕ} (v : Plan limit targets) (h : AkitaTerminalPoolOrbit.History)
    (size : (dom h).card ≤ d) (room : d+38 ≤ 2^1088) :
    worlds h (New v h) ≤ rate limit targets d * worlds h (fun _ => True) := by
  classical
  by_cases consistent : ∃ p : World, Agrees p h
  swap
  · rw [inconsistent h consistent,inconsistent h consistent,mul_zero]
  obtain ⟨p,old⟩ := consistent
  let menu := v.choices.filter fun n => input v.cursor n ∉ dom h
  have fresh (n) (hn : n ∈ menu) : input v.cursor n ∉ h.map Prod.fst :=
    fun seen => (mem_filter.mp hn).2 (List.mem_toFinset.mpr seen)
  have trials := (nonce_menu p h old v.cursor v.direct menu fresh (by omega) v.wanted).2
  have eqn (q : World) : (Agrees q h ∧ New v h q) ↔ ∃ n ∈ menu, Hit h (input v.cursor n) v.wanted q := by
    constructor
    · rintro ⟨_,n,hn,unseen,ok⟩
      exact ⟨n,mem_filter.mpr ⟨hn,unseen⟩,ok⟩
    · rintro ⟨n,hn,ok⟩
      exact ⟨ok.1,n,(mem_filter.mp hn).1,(mem_filter.mp hn).2,ok⟩
  have num := Nat.card_congr (Equiv.subtypeEquivRight eqn)
  simp only [worlds,num,and_true]
  apply trials.trans
  rw [← mul_assoc]
  apply mul_le_mul_of_nonneg_right _ (Nat.cast_nonneg _)
  unfold rate cost
  have menuSize : menu.card ≤ limit := (card_filter_le _ _).trans v.choices_le
  have numerator : 1444+76*(dom h).card ≤ 1444+76*d := by omega
  gcongr
  exact_mod_cast v.wanted_le

theorem fresh_trial {limit targets Q : ℕ}
    (a : OracleComp (PermQuery State) State (Plan limit targets)) (h : AkitaTerminalPoolOrbit.History)
    (bound : a.QueryBound Q) (room : (dom h).card+Q+38 ≤ 2^1088) :
    worlds h (finish New a h) ≤ rate limit targets ((dom h).card+Q) * worlds h (fun _ => True) := by
  apply adaptive
  exact bounded_leaves _ ((dom h).card+Q) (fun v hs size => new_count v hs size room) a h Q bound le_rfl

theorem separate {limit targets : ℕ} (a : OracleComp (PermQuery State) State (Plan limit targets))
    (h : AkitaTerminalPoolOrbit.History) (p : World) (ok : finish Won a h p) :
    finish New a h p ∨ finish Prior a h p := by
  induction a generalizing h with
  | pure v =>
    obtain ⟨n,mem,hit⟩ := ok
    by_cases seen : input v.cursor n ∈ dom h
    · exact Or.inr ⟨n,mem,seen,hit⟩
    · exact Or.inl ⟨n,mem,seen,hit⟩
  | query t k ih => exact ih (PermQuery.answer p t) _ ok

theorem grinding {limit targets Q : ℕ}
    (a : OracleComp (PermQuery State) State (Plan limit targets)) (h : AkitaTerminalPoolOrbit.History)
    (bound : a.QueryBound Q) (room : (dom h).card+Q+38 ≤ 2^1088) :
    worlds h (finish Won a h) ≤ worlds h (finish Prior a h) +
      rate limit targets ((dom h).card+Q) * worlds h (fun _ => True) := by
  have charges := fresh_trial a h bound room
  have split := split_count (fun p => Agrees p h ∧ finish Won a h p)
    (fun p => Agrees p h ∧ finish Prior a h p) (fun p => Agrees p h ∧ finish New a h p)
    (fun p hp => (separate a h p hp.2).elim (fun new => Or.inr ⟨hp.1,new⟩) (fun prior => Or.inl ⟨hp.1,prior⟩))
  calc
    _ ≤ worlds h (finish Prior a h) + worlds h (finish New a h) := by unfold worlds; exact_mod_cast split
    _ ≤ _ := add_le_add le_rfl charges

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalAdaptivePool
