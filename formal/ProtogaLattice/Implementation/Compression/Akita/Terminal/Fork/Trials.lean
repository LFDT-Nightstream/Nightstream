import ProtogaLattice.Implementation.Compression.Akita.Terminal.Fork.Family

/-!
# Capped single-coordinate retries in the ideal terminal permutation game
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalForkTrials

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalForkFamily
  AkitaTerminalPoolGrinding Finset Fintype RoK RetryBins

abbrev Word := AkitaSharedPool.Code .selective64

def alternative (current : Choice) (r : Word) : Option Choice :=
  if kept : (AkitaSharedPool.decode .selective64 r).isSome then
    let c : Choice := ⟨r,kept⟩
    if c = current then none else some c
  else none

theorem alternative_iff (current c : Choice) (r : Word) :
    alternative current r = some c ↔ c.val = r ∧ c ≠ current := by
  constructor
  · intro ok
    unfold alternative at ok
    split at ok
    next kept =>
      dsimp only at ok
      split at ok
      next => contradiction
      next ne => cases ok; exact ⟨rfl,ne⟩
    next => contradiction
  · rintro ⟨rfl,ne⟩
    simp [alternative,c.property,ne]

def test {h : History} {x : State} {base : Tuple} (i : Fin 5) (b : Bin h x base) (current : Choice)
    (accept : GoodWorld h x → Bool) (r : Word) : Bool :=
  (alternative current r).any fun c => accept (coordinates h x base i (b,c))

theorem test_iff {h : History} {x : State} {base : Tuple} (i : Fin 5) (b : Bin h x base) (current : Choice)
    (accept : GoodWorld h x → Bool) (r : Word) :
    test i b current accept r = true ↔ ∃ c : Choice, c.val = r ∧ c ≠ current ∧ accept (coordinates h x base i (b,c)) = true := by
  simp only [test,Option.any_eq_true,alternative_iff,and_assoc]

theorem hits {h : History} {x : State} {base : Tuple} (i : Fin 5) (b : Bin h x base) (current : Choice)
    (accept : GoodWorld h x → Bool) :
    (univ.filter (fun r => test i b current accept r = true)).card =
      ((successes (coordinates h x base i) (fun w => accept w = true) b).erase current).card := by
  classical
  let good := (successes (coordinates h x base i) (fun w => accept w=true) b).erase current
  have image : univ.filter (fun r => test i b current accept r = true) = good.image Subtype.val := by
    ext r
    simp only [mem_filter,mem_univ,true_and,mem_image,test_iff]
    constructor
    · rintro ⟨c,eqn,ne,valid⟩
      exact ⟨c,mem_erase.mpr ⟨ne,by simpa [successes] using valid⟩,eqn⟩
    · rintro ⟨c,member,eqn⟩
      obtain ⟨ne,valid⟩ := mem_erase.mp member
      exact ⟨c,eqn,ne,by simpa [successes] using valid⟩
  rw [image,card_image_of_injective _ Subtype.val_injective]

def mean (pass : Word → Bool) (cap : ℕ) : ℚ :=
  (∑ tape : Fin cap → Word, (searchCost (fun r => pass r=true) tape : ℕ) : ℕ) / ((2^131 : ℕ) : ℚ)^cap

theorem retry {h : History} {x : State} {base : Tuple} (i : Fin 5) (b : Bin h x base) (current : Choice)
    (accept : GoodWorld h x → Bool) (cap k : ℕ) (positive : 0 < k)
    (many : k < (successes (coordinates h x base i) (fun w => accept w=true) b).card) :
    let pass := test i b current accept
    mean pass cap ≤ ((2^131 : ℕ) : ℚ)/k ∧
      Nat.card {tape : Fin cap → Word // ∀ j, pass (tape j)=false} ≤ (2^131-k)^cap := by
  classical
  let pass := test i b current accept
  let ok := univ.filter (fun u => pass u = true)
  have enough : k ≤ ok.card := by
    change k ≤ (univ.filter (fun r => test i b current accept r = true)).card
    rw [hits]
    apply le_trans _ pred_card_le_card_erase
    omega
  have total : Fintype.card Word = 2^131 := Fintype.card_fin _
  constructor
  · have bound := mul_sum_searchCost_le (fun r => pass r=true) (univ : Finset Word) cap
    rw [Fintype.piFinset_univ,card_univ,total] at bound
    have small := (Nat.mul_le_mul_right (∑ tape : Fin cap → Word, searchCost (fun r => pass r=true) tape) enough).trans bound
    unfold mean
    rw [div_le_div_iff₀ (by positivity) (by exact_mod_cast positive)]
    rw [Nat.mul_comm,pow_succ'] at small
    exact_mod_cast small
  · let bad := univ.filter (fun w => pass w=false)
    have rest : bad.card+ok.card=2^131 := by
      simpa [bad,ok,add_comm,total] using card_filter_add_card_filter_not (s := (univ : Finset Word)) (fun w => pass w = true)
    have fiber : univ.filter (fun tape : Fin cap → Word => ∀ j, pass (tape j)=false) = piFinset (fun _ => bad) := by
      ext word
      simp [bad,mem_piFinset]
    rw [Nat.card_eq_fintype_card,Fintype.card_subtype,fiber,card_piFinset_const]
    exact Nat.pow_le_pow_left (by omega) _

open AkitaTerminalPoolSimulation

abbrev Verifier := OracleComp (PermQuery State) State Bool

def accepted {h : History} {x : State} (verify : Verifier) (w : GoodWorld h x) : Bool :=
  (verify.runCount (PermQuery.answer w.val)).1

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalForkTrials
