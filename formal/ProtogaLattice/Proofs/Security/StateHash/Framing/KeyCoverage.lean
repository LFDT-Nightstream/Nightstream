import ProtogaLattice.Proofs.Security.StateHash.Framing.Projection
import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.Family

/-!
# Setup-key coverage in the framed DR-018 hash experiment
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedHashKeyCoverage

open Protocols.IVC FramedStateHash OutputSupport Circuit
attribute [local instance] fact_nonSquare_v1

def occurs (k : Words) (seed : List UInt8) := ∃ a : Application, k = (a.scheme seed).key

open Classical in
noncomputable def share (k : Words) := ((Finset.univ.filter fun z : Seed => occurs k (List.ofFn z)).card : ℚ) / Fintype.card Seed

def inputAt (a : Application) (k : Words) (v : Words × Fin Params.v1Modulus) : HashInput (a.lane []).types :=
  { family [] a v with key := k }

theorem distinct (a : Application) (k : Words) : Function.Injective (inputAt a k) := by
  intro v w eq
  exact Prod.ext (congrArg HashInput.z0 eq) (congrArg (fun x => x.current (0 : Fin 4)) eq)

theorem payload_for_key (a : Application) (k : Words) : ∃ raw : List Bool, raw.length = 254848 ∧
    ∀ seed, keyedStructuredCollision seed raw ↔ occurs k seed := by
  have size : Fintype.card Words < Fintype.card (Words × Fin Params.v1Modulus) := by
    rw [Fintype.card_prod,Fintype.card_fin]
    exact lt_mul_of_one_lt_right Fintype.card_pos (by decide)
  obtain ⟨v,w,ne,same⟩ := Fintype.exists_ne_map_eq_of_card_lt
    (fun y : Words × Fin Params.v1Modulus => ((a.lane []).scheme.hash (inputAt a k y) : Words)) size
  let x := inputAt a k v
  let y := inputAt a k w
  let d := (pack (seed := []) ⟨a,x,y⟩).2
  let bytes := seedBits (payload.encode d)
  have read : (readOctets bytes).bind payload.decode = some d := by
    rw [readOctets_seedBits,Option.bind_some]
    exact (payload.canonical _ _).mpr rfl
  have ok := messages_win a [] x y (show 0 < Params.v1Modulus by decide)
    (show 0 < Params.v1Modulus by decide) (fun eq => ne (distinct a k eq)) same
  refine ⟨bytes,?_,fun seed => ?_⟩
  · rw [seedBits_length,payload_size]
  · constructor
    · rintro ⟨d',hd,key,_⟩
      have eq := Option.some.inj (hd.symm.trans read)
      subst d'
      exact key
    · intro key
      exact ⟨d,read,key,ok⟩

theorem constant_share (k : Words) (raw : List Bool)
    (law : ∀ seed, keyedStructuredCollision seed raw ↔ occurs k seed) :
    evidenceChance (bits := fun _ => 0) 32 (fun _ _ => raw) keyedStructuredCollision = share k := by
  classical
  have per (z : Seed) :
      ((Finset.univ.filter fun _ : Fin 0 → Bool => keyedStructuredCollision (List.ofFn z) raw).card : ℚ) =
        if occurs k (List.ofFn z) then 1 else 0 := by
    simp only [law,Finset.filter_const]
    split <;> simp only [Finset.card_univ,Fintype.card_unique,Finset.card_empty,Nat.cast_zero,Nat.cast_one]
  simp only [evidenceChance,share,pow_zero,div_one,per,Finset.sum_boole]

theorem floor (a : Application) (k : Words) (p : MachineProfile) (δ : ℚ)
    (room : 254862 ≤ p.control) (time : ∀ n, n+2 ≤ p.time.eval n)
    (hard : BoundedSuccess keyedStructuredCollision p δ) : share k ≤ δ := by
  obtain ⟨raw,len,law⟩ := payload_for_key a k
  rw [← constant_share k raw law]
  exact hard _ _ (ConstantOutput.admitted_within raw p (by omega) time)

theorem classify (raw : List Bool) : (∀ seed, ¬ keyedStructuredCollision seed raw) ∨
    ∃ k, ∀ seed, keyedStructuredCollision seed raw ↔ occurs k seed := by
  classical
  by_cases wins : ∃ seed, keyedStructuredCollision seed raw
  · obtain ⟨seed,d,read,_,ok⟩ := wins
    right
    refine ⟨d.1.1,fun other => ⟨?_,fun key => ⟨d,read,key,ok⟩⟩⟩
    rintro ⟨otherData,decoded,key,_⟩
    exact Option.some.inj (decoded.symm.trans read) ▸ key
  · exact Or.inl (fun seed h => wins ⟨seed,h⟩)

theorem constant_iff (a : Application) (p : MachineProfile) (δ : ℚ)
    (room : 254862 ≤ p.control) (time : ∀ n, n+2 ≤ p.time.eval n) :
    (∀ raw, p.Admits (fun _ => 0) (fun _ _ => raw) → evidenceChance (bits := fun _ => 0) 32 (fun _ _ => raw) keyedStructuredCollision ≤ δ) ↔
    ∀ k, share k ≤ δ := by
  classical
  constructor
  · intro all k
    obtain ⟨raw,len,law⟩ := payload_for_key a k
    exact constant_share k raw law ▸ all raw (ConstantOutput.admitted_within raw p (by omega) time)
  · intro bound raw _
    rcases classify raw with empty | ⟨k,law⟩
    · have nonneg : 0 ≤ share (fun _ => 0) := by unfold share; positivity
      have no : evidenceChance (bits := fun _ => 0) 32 (fun _ _ => raw) keyedStructuredCollision = 0 := by
        simp only [evidenceChance,Finset.filter_false_of_mem (fun _ _ => empty _),Finset.card_empty,
          Nat.cast_zero,zero_div,Finset.sum_const_zero]
      exact no ▸ nonneg.trans (bound _)
    · rw [constant_share k raw law]
      exact bound k

set_option maxRecDepth 5000 in
theorem preselected (a : Application) (z : Seed) :
    1/(2:ℚ)^256 ≤ share ((a.scheme (List.ofFn z)).key) := by
  classical
  let k := (a.scheme (List.ofFn z)).key
  have member : z ∈ Finset.univ.filter (fun y : Seed => occurs k (List.ofFn y)) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _,⟨a,rfl⟩⟩
  unfold share
  rw [SeededKernelCoverage.seedCount,Nat.cast_pow,Nat.cast_ofNat]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast Finset.card_pos.mpr ⟨z,member⟩

theorem joint_floor (depth : Nat) (wire : Wire) (attack : MachineProfile) (a : Application) (δ : ℚ)
    (bound : let p := TerminalReduction.jointProfile depth wire attack
      BoundedSuccess keyedStructuredCollision (FoldProjectionMachine.profileWithTape p p.tape) δ) :
    ∀ k, share k ≤ δ := by
  obtain ⟨room,time⟩ := projected_constant_budget depth wire attack
  exact fun k => floor a k _ δ room time bound

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedHashKeyCoverage
