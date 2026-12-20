import RecursiveFoldMemory
import ProtogaLattice.Proofs.IVC.Verifier.FinalKnowledge

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold

attribute [local instance] Circuit.fact_nonSquare_v1

namespace Registration

variable {e k : ℕ} (r : Registration e k)

abbrev Item := (c : Fin k) × Fin (r.prior c)

abbrev total := ∑ c, r.prior c

def packets := (r.total + 31) / 32

def size (i : Fin r.packets) := min 32 (r.total - 32 * i.val)

abbrev Address := (i : Fin r.packets) × Fin (r.size i)

theorem size_range (i : Fin r.packets) : 1 ≤ r.size i ∧ r.size i ≤ 32 := by
  have lt : i.val < (r.total + 31) / 32 := i.isLt
  unfold size
  omega

def flatten : r.Address ≃ Fin r.total where
  toFun x := ⟨32 * x.1.val + x.2.val, by
    have h := x.2.isLt
    unfold size at h
    omega⟩
  invFun j := ⟨⟨j.val / 32, by unfold packets; omega⟩, ⟨j.val % 32, by
    unfold size
    dsimp
    omega⟩⟩
  left_inv := by
    rintro ⟨i, j⟩
    have h := (j.isLt.trans_le (r.size_range i).2)
    have eq : (⟨(32 * i.val + j.val) / 32, by unfold packets at *; omega⟩ : Fin r.packets) = i :=
      Fin.ext (by dsimp; omega)
    apply Sigma.ext eq
    exact (Fin.heq_ext_iff (congrArg r.size eq)).mpr (by dsimp; omega)
  right_inv := by intro j; apply Fin.ext; dsimp; omega

def address : r.Item ≃ r.Address := finSigmaFinEquiv.trans r.flatten.symm

theorem location (x : r.Item) :
    32 * (r.address x).1.val + (r.address x).2.val =
      (∑ i : Fin x.1.val, r.prior (Fin.castLE x.1.isLt.le i)) + x.2.val := by
  change (r.flatten (r.address x)).val = _
  rw [address, Equiv.trans_apply, Equiv.apply_symm_apply]
  exact finSigmaFinEquiv_apply x

variable (s : r.Submission)

theorem limits (ok : r.Public s) :
    r.total ≤ k * 63 ∧ r.packets ≤ (k * 63 + 31) / 32 ∧
      (∑ c, (s.terminal c).steps) ≤ k * 64 ∧
      claimCount (fun c => (s.terminal c).steps) ≤ 2 * k := by
  have cap (c : Fin k) : r.prior c + 1 ≤ 64 :=
    (bounds _ _ (ok c).2.2).1
  have total : r.total ≤ k * 63 := by
    refine (Finset.sum_le_sum (s := Finset.univ) (f := r.prior) (g := fun _ => 63)
      fun c _ => Nat.le_of_succ_le_succ (cap c)).trans ?_
    simp
  refine ⟨total, Nat.div_le_div_right (Nat.add_le_add_right total 31), ?_, claimCount_le _⟩
  refine (Finset.sum_le_sum (s := Finset.univ) (f := fun c => (s.terminal c).steps)
    (g := fun _ => 64) fun c _ => (ok c).2.2.1.trans_le (cap c)).trans ?_
  simp

theorem create_limits {r : Registration e 3} (s : r.Submission) (ok : r.Public s) :
    r.total ≤ 189 ∧ r.packets + 1 ≤ 7 ∧ (∑ c, (s.terminal c).steps) ≤ 192 ∧
      claimCount (fun c => (s.terminal c).steps) ≤ 6 := by
  obtain ⟨items, batches, steps, claims⟩ := r.limits s ok
  exact ⟨items, Nat.succ_le_succ batches, steps, claims⟩

abbrev lanes (i : Fin r.packets) (j : Fin (r.size i)) :=
  r.lane (r.address.symm ⟨i,j⟩).1

def runs (i : Fin r.packets) (j : Fin (r.size i)) : RunProof (ℓ₀ := 6) (r.lanes i j) :=
  let x := r.address.symm ⟨i,j⟩
  s.slots x.1 x.2

theorem packet_pre (ok : r.Public s) (i : Fin r.packets) (j : Fin (r.size i)) :
    (r.runs s i j).Pre packing := by
  let x := r.address.symm ⟨i,j⟩
  exact ((checked_iff _ _).mp (ok x.1).2.2).2.2.1 x.2

theorem packet_claims (ok : r.Public s) (i : Fin r.packets) :
    claimList (fun j => (r.runs s i j).steps) = (List.finRange (r.size i)).map (·, false) ∧
      claimCount (fun j => (r.runs s i j).steps) = r.size i := by
  have eq : (fun j => (r.runs s i j).steps) = fun _ => 1 :=
    funext fun j => (r.packet_pre s ok i j).2.2.1.1
  rw [eq]
  simp [claimList, claimCount]

abbrev FinalWitnesses := ∀ c, (r.lane c).types.FreshWitness
abbrev EarlierWitnesses := ∀ i j, (r.lanes i j).types.FreshWitness

variable (last : r.FinalWitnesses) (earlier : r.EarlierWitnesses)

def assemble : r.Witnesses := fun c => Fin.snoc
  (fun j => let x := r.address ⟨c,j⟩; earlier x.1 x.2) (last c)

theorem fresh_of_packets
    (terminal : ∀ c, FreshOK (ℓ₀ := 6) (r.lane c) (s.terminal c).fresh (last c))
    (others : ∀ i j, FreshOK (ℓ₀ := 6) (r.lanes i j) (r.runs s i j).fresh (earlier i j)) :
    r.Fresh s (r.assemble last earlier) := by
  have all (x : r.Item) : FreshOK (ℓ₀ := 6) (r.lane x.1) (s.slots x.1 x.2).fresh
      (earlier (r.address x).1 (r.address x).2) := by
    obtain ⟨⟨i,j⟩, rfl⟩ := r.address.symm.surjective x
    rw [Equiv.apply_symm_apply]
    exact others i j
  exact fun c => opened_snoc _ _ _ _ (fun j => all ⟨c,j⟩) (terminal c)

end Registration
end ProtogaLattice.Exec.IVC.Lane.RecursiveFold

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.location
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.create_limits
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.packet_claims
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.fresh_of_packets
