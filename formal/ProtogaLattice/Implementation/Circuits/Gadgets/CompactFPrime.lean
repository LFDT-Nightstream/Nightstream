import ProtogaLattice.Implementation.FPrime.CCS
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactLane

/-!
# The compact recursive fold verifier
-/

namespace ProtogaLattice.Exec.Circuit.CompactLane

open FormalCircuit IVC
open ProtogaLattice.Exec.CompactLane (Compact project lift)
open ProtogaLattice.Exec.IVC.CompactLane (compactTypes compactScheme compactStateHash compactStateTag)

local notation "Q" => Params.v1Modulus
set_option maxHeartbeats 2400000
set_option maxRecDepth 20000
variable {r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [NeZero N]
variable (X : LaneIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
local notation "Acc" => Compact (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N
local notation "Native" => Compact (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N

abbrev Input := LaneFPrimeIn N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.dk.cs.w (mergedKh X.b X.dk.cs.degree) Acc
abbrev Output := LaneFPrimeOut N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.dk.cs.w Acc

variable {X} in
def inputDepends (inp : Input X) (m : ℕ) : Prop :=
  (∀ j, (inp.key j).DependsBelow m) ∧ inp.iter.DependsBelow m ∧ (∀ j, (inp.z0 j).DependsBelow m) ∧
    (∀ j, (inp.zi j).DependsBelow m) ∧ (∀ j, (inp.zNext j).DependsBelow m) ∧
    DependsBelow inp.U m ∧ (∀ i, (inp.cm i).DependsBelow m) ∧ (∀ j, (inp.xu j).DependsBelow m) ∧
    inp.π.DependsBelow m ∧ (∀ j, (inp.sIn j).DependsBelow m) ∧ ∀ j, (inp.sOut j).DependsBelow m

variable {X} in
def outputDepends (out : Output X) (m : ℕ) : Prop :=
  (∀ j, (out.zNext j).DependsBelow m) ∧ DependsBelow out.U m ∧ ∀ j, (out.x j).DependsBelow m

def statement (inp : Input X) : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w :=
  ⟨inp.key, inp.iter - Lin.ofConst 1, liftForms inp.U, inp.cm, inp.xu⟩

def evalInput (inp : Input X) (env : Env Q) (ω : Fin X.ww → Fin Q) :
    Protocols.IVC.Input (compactTypes X) :=
  ⟨fun j => (inp.key j).eval env, (inp.iter.eval env).val, fun j => (inp.z0 j).eval env,
    fun j => (inp.zi j).eval env, evalCompact r inp.U env,
    (fun i => (inp.cm i).eval env, fun j => (inp.xu j).eval env), ω, inp.π.eval r env⟩

def initial : Native := project (laneInitAcc : LaneAccC (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N)

def running (e : Fin Q) (a : Native) : Native := if e = 0 then initial else a

def evalOutput (inp : Input X) (out : Output X) (env : Env Q) : Protocols.IVC.Output (compactTypes X) :=
  ⟨fun j => (out.zNext j).eval env, running (if inp.iter.eval env = 0 then 0 else 1)
    (evalCompact r out.U env), fun j => (out.x j).eval env⟩

def prior (inp : Input X) (env : Env Q) : Protocols.IVC.HashInput (compactTypes X) :=
  ⟨fun j => (inp.key j).eval env, (inp.iter.eval env).val, fun j => (inp.z0 j).eval env,
    fun j => (inp.zi j).eval env, evalCompact r inp.U env⟩

def selectedDigest (en : Lin Q) (a : Acc) : FormalCircuit Q (List (Lin Q)) :=
  let base := nativeDigest X.params (initial : Native)
  (compactDigestFC X.params a).andThen fun d =>
    (forFC 0 fun j : Fin 4 => selectCircuit en (d.getD j 0) (Lin.ofConst (base.getD j 0))).mapOut List.ofFn

omit [Fact (NonSquare Q r)] in
theorem selectedDigest_sound (en : Lin Q) (a : Acc) {m : ℕ} {env : Env Q}
    (bit : en.eval env = 0 ∨ en.eval env = 1)
    (h : (selectedDigest X en a).Spec m env) :
    ((selectedDigest X en a).main.output m).map (·.eval env) =
      nativeDigest X.params (running (en.eval env) (evalCompact r a env)) := by
  let base := nativeDigest X.params (initial : Native)
  unfold selectedDigest at h ⊢
  obtain ⟨hd, hs⟩ := h
  have dig := digest_matches X.params a r m env hd
  generalize hds : (compactDigestFC X.params a).main.output m = ds at *
  have hword (j : Fin 4) : (ds.getD j 0).eval env = (nativeDigest X.params (evalCompact r a env)).getD j 0 := by
    rw [← dig]
    change _ = (ds.map (fun x => x.eval env)).getD j ((0 : Lin Q).eval env)
    rw [List.getD_map]
  have sel := forFC_sound (q:=Q) (0 : Lin Q)
    (fun j : Fin 4 => selectCircuit en (ds.getD j 0) (Lin.ofConst (base.getD j 0)))
    (·.eval env) (fun j => base.getD j 0 + en.eval env * ((ds.getD j 0).eval env - base.getD j 0))
    (fun j _ hj => by simpa only [selectCircuit, Lin.eval_ofConst] using hj) hs
  simp only [andThen_output, mapOut_output, List.map_ofFn, hds]
  apply List.ext_getElem
  · simp [nativeDigest, IVC.length_hash]
  · intro j h₁ h₂
    rw [List.getElem_ofFn, Function.comp_apply, sel, hword]
    rw [← List.getD_eq_getElem _ 0 h₂]
    rcases bit with hh | hh <;> rw [hh]
    · simp [running, base]
    · simp only [running, ite_eq_right one_ne_zero_Q, one_mul]
      abel

def foldFC (hN : N ≤ 64) (ht : 0 < t) (inp : Input X) (zf : Lin Q) :
    FormalCircuit Q (List (Lin Q) × Acc) :=
  (compactDigestFC X.params inp.U).andThen fun dig =>
  (laneVerifierFC .seventhPower r X.idx X.bits X.params X.b X.dk.cs hN (Lin.ofConst 1 - zf) (statement X inp)
    dig inp.π).andThen fun raw =>
  (projectFC (v1_twoN_lt hN) ht raw).mapOut fun a => (dig, a)

def hashesFC (inp : Input X) (zf : Lin Q) (dig : List (Lin Q))
    (U' : Acc) : FormalCircuit Q (Output X) :=
  (hashFC (rootForms (compactStateTag X)) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).andThen fun hi =>
  (selectedDigest X (Lin.ofConst 1 - zf) U').andThen fun dig' =>
  (hashFC (rootForms (compactStateTag X)) (stateForms inp.key (inp.iter + Lin.ofConst 1) inp.z0
    inp.zNext dig') X.dk.cs.w).andThen fun xo =>
  (forFC () fun j : Fin X.zw => condEqCircuit zf (inp.zi j) (inp.z0 j)).andThen fun _ =>
  (forFC () fun j : Fin X.dk.cs.w => condEqCircuit (Lin.ofConst 1 - zf)
    (inp.xu (Fin.natAdd X.dk.cs.w j)) (hi.getD j 0)).andThen fun _ =>
  (forFC () fun j : Fin X.dk.cs.w => eqCircuit (inp.sIn j) (hi.getD j 0)).andThen fun _ =>
  (forFC () fun j : Fin X.dk.cs.w => eqCircuit (inp.sOut j) (xo.getD j 0)).mapOut fun _ =>
    ⟨inp.zNext, U', fun j => xo.getD j 0⟩

/-- The lane `F'` in one slot: the guard on `i`, the lane fold of `u_i` into `U_i` at fold
index `i − 1`, and the state hashes. -/
def slotFC (hN : N ≤ 64) (ht : 0 < t) (k : ℕ) (hk : 2 ^ k + 1 < Q) (inp : Input X) : FormalCircuit Q (Output X) :=
  (iterGuardFC k hk inp.iter).andThen fun zf =>
  (foldFC X hN ht inp zf).andThen fun f =>
  hashesFC X inp zf f.1 f.2

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem stateForms_eq (key : Fin 4 → Lin Q) (i : Lin Q) (z0 z : Fin X.zw → Lin Q)
    (dig out : List (Lin Q)) (a : Native) (env : Env Q)
    (hout : out.map (·.eval env) = Duplex.hash Duplex.v1 (compactStateTag X)
      ((stateForms key i z0 z dig).map (·.eval env)) X.dk.cs.w)
    (hdig : dig.map (·.eval env) = nativeDigest X.params a) :
    (fun j : Fin X.dk.cs.w => (out.getD j 0).eval env) = compactStateHash X
      ⟨fun j => (key j).eval env, (i.eval env).val, fun j => (z0 j).eval env,
        fun j => (z j).eval env, a⟩ := by
  funext j
  rw [← getD_map_eval, hout, compactStateHash, IVC.CompactLane.compactStateWords]
  simp only [← hdig, Fin.ofNat_val_eq_self, stateForms, List.map_append, List.map_ofFn,
    List.map_cons, List.map_nil, Function.comp_def]

omit [Fact (NonSquare Q r)] in
theorem hashesFC_sound (inp : Input X) (zf : Lin Q)
    (dig : List (Lin Q)) (U' : Acc) {m : ℕ}
    {env : Env Q} (hsucc : (inp.iter.eval env).val + 1 < Q)
    (hbit : (Lin.ofConst 1 - zf).eval env = 0 ∨ (Lin.ofConst 1 - zf).eval env = 1)
    (hdig : dig.map (·.eval env) = nativeDigest X.params (evalCompact r inp.U env))
    (h : (hashesFC X inp zf dig U').Spec m env) :
    (fun j => (inp.sIn j).eval env) = compactStateHash X (prior X inp env) ∧
      (zf.eval env ≠ 0 → (fun j => (inp.zi j).eval env) = fun j => (inp.z0 j).eval env) ∧
      ((Lin.ofConst 1 - zf).eval env ≠ 0 →
        (fun j => (inp.xu (Fin.natAdd X.dk.cs.w j)).eval env) = compactStateHash X (prior X inp env)) ∧
      (fun j => (((hashesFC X inp zf dig U').main.output m).x j).eval env) =
        compactStateHash X ⟨fun j => (inp.key j).eval env, (inp.iter.eval env).val + 1,
          fun j => (inp.z0 j).eval env, fun j => (inp.zNext j).eval env, running ((Lin.ofConst 1 - zf).eval env) (evalCompact r U' env)⟩ ∧
      (fun j => (inp.sOut j).eval env) =
        (fun j => (((hashesFC X inp zf dig U').main.output m).x j).eval env) ∧
      ((hashesFC X inp zf dig U').main.output m).zNext = inp.zNext ∧
      ((hashesFC X inp zf dig U').main.output m).U = U' := by
  unfold hashesFC at h ⊢
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := h
  have hhi := hashFC_sound _ _ _ _ env h1
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  clear h1
  generalize (hashFC (rootForms (compactStateTag X)) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).main.output m = hi at *
  generalize (hashFC (rootForms (compactStateTag X)) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).main.next m = m₁ at *
  have hdig' := selectedDigest_sound X (Lin.ofConst 1 - zf) U' hbit h2
  clear h2
  generalize (selectedDigest X (Lin.ofConst 1 - zf) U').main.output m₁ = dig' at *
  generalize (selectedDigest X (Lin.ofConst 1 - zf) U').main.next m₁ = m₂ at *
  have hxo := hashFC_sound _ _ _ _ env h3
  clear h3
  generalize (hashFC (rootForms (compactStateTag X)) (stateForms inp.key (inp.iter + Lin.ofConst 1)
    inp.z0 inp.zNext dig') X.dk.cs.w).main.output m₂ = xo at *
  have hb1 := forFC_spec () _ h4
  have hb2 := forFC_spec () _ h5
  have hs1 := forFC_spec () _ h6
  have hs2 := forFC_spec () _ h7
  clear h4 h5 h6 h7
  have hiter1 : ((inp.iter + Lin.ofConst 1).eval env).val = (inp.iter.eval env).val + 1 := by
    rw [Lin.eval_add, Lin.eval_ofConst, ← ofNat_val_succ, Fin.val_ofNat, Nat.mod_eq_of_lt hsucc]
  have hhiv := stateForms_eq X inp.key inp.iter inp.z0 inp.zi dig hi
    (evalCompact r inp.U env) env hhi hdig
  generalize running ((Lin.ofConst 1 - zf).eval env) (evalCompact r U' env) = nextAcc at hdig' ⊢
  have hxov := stateForms_eq X inp.key (inp.iter + Lin.ofConst 1) inp.z0 inp.zNext dig'
    xo nextAcc env hxo hdig'
  rw [hiter1] at hxov
  refine ⟨funext fun j => ?_, fun hz => funext fun j => ?_, fun hz => funext fun j => ?_, hxov,
    funext fun j => ?_, trivial, trivial⟩
  · obtain ⟨_, hj⟩ := hs1 j
    rw [show (inp.sIn j).eval env = (hi.getD j 0).eval env from hj]
    exact congrFun hhiv j
  · obtain ⟨_, hj⟩ := hb1 j
    exact Or.resolve_left hj hz
  · obtain ⟨_, hj⟩ := hb2 j
    rw [Or.resolve_left hj hz]
    exact congrFun hhiv j
  · obtain ⟨_, hj⟩ := hs2 j
    exact hj

theorem foldFC_sound (hN : N ≤ 64) (ht : 0 < t) (hX : X.sponge = Duplex.v1)
    (hℓ : ℓ₀ + ℓ₁ < 2^32) (hℓ₂ : ℓ₂ < 2^32) (inp : Input X) (zf : Lin Q)
    {m : ℕ} {env : Env Q} (h : (foldFC X hN ht inp zf).Spec m env) :
    ((foldFC X hN ht inp zf).main.output m).1.map (·.eval env) = nativeDigest X.params (evalCompact r inp.U env) ∧
    (zf.eval env = 0 → inp.iter.eval env ≠ 0 → (inp.iter.eval env).val - 1 < X.L →
      (compactScheme X).verify (fun j => (inp.key j).eval env) ((inp.iter.eval env).val - 1)
        (evalCompact r inp.U env) (fun j => (inp.cm j).eval env, fun j => (inp.xu j).eval env)
        (inp.π.eval r env) = some (evalCompact r ((foldFC X hN ht inp zf).main.output m).2 env)) := by
  unfold foldFC at h ⊢
  obtain ⟨hh, hv, hp⟩ := h
  have hd := digest_matches X.params inp.U r m env hh
  simp only [andThen_output, mapOut_output]
  generalize (compactDigestFC X.params inp.U).main.output m = d at *
  generalize (compactDigestFC X.params inp.U).main.next m = n at *
  have hp' := projectFC_sound (r := r) (v1_twoN_lt hN) ht _ _ env hp
  refine ⟨hd, fun hz hi hbound => ?_⟩
  rw [hp']
  let dg : LaneAccC (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8 :=
    Duplex.bytesOfElems ∘ nativeDigest X.params ∘ project
  have hdg : dg (laneAccEval r (statement X inp).acc env) = Duplex.bytesOfElems (d.map (·.eval env)) := by
    rw [hd]
    simp [dg, statement, eval_liftForms, Exec.CompactLane.project_lift]
  have heng : (Lin.ofConst 1 - zf).eval env ≠ 0 := by
    rw [Lin.eval_sub, Lin.eval_ofConst, hz, sub_zero]; exact one_ne_zero_Q
  have hind : ((statement X inp).index.eval env).val = (inp.iter.eval env).val - 1 := by
    change ((inp.iter - Lin.ofConst 1).eval env).val = _
    rw [Lin.eval_sub, Lin.eval_ofConst, val_sub_one_Q hi]
  have full := laneVerifierFC_sound_digest .seventhPower r X.idx X.bits X.params X.b X.dk.cs hN _
    (statement X inp) d inp.π hℓ hℓ₂ ht X.L n env hv dg hdg heng (hind ▸ hbound)
  have hst : (statement X inp).eval r env = ⟨Duplex.bytesOfElems (List.ofFn fun j => (inp.key j).eval env),
      (inp.iter.eval env).val - 1, lift (evalCompact r inp.U env),
      fun j => (inp.cm j).eval env, fun j => (inp.xu j).eval env⟩ := by
    simp [statement, LLaneStatement.eval, Lin.eval_sub, Lin.eval_ofConst, val_sub_one_Q hi, eval_liftForms]
  rw [hst] at full
  change Option.map (fun p => project p.1) (laneFsVerify {X.xof with digest := dg} _ _ _ _ _ _ _) = _
  rw [laneXof_eq X hX, full]
  rfl

theorem slotFC_sound (hN : N ≤ 64) (ht : 0 < t) (k : ℕ) (hk : 2^k + 1 < Q)
    (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2^32) (hℓ₂ : ℓ₂ < 2^32) (hL : X.L = 2^k)
    (inp : Input X) (m : ℕ) (env : Env Q) (h : (slotFC X hN ht k hk inp).Spec m env)
    (ω : Fin X.ww → Fin Q) (hω : X.valid (evalInput X inp env ω).zi ω)
    (hF : X.F (evalInput X inp env ω).zi ω = fun j => (inp.zNext j).eval env) :
    (compactScheme X).Transition (evalInput X inp env ω)
        (evalOutput X inp ((slotFC X hN ht k hk inp).main.output m) env) ∧
      (fun j => (inp.sIn j).eval env) = compactStateHash X (evalInput X inp env ω).prior ∧
      (fun j => (inp.sOut j).eval env) = (evalOutput X inp ((slotFC X hN ht k hk inp).main.output m) env).x ∧
      (evalInput X inp env ω).iteration + 1 < Q := by
  unfold slotFC at h ⊢
  obtain ⟨hg, hf, hh⟩ := h
  obtain ⟨hz, hrng⟩ := iterGuardFC_sound k hk inp.iter hg
  simp only [andThen_output]
  generalize (iterGuardFC k hk inp.iter).main.output m = zf at *
  generalize (iterGuardFC k hk inp.iter).main.next m = n at *
  have hsucc : (inp.iter.eval env).val + 1 < Q := by
    have := Nat.one_le_two_pow (n := k)
    by_cases hi : inp.iter.eval env = 0
    · rw [hi, Fin.val_zero]; omega
    · have := hrng hi; omega
  obtain ⟨hdig, hverify⟩ := foldFC_sound X hN ht hX hℓ hℓ₂ inp zf hf
  generalize (foldFC X hN ht inp zf).main.output n = f at *
  generalize (foldFC X hN ht inp zf).main.next n = n' at *
  have he : (Lin.ofConst 1 - zf).eval env = (if inp.iter.eval env = 0 then 0 else 1) := by
    rw [Lin.eval_sub, Lin.eval_ofConst, hz]; split <;> simp
  have hb : (Lin.ofConst 1 - zf).eval env = 0 ∨ (Lin.ofConst 1 - zf).eval env = 1 := by
    rw [he]; split <;> simp
  obtain ⟨hsIn, hzz, hxu, hxo, hsOut, hzN, hUN⟩ := hashesFC_sound X inp zf f.1 f.2 hsucc hb hdig hh
  rw [he] at hxo
  generalize (hashesFC X inp zf f.1 f.2).main.output n' = o at *
  obtain ⟨oz, oU, ox⟩ := o
  simp only at hzN hUN
  subst hzN hUN
  refine ⟨⟨hω, hF.symm, hxo, ?_⟩, hsIn, hsOut, hsucc⟩
  by_cases hi : inp.iter.eval env = 0
  · rw [ite_eq_left hi] at hz
    exact Or.inl ⟨by show (inp.iter.eval env).val = 0; rw [hi]; rfl, hzz (hz ▸ one_ne_zero_Q), by
      simp [evalOutput, running, hi, initial, compactScheme]⟩
  · rw [ite_eq_right hi] at hz
    have hv := hverify hz hi (hL ▸ hrng hi)
    refine Or.inr ⟨Nat.pos_of_ne_zero fun h => hi (Fin.ext h), hxu ?_, ?_⟩
    · rw [Lin.eval_sub, Lin.eval_ofConst, hz, sub_zero]; exact one_ne_zero_Q
    · simpa only [evalOutput, evalInput, ite_eq_right hi, running, ite_eq_right one_ne_zero_Q] using hv

end ProtogaLattice.Exec.Circuit.CompactLane
