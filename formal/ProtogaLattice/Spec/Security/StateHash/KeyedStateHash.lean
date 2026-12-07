import ProtogaLattice.Proofs.History.Recovery.CappedEvidence
import ProtogaLattice.Proofs.Security.StateHash.SeedLaw

/-!
# State-hash evidence tied to the setup used by reverse extraction
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyedStateHash

open Protocols.IVC OutputSupport
attribute [local instance] Circuit.fact_nonSquare_v1

/-- Reverse extraction supplies the verifier's key for the left input. The right input
uses the key read from the opened advice. -/
def wins (wire : Wire) (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ a x y, (wire.collision seed).decode output = some ⟨a, x, y⟩ ∧
    x.key = (a.scheme seed).key ∧ x.iteration < Params.v1Modulus ∧
    y.iteration < Params.v1Modulus ∧ x ≠ y ∧
    (a.lane seed).scheme.hash x = (a.lane seed).scheme.hash y

theorem wins_collision (wire : Wire) (seed : List UInt8) (output : List Bool) :
    wins wire seed output → collisionWins wire seed output := by
  rintro ⟨a,x,y,h,_,rest⟩
  exact ⟨a,x,y,h,rest⟩

theorem framed_win_iff (base : Wire) (header : Encoding FramedStateHash.Header)
    (seed : List UInt8) (metadata : FramedStateHash.Header)
    (data : FramedStateHash.Data × FramedStateHash.Data) :
    let bytes := FramedStateHash.encode header (FramedStateHash.unpack [] metadata data)
    wins (FramedStateHash.wire base header) seed bytes ↔
      collisionWins (FramedStateHash.wire base header) [] bytes ∧
        data.1.1 = (metadata.1.scheme seed).key := by
  intro bytes
  have read : ((FramedStateHash.wire base header).collision seed).decode bytes =
      some (FramedStateHash.unpack seed metadata data) := by
    apply (FramedStateHash.canonical seed header _ _).mpr
    simp only [FramedStateHash.encode, FramedStateHash.pack_unpack, bytes]
  rw [← FramedStateHash.collisionWins_seed_iff base header seed bytes]
  constructor
  · rintro ⟨a,x,y,decoded,key,rest⟩
    have same := Option.some.inj (decoded.symm.trans read)
    cases same
    exact ⟨⟨_,_,_,decoded,rest⟩,key⟩
  · rintro ⟨⟨a,x,y,decoded,rest⟩,key⟩
    have same := Option.some.inj (decoded.symm.trans read)
    cases same
    exact ⟨_,_,_,decoded,key,rest⟩

def keyed {T : Types} (S : Scheme T) : Pending T → Prop
  | .done (.collision x _) => x.key = S.key
  | _ => True

theorem keyed_start {T : Types} {P : Type}
    (S : Scheme T) (ext : ℕ → T.Running → P → T.RunningWitness) (c : Claim T P) :
    keyed S (Pending.start S ext c) := by
  unfold Pending.start
  split
  · trivial
  · split <;> trivial

theorem keyed_advance {T : Types} (S : Scheme T) (R : Relations T)
    (p : Pending T) (o : T.RunningWitness × T.FreshWitness ⊕ T.Break)
    (h : keyed S p) : keyed S (p.advance S R o) := by
  cases p with
  | done e => exact h
  | fold i z0 zi ws f =>
    rcases o with ⟨W,w⟩ | b
    · simp only [Pending.advance]
      split
      · split <;> trivial
      · rfl
    · trivial

theorem keyed_reached (a : Application) (seed : List UInt8)
    (c : TerminalReduction.ClaimAt a seed) (p : Pending (a.lane seed).types)
    (h : Reached a seed c p) : keyed (a.scheme seed) p := by
  induction h with
  | start => exact keyed_start (a.scheme seed) _ c
  | advance _ _ ih => exact keyed_advance (a.scheme seed) (a.relation seed) _ _ ih

theorem terminal_covers (wire : Wire) (depth : ℕ) (seed : List UInt8) (a : Application)
    (c : TerminalReduction.ClaimAt a seed) (attack : List Bool)
    (decoded : (wire.statement seed).decode attack = some ⟨a,c⟩)
    (within : c.steps < Params.v1Modulus) (result : Extraction (a.lane seed).types)
    (reached : Reached a seed c (.done result))
    (valid : result.Valid (a.scheme seed) (a.relation seed) c) :
    missingHistory wire depth seed attack (terminalBytes wire seed a result) →
      wins wire seed (terminalBytes wire seed a result) ∨
        solutionWins wire seed (terminalBytes wire seed a result) := by
  intro miss
  cases result with
  | history ws =>
    obtain ⟨a',c',equal,_,_,missing⟩ := miss
    rw [decoded] at equal
    cases Option.some.inj equal
    exact False.elim (missing ⟨ws, ((wire.history seed a).canonical _ _).mpr rfl, valid⟩)
  | collision x y =>
    have bounds := reachedCounterSafe a seed c within reached
    have key := keyed_reached a seed c _ reached
    exact .inl ⟨a,x,y,((wire.collision seed).canonical _ _).mpr rfl,
      key,bounds.1,bounds.2,valid⟩
  | broken b => exact .inr ⟨a,b,((wire.solution seed).canonical _ _).mpr rfl,valid⟩

open TerminalReduction in
theorem chosen_covers (depth : ℕ) (wire : Wire) (attack : MachineProfile) (capDepth : depth ≤ 64)
    (supported : Supported depth wire attack) (z : Seed) (raw : List Bool) (size : raw.length ≤ cap attack) :
    missingHistory wire depth (List.ofFn z) raw (chosen depth wire z raw) →
      wins wire (List.ofFn z) (chosen depth wire z raw) ∨
        solutionWins wire (List.ofFn z) (chosen depth wire z raw) := by
  classical
  intro miss
  obtain ⟨a,c,read,within,accept,_⟩ := show _ from miss
  have mem := (mem_decoded attack (wire.statement (List.ofFn z)) ⟨a,c⟩).mpr
    ((((wire.statement (List.ofFn z)).canonical raw ⟨a,c⟩).mp read) ▸ size)
  obtain ⟨res,reach,good⟩ := supported z a c mem within accept
  have existsReport : ∃ bs, Reports depth wire (List.ofFn z) raw bs :=
    ⟨_,a,c,res,read,within,accept,reach,good,rfl⟩
  have report : Reports depth wire (List.ofFn z) raw (chosen depth wire z raw) := by
    rw [chosen,dite_eq_left existsReport]
    exact existsReport.choose_spec
  obtain ⟨app,claim,result,decoded,limit,_,reached,valid,output⟩ := report
  have counter : claim.steps < Params.v1Modulus := (limit.trans capDepth).trans_lt (by decide)
  rw [output] at miss ⊢
  exact terminal_covers wire depth (List.ofFn z) app claim raw decoded counter result reached valid miss

theorem advantage_mono_tapes {a e : ℕ → ℕ} (n : ℕ) (A : Run a) (E : Run e) {P Q : Event}
    (h : ∀ (z : Fin n → UInt8) (r : Coins (a (seedBits (List.ofFn z)).length)) v,
      let s := List.ofFn z
      let x := seedBits s
      P s (A x r) (E (extractorInput x (List.ofFn r)) v) →
        Q s (A x r) (E (extractorInput x (List.ofFn r)) v)) :
    advantage n P A E ≤ advantage n Q A E := by
  classical
  unfold advantage
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply Finset.sum_le_sum
  intro z _
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply Finset.sum_le_sum
  intro r _
  unfold loss
  apply div_le_div_of_nonneg_right _ (by positivity)
  norm_cast
  apply Finset.card_le_card
  intro v hv
  exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, h z r v (Finset.mem_filter.mp hv).2⟩

def state_hash_advantage (wire : Wire) (attack : MachineProfile) (δ : ℚ) : Prop :=
  BoundedSuccess (wins wire) attack δ

/-- A real Poseidon2 collision at a deployed tag and width. The first state message
starts with the sampled setup key of a fitting application. The accumulator branch
uses the accumulator tag and its full message width. -/
def domainCollision (enc : Encoding SpongePair) (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ p, enc.decode output = some p ∧ p.AtDomainWidth ∧ p.Wins ∧
    match p.domain with
    | .state => ∃ (a : Application) (tail : List (Fin Params.v1Modulus)), p.left = List.ofFn (a.scheme seed).key ++ tail
    | .accumulator => True

open Circuit in
set_option maxRecDepth 8192 in
theorem fixed_accumulator_pair :
    ∃ p : SpongePair, p.domain = .accumulator ∧ p.AtDomainWidth ∧ p.Wins := by
  have more_messages {q m n : ℕ} (field : 1 < q) (width : m < n) :
      Fintype.card (Fin m → Fin q) < Fintype.card (Fin n → Fin q) := by
    simp only [Fintype.card_fun,Fintype.card_fin]
    exact Nat.pow_lt_pow_right field width
  let q := Params.v1Modulus
  let msg := fun x : Fin 1978 → Fin q => List.ofFn x
  let hash := fun x => Duplex.hash Duplex.v1 HashDomain.accumulator.tag (msg x) 4
  have len (x) : (hash x).length = 4 := length_hash ..
  let dig := fun x (i : Fin 4) => (hash x).get (i.cast (len x).symm)
  have size : Fintype.card (Fin 4 → Fin q) < Fintype.card (Fin 1978 → Fin q) :=
    more_messages (by decide) (by decide)
  obtain ⟨x,y,hne,heq⟩ := Fintype.exists_ne_map_eq_of_card_lt dig size
  have back (z) : List.ofFn (dig z) = hash z := by
    apply List.ext_getElem
    · simp [len]
    · intros
      rw [List.getElem_ofFn]
      rfl
  let p : SpongePair := ⟨.accumulator,msg x,msg y⟩
  refine ⟨p,rfl,?_,?_⟩
  · change (List.ofFn x).length = 1978 ∧ (List.ofFn y).length = 1978
    exact ⟨List.length_ofFn, List.length_ofFn⟩
  · change msg x ≠ msg y ∧ hash x = hash y
    exact ⟨fun h => hne (List.ofFn_injective h),(back x).symm.trans ((congrArg List.ofFn heq).trans (back y))⟩

theorem accumulator_profile_limit (enc : Encoding SpongePair) :
    ∃ p : SpongePair, p.domain = .accumulator ∧ p.AtDomainWidth ∧ p.Wins ∧
      ∀ (profile : MachineProfile) (δ : ℚ), (enc.encode p).length + 14 ≤ profile.control →
      (∀ n, n+2 ≤ profile.time.eval n) → BoundedSuccess (domainCollision enc) profile δ → 1 ≤ δ := by
  obtain ⟨p,domain,width,win⟩ := fixed_accumulator_pair
  refine ⟨p,domain,width,win,fun profile δ room time hard => ?_⟩
  have valid (seed) : domainCollision enc seed (enc.encode p) :=
    ⟨p,(enc.canonical ..).mpr rfl,width,win,by rw [domain]; trivial⟩
  have one := FramedStateHash.chance_of_constant_win valid
  exact one.symm.le.trans (hard _ _ (ConstantOutput.admitted_within _ profile room time))

theorem spongePair_key (a : Application) (seed : List UInt8)
    (x y : HashInput (a.lane seed).types) (key : x.key = (a.scheme seed).key) :
    let p := spongePair (a.lane seed) x y
    match p.domain with
    | .state => ∃ (app : Application) (tail : List (Fin Params.v1Modulus)), p.left = List.ofFn (app.scheme seed).key ++ tail
    | .accumulator => True := by
  dsimp only
  by_cases same : (a.lane seed).stateElems x = (a.lane seed).stateElems y
  · rw [spongePair, ite_eq_left same]
    trivial
  · rw [spongePair, ite_eq_right same]
    refine ⟨a, ?_⟩
    simp only [LaneIVC.stateElems, key, List.append_assoc]
    exact ⟨_, rfl⟩

theorem of_domainCollision (wire : Wire) (enc : Encoding SpongePair)
    (attack primitive : MachineProfile) (δ : ℚ)
    (cost : ProjectedWithin (spongeOutput wire enc) attack primitive)
    (hard : BoundedSuccess (domainCollision enc) primitive δ) :
    state_hash_advantage wire attack δ := by
  intro bits A admitted
  apply le_trans (projectedChance 32 A (spongeOutput wire enc) (wins wire) (domainCollision enc) ?_)
  · exact hard bits _ (cost bits A admitted)
  · rintro seed out ⟨a,x,y,read,key,hx,hy,ne,hash⟩
    refine ⟨spongePair (a.lane seed) x y, ?_, spongePair_width seed a x y,
      spongePair_wins (a.lane seed) rfl rfl rfl rfl x y hx hy ne hash, spongePair_key a seed x y key⟩
    simp only [spongeOutput,read]
    exact (enc.canonical _ _).mpr rfl

open TerminalReduction in
theorem reduction_from_supported (depth : ℕ) (wire : Wire) (attack : MachineProfile)
    (capDepth : depth ≤ 64) (supported : Supported depth wire attack)
    (bits : ℕ → ℕ) (A : Run bits) (adm : attack.Admits bits A) :
    ∃ E : Run (fun _ => 0), (extractProfile depth wire attack).Admits (fun _ => 0) E ∧
      (jointProfile depth wire attack).Admits (jointBits bits (fun _ => 0))
        (jointOutput A E reportEvidence) ∧
      advantage 32 (missingHistory wire depth) A E ≤
        evidenceChance 32 (jointOutput A E reportEvidence) (wins wire) +
        evidenceChance 32 (jointOutput A E reportEvidence) (solutionWins wire) := by
  let f : TerminalTable.Renderer bits 0 := fun z r _ => chosen depth wire z (A (seedBits (List.ofFn z)) r)
  have size (z : Seed) (r : Coins (bits (seedBits (List.ofFn z)).length)) :
      (A (seedBits (List.ofFn z)) r).length ≤ cap attack :=
    output_le adm _ List.length_ofFn r
  obtain ⟨E,cost,joint,exactRun⟩ := TerminalTable.machines attack A adm 0 (bound depth wire attack) f
    (fun z r _ => chosen_le depth wire attack z _ (size z r))
  refine ⟨E,cost,joint,?_⟩
  rw [joint_output_chance, joint_output_chance]
  refine (advantage_mono_tapes 32 A E ?_).trans
    (advantage_union 32 A E (fun s _ y => wins wire s y) (fun s _ y => solutionWins wire s y))
  intro z r v
  dsimp only [reportEvidence]
  rw [exactRun z r v]
  exact chosen_covers depth wire attack capDepth supported z _ (size z r)

open TerminalReduction in
theorem history_from_supported (depth : ℕ) (wire : Wire) (attack : MachineProfile) (δhash δmsis : ℚ)
    (capDepth : depth ≤ 64) (supported : Supported depth wire attack)
    (hash : state_hash_advantage wire (jointProfile depth wire attack) δhash)
    (msis : BoundedSuccess (solutionWins wire) (jointProfile depth wire attack) δmsis) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A → ∃ (eb : ℕ → ℕ) (E : Run eb),
      (extractProfile depth wire attack).Admits eb E ∧
        advantage 32 (missingHistory wire depth) A E ≤ δhash + δmsis := by
  intro bits A adm
  obtain ⟨E,cost,joint,bound⟩ := reduction_from_supported depth wire attack capDepth supported bits A adm
  exact ⟨_,E,cost,bound.trans (add_le_add (hash _ _ joint) (msis _ _ joint))⟩

/-- At the existing finite-table profiles, witness recovery at arbitrary declared depth
needs only collisions whose first preimage carries the verified setup key. -/
theorem adaptive_history_any_depth (d : ℕ) (wire : Wire) (attack : MachineProfile) (δhash δmsis : ℚ)
    (hash : state_hash_advantage wire (TerminalReduction.jointProfile (min d 64) wire attack) δhash)
    (msis : BoundedSuccess (solutionWins wire) (TerminalReduction.jointProfile (min d 64) wire attack) δmsis) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A → ∃ (eb : ℕ → ℕ) (E : Run eb),
      (TerminalReduction.extractProfile (min d 64) wire attack).Admits eb E ∧
        advantage 32 (missingHistory wire d) A E ≤ δhash + δmsis := by
  rw [ClearVerifierDepth.missing_eq wire d]
  apply history_from_supported (min d 64) wire attack δhash δmsis (Nat.min_le_right ..) _ hash msis
  intro z a c _ within accepted
  apply ReachableTerminal.accepted a (List.ofFn z) _ c (within.trans (Nat.min_le_right ..)) accepted
  intro f _ _
  obtain ⟨b,h⟩ := FixedSetupKernel.exists_break a (List.ofFn z)
  exact ⟨.inr b,h⟩

theorem adaptive_history_from_keyed_primitives (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (enc : Encoding SpongePair) (attack hashProfile msisProfile : MachineProfile) (δhash δmsis : ℚ)
    (hashCost : ProjectedWithin (spongeOutput wire enc)
      (TerminalReduction.jointProfile (min depth 64) wire attack) hashProfile)
    (msisCost : ProjectedWithin (vectorOutput wire)
      (TerminalReduction.jointProfile (min depth 64) wire attack) msisProfile)
    (hash : BoundedSuccess (KeyedStateHash.domainCollision enc) hashProfile δhash)
    (msis : BoundedSuccess (keySolutionWins 17 (2 ^ 19) Params.v1.chainMSIS) msisProfile δmsis) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A → ∃ (eb : ℕ → ℕ) (E : Run eb),
      (TerminalReduction.extractProfile (min depth 64) wire attack).Admits eb E ∧
        advantage 32 (missingHistory wire depth) A E ≤ δhash + δmsis :=
  adaptive_history_any_depth depth wire attack δhash δmsis
    (of_domainCollision wire enc _ hashProfile δhash hashCost hash)
    (applicationMSIS_of_seededKey wire _ msisProfile δmsis msisCost msis)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyedStateHash
