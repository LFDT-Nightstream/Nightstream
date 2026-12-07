import ProtogaLattice.Spec.Security.StateHash.KeyedStateHash
import ProtogaLattice.Spec.Security.ModuleSIS.FramedMSIS
import ProtogaLattice.Proofs.Security.Evidence.TerminalProfileLimit

/-! # Physical projection of framed DR-018 collision reports

DR-008 and DR-018. The reporter copies the canonical pair of field records. The primitive
experiment decodes those records, derives the tagged messages, and checks their collision. -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedStateHash

open Protocols.IVC Circuit FoldProjectionMachine StageProjection
attribute [local instance] fact_nonSquare_v1

def words (d : Data) : List (Fin Params.v1Modulus) :=
  List.ofFn d.1 ++ [d.2.1] ++ List.ofFn d.2.2.1 ++ List.ofFn d.2.2.2.1 ++ laneAccDigest 2 Params.v1.words d.2.2.2.2

def messages (d : Data × Data) : SpongePair :=
  if words d.1 = words d.2 then
    ⟨.accumulator,laneAccElems 2 d.1.2.2.2.2,laneAccElems 2 d.2.2.2.2.2⟩
  else ⟨.state,words d.1,words d.2⟩

theorem words_parts (a : Application) (seed : List UInt8) (x : HashInput (a.lane seed).types) :
    words (parts x).2 = (a.lane seed).stateElems x := by
  unfold words parts LaneIVC.stateElems
  rw [laneXof_digest (a.lane seed) rfl]
  rfl

theorem messages_pack (a : Application) (seed : List UInt8) (x y : HashInput (a.lane seed).types) :
    messages (pack (seed := seed) ⟨a,x,y⟩).2 = spongePair (a.lane seed) x y := by
  simp only [pack,messages,words_parts,spongePair]
  rfl

def structuredCollision (_ : List UInt8) (out : List Bool) : Prop :=
  ∃ d, ((readOctets out).bind payload.decode) = some d ∧ (messages d).AtDomainWidth ∧ (messages d).Wins

theorem projected_payload (header : Encoding Header) (seed : List UInt8) (out : List Bool) (e : Evidence seed)
    (success : decode seed header out = some e) :
    (readOctets (project out)).bind payload.decode = some (pack e).2 := by
  rw [← (canonical seed header out e).mp success,encode,project_frame,readOctets_seedBits,Option.bind_some]
  exact (payload.canonical _ _).mpr rfl

theorem messages_win (a : Application) (seed : List UInt8) (x y : HashInput (a.lane seed).types)
    (hx : x.iteration < Params.v1Modulus) (hy : y.iteration < Params.v1Modulus) (ne : x ≠ y)
    (hash : (a.lane seed).scheme.hash x = (a.lane seed).scheme.hash y) :
    let p := messages (pack (seed := seed) ⟨a,x,y⟩).2
    p.AtDomainWidth ∧ p.Wins := by
  dsimp only
  rw [messages_pack]
  exact ⟨spongePair_width seed a x y,spongePair_wins (a.lane seed) rfl rfl rfl rfl x y hx hy ne hash⟩

theorem projected_pair (base : Wire) (header : Encoding Header) (seed : List UInt8) (out : List Bool)
    (success : collisionWins (wire base header) seed out) :
    structuredCollision seed (project out) := by
  obtain ⟨a,x,y,read,hx,hy,ne,hash⟩ := success
  exact ⟨_,projected_payload header seed out ⟨a,x,y⟩ read,messages_win a seed x y hx hy ne hash⟩

theorem physical_reduction (base : Wire) (header : Encoding Header) (attack : MachineProfile) (δ : ℚ)
    (hard : BoundedSuccess structuredCollision (profileWithTape attack attack.tape) δ) :
    BoundedSuccess (collisionWins (wire base header)) attack δ := by
  intro bits A admitted
  have loss := projectedChance 32 A (fun _ => project) _ _ (projected_pair base header)
  exact loss.trans (hard bits _ (admits_with_tape admitted admitted.1))

def keyedStructuredCollision (seed : List UInt8) (out : List Bool) : Prop :=
  ∃ d, ((readOctets out).bind payload.decode) = some d ∧
    (∃ a : Application, d.1.1 = (a.scheme seed).key) ∧ (messages d).AtDomainWidth ∧ (messages d).Wins

theorem projected_keyed_pair (base : Wire) (header : Encoding Header) (seed : List UInt8) (out : List Bool)
    (success : KeyedStateHash.wins (wire base header) seed out) :
    keyedStructuredCollision seed (project out) := by
  obtain ⟨a,x,y,read,key,hx,hy,ne,hash⟩ := success
  exact ⟨_,projected_payload header seed out ⟨a,x,y⟩ read,⟨a,key⟩,messages_win a seed x y hx hy ne hash⟩

theorem keyed_physical_reduction (base : Wire) (header : Encoding Header) (attack : MachineProfile) (δ : ℚ)
    (hard : BoundedSuccess keyedStructuredCollision (profileWithTape attack attack.tape) δ) :
    KeyedStateHash.state_hash_advantage (wire base header) attack δ := by
  intro bits A admitted
  have loss := projectedChance 32 A (fun _ => project) _ _ (projected_keyed_pair base header)
  exact loss.trans (hard bits _ (admits_with_tape admitted admitted.1))

theorem payload_width {out : List Bool} {d : Data × Data}
    (read : ((readOctets out).bind payload.decode) = some d) : out.length = 254848 := by
  obtain ⟨bytes,h,raw⟩ := Option.bind_eq_some_iff.mp read
  rw [← seedBits_readOctets h,← (payload.canonical bytes d).mp raw,seedBits_length,payload_size]

theorem physical_output_bound (p : MachineProfile) :
    BoundedSuccess structuredCollision p ((meanOutputBudget p 256 : ℚ)/254848) := by
  apply evidence_of_output_length _ _ (by decide)
  rintro seed out ⟨d,read,_,_⟩
  exact (payload_width read).ge

theorem fixed_payload (a : Application) :
    ∃ raw : List Bool, raw.length = 254848 ∧ ∀ seed, structuredCollision seed raw := by
  obtain ⟨v,w,diff,same⟩ := family_collision a
  let x := family [] a v
  let y := family [] a w
  let e : Evidence [] := ⟨a,x,y⟩
  let d := (pack e).2
  refine ⟨seedBits (payload.encode d),?_,fun _ => ⟨d,?_,?_,?_⟩⟩
  · rw [seedBits_length,payload_size]
  · rw [readOctets_seedBits,Option.bind_some]
    exact (payload.canonical _ _).mpr rfl
  · exact (messages_pack a [] x y) ▸ spongePair_width [] a x y
  · rw [show messages d = spongePair (a.lane []) x y from messages_pack ..]
    exact spongePair_wins (a.lane []) rfl rfl rfl rfl x y (show 0 < Params.v1Modulus by decide) (show 0 < Params.v1Modulus by decide)
      (fun eqn => diff (family_injective [] a eqn)) (same [])

theorem structured_floor (a : Application) (p : MachineProfile) (δ : ℚ)
    (room : 254862 ≤ p.control) (time : ∀ n, n+2 ≤ p.time.eval n) (bound : BoundedSuccess structuredCollision p δ) :
    1 ≤ δ := by
  obtain ⟨raw,len,wins⟩ := fixed_payload a
  exact (chance_of_constant_win wins).symm.le.trans
    (bound _ _ (ConstantOutput.admitted_within raw p (by omega) time))

theorem projected_constant_budget (depth : Nat) (wire : Wire) (attack : MachineProfile) :
    let p := TerminalReduction.jointProfile depth wire attack
    let q := profileWithTape p p.tape
    254862 ≤ q.control ∧ ∀ n, n+2 ≤ q.time.eval n := by
  constructor
  · have room := TerminalReduction.joint_control depth wire attack
    change 254862 ≤ 2*(TerminalReduction.jointProfile depth wire attack).control+6
    omega
  · intro n
    simp only [profileWithTape,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat]
    omega

theorem projected_joint_floor (depth : Nat) (wire : Wire) (attack : MachineProfile) (a : Application) (δ : ℚ)
    (bound : let p := TerminalReduction.jointProfile depth wire attack
      BoundedSuccess structuredCollision (profileWithTape p p.tape) δ) : 1 ≤ δ := by
  obtain ⟨room,time⟩ := projected_constant_budget depth wire attack
  exact structured_floor a _ δ room time bound

def evidenceWire (base : Wire) (app : Encoding Application) (header : Encoding Header) : Wire :=
  wire (FramedMSIS.wire base app) header

theorem framed_history (depth : Nat) (base : Wire) (app : Encoding Application) (header : Encoding Header)
    (attack extract hashReport sisReport : MachineProfile) (ε δhash δsis : ℚ)
    (reduce : EvidenceReduction depth (evidenceWire base app header) attack extract hashReport sisReport ε)
    (hash : BoundedSuccess structuredCollision (profileWithTape hashReport hashReport.tape) δhash)
    (sis : BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) (profileWithTape sisReport sisReport.tape) δsis) :
    ∀ (bits : Nat → Nat) (A : Run bits), attack.Admits bits A →
      ∃ (outBits : Nat → Nat) (E : Run outBits), extract.Admits outBits E ∧
        advantage 32 (missingHistory (evidenceWire base app header) depth) A E ≤ depth * ε + δhash + δsis :=
  history_of_reduction depth _ attack extract hashReport sisReport ε δhash δsis reduce
    (physical_reduction (FramedMSIS.wire base app) header hashReport δhash hash)
    (FramedMSIS.bounded base app sisReport δsis sis)

theorem keyed_framed_history (depth : Nat) (base : Wire) (app : Encoding Application) (header : Encoding Header)
    (attack : MachineProfile) (δhash δsis : ℚ) :
    let wire := evidenceWire base app header
    let reporter := TerminalReduction.jointProfile (min depth 64) wire attack
    let primitive := profileWithTape reporter reporter.tape
    BoundedSuccess keyedStructuredCollision primitive δhash →
    BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) primitive δsis →
    ∀ (bits : Nat → Nat) (A : Run bits), attack.Admits bits A →
      ∃ (outBits : Nat → Nat) (E : Run outBits),
        (TerminalReduction.extractProfile (min depth 64) wire attack).Admits outBits E ∧
        advantage 32 (missingHistory wire depth) A E ≤ δhash + δsis := by
  intro wire reporter primitive hash sis
  exact KeyedStateHash.adaptive_history_any_depth depth wire attack δhash δsis
    (keyed_physical_reduction (FramedMSIS.wire base app) header reporter δhash hash)
    (FramedMSIS.bounded base app reporter δsis sis)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedStateHash
