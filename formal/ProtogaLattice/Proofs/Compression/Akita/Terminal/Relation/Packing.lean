import ProtogaLattice.Implementation.Compression.Akita.Terminal.Relation.Sources

/-!
# Recovering the scalar evaluation from Akita’s packed terminal source blocks

Akita Lemma 10.28 (ePrint 2026/1983). At d50f700 see
`akita-types/src/proof/batch.rs::prepare_opening_point`,
`akita-types/src/field_reduction.rs::{psi_embed,recover_ring_subfield_inner_product}`
and the EOR replay in `akita-verifier/src/fold/terminal.rs`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPacking

open AkitaTerminalCheck CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
abbrev half := Fin.ofNat Q 9223372036854775779

def lane (i : Fin 16) (t : Fin 4) : Fin 64 := ⟨i.val+16*t.val,by omega⟩
def slot (i : Fin 16) (high : Bool) : Fin 32 := ⟨i.val+16*high.toNat,by cases high <;> simp <;> omega⟩

theorem pack_quarter (v : Fin 32 → E) (i : Fin 16) (t : Fin 4) :
    (packPsi v).coeff (lane i t) =
      match t.val with
      | 0 => (v (slot i false)).re
      | 1 => (v (slot i false)).im + (v (slot i true)).im
      | 2 => (v (slot i true)).re
      | _ => -(v (slot i false)).im + (v (slot i true)).im := by
  rw [packPsi,RqC.coeff_ofFn]
  have m : (lane i t).val%16=i.val := by dsimp [lane]; omega
  have d : (lane i t).val/16=t.val := by dsimp [lane]; omega
  simp only [m,d,slot,Bool.toNat_false,Bool.toNat_true,Nat.mul_zero,Nat.add_zero,Nat.mul_one]
  fin_cases t <;> rfl

theorem twice_half : 2*toZ half = 1 := by decide +kernel

theorem unpack_pack (v : Fin 32 → E) (i : Fin 16) (high : Bool) :
    psiSlot (packPsi v) i high = v (slot i high) := by
  have h0 := pack_quarter v i 0
  have h1 := pack_quarter v i 1
  have h2 := pack_quarter v i 2
  have h3 := pack_quarter v i 3
  change (packPsi v).coeff (lane i 0) = (v (slot i false)).re at h0
  change (packPsi v).coeff (lane i 1) = (v (slot i false)).im + (v (slot i true)).im at h1
  change (packPsi v).coeff (lane i 2) = (v (slot i true)).re at h2
  change (packPsi v).coeff (lane i 3) = -(v (slot i false)).im + (v (slot i true)).im at h3
  cases high <;> apply Fq2.ext' <;> apply toZ_injective
  · exact congrArg toZ h0
  · change toZ (((packPsi v).coeff (lane i 1) - (packPsi v).coeff (lane i 3))*half) = _
    rw [h1,h3,toZ_mul,toZ_sub,toZ_add,toZ_add,toZ_neg]
    linear_combination toZ (v (slot i false)).im * twice_half
  · exact congrArg toZ h2
  · change toZ (((packPsi v).coeff (lane i 1) + (packPsi v).coeff (lane i 3))*half) = _
    rw [h1,h3,toZ_mul,toZ_add,toZ_add,toZ_add,toZ_neg]
    linear_combination toZ (v (slot i true)).im * twice_half

def rotated (x : Ring) (offset k : Fin 64) : ZMod Q :=
  if h : offset.val ≤ k.val then x.zcoeff ⟨k.val-offset.val,by omega⟩
  else -x.zcoeff ⟨k.val+64-offset.val,by omega⟩

theorem embed_coeff (a : E) (i : Fin 64) :
    (embedScalar a).zcoeff i =
      (if i=0 then toZ a.re else 0) + (if i=16 then toZ a.im else 0) -
        (if i=48 then toZ a.im else 0) := by
  rw [embedScalar,RqC.zcoeff_ofFn]
  have e0 : i.val = 0 ↔ i = (0 : Fin 64) := ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
  have e16 : i.val = 16 ↔ i = (16 : Fin 64) := ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
  have e48 : i.val = 48 ↔ i = (48 : Fin 64) := ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
  simp only [e0,e16,e48]
  split_ifs <;> simp_all [toZ_neg,toZ_zero]

theorem embed_mul_coeff (a : E) (x : Ring) (k : Fin 64) :
    (embedScalar a*x).zcoeff k = toZ a.re * rotated x 0 k + toZ a.im * rotated x 16 k -
      toZ a.im * rotated x 48 k := by
  rw [RqC.zcoeff_mul]
  simp_rw [mul_assoc,← Finset.mul_sum,sum_mul_negaSign]
  change ∑ j, (embedScalar a).zcoeff j * rotated x j k = _
  simp_rw [embed_coeff,sub_mul,add_mul,ite_mul,zero_mul,Finset.sum_sub_distrib,Finset.sum_add_distrib]
  simp only [Finset.sum_ite_eq',Finset.mem_univ,ite_true]

def quarterCoeff (x : Ring) (i : Fin 16) (v : Fin 4) := x.zcoeff (lane i v)

theorem rotate_lane (x : Ring) (i : Fin 16) (s t : Fin 4) :
    rotated x ⟨16*s.val,by omega⟩ (lane i t) =
    if s.val ≤ t.val then quarterCoeff x i ⟨t.val-s.val,by omega⟩
    else -quarterCoeff x i ⟨(t.val+4-s.val)%4,by omega⟩ := by
  by_cases h : s.val ≤ t.val
  · rw [ite_eq_left h,rotated,dite_eq_left (by dsimp [lane]; omega)]
    apply congrArg x.zcoeff
    apply Fin.ext
    dsimp [lane]
    omega
  · rw [ite_eq_right h,rotated,dite_eq_right (by dsimp [lane]; omega)]
    apply congrArg Neg.neg
    apply congrArg x.zcoeff
    apply Fin.ext
    dsimp [lane]
    omega

theorem embed_lane (a : E) (x : Ring) (i : Fin 16) (t : Fin 4) :
    quarterCoeff (embedScalar a*x) i t = toZ a.re*quarterCoeff x i t +
      toZ a.im * (match t.val with
      | 0 => quarterCoeff x i 1-quarterCoeff x i 3
      | 1 => quarterCoeff x i 0+quarterCoeff x i 2
      | 2 => quarterCoeff x i 1+quarterCoeff x i 3
      | _ => quarterCoeff x i 2-quarterCoeff x i 0) := by
  rw [quarterCoeff,embed_mul_coeff]
  have a0 := rotate_lane x i 0 t
  have a1 := rotate_lane x i 1 t
  have a3 := rotate_lane x i 3 t
  rw [show rotated x 0 (lane i t) = _ from a0,show rotated x 16 (lane i t) = _ from a1,
      show rotated x 48 (lane i t) = _ from a3]
  fin_cases t <;> norm_num <;> ring

theorem slot_re (x : Ring) (i : Fin 16) (h : Bool) :
    toZ (psiSlot x i h).re = if h then quarterCoeff x i 2 else quarterCoeff x i 0 := by
  cases h <;> rfl

theorem slot_im (x : Ring) (i : Fin 16) (h : Bool) :
    toZ (psiSlot x i h).im = (if h then quarterCoeff x i 1 + quarterCoeff x i 3
      else quarterCoeff x i 1 - quarterCoeff x i 3) * toZ half := by
  cases h
  · exact (toZ_mul _ _).trans (congrArg (· * toZ half) (toZ_sub _ _))
  · exact (toZ_mul _ _).trans (congrArg (· * toZ half) (toZ_add _ _))

theorem embed_action (a : E) (x : Ring) (i : Fin 16) (h : Bool) :
    psiSlot (embedScalar a * x) i h = a * psiSlot x i h := by
  have two : toZ (Fin.ofNat Q 2) = 2 := by decide +kernel
  have v2 : (2 : Fin 4).val = 2 := rfl
  have v3 : (3 : Fin 4).val = 3 := rfl
  rw [Fq2.mul_def]
  apply Fq2.ext' <;> apply toZ_injective
  · simp only [slot_re,toZ_add,toZ_mul,slot_im,two]
    cases h <;> simp only [Bool.false_eq_true,ite_false,ite_true,embed_lane, Fin.val_zero,v2]
    all_goals first
      | linear_combination -(toZ a.im * (quarterCoeff x i 1-quarterCoeff x i 3)) * twice_half
      | linear_combination -(toZ a.im * (quarterCoeff x i 1+quarterCoeff x i 3)) * twice_half
  · simp only [slot_im,toZ_add,toZ_mul,slot_re]
    cases h <;> simp only [Bool.false_eq_true,ite_false,ite_true,embed_lane, Fin.val_one,v3]
    all_goals first
      | linear_combination toZ a.im * quarterCoeff x i 0 * twice_half
      | linear_combination toZ a.im * quarterCoeff x i 2 * twice_half

theorem slot_add (x y : Ring) (i : Fin 16) (h : Bool) :
    psiSlot (x+y) i h = psiSlot x i h + psiSlot y i h := by
  apply Fq2.ext' <;> apply toZ_injective
  · change toZ (psiSlot (x+y) i h).re = toZ ((psiSlot x i h).re + (psiSlot y i h).re)
    simp only [toZ_add,slot_re,quarterCoeff,RqC.zcoeff_add,Pi.add_apply]
    cases h <;> rfl
  · change toZ (psiSlot (x+y) i h).im = toZ ((psiSlot x i h).im + (psiSlot y i h).im)
    simp only [toZ_add,slot_im,quarterCoeff,RqC.zcoeff_add,Pi.add_apply]
    cases h <;> simp only [Bool.false_eq_true,ite_false,ite_true] <;> ring

def slotHom (i : Fin 16) (h : Bool) : Ring →+ E :=
  AddMonoidHom.mk' (fun x => psiSlot x i h) (fun x y => slot_add x y i h)

theorem position_sum (a : Fin 256 → E) (z : Z) (i : Fin 16) (h : Bool) :
    psiSlot (∑ j, embedScalar (a j)*z j) i h = ∑ j, a j * psiSlot (z j) i h := by
  change slotHom i h _ = _
  rw [map_sum]
  exact Finset.sum_congr rfl fun j _ => embed_action (a j) (z j) i h

theorem weighted_sum (a : Fin 256 → E) (w : Fin 32 → E) (z : Z) :
    innerEval (∑ j, embedScalar (a j) * z j) (packPsi w) =
      ∑ j, a j * ∑ i : Fin 16, (psiSlot (z j) i false * w (slot i false) +
        psiSlot (z j) i true * w (slot i true)) := by
  unfold innerEval
  simp only [position_sum,unpack_pack,Finset.sum_mul,← Finset.sum_add_distrib]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

def evaluateBlock (point : List E) (z : Z) : E :=
  ∑ j, lagrange ((point.drop 5).take 8) j.val * ∑ i : Fin 16,
    (psiSlot (z j) i false * lagrange (point.take 5) (slot i false).val +
     psiSlot (z j) i true * lagrange (point.take 5) (slot i true).val)

theorem evaluate_prepared (rho : List E) (scale target : E) (state : AkitaOrdinaryChild.Cursor)
    (remaining : List UInt8) (p : Prepared) (ready : prepare rho scale target state remaining = some p)
    (blocks : Fin 5 → Z) :
    let point := rho ++ List.replicate (16-rho.length) 0
    AkitaTerminalSources.sourceTrace p blocks =
      scale * ∑ b, lagrange (point.drop 13) b.val * evaluateBlock point (blocks b) := by
  by_cases len : 5 ≤ rho.length ∧ rho.length ≤ 16
  · simp [prepare,guard,len] at ready
    subst p
    unfold AkitaTerminalSources.sourceTrace eTarget evaluateBlock
    let point := rho ++ List.replicate (16-rho.length) 0
    let a := fun j : Fin 256 => lagrange ((point.drop 5).take 8) j.val
    let w := fun j : Fin 32 => lagrange (point.take 5) j.val
    apply congrArg (scale * ·)
    apply Finset.sum_congr rfl
    intro b _
    exact congrArg (lagrange (point.drop 13) b.val * ·) (weighted_sum a w (blocks b))
  · simp [prepare,guard,len] at ready

open AkitaTerminalReplay CompressedPrefix

def blockEvaluation (point : List E) (blocks : Fin 5 → Z) : E :=
  ∑ b, lagrange (point.drop 13) b.val * evaluateBlock point (blocks b)

attribute [local irreducible] AkitaRingSwitch.workPasses AkitaSuccessor.alphaAt
  AkitaSumcheckWire.readRounds readFixed AkitaFoldResponseNonce.read prepare

structure ScalarReplay where
  parts : Fin 2 → E
  afterParts : Bytes
  nonce : Fin 256
  afterNonce : Bytes
  eta : E
  trace : AkitaSumcheckWire.Trace AkitaStageThree.wire

def ScalarReplay.work (r : ScalarReplay) (entry : Entrance) : Array UInt64 :=
  Keccak.keccakF ((((entry.cursor.element entry.opening).element (r.parts 0)).element (r.parts 1)).word
    r.nonce.val.toUInt64).state

def ScalarReplay.input (r : ScalarReplay) : E :=
  AkitaRecursiveExtension.mixed r.eta (r.parts 0) (r.parts 1)

def ScalarReplay.point (r : ScalarReplay) : List E := r.trace.rounds.map (·.challenge)

structure ScalarReplay.ReadFrom (r : ScalarReplay) (entry : Entrance) : Prop where
  partials : readFixed (element.vector 2) entry.remaining = some (r.parts,r.afterParts)
  nonce : AkitaFoldResponseNonce.read 256 r.afterParts = some (r.nonce,r.afterNonce)
  workPasses : AkitaRingSwitch.workPasses 1 (r.work entry) = true
  challenge : AkitaSuccessor.alphaAt (r.work entry) = some r.eta
  rounds : AkitaSumcheckWire.readRounds AkitaStageThree.wire 16 true
    (AkitaSumcheckWire.absorbElement (r.work entry) 0 r.input) r.afterNonce = some r.trace

theorem replay_evaluation (entry : Entrance) (p : Prepared) (ok : eor entry = some p) :
    ∃ x tail, ∃ (r : ScalarReplay), entry.predecessor.openingPoint = x :: tail ∧ tail.length = 16 ∧
      r.ReadFrom entry ∧ AkitaRecursiveExtension.interp x (r.parts 0) (r.parts 1) = entry.opening ∧
      r.point.length = 16 ∧ p.target = AkitaStageThree.finish
        (r.trace.rounds.map fun t => (t.body,t.challenge)) r.input ∧
      ∀ blocks, AkitaTerminalSources.sourceTrace p blocks =
          AkitaRecursiveExtension.factor tail r.eta r.point * blockEvaluation r.point blocks := by
  cases point : entry.predecessor.openingPoint with
  | nil => simp [eor,readExtension,point] at ok
  | cons x tail =>
    simp only [eor,readExtension,point,Option.bind_eq_bind,Option.bind_assoc,Option.bind_some,Extension.prepared,pure] at ok
    obtain ⟨_,shape,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨parts,raw⟩,hp,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,carry,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨nonce,rest⟩,hn,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,hw,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨eta,he,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨trace,hr,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨out,suffix⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,last,ok⟩ := Option.bind_eq_some_iff.mp ok
    have hs : entry.cursor.state.size = 25 ∧ entry.cursor.lane ≤ 17 ∧ tail.length = openingArity-1 :=
      by simpa [guard] using shape
    have hc : AkitaRecursiveExtension.interp x (parts 0) (parts 1) = entry.opening :=
      by by_contra bad; simp [guard,bad] at carry
    have endEq : out = AkitaStageThree.finish (trace.rounds.map fun r => (r.body,r.challenge))
        (AkitaRecursiveExtension.mixed eta (parts 0) (parts 1)) :=
      by by_contra bad; simp [guard,bad] at last
    have n : tail.length = 16 := hs.2.2
    have m := ((AkitaSumcheckWire.readRounds_iff ..).mp hr).1.trans n
    have readyTarget : p.target = out := by
      unfold prepare at ok
      simp [List.length_map,m,guard] at ok
      cases ok
      rfl
    let r : ScalarReplay := ⟨parts,raw,nonce,rest,eta,trace⟩
    have workOk : AkitaRingSwitch.workPasses 1 (r.work entry) = true := by
      change guard (AkitaRingSwitch.workPasses 1 (r.work entry) = true) = some _ at hw
      by_contra bad
      simp [guard,bad] at hw
    refine ⟨x,tail,r,rfl,n,⟨hp,hn,workOk,he,n ▸ hr⟩,hc,?_,readyTarget.trans endEq,?_⟩
    · exact (List.length_map ..).trans m
    · intro blocks
      simpa only [r,ScalarReplay.point,List.length_map,m,Nat.sub_self,List.replicate_zero,List.append_nil,blockEvaluation]
        using evaluate_prepared _ _ _ _ _ p ok blocks

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPacking
