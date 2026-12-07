import ProtogaLattice.Proofs.Compression.Akita.Transcript.AbsorbedWords
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Files.Columns

/-!
# The position, E prefix and digest absorbed before the terminal permutation input
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalAbsorption

open AkitaAbsorbedWords AkitaOrdinaryChild AkitaTerminalFileColumns AkitaTerminalReplay AkitaTerminalSuffixOracle
  AkitaTerminalCheck AkitaSumcheckWire CompressedArgument AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit

abbrev F := ZMod Params.v1Modulus

def scalar (v : F) := v.val.toUInt64

def components (xs : List E) := xs.flatMap fun v => [scalar v.re,scalar v.im]

def lanes (digest : Bytes) := (List.range 4).map fun j => (wordValue ((digest.drop (8*j)).take 8)).toUInt64

def point (rho : List E) := rho.take 5 ++ [0] ++ rho.drop 5

def message (rho : List E) (h : Header) := components (point rho) ++ (List.ofFn h.e).map scalar ++ lanes h.digest ++
  [h.nonces.1.val.toUInt64,h.nonces.2.val.toUInt64]

theorem scalar_injective : Function.Injective scalar := by
  intro a b eqn
  apply ZMod.val_injective
  have small (v : F) : v.val < 2^64 := lt_of_lt_of_le v.val_lt (by decide : Params.v1Modulus ≤ 2^64)
  simpa only [scalar,UInt64.toNat_ofNat',Nat.mod_eq_of_lt (small a),Nat.mod_eq_of_lt (small b)] using congrArg UInt64.toNat eqn

theorem components_length (xs : List E) : (components xs).length=2*xs.length := by
  induction xs with
  | nil => rfl
  | cons v xs ih => simp [components] at ih ⊢; omega

theorem components_injective : Function.Injective components := by
  intro a
  induction a with
  | nil => intro b eqn; cases b <;> simp_all [components]
  | cons x xs ih =>
    intro b eqn
    cases b with
    | nil => contradiction
    | cons y ys =>
      obtain ⟨re,im,tail⟩ := List.cons.inj eqn |>.imp_right List.cons.inj
      have same : x=y := by cases x; cases y; exact congrArg₂ Fq2.mk (scalar_injective re) (scalar_injective im)
      exact congrArg₂ List.cons same (ih tail)

theorem point_length (rho : List E) : (point rho).length=rho.length+1 := by simp [point]; omega

theorem point_injective {xs ys : List E} (len : xs.length=ys.length) (eqn : point xs = point ys) : xs=ys := by
  obtain ⟨front,tail⟩ := List.append_inj (show xs.take 5 ++ 0::xs.drop 5 = ys.take 5 ++ 0::ys.drop 5 by simpa [point,List.append_assoc] using eqn)
    (by simp [len])
  simpa only [List.take_append_drop] using congrArg₂ (· ++ ·) front (List.cons.inj tail).2

theorem chunk_eq {a b : Bytes} (len : a.length=b.length) (small : a.length ≤ 8)
    (same : (wordValue a).toUInt64 = (wordValue b).toUInt64) : a=b := by
  have fit (xs : Bytes) (bound : xs.length ≤ 8) : wordValue xs < 2^64 :=
    (wordValue_lt xs).trans_le ((Nat.pow_le_pow_right (by decide) bound).trans_eq (by decide : 256^8=2^64))
  have val := congrArg UInt64.toNat same
  simp only [UInt64.toNat_ofNat',Nat.mod_eq_of_lt (fit a small),Nat.mod_eq_of_lt (fit b (len ▸ small))] at val
  rw [← wordBytes_wordValue a,← wordBytes_wordValue b,len,val]

theorem lanes_injective (a b : Bytes) (ha : a.length=32) (hb : b.length=32) (eqn : lanes a=lanes b) : a=b := by
  apply List.ext_getElem (ha.trans hb.symm)
  intro i hi hj
  let j := i/8
  have jlt : j<4 := by dsimp [j]; omega
  have d := congrArg (fun l : List UInt64 => l[j]!) eqn
  have sizea : (lanes a).length=4 := by simp [lanes]
  have sizeb : (lanes b).length=4 := by simp [lanes]
  rw [getElem!_pos (lanes a) j (sizea ▸ jlt),getElem!_pos (lanes b) j (sizeb ▸ jlt)] at d
  simp only [lanes,List.getElem_map,List.getElem_range] at d
  have h := chunk_eq (a := (a.drop (8*j)).take 8) (b := (b.drop (8*j)).take 8) (by simp [ha,hb]) (by simp) d
  have fit : i%8 < ((a.drop (8*j)).take 8).length := by simp [ha]; dsimp [j]; omega
  have e := List.getElem_of_eq h fit
  simpa [List.getElem_take,List.getElem_drop,show 8*j+i%8=i by dsimp [j]; omega] using e

theorem message_parts (rho sig : List E) (h g : Header) (len : rho.length=sig.length)
    (ha : h.digest.length=32) (hb : g.digest.length=32) (eqn : message rho h = message sig g) :
    rho=sig ∧ h.e=g.e ∧ h.digest=g.digest := by
  have elen : ((List.ofFn h.e).map scalar).length = ((List.ofFn g.e).map scalar).length := by simp only [List.length_map,List.length_ofFn]
  have rlen : (components (point rho)).length = (components (point sig)).length := by rw [components_length,components_length,point_length,point_length,len]
  simp only [message,List.append_assoc] at eqn
  obtain ⟨points,rest⟩ := List.append_inj eqn rlen
  obtain ⟨coeffs,rest⟩ := List.append_inj rest elen
  obtain ⟨tags,_⟩ := List.append_inj rest (by simp [lanes])
  refine ⟨point_injective len (components_injective points),?_,lanes_injective _ _ ha hb tags⟩
  exact List.ofFn_injective (List.map_injective_iff.mpr scalar_injective coeffs)

theorem output_size (s : Array UInt64) : (Keccak.keccakF s).size=25 := by
  have advance (a : Array UInt64) (r : UInt64) : (Keccak.keccakRound a r).size=25 := by
    simp only [Keccak.keccakRound,Keccak.iota,Array.size_modify,Keccak.chi,Keccak.lanes,Array.size_map,Array.size_range]
  have rest (rs : List UInt64) (a : Array UInt64) (ok : a.size=25) : (rs.foldl Keccak.keccakRound a).size=25 := by
    induction rs generalizing a with
    | nil => exact ok
    | cons r rs ih => exact ih _ (advance _ _)
  rw [Keccak.keccakF,← Array.foldl_toList]
  have nonempty : Keccak.roundConstants.toList ≠ [] := by decide
  cases eqn : Keccak.roundConstants.toList with
  | nil => exact (nonempty eqn).elim
  | cons r rs => exact rest rs _ (advance s r)

theorem rounds_size (f : Format) (n : ℕ) (first : Bool) (s : Array UInt64) (raw : Bytes) (t : AkitaSumcheckWire.Trace f)
    (start : s.size=25) (ok : readRounds f n first s raw = some t) : t.state.size=25 := by
  induction n generalizing first s raw t with
  | zero => cases Option.some.inj ok; exact start
  | succ n ih =>
    obtain ⟨r,read,next⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨tail,rec,done⟩ := Option.bind_eq_some_iff.mp next
    cases Option.some.inj done
    have eqn := ((readRound_iff ..).mp read).2.2.1
    have size : r.state.size=25 := by rw [← eqn]; exact output_size _
    exact ih false r.state r.remaining tail size rec

def position (rho : List E) (j : Fin 256) := embedScalar (lagrange ((rho.drop 5).take 8) j.val)

structure ScalarData where
  recv : Cursor
  rho : List E

def Layout (d : ScalarData) (p : Prepared) : Prop :=
  Shape d.recv ∧ d.recv.lane=2 ∧ d.rho.length=16 ∧ p.position=position d.rho ∧
    p.state=(components (point d.rho)).foldl Cursor.word d.recv

theorem extension_shape (entry : Entrance) (ext : Extension) (ok : readExtension entry=some ext) :
    Shape ext.recv ∧ ext.recv.lane=2 ∧ ext.rho.length=16 := by
  cases splitPoint : entry.predecessor.openingPoint with
  | nil => simp [readExtension,splitPoint] at ok
  | cons x tail =>
    simp only [readExtension,splitPoint] at ok
    obtain ⟨_,shape,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨parts,raw⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨nonce,rest⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨eta,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨trace,rounds,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨out,suffix⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,_,done⟩ := Option.bind_eq_some_iff.mp ok
    have n : tail.length=16 := (guarded shape).2.2
    have startSize (s : Array UInt64) (v : E) : (absorbElement (Keccak.keccakF s) 0 v).size=25 := by
      simp [absorbElement,Array.set!,output_size]
    have size := rounds_size _ _ _ _ _ _ (startSize _ _) rounds
    cases Option.some.inj done
    exact ⟨⟨by simpa [absorbElement,Array.set!] using size,by change 2≤17; decide⟩,rfl,
      (List.length_map ..).trans (((readRounds_iff ..).mp rounds).1.trans n)⟩

theorem scalar_layout (entry : Entrance) (ext : Extension) (read : readExtension entry=some ext)
    (p : Prepared) (ok : ext.prepared=some p) : Layout ⟨ext.recv,ext.rho⟩ p := by
  obtain ⟨shape,lane,len⟩ := extension_shape _ _ read
  obtain ⟨_,_,done⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj done
  refine ⟨shape,lane,len,?_,?_⟩
  · simp only [len,Nat.sub_self,List.replicate_zero,List.append_nil]; rfl
  · simp only [components,List.foldl_flatMap,List.foldl_cons,List.foldl_nil,scalar]; rfl

def coefficients (e : Fin eFieldElems → F) (i : Fin 4) : AkitaTerminalCheck.Ring :=
  RqC.ofFn fun j : Fin 64 => e ⟨i.val*64+j.val,by change i.val*64+j.val<256; have := i.isLt; have := j.isLt; omega⟩

theorem header_layout (row : ℕ × ℕ) (p : Prepared) (h : Header) (ok : head row p = some h) :
    h.digest.length=32 ∧ h.start=(lanes h.digest).foldl Cursor.word (((List.ofFn h.e).map scalar).foldl Cursor.word p.state) := by
  unfold head at ok
  obtain ⟨⟨e,raw⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,size,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_,_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_,_⟩,_,done⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj done
  exact ⟨guarded size,by simp only [lanes,List.foldl_map,scalar]; rfl⟩

theorem complete_header (pre : Predecessor) (p : Prepared) (h : Header) (budget : ℕ) (coins : Option AkitaTerminalNonceSupport.Challenges)
    (r : Response) (ok : complete pre p h budget coins = some r) :
    r.ePrefix=coefficients h.e ∧ r.eDigest=h.digest := by
  obtain ⟨c,_,next⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨s,built,done⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨_,_,done⟩ := Option.bind_eq_some_iff.mp done
  obtain ⟨_,_,done⟩ := Option.bind_eq_some_iff.mp done
  obtain ⟨_,_,done⟩ := Option.bind_eq_some_iff.mp done
  obtain ⟨_,_,done⟩ := Option.bind_eq_some_iff.mp done
  cases Option.some.inj done
  obtain ⟨⟨_,_⟩,_,done⟩ := Option.bind_eq_some_iff.mp built
  cases Option.some.inj done
  exact ⟨rfl,rfl⟩

structure Record where
  data : ScalarData
  header : Header
  prepared : Prepared

def Record.words (u : Record) := message u.data.rho u.header
def Record.trace (u : Record) := absorb u.data.recv u.words

open AkitaTerminalFileFork AkitaTerminalCheckpointSearch RoK

structure Checked (u : Record) (b : Boundary) (a : OracleRun Bytes) (world : World) (x : State) (r : Response) : Prop where
  parsed : preflight {b.entry with remaining := a.run (PermQuery.answer world)} b.runs b.offset = some (u.prepared,u.header)
  extensionRead : ∃ ext, readExtension {b.entry with remaining := a.run (PermQuery.answer world)} = some ext ∧
    ext.recv = u.data.recv ∧ ext.rho = u.data.rho ∧ ext.prepared=some u.prepared
  layout : Layout u.data u.prepared
  digestSize : u.header.digest.length=32
  cursor : stateBytes (u.words.foldl Cursor.word u.data.recv).state = x
  ePrefix : r.ePrefix = coefficients u.header.e
  digest : r.eDigest = u.header.digest
  checked : ∃ A zs, loadMatrix b.budget = some A ∧ payload r.zPayload = some zs ∧ equations b.entry.predecessor u.prepared A r zs

theorem checked_size (u : Record) (b : Boundary) (a : OracleRun Bytes) (p : World) (x : State) (r : Response)
    (ok : Checked u b a p x r) : u.words.length=296 ∧ u.trace.inputs.length=17 ∧ u.trace.cursor.lane=9 := by
  have width : u.words.length=296 := by
    simp only [Record.words,message,List.length_append,components_length,point_length,ok.layout.2.2.1,
      List.length_map,List.length_ofFn,lanes,List.length_range,List.length_cons,List.length_nil,eFieldElems]
  have sum : 17*u.trace.inputs.length+u.trace.cursor.lane=298 := by
    simpa only [Record.trace,absorb,consumed,List.length_nil,Nat.mul_zero,Nat.zero_add,
      ok.layout.2.1,width] using consumed_fold (⟨u.data.recv,[]⟩ : AkitaAbsorbedWords.Trace) u.words
  have bound : u.trace.cursor.lane≤17 := (aligned_trace _ _ u.words u.words ok.layout.1 ok.layout.1 rfl rfl).1.2
  exact ⟨width,by omega,by omega⟩

theorem submitted_record (b : Boundary) (a : OracleRun Bytes) (world : World) (x : State) (r : Response)
    (ok : (submit b a).run (PermQuery.answer world) = some (x,r)) : ∃ u, Checked u b a world x r := by
  let entry := {b.entry with remaining := a.run (PermQuery.answer world)}
  rw [submit,OracleComp.run_bind] at ok
  change (oracleVerify entry b.runs b.offset b.budget).run _ = _ at ok
  cases parsed : preflight entry b.runs b.offset with
  | none => simp only [oracleVerify,parsed,OracleComp.run,reduceCtorEq] at ok
  | some pair =>
    obtain ⟨p,h⟩ := pair
    rw [receipt_law _ _ _ _ _ _ _ parsed] at ok
    obtain ⟨s,done,eqn⟩ := Option.map_eq_some_iff.mp ok
    cases eqn
    have original := parsed
    obtain ⟨pp,ready,next⟩ := Option.bind_eq_some_iff.mp parsed
    obtain ⟨hh,headOk,selves⟩ := Option.bind_eq_some_iff.mp next
    cases Option.some.inj selves
    obtain ⟨_,_,ready⟩ := Option.bind_eq_some_iff.mp ready
    obtain ⟨_,_,eorOk⟩ := Option.bind_eq_some_iff.mp ready
    obtain ⟨ext,receipt,prepared⟩ := Option.bind_eq_some_iff.mp eorOk
    let d : ScalarData := ⟨ext.recv,ext.rho⟩
    have layout := scalar_layout _ _ receipt _ prepared
    obtain ⟨digestLen,headerState⟩ := header_layout _ _ _ headOk
    have fields := complete_header _ _ _ _ _ _ done
    obtain ⟨c,_,built⟩ := Option.bind_eq_some_iff.mp done
    obtain ⟨reader,_,checked⟩ := Option.bind_eq_some_iff.mp built
    refine ⟨⟨d,h,p⟩,original,⟨ext,receipt,rfl,rfl,prepared⟩,layout,digestLen,?_,fields.1,fields.2,direct_ok _ _ _ _ _ checked⟩
    simp only [Record.words,message,List.foldl_append,List.foldl_cons,List.foldl_nil,input,headerState,layout.2.2.2.2,d]

theorem same_input_data (b : Boundary) (a : OracleRun Bytes) (p q : World) (x : State) (r s : Response)
    (u v : Record) (left : Checked u b a p x r) (right : Checked v b a q x s) :
    Collides u.trace v.trace ∨ (u.prepared.position=v.prepared.position ∧ r.ePrefix=s.ePrefix ∧ r.eDigest=s.eDigest) := by
  have len : u.data.rho.length=v.data.rho.length := left.layout.2.2.1.trans right.layout.2.2.1.symm
  have width : u.words.length=v.words.length := by
    simp only [Record.words,message,List.length_append,components_length,point_length,len,List.length_map,List.length_ofFn,lanes,List.length_range,List.length_cons,List.length_nil]
  rcases same_transcript u.data.recv v.data.recv u.words v.words left.layout.1 right.layout.1
    (left.layout.2.1.trans right.layout.2.1.symm) width (left.cursor.trans right.cursor.symm) with bad | same
  · exact Or.inl bad
  · obtain ⟨rho,coeff,tag⟩ := message_parts _ _ _ _ len left.digestSize right.digestSize same
    exact Or.inr ⟨left.layout.2.2.2.1.trans ((congrArg position rho).trans right.layout.2.2.2.1.symm),
      left.ePrefix.trans ((congrArg coefficients coeff).trans right.ePrefix.symm),left.digest.trans (tag.trans right.digest.symm)⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalAbsorption
