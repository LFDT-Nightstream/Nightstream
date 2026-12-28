import tests.Whiteout.CoinExact

/-! # CDF_620 proposal law for a payload coordinate -/

namespace Whiteout.CoinProposal
open Whiteout.Privacy
attribute [local instance] Game.finite
noncomputable section

run_cmd do
  for m in [`CoinCdt,`CoinExact] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

-- akita-zk-prover/src/gaussian/cdt_tables.rs:1175–1276 at 5658dae258a29b1d407a54559b15ae7ae068dc04
private def survival : List ℕ := [
  5518131229442320515982489767057054082730638853596964993785,
  4768968941053551737454464098911296191128874156677645962829,
  4048477323455730843608447561550555763846450898653654713969,
  3373352659723633913078560692911462480123020586400328202412,
  2756983313254014080675230385342467802407370119469354856655,
  2208706213536807892364517615728676966351643843066638376825,
  1733522882002710406026353698444055374792823892867010296653,
  1332264325968300863731482347972923297570328118193657000531,
  1002130951956384782939943014404572961838354793924296375647,
  737490291599077187850025288092813507113545760871114635628,
  530797310402947718725034911519135631302409867212456380694,
  373508834736912920932006191952393485815245558598677513480,
  256889624909360077462070176810018933090517144665932811264,
  172644398468043837737385165366807340204787109717011598367,
  113348790535529368281883554789667890614090923620354532138,
  72685570479685074945241203593017383892303362728825585844,
  45515984279480623361400844627620422843205090233046371063,
  27828490588903642023023158331402587319321283308513644655,
  16609556709499493474408800384666099564302404996203715647,
  9676274218434329816273125493404631862584468176727469151,
  5501545886841286400279523248486144136188225110671510380,
  3052372342847997059269421374624146597712929714383325104,
  1652421080697680783114638591246535140344439548870270920,
  872755629707590013929281717480800831135368592241112321,
  449692010831440235437748213875398874961094150828445146,
  226023376159382905399001045609698130612861126433139097,
  110809043143463302025198245909060255801056230917757585,
  52984800949321903861723377952272855393772500335829299,
  24708968053948252433437111478814463917943535524076569,
  11237253273181147101311002311659175793634994409075364,
  4983620582873532202448828183957510215206765090135172,
  2155200739381828265972303119567853216770114258278992,
  908800859774420048204317004736211785997105917002296,
  373654053565050833890391443570686469578173591319632,
  149786839868363219914538924617040755773551607923828,
  58541631629927168788751194828834647461921104306195,
  22306348762033071523356907782642475186199462819356,
  8286114771416037513903864109841244881303505126474,
  3000677969327037885639832973451670102309655842569,
  1059307033957699861477174481012587859048078764334,
  364541638591777574847468458077618561504112743241,
  122288255116395876384527225099358966185962419522,
  39987552987331801230749154367434046305637414620,
  12745536853615653011784964173858017162966879434,
  3959824750058783689987466107510370511981814103,
  1199140696968669848413565752970488724667928160,
  353942694692396131329392737878428057584203553,
  101825634866243172009477510709542619643970570,
  28551951704081487224266001823397083601201388,
  7803015883852904156957413372014897514683630,
  2078409256156963091761572456610412849348555,
  539555009613156246761801178661007529246492,
  136512047256363770071752821937231784167239,
  33661356286533793761668696677918142586757,
  8089332378270707880900821148061898316840,
  1894564945716309223170710110257792307837,
  432431781983086019126980587164867525194,
  96190629419868605719255376565158540464,
  20852155255519433633724132563377735883,
  4405227254019717569635965071299960994,
  906945548263919720266474506560285954,
  181964283986644507536257623458094581,
  35577859191716248933720370663720961,
  6778896739400831926894096469722682,
  1258695685201115883718841761446371,
  227751944046045808206174271422819,
  40158760492757689986687904874068,
  6900375405316693342455510545690,
  1155411849109051398190956689031,
  188525530287866260676317352116,
  29975777644045152976505036729,
  4644462433138782032365940349,
  701234097203688859915289203,
  103169452318074583058446518,
  14791008623543575117939848,
  2066336923316912267871015,
  281293277139302104774716,
  37313904963827300849973,
  4823180444475857137210,
  607499846900684219926,
  74560213714841363947,
  8916921377076520549,
  1039125784761118382,
  117995465791226612,
  13055851546521707,
  1407623459305832,
  147879497494727,
  15137997393446,
  1509964480904,
  146757997819,
  13898646247,
  1282560537,
  115323258,
  10103890,
  862566,
  71751,
  5816,
  459,
  35,
  3]

private def cuts := survival.map (2^192 - ·)
private def rootSeed : ℕ :=
  7067386856410936292960506091244695129549163636882049450064746594853361510
private def loRoot := squareLoop rootSeed 0 16
private def hiRoot := squareLoop (rootSeed+3) 1 16
private def product (g x y : ℕ) := x * y / scale + g
private def state (a g n : ℕ) : ℕ × ℕ × ℕ :=
  Nat.rec (motive := fun _ => ℕ × ℕ × ℕ) (scale,a,0)
    (fun _ s => (product g s.1 s.2.1, product g (product g s.2.1 a) a, s.2.2 + s.1)) n
private def lower (i : ℕ) := (state loRoot 0 i).2.2
private def upper (i : ℕ) := (state hiRoot 1 i).2.2
private def top := upper 112 + 2 * (state hiRoot 1 112).1
private def cut (i : ℕ) := cuts[i]?.getD 0
private def valid (i : ℕ) : Prop :=
  0 < cut i ∧
  2 * cut i * top ≤ 2^193 * lower (i+1) + top ∧
    2^193 * upper (i+1) ≤ 2 * cut i * lower 112 + lower 112
private instance validD (i : ℕ) : Decidable (valid i) := by unfold valid; infer_instance

private theorem valid_all : ∀ i ∈ List.range 100, valid i := by decide +kernel
private theorem sorted : cuts.Pairwise (· ≤ ·) := by decide +kernel
private theorem tail_cert : 2^194 * (state hiRoot 1 101).1 ≤ lower 112 := by decide +kernel

private def encloses (a b : ℕ) (x : ℝ) := (a : ℝ) / scale ≤ x ∧ x ≤ (b : ℝ) / scale

private theorem sp : (0 : ℝ) < scale := Nat.cast_pos.mpr (by decide)

private theorem root : encloses loRoot hiRoot (Real.exp (-25/1922)) := by
  have first : encloses rootSeed (rootSeed+3) (Real.exp (-25/(1922*65536))) := by
    have h := Real.exp_bound (x := -25/(1922*65536)) (by norm_num) (n := 14) (by decide)
    rw [abs_le] at h
    norm_num [encloses,rootSeed,scale,Finset.sum_range_succ,Nat.factorial] at h ⊢
    constructor <;> linarith
  have h := square_interval _ _ _ 16 first.1 first.2
  rw [← Real.exp_nat_mul,
    show (↑(2^16 : ℕ) : ℝ) * (-25/(1922*65536)) = -25/1922 by norm_num] at h
  exact h

private theorem enclose_mul {a b c d : ℕ} {x y : ℝ} (h : encloses a b x) (k : encloses c d y) :
    encloses (product 0 a c) (product 1 b d) (x*y) := by
  have hp := sp
  have xp : 0 ≤ x := (by positivity : (0 : ℝ) ≤ a / (scale : ℝ)).trans h.1
  have yp : 0 ≤ y := (by positivity : (0 : ℝ) ≤ c / (scale : ℝ)).trans k.1
  constructor
  · refine le_trans ?_ (mul_le_mul h.1 k.1 (by positivity) xp)
    rw [product,add_zero,div_mul_div_comm]
    field_simp
    exact_mod_cast Nat.div_mul_le_self (a*c) scale
  · refine le_trans (mul_le_mul h.2 k.2 yp (by positivity)) ?_
    rw [product,div_mul_div_comm]
    field_simp
    rw [mul_comm (scale : ℝ)]
    exact_mod_cast ((Nat.div_lt_iff_lt_mul (show 0 < scale by decide)).mp
      (Nat.lt_succ_self (b*d/scale))).le

private def w (i : ℕ) := Real.exp ((i : ℝ)^2 * (-25/1922))
private def ratio (i : ℕ) := Real.exp ((2*(i : ℝ)+1) * (-25/1922))
private def partialMass (i : ℕ) := ∑ j ∈ Finset.range i, w j

private theorem recurrence (i : ℕ) :
    encloses (state loRoot 0 i).1 (state hiRoot 1 i).1 (w i) ∧
    encloses (state loRoot 0 i).2.1 (state hiRoot 1 i).2.1 (ratio i) := by
  induction i with
  | zero =>
    constructor
    · change encloses scale scale (w 0)
      simp [encloses,w,div_self sp.ne']
    · change encloses loRoot hiRoot (ratio 0)
      simpa [ratio] using root
  | succ i ih =>
    rw [show w (i+1) = w i * ratio i by
          rw [w,w,ratio,← Real.exp_add,Nat.cast_add,Nat.cast_one]; congr 1; ring,
        show ratio (i+1) = ratio i * Real.exp (-25/1922) * Real.exp (-25/1922) by
          rw [ratio,ratio,← Real.exp_add,← Real.exp_add,Nat.cast_add,Nat.cast_one]; congr 1; ring]
    exact ⟨enclose_mul ih.1 ih.2,enclose_mul (enclose_mul ih.2 root) root⟩

private theorem mass_bound (i : ℕ) :
    (lower i : ℝ) ≤ partialMass i * scale ∧ partialMass i * scale ≤ upper i := by
  induction i with
  | zero =>
    change ((0 : ℕ) : ℝ) ≤ partialMass 0 * scale ∧ partialMass 0 * scale ≤ ((0 : ℕ) : ℝ)
    simp [partialMass]
  | succ i ih =>
    have h := (recurrence i).1
    rw [show lower (i+1) = lower i + (state loRoot 0 i).1 by rfl,
      show upper (i+1) = upper i + (state hiRoot 1 i).1 by rfl,
      Nat.cast_add,Nat.cast_add,show partialMass (i+1) = partialMass i + w i from Finset.sum_range_succ _ _,add_mul]
    exact ⟨add_le_add ih.1 ((div_le_iff₀ sp).mp h.1),add_le_add ih.2 ((le_div_iff₀ sp).mp h.2)⟩

private def tail (n : ℕ) := ∑' j, w (j+n)
private def total := ∑' j, w j

private theorem ray (n : ℕ) (hn : 101 ≤ n) :
    Summable (fun j => w (j+n)) ∧ tail n ≤ 2 * w n := by
  have half : Real.exp (-1) ≤ 1 / 2 := by
    rw [Real.exp_neg,← one_div]
    exact one_div_le_one_div_of_le (by positivity) (by linarith [Real.add_one_le_exp 1])
  let maj := fun j : ℕ => w n * (1/2 : ℝ)^j
  have h : Summable maj :=
    (summable_geometric_of_lt_one (by norm_num : (0 : ℝ) ≤ 1/2) (by norm_num)).mul_left _
  have le (j : ℕ) : w (j+n) ≤ maj j := by
    have hn' : (101 : ℝ) ≤ n := by exact_mod_cast hn
    have slope : ((j : ℝ) + n)^2 * (-25/1922) ≤ (n : ℝ)^2 * (-25/1922) + j * (-1) := by
      linarith [mul_le_mul_of_nonneg_left hn' (Nat.cast_nonneg (α := ℝ) j),
        sq_nonneg (j : ℝ),Nat.cast_nonneg (α := ℝ) j]
    rw [w,Nat.cast_add]
    refine (Real.exp_monotone slope).trans ?_
    rw [Real.exp_add,Real.exp_nat_mul]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (Real.exp_nonneg _) half j)
      (Real.exp_nonneg _)
  have s := Summable.of_nonneg_of_le (fun _ => Real.exp_nonneg _) le h
  refine ⟨s,(s.tsum_le_tsum le h).trans ?_⟩
  unfold maj
  rw [tsum_mul_left,tsum_geometric_of_lt_one (by norm_num) (by norm_num)]
  linarith

private theorem summable_w : Summable w := (summable_nat_add_iff 101).mp (ray 101 le_rfl).1

private theorem total_positive : 0 < total :=
  summable_w.tsum_pos (fun _ => Real.exp_nonneg _) 0 (Real.exp_pos _)

private theorem split_total (n : ℕ) : partialMass n + tail n = total :=
  summable_w.sum_add_tsum_nat_add n

private theorem total_bounds :
    (lower 112 : ℝ) ≤ total * scale ∧ total * scale ≤ top := by
  have pos := sp
  have t : 0 ≤ tail 112 := tsum_nonneg fun _ => Real.exp_nonneg _
  rw [← split_total 112,add_mul,top,Nat.cast_add,Nat.cast_mul,Nat.cast_ofNat]
  constructor
  · exact (mass_bound 112).1.trans (le_add_of_nonneg_right (mul_nonneg t pos.le))
  · refine add_le_add (mass_bound 112).2 ?_
    refine (mul_le_mul_of_nonneg_right (ray 112 (by decide)).2 pos.le).trans ?_
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left ((le_div_iff₀ pos).mp (recurrence 112).1.2) (by positivity)

private theorem omitted : tail 101 / total ≤ 1 / 2^193 := by
  have h := (le_div_iff₀ sp).mp (recurrence 101).1.2
  have hp : 2^194 * (↑(state hiRoot 1 101).1 : ℝ) ≤ lower 112 := by exact_mod_cast tail_cert
  rw [div_le_div_iff₀ total_positive (by positivity),one_mul]
  refine le_of_mul_le_mul_right ?_ sp
  refine le_trans ?_ (hp.trans total_bounds.1)
  refine le_trans ?_ (mul_le_mul_of_nonneg_left h (by positivity))
  calc
    _ ≤ 2 * w 101 * 2^193 * scale :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (ray 101 le_rfl).2
        (by positivity)) sp.le
    _ = _ := by ring

private theorem close_cut (i : ℕ) (hi : i < 100) :
    |(cut i : ℝ) / (↑(2^192 : ℕ)) - partialMass (i+1) / total| ≤ 1 / 2^193 := by
  obtain ⟨pos,cl,cu⟩ := valid_all i (List.mem_range.mpr hi)
  exact ratio_close (w := cut i) (S := (scale : ℝ)) (den := total) (num := partialMass (i+1))
    (a := lower 112) (b := top) (c := lower (i+1)) (d := upper (i+1))
    total_positive sp total_bounds (mass_bound (i+1)) pos cl cu

private theorem survival_close (i : ℕ) (hi : i < survival.length) :
    |(survival[i] : ℝ) / (↑(2^192 : ℕ)) - tail (i+1) / total| ≤ 1 / 2^193 := by
  have h := close_cut i hi
  have r : ∀ t ∈ survival, t ≤ 2^192 := by decide +kernel
  have hp : 0 < ((2^192 : ℕ) : ℝ) := by positivity
  have hc : i < cuts.length := hi
  have eq : cut i = 2^192 - (survival[i]'hi) := by
    rw [cut,List.getElem?_eq_getElem hc,Option.getD_some]
    exact List.getElem_map (f := (2^192 - ·)) (l := survival) (i := i)
  rw [eq,
    Nat.cast_sub (r _ (List.getElem_mem hi)),sub_div,div_self hp.ne',
    show partialMass (i+1) = total - tail (i+1) by linarith [split_total (i+1)],
    sub_div,div_self total_positive.ne',sub_sub_sub_cancel_left,abs_sub_comm] at h
  exact h

private def clipped : Game ℕ where
  tape := Option (Fin 100)
  coins := {
    weight := fun i => (i.elim (tail 100) fun j => w j.val) / total
    nonneg := by
      intro i
      apply div_nonneg _ total_positive.le
      cases i with
      | some _ => exact Real.exp_nonneg _
      | none => exact tsum_nonneg fun _ => Real.exp_nonneg _
    total := by
      rw [← Finset.sum_div,Fintype.sum_option]
      change (tail 100 + ∑ j : Fin 100, w j.val) / total = 1
      rw [Fin.sum_univ_eq_sum_range,add_comm,← show partialMass 100 = ∑ j ∈ Finset.range 100, w j from rfl,
        split_total,div_self total_positive.ne']
  }
  out := fun i => i.elim 100 Fin.val

private theorem expectation (f : ℕ → ℝ) :
    clipped.mean f =
      ((∑ j ∈ Finset.range 100, w j * f j) + tail 100 * f 100) / total := by
  change (∑ t : Option (Fin 100), (t.elim (tail 100) fun j => w j.val) / total *
    f (t.elim 100 Fin.val)) = _
  rw [Fintype.sum_option]
  change tail 100 / total * f 100 + (∑ j : Fin 100, w j.val / total * f j.val) = _
  rw [Fin.sum_univ_eq_sum_range (fun j => w j / total * f j)]
  simp only [div_mul_eq_mul_div,← Finset.sum_div,← add_div,add_comm]

private theorem clipped_cdf (i : ℕ) (hi : i < 100) :
    cdf clipped i = partialMass (i+1) / total := by
  rw [cdf,expectation,ite_eq_right (not_le.mpr hi),mul_zero,add_zero]
  have r : (Finset.range 100).filter (fun j => j ≤ i) = Finset.range (i+1) := by
    ext j
    rw [Finset.mem_filter,Finset.mem_range,Finset.mem_range]
    omega
  simp only [mul_ite,mul_one,mul_zero,← Finset.sum_filter,r]
  rfl

private def magnitude (u : Fin (2^192)) := survival.countP fun t => decide (u.val < t)
private def proposal := Game.uniform fun u => Game.pure (magnitude u)

private theorem magnitude_eq (u : Fin (2^192)) : magnitude u = passed cuts u.rev.val := by
  rw [magnitude,passed,cuts,List.countP_map,Fin.val_rev]
  congr 1
  funext t
  simp only [Function.comp_apply,decide_eq_decide]
  omega

private theorem proposal_mean (f : ℕ → ℝ) :
    proposal.mean f = (scan (2^192) cuts).mean f := by
  rw [proposal,scan,Game.mean_uniform,Game.mean_uniform,average,average]
  simp only [Game.mean_pure,magnitude_eq]
  exact congrArg (fun x => x / (Fintype.card (Fin (2^192)) : ℝ))
    (Equiv.sum_comp Fin.revPerm (fun i : Fin (2^192) => f (passed cuts i.val)))

private theorem proposal_near : Close proposal clipped (100 * (1 / 2^193)) := by
  have bounded : ∀ t, clipped.out t ≤ cuts.length := by
    intro t
    change (Option.elim (t : Option (Fin 100)) 100 Fin.val) ≤ 100
    cases t with
    | none => exact le_rfl
    | some j => exact j.isLt.le
  have small : ∀ t ∈ cuts, t ≤ 2^192 := by decide +kernel
  have rounded : ∀ i (hi : i < cuts.length),
      |(cuts[i] : ℝ) / (↑(2^192 : ℕ)) - cdf clipped i| ≤ 1 / 2^193 := by
    intro i hi
    rw [clipped_cdf i hi]
    have h := close_cut i hi
    rw [cut,List.getElem?_eq_getElem hi,Option.getD_some] at h
    exact h
  intro f hf
  rw [proposal_mean]
  have h := scan_error cuts sorted small clipped bounded _ rounded f hf
  rw [show cuts.length = 100 by decide,Nat.cast_ofNat] at h
  exact h

private def ideal (f : ℕ → ℝ) := (∑' j, w j * f j) / total

private theorem clipped_error (f : ℕ → ℝ) (hf : Test f) :
    |clipped.mean f - ideal f| ≤ 1 / 2^193 := by
  have nonneg (i : ℕ) : 0 ≤ w i * f i := mul_nonneg (Real.exp_nonneg _) (hf i).1
  have bound (i : ℕ) : w i * f i ≤ w i :=
    mul_le_of_le_one_right (Real.exp_nonneg _) (hf i).2
  have sm := Summable.of_nonneg_of_le nonneg bound summable_w
  let rest := ∑' j, w (j+101) * f (j+101)
  have positive : 0 ≤ rest := tsum_nonneg fun _ => nonneg _
  have small : rest ≤ tail 101 :=
    ((summable_nat_add_iff 101).mpr sm).tsum_le_tsum (fun _ => bound _) (ray 101 le_rfl).1
  have after : tail 100 = w 100 + tail 101 := by
    have eq : partialMass 101 = partialMass 100 + w 100 := Finset.sum_range_succ _ 100
    linarith [split_total 100,split_total 101]
  have tr : 0 ≤ tail 101 := positive.trans small
  have low := mul_nonneg tr (hf 100).1
  have high := mul_le_of_le_one_right tr (hf 100).2
  rw [expectation,ideal,← sm.sum_add_tsum_nat_add 101,Finset.sum_range_succ _ 100,
    ← sub_div,abs_div,abs_of_pos total_positive,after]
  refine le_trans (div_le_div_of_nonneg_right ?_ total_positive.le) omitted
  change |(_ + (w 100 + tail 101) * f 100) - (_ + _ + rest)| ≤ tail 101
  rw [abs_sub_le_iff]
  constructor <;> linarith

private theorem proposal_full (f : ℕ → ℝ) (hf : Test f) :
    |proposal.mean f - ideal f| ≤ 101 * (1 / 2^193) := by
  refine (abs_sub_le _ (clipped.mean f) _).trans
    ((add_le_add (proposal_near f hf) (clipped_error f hf)).trans ?_)
  norm_num

end
end Whiteout.CoinProposal
