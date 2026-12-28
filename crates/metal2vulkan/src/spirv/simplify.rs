//! Bit-exact SPIR-V IR simplification pass, IR→IR on the emitted module.
//!
//! Lowering and structurization (`structurize::demote`, `structurize::promote`,
//! `spirv::dead::remove_dead_keeping`, and `spirv::half_hold`) leave behind structural
//! redundancies that inflate shader size and force every Vulkan driver's compiler to solve a
//! larger local-memory and aggregate-scalarization problem:
//!
//! - **Pruned non-loop SSA promotion (`mem2reg`)** for non-escaping `Function` variables that are
//!   definitely assigned on every reachable path (or initialized) and require no `OpPhi` in a
//!   canonical loop header or continue block (preserving `verify::cfg::check_loop`), plus dead
//!   write-only `Function` variable elimination and intra-block load forwarding / dead-store
//!   elimination for all remaining non-escaping `Function` variables (such as loop-carried ones).
//! - **Copy propagation and trivial `OpPhi` collapsing**: forwards `OpCopyObject` and phis whose
//!   non-self incoming values all agree on one dominating SSA value.
//! - **Bit-exact aggregate and bitcast folding**: folds identity and round-trip `OpBitcast`,
//!   identity `OpVectorShuffle` (and single-input shuffle-of-shuffle collapsing to identity),
//!   identity `OpCompositeConstruct` over ordered extracts of one composite, and
//!   `OpCompositeExtract` through `OpCompositeConstruct` (including vector sub-vectors),
//!   `OpCompositeInsert`, `OpVectorShuffle`, `OpCopyObject`, and plain composite constants.
//! - **Cascade dead-code elimination** via [`crate::spirv::dead::remove_dead_keeping`], followed
//!   by sweeping any non-escaping `Function` variables left with zero loads.
//!
//! Every transformation is bit-for-bit identical for all bit patterns (including NaN payloads,
//! signed zeros, and denormals), respects `NonUniform` decorations and `NoContraction`, never
//! introduces `OpUndef` on reachable paths, and runs in bounded linear-time rounds metered on the
//! per-attempt [`Meter`].

mod lanes;

use std::collections::{BTreeSet, HashMap};

use crate::budget::Meter;
use crate::error::{invariant, Error};
use crate::graph::{Cfg, DomTree, Graph};
use crate::spirv::ids::{BlockId, FuncId, TypeId, Value, VarId};
use crate::spirv::ir::{
    BinOp, ConstKind, Constant, Contraction, ConvOp, Decl, GlobalKind, GlslOp, Inst, InstNode,
    MemAccess, Merge, Phi, StorageClass, Type, TypedModule, UnOp, ValueOrigin,
};

/// Sentinel for "no block / no variable" in dense `u32` side tables.
const NONE: u32 = u32::MAX;

/// Maximum scalar lane count for a `Function` variable promoted with `OpPhi`s, avoiding large
/// array/struct phi register blowup on GPU drivers. Variables promoted with zero phis (single-value
/// or write-only) have no lane cap beyond `whole_data()`.
const MAX_PHI_SCALAR_LANES: u32 = 16;

/// Maximum number of Phase B folding + copy-propagation rounds.
const MAX_FOLD_ROUNDS: usize = 4;

/// Maximum depth walked while chasing `OpCompositeExtract` chains.
const MAX_EXTRACT_DEPTH: usize = 16;

/// Maximum dominator-tree depth delta allowed when deduplicating general pure ALU expressions
/// (Category 2) in [`simplify_post_roll`], preventing long cross-branch live-range extension and
/// register spilling on GPU compilers.
const MAX_ALU_GVN_DOM_DEPTH: u32 = 4;

/// Maximum post-roll GVN + folding rounds.
const MAX_POST_ROLL_ROUNDS: usize = 2;

/// What [`simplify_post_roll`] changed in a module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostRollReport {
    /// Duplicate pure instructions eliminated via dominator-tree GVN (excluding immutable loads).
    pub gvn_eliminated: u32,
    /// Duplicate immutable loads (`UniformConstant`, `Input`, `PushConstant`, `Uniform`) eliminated.
    pub immutable_loads_cse: u32,
    /// Bit-exact integer/boolean algebraic and constant folds applied.
    pub algebraic_folded: u32,
    /// Values folded by follow-up copy/phi/aggregate/bitcast propagation.
    pub values_folded: u32,
    /// `OpCompositeExtract` instructions shortened in place.
    pub extracts_shortened: u32,
}

/// What [`simplify`] changed in a module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimplifyReport {
    /// Non-escaping `Function` variables promoted to SSA or eliminated as write-only.
    pub vars_eliminated: u32,
    /// `OpPhi` instructions inserted by pruned SSA promotion.
    pub phis_inserted: u32,
    /// `Function`-variable loads forwarded or removed.
    pub loads_removed: u32,
    /// `Function`-variable stores removed (promoted, dead-overwritten, or write-only).
    pub stores_removed: u32,
    /// Values replaced by copy propagation, trivial phi collapsing, or aggregate/bitcast folding.
    pub values_folded: u32,
    /// `OpCompositeExtract` instructions shortened in place.
    pub extracts_shortened: u32,
}

/// Run bit-exact IR simplification on every function of `m`, followed by cascade DCE.
pub fn simplify(m: &mut TypedModule, meter: &mut Meter) -> Result<SimplifyReport, Error> {
    let mut report = SimplifyReport::default();

    // Phase A: Pruned non-loop SSA promotion + intra-block load/store optimization.
    promote_and_forward_vars(m, &mut report, meter)?;

    // Phase B: Copy propagation, trivial phi collapsing, and bit-exact aggregate/bitcast folding.
    let (folded, shortened) = fold_and_propagate_all(m, meter)?;
    report.values_folded = report.values_folded.saturating_add(folded);
    report.extracts_shortened = report.extracts_shortened.saturating_add(shortened);

    // Phase C: Cascade DCE (sweeps dead copies, constructs, inserts, shuffles, bitcasts, phis,
    // unused constants, types, and unreachable pure callees).
    let dead = crate::spirv::dead::remove_dead_keeping(m, &[], meter)?;

    // If Phase B/C removed the last loads of any remaining non-escaping `Function` variables,
    // sweep those write-only variables and their now-dead stores, then sweep any newly dead defs.
    if (dead.insts > 0 || dead.phis > 0) && !m.vars.is_empty() {
        let swept = sweep_write_only_vars(m, &mut report, meter)?;
        if swept > 0 {
            crate::spirv::dead::remove_dead_keeping(m, &[], meter)?;
        }
    }

    Ok(report)
}

/// Flat CSR adjacency list over dense block positions `0..n`, taking only 2 heap allocations
/// regardless of block count (instead of `n + 1` allocations for `Vec<Vec<u32>>`).
struct FlatAdj {
    offsets: Vec<u32>,
    data: Vec<u32>,
}

impl FlatAdj {
    fn slice(&self, node: usize) -> &[u32] {
        let Some(&start) = self.offsets.get(node) else {
            return &[];
        };
        let Some(&end) = self.offsets.get(node + 1) else {
            return &[];
        };
        self.data.get(start as usize..end as usize).unwrap_or(&[])
    }
}

/// Function CFG over layout positions `0..func.blocks.len()`.
struct FnGraph<'a> {
    succ: &'a FlatAdj,
}

impl Graph for FnGraph<'_> {
    type Node = u32;

    fn node_count(&self) -> usize {
        self.succ.offsets.len().saturating_sub(1)
    }

    fn entry(&self) -> u32 {
        0
    }

    fn successors(&self, node: u32) -> impl Iterator<Item = u32> + '_ {
        self.succ.slice(node as usize).iter().copied()
    }
}

/// Build flat CSR distinct-successor (and optionally predecessor) adjacency lists for `blocks` in
/// 2 allocations per direction, also optionally flagging loop header & continue blocks.
fn build_cfg_adj(
    m: &TypedModule,
    blocks: &[BlockId],
    pos_of: &dyn Fn(BlockId) -> Result<u32, Error>,
    build_preds: bool,
    mut forbidden_phi: Option<&mut [bool]>,
    meter: &mut Meter,
    ledger: &mut usize,
) -> Result<(FlatAdj, Option<FlatAdj>), Error> {
    let nb = blocks.len();
    meter.hold::<u32>(ledger, nb.saturating_add(1))?;
    let mut succ_offsets = Vec::with_capacity(nb.saturating_add(1));
    succ_offsets.push(0u32);
    let mut succ_data: Vec<u32> = Vec::with_capacity(nb.saturating_mul(2));
    let mut pred_offsets = if build_preds {
        meter.hold::<u32>(ledger, nb.saturating_add(1))?;
        vec![0u32; nb.saturating_add(1)]
    } else {
        Vec::new()
    };

    for (p, &b) in blocks.iter().enumerate() {
        tick(meter, 1)?;
        let blk = m
            .blocks
            .get(b.index())
            .ok_or_else(|| invariant("block out of range"))?;
        if let Some(forb) = forbidden_phi.as_deref_mut() {
            if let Some(Merge::Loop { cont, .. }) = blk.merge {
                if let Some(f) = forb.get_mut(p) {
                    *f = true;
                }
                let cp = pos_of(cont)? as usize;
                if let Some(f) = forb.get_mut(cp) {
                    *f = true;
                }
            }
        }
        let start = succ_data.len();
        for t in blk.term.targets() {
            let tp = pos_of(t)?;
            if !succ_data.get(start..).is_some_and(|s| s.contains(&tp)) {
                succ_data.push(tp);
                if build_preds {
                    if let Some(c) = pred_offsets.get_mut((tp as usize).saturating_add(1)) {
                        *c = c.saturating_add(1);
                    }
                }
            }
        }
        succ_offsets.push(u32::try_from(succ_data.len()).map_err(|_| invariant("edge count"))?);
    }
    meter.hold::<u32>(ledger, succ_data.capacity())?;
    let succ = FlatAdj {
        offsets: succ_offsets,
        data: succ_data,
    };

    let preds = if build_preds {
        let mut running = 0u32;
        for o in &mut pred_offsets {
            running = running.saturating_add(*o);
            *o = running;
        }
        let total = pred_offsets.last().copied().unwrap_or(0) as usize;
        meter.hold::<u32>(ledger, total)?;
        let mut pred_data = vec![0u32; total];
        for p in 0..nb {
            let p32 = u32::try_from(p).unwrap_or(NONE);
            for &tp in succ.slice(p) {
                if let Some(slot) = pred_offsets.get_mut(tp as usize) {
                    let dst = *slot as usize;
                    if let Some(cell) = pred_data.get_mut(dst) {
                        *cell = p32;
                    }
                    *slot = slot.saturating_add(1);
                }
            }
        }
        pred_offsets.copy_within(0..nb, 1);
        if let Some(first) = pred_offsets.first_mut() {
            *first = 0;
        }
        Some(FlatAdj {
            offsets: pred_offsets,
            data: pred_data,
        })
    } else {
        None
    };

    Ok((succ, preds))
}

/// Build flat CSR dominator-tree children over `0..nb` in 2 heap allocations.
fn build_dom_children(
    nb: usize,
    dom: &DomTree<u32>,
    meter: &mut Meter,
    ledger: &mut usize,
) -> Result<FlatAdj, Error> {
    meter.hold::<u32>(ledger, nb.saturating_add(1))?;
    let mut offsets = vec![0u32; nb.saturating_add(1)];
    for p in 1..nb {
        let p32 = u32::try_from(p).unwrap_or(NONE);
        if !dom.is_reachable(p32) {
            continue;
        }
        if let Some(idom) = dom.idom(p32) {
            if let Some(c) = offsets.get_mut((idom as usize).saturating_add(1)) {
                *c = c.saturating_add(1);
            }
        }
    }
    let mut running = 0u32;
    for o in &mut offsets {
        running = running.saturating_add(*o);
        *o = running;
    }
    let total = offsets.last().copied().unwrap_or(0) as usize;
    meter.hold::<u32>(ledger, total)?;
    let mut data = vec![0u32; total];
    for p in 1..nb {
        let p32 = u32::try_from(p).unwrap_or(NONE);
        if !dom.is_reachable(p32) {
            continue;
        }
        if let Some(idom) = dom.idom(p32) {
            if let Some(slot) = offsets.get_mut(idom as usize) {
                let dst = *slot as usize;
                if let Some(cell) = data.get_mut(dst) {
                    *cell = p32;
                }
                *slot = slot.saturating_add(1);
            }
        }
    }
    offsets.copy_within(0..nb, 1);
    if let Some(first) = offsets.first_mut() {
        *first = 0;
    }
    Ok(FlatAdj { offsets, data })
}

fn tick(meter: &mut Meter, units: usize) -> Result<(), Error> {
    meter.tick(u32::try_from(units).unwrap_or(u32::MAX))?;
    Ok(())
}

/// Scalar lane count of `ty` (up to bounded nesting depth), or `None` for non-data or dynamic
/// types.
fn scalar_lanes(m: &TypedModule, ty: TypeId, depth: u32) -> Option<u32> {
    if depth > 8 {
        return None;
    }
    match m.types.get(ty).ok()? {
        Type::Bool | Type::Int { .. } | Type::Float { .. } => Some(1),
        Type::Vector { len, .. } => Some(u32::from(*len)),
        Type::Matrix { col, cols } => {
            scalar_lanes(m, *col, depth + 1)?.checked_mul(u32::from(*cols))
        }
        Type::Struct { members, .. } => {
            let mut sum = 0u32;
            for &member in members.iter() {
                sum = sum.checked_add(scalar_lanes(m, member, depth + 1)?)?;
            }
            Some(sum)
        }
        Type::Array { elem, len, .. } => {
            let ConstKind::Plain(Constant::Scalar { bits, .. }) = &m.consts.get(*len).ok()?.kind
            else {
                return None;
            };
            let count = u32::try_from(bits.0).ok()?;
            scalar_lanes(m, *elem, depth + 1)?.checked_mul(count)
        }
        _ => None,
    }
}

/// Whether `cid` is a plain 64-bit integer scalar or vector constant having any lane `x` where
/// `x` or `-x` lies in `[2^31, 2^32)`. Such constants can be sign-extended by drivers that
/// misread 64-bit immediates as signed 32-bit in `OpIAdd`/`OpISub`/`OpAccessChain`, so lowering
/// deliberately keeps them behind a runtime value; never fold runtime values into them.
fn is_misread_64bit_const_id(m: &TypedModule, cid: crate::spirv::ids::ConstId) -> bool {
    let Ok(cdef) = m.consts.get(cid) else {
        return false;
    };
    let ConstKind::Plain(c) = &cdef.kind else {
        return false;
    };
    let misread_lane = |lane: u64| {
        const LO: u64 = 1 << 31;
        const HI: u64 = 1 << 32;
        (LO..HI).contains(&lane) || (LO..HI).contains(&lane.wrapping_neg())
    };
    match c {
        Constant::Scalar { ty, bits } => {
            matches!(m.types.get(*ty), Ok(Type::Int { width: 64, .. })) && misread_lane(bits.0)
        }
        Constant::Composite { ty, parts } => {
            let is_i64_vec = matches!(
                m.types.get(*ty),
                Ok(Type::Vector { elem, .. })
                    if matches!(m.types.get(*elem), Ok(Type::Int { width: 64, .. }))
            );
            is_i64_vec && parts.iter().any(|&p| is_misread_64bit_const_id(m, p))
        }
        Constant::Null { .. } => false,
    }
}

fn is_misread_64bit_const(m: &TypedModule, v: Value) -> bool {
    match m.values.get(v.index()).map(|d| d.origin) {
        Some(ValueOrigin::Const(cid)) => is_misread_64bit_const_id(m, cid),
        _ => false,
    }
}

/// Whether `from` may be replaced by `to` while preserving exact types, `NonUniform`
/// decorations, and the 64-bit constant-add driver workaround.
fn can_replace(m: &TypedModule, from: Value, to: Value) -> bool {
    if from == to {
        return false;
    }
    let (Ok(df), Ok(dt)) = (m.value(from), m.value(to)) else {
        return false;
    };
    if df.ty != dt.ty {
        return false;
    }
    if is_misread_64bit_const(m, to) && !matches!(df.origin, ValueOrigin::Const(_)) {
        return false;
    }
    !(m.non_uniform.contains(&from) && !m.non_uniform.contains(&to))
}

/// Chase `replace` table from `v` (bounded to guard against any cycle).
fn resolve(replace: &[Value], mut v: Value) -> Value {
    for _ in 0..32 {
        let Some(&next) = replace.get(v.index()) else {
            break;
        };
        if next == v {
            break;
        }
        v = next;
    }
    v
}

/// Rewrite every SSA value operand in `func`'s blocks using `replace`.
fn rewrite_func_operands(m: &mut TypedModule, func: FuncId, replace: &[Value]) {
    let Some(f) = m.functions.get(func.index()) else {
        return;
    };
    let blocks = &f.blocks;
    let blk_slice = &mut m.blocks;
    for &b in blocks {
        let Some(blk) = blk_slice.get_mut(b.index()) else {
            continue;
        };
        for phi in &mut blk.phis {
            for (v, _) in &mut phi.incoming {
                *v = resolve(replace, *v);
            }
        }
        for node in &mut blk.insts {
            node.inst.for_each_value_mut(|v| *v = resolve(replace, *v));
        }
        blk.term.for_each_value_mut(|v| *v = resolve(replace, *v));
    }
}

/// Remove the instructions at ascending indices `gone` from `list` in one linear pass.
fn drop_indices<T>(list: &mut Vec<T>, gone: &[usize]) {
    if gone.is_empty() {
        return;
    }
    let mut at = 0usize;
    let mut g = 0usize;
    list.retain(|_| {
        let drop = gone.get(g).copied() == Some(at);
        if drop {
            g += 1;
        }
        at += 1;
        !drop
    });
}

// =================================================================================================
// Phase A: Pruned non-loop SSA promotion + intra-block load/store forwarding & dead-store removal
// =================================================================================================

/// Non-escaping variable classification within one function.
#[derive(Clone, Default)]
struct VarScan {
    escaped: bool,
    has_load_reachable: bool,
    def_blocks: Vec<u32>,
    use_before_def: Vec<u32>,
}

/// Phase A over every function of `m`.
fn promote_and_forward_vars(
    m: &mut TypedModule,
    report: &mut SimplifyReport,
    meter: &mut Meter,
) -> Result<(), Error> {
    if m.vars.is_empty() {
        return Ok(());
    }
    let protected: BTreeSet<VarId> = m.loops.iter().filter_map(|l| l.exit_sel).collect();
    let mut keep_var = vec![true; m.vars.len()];
    let mut any_var_dropped = false;

    let mut table_ledger = 0usize;
    meter.hold::<u32>(&mut table_ledger, m.values.len())?;
    let mut var_slots = vec![NONE; m.values.len()];

    for fi in 0..m.functions.len() {
        let func = FuncId::new(u32::try_from(fi).map_err(|_| invariant("function count"))?);
        if m.functions.get(fi).is_none_or(|f| f.vars.is_empty()) {
            continue;
        }
        let mut ledger = 0usize;
        let res = promote_function(
            m,
            func,
            &protected,
            &mut var_slots,
            &mut keep_var,
            report,
            meter,
            &mut ledger,
        );
        meter.release(ledger);
        match res {
            Ok(dropped) => any_var_dropped |= dropped,
            Err(e) => {
                meter.release(table_ledger);
                return Err(e);
            }
        }
    }
    meter.release(table_ledger);

    if any_var_dropped {
        let keep_func = vec![true; m.functions.len()];
        let keep_block = vec![true; m.blocks.len()];
        m.drop_ids(&keep_func, &keep_block, &keep_var);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn promote_function(
    m: &mut TypedModule,
    func: FuncId,
    protected: &BTreeSet<VarId>,
    var_slots: &mut [u32],
    keep_var: &mut [bool],
    report: &mut SimplifyReport,
    meter: &mut Meter,
    ledger: &mut usize,
) -> Result<bool, Error> {
    let (blocks, func_vars) = {
        let f = m
            .functions
            .get(func.index())
            .ok_or_else(|| invariant("function out of range"))?;
        (f.blocks.clone(), f.vars.clone())
    };
    let nb = blocks.len();
    let nv = func_vars.len();
    if nb == 0 || nv == 0 {
        return Ok(false);
    }

    // Map each local var's pointer Value -> local slot `0..nv` (cleared on return).
    let mut var_ptrs: Vec<(VarId, Value, TypeId, Option<crate::spirv::ids::ConstId>)> =
        Vec::with_capacity(nv);
    meter.hold::<(VarId, Value, TypeId, Option<u32>)>(ledger, nv)?;
    for &v in &func_vars {
        let lv = m
            .vars
            .get(v.index())
            .ok_or_else(|| invariant("var out of range"))?;
        var_ptrs.push((v, lv.value, lv.pointee, lv.init));
    }
    for (slot, &(_, ptr, ..)) in var_ptrs.iter().enumerate() {
        if let Some(entry) = var_slots.get_mut(ptr.index()) {
            *entry = u32::try_from(slot).unwrap_or(NONE);
        }
    }
    let res = promote_function_with_slots(
        m, func, &blocks, &var_ptrs, protected, var_slots, keep_var, report, meter, ledger,
    );
    for &(_, ptr, ..) in &var_ptrs {
        if let Some(entry) = var_slots.get_mut(ptr.index()) {
            *entry = NONE;
        }
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn promote_function_with_slots(
    m: &mut TypedModule,
    func: FuncId,
    blocks: &[BlockId],
    var_ptrs: &[(VarId, Value, TypeId, Option<crate::spirv::ids::ConstId>)],
    protected: &BTreeSet<VarId>,
    var_slots: &[u32],
    keep_var: &mut [bool],
    report: &mut SimplifyReport,
    meter: &mut Meter,
    ledger: &mut usize,
) -> Result<bool, Error> {
    let nb = blocks.len();

    // Map BlockId -> layout position in `blocks`.
    meter.hold::<(BlockId, u32)>(ledger, nb)?;
    let mut bpos: Vec<(BlockId, u32)> = blocks
        .iter()
        .enumerate()
        .map(|(i, b)| u32::try_from(i).map(|i| (*b, i)))
        .collect::<Result<_, _>>()
        .map_err(|_| invariant("block count exceeds u32"))?;
    bpos.sort_unstable_by_key(|(b, _)| *b);
    let pos_of = |b: BlockId| -> Result<u32, Error> {
        bpos.binary_search_by_key(&b, |(k, _)| *k)
            .ok()
            .and_then(|i| bpos.get(i))
            .map(|(_, p)| *p)
            .ok_or_else(|| invariant("block not in function"))
    };

    // Build CFG, distinct successors/predecessors, and forbidden phi blocks (loop headers and
    // loop continue blocks).
    meter.hold::<bool>(ledger, nb)?;
    let mut forbidden_phi = vec![false; nb];
    let (succ, preds) = build_cfg_adj(
        m,
        blocks,
        &pos_of,
        true,
        Some(&mut forbidden_phi),
        meter,
        ledger,
    )?;
    let preds = preds.ok_or_else(|| invariant("missing preds"))?;

    let graph = FnGraph { succ: &succ };
    let cfg = Cfg::build(&graph, meter)?;
    let dom = match DomTree::compute(&cfg, meter) {
        Ok(d) => d,
        Err(e) => {
            meter.release(cfg.ledger_bytes());
            return Err(e.into());
        }
    };
    let result = promote_with_dom(
        m,
        func,
        blocks,
        var_ptrs,
        protected,
        var_slots,
        &succ,
        &preds,
        &forbidden_phi,
        &dom,
        keep_var,
        report,
        meter,
        ledger,
    );
    meter.release(dom.ledger_bytes());
    meter.release(cfg.ledger_bytes());
    result
}

#[allow(clippy::too_many_arguments)]
fn promote_with_dom(
    m: &mut TypedModule,
    func: FuncId,
    blocks: &[BlockId],
    var_ptrs: &[(VarId, Value, TypeId, Option<crate::spirv::ids::ConstId>)],
    protected: &BTreeSet<VarId>,
    var_slots: &[u32],
    succ: &FlatAdj,
    preds: &FlatAdj,
    forbidden_phi: &[bool],
    dom: &DomTree<u32>,
    keep_var: &mut [bool],
    report: &mut SimplifyReport,
    meter: &mut Meter,
    ledger: &mut usize,
) -> Result<bool, Error> {
    let nb = blocks.len();
    let nv = var_ptrs.len();
    let slot_of = |v: Value| -> Option<usize> {
        var_slots
            .get(v.index())
            .copied()
            .filter(|&s| s != NONE)
            .map(|s| s as usize)
    };

    // Scan every block of `func` to find escaping vs non-escaping variables, def blocks, and
    // use-before-def blocks.
    meter.hold::<VarScan>(ledger, nv)?;
    let mut scans = vec![VarScan::default(); nv];
    for (slot, &(vid, _, pointee, init)) in var_ptrs.iter().enumerate() {
        let Some(sc) = scans.get_mut(slot) else {
            continue;
        };
        if protected.contains(&vid) || !m.types.facts(pointee)?.whole_data() {
            sc.escaped = true;
            continue;
        }
        if init.is_some_and(|cid| is_misread_64bit_const_id(m, cid)) {
            sc.escaped = true;
            continue;
        }
        if init.is_some() {
            sc.def_blocks.push(0);
        }
    }

    // Per-block scratch flags for `def_seen` / `use_before_def` to avoid O(nv) per block.
    meter.hold::<u32>(ledger, nv.saturating_mul(2))?;
    let mut seen_def_epoch = vec![NONE; nv];
    let mut seen_use_epoch = vec![NONE; nv];

    let mark_escape = |scans: &mut [VarScan], v: Value| {
        if let Some(s) = slot_of(v).and_then(|i| scans.get_mut(i)) {
            s.escaped = true;
        }
    };

    for (p, &b) in blocks.iter().enumerate() {
        let p32 = u32::try_from(p).unwrap_or(NONE);
        let reachable = dom.is_reachable(p32);
        let blk = m
            .blocks
            .get(b.index())
            .ok_or_else(|| invariant("block out of range"))?;
        tick(meter, blk.insts.len().saturating_add(1))?;
        for phi in &blk.phis {
            for &(v, _) in &phi.incoming {
                mark_escape(&mut scans, v);
            }
        }
        for node in &blk.insts {
            match &node.inst {
                Inst::Load { ptr, access } => match slot_of(*ptr) {
                    Some(slot) if !access.volatile && access.make_visible.is_none() => {
                        if reachable {
                            if let Some(sc) = scans.get_mut(slot) {
                                sc.has_load_reachable = true;
                                let def_here = seen_def_epoch.get(slot).copied() == Some(p32);
                                let use_here = seen_use_epoch.get(slot).copied() == Some(p32);
                                if !def_here && !use_here {
                                    if let Some(e) = seen_use_epoch.get_mut(slot) {
                                        *e = p32;
                                    }
                                    sc.use_before_def.push(p32);
                                }
                            }
                        }
                    }
                    Some(slot) => {
                        if let Some(sc) = scans.get_mut(slot) {
                            sc.escaped = true;
                        }
                    }
                    None => {}
                },
                Inst::Store { ptr, value, access } => {
                    mark_escape(&mut scans, *value);
                    match slot_of(*ptr) {
                        Some(slot)
                            if !access.volatile
                                && access.make_available.is_none()
                                && !is_misread_64bit_const(m, *value) =>
                        {
                            if reachable && seen_def_epoch.get(slot).copied() != Some(p32) {
                                if let Some(e) = seen_def_epoch.get_mut(slot) {
                                    *e = p32;
                                }
                                if let Some(sc) = scans.get_mut(slot) {
                                    if sc.def_blocks.last() != Some(&p32) {
                                        sc.def_blocks.push(p32);
                                    }
                                }
                            }
                        }
                        Some(slot) => {
                            if let Some(sc) = scans.get_mut(slot) {
                                sc.escaped = true;
                            }
                        }
                        None => {}
                    }
                }
                other => other.for_each_value(|v| mark_escape(&mut scans, v)),
            }
        }
        blk.term.for_each_value(|v| mark_escape(&mut scans, v));
    }

    let any_non_escaping = scans.iter().any(|s| !s.escaped);
    if !any_non_escaping {
        return Ok(false);
    }

    // Build dominance frontiers and dominator-tree children for reachable blocks.
    let dom_children = build_dom_children(nb, dom, meter, ledger)?;
    let need_df = scans
        .iter()
        .any(|s| !s.escaped && s.has_load_reachable && !s.use_before_def.is_empty());
    let mut df: Vec<Vec<u32>> = if need_df {
        meter.hold::<Vec<u32>>(ledger, nb)?;
        vec![Vec::new(); nb]
    } else {
        Vec::new()
    };
    meter.hold::<bool>(ledger, nb)?;
    let mut all_preds_reachable = vec![true; nb];

    if need_df {
        for p in 0..nb {
            let p32 = u32::try_from(p).unwrap_or(NONE);
            if !dom.is_reachable(p32) {
                continue;
            }
            let p_preds = preds.slice(p);
            let mut rcount = 0usize;
            for &pr in p_preds {
                if dom.is_reachable(pr) {
                    rcount += 1;
                } else if let Some(apr) = all_preds_reachable.get_mut(p) {
                    *apr = false;
                }
            }
            if rcount >= 2 {
                let Some(idom_p) = dom.idom(p32) else {
                    continue;
                };
                for &pr in p_preds {
                    if !dom.is_reachable(pr) {
                        continue;
                    }
                    let mut runner = pr;
                    let mut steps = 0usize;
                    while runner != idom_p && steps < nb {
                        if let Some(f) = df.get_mut(runner as usize) {
                            if !f.contains(&p32) {
                                f.push(p32);
                            }
                        }
                        let Some(next) = dom.idom(runner) else {
                            break;
                        };
                        if next == runner {
                            break;
                        }
                        runner = next;
                        steps += 1;
                    }
                }
            }
        }
    }

    // Decide which non-escaping variables get full pruned SSA promotion vs local-only forwarding.
    // `full_slot[slot] = Some(full_idx)` for promoted vars.
    let mut full_slot: Vec<Option<usize>> = vec![None; nv];
    let mut full_vars: Vec<(usize, VarId, TypeId, Option<crate::spirv::ids::ConstId>)> = Vec::new();
    let mut local_only: Vec<bool> = vec![false; nv];
    // For each block `p`: list of `(full_idx, phi_result_value)` newly inserted phis.
    let mut block_phis: Vec<Vec<(usize, Value)>> = vec![Vec::new(); nb];

    // Reusable epoch tables for per-variable liveness and IDF computation (O(size of variable's
    // live/def region), avoiding O(nv * nb) clears).
    meter.hold::<u32>(ledger, nb.saturating_mul(4))?;
    let mut def_mark = vec![0u32; nb];
    let mut live_mark = vec![0u32; nb];
    let mut idf_mark = vec![0u32; nb];
    let mut work_mark = vec![0u32; nb];
    let mut epoch = 0u32;
    let mut live_work: Vec<u32> = Vec::new();
    let mut idf_work: Vec<u32> = Vec::new();
    let mut phi_candidates: Vec<u32> = Vec::new();

    for (slot, &(vid, _, pointee, init)) in var_ptrs.iter().enumerate() {
        let Some(sc) = scans.get(slot) else {
            continue;
        };
        if sc.escaped {
            continue;
        }
        tick(meter, 1)?;
        // Case 1: Write-only (zero reachable loads) -> unconditionally eliminate!
        if !sc.has_load_reachable {
            let full_idx = full_vars.len();
            if let Some(fs) = full_slot.get_mut(slot) {
                *fs = Some(full_idx);
            }
            full_vars.push((slot, vid, pointee, init));
            continue;
        }

        // Case 2: Single defining block that strictly dominates every incoming use -> zero phis
        // can be live, and an in-block load before the first store fails `strictly_dominates`.
        if let &[def] = sc.def_blocks.as_slice() {
            if dom.is_reachable(def)
                && sc
                    .use_before_def
                    .iter()
                    .all(|&b| dom.strictly_dominates(def, b))
            {
                let full_idx = full_vars.len();
                if let Some(fs) = full_slot.get_mut(slot) {
                    *fs = Some(full_idx);
                }
                full_vars.push((slot, vid, pointee, init));
                continue;
            }
        }

        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            def_mark.fill(0);
            live_mark.fill(0);
            idf_mark.fill(0);
            work_mark.fill(0);
            epoch = 1;
        }

        for &d in &sc.def_blocks {
            if let Some(dm) = def_mark.get_mut(d as usize) {
                *dm = epoch;
            }
        }

        // Backward liveness: blocks where `var` is live at entry.
        live_work.clear();
        for &u in &sc.use_before_def {
            if let Some(lm) = live_mark.get_mut(u as usize) {
                *lm = epoch;
            }
            live_work.push(u);
        }
        while let Some(b) = live_work.pop() {
            for &pr in preds.slice(b as usize) {
                if !dom.is_reachable(pr) {
                    continue;
                }
                if live_mark.get(pr as usize).copied() == Some(epoch) {
                    continue;
                }
                if def_mark.get(pr as usize).copied() == Some(epoch) {
                    continue;
                }
                if let Some(lm) = live_mark.get_mut(pr as usize) {
                    *lm = epoch;
                }
                live_work.push(pr);
            }
        }

        // Require definite assignment on all reachable paths (never synthesize `OpUndef`).
        let uninit_reachable = live_mark.first().copied() == Some(epoch) && init.is_none();
        if uninit_reachable {
            if let Some(lo) = local_only.get_mut(slot) {
                *lo = true;
            }
            continue;
        }

        // Iterated dominance frontier of `sc.def_blocks`.
        idf_work.clear();
        phi_candidates.clear();
        for &d in &sc.def_blocks {
            if work_mark.get(d as usize).copied() != Some(epoch) {
                if let Some(wm) = work_mark.get_mut(d as usize) {
                    *wm = epoch;
                }
                idf_work.push(d);
            }
        }
        let mut eligible = true;
        while let Some(b) = idf_work.pop() {
            let Some(b_df) = df.get(b as usize) else {
                continue;
            };
            for &y in b_df {
                if idf_mark.get(y as usize).copied() == Some(epoch) {
                    continue;
                }
                if let Some(im) = idf_mark.get_mut(y as usize) {
                    *im = epoch;
                }
                if live_mark.get(y as usize).copied() == Some(epoch) {
                    if forbidden_phi.get(y as usize).copied().unwrap_or(true)
                        || !all_preds_reachable
                            .get(y as usize)
                            .copied()
                            .unwrap_or(false)
                    {
                        eligible = false;
                        break;
                    }
                    phi_candidates.push(y);
                }
                if work_mark.get(y as usize).copied() != Some(epoch) {
                    if let Some(wm) = work_mark.get_mut(y as usize) {
                        *wm = epoch;
                    }
                    idf_work.push(y);
                }
            }
            if !eligible {
                break;
            }
        }

        if eligible
            && !phi_candidates.is_empty()
            && scalar_lanes(m, pointee, 0).is_none_or(|lanes| lanes > MAX_PHI_SCALAR_LANES)
        {
            eligible = false;
        }

        if !eligible {
            if let Some(lo) = local_only.get_mut(slot) {
                *lo = true;
            }
            continue;
        }

        let full_idx = full_vars.len();
        if let Some(fs) = full_slot.get_mut(slot) {
            *fs = Some(full_idx);
        }
        full_vars.push((slot, vid, pointee, init));

        // Sort phi blocks deterministically by layout order and allocate `OpPhi` values.
        phi_candidates.sort_unstable();
        for &pb in &phi_candidates {
            let Some(&bid) = blocks.get(pb as usize) else {
                continue;
            };
            let phi_val = m.new_value(pointee, ValueOrigin::Phi(bid))?;
            if let Some(bp) = block_phis.get_mut(pb as usize) {
                bp.push((full_idx, phi_val));
            }
            report.phis_inserted = report.phis_inserted.saturating_add(1);
        }
    }

    let nf = full_vars.len();
    let has_local = local_only.iter().any(|&x| x);
    if nf == 0 && !has_local {
        return Ok(false);
    }

    // Replacement map for all values (including newly created phi values!).
    let mut replace: Vec<Value> = (0..m.values.len())
        .map(|i| Value::new(u32::try_from(i).unwrap_or(NONE)))
        .collect();
    let mut any_rewrite = false;

    // Newly constructed `Phi` payloads per block `p` (aligned with `block_phis[p]`).
    let mut new_phis: Vec<Vec<Phi>> = block_phis
        .iter()
        .map(|bp| {
            bp.iter()
                .map(|&(_, val)| Phi {
                    result: val,
                    incoming: Vec::new(),
                })
                .collect()
        })
        .collect();

    // Flat dead instruction list `(block_pos, inst_index)` (1 alloc instead of per-block Vecs).
    let mut dead_insts: Vec<(u32, usize)> = Vec::new();

    // Reaching-definition stacks for each `full_vars` entry.
    let mut stacks: Vec<Vec<Value>> = Vec::with_capacity(nf);
    for &(_, _, _, init) in &full_vars {
        let mut s = Vec::new();
        if let Some(cid) = init {
            s.push(m.const_value(cid)?);
        }
        stacks.push(s);
    }

    // Iterative dominator-tree DFS renaming from entry block 0.
    if nf > 0 || has_local {
        // Scratch for `local_only` vars inside one block (allocated only when `has_local`).
        let mut local_cur: Vec<Option<Value>> = if has_local {
            vec![None; nv]
        } else {
            Vec::new()
        };
        let mut local_unread_store: Vec<Option<usize>> = if has_local {
            vec![None; nv]
        } else {
            Vec::new()
        };
        let mut local_touched: Vec<usize> = Vec::new();

        // Explicit DFS frame: `(block_pos, next_child_idx, pushed_mark)` with one flat cleanup stack.
        let mut pushed_stack: Vec<usize> = Vec::new();
        let mut dfs: Vec<(u32, usize, usize)> = Vec::new();
        dfs.push((0, 0, 0));

        while let Some(frame) = dfs.last_mut() {
            let p = frame.0;
            let p_idx = p as usize;
            if frame.1 == 0 {
                // First visit to `p`: push new phis, scan instructions, fill successor phis.
                frame.2 = pushed_stack.len();
                if let Some(bp) = block_phis.get(p_idx) {
                    for &(full_idx, phi_val) in bp {
                        if let Some(st) = stacks.get_mut(full_idx) {
                            st.push(phi_val);
                            pushed_stack.push(full_idx);
                        }
                    }
                }
                let Some(&bid) = blocks.get(p_idx) else {
                    dfs.pop();
                    continue;
                };
                if let Some(blk) = m.blocks.get(bid.index()) {
                    tick(meter, blk.insts.len().saturating_add(1))?;
                    for (inst_idx, node) in blk.insts.iter().enumerate() {
                        match &node.inst {
                            Inst::Load { ptr, .. } => {
                                let Some(slot) = slot_of(*ptr) else {
                                    continue;
                                };
                                if let Some(full_idx) = full_slot.get(slot).copied().flatten() {
                                    let reaching = stacks
                                        .get(full_idx)
                                        .and_then(|st| st.last().copied())
                                        .ok_or_else(|| {
                                            invariant(
                                                "definitely-assigned var missing reaching def",
                                            )
                                        })?;
                                    if let Some(res) = node.result {
                                        if let Some(r) = replace.get_mut(res.index()) {
                                            *r = reaching;
                                        }
                                        any_rewrite = true;
                                    }
                                    dead_insts.push((p, inst_idx));
                                    report.loads_removed = report.loads_removed.saturating_add(1);
                                } else if local_only.get(slot).copied().unwrap_or(false) {
                                    if local_cur.get(slot).and_then(|x| *x).is_none()
                                        && local_unread_store.get(slot).and_then(|x| *x).is_none()
                                    {
                                        local_touched.push(slot);
                                    }
                                    if let Some(prev) = local_cur.get(slot).copied().flatten() {
                                        if let Some(res) = node.result {
                                            if can_replace(m, res, prev) {
                                                if let Some(r) = replace.get_mut(res.index()) {
                                                    *r = prev;
                                                }
                                                any_rewrite = true;
                                                dead_insts.push((p, inst_idx));
                                                report.loads_removed =
                                                    report.loads_removed.saturating_add(1);
                                            }
                                        }
                                    } else if let Some(res) = node.result {
                                        if let Some(c) = local_cur.get_mut(slot) {
                                            *c = Some(res);
                                        }
                                    }
                                    if let Some(us) = local_unread_store.get_mut(slot) {
                                        *us = None;
                                    }
                                }
                            }
                            Inst::Store { ptr, value, .. } => {
                                let Some(slot) = slot_of(*ptr) else {
                                    continue;
                                };
                                let resolved = resolve(&replace, *value);
                                if let Some(full_idx) = full_slot.get(slot).copied().flatten() {
                                    if let Some(st) = stacks.get_mut(full_idx) {
                                        st.push(resolved);
                                        pushed_stack.push(full_idx);
                                    }
                                    dead_insts.push((p, inst_idx));
                                    report.stores_removed = report.stores_removed.saturating_add(1);
                                } else if local_only.get(slot).copied().unwrap_or(false) {
                                    if local_cur.get(slot).and_then(|x| *x).is_none()
                                        && local_unread_store.get(slot).and_then(|x| *x).is_none()
                                    {
                                        local_touched.push(slot);
                                    }
                                    if let Some(old_store) =
                                        local_unread_store.get(slot).copied().flatten()
                                    {
                                        dead_insts.push((p, old_store));
                                        report.stores_removed =
                                            report.stores_removed.saturating_add(1);
                                    }
                                    if let Some(us) = local_unread_store.get_mut(slot) {
                                        *us = Some(inst_idx);
                                    }
                                    if let Some(c) = local_cur.get_mut(slot) {
                                        *c = Some(resolved);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                for slot in local_touched.drain(..) {
                    if let Some(c) = local_cur.get_mut(slot) {
                        *c = None;
                    }
                    if let Some(us) = local_unread_store.get_mut(slot) {
                        *us = None;
                    }
                }
                // Fill incoming edges for newly inserted phis in every distinct successor of `p`.
                for &s in succ.slice(p_idx) {
                    if let (Some(bp), Some(np)) =
                        (block_phis.get(s as usize), new_phis.get_mut(s as usize))
                    {
                        for (&(full_idx, _), phi) in bp.iter().zip(np.iter_mut()) {
                            let reaching = stacks
                                .get(full_idx)
                                .and_then(|st| st.last().copied())
                                .ok_or_else(|| {
                                invariant("definitely-assigned var missing phi incoming")
                            })?;
                            phi.incoming.push((reaching, bid));
                        }
                    }
                }
            }

            let next_child = dom_children.slice(p_idx).get(frame.1).copied();
            if let Some(child) = next_child {
                frame.1 += 1;
                dfs.push((child, 0, 0));
            } else if let Some((_, _, mark)) = dfs.pop() {
                while pushed_stack.len() > mark {
                    if let Some(full_idx) = pushed_stack.pop() {
                        if let Some(st) = stacks.get_mut(full_idx) {
                            st.pop();
                        }
                    }
                }
            }
        }
    }

    // Handle unreachable blocks for `full_vars`: rewrite any load of a promoted var to `OpUndef`
    // in place (keeping its result Value) and delete any store to a promoted var.
    if nf > 0 {
        for (p, &bid) in blocks.iter().enumerate() {
            let p32 = u32::try_from(p).unwrap_or(NONE);
            if dom.is_reachable(p32) {
                continue;
            }
            let Some(blk) = m.blocks.get_mut(bid.index()) else {
                continue;
            };
            for (inst_idx, node) in blk.insts.iter_mut().enumerate() {
                match &node.inst {
                    Inst::Load { ptr, .. } => {
                        if let Some(slot) = slot_of(*ptr) {
                            if full_slot.get(slot).copied().flatten().is_some() {
                                node.inst = Inst::Undef;
                                report.loads_removed = report.loads_removed.saturating_add(1);
                            }
                        }
                    }
                    Inst::Store { ptr, .. } => {
                        if let Some(slot) = slot_of(*ptr) {
                            if full_slot.get(slot).copied().flatten().is_some() {
                                dead_insts.push((p32, inst_idx));
                                report.stores_removed = report.stores_removed.saturating_add(1);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Apply newly created phis and drop dead instructions in every block.
    for (p, &bid) in blocks.iter().enumerate() {
        let Some(blk) = m.blocks.get_mut(bid.index()) else {
            continue;
        };
        if let Some(np) = new_phis.get_mut(p) {
            if !np.is_empty() {
                blk.phis.append(np);
            }
        }
    }
    if !dead_insts.is_empty() {
        dead_insts.sort_unstable();
        dead_insts.dedup();
        let mut scratch: Vec<usize> = Vec::new();
        let mut i = 0usize;
        while let Some(&(p, _)) = dead_insts.get(i) {
            scratch.clear();
            while let Some(&(dp, idx)) = dead_insts.get(i) {
                if dp != p {
                    break;
                }
                scratch.push(idx);
                i += 1;
            }
            if let Some(&bid) = blocks.get(p as usize) {
                if let Some(blk) = m.blocks.get_mut(bid.index()) {
                    drop_indices(&mut blk.insts, &scratch);
                }
            }
        }
    }

    if any_rewrite {
        rewrite_func_operands(m, func, &replace);
    }

    // Mark promoted variables for removal.
    let mut dropped = false;
    for &(_, vid, ..) in &full_vars {
        if let Some(kv) = keep_var.get_mut(vid.index()) {
            *kv = false;
            dropped = true;
            report.vars_eliminated = report.vars_eliminated.saturating_add(1);
        }
    }

    Ok(dropped)
}

// =================================================================================================
// Phase B: Copy propagation, trivial phi collapsing, and bit-exact aggregate/bitcast folding
// =================================================================================================

fn vector_len(m: &TypedModule, v: Value) -> Option<u32> {
    let ty = m.value(v).ok()?.ty;
    match m.types.get(ty).ok()? {
        Type::Vector { len, .. } => Some(u32::from(*len)),
        _ => None,
    }
}

/// Whether `v` is guaranteed to dominate the top of `target_block` (without needing a dominator
/// tree): module-global origins (constants, globals, params, local vars), or a definition in a
/// strictly dominating block when `all_preds_agree` holds on a reachable phi.
fn always_dominates_block(m: &TypedModule, v: Value) -> bool {
    matches!(
        m.values.get(v.index()).map(|d| d.origin),
        Some(
            ValueOrigin::Const(_)
                | ValueOrigin::Global(_)
                | ValueOrigin::Param { .. }
                | ValueOrigin::Var(_)
        )
    )
}

/// Replace lane instructions in place, keeping the existing value index valid.
fn fold_lanes(m: &mut TypedModule, places: &[u32], meter: &mut Meter) -> Result<u32, Error> {
    let mut folded = 0u32;
    for block in 0..m.blocks.len() {
        let Some(count) = m.blocks.get(block).map(|b| b.insts.len()) else {
            continue;
        };
        tick(meter, count)?;
        for at in 0..count {
            let Some(node) = m.blocks.get(block).and_then(|b| b.insts.get(at)) else {
                continue;
            };
            if !matches!(
                node.inst,
                Inst::VectorShuffle { .. } | Inst::CompositeInsert { .. }
            ) {
                continue;
            }
            if let Some(inst) = lanes::fold(m, places, node) {
                if let Some(slot) = m.blocks.get_mut(block).and_then(|b| b.insts.get_mut(at)) {
                    slot.inst = inst;
                    folded = folded.saturating_add(1);
                }
            }
        }
    }
    Ok(folded)
}

/// Run up to [`MAX_FOLD_ROUNDS`] of trivial-phi collapsing, copy propagation, and bit-exact
/// aggregate/bitcast folding over every function of `m`, reusing `places`, `replace`, and
/// `extract_updates` across rounds.
fn fold_and_propagate_all(m: &mut TypedModule, meter: &mut Meter) -> Result<(u32, u32), Error> {
    let nv = m.values.len();
    let mut ledger = 0usize;
    meter.hold::<u32>(&mut ledger, nv)?;
    let places = m.places();
    meter.hold::<Value>(&mut ledger, nv)?;
    let mut replace: Vec<Value> = (0..nv)
        .map(|i| Value::new(u32::try_from(i).unwrap_or(NONE)))
        .collect();
    let mut extract_updates: Vec<(BlockId, usize, Value, Box<[u32]>)> = Vec::new();
    let mut total_folded = match fold_lanes(m, &places, meter) {
        Ok(count) => count,
        Err(e) => {
            meter.release(ledger);
            return Err(e);
        }
    };
    let mut total_shortened = 0u32;

    for round in 0..MAX_FOLD_ROUNDS {
        if round > 0 {
            for (i, r) in replace.iter_mut().enumerate() {
                *r = Value::new(u32::try_from(i).unwrap_or(NONE));
            }
            extract_updates.clear();
        }
        let mut folded = 0u32;
        let mut shortened = 0u32;

        for fi in 0..m.functions.len() {
            let Some(f) = m.functions.get(fi) else {
                continue;
            };
            let blocks = f.blocks.as_slice();
            let has_phis = blocks.iter().any(|b| {
                m.blocks
                    .get(b.index())
                    .is_some_and(|blk| !blk.phis.is_empty())
            });

            let mut fn_ledger = 0usize;
            let (bpos, dom_pair) = if has_phis {
                let mut bpos: Vec<(BlockId, u32)> = blocks
                    .iter()
                    .enumerate()
                    .map(|(i, b)| (*b, u32::try_from(i).unwrap_or(NONE)))
                    .collect();
                bpos.sort_unstable_by_key(|(b, _)| *b);
                let pos_of = |b: BlockId| -> Result<u32, Error> {
                    bpos.binary_search_by_key(&b, |(k, _)| *k)
                        .ok()
                        .and_then(|i| bpos.get(i))
                        .map(|(_, p)| *p)
                        .ok_or_else(|| invariant("block not in function"))
                };
                let (succ, _) =
                    match build_cfg_adj(m, blocks, &pos_of, false, None, meter, &mut fn_ledger) {
                        Ok(v) => v,
                        Err(e) => {
                            meter.release(fn_ledger);
                            meter.release(ledger);
                            return Err(e);
                        }
                    };
                let g = FnGraph { succ: &succ };
                let cfg = match Cfg::build(&g, meter) {
                    Ok(c) => c,
                    Err(e) => {
                        meter.release(fn_ledger);
                        meter.release(ledger);
                        return Err(e.into());
                    }
                };
                let dom = match DomTree::compute(&cfg, meter) {
                    Ok(d) => d,
                    Err(e) => {
                        meter.release(cfg.ledger_bytes());
                        meter.release(fn_ledger);
                        meter.release(ledger);
                        return Err(e.into());
                    }
                };
                (bpos, Some((cfg, dom)))
            } else {
                (Vec::new(), None)
            };

            let pos_of_opt = |b: BlockId| -> Option<u32> {
                bpos.binary_search_by_key(&b, |(k, _)| *k)
                    .ok()
                    .and_then(|i| bpos.get(i))
                    .map(|(_, p)| *p)
            };

            for (p_idx, &bid) in blocks.iter().enumerate() {
                let p32 = u32::try_from(p_idx).unwrap_or(NONE);
                let Some(blk) = m.blocks.get(bid.index()) else {
                    continue;
                };
                if let Err(e) = tick(
                    meter,
                    blk.insts
                        .len()
                        .saturating_add(blk.phis.len())
                        .saturating_add(1),
                ) {
                    if let Some((cfg, dom)) = dom_pair {
                        meter.release(dom.ledger_bytes());
                        meter.release(cfg.ledger_bytes());
                    }
                    meter.release(fn_ledger);
                    meter.release(ledger);
                    return Err(e);
                }

                // 1) Trivial `OpPhi` collapsing: all non-self incoming values equal one dominating value.
                if let Some((_, ref dom)) = dom_pair {
                    if dom.is_reachable(p32) {
                        for phi in &blk.phis {
                            let mut sole: Option<Value> = None;
                            let mut trivial = true;
                            for &(v, _) in &phi.incoming {
                                let rv = resolve(&replace, v);
                                if rv == phi.result {
                                    continue;
                                }
                                match sole {
                                    None => sole = Some(rv),
                                    Some(prev) if prev == rv => {}
                                    Some(_) => {
                                        trivial = false;
                                        break;
                                    }
                                }
                            }
                            if trivial {
                                if let Some(target) = sole {
                                    let dominates = always_dominates_block(m, target)
                                        || match m.values.get(target.index()).map(|d| d.origin) {
                                            Some(ValueOrigin::Inst(d) | ValueOrigin::Phi(d)) => {
                                                pos_of_opt(d).is_some_and(|dp| {
                                                    dp != p32 && dom.strictly_dominates(dp, p32)
                                                })
                                            }
                                            _ => false,
                                        };
                                    if dominates && can_replace(m, phi.result, target) {
                                        if let Some(r) = replace.get_mut(phi.result.index()) {
                                            *r = target;
                                        }
                                        folded = folded.saturating_add(1);
                                    }
                                }
                            }
                        }
                    }
                }

                // 2) Instruction folding & copy propagation.
                for (inst_idx, node) in blk.insts.iter().enumerate() {
                    let Some(res) = node.result else {
                        continue;
                    };
                    match &node.inst {
                        Inst::Unary {
                            op: UnOp::CopyObject,
                            a,
                        } => {
                            let ra = resolve(&replace, *a);
                            if can_replace(m, res, ra) {
                                if let Some(r) = replace.get_mut(res.index()) {
                                    *r = ra;
                                }
                                folded = folded.saturating_add(1);
                            }
                        }
                        Inst::Convert {
                            op: ConvOp::Bitcast,
                            a,
                            ..
                        } => {
                            let ra = resolve(&replace, *a);
                            if can_replace(m, res, ra) {
                                if let Some(r) = replace.get_mut(res.index()) {
                                    *r = ra;
                                }
                                folded = folded.saturating_add(1);
                            } else if let Some(inner_node) = m.placed(&places, ra) {
                                if let Inst::Convert {
                                    op: ConvOp::Bitcast,
                                    a: inner_a,
                                    ..
                                } = inner_node.inst
                                {
                                    let rinner = resolve(&replace, inner_a);
                                    if can_replace(m, res, rinner) {
                                        if let Some(r) = replace.get_mut(res.index()) {
                                            *r = rinner;
                                        }
                                        folded = folded.saturating_add(1);
                                    }
                                }
                            }
                        }
                        Inst::VectorShuffle { a, b, components } => {
                            let ra = resolve(&replace, *a);
                            let rb = resolve(&replace, *b);
                            if let Some(target) =
                                fold_vector_shuffle(m, &places, &replace, res, ra, rb, components)
                            {
                                if let Some(r) = replace.get_mut(res.index()) {
                                    *r = target;
                                }
                                folded = folded.saturating_add(1);
                            }
                        }
                        Inst::CompositeConstruct { parts } => {
                            if let Some(target) =
                                fold_identity_construct(m, &places, &replace, res, parts)
                            {
                                if let Some(r) = replace.get_mut(res.index()) {
                                    *r = target;
                                }
                                folded = folded.saturating_add(1);
                            }
                        }
                        Inst::CompositeExtract { composite, indices } => {
                            let rcomp = resolve(&replace, *composite);
                            match fold_composite_extract(m, &places, &replace, res, rcomp, indices)
                            {
                                ExtractFold::Value(target) => {
                                    if let Some(r) = replace.get_mut(res.index()) {
                                        *r = target;
                                    }
                                    folded = folded.saturating_add(1);
                                }
                                ExtractFold::Shortened(new_comp, new_idx) => {
                                    extract_updates.push((bid, inst_idx, new_comp, new_idx));
                                    shortened = shortened.saturating_add(1);
                                }
                                ExtractFold::None => {}
                            }
                        }
                        _ => {}
                    }
                }
            }

            if let Some((cfg, dom)) = dom_pair {
                meter.release(dom.ledger_bytes());
                meter.release(cfg.ledger_bytes());
            }
            meter.release(fn_ledger);
        }

        // Apply in-place `CompositeExtract` shortenings.
        for (bid, inst_idx, new_comp, new_idx) in extract_updates.drain(..) {
            if let Some(node) = m
                .blocks
                .get_mut(bid.index())
                .and_then(|b| b.insts.get_mut(inst_idx))
            {
                node.inst = Inst::CompositeExtract {
                    composite: resolve(&replace, new_comp),
                    indices: new_idx,
                };
            }
        }

        // Rewrite all operands if anything folded.
        if folded > 0 {
            for fi in 0..m.functions.len() {
                let func = FuncId::new(u32::try_from(fi).unwrap_or(NONE));
                rewrite_func_operands(m, func, &replace);
            }
        }

        total_folded = total_folded.saturating_add(folded);
        total_shortened = total_shortened.saturating_add(shortened);
        if folded == 0 && shortened == 0 {
            break;
        }
    }

    meter.release(ledger);
    Ok((total_folded, total_shortened))
}

/// Checks whether `OpVectorShuffle(ra, rb, components)` is an identity on `ra`, `rb`, or (through
/// one level of single-input shuffle) an input vector of `ra` or `rb`.
fn fold_vector_shuffle(
    m: &TypedModule,
    places: &[u32],
    replace: &[Value],
    res: Value,
    ra: Value,
    rb: Value,
    components: &[u32],
) -> Option<Value> {
    let len_a = vector_len(m, ra)?;
    let len_b = vector_len(m, rb)?;
    let len_r = u32::try_from(components.len()).ok()?;

    if len_r == len_a
        && components
            .iter()
            .enumerate()
            .all(|(i, &c)| u32::try_from(i).ok() == Some(c))
        && can_replace(m, res, ra)
    {
        return Some(ra);
    }
    if len_r == len_b
        && components
            .iter()
            .enumerate()
            .all(|(i, &c)| u32::try_from(i).ok().and_then(|k| k.checked_add(len_a)) == Some(c))
        && can_replace(m, res, rb)
    {
        return Some(rb);
    }

    // If all lanes come from `ra` and `ra` is itself a `VectorShuffle(xa, xb, xc)`, check if
    // composing the two shuffles collapses to identity on `xa` or `xb`.
    let from_a = components.iter().all(|&c| c < len_a);
    let from_b = !from_a && components.iter().all(|&c| c >= len_a && c - len_a < len_b);
    let (src, base_offset) = if from_a {
        (ra, 0u32)
    } else if from_b {
        (rb, len_a)
    } else {
        return None;
    };
    if m.non_uniform.contains(&src) {
        return None;
    }
    let Inst::VectorShuffle {
        a: xa,
        b: xb,
        components: xc,
    } = &m.placed(places, src)?.inst
    else {
        return None;
    };
    let rxa = resolve(replace, *xa);
    let rxb = resolve(replace, *xb);
    let len_xa = vector_len(m, rxa)?;
    let len_xb = vector_len(m, rxb)?;

    if len_r == len_xa
        && components
            .iter()
            .enumerate()
            .all(|(i, &c)| xc.get((c - base_offset) as usize).copied() == u32::try_from(i).ok())
        && can_replace(m, res, rxa)
    {
        return Some(rxa);
    }
    if len_r == len_xb
        && components.iter().enumerate().all(|(i, &c)| {
            xc.get((c - base_offset) as usize).copied()
                == u32::try_from(i).ok().and_then(|k| k.checked_add(len_xa))
        })
        && can_replace(m, res, rxb)
    {
        return Some(rxb);
    }
    None
}

/// Checks whether `OpCompositeConstruct(parts)` reconstructs one existing composite `src`
/// unchanged: `parts[k] == OpCompositeExtract(src, [k])` for all `0..parts.len()` with identical
/// `TypeId`.
fn fold_identity_construct(
    m: &TypedModule,
    places: &[u32],
    replace: &[Value],
    res: Value,
    parts: &[Value],
) -> Option<Value> {
    if parts.is_empty() {
        return None;
    }
    let mut src: Option<Value> = None;
    for (k, &part) in parts.iter().enumerate() {
        let rp = resolve(replace, part);
        let Inst::CompositeExtract { composite, indices } = &m.placed(places, rp)?.inst else {
            return None;
        };
        if indices.len() != 1 || indices.first().copied() != u32::try_from(k).ok() {
            return None;
        }
        let rcomp = resolve(replace, *composite);
        match src {
            None => src = Some(rcomp),
            Some(prev) if prev == rcomp => {}
            Some(_) => return None,
        }
    }
    let src = src?;
    can_replace(m, res, src).then_some(src)
}

enum ExtractFold {
    None,
    Value(Value),
    Shortened(Value, Box<[u32]>),
}

/// Stack-backed index path for `fold_composite_extract` (zero heap allocations for all common
/// composite extract depths `<= 4`).
enum IdxBuf {
    Inline {
        data: [u32; 4],
        start: usize,
        len: usize,
    },
    Heap(Vec<u32>),
}

impl IdxBuf {
    fn from_slice(s: &[u32]) -> Self {
        if s.len() <= 4 {
            let mut data = [0u32; 4];
            for (dst, &v) in data.iter_mut().zip(s.iter()) {
                *dst = v;
            }
            Self::Inline {
                data,
                start: 0,
                len: s.len(),
            }
        } else {
            Self::Heap(s.to_vec())
        }
    }

    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { data, start, len } => data.get(*start..*start + *len).unwrap_or(&[]),
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(v) => v.len(),
        }
    }

    fn first(&self) -> Option<u32> {
        self.as_slice().first().copied()
    }

    fn drop_prefix(&mut self, n: usize) {
        match self {
            Self::Inline { start, len, .. } => {
                let d = n.min(*len);
                *start += d;
                *len -= d;
            }
            Self::Heap(v) => {
                let d = n.min(v.len());
                v.drain(..d);
            }
        }
    }

    fn set_single(&mut self, idx: u32) {
        match self {
            Self::Inline { data, start, len } => {
                data[0] = idx;
                *start = 0;
                *len = 1;
            }
            Self::Heap(v) => {
                v.clear();
                v.push(idx);
            }
        }
    }

    fn into_boxed_slice(self) -> Box<[u32]> {
        match self {
            Self::Inline { data, start, len } => data.get(start..start + len).unwrap_or(&[]).into(),
            Self::Heap(v) => v.into_boxed_slice(),
        }
    }
}

/// Walks `OpCompositeExtract(cur_comp, cur_idx)` through `OpCompositeConstruct`,
/// `OpCompositeInsert`, `OpVectorShuffle`, `OpCopyObject`, and plain composite constants.
fn fold_composite_extract(
    m: &TypedModule,
    places: &[u32],
    replace: &[Value],
    res: Value,
    orig_comp: Value,
    orig_indices: &[u32],
) -> ExtractFold {
    if orig_indices.is_empty() {
        return ExtractFold::None;
    }
    let mut cur_comp = orig_comp;
    let mut cur_idx = IdxBuf::from_slice(orig_indices);
    let mut stepped = false;

    for _ in 0..MAX_EXTRACT_DEPTH {
        if cur_idx.is_empty() {
            break;
        }
        let Some(first_idx) = cur_idx.first() else {
            break;
        };
        // Plain constant composite extraction (zero new constants allocated).
        if let Some(ValueOrigin::Const(cid)) = m.values.get(cur_comp.index()).map(|d| d.origin) {
            if let Ok(cdef) = m.consts.get(cid) {
                if let ConstKind::Plain(Constant::Composite { parts, .. }) = &cdef.kind {
                    if let Some(&part_cid) = parts.get(first_idx as usize) {
                        if let Ok(part_val) = m.const_value(part_cid) {
                            if cur_idx.len() == 1 {
                                if can_replace(m, res, part_val) {
                                    return ExtractFold::Value(part_val);
                                }
                                break;
                            }
                            cur_comp = part_val;
                            cur_idx.drop_prefix(1);
                            stepped = true;
                            continue;
                        }
                    }
                }
            }
            break;
        }

        let Some(def_node) = m.placed(places, cur_comp) else {
            break;
        };
        match &def_node.inst {
            Inst::Unary {
                op: UnOp::CopyObject,
                a,
            } => {
                let next = resolve(replace, *a);
                if m.non_uniform.contains(&cur_comp) && !m.non_uniform.contains(&next) {
                    break;
                }
                cur_comp = next;
                stepped = true;
            }
            Inst::CompositeConstruct { parts } => {
                let Ok(comp_ty) = m.value(cur_comp).and_then(|d| m.types.get(d.ty)) else {
                    break;
                };
                match comp_ty {
                    Type::Vector { .. } if cur_idx.len() == 1 => {
                        let mut offset = 0u32;
                        let mut found = None;
                        for &part in parts.iter() {
                            let rp = resolve(replace, part);
                            let width = vector_len(m, rp).unwrap_or(1);
                            if first_idx >= offset && first_idx < offset.saturating_add(width) {
                                found = Some((rp, width, first_idx - offset));
                                break;
                            }
                            offset = offset.saturating_add(width);
                        }
                        let Some((part_val, width, local_idx)) = found else {
                            break;
                        };
                        if m.non_uniform.contains(&cur_comp) && !m.non_uniform.contains(&part_val) {
                            break;
                        }
                        if width == 1 {
                            if can_replace(m, res, part_val) {
                                return ExtractFold::Value(part_val);
                            }
                            break;
                        }
                        cur_comp = part_val;
                        cur_idx.set_single(local_idx);
                        stepped = true;
                    }
                    Type::Struct { .. } | Type::Array { .. } | Type::Matrix { .. } => {
                        let Some(&part) = parts.get(first_idx as usize) else {
                            break;
                        };
                        let rp = resolve(replace, part);
                        if m.non_uniform.contains(&cur_comp) && !m.non_uniform.contains(&rp) {
                            break;
                        }
                        if cur_idx.len() == 1 {
                            if can_replace(m, res, rp) {
                                return ExtractFold::Value(rp);
                            }
                            break;
                        }
                        cur_comp = rp;
                        cur_idx.drop_prefix(1);
                        stepped = true;
                    }
                    _ => break,
                }
            }
            Inst::CompositeInsert {
                object,
                composite: base,
                indices: ins_idx,
            } => {
                if cur_idx.as_slice() == ins_idx.as_ref() {
                    let obj = resolve(replace, *object);
                    if can_replace(m, res, obj) {
                        return ExtractFold::Value(obj);
                    }
                    break;
                }
                if cur_idx.len() > ins_idx.len() && cur_idx.as_slice().starts_with(ins_idx) {
                    let obj = resolve(replace, *object);
                    if m.non_uniform.contains(&cur_comp) && !m.non_uniform.contains(&obj) {
                        break;
                    }
                    cur_comp = obj;
                    cur_idx.drop_prefix(ins_idx.len());
                    stepped = true;
                } else if cur_idx
                    .as_slice()
                    .iter()
                    .zip(ins_idx.iter())
                    .any(|(a, b)| a != b)
                {
                    let rb = resolve(replace, *base);
                    if m.non_uniform.contains(&cur_comp) && !m.non_uniform.contains(&rb) {
                        break;
                    }
                    cur_comp = rb;
                    stepped = true;
                } else {
                    break;
                }
            }
            Inst::VectorShuffle { a, b, components } if cur_idx.len() == 1 => {
                let Some(&lane) = components.get(first_idx as usize) else {
                    break;
                };
                let ra = resolve(replace, *a);
                let rb = resolve(replace, *b);
                let (Some(len_a), Some(len_b)) = (vector_len(m, ra), vector_len(m, rb)) else {
                    break;
                };
                if lane < len_a {
                    if m.non_uniform.contains(&cur_comp) && !m.non_uniform.contains(&ra) {
                        break;
                    }
                    cur_comp = ra;
                    cur_idx.set_single(lane);
                    stepped = true;
                } else if lane - len_a < len_b {
                    if m.non_uniform.contains(&cur_comp) && !m.non_uniform.contains(&rb) {
                        break;
                    }
                    cur_comp = rb;
                    cur_idx.set_single(lane - len_a);
                    stepped = true;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }

    if stepped && (cur_comp != orig_comp || cur_idx.as_slice() != orig_indices) {
        ExtractFold::Shortened(cur_comp, cur_idx.into_boxed_slice())
    } else {
        ExtractFold::None
    }
}

// =================================================================================================
// Phase C follow-up: Sweep non-escaping `Function` variables left with zero loads after DCE
// =================================================================================================

fn sweep_write_only_vars(
    m: &mut TypedModule,
    report: &mut SimplifyReport,
    meter: &mut Meter,
) -> Result<u32, Error> {
    if m.vars.is_empty() {
        return Ok(0);
    }
    let protected: BTreeSet<VarId> = m.loops.iter().filter_map(|l| l.exit_sel).collect();
    let mut keep_var = vec![true; m.vars.len()];
    let mut swept = 0u32;

    let mut ledger = 0usize;
    meter.hold::<u32>(&mut ledger, m.values.len())?;
    let mut var_slots = vec![NONE; m.values.len()];

    for fi in 0..m.functions.len() {
        let Some(f) = m.functions.get(fi) else {
            continue;
        };
        if f.vars.is_empty() {
            continue;
        }
        let blocks = f.blocks.clone();
        let func_vars = f.vars.clone();
        let nv = func_vars.len();
        let mut ptrs = Vec::with_capacity(nv);
        let mut alive = vec![false; nv];
        for (slot, &vid) in func_vars.iter().enumerate() {
            let Some(lv) = m.vars.get(vid.index()) else {
                continue;
            };
            ptrs.push((vid, lv.value));
            if let Some(s) = var_slots.get_mut(lv.value.index()) {
                *s = u32::try_from(slot).unwrap_or(NONE);
            }
            if protected.contains(&vid) {
                if let Some(a) = alive.get_mut(slot) {
                    *a = true;
                }
            }
        }
        let slot_of = |v: Value| -> Option<usize> {
            var_slots
                .get(v.index())
                .copied()
                .filter(|&s| s != NONE)
                .map(|s| s as usize)
        };
        let mark_alive = |alive: &mut [bool], v: Value| {
            if let Some(a) = slot_of(v).and_then(|s| alive.get_mut(s)) {
                *a = true;
            }
        };

        for &bid in &blocks {
            let Some(blk) = m.blocks.get(bid.index()) else {
                continue;
            };
            tick(meter, blk.insts.len().saturating_add(1))?;
            for phi in &blk.phis {
                for &(v, _) in &phi.incoming {
                    mark_alive(&mut alive, v);
                }
            }
            for node in &blk.insts {
                match &node.inst {
                    Inst::Store { ptr, value, access } => {
                        mark_alive(&mut alive, *value);
                        if access.volatile || access.make_available.is_some() {
                            mark_alive(&mut alive, *ptr);
                        }
                    }
                    other => other.for_each_value(|v| mark_alive(&mut alive, v)),
                }
            }
            blk.term.for_each_value(|v| mark_alive(&mut alive, v));
        }

        if alive.iter().any(|&a| !a) {
            for &bid in &blocks {
                let Some(blk) = m.blocks.get_mut(bid.index()) else {
                    continue;
                };
                let before = blk.insts.len();
                blk.insts.retain(|node| {
                    if let Inst::Store { ptr, .. } = &node.inst {
                        if let Some(slot) = slot_of(*ptr) {
                            if !alive.get(slot).copied().unwrap_or(true) {
                                return false;
                            }
                        }
                    }
                    true
                });
                let gone = before.saturating_sub(blk.insts.len());
                report.stores_removed = report
                    .stores_removed
                    .saturating_add(u32::try_from(gone).unwrap_or(u32::MAX));
            }
            for (slot, &(vid, _)) in ptrs.iter().enumerate() {
                if !alive.get(slot).copied().unwrap_or(true) {
                    if let Some(kv) = keep_var.get_mut(vid.index()) {
                        *kv = false;
                        swept = swept.saturating_add(1);
                        report.vars_eliminated = report.vars_eliminated.saturating_add(1);
                    }
                }
            }
        }

        for &(_, ptr) in &ptrs {
            if let Some(s) = var_slots.get_mut(ptr.index()) {
                *s = NONE;
            }
        }
    }

    meter.release(ledger);
    if swept > 0 {
        let keep_func = vec![true; m.functions.len()];
        let keep_block = vec![true; m.blocks.len()];
        m.drop_ids(&keep_func, &keep_block, &keep_var);
    }
    Ok(swept)
}

// =================================================================================================
// Post-roll pass: Dominator-Tree GVN, Immutable-Load CSE, and Bit-Exact Int/Bool Algebraic Folding
// =================================================================================================

/// Run bit-exact post-roll/post-share optimization on `m`:
/// - Bit-exact integer/boolean algebraic & existing-constant folding (zero FP rounding/NaN/denormal
///   changes; preserves `is_misread_64bit_const`, `NonUniform`, and `NoContraction`).
/// - Register-pressure-safe dominator-tree GVN & immutable-load CSE (`UniformConstant`, `Input`
///   excluding `BuiltIn::HelperInvocation`, `PushConstant`, `Uniform`): full dominator scope for
///   handles/pointers/immutable loads/extracts, bounded scope (`same loop` & `dom_depth_diff <= 4`)
///   for general pure ALU expressions.
/// - Follow-up copy/phi/composite/shuffle/bitcast folding and cascade DCE.
///
/// Runs after `roll_entry`, `hoist_uniform_loads`, and `share_image_loads`, and before
/// `sink_block_loads` and `end_dead_carries`.
pub fn simplify_post_roll(m: &mut TypedModule, meter: &mut Meter) -> Result<PostRollReport, Error> {
    let mut report = PostRollReport::default();
    if m.functions.iter().any(|f| !f.vars.is_empty()) {
        // Rebuild CFG and dominance after rolling. Use the same restrictions on loop
        // selectors, forbidden phis, volatile accesses and unreachable definitions.
        let mut vars = SimplifyReport::default();
        promote_and_forward_vars(m, &mut vars, meter)?;
        if vars.vars_eliminated > 0 || vars.loads_removed > 0 || vars.stores_removed > 0 {
            let (folded, shortened) = fold_and_propagate_all(m, meter)?;
            report.values_folded = folded;
            report.extracts_shortened = shortened;
            crate::spirv::dead::remove_dead_keeping(m, &[], meter)?;
        }
    }

    let mut const_ledger = 0usize;
    let const_lookup = build_plain_const_lookup(m, meter, &mut const_ledger)?;

    for round in 0..MAX_POST_ROLL_ROUNDS {
        // `places` and `replace` are shared across all functions in one round (operands are
        // rewritten in place without changing instruction positions).
        let nv = m.values.len();
        let mut round_ledger = 0usize;
        if let Err(e) = meter.hold::<u32>(&mut round_ledger, nv) {
            drop(const_lookup);
            meter.release(const_ledger);
            return Err(e.into());
        }
        let places = m.places();
        if let Err(e) = meter.hold::<Value>(&mut round_ledger, nv) {
            meter.release(round_ledger);
            drop(const_lookup);
            meter.release(const_ledger);
            return Err(e.into());
        }
        let mut replace: Vec<Value> = (0..nv)
            .map(|i| Value::new(u32::try_from(i).unwrap_or(NONE)))
            .collect();

        let mut round_gvn = 0u32;
        let mut round_loads = 0u32;
        let mut round_alg = 0u32;

        for fi in 0..m.functions.len() {
            if fi > 0 && (round_gvn > 0 || round_loads > 0 || round_alg > 0) {
                for (i, r) in replace.iter_mut().enumerate() {
                    *r = Value::new(u32::try_from(i).unwrap_or(NONE));
                }
            }
            let func = FuncId::new(u32::try_from(fi).map_err(|_| invariant("function count"))?);
            let mut ledger = 0usize;
            let res = gvn_function(
                m,
                func,
                &places,
                &mut replace,
                &const_lookup,
                meter,
                &mut ledger,
            );
            meter.release(ledger);
            match res {
                Ok((g, l, a)) => {
                    round_gvn = round_gvn.saturating_add(g);
                    round_loads = round_loads.saturating_add(l);
                    round_alg = round_alg.saturating_add(a);
                }
                Err(e) => {
                    meter.release(round_ledger);
                    drop(const_lookup);
                    meter.release(const_ledger);
                    return Err(e);
                }
            }
        }
        drop(replace);
        drop(places);
        meter.release(round_ledger);

        report.gvn_eliminated = report.gvn_eliminated.saturating_add(round_gvn);
        report.immutable_loads_cse = report.immutable_loads_cse.saturating_add(round_loads);
        report.algebraic_folded = report.algebraic_folded.saturating_add(round_alg);

        let mut round_folded = 0u32;
        let mut round_shortened = 0u32;
        if round_gvn > 0 || round_loads > 0 || round_alg > 0 {
            let (f, s) = match fold_and_propagate_all(m, meter) {
                Ok(v) => v,
                Err(e) => {
                    drop(const_lookup);
                    meter.release(const_ledger);
                    return Err(e);
                }
            };
            round_folded = f;
            round_shortened = s;
            report.values_folded = report.values_folded.saturating_add(round_folded);
            report.extracts_shortened = report.extracts_shortened.saturating_add(round_shortened);
            if let Err(e) = crate::spirv::dead::remove_dead_keeping(m, &[], meter) {
                drop(const_lookup);
                meter.release(const_ledger);
                return Err(e);
            }
        }

        if round + 1 == MAX_POST_ROLL_ROUNDS
            || (round_gvn == 0
                && round_loads == 0
                && round_alg == 0
                && round_folded == 0
                && round_shortened == 0)
        {
            break;
        }
    }

    drop(const_lookup);
    meter.release(const_ledger);
    Ok(report)
}

/// Compact sorted lookup table `(type_index, bits) -> first declared plain constant Value`.
/// Built in a single heap allocation and queried via binary search (zero HashMap reallocs).
struct PlainConstTable {
    entries: Vec<((u32, u64), u32, Value)>,
}

impl PlainConstTable {
    fn get(&self, ty: TypeId, bits: u64) -> Option<Value> {
        let key = (u32::try_from(ty.index()).ok()?, bits);
        self.entries
            .binary_search_by_key(&key, |&(k, _, _)| k)
            .ok()
            .and_then(|i| self.entries.get(i))
            .map(|&(_, _, v)| v)
    }
}

/// Maps `(scalar_type_id, bits)` -> existing declared plain constant `Value` for `Bool` and `Int`
/// scalars. Only already-declared plain constants are indexed so folding never mutates `m.decls`.
fn build_plain_const_lookup(
    m: &TypedModule,
    meter: &mut Meter,
    ledger: &mut usize,
) -> Result<PlainConstTable, Error> {
    let mut count = 0usize;
    for decl in &m.decls {
        let Decl::Const(cid) = *decl else {
            continue;
        };
        let Ok(cdef) = m.consts.get(cid) else {
            continue;
        };
        let is_scalar = match &cdef.kind {
            ConstKind::Plain(Constant::Scalar { ty, .. } | Constant::Null { ty }) => {
                matches!(m.types.get(*ty), Ok(Type::Bool | Type::Int { .. }))
            }
            _ => false,
        };
        if is_scalar && m.const_value(cid).is_ok() {
            count += 1;
        }
    }
    if count == 0 {
        return Ok(PlainConstTable {
            entries: Vec::new(),
        });
    }
    meter.hold::<((u32, u64), u32, Value)>(ledger, count)?;
    let mut entries = Vec::with_capacity(count);
    for (decl_idx, decl) in m.decls.iter().enumerate() {
        let Decl::Const(cid) = *decl else {
            continue;
        };
        let Ok(cdef) = m.consts.get(cid) else {
            continue;
        };
        let Ok(val) = m.const_value(cid) else {
            continue;
        };
        let key = match &cdef.kind {
            ConstKind::Plain(Constant::Scalar { ty, bits })
                if matches!(m.types.get(*ty), Ok(Type::Bool | Type::Int { .. })) =>
            {
                let Ok(ti) = u32::try_from(ty.index()) else {
                    continue;
                };
                (ti, bits.0)
            }
            ConstKind::Plain(Constant::Null { ty })
                if matches!(m.types.get(*ty), Ok(Type::Bool | Type::Int { .. })) =>
            {
                let Ok(ti) = u32::try_from(ty.index()) else {
                    continue;
                };
                (ti, 0u64)
            }
            _ => continue,
        };
        entries.push((key, u32::try_from(decl_idx).unwrap_or(u32::MAX), val));
    }
    entries.sort_unstable_by_key(|&(k, idx, _)| (k, idx));
    entries.dedup_by_key(|e| e.0);
    Ok(PlainConstTable { entries })
}

fn int_width_mask(width: u8) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

fn sign_extend(bits: u64, width: u8) -> i64 {
    let shift = 64u32.saturating_sub(u32::from(width));
    ((bits << shift) as i64) >> shift
}

/// Extracts plain scalar integer or boolean bits (never specialization constants).
fn plain_scalar_bits(m: &TypedModule, v: Value) -> Option<(TypeId, u64)> {
    let ValueOrigin::Const(cid) = m.values.get(v.index())?.origin else {
        return None;
    };
    let cdef = m.consts.get(cid).ok()?;
    match &cdef.kind {
        ConstKind::Plain(Constant::Scalar { ty, bits }) => {
            matches!(m.types.get(*ty), Ok(Type::Bool | Type::Int { .. })).then_some((*ty, bits.0))
        }
        ConstKind::Plain(Constant::Null { ty }) => {
            matches!(m.types.get(*ty), Ok(Type::Bool | Type::Int { .. })).then_some((*ty, 0u64))
        }
        _ => None,
    }
}

/// Returns `(elem_width, is_bool)` if `ty` is a `Bool`, `Int`, or vector of `Bool`/`Int`.
fn int_or_bool_shape(m: &TypedModule, ty: TypeId) -> Option<(u8, bool)> {
    match m.types.get(ty).ok()? {
        Type::Bool => Some((1, true)),
        Type::Int { width, .. } => Some((*width, false)),
        Type::Vector { elem, .. } => match m.types.get(*elem).ok()? {
            Type::Bool => Some((1, true)),
            Type::Int { width, .. } => Some((*width, false)),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `v` is a plain scalar or vector constant whose every lane equals `expected_bits` (in
/// `Bool` or `Int` type). Never matches specialization constants.
fn is_plain_splat_bits(m: &TypedModule, v: Value, expected_bits: u64) -> bool {
    let Some(ValueOrigin::Const(cid)) = m.values.get(v.index()).map(|d| d.origin) else {
        return false;
    };
    is_plain_const_splat_bits(m, cid, expected_bits, 0)
}

fn is_plain_const_splat_bits(
    m: &TypedModule,
    cid: crate::spirv::ids::ConstId,
    expected_bits: u64,
    depth: u32,
) -> bool {
    if depth > 4 {
        return false;
    }
    let Ok(cdef) = m.consts.get(cid) else {
        return false;
    };
    match &cdef.kind {
        ConstKind::Plain(Constant::Scalar { ty, bits }) => {
            matches!(m.types.get(*ty), Ok(Type::Bool | Type::Int { .. })) && bits.0 == expected_bits
        }
        ConstKind::Plain(Constant::Null { ty }) => {
            int_or_bool_shape(m, *ty).is_some() && expected_bits == 0
        }
        ConstKind::Plain(Constant::Composite { ty, parts }) => {
            matches!(m.types.get(*ty), Ok(Type::Vector { .. }))
                && int_or_bool_shape(m, *ty).is_some()
                && !parts.is_empty()
                && parts
                    .iter()
                    .all(|&p| is_plain_const_splat_bits(m, p, expected_bits, depth + 1))
        }
        _ => false,
    }
}

/// Bit-exact integer/boolean algebraic & existing-constant simplification (zero floating-point
/// rounding, NaN payload, signed-zero, or denormal transformations).
fn fold_bit_exact_alg(
    m: &TypedModule,
    places: &[u32],
    replace: &[Value],
    consts: &PlainConstTable,
    res: Value,
    inst: &Inst,
) -> Option<Value> {
    let res_ty = m.value(res).ok()?.ty;
    let candidate = match inst {
        Inst::Select { cond, t, f } => {
            let rc = resolve(replace, *cond);
            let rt = resolve(replace, *t);
            let rf = resolve(replace, *f);
            if rt == rf || is_plain_splat_bits(m, rc, 1) {
                Some(rt)
            } else if is_plain_splat_bits(m, rc, 0) {
                Some(rf)
            } else {
                None
            }
        }
        Inst::Unary { op, a } => {
            let ra = resolve(replace, *a);
            match op {
                UnOp::CopyObject => Some(ra),
                UnOp::LogicalNot | UnOp::Not | UnOp::SNegate => {
                    // Double involution: !!x -> x, ~~x -> x, -(-x) -> x (exact two's complement).
                    if let Some(inner) = m.placed(places, ra) {
                        if let Inst::Unary {
                            op: inner_op,
                            a: inner_a,
                        } = inner.inst
                        {
                            if inner_op == *op && !m.non_uniform.contains(&ra) {
                                let ria = resolve(replace, inner_a);
                                if can_replace(m, res, ria) {
                                    return Some(ria);
                                }
                            }
                        }
                    }
                    // Plain scalar constant fold (reusing existing constant only).
                    let (ty, bits) = plain_scalar_bits(m, ra)?;
                    let folded = match (op, m.types.get(ty).ok()?) {
                        (UnOp::LogicalNot, Type::Bool) => u64::from(bits == 0),
                        (UnOp::Not, Type::Int { width, .. }) => (!bits) & int_width_mask(*width),
                        (UnOp::SNegate, Type::Int { width, .. }) => {
                            bits.wrapping_neg() & int_width_mask(*width)
                        }
                        _ => return None,
                    };
                    consts.get(res_ty, folded)
                }
                _ => None,
            }
        }
        Inst::Convert {
            op: ConvOp::UConvert | ConvOp::SConvert,
            a,
            ..
        } => {
            let ra = resolve(replace, *a);
            (m.value(ra).ok()?.ty == res_ty).then_some(ra)
        }
        Inst::Binary { op, a, b, .. } => {
            let ra = resolve(replace, *a);
            let rb = resolve(replace, *b);
            let a_ty = m.value(ra).ok()?.ty;
            let (width, is_bool) = int_or_bool_shape(m, a_ty)?;
            let mask = int_width_mask(width);

            // 1) Scalar plain-constant-on-constant fold (reusing existing constant only).
            if let (Some((_, ab)), Some((_, bb))) =
                (plain_scalar_bits(m, ra), plain_scalar_bits(m, rb))
            {
                let folded = match (op, is_bool) {
                    (BinOp::IAdd, false) => Some(ab.wrapping_add(bb) & mask),
                    (BinOp::ISub, false) => Some(ab.wrapping_sub(bb) & mask),
                    (BinOp::IMul, false) => Some(ab.wrapping_mul(bb) & mask),
                    (BinOp::BitwiseAnd, false) => Some((ab & bb) & mask),
                    (BinOp::BitwiseOr, false) => Some((ab | bb) & mask),
                    (BinOp::BitwiseXor, false) => Some((ab ^ bb) & mask),
                    (BinOp::ShiftLeftLogical, false) if bb < u64::from(width) => {
                        Some((ab << bb) & mask)
                    }
                    (BinOp::ShiftRightLogical, false) if bb < u64::from(width) => {
                        Some((ab & mask) >> bb)
                    }
                    (BinOp::ShiftRightArithmetic, false) if bb < u64::from(width) => {
                        Some(((sign_extend(ab, width) >> bb) as u64) & mask)
                    }
                    (BinOp::IEqual, false) => Some(u64::from((ab & mask) == (bb & mask))),
                    (BinOp::INotEqual, false) => Some(u64::from((ab & mask) != (bb & mask))),
                    (BinOp::ULessThan, false) => Some(u64::from((ab & mask) < (bb & mask))),
                    (BinOp::ULessThanEqual, false) => Some(u64::from((ab & mask) <= (bb & mask))),
                    (BinOp::UGreaterThan, false) => Some(u64::from((ab & mask) > (bb & mask))),
                    (BinOp::UGreaterThanEqual, false) => {
                        Some(u64::from((ab & mask) >= (bb & mask)))
                    }
                    (BinOp::SLessThan, false) => {
                        Some(u64::from(sign_extend(ab, width) < sign_extend(bb, width)))
                    }
                    (BinOp::SLessThanEqual, false) => {
                        Some(u64::from(sign_extend(ab, width) <= sign_extend(bb, width)))
                    }
                    (BinOp::SGreaterThan, false) => {
                        Some(u64::from(sign_extend(ab, width) > sign_extend(bb, width)))
                    }
                    (BinOp::SGreaterThanEqual, false) => {
                        Some(u64::from(sign_extend(ab, width) >= sign_extend(bb, width)))
                    }
                    (BinOp::LogicalAnd, true) => Some(u64::from(ab != 0 && bb != 0)),
                    (BinOp::LogicalOr, true) => Some(u64::from(ab != 0 || bb != 0)),
                    (BinOp::LogicalEqual, true) => Some(u64::from((ab != 0) == (bb != 0))),
                    (BinOp::LogicalNotEqual, true) => Some(u64::from((ab != 0) != (bb != 0))),
                    _ => None,
                };
                if let Some(bits) = folded {
                    if let Some(existing) = consts.get(res_ty, bits) {
                        if can_replace(m, res, existing) {
                            return Some(existing);
                        }
                    }
                }
            }

            // 2) Bit-exact algebraic identities (scalar & vector).
            if is_bool {
                match op {
                    BinOp::LogicalAnd => {
                        if ra == rb
                            || is_plain_splat_bits(m, rb, 1)
                            || is_plain_splat_bits(m, ra, 0)
                        {
                            Some(ra)
                        } else if is_plain_splat_bits(m, ra, 1) || is_plain_splat_bits(m, rb, 0) {
                            Some(rb)
                        } else {
                            None
                        }
                    }
                    BinOp::LogicalOr => {
                        if ra == rb
                            || is_plain_splat_bits(m, rb, 0)
                            || is_plain_splat_bits(m, ra, 1)
                        {
                            Some(ra)
                        } else if is_plain_splat_bits(m, ra, 0) || is_plain_splat_bits(m, rb, 1) {
                            Some(rb)
                        } else {
                            None
                        }
                    }
                    BinOp::LogicalEqual => {
                        if ra == rb {
                            consts.get(res_ty, 1)
                        } else if is_plain_splat_bits(m, rb, 1) {
                            Some(ra)
                        } else if is_plain_splat_bits(m, ra, 1) {
                            Some(rb)
                        } else {
                            None
                        }
                    }
                    BinOp::LogicalNotEqual => {
                        if ra == rb {
                            consts.get(res_ty, 0)
                        } else if is_plain_splat_bits(m, rb, 0) {
                            Some(ra)
                        } else if is_plain_splat_bits(m, ra, 0) {
                            Some(rb)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            } else {
                match op {
                    BinOp::IAdd => {
                        if is_plain_splat_bits(m, rb, 0) {
                            Some(ra)
                        } else if is_plain_splat_bits(m, ra, 0) {
                            Some(rb)
                        } else {
                            None
                        }
                    }
                    BinOp::ISub => {
                        if is_plain_splat_bits(m, rb, 0) {
                            Some(ra)
                        } else if ra == rb {
                            consts.get(res_ty, 0)
                        } else {
                            None
                        }
                    }
                    BinOp::IMul => {
                        if is_plain_splat_bits(m, rb, 1) || is_plain_splat_bits(m, ra, 0) {
                            Some(ra)
                        } else if is_plain_splat_bits(m, ra, 1) || is_plain_splat_bits(m, rb, 0) {
                            Some(rb)
                        } else {
                            None
                        }
                    }
                    BinOp::UDiv | BinOp::SDiv => is_plain_splat_bits(m, rb, 1).then_some(ra),
                    BinOp::BitwiseOr => {
                        if ra == rb
                            || is_plain_splat_bits(m, rb, 0)
                            || is_plain_splat_bits(m, ra, mask)
                        {
                            Some(ra)
                        } else if is_plain_splat_bits(m, ra, 0) || is_plain_splat_bits(m, rb, mask)
                        {
                            Some(rb)
                        } else {
                            None
                        }
                    }
                    BinOp::BitwiseXor => {
                        if is_plain_splat_bits(m, rb, 0) {
                            Some(ra)
                        } else if is_plain_splat_bits(m, ra, 0) {
                            Some(rb)
                        } else if ra == rb {
                            consts.get(res_ty, 0)
                        } else {
                            None
                        }
                    }
                    BinOp::BitwiseAnd => {
                        if ra == rb
                            || is_plain_splat_bits(m, rb, mask)
                            || is_plain_splat_bits(m, ra, 0)
                        {
                            Some(ra)
                        } else if is_plain_splat_bits(m, ra, mask) || is_plain_splat_bits(m, rb, 0)
                        {
                            Some(rb)
                        } else {
                            None
                        }
                    }
                    BinOp::ShiftLeftLogical
                    | BinOp::ShiftRightLogical
                    | BinOp::ShiftRightArithmetic => is_plain_splat_bits(m, rb, 0).then_some(ra),
                    BinOp::IEqual
                    | BinOp::ULessThanEqual
                    | BinOp::UGreaterThanEqual
                    | BinOp::SLessThanEqual
                    | BinOp::SGreaterThanEqual
                        if ra == rb =>
                    {
                        consts.get(res_ty, 1)
                    }
                    BinOp::INotEqual
                    | BinOp::ULessThan
                    | BinOp::UGreaterThan
                    | BinOp::SLessThan
                    | BinOp::SGreaterThan
                        if ra == rb =>
                    {
                        consts.get(res_ty, 0)
                    }
                    _ => None,
                }
            }
        }
        _ => None,
    };
    candidate.filter(|&target| can_replace(m, res, target))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GvnScope {
    /// Full dominator-tree scope (pointers, immutable descriptor/varying/uniform loads, and
    /// composite extracts).
    Full,
    /// Register-pressure-safe bounded scope (same innermost loop & dominator depth delta <= 4).
    Bounded,
}

const GVN_INLINE_CAP: usize = 4;

/// Inline-first `u32` sequence for [`GvnKey`]: zero heap allocations for lengths `<= 4`.
#[derive(Clone, PartialEq, Eq, Hash)]
enum SmallU32 {
    Inline {
        len: u8,
        data: [u32; GVN_INLINE_CAP],
    },
    Heap(Box<[u32]>),
}

impl SmallU32 {
    fn from_slice(s: &[u32]) -> Self {
        if s.len() <= GVN_INLINE_CAP {
            let mut data = [0u32; GVN_INLINE_CAP];
            for (dst, &v) in data.iter_mut().zip(s.iter()) {
                *dst = v;
            }
            Self::Inline {
                len: s.len() as u8,
                data,
            }
        } else {
            Self::Heap(s.into())
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Inline { .. } => 0,
            Self::Heap(v) => std::mem::size_of_val::<[u32]>(v),
        }
    }
}

/// Inline-first `Value` sequence for [`GvnKey`]: zero heap allocations for lengths `<= 4`.
#[derive(Clone, PartialEq, Eq, Hash)]
enum SmallVal {
    Inline {
        len: u8,
        data: [Value; GVN_INLINE_CAP],
    },
    Heap(Box<[Value]>),
}

impl SmallVal {
    fn from_resolved(slice: &[Value], replace: &[Value]) -> Self {
        if slice.len() <= GVN_INLINE_CAP {
            let mut data = [Value::new(0); GVN_INLINE_CAP];
            for (dst, &v) in data.iter_mut().zip(slice.iter()) {
                *dst = resolve(replace, v);
            }
            Self::Inline {
                len: slice.len() as u8,
                data,
            }
        } else {
            Self::Heap(slice.iter().map(|&v| resolve(replace, v)).collect())
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Inline { .. } => 0,
            Self::Heap(v) => std::mem::size_of_val::<[Value]>(v),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum GvnKey {
    AccessChain {
        ty: TypeId,
        base: Value,
        indices: SmallVal,
        nu_inst: bool,
        nu_res: bool,
    },
    ImmutLoad {
        ty: TypeId,
        ptr: Value,
        access: MemAccess,
        nu_res: bool,
    },
    CompositeExtract {
        ty: TypeId,
        composite: Value,
        indices: SmallU32,
        nu_res: bool,
    },
    Unary {
        ty: TypeId,
        op: UnOp,
        a: Value,
        nu_res: bool,
    },
    Binary {
        ty: TypeId,
        op: BinOp,
        a: Value,
        b: Value,
        contract: Contraction,
        nu_res: bool,
    },
    Select {
        ty: TypeId,
        cond: Value,
        t: Value,
        f: Value,
        nu_res: bool,
    },
    BitFieldInsert {
        ty: TypeId,
        base: Value,
        insert: Value,
        offset: Value,
        count: Value,
        nu_res: bool,
    },
    BitFieldExtract {
        ty: TypeId,
        signed: bool,
        base: Value,
        offset: Value,
        count: Value,
        nu_res: bool,
    },
    Convert {
        ty: TypeId,
        op: ConvOp,
        a: Value,
        contract: Contraction,
        nu_res: bool,
    },
    CompositeConstruct {
        ty: TypeId,
        parts: SmallVal,
        nu_res: bool,
    },
    CompositeInsert {
        ty: TypeId,
        object: Value,
        composite: Value,
        indices: SmallU32,
        nu_res: bool,
    },
    VectorExtractDynamic {
        ty: TypeId,
        vector: Value,
        index: Value,
        nu_res: bool,
    },
    VectorInsertDynamic {
        ty: TypeId,
        vector: Value,
        component: Value,
        index: Value,
        nu_res: bool,
    },
    VectorShuffle {
        ty: TypeId,
        a: Value,
        b: Value,
        components: SmallU32,
        nu_res: bool,
    },
    Glsl {
        ty: TypeId,
        op: GlslOp,
        args: SmallVal,
        contract: Contraction,
        nu_res: bool,
    },
}

impl GvnKey {
    /// Heap bytes owned by boxed slices inside this key, for exact ledger accounting.
    fn heap_bytes(&self) -> usize {
        match self {
            GvnKey::AccessChain { indices: v, .. }
            | GvnKey::CompositeConstruct { parts: v, .. }
            | GvnKey::Glsl { args: v, .. } => v.heap_bytes(),
            GvnKey::CompositeExtract { indices: v, .. }
            | GvnKey::CompositeInsert { indices: v, .. }
            | GvnKey::VectorShuffle { components: v, .. } => v.heap_bytes(),
            _ => 0,
        }
    }
}

/// Whether `op` is 100% bit-exact commutative for all bit patterns (including NaNs/signed zeros).
/// Float arithmetic (`FAdd`, `FMul`, `Dot`) is intentionally excluded to preserve NaN payload order.
fn is_bit_exact_commutative(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::IAdd
            | BinOp::IMul
            | BinOp::BitwiseOr
            | BinOp::BitwiseXor
            | BinOp::BitwiseAnd
            | BinOp::LogicalEqual
            | BinOp::LogicalNotEqual
            | BinOp::LogicalOr
            | BinOp::LogicalAnd
            | BinOp::IEqual
            | BinOp::INotEqual
            | BinOp::IAddCarry
            | BinOp::UMulExtended
            | BinOp::SMulExtended
            | BinOp::FOrdEqual
            | BinOp::FUnordEqual
            | BinOp::FOrdNotEqual
            | BinOp::FUnordNotEqual
    )
}

/// Checks if `ptr` originates from a `BuiltIn::HelperInvocation` global (excluded from `Input`
/// load CSE as extra precaution around `OpDemoteToHelperInvocation`).
fn is_helper_invocation_ptr(m: &TypedModule, places: &[u32], mut ptr: Value) -> bool {
    for _ in 0..16 {
        match m.values.get(ptr.index()).map(|d| d.origin) {
            Some(ValueOrigin::Global(gid)) => {
                return m.globals.get(gid.index()).is_some_and(|g| {
                    matches!(
                        g.kind,
                        GlobalKind::BuiltIn {
                            builtin: crate::spv::BuiltIn::HelperInvocation,
                            ..
                        }
                    )
                });
            }
            Some(ValueOrigin::Inst(_)) => match m.placed(places, ptr).map(|n| &n.inst) {
                Some(Inst::AccessChain { base, .. }) => ptr = *base,
                Some(Inst::Unary {
                    op: UnOp::CopyObject,
                    a,
                }) => ptr = *a,
                _ => return false,
            },
            _ => return false,
        }
    }
    false
}

/// Builds the GVN expression key and scope eligibility for `node`, or `None` for side-effecting,
/// mutable-memory, tangled, or excluded instructions.
fn gvn_key_of(
    m: &TypedModule,
    places: &[u32],
    replace: &[Value],
    node: &InstNode,
    res: Value,
) -> Option<(GvnKey, GvnScope, bool)> {
    let ty = m.value(res).ok()?.ty;
    let nu_res = m.non_uniform.contains(&res);
    let r = |v: Value| resolve(replace, v);
    match &node.inst {
        Inst::AccessChain {
            base,
            indices,
            non_uniform,
        } => Some((
            GvnKey::AccessChain {
                ty,
                base: r(*base),
                indices: SmallVal::from_resolved(indices, replace),
                nu_inst: *non_uniform,
                nu_res,
            },
            GvnScope::Full,
            false,
        )),
        Inst::Load { ptr, access } => {
            if access.volatile || access.nontemporal || access.make_visible.is_some() {
                return None;
            }
            let rptr = r(*ptr);
            let ptr_ty = m.value(rptr).ok()?.ty;
            let Type::Pointer { class, .. } = m.types.get(ptr_ty).ok()? else {
                return None;
            };
            let immutable_class = matches!(
                class,
                StorageClass::UniformConstant
                    | StorageClass::Input
                    | StorageClass::PushConstant
                    | StorageClass::Uniform
            );
            if !immutable_class {
                return None;
            }
            if *class == StorageClass::Input && is_helper_invocation_ptr(m, places, rptr) {
                return None;
            }
            Some((
                GvnKey::ImmutLoad {
                    ty,
                    ptr: rptr,
                    access: *access,
                    nu_res,
                },
                GvnScope::Full,
                true,
            ))
        }
        Inst::CompositeExtract { composite, indices } => Some((
            GvnKey::CompositeExtract {
                ty,
                composite: r(*composite),
                indices: SmallU32::from_slice(indices),
                nu_res,
            },
            GvnScope::Full,
            false,
        )),
        Inst::Unary { op, a } if *op != UnOp::CopyObject => Some((
            GvnKey::Unary {
                ty,
                op: *op,
                a: r(*a),
                nu_res,
            },
            GvnScope::Bounded,
            false,
        )),
        Inst::Binary { op, a, b, contract } => {
            let (mut ra, mut rb) = (r(*a), r(*b));
            if is_bit_exact_commutative(*op) && ra > rb {
                std::mem::swap(&mut ra, &mut rb);
            }
            Some((
                GvnKey::Binary {
                    ty,
                    op: *op,
                    a: ra,
                    b: rb,
                    contract: *contract,
                    nu_res,
                },
                GvnScope::Bounded,
                false,
            ))
        }
        Inst::Select { cond, t, f } => Some((
            GvnKey::Select {
                ty,
                cond: r(*cond),
                t: r(*t),
                f: r(*f),
                nu_res,
            },
            GvnScope::Bounded,
            false,
        )),
        Inst::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => Some((
            GvnKey::BitFieldInsert {
                ty,
                base: r(*base),
                insert: r(*insert),
                offset: r(*offset),
                count: r(*count),
                nu_res,
            },
            GvnScope::Bounded,
            false,
        )),
        Inst::BitFieldExtract {
            signed,
            base,
            offset,
            count,
        } => Some((
            GvnKey::BitFieldExtract {
                ty,
                signed: *signed,
                base: r(*base),
                offset: r(*offset),
                count: r(*count),
                nu_res,
            },
            GvnScope::Bounded,
            false,
        )),
        Inst::Convert { op, a, contract } => Some((
            GvnKey::Convert {
                ty,
                op: *op,
                a: r(*a),
                contract: *contract,
                nu_res,
            },
            GvnScope::Bounded,
            false,
        )),
        Inst::CompositeConstruct { parts } => Some((
            GvnKey::CompositeConstruct {
                ty,
                parts: SmallVal::from_resolved(parts, replace),
                nu_res,
            },
            GvnScope::Bounded,
            false,
        )),
        Inst::CompositeInsert {
            object,
            composite,
            indices,
        } => Some((
            GvnKey::CompositeInsert {
                ty,
                object: r(*object),
                composite: r(*composite),
                indices: SmallU32::from_slice(indices),
                nu_res,
            },
            GvnScope::Bounded,
            false,
        )),
        Inst::VectorExtractDynamic { vector, index } => Some((
            GvnKey::VectorExtractDynamic {
                ty,
                vector: r(*vector),
                index: r(*index),
                nu_res,
            },
            GvnScope::Bounded,
            false,
        )),
        Inst::VectorInsertDynamic {
            vector,
            component,
            index,
        } => Some((
            GvnKey::VectorInsertDynamic {
                ty,
                vector: r(*vector),
                component: r(*component),
                index: r(*index),
                nu_res,
            },
            GvnScope::Bounded,
            false,
        )),
        Inst::VectorShuffle { a, b, components } => Some((
            GvnKey::VectorShuffle {
                ty,
                a: r(*a),
                b: r(*b),
                components: SmallU32::from_slice(components),
                nu_res,
            },
            GvnScope::Bounded,
            false,
        )),
        Inst::Glsl { op, args, contract }
            if !matches!(
                op,
                GlslOp::InterpolateAtCentroid
                    | GlslOp::InterpolateAtSample
                    | GlslOp::InterpolateAtOffset
            ) =>
        {
            Some((
                GvnKey::Glsl {
                    ty,
                    op: *op,
                    args: SmallVal::from_resolved(args, replace),
                    contract: *contract,
                    nu_res,
                },
                GvnScope::Bounded,
                false,
            ))
        }
        _ => None,
    }
}

/// Scoped dominator-tree GVN, immutable-load CSE, and bit-exact algebraic folding on one function.
/// Returns `(gvn_eliminated, immutable_loads_cse, algebraic_folded)`.
fn gvn_function(
    m: &mut TypedModule,
    func: FuncId,
    places: &[u32],
    replace: &mut [Value],
    const_lookup: &PlainConstTable,
    meter: &mut Meter,
    ledger: &mut usize,
) -> Result<(u32, u32, u32), Error> {
    let nb = m.functions.get(func.index()).map_or(0, |f| f.blocks.len());
    if nb == 0 {
        return Ok((0, 0, 0));
    }

    // Single-block fast path: skip CFG, DomTree, loop analysis, and undo stack completely.
    if nb == 1 {
        let Some(bid) = m
            .functions
            .get(func.index())
            .and_then(|f| f.blocks.first().copied())
        else {
            return Ok((0, 0, 0));
        };
        let (g, l, a) = gvn_single_block(m, bid, places, replace, const_lookup, meter, ledger)?;
        if g > 0 || l > 0 || a > 0 {
            rewrite_func_operands(m, func, replace);
        }
        return Ok((g, l, a));
    }

    let (g, l, a) = {
        let Some(f) = m.functions.get(func.index()) else {
            return Ok((0, 0, 0));
        };
        let blocks = f.blocks.as_slice();

        meter.hold::<(BlockId, u32)>(ledger, nb)?;
        let mut bpos: Vec<(BlockId, u32)> = blocks
            .iter()
            .enumerate()
            .map(|(i, b)| u32::try_from(i).map(|i| (*b, i)))
            .collect::<Result<_, _>>()
            .map_err(|_| invariant("block count exceeds u32"))?;
        bpos.sort_unstable_by_key(|(b, _)| *b);
        let pos_of = |b: BlockId| -> Result<u32, Error> {
            bpos.binary_search_by_key(&b, |(k, _)| *k)
                .ok()
                .and_then(|i| bpos.get(i))
                .map(|(_, p)| *p)
                .ok_or_else(|| invariant("block not in function"))
        };

        let (succ, preds) = build_cfg_adj(m, blocks, &pos_of, true, None, meter, ledger)?;
        let preds = preds.ok_or_else(|| invariant("missing preds"))?;

        let graph = FnGraph { succ: &succ };
        let cfg = Cfg::build(&graph, meter)?;
        let dom = match DomTree::compute(&cfg, meter) {
            Ok(d) => d,
            Err(e) => {
                meter.release(cfg.ledger_bytes());
                return Err(e.into());
            }
        };

        let res = gvn_with_dom(
            m,
            blocks,
            &succ,
            &preds,
            &dom,
            places,
            replace,
            const_lookup,
            meter,
            ledger,
        );
        meter.release(dom.ledger_bytes());
        meter.release(cfg.ledger_bytes());
        res?
    };

    if g > 0 || l > 0 || a > 0 {
        rewrite_func_operands(m, func, replace);
    }

    Ok((g, l, a))
}

/// Fast single-block GVN + algebraic folding (zero CFG/DomTree/loop/undo allocations).
fn gvn_single_block(
    m: &TypedModule,
    bid: BlockId,
    places: &[u32],
    replace: &mut [Value],
    const_lookup: &PlainConstTable,
    meter: &mut Meter,
    ledger: &mut usize,
) -> Result<(u32, u32, u32), Error> {
    let Some(blk) = m.blocks.get(bid.index()) else {
        return Ok((0, 0, 0));
    };
    tick(meter, blk.insts.len().saturating_add(1))?;
    if blk.insts.is_empty() {
        return Ok((0, 0, 0));
    }
    let mut table: HashMap<GvnKey, Value> = HashMap::new();
    let table_slot_bytes = size_of::<(GvnKey, Value)>() + 1;
    let mut table_charged = 0usize;
    let mut gvn_eliminated = 0u32;
    let mut immutable_loads_cse = 0u32;
    let mut algebraic_folded = 0u32;

    for node in &blk.insts {
        let Some(res) = node.result else {
            continue;
        };
        if let Some(folded) = fold_bit_exact_alg(m, places, replace, const_lookup, res, &node.inst)
        {
            if let Some(r) = replace.get_mut(res.index()) {
                *r = folded;
            }
            algebraic_folded = algebraic_folded.saturating_add(1);
            continue;
        }
        let Some((key, _scope, is_load)) = gvn_key_of(m, places, replace, node, res) else {
            continue;
        };
        if let Some(&existing) = table.get(&key) {
            if can_replace(m, res, existing) {
                if let Some(r) = replace.get_mut(res.index()) {
                    *r = existing;
                }
                if is_load {
                    immutable_loads_cse = immutable_loads_cse.saturating_add(1);
                } else {
                    gvn_eliminated = gvn_eliminated.saturating_add(1);
                }
                continue;
            }
            table.insert(key, res);
        } else {
            if table.len() >= table.capacity() {
                let new_buckets = (table.capacity().max(4).saturating_mul(2)).next_power_of_two();
                let new_bytes = new_buckets.saturating_mul(table_slot_bytes);
                let rehash_peak = table_charged.saturating_add(new_bytes);
                let peak_delta = rehash_peak.saturating_sub(table_charged);
                if peak_delta > 0 {
                    meter.charge(peak_delta)?;
                    *ledger = ledger.saturating_add(peak_delta);
                }
                let old_charged = table_charged;
                table_charged = rehash_peak;
                let hb = key.heap_bytes();
                if hb > 0 {
                    meter.charge(hb)?;
                    *ledger = ledger.saturating_add(hb);
                }
                table.insert(key, res);
                if old_charged > 0 {
                    meter.release(old_charged);
                    *ledger = ledger.saturating_sub(old_charged);
                    table_charged = new_bytes;
                }
            } else {
                let hb = key.heap_bytes();
                if hb > 0 {
                    meter.charge(hb)?;
                    *ledger = ledger.saturating_add(hb);
                }
                table.insert(key, res);
            }
        }
    }

    Ok((gvn_eliminated, immutable_loads_cse, algebraic_folded))
}

#[allow(clippy::too_many_arguments)]
fn gvn_with_dom(
    m: &TypedModule,
    blocks: &[BlockId],
    succ: &FlatAdj,
    preds: &FlatAdj,
    dom: &DomTree<u32>,
    places: &[u32],
    replace: &mut [Value],
    const_lookup: &PlainConstTable,
    meter: &mut Meter,
    ledger: &mut usize,
) -> Result<(u32, u32, u32), Error> {
    let nb = blocks.len();

    // Build dominator-tree children and dominator depth.
    let dom_children = build_dom_children(nb, dom, meter, ledger)?;
    meter.hold::<u32>(ledger, nb)?;
    let mut dom_depth = vec![0u32; nb];
    let mut depth_stack = vec![0u32];
    while let Some(u) = depth_stack.pop() {
        let d = dom_depth.get(u as usize).copied().unwrap_or(0);
        for &c in dom_children.slice(u as usize) {
            if let Some(cd) = dom_depth.get_mut(c as usize) {
                *cd = d.saturating_add(1);
            }
            depth_stack.push(c);
        }
    }

    // Identify natural loops via back-edges `u -> h` where `h` dominates `u`, and label every
    // block with its innermost enclosing loop header (`NONE` outside loops).
    let mut back_edges: Vec<(u32, u32)> = Vec::new();
    for u in 0..nb {
        let u32_u = u32::try_from(u).unwrap_or(NONE);
        if !dom.is_reachable(u32_u) {
            continue;
        }
        for &h in succ.slice(u) {
            if dom.dominates(h, u32_u) {
                back_edges.push((h, u32_u));
            }
        }
    }

    let innermost_loop = if back_edges.is_empty() {
        Vec::new()
    } else {
        // Outermost loops first (ascending dom_depth) so inner loops overwrite `innermost_loop`.
        back_edges.sort_unstable_by_key(|&(h, u)| {
            (dom_depth.get(h as usize).copied().unwrap_or(0), h, u)
        });
        let mut innermost = vec![NONE; nb];
        let mut seen_loop = vec![0u32; nb];
        let mut loop_epoch = 0u32;
        let mut work = Vec::new();
        let mut i = 0usize;
        while let Some(&(h, _)) = back_edges.get(i) {
            loop_epoch = loop_epoch.wrapping_add(1);
            if loop_epoch == 0 {
                seen_loop.fill(0);
                loop_epoch = 1;
            }
            if let Some(sl) = seen_loop.get_mut(h as usize) {
                *sl = loop_epoch;
            }
            if let Some(il) = innermost.get_mut(h as usize) {
                *il = h;
            }
            work.clear();
            while let Some(&(bh, u)) = back_edges.get(i) {
                if bh != h {
                    break;
                }
                if seen_loop.get(u as usize).copied() != Some(loop_epoch) {
                    if let Some(sl) = seen_loop.get_mut(u as usize) {
                        *sl = loop_epoch;
                    }
                    if let Some(il) = innermost.get_mut(u as usize) {
                        *il = h;
                    }
                    work.push(u);
                }
                i += 1;
            }
            while let Some(b) = work.pop() {
                tick(meter, 1)?;
                for &pr in preds.slice(b as usize) {
                    if !dom.is_reachable(pr) || !dom.dominates(h, pr) {
                        continue;
                    }
                    if seen_loop.get(pr as usize).copied() != Some(loop_epoch) {
                        if let Some(sl) = seen_loop.get_mut(pr as usize) {
                            *sl = loop_epoch;
                        }
                        if let Some(il) = innermost.get_mut(pr as usize) {
                            *il = h;
                        }
                        work.push(pr);
                    }
                }
            }
        }
        innermost
    };

    // Scoped dominator-tree DFS table:
    // `GvnKey -> (value, def_block, def_dom_depth, def_loop)`.
    type GvnEntry = (Value, u32, u32, u32);
    let mut table: HashMap<GvnKey, GvnEntry> = HashMap::new();
    let mut undo: Vec<(GvnKey, Option<GvnEntry>)> = Vec::new();
    let table_slot_bytes = size_of::<(GvnKey, GvnEntry)>() + 1;
    let undo_slot_bytes = size_of::<(GvnKey, Option<GvnEntry>)>();
    let mut table_charged = 0usize;
    let mut undo_charged = 0usize;
    let mut gvn_eliminated = 0u32;
    let mut immutable_loads_cse = 0u32;
    let mut algebraic_folded = 0u32;

    // Iterative DFS stack: `(block_pos, next_child_idx, entered, undo_mark)`.
    let mut dfs: Vec<(u32, usize, bool, usize)> = vec![(0, 0, false, 0)];
    while let Some(frame) = dfs.last_mut() {
        let p = frame.0;
        let p_idx = p as usize;
        if !frame.2 {
            frame.2 = true;
            frame.3 = undo.len();
            // Entry block `0` has no siblings to unwind for, saving half peak RAM on single-block
            // shaders and large entry blocks.
            let record_undo = p != 0;
            let cur_depth = dom_depth.get(p_idx).copied().unwrap_or(0);
            let cur_loop = innermost_loop.get(p_idx).copied().unwrap_or(NONE);
            if let Some(&bid) = blocks.get(p_idx) {
                if let Some(blk) = m.blocks.get(bid.index()) {
                    tick(meter, blk.insts.len().saturating_add(1))?;
                    for node in &blk.insts {
                        let Some(res) = node.result else {
                            continue;
                        };
                        if let Some(folded) =
                            fold_bit_exact_alg(m, places, replace, const_lookup, res, &node.inst)
                        {
                            if let Some(r) = replace.get_mut(res.index()) {
                                *r = folded;
                            }
                            algebraic_folded = algebraic_folded.saturating_add(1);
                            continue;
                        }
                        let Some((key, scope, is_load)) = gvn_key_of(m, places, replace, node, res)
                        else {
                            continue;
                        };
                        if let Some(&(existing, _def_block, def_depth, def_loop)) = table.get(&key)
                        {
                            let in_scope = match scope {
                                GvnScope::Full => true,
                                GvnScope::Bounded => {
                                    def_loop == cur_loop
                                        && cur_depth.saturating_sub(def_depth)
                                            <= MAX_ALU_GVN_DOM_DEPTH
                                }
                            };
                            if in_scope && can_replace(m, res, existing) {
                                if let Some(r) = replace.get_mut(res.index()) {
                                    *r = existing;
                                }
                                if is_load {
                                    immutable_loads_cse = immutable_loads_cse.saturating_add(1);
                                } else {
                                    gvn_eliminated = gvn_eliminated.saturating_add(1);
                                }
                                continue;
                            }
                            // Out of scope: shadow with `res` for blocks dominated by `p`.
                            if record_undo {
                                if undo.len() == undo.capacity() {
                                    let next = undo
                                        .capacity()
                                        .max(4)
                                        .saturating_mul(2)
                                        .saturating_mul(undo_slot_bytes);
                                    if next > undo_charged {
                                        let delta = next - undo_charged;
                                        meter.charge(delta)?;
                                        *ledger = ledger.saturating_add(delta);
                                        undo_charged = next;
                                    }
                                }
                                let hb = key.heap_bytes();
                                if hb > 0 {
                                    meter.charge(hb)?;
                                    *ledger = ledger.saturating_add(hb);
                                }
                                let prev = table.insert(key.clone(), (res, p, cur_depth, cur_loop));
                                undo.push((key, prev));
                            } else {
                                table.insert(key, (res, p, cur_depth, cur_loop));
                            }
                        } else {
                            if table.len() >= table.capacity() {
                                let new_buckets =
                                    (table.capacity().max(4).saturating_mul(2)).next_power_of_two();
                                let new_bytes = new_buckets.saturating_mul(table_slot_bytes);
                                // Hashbrown holds both the old and new bucket buffers during
                                // rehash; charge the full transient peak before inserting, then
                                // release the freed old buffer afterward.
                                let rehash_peak = table_charged.saturating_add(new_bytes);
                                let peak_delta = rehash_peak.saturating_sub(table_charged);
                                if peak_delta > 0 {
                                    meter.charge(peak_delta)?;
                                    *ledger = ledger.saturating_add(peak_delta);
                                }
                                let old_charged = table_charged;
                                table_charged = rehash_peak;
                                let hb = key.heap_bytes();
                                let mult = if record_undo { 2 } else { 1 };
                                let extra_hb = hb.saturating_mul(mult);
                                if extra_hb > 0 {
                                    meter.charge(extra_hb)?;
                                    *ledger = ledger.saturating_add(extra_hb);
                                }
                                if record_undo {
                                    if undo.len() == undo.capacity() {
                                        let next = undo
                                            .capacity()
                                            .max(4)
                                            .saturating_mul(2)
                                            .saturating_mul(undo_slot_bytes);
                                        if next > undo_charged {
                                            let delta = next - undo_charged;
                                            meter.charge(delta)?;
                                            *ledger = ledger.saturating_add(delta);
                                            undo_charged = next;
                                        }
                                    }
                                    table.insert(key.clone(), (res, p, cur_depth, cur_loop));
                                    undo.push((key, None));
                                } else {
                                    table.insert(key, (res, p, cur_depth, cur_loop));
                                }
                                if old_charged > 0 {
                                    meter.release(old_charged);
                                    *ledger = ledger.saturating_sub(old_charged);
                                    table_charged = new_bytes;
                                }
                            } else {
                                let hb = key.heap_bytes();
                                let mult = if record_undo { 2 } else { 1 };
                                let extra_hb = hb.saturating_mul(mult);
                                if extra_hb > 0 {
                                    meter.charge(extra_hb)?;
                                    *ledger = ledger.saturating_add(extra_hb);
                                }
                                if record_undo {
                                    if undo.len() == undo.capacity() {
                                        let next = undo
                                            .capacity()
                                            .max(4)
                                            .saturating_mul(2)
                                            .saturating_mul(undo_slot_bytes);
                                        if next > undo_charged {
                                            let delta = next - undo_charged;
                                            meter.charge(delta)?;
                                            *ledger = ledger.saturating_add(delta);
                                            undo_charged = next;
                                        }
                                    }
                                    table.insert(key.clone(), (res, p, cur_depth, cur_loop));
                                    undo.push((key, None));
                                } else {
                                    table.insert(key, (res, p, cur_depth, cur_loop));
                                }
                            }
                        }
                    }
                }
            }
        }

        let next_child = dom_children.slice(p_idx).get(frame.1).copied();
        if let Some(child) = next_child {
            frame.1 += 1;
            dfs.push((child, 0, false, 0));
        } else if let Some((_, _, _, mark)) = dfs.pop() {
            while undo.len() > mark {
                if let Some((key, prev)) = undo.pop() {
                    match prev {
                        Some(old) => {
                            table.insert(key, old);
                        }
                        None => {
                            table.remove(&key);
                        }
                    }
                }
            }
        }
    }

    Ok((gvn_eliminated, immutable_loads_cse, algebraic_folded))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{Budget, Meter};
    use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
    use crate::spirv::builder::constructs::{ArmEnd, LoopSpec};
    use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
    use crate::spirv::interp::{run, Buffer, Config, Resources};
    use crate::spirv::ir::{
        BinOp, ConstBits, Constant, ExecMode, ExecModel, LayoutRule, MemAccess, StorageClass,
        StructLayout, Type,
    };
    use crate::spirv::testing::{assert_valid, committed_profiles};

    fn meter() -> Meter {
        Meter::new(&Budget::standard())
    }

    fn count_op(m: &TypedModule, pred: impl Fn(&Inst) -> bool) -> usize {
        m.blocks()
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|n| pred(&n.inst))
            .count()
    }

    fn scalar_const(f: &mut FunctionBuilder<'_>, ty: TypeId, bits: u64) -> Value {
        let c = f
            .module()
            .constant(Constant::Scalar {
                ty,
                bits: ConstBits(bits),
            })
            .expect("const");
        f.module().const_value(c).expect("const value")
    }

    fn f32_const(f: &mut FunctionBuilder<'_>, ty: TypeId, v: f32) -> Value {
        scalar_const(f, ty, u64::from(v.to_bits()))
    }

    fn ssbo_slot(index: u32) -> ResourceSlot {
        ResourceSlot {
            stage: Stage::Kernel,
            kind: ResourceKind::Buffer,
            index,
        }
    }

    fn add_ssbo(mb: &mut ModuleBuilder, slot_index: u32, member_ty: TypeId) -> Value {
        let block_ty = mb
            .ty(Type::Struct {
                members: Box::new([member_ty]),
                layout: Some(StructLayout {
                    rule: LayoutRule::Std430,
                    block: true,
                    non_writable: false,
                    offsets: Box::new([0]),
                }),
            })
            .expect("block struct");
        let gid = mb
            .resource(ssbo_slot(slot_index), StorageClass::StorageBuffer, block_ty)
            .expect("ssbo");
        mb.global_value(gid).expect("global value")
    }

    fn run_ssbo(m: &TypedModule, init_buffers: Vec<(u32, Vec<u8>)>) -> Vec<Vec<u8>> {
        let res = Resources {
            buffers: init_buffers
                .into_iter()
                .map(|(idx, bytes)| Buffer {
                    slot: Some(ssbo_slot(idx)),
                    address: None,
                    bytes,
                })
                .collect(),
            ..Resources::default()
        };
        run(m, &Config::default(), res).expect("interp").buffers
    }

    /// Multi-store `Function` variable across both arms of an `if` promotes cleanly to one `OpPhi`,
    /// eliminating the variable, both stores, the load, and trailing `OpCopyObject`, while
    /// producing bit-identical interpreter results (including custom NaN payloads) and passing
    /// full verification.
    #[test]
    fn promotes_branch_multi_store_var_to_phi() {
        let mut mb = ModuleBuilder::new();
        let void = mb.ty(Type::Void).unwrap();
        let f32_ty = mb.ty(Type::Float { width: 32 }).unwrap();
        let u32_ty = mb
            .ty(Type::Int {
                width: 32,
                signed: false,
            })
            .unwrap();
        let cond_ptr = add_ssbo(&mut mb, 0, u32_ty);
        let out_ptr = add_ssbo(&mut mb, 1, f32_ty);

        let mut fb = mb.function(void).unwrap();
        let zero = scalar_const(&mut fb, u32_ty, 0);
        let var = fb.local_var(f32_ty, None).unwrap();
        let vp = fb.var_ptr(var).unwrap();
        let c1 = f32_const(&mut fb, f32_ty, 1.5);
        let c2 = f32_const(&mut fb, f32_ty, f32::from_bits(0x7fc0_1234));
        let cond_field = fb.access_chain(cond_ptr, &[zero]).unwrap();
        let cond_u32 = fb.load(cond_field, MemAccess::default()).unwrap();
        let cond = fb.binary(BinOp::INotEqual, cond_u32, zero).unwrap();
        fb.if_(
            &mut (),
            cond,
            Box::new(move |fb, _| {
                fb.store(vp, c1, MemAccess::default())?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            }),
            Some(Box::new(move |fb, _| {
                fb.store(vp, c2, MemAccess::default())?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            })),
        )
        .unwrap();
        let loaded = fb.load(vp, MemAccess::default()).unwrap();
        let copied = fb.unary(UnOp::CopyObject, loaded).unwrap();
        let out_field = fb.access_chain(out_ptr, &[zero]).unwrap();
        fb.store(out_field, copied, MemAccess::default()).unwrap();
        fb.ret(None).unwrap();
        let entry = fb.finish().unwrap();
        mb.entry(
            ExecModel::GLCompute,
            entry,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .unwrap();
        let orig = mb.finalize().unwrap();
        assert_eq!(orig.vars().len(), 1);

        let mut opt = orig.clone();
        let mut mt = meter();
        let rep = simplify(&mut opt, &mut mt).unwrap();
        opt.rederive().unwrap();
        let profiles = committed_profiles().unwrap();
        let (_, profile) = profiles.first().unwrap();
        assert_valid(opt.clone(), profile);

        for cond_u32 in [0u32, 1u32] {
            let init = vec![(0, cond_u32.to_le_bytes().to_vec()), (1, vec![0; 4])];
            let before = run_ssbo(&orig, init.clone());
            let after = run_ssbo(&opt, init);
            assert_eq!(before, after, "bit-exact mismatch for cond={cond_u32}");
        }
        assert_eq!(rep.vars_eliminated, 1);
        assert_eq!(rep.phis_inserted, 1);
        assert_eq!(opt.vars().len(), 0);
        assert_eq!(
            count_op(&opt, |i| matches!(
                i,
                Inst::Unary {
                    op: UnOp::CopyObject,
                    ..
                }
            )),
            0
        );
        let phi_count: usize = opt.blocks().iter().map(|b| b.phis.len()).sum();
        assert_eq!(phi_count, 1);
    }

    #[test]
    fn two_source_shuffles_and_overwrites_keep_exact_lane_bits() {
        let mut mb = ModuleBuilder::new();
        let void = mb.ty(Type::Void).unwrap();
        let u = mb
            .ty(Type::Int {
                width: 32,
                signed: false,
            })
            .unwrap();
        let vf = mb.ty(Type::Vector { elem: u, len: 4 }).unwrap();
        let a = add_ssbo(&mut mb, 0, vf);
        let b = add_ssbo(&mut mb, 1, vf);
        let dst = add_ssbo(&mut mb, 2, vf);
        let mut fb = mb.function(void).unwrap();
        let zero = scalar_const(&mut fb, u, 0);
        let aa = fb.access_chain(a, &[zero]).unwrap();
        let bb = fb.access_chain(b, &[zero]).unwrap();
        let a = fb.load(aa, MemAccess::default()).unwrap();
        let b = fb.load(bb, MemAccess::default()).unwrap();
        let p = fb.vector_shuffle(a, b, &[7, 2, 5, 0]).unwrap();
        let q = fb.vector_shuffle(b, a, &[4, 2]).unwrap();
        let pair = fb.vector_shuffle(p, q, &[4, 0, 5, 1]).unwrap();
        let overwritten = fb.composite_insert(zero, pair, &[2]).unwrap();
        let lane = fb.composite_extract(b, &[1]).unwrap();
        let out = fb.composite_insert(lane, overwritten, &[2]).unwrap();
        let ptr = fb.access_chain(dst, &[zero]).unwrap();
        fb.store(ptr, out, MemAccess::default()).unwrap();
        fb.ret(None).unwrap();
        let entry = fb.finish().unwrap();
        mb.entry(
            ExecModel::GLCompute,
            entry,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .unwrap();
        let mut m = mb.finalize().unwrap();
        let bytes = |lanes: [u32; 4]| {
            lanes
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let input = vec![
            (0, bytes([0x8000_0000, 1, 0x7fc0_beef, 3])),
            (1, bytes([4, 5, 6, 7])),
            (2, vec![0; 16]),
        ];
        let before = run_ssbo(&m, input.clone());
        assert_eq!(before[2], bytes([0x8000_0000, 7, 5, 0x7fc0_beef]));
        let mut mt = meter();
        let places = m.places();
        assert!(fold_lanes(&mut m, &places, &mut mt).unwrap() >= 2);
        fold_lanes(&mut m, &places, &mut mt).unwrap();
        fold_lanes(&mut m, &places, &mut mt).unwrap();
        crate::spirv::dead::remove_dead_keeping(&mut m, &[], &mut mt).unwrap();
        m.rederive().unwrap();
        assert_eq!(before, run_ssbo(&m, input));
        assert_eq!(count_op(&m, |i| matches!(i, Inst::VectorShuffle { .. })), 1);
        assert_eq!(
            count_op(&m, |i| matches!(i, Inst::CompositeInsert { .. })),
            0
        );
        let profiles = committed_profiles().unwrap();
        assert_valid(m, &profiles.first().unwrap().1);
    }

    /// Extract-of-construct (including sub-vectors), extract-of-insert, extract-of-shuffle,
    /// identity shuffle, and round-trip bitcast all fold away completely and preserve exact bit
    /// patterns (including custom NaN payloads and -0.0).
    #[test]
    fn folds_composites_shuffles_and_bitcasts_bit_exact() {
        let mut mb = ModuleBuilder::new();
        let void = mb.ty(Type::Void).unwrap();
        let f32_ty = mb.ty(Type::Float { width: 32 }).unwrap();
        let u32_ty = mb
            .ty(Type::Int {
                width: 32,
                signed: false,
            })
            .unwrap();
        let v2f = mb
            .ty(Type::Vector {
                elem: f32_ty,
                len: 2,
            })
            .unwrap();
        let v4f = mb
            .ty(Type::Vector {
                elem: f32_ty,
                len: 4,
            })
            .unwrap();
        let in_ptr = add_ssbo(&mut mb, 0, v4f);
        let out_ptr = add_ssbo(&mut mb, 1, f32_ty);

        let mut fb = mb.function(void).unwrap();
        let zero = scalar_const(&mut fb, u32_ty, 0);
        let c9 = f32_const(&mut fb, f32_ty, 9.0);
        let in_field = fb.access_chain(in_ptr, &[zero]).unwrap();
        let src = fb.load(in_field, MemAccess::default()).unwrap();
        // Identity shuffle [0,1,2,3] -> src
        let sh_id = fb.vector_shuffle(src, src, &[0, 1, 2, 3]).unwrap();
        // Swizzle [2, 3] -> vec2(src.z, src.w)
        let hi2 = fb.vector_shuffle(sh_id, sh_id, &[2, 3]).unwrap();
        let lo0 = fb.composite_extract(sh_id, &[0]).unwrap();
        let lo1 = fb.composite_extract(sh_id, &[1]).unwrap();
        // Sub-vector CompositeConstruct: vec4(lo0, lo1, hi2)
        let rebuilt = fb.composite_construct(v4f, &[lo0, lo1, hi2]).unwrap();
        // Insert lane 1 with c9, then extract lane 3 (disjoint -> skips insert -> hi2[1] -> src[3])
        let ins = fb.composite_insert(c9, rebuilt, &[1]).unwrap();
        let ext3 = fb.composite_extract(ins, &[3]).unwrap();
        // Round-trip bitcast f32 -> u32 -> f32 -> ext3 (must preserve NaN payload 0x7fc0_beef!)
        let bc1 = fb.convert(ConvOp::Bitcast, ext3, u32_ty).unwrap();
        let bc2 = fb.convert(ConvOp::Bitcast, bc1, f32_ty).unwrap();
        let pair = fb.composite_construct(v2f, &[bc2, c9]).unwrap();
        let final_val = fb.composite_extract(pair, &[0]).unwrap();
        let out_field = fb.access_chain(out_ptr, &[zero]).unwrap();
        fb.store(out_field, final_val, MemAccess::default())
            .unwrap();
        fb.ret(None).unwrap();
        let entry = fb.finish().unwrap();
        mb.entry(
            ExecModel::GLCompute,
            entry,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .unwrap();
        let orig = mb.finalize().unwrap();

        let mut in_bytes = Vec::new();
        for bits in [
            (-0.0f32).to_bits(),
            2.5f32.to_bits(),
            3.25f32.to_bits(),
            0x7fc0_beef_u32,
        ] {
            in_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let init = vec![(0, in_bytes), (1, vec![0; 4])];
        let before = run_ssbo(&orig, init.clone());
        assert_eq!(before[1], 0x7fc0_beef_u32.to_le_bytes().to_vec());
        let before_insts: usize = orig.blocks().iter().map(|b| b.insts.len()).sum();

        let mut opt = orig;
        let mut mt = meter();
        let rep = simplify(&mut opt, &mut mt).unwrap();
        opt.rederive().unwrap();
        let profiles = committed_profiles().unwrap();
        let (_, profile) = profiles.first().unwrap();
        assert_valid(opt.clone(), profile);

        let after = run_ssbo(&opt, init);
        let after_insts: usize = opt.blocks().iter().map(|b| b.insts.len()).sum();
        assert_eq!(before, after, "NaN payload must be preserved bit-for-bit");
        assert!(rep.values_folded >= 3, "expected folds, got {rep:?}");
        assert!(
            after_insts < before_insts / 2,
            "expected >50% shrink: {before_insts} -> {after_insts}"
        );
        assert_eq!(
            count_op(&opt, |i| matches!(i, Inst::VectorShuffle { .. })),
            0
        );
        assert_eq!(
            count_op(&opt, |i| matches!(
                i,
                Inst::Convert {
                    op: ConvOp::Bitcast,
                    ..
                }
            )),
            0
        );
        assert_eq!(
            count_op(&opt, |i| matches!(i, Inst::CompositeInsert { .. })),
            0
        );
        assert_eq!(
            count_op(&opt, |i| matches!(i, Inst::CompositeConstruct { .. })),
            0
        );
        assert_eq!(
            count_op(
                &opt,
                |i| matches!(i, Inst::CompositeExtract { indices, .. } if indices.as_ref() == [3])
            ),
            1
        );
    }

    /// Loop-carried `Function` variables are NOT given phis in loop headers/continue blocks
    /// (preserving canonical loop shape), while redundant intra-block loads and overwritten stores
    /// on them ARE still eliminated.
    #[test]
    fn preserves_loop_carried_var_and_forwards_intra_block() {
        let mut mb = ModuleBuilder::new();
        let void = mb.ty(Type::Void).unwrap();
        let u32_ty = mb
            .ty(Type::Int {
                width: 32,
                signed: false,
            })
            .unwrap();
        let out_ptr = add_ssbo(&mut mb, 0, u32_ty);

        let mut fb = mb.function(void).unwrap();
        let acc = fb.local_var(u32_ty, None).unwrap();
        let ap = fb.var_ptr(acc).unwrap();
        let c0 = scalar_const(&mut fb, u32_ty, 0);
        let c1 = scalar_const(&mut fb, u32_ty, 1);
        let c4 = scalar_const(&mut fb, u32_ty, 4);
        // Dead store overwritten in the same block before the loop!
        fb.store(ap, c4, MemAccess::default()).unwrap();
        fb.store(ap, c0, MemAccess::default()).unwrap();
        fb.loop_(
            &mut (),
            LoopSpec::default(),
            Box::new(move |fb, _, lc| {
                // Two back-to-back loads of `acc` inside the loop body -> second folds to first!
                let a1 = fb.load(ap, MemAccess::default())?;
                let a2 = fb.load(ap, MemAccess::default())?;
                let done = fb.binary(BinOp::UGreaterThanEqual, a2, c4)?;
                fb.if_(
                    &mut (),
                    done,
                    Box::new(|fb, _| {
                        lc.break_(fb)?;
                        Ok(ArmEnd::Exits)
                    }),
                    None,
                )?;
                let next = fb.binary(BinOp::IAdd, a1, c1)?;
                fb.store(ap, next, MemAccess::default())
            }),
        )
        .unwrap();
        let res = fb.load(ap, MemAccess::default()).unwrap();
        let out_field = fb.access_chain(out_ptr, &[c0]).unwrap();
        fb.store(out_field, res, MemAccess::default()).unwrap();
        fb.ret(None).unwrap();
        let entry = fb.finish().unwrap();
        mb.entry(
            ExecModel::GLCompute,
            entry,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .unwrap();
        let orig = mb.finalize().unwrap();

        let init = vec![(0, vec![0; 4])];
        let before = run_ssbo(&orig, init.clone());
        assert_eq!(before[0], 4u32.to_le_bytes().to_vec());

        let mut opt = orig;
        let mut mt = meter();
        let rep = simplify(&mut opt, &mut mt).unwrap();
        opt.rederive().unwrap();
        let profiles = committed_profiles().unwrap();
        let (_, profile) = profiles.first().unwrap();
        assert_valid(opt.clone(), profile);

        let after = run_ssbo(&opt, init);
        assert_eq!(before, after);
        assert_eq!(opt.vars().len(), 1);
        assert_eq!(rep.vars_eliminated, 0);
        assert_eq!(rep.stores_removed, 1);
        assert_eq!(rep.loads_removed, 1);
    }

    /// Uninitialized reachable path without initializer is NOT promoted to `OpUndef` (zero
    /// synthesized `OpUndef` on reachable paths).
    #[test]
    fn skips_uninitialized_reachable_path() {
        let mut mb = ModuleBuilder::new();
        let void = mb.ty(Type::Void).unwrap();
        let f32_ty = mb.ty(Type::Float { width: 32 }).unwrap();
        let u32_ty = mb
            .ty(Type::Int {
                width: 32,
                signed: false,
            })
            .unwrap();
        let cond_ptr = add_ssbo(&mut mb, 0, u32_ty);
        let out_ptr = add_ssbo(&mut mb, 1, f32_ty);

        let mut fb = mb.function(void).unwrap();
        let zero = scalar_const(&mut fb, u32_ty, 0);
        let var = fb.local_var(f32_ty, None).unwrap();
        let vp = fb.var_ptr(var).unwrap();
        let c1 = f32_const(&mut fb, f32_ty, 1.0);
        let cond_field = fb.access_chain(cond_ptr, &[zero]).unwrap();
        let cond_u32 = fb.load(cond_field, MemAccess::default()).unwrap();
        let cond = fb.binary(BinOp::INotEqual, cond_u32, zero).unwrap();
        fb.if_(
            &mut (),
            cond,
            Box::new(move |fb, _| {
                fb.store(vp, c1, MemAccess::default())?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            }),
            None,
        )
        .unwrap();
        let loaded = fb.load(vp, MemAccess::default()).unwrap();
        let out_field = fb.access_chain(out_ptr, &[zero]).unwrap();
        fb.store(out_field, loaded, MemAccess::default()).unwrap();
        fb.ret(None).unwrap();
        let entry = fb.finish().unwrap();
        mb.entry(
            ExecModel::GLCompute,
            entry,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .unwrap();
        let mut m = mb.finalize().unwrap();

        let mut mt = meter();
        let rep = simplify(&mut m, &mut mt).unwrap();
        m.rederive().unwrap();
        let profiles = committed_profiles().unwrap();
        let (_, profile) = profiles.first().unwrap();
        assert_valid(m.clone(), profile);

        assert_eq!(rep.vars_eliminated, 0);
        assert_eq!(m.vars().len(), 1);
        assert_eq!(count_op(&m, |i| matches!(i, Inst::Undef)), 0);
    }

    /// A 64-bit constant with a lane in `[2^31, 2^32)` (or its negative) kept in a `Function`
    /// variable or behind `OpCopyObject` is NOT folded directly into runtime uses, preserving the
    /// AMD Windows 64-bit constant-add driver workaround.
    #[test]
    fn preserves_misread_64bit_constant_guard() {
        let mut mb = ModuleBuilder::new();
        let void = mb.ty(Type::Void).unwrap();
        let u32_ty = mb
            .ty(Type::Int {
                width: 32,
                signed: false,
            })
            .unwrap();
        let u64_ty = mb
            .ty(Type::Int {
                width: 64,
                signed: false,
            })
            .unwrap();
        let in_ptr = add_ssbo(&mut mb, 0, u64_ty);
        let out_ptr = add_ssbo(&mut mb, 1, u64_ty);

        let mut fb = mb.function(void).unwrap();
        let zero = scalar_const(&mut fb, u32_ty, 0);
        let bad_const = scalar_const(&mut fb, u64_ty, 0x0000_0000_FFFF_FFFF);
        let guard_var = fb.local_var(u64_ty, None).unwrap();
        let gp = fb.var_ptr(guard_var).unwrap();
        fb.store(gp, bad_const, MemAccess::default()).unwrap();
        let guarded = fb.load(gp, MemAccess::default()).unwrap();
        let in_field = fb.access_chain(in_ptr, &[zero]).unwrap();
        let x = fb.load(in_field, MemAccess::default()).unwrap();
        let sum = fb.binary(BinOp::IAdd, x, guarded).unwrap();
        let out_field = fb.access_chain(out_ptr, &[zero]).unwrap();
        fb.store(out_field, sum, MemAccess::default()).unwrap();
        fb.ret(None).unwrap();
        let entry = fb.finish().unwrap();
        mb.entry(
            ExecModel::GLCompute,
            entry,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .unwrap();
        let mut m = mb.finalize().unwrap();

        let mut mt = meter();
        let rep = simplify(&mut m, &mut mt).unwrap();
        m.rederive().unwrap();
        let profiles = committed_profiles().unwrap();
        let (_, profile) = profiles.first().unwrap();
        assert_valid(m.clone(), profile);
        assert_eq!(rep.vars_eliminated, 0);
        assert_eq!(m.vars().len(), 1);
    }

    /// Dominator-tree GVN deduplicates repeated pure ALU (including commutative integer ops),
    /// `AccessChain`, `CompositeExtract`, and `Uniform` immutable loads across dominated blocks,
    /// while NEVER merging across sibling branches or across loop boundaries (for bounded ALU)
    /// and NEVER merging `Contraction::Allowed` with `Contraction::Forbidden` (`NoContraction`),
    /// producing bit-exact interpreter output.
    #[test]
    fn post_roll_gvn_dedups_dominating_ops_and_respects_contraction_and_loops() {
        let mut mb = ModuleBuilder::new();
        let void = mb.ty(Type::Void).unwrap();
        let f32_ty = mb.ty(Type::Float { width: 32 }).unwrap();
        let u32_ty = mb
            .ty(Type::Int {
                width: 32,
                signed: false,
            })
            .unwrap();
        let in_ptr = add_ssbo(&mut mb, 0, u32_ty);
        let out_ptr = add_ssbo(&mut mb, 1, u32_ty);
        let f_in_ptr = add_ssbo(&mut mb, 2, f32_ty);
        let f_out_ptr = add_ssbo(&mut mb, 3, f32_ty);

        let mut fb = mb.function(void).unwrap();
        let c0 = scalar_const(&mut fb, u32_ty, 0);
        let c1 = scalar_const(&mut fb, u32_ty, 1);
        let c7 = scalar_const(&mut fb, u32_ty, 7);
        // Duplicate AccessChains to `in_ptr[0]` -> GVN merges to 1.
        let p_a = fb.access_chain(in_ptr, &[c0]).unwrap();
        let p_b = fb.access_chain(in_ptr, &[c0]).unwrap();
        let x = fb.load(p_a, MemAccess::default()).unwrap();
        let y = fb.load(p_b, MemAccess::default()).unwrap();
        // Commutative duplicate `x * 7` vs `7 * x`, plus algebraic `x + 0`, `x | 0`, `x * 1`,
        // `select(cond, m1, m2)` (after m1 == m2 -> collapses to m1!).
        let x_plus_0 = fb.binary(BinOp::IAdd, x, c0).unwrap();
        let x_or_0 = fb.binary(BinOp::BitwiseOr, x_plus_0, c0).unwrap();
        let x_mul_1 = fb.binary(BinOp::IMul, c1, x_or_0).unwrap();
        let m1 = fb.binary(BinOp::IMul, x_mul_1, c7).unwrap();
        let m2 = fb.binary(BinOp::IMul, c7, x).unwrap();
        let cond = fb.binary(BinOp::INotEqual, y, c0).unwrap();
        let picked = fb.select(cond, m1, m2).unwrap();
        let out_p = fb.access_chain(out_ptr, &[c0]).unwrap();
        fb.store(out_p, picked, MemAccess::default()).unwrap();

        // Float multiply with `Contraction::Allowed` vs `Contraction::Forbidden` must stay
        // distinct!
        let fp = fb.access_chain(f_in_ptr, &[c0]).unwrap();
        let fv = fb.load(fp, MemAccess::default()).unwrap();
        let f_allow = fb.binary(BinOp::FMul, fv, fv).unwrap();
        let f_no_c = fb.binary_no_contraction(BinOp::FMul, fv, fv).unwrap();
        let f_sum = fb.binary(BinOp::FAdd, f_allow, f_no_c).unwrap();
        let fout_p = fb.access_chain(f_out_ptr, &[c0]).unwrap();
        fb.store(fout_p, f_sum, MemAccess::default()).unwrap();

        fb.ret(None).unwrap();
        let entry = fb.finish().unwrap();
        mb.entry(
            ExecModel::GLCompute,
            entry,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .unwrap();
        let orig = mb.finalize().unwrap();

        let init = vec![
            (0, 11u32.to_le_bytes().to_vec()),
            (1, vec![0; 4]),
            (2, 2.5f32.to_le_bytes().to_vec()),
            (3, vec![0; 4]),
        ];
        let before = run_ssbo(&orig, init.clone());

        let mut opt = orig;
        let mut mt = meter();
        let rep = simplify_post_roll(&mut opt, &mut mt).unwrap();
        opt.rederive().unwrap();
        let profiles = committed_profiles().unwrap();
        let (_, profile) = profiles.first().unwrap();
        assert_valid(opt.clone(), profile);

        let after = run_ssbo(&opt, init);
        assert_eq!(before, after, "post-roll GVN must be bit-exact");
        assert!(rep.gvn_eliminated >= 2, "expected GVN hits, got {rep:?}");
        assert!(
            rep.algebraic_folded >= 4,
            "expected algebraic folds, got {rep:?}"
        );
        // Only one IMul remains (the commutative duplicate and `* 1` were eliminated).
        assert_eq!(
            count_op(&opt, |i| matches!(
                i,
                Inst::Binary {
                    op: BinOp::IMul,
                    ..
                }
            )),
            1
        );
        // Select(cond, m1, m1) collapsed to m1.
        assert_eq!(count_op(&opt, |i| matches!(i, Inst::Select { .. })), 0);
        // Both FMul instructions survive because their Contraction flags differ!
        assert_eq!(
            count_op(&opt, |i| matches!(
                i,
                Inst::Binary {
                    op: BinOp::FMul,
                    ..
                }
            )),
            2
        );
    }

    /// Immutable `Uniform` loads deduplicate across a dominated branch, whereas mutable
    /// `StorageBuffer` loads NEVER deduplicate (even with identical pointers and no intervening
    /// store, preserving cross-invocation / atomic visibility).
    #[test]
    fn post_roll_cses_uniform_loads_but_never_storage_buffer_loads() {
        let mut mb = ModuleBuilder::new();
        let void = mb.ty(Type::Void).unwrap();
        let u32_ty = mb
            .ty(Type::Int {
                width: 32,
                signed: false,
            })
            .unwrap();
        let ubo_ty = mb
            .ty(Type::Struct {
                members: Box::new([u32_ty]),
                layout: Some(StructLayout {
                    rule: LayoutRule::Std430,
                    block: true,
                    non_writable: false,
                    offsets: Box::new([0]),
                }),
            })
            .unwrap();
        let ubo_gid = mb
            .resource(
                ResourceSlot {
                    stage: Stage::Kernel,
                    kind: ResourceKind::Buffer,
                    index: 0,
                },
                StorageClass::Uniform,
                ubo_ty,
            )
            .unwrap();
        let ubo_ptr = mb.global_value(ubo_gid).unwrap();
        let ssbo_ptr = add_ssbo(&mut mb, 1, u32_ty);

        let mut fb = mb.function(void).unwrap();
        let c0 = scalar_const(&mut fb, u32_ty, 0);
        let u_ac1 = fb.access_chain(ubo_ptr, &[c0]).unwrap();
        let u_ld1 = fb.load(u_ac1, MemAccess::default()).unwrap();
        let u_ac2 = fb.access_chain(ubo_ptr, &[c0]).unwrap();
        let u_ld2 = fb.load(u_ac2, MemAccess::default()).unwrap();
        let s_ac = fb.access_chain(ssbo_ptr, &[c0]).unwrap();
        let s_ld1 = fb.load(s_ac, MemAccess::default()).unwrap();
        let s_ld2 = fb.load(s_ac, MemAccess::default()).unwrap();
        let sum_u = fb.binary(BinOp::IAdd, u_ld1, u_ld2).unwrap();
        let sum_s = fb.binary(BinOp::IAdd, s_ld1, s_ld2).unwrap();
        let total = fb.binary(BinOp::IAdd, sum_u, sum_s).unwrap();
        fb.store(s_ac, total, MemAccess::default()).unwrap();
        fb.ret(None).unwrap();
        let entry = fb.finish().unwrap();
        mb.entry(
            ExecModel::GLCompute,
            entry,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .unwrap();
        let mut m = mb.finalize().unwrap();

        let mut mt = meter();
        let rep = simplify_post_roll(&mut m, &mut mt).unwrap();
        m.rederive().unwrap();
        let profiles = committed_profiles().unwrap();
        let (_, profile) = profiles.first().unwrap();
        assert_valid(m.clone(), profile);

        assert_eq!(rep.immutable_loads_cse, 1, "UBO load must CSE");
        // 1 UBO load + 2 SSBO loads = 3 loads total (both SSBO loads preserved!).
        assert_eq!(count_op(&m, |i| matches!(i, Inst::Load { .. })), 3);
    }

    /// Bounded ALU GVN does NOT merge a pure ALU expression across a loop boundary (preventing
    /// live-range extension into loops), while immutable `Uniform` loads DO deduplicate across
    /// the loop boundary.
    #[test]
    fn post_roll_keeps_alu_bounded_to_same_loop_while_sharing_immutable_loads() {
        let mut mb = ModuleBuilder::new();
        let void = mb.ty(Type::Void).unwrap();
        let u32_ty = mb
            .ty(Type::Int {
                width: 32,
                signed: false,
            })
            .unwrap();
        let ubo_ty = mb
            .ty(Type::Struct {
                members: Box::new([u32_ty]),
                layout: Some(StructLayout {
                    rule: LayoutRule::Std430,
                    block: true,
                    non_writable: false,
                    offsets: Box::new([0]),
                }),
            })
            .unwrap();
        let ubo_gid = mb
            .resource(
                ResourceSlot {
                    stage: Stage::Kernel,
                    kind: ResourceKind::Buffer,
                    index: 0,
                },
                StorageClass::Uniform,
                ubo_ty,
            )
            .unwrap();
        let ubo_ptr = mb.global_value(ubo_gid).unwrap();
        let out_ptr = add_ssbo(&mut mb, 1, u32_ty);

        let mut fb = mb.function(void).unwrap();
        let c0 = scalar_const(&mut fb, u32_ty, 0);
        let c1 = scalar_const(&mut fb, u32_ty, 1);
        let c3 = scalar_const(&mut fb, u32_ty, 3);
        let u_ac0 = fb.access_chain(ubo_ptr, &[c0]).unwrap();
        let u_ld0 = fb.load(u_ac0, MemAccess::default()).unwrap();
        // Outer ALU expression `u_ld0 * 3` outside loop.
        let outer_mul = fb.binary(BinOp::IMul, u_ld0, c3).unwrap();
        let acc = fb.local_var(u32_ty, None).unwrap();
        let ap = fb.var_ptr(acc).unwrap();
        fb.store(ap, outer_mul, MemAccess::default()).unwrap();
        fb.loop_(
            &mut (),
            LoopSpec::default(),
            Box::new(move |fb, _, lc| {
                // Inside loop: reload same UBO (`Full` scope -> CSEs to `u_ld0`!) and compute
                // identical `IMul(u, 3)` (`Bounded` scope -> must NOT cross loop boundary!).
                let u_ac1 = fb.access_chain(ubo_ptr, &[c0])?;
                let u_ld1 = fb.load(u_ac1, MemAccess::default())?;
                let inner_mul = fb.binary(BinOp::IMul, u_ld1, c3)?;
                let cur = fb.load(ap, MemAccess::default())?;
                let next = fb.binary(BinOp::IAdd, cur, inner_mul)?;
                fb.store(ap, next, MemAccess::default())?;
                let done = fb.binary(BinOp::UGreaterThanEqual, next, c1)?;
                fb.if_(
                    &mut (),
                    done,
                    Box::new(|fb, _| {
                        lc.break_(fb)?;
                        Ok(ArmEnd::Exits)
                    }),
                    None,
                )?;
                Ok(())
            }),
        )
        .unwrap();
        let res = fb.load(ap, MemAccess::default()).unwrap();
        let out_ac = fb.access_chain(out_ptr, &[c0]).unwrap();
        fb.store(out_ac, res, MemAccess::default()).unwrap();
        fb.ret(None).unwrap();
        let entry = fb.finish().unwrap();
        mb.entry(
            ExecModel::GLCompute,
            entry,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .unwrap();
        let mut m = mb.finalize().unwrap();

        let mut mt = meter();
        let rep = simplify_post_roll(&mut m, &mut mt).unwrap();
        m.rederive().unwrap();
        let profiles = committed_profiles().unwrap();
        let (_, profile) = profiles.first().unwrap();
        assert_valid(m.clone(), profile);

        assert_eq!(rep.immutable_loads_cse, 1, "UBO load CSEs into loop");
        // Both outer and inner `IMul` remain (bounded ALU never crosses loop boundary!).
        assert_eq!(
            count_op(&m, |i| matches!(
                i,
                Inst::Binary {
                    op: BinOp::IMul,
                    ..
                }
            )),
            2
        );
    }

    /// `OpSampledImage` deduplicates within the SAME basic block, but NEVER across distinct
    /// blocks (enforcing `VUID-StandaloneSpirv-OpSampledImage-06671`), while the underlying
    /// `UniformConstant` image and sampler loads DO CSE across blocks!
    #[test]
    fn post_roll_sampled_image_stays_same_block_while_uniform_constant_loads_cse() {
        use crate::pipeline::sym::{
            HandleClass, ImageAccess, ImageDim, ImageHandleClass, SampledType, StorageFormatClass,
        };
        use crate::spirv::ir::{Dim, ImageOperands, ImageType, ImageUsage};

        let mut mb = ModuleBuilder::new();
        let void = mb.ty(Type::Void).unwrap();
        let f32_ty = mb.ty(Type::Float { width: 32 }).unwrap();
        let u32_ty = mb
            .ty(Type::Int {
                width: 32,
                signed: false,
            })
            .unwrap();
        let v2f = mb
            .ty(Type::Vector {
                elem: f32_ty,
                len: 2,
            })
            .unwrap();
        let v4f = mb
            .ty(Type::Vector {
                elem: f32_ty,
                len: 4,
            })
            .unwrap();
        let img_ty = mb
            .ty(Type::Image(ImageType {
                sampled_type: f32_ty,
                dim: Dim::D2,
                depth: false,
                arrayed: false,
                multisampled: false,
                usage: ImageUsage::Sampled,
                format: crate::spv::ImageFormat::Unknown,
            }))
            .unwrap();
        let samp_ty = mb.ty(Type::Sampler).unwrap();
        let tex_gid = mb
            .resource(
                ResourceSlot {
                    stage: Stage::Kernel,
                    kind: ResourceKind::Heap(HandleClass::Image(ImageHandleClass {
                        dim: ImageDim::D2,
                        arrayed: false,
                        multisampled: false,
                        sampled_type: SampledType::Float,
                        depth_compare: false,
                        access: ImageAccess::Sampled,
                        format: StorageFormatClass::NotStorage,
                    })),
                    index: 0,
                },
                StorageClass::UniformConstant,
                img_ty,
            )
            .unwrap();
        let samp_gid = mb
            .resource(
                ResourceSlot {
                    stage: Stage::Kernel,
                    kind: ResourceKind::Heap(HandleClass::Sampler {
                        compare: false,
                        integer: false,
                    }),
                    index: 0,
                },
                StorageClass::UniformConstant,
                samp_ty,
            )
            .unwrap();
        let tex_ptr = mb.global_value(tex_gid).unwrap();
        let samp_ptr = mb.global_value(samp_gid).unwrap();
        let cond_ptr = add_ssbo(&mut mb, 0, u32_ty);
        let out_ptr = add_ssbo(&mut mb, 1, v4f);

        let mut fb = mb.function(void).unwrap();
        let c0 = scalar_const(&mut fb, u32_ty, 0);
        let f0 = f32_const(&mut fb, f32_ty, 0.5);
        let uv = fb.composite_construct(v2f, &[f0, f0]).unwrap();
        let lod = f32_const(&mut fb, f32_ty, 0.0);
        let ops = ImageOperands {
            lod: Some(lod),
            ..ImageOperands::default()
        };
        // Entry block: two duplicate loads + two duplicate `OpSampledImage`s in the SAME block!
        let img1 = fb.load(tex_ptr, MemAccess::default()).unwrap();
        let smp1 = fb.load(samp_ptr, MemAccess::default()).unwrap();
        let si1 = fb.sampled_image(img1, smp1).unwrap();
        let s1 = fb.sample(si1, uv, None, false, &ops).unwrap();
        let img2 = fb.load(tex_ptr, MemAccess::default()).unwrap();
        let smp2 = fb.load(samp_ptr, MemAccess::default()).unwrap();
        let si2 = fb.sampled_image(img2, smp2).unwrap();
        let s2 = fb.sample(si2, uv, None, false, &ops).unwrap();
        let sum_entry = fb.binary(BinOp::FAdd, s1, s2).unwrap();
        let out_ac = fb.access_chain(out_ptr, &[c0]).unwrap();
        fb.store(out_ac, sum_entry, MemAccess::default()).unwrap();

        let cond_ac = fb.access_chain(cond_ptr, &[c0]).unwrap();
        let cond_u32 = fb.load(cond_ac, MemAccess::default()).unwrap();
        let cond = fb.binary(BinOp::INotEqual, cond_u32, c0).unwrap();
        fb.if_(
            &mut (),
            cond,
            Box::new(move |fb, _| {
                // Child block: reloads image & sampler (should CSE to entry's `img1`/`smp1`!)
                // and emits `OpSampledImage` (MUST stay in this child block, NOT merge with `si1`!).
                let img3 = fb.load(tex_ptr, MemAccess::default())?;
                let smp3 = fb.load(samp_ptr, MemAccess::default())?;
                let si3 = fb.sampled_image(img3, smp3)?;
                let s3 = fb.sample(si3, uv, None, false, &ops)?;
                fb.store(out_ac, s3, MemAccess::default())?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            }),
            None,
        )
        .unwrap();
        fb.ret(None).unwrap();
        let entry = fb.finish().unwrap();
        mb.entry(
            ExecModel::GLCompute,
            entry,
            vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
        )
        .unwrap();
        let mut m = mb.finalize().unwrap();

        let mut mt = meter();
        let rep = simplify_post_roll(&mut m, &mut mt).unwrap();
        m.rederive().unwrap();
        let profiles = committed_profiles().unwrap();
        let (_, profile) = profiles.first().unwrap();
        assert_valid(m.clone(), profile);

        // 4 redundant UniformConstant loads eliminated (6 -> 2: 1 image + 1 sampler total!),
        // while every `OpSampledImage` stays untouched in its consuming block
        // (`VUID-StandaloneSpirv-OpSampledImage-06671`).
        assert_eq!(rep.immutable_loads_cse, 4, "got {rep:?}");
        assert_eq!(count_op(&m, |i| matches!(i, Inst::SampledImage { .. })), 3);
    }
}
