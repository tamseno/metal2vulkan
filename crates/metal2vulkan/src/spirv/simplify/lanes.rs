//! Rewrite only lane selections. No arithmetic, new values, phi edges or loads.
//! Rewritten nodes retain their result IDs and positions. An earlier source of an
//! operand dominates its use, so walking one level back preserves dominance.

use super::{can_replace, vector_len, Inst, InstNode, TypedModule, UnOp, Value};

/// A pair of source vectors and at most four selectors. In particular, the second
/// vector need not have the same length as the first.
struct Selection {
    first: Option<(Value, u32)>,
    second: Option<Value>,
    lanes: [u32; 4],
}

impl Selection {
    fn new() -> Self {
        Self {
            first: None,
            second: None,
            lanes: [0; 4],
        }
    }

    fn put(&mut self, m: &TypedModule, at: usize, source: Value, lane: u32) -> Option<()> {
        let width = vector_len(m, source)?;
        if lane >= width || m.non_uniform.contains(&source) {
            return None;
        }
        let (first, n) = *self.first.get_or_insert((source, width));
        let selected = if source == first {
            lane
        } else if source == *self.second.get_or_insert(source) {
            n.checked_add(lane)?
        } else {
            return None;
        };
        *self.lanes.get_mut(at)? = selected;
        Some(())
    }

    fn finish(self, m: &TypedModule, result: Value, count: usize) -> Option<Inst> {
        let (a, n) = self.first?;
        let lanes = self.lanes.get(..count)?;
        if self.second.is_none()
            && n as usize == count
            && lanes
                .iter()
                .enumerate()
                .all(|(i, &lane)| lane as usize == i)
            && can_replace(m, result, a)
        {
            return Some(Inst::Unary {
                op: UnOp::CopyObject,
                a,
            });
        }
        Some(Inst::VectorShuffle {
            a,
            b: self.second.unwrap_or(a),
            components: lanes.into(),
        })
    }
}

fn select(m: &TypedModule, a: Value, b: Value, which: u32) -> Option<(Value, u32)> {
    let first = vector_len(m, a)?;
    if which < first {
        Some((a, which))
    } else {
        let lane = which - first;
        (lane < vector_len(m, b)?).then_some((b, lane))
    }
}

/// Resolve one level of both operands. Leave a third source, an undefined
/// selector or an explicitly decorated intermediate untouched.
pub(super) fn fold(m: &TypedModule, places: &[u32], node: &InstNode) -> Option<Inst> {
    let result = node.result?;
    if m.non_uniform.contains(&result) {
        return None;
    }
    match &node.inst {
        Inst::VectorShuffle { a, b, components } => {
            let nested = |value| match &m.placed(places, value)?.inst {
                Inst::VectorShuffle { a, b, components } => Some((*a, *b, components.as_ref())),
                _ => None,
            };
            let (left, right) = (nested(*a), nested(*b));
            if left.is_none() && right.is_none() {
                return None;
            }
            if m.non_uniform.contains(a) || m.non_uniform.contains(b) {
                return None;
            }
            let mut out = Selection::new();
            let mut changed = false;
            for (at, &which) in components.iter().enumerate() {
                let (source, lane) = select(m, *a, *b, which)?;
                let inner = if source == *a { left } else { right };
                let (source, lane) = if let Some((x, y, indices)) = inner {
                    changed = true;
                    select(m, x, y, *indices.get(lane as usize)?)?
                } else {
                    (source, lane)
                };
                out.put(m, at, source, lane)?;
            }
            if !changed {
                return None;
            }
            out.finish(m, result, components.len())
        }
        Inst::CompositeInsert {
            object,
            composite,
            indices,
        } => {
            let &[at] = indices.as_ref() else { return None };
            let n = vector_len(m, *composite)?;
            if at >= n
                || n > 4
                || m.non_uniform.contains(composite)
                || m.non_uniform.contains(object)
            {
                return None;
            }
            if let Some(Inst::CompositeInsert {
                composite: base,
                indices: old,
                ..
            }) = m.placed(places, *composite).map(|n| &n.inst)
            {
                if old == indices && !m.non_uniform.contains(base) {
                    return Some(Inst::CompositeInsert {
                        object: *object,
                        composite: *base,
                        indices: indices.clone(),
                    });
                }
            }
            let Inst::CompositeExtract {
                composite: vector,
                indices: from,
            } = &m.placed(places, *object)?.inst
            else {
                return None;
            };
            let &[lane] = from.as_ref() else { return None };
            let mut out = Selection::new();
            for i in 0..n {
                let (source, lane) = if i == at {
                    (*vector, lane)
                } else {
                    (*composite, i)
                };
                out.put(m, i as usize, source, lane)?;
            }
            out.finish(m, result, n as usize)
        }
        _ => None,
    }
}
