//! Direct `Model`-API IR DAG generator for Layer 1 differential fuzzing.
//!
//! Bypasses `.num` syntax sugar to directly exercise Model-API-only structures:
//! - Transposed broadcasts (`[A, B]` vs `[B, A]`, `[B, A]` inside `[A, B, C]`),
//! - Repeated axes (`[A, A]`),
//! - `Bool`/`Int`/`Real` type mismatches (e.g. Bool in numeric `MapOp`s),
//! - DAG-shared `ExprId`s across outer plates and inner same-dim / distinct-dim `Scan`s,
//! - Nested static & dynamic `select` with untaken domain faults & OOB static gathers,
//! - `Reduce` (`Sum`, `LogSumExp`), `LogMix`, `LogAddExp`, `DensityKernel` calls,
//! - Constrained supports (`positive`, `interval`, `ordered`, `simplex`), and `emit`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use super::oracle::SplitMix64;
use numenomics_model::{
    Atom, DensityKernel, DimId, DimKind, DistFamily, Dtype, ExprId, ExprKind, FactorKind,
    FactorRole, KernelId, Literal, MapOp, Model, PotentialRole, ReduceOp, ScanOutput, Size,
    SourceSpan, Stage, Support, Ty, VarId, VarKind,
};
use numenomics_passes::BoundData;
use numenomics_ref::DataEnv;

pub(crate) struct GeneratedModel {
    pub(crate) label: String,
    pub(crate) model: Model,
    pub(crate) bound: BoundData,
    pub(crate) data_env: DataEnv,
}

const SPAN: SourceSpan = SourceSpan::SYNTHETIC;

struct ModelBuilder {
    m: Model,
    bound: BoundData,
    data_env: DataEnv,
    a: DimId,
    b: DimId,
    c: DimId,
    t: DimId,
    na: usize,
    nb: usize,
    nc: usize,
    nt: usize,
}

impl ModelBuilder {
    fn new(rng: &mut SplitMix64, name: &str) -> Self {
        let mut m = Model::new(name, None, SPAN);
        let na = 2 + rng.gen_range(3); // 2..=4
        let nb = 2 + rng.gen_range(3); // 2..=4
        let nc = 2 + rng.gen_range(2); // 2..=3
        let nt = 2 + rng.gen_range(3); // 2..=4
        let a_kind = if rng.gen_bool(1, 2) {
            DimKind::Seq
        } else {
            DimKind::Set
        };
        let b_kind = if rng.gen_bool(1, 2) {
            DimKind::Seq
        } else {
            DimKind::Set
        };
        let a = m.add_dim("A", Size::Dynamic("A".into()), a_kind, SPAN);
        let b = m.add_dim("B", Size::Dynamic("B".into()), b_kind, SPAN);
        let c = m.add_dim("C", Size::Dynamic("C".into()), DimKind::Set, SPAN);
        let t = m.add_dim("T", Size::Dynamic("T".into()), DimKind::Seq, SPAN);
        let bound = BoundData::new()
            .with_dim("A", na)
            .with_dim("B", nb)
            .with_dim("C", nc)
            .with_dim("T", nt);
        let data_env = DataEnv::new()
            .with_dim("A", na)
            .with_dim("B", nb)
            .with_dim("C", nc)
            .with_dim("T", nt);
        Self {
            m,
            bound,
            data_env,
            a,
            b,
            c,
            t,
            na,
            nb,
            nc,
            nt,
        }
    }

    fn real_c(&mut self, v: f64) -> ExprId {
        self.m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims: Vec::new(),
            },
            SPAN,
        )
    }

    fn int_c(&mut self, v: i64) -> ExprId {
        self.m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(v)),
                dims: Vec::new(),
            },
            SPAN,
        )
    }

    fn bool_c(&mut self, v: bool) -> ExprId {
        self.m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Bool(v)),
                dims: Vec::new(),
            },
            SPAN,
        )
    }

    fn vref(&mut self, v: VarId) -> ExprId {
        self.m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(v),
                dims: Vec::new(),
            },
            SPAN,
        )
    }

    fn map(&mut self, op: MapOp, args: Vec<ExprId>) -> ExprId {
        self.m.exprs.push(ExprKind::Map { op, args }, SPAN)
    }

    fn add_real_data(&mut self, name: &str, dims: Vec<DimId>, vals: Vec<f64>) -> VarId {
        let v = self.m.add_var(
            name,
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims,
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SPAN,
        );
        self.bound = self.bound.clone().with_reals(name, vals.clone());
        self.data_env = self.data_env.clone().with_reals(name, vals);
        v
    }

    fn add_bool_data(&mut self, name: &str, dims: Vec<DimId>, vals: &[bool]) -> VarId {
        let v = self.m.add_var(
            name,
            VarKind::Data,
            Ty {
                dtype: Dtype::Bool,
                dims,
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SPAN,
        );
        let ints: Vec<i64> = vals.iter().map(|&b| i64::from(b)).collect();
        self.bound = self.bound.clone().with_ints(name, ints);
        self.data_env = self.data_env.clone().with_bools(name, vals);
        v
    }

    fn add_int_data(&mut self, name: &str, dims: Vec<DimId>, vals: Vec<i64>) -> VarId {
        let v = self.m.add_var(
            name,
            VarKind::Data,
            Ty {
                dtype: Dtype::Int,
                dims,
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SPAN,
        );
        self.bound = self.bound.clone().with_ints(name, vals.clone());
        self.data_env = self.data_env.clone().with_ints(name, vals);
        v
    }

    fn add_param(&mut self, name: &str, dims: Vec<DimId>, support: Support) -> VarId {
        self.m.add_var(
            name,
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims,
                support,
                stage: Stage::Param,
            },
            None,
            SPAN,
        )
    }

    fn add_std_normal_prior(&mut self, var: VarId, plates: Vec<DimId>) {
        let zero = self.real_c(0.0);
        let two = self.real_c(2.0);
        let target = if plates.is_empty() {
            self.vref(var)
        } else {
            let mut cur = self.vref(var);
            for &d in &plates {
                let idx = self.m.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::PlateIndex(d),
                        dims: Vec::new(),
                    },
                    SPAN,
                );
                cur = self.m.exprs.push(
                    ExprKind::Gather {
                        source: cur,
                        dim: d,
                        axis: 0,
                        index: idx,
                    },
                    SPAN,
                );
            }
            cur
        };
        self.m.add_factor(
            plates,
            FactorKind::Dist {
                role: FactorRole::Latent,
                value: target,
                family: DistFamily::Normal,
                args: vec![zero, two],
            },
            SPAN,
        );
    }

    fn rand_vec(rng: &mut SplitMix64, len: usize) -> Vec<f64> {
        (0..len)
            .map(|_| {
                let k = rng.gen_range(11);
                (f64::from(u32::try_from(k).unwrap_or(0)) - 5.0) * 0.35
            })
            .collect()
    }

    fn finish(self, label: String) -> GeneratedModel {
        GeneratedModel {
            label,
            model: self.m,
            bound: self.bound,
            data_env: self.data_env,
        }
    }
}

fn gen_shapes_and_broadcasts(rng: &mut SplitMix64, idx: usize) -> GeneratedModel {
    let mut b = ModelBuilder::new(rng, &format!("ir_shapes_{idx}"));
    let x_sc = b.add_param("x_sc", Vec::new(), Support::Real);
    let x_a = b.add_param("x_a", vec![b.a], Support::Real);
    let x_ab = b.add_param("x_ab", vec![b.a, b.b], Support::Real);
    b.add_std_normal_prior(x_sc, Vec::new());
    b.add_std_normal_prior(x_a, vec![b.a]);
    b.add_std_normal_prior(x_ab, vec![b.a, b.b]);

    let d_ba = b.add_real_data(
        "d_ba",
        vec![b.b, b.a],
        ModelBuilder::rand_vec(rng, b.nb * b.na),
    );
    let d_aa = b.add_real_data(
        "d_aa",
        vec![b.a, b.a],
        ModelBuilder::rand_vec(rng, b.na * b.na),
    );
    let d_abc = b.add_real_data(
        "d_abc",
        vec![b.a, b.b, b.c],
        ModelBuilder::rand_vec(rng, b.na * b.nb * b.nc),
    );
    let d_b = b.add_real_data("d_b", vec![b.b], ModelBuilder::rand_vec(rng, b.nb));

    let mode = rng.gen_range(6);
    let (expr, scope, tag) = match mode {
        // Deliberately transposed `[A, B] + [B, A]` -> Pass 0 must reject!
        0 => {
            let e1 = b.vref(x_ab);
            let e2 = b.vref(d_ba);
            let sum = b.map(MapOp::Add, vec![e1, e2]);
            let red = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::Sum,
                    arg: sum,
                    dims: vec![b.a, b.b],
                },
                SPAN,
            );
            (red, vec![x_ab], "transposed_AB_BA")
        }
        // Deliberately transposed `[B, A]` inside `[A, B, C]` -> Pass 0 must reject!
        1 => {
            let e1 = b.vref(d_abc);
            let e2 = b.vref(d_ba);
            let e3 = b.vref(x_sc);
            let s1 = b.map(MapOp::Add, vec![e1, e2]);
            let s2 = b.map(MapOp::Mul, vec![s1, e3]);
            let red = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::Sum,
                    arg: s2,
                    dims: vec![b.a, b.b, b.c],
                },
                SPAN,
            );
            (red, vec![x_sc], "transposed_BA_in_ABC")
        }
        // Repeated axes `[A, A]` combined with scalar or `[A]`
        2 => {
            let e1 = b.vref(d_aa);
            let e2 = if rng.gen_bool(1, 2) {
                b.vref(x_sc)
            } else {
                b.vref(x_a)
            };
            let prod = b.map(MapOp::Add, vec![e1, e2]);
            let red = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::LogSumExp,
                    arg: prod,
                    dims: vec![b.a],
                },
                SPAN,
            );
            let red2 = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::Sum,
                    arg: red,
                    dims: vec![b.a],
                },
                SPAN,
            );
            (red2, vec![x_sc, x_a], "repeated_AA")
        }
        // Valid `[A, B, C]` + `[A, B]` + `[B]` + scalar broadcast -> Pass 0 must accept & match Ref!
        3 => {
            let e1 = b.vref(d_abc);
            let e2 = b.vref(x_ab);
            let e3 = b.vref(d_b);
            let e4 = b.vref(x_sc);
            let s1 = b.map(MapOp::Add, vec![e1, e2]);
            let s2 = b.map(MapOp::Add, vec![s1, e3]);
            let s3 = b.map(MapOp::Mul, vec![s2, e4]);
            let red = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::LogSumExp,
                    arg: s3,
                    dims: vec![b.a, b.b, b.c],
                },
                SPAN,
            );
            (red, vec![x_sc, x_ab], "valid_ABC_AB_B_scalar")
        }
        // Deterministic annotation with deliberately transposed dims `[B, A]` = `[A, B]`
        4 => {
            let e_ab = b.vref(x_ab);
            let z = b.m.add_var(
                "z_bad",
                VarKind::Deterministic,
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![b.b, b.a],
                    support: Support::Real,
                    stage: Stage::Param,
                },
                Some(e_ab),
                SPAN,
            );
            let rz = b.vref(z);
            let red = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::Sum,
                    arg: rz,
                    dims: vec![b.b, b.a],
                },
                SPAN,
            );
            (red, vec![x_ab], "det_annotation_transposed_BA")
        }
        // Valid `[A, B]` + `[A]` + `[B]` + `emit`
        _ => {
            let e_ab = b.vref(x_ab);
            let e_a = b.vref(x_a);
            let e_b = b.vref(d_b);
            let s1 = b.map(MapOp::LogAddExp, vec![e_ab, e_a]);
            let s2 = b.map(MapOp::Sub, vec![s1, e_b]);
            let red = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::Sum,
                    arg: s2,
                    dims: vec![b.a, b.b],
                },
                SPAN,
            );
            b.m.add_emit(
                "total_val",
                red,
                Ty {
                    dtype: Dtype::Real,
                    dims: Vec::new(),
                    support: Support::Real,
                    stage: Stage::Param,
                },
                SPAN,
            );
            let neg_scale = b.real_c(-0.05);
            let pot = b.map(MapOp::Mul, vec![red, neg_scale]);
            (pot, vec![x_a, x_ab], "valid_AB_A_B_emit")
        }
    };

    b.m.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr,
            scope,
            role: PotentialRole::Raw,
        },
        SPAN,
    );
    b.finish(format!("model_gen::shapes({tag})"))
}

fn gen_types_and_select(rng: &mut SplitMix64, idx: usize) -> GeneratedModel {
    let mut b = ModelBuilder::new(rng, &format!("ir_select_{idx}"));
    let x = b.add_param("x", Vec::new(), Support::Real);
    let xa = b.add_param("xa", vec![b.a], Support::Real);
    b.add_std_normal_prior(x, Vec::new());
    b.add_std_normal_prior(xa, vec![b.a]);
    let flag = b.add_bool_data("flag", Vec::new(), &[rng.gen_bool(1, 2)]);
    let flags_vals: Vec<bool> = (0..b.na).map(|_| rng.gen_bool(1, 2)).collect();
    let flags_a = b.add_bool_data("flags_a", vec![b.a], &flags_vals);
    let y_a = b.add_real_data("y_a", vec![b.a], ModelBuilder::rand_vec(rng, b.na));

    let mode = rng.gen_range(5);
    let (expr, scope, tag) = match mode {
        // Adversarial Bool inside numeric MapOp -> Pass 0 must reject!
        0 => {
            let rf = b.vref(flag);
            let rx = b.vref(x);
            let bad = if rng.gen_bool(1, 2) {
                b.map(MapOp::Add, vec![rf, rx])
            } else {
                b.map(MapOp::Exp, vec![rf])
            };
            (bad, vec![x], "bool_in_numeric_mapop")
        }
        // Nested dynamic select with untaken domain faults (`log(-x)`, `1 / (x - x)`)
        1 => {
            let rx = b.vref(x);
            let zero = b.real_c(0.0);
            let one = b.real_c(1.0);
            let c1 = b.map(MapOp::Gt, vec![rx, zero]);
            let c2 = b.map(MapOp::Le, vec![rx, one]);
            let neg_x = b.map(MapOp::Neg, vec![rx]);
            let pos_safe = b.map(MapOp::Add, vec![rx, one]);
            let log_pos = b.map(MapOp::Log, vec![pos_safe]);
            let neg_safe = b.map(MapOp::Add, vec![neg_x, one]);
            let log_neg = b.map(MapOp::Log, vec![neg_safe]);
            let x_minus_x = b.map(MapOp::Sub, vec![rx, rx]);
            let bad_div = b.map(MapOp::Div, vec![one, x_minus_x]);
            let false_c = b.bool_c(false);
            let guarded_div = b.map(MapOp::Select, vec![false_c, bad_div, log_pos]);
            let inner = b.map(MapOp::Select, vec![c2, guarded_div, rx]);
            let outer = b.map(MapOp::Select, vec![c1, inner, log_neg]);
            let scale = b.real_c(-0.1);
            let pot = b.map(MapOp::Mul, vec![outer, scale]);
            (pot, vec![x], "nested_select_untaken_faults")
        }
        // Vector select with static & dynamic bool conditions + logical ops (`&&`, `||`, `!`)
        2 => {
            let rxa = b.vref(xa);
            let rfa = b.vref(flags_a);
            let rf = b.vref(flag);
            let ry = b.vref(y_a);
            let zero = b.real_c(0.0);
            let cmp = b.map(MapOp::Gt, vec![rxa, zero]);
            let not_f = b.map(MapOp::Not, vec![rf]);
            let cond_a = b.map(MapOp::And, vec![rfa, not_f]);
            let cond = b.map(MapOp::Or, vec![cond_a, cmp]);
            let t_branch = b.map(MapOp::Softplus, vec![rxa]);
            let e_branch = b.map(MapOp::Add, vec![rxa, ry]);
            let sel = b.map(MapOp::Select, vec![cond, t_branch, e_branch]);
            let red = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::Sum,
                    arg: sel,
                    dims: vec![b.a],
                },
                SPAN,
            );
            let scale = b.real_c(-0.1);
            let pot = b.map(MapOp::Mul, vec![red, scale]);
            (pot, vec![xa], "vector_select_logical_ops")
        }
        // Untaken out-of-bounds static gather `y_t[nt]` guarded by `t < nt` inside `plate t in T`
        3 => {
            let yt = b.add_real_data("y_t", vec![b.t], ModelBuilder::rand_vec(rng, b.nt));
            let ryt = b.vref(yt);
            let idx_t = b.m.exprs.push(
                ExprKind::Atom {
                    atom: Atom::PlateIndex(b.t),
                    dims: Vec::new(),
                },
                SPAN,
            );
            #[allow(clippy::cast_possible_wrap)]
            let nt_c = b.int_c(b.nt as i64);
            let in_bounds = b.map(MapOp::Lt, vec![idx_t, nt_c]);
            let g_ok = b.m.exprs.push(
                ExprKind::Gather {
                    source: ryt,
                    dim: b.t,
                    axis: 0,
                    index: idx_t,
                },
                SPAN,
            );
            let g_oob = b.m.exprs.push(
                ExprKind::Gather {
                    source: ryt,
                    dim: b.t,
                    axis: 0,
                    index: nt_c,
                },
                SPAN,
            );
            let sel = b.map(MapOp::Select, vec![in_bounds, g_ok, g_oob]);
            let rx = b.vref(x);
            let prod = b.map(MapOp::Mul, vec![sel, rx]);
            let scale = b.real_c(-0.05);
            let pot = b.map(MapOp::Mul, vec![prod, scale]);
            b.m.add_factor(
                vec![b.t],
                FactorKind::Potential {
                    expr: pot,
                    scope: vec![x],
                    role: PotentialRole::Raw,
                },
                SPAN,
            );
            return b.finish("model_gen::select(untaken_oob_gather)".into());
        }
        // Comparison operators (`<, <=, >, >=, ==, !=`) feeding select
        _ => {
            let rx = b.vref(x);
            let thresh = b.real_c(0.3);
            let cmp_op = *rng.choose(&[
                MapOp::Lt,
                MapOp::Le,
                MapOp::Gt,
                MapOp::Ge,
                MapOp::Eq,
                MapOp::Ne,
            ]);
            let cond = b.map(cmp_op, vec![rx, thresh]);
            let b1 = b.map(MapOp::Tanh, vec![rx]);
            let b2 = b.map(MapOp::Sin, vec![rx]);
            let sel = b.map(MapOp::Select, vec![cond, b1, b2]);
            let scale = b.real_c(-0.2);
            let pot = b.map(MapOp::Mul, vec![sel, scale]);
            (pot, vec![x], "cmp_ops_select")
        }
    };

    b.m.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr,
            scope,
            role: PotentialRole::Raw,
        },
        SPAN,
    );
    b.finish(format!("model_gen::select({tag})"))
}

fn gen_shared_dag_plate_scan(rng: &mut SplitMix64, idx: usize) -> GeneratedModel {
    let mut b = ModelBuilder::new(rng, &format!("ir_scan_{idx}"));
    let phi = b.add_param("phi", Vec::new(), Support::Real);
    let mu = b.add_param("mu", Vec::new(), Support::Real);
    b.add_std_normal_prior(phi, Vec::new());
    b.add_std_normal_prior(mu, Vec::new());
    let s_dim =
        b.m.add_dim("S", Size::Dynamic("S".into()), DimKind::Seq, SPAN);
    let ns = 2 + rng.gen_range(3);
    b.bound = b.bound.clone().with_dim("S", ns);
    b.data_env = b.data_env.clone().with_dim("S", ns);

    let yt = b.add_real_data("yt", vec![b.t], ModelBuilder::rand_vec(rng, b.nt));
    let ys = b.add_real_data("ys", vec![s_dim], ModelBuilder::rand_vec(rng, ns));

    let same_dim = rng.gen_bool(1, 2);
    let scan_dim = if same_dim { b.t } else { s_dim };
    let scan_data = if same_dim { yt } else { ys };
    let output = if rng.gen_bool(1, 2) {
        ScanOutput::Final
    } else {
        ScanOutput::All
    };

    // Build a shared ExprId referencing outer plate index `PlateIndex(b.t)`!
    let t_idx = b.m.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(b.t),
            dims: Vec::new(),
        },
        SPAN,
    );
    let ryt = b.vref(yt);
    let shared_outer = b.m.exprs.push(
        ExprKind::Gather {
            source: ryt,
            dim: b.t,
            axis: 0,
            index: t_idx,
        },
        SPAN,
    );
    let rmu = b.vref(mu);
    let shared_expr = b.map(MapOp::Add, vec![shared_outer, rmu]);

    // Inner scan over `scan_dim` (same-dim OR distinct-dim) reusing `shared_expr`!
    let carry = b.m.add_var(
        "carry",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        SPAN,
    );
    let rcarry = b.vref(carry);
    let rphi = b.vref(phi);
    let s_idx = b.m.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(scan_dim),
            dims: Vec::new(),
        },
        SPAN,
    );
    let rsd = b.vref(scan_data);
    let cur_y = b.m.exprs.push(
        ExprKind::Gather {
            source: rsd,
            dim: scan_dim,
            axis: 0,
            index: s_idx,
        },
        SPAN,
    );
    let damp = b.map(MapOp::Tanh, vec![rphi]);
    let scaled_carry = b.map(MapOp::Mul, vec![damp, rcarry]);
    let step1 = b.map(MapOp::Add, vec![scaled_carry, cur_y]);
    // Re-use the EXACT same `shared_expr` ExprId inside the inner scan body!
    let step_body = b.map(MapOp::Add, vec![step1, shared_expr]);

    let scan_expr = b.m.exprs.push(
        ExprKind::Scan {
            seq_dim: scan_dim,
            init: shared_expr,
            carry_var: carry,
            body: step_body,
            output,
        },
        SPAN,
    );

    let final_val = match output {
        ScanOutput::Final => scan_expr,
        ScanOutput::All => b.m.exprs.push(
            ExprKind::Reduce {
                op: ReduceOp::Sum,
                arg: scan_expr,
                dims: vec![scan_dim],
            },
            SPAN,
        ),
    };
    let comb = b.map(MapOp::Add, vec![final_val, shared_expr]);
    let scale = b.real_c(-0.05);
    let pot = b.map(MapOp::Mul, vec![comb, scale]);
    b.m.add_factor(
        vec![b.t],
        FactorKind::Potential {
            expr: pot,
            scope: vec![phi, mu],
            role: PotentialRole::Raw,
        },
        SPAN,
    );
    b.finish(format!(
        "model_gen::shared_dag_scan(same_dim={same_dim}, output={output:?})"
    ))
}

fn gen_constrained_and_kernels(rng: &mut SplitMix64, idx: usize) -> GeneratedModel {
    let mut b = ModelBuilder::new(rng, &format!("ir_kern_{idx}"));
    let zero = b.real_c(0.0);
    let lo = b.real_c(0.05);
    let hi = b.real_c(0.95);
    let mu = b.add_param("mu", Vec::new(), Support::Real);
    let sigma = b.add_param("sigma", Vec::new(), Support::Lower(zero));
    let p_mix = b.add_param("p_mix", Vec::new(), Support::Interval(lo, hi));
    let ord = b.add_param("ord", vec![b.a], Support::Ordered(b.a));
    let simp = b.add_param("simp", vec![b.a], Support::Simplex(b.a));

    b.add_std_normal_prior(mu, Vec::new());
    let two = b.real_c(2.0);
    let rsig = b.vref(sigma);
    b.m.add_factor(
        Vec::new(),
        FactorKind::Dist {
            role: FactorRole::Latent,
            value: rsig,
            family: DistFamily::HalfNormal,
            args: vec![two],
        },
        SPAN,
    );
    let rp = b.vref(p_mix);
    b.m.add_factor(
        Vec::new(),
        FactorKind::Dist {
            role: FactorRole::Latent,
            value: rp,
            family: DistFamily::Beta,
            args: vec![two, two],
        },
        SPAN,
    );
    b.add_std_normal_prior(ord, vec![b.a]);
    let alpha = b.add_real_data("alpha", vec![b.a], vec![1.5; b.na]);
    let ralpha = b.vref(alpha);
    let rsimp = b.vref(simp);
    b.m.add_factor(
        Vec::new(),
        FactorKind::Dist {
            role: FactorRole::Latent,
            value: rsimp,
            family: DistFamily::Dirichlet,
            args: vec![ralpha],
        },
        SPAN,
    );

    let y = b.add_real_data("y", vec![b.a], ModelBuilder::rand_vec(rng, b.na));
    let y_bin = b.add_int_data(
        "y_bin",
        vec![b.a],
        (0..b.na).map(|_| i64::from(rng.gen_bool(1, 2))).collect(),
    );

    let rmu = b.vref(mu);
    let ry = b.vref(y);
    let rord = b.vref(ord);
    let rbin = b.vref(y_bin);
    let nu = b.real_c(4.5);

    // Observed distributions covering Cauchy, StudentT, BernoulliLogit
    let a_idx = b.m.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(b.a),
            dims: Vec::new(),
        },
        SPAN,
    );
    let y_i = b.m.exprs.push(
        ExprKind::Gather {
            source: ry,
            dim: b.a,
            axis: 0,
            index: a_idx,
        },
        SPAN,
    );
    let ybin_i = b.m.exprs.push(
        ExprKind::Gather {
            source: rbin,
            dim: b.a,
            axis: 0,
            index: a_idx,
        },
        SPAN,
    );
    let ord_i = b.m.exprs.push(
        ExprKind::Gather {
            source: rord,
            dim: b.a,
            axis: 0,
            index: a_idx,
        },
        SPAN,
    );
    b.m.add_factor(
        vec![b.a],
        FactorKind::Dist {
            role: FactorRole::Observed,
            value: y_i,
            family: DistFamily::Cauchy,
            args: vec![rmu, rsig],
        },
        SPAN,
    );
    b.m.add_factor(
        vec![b.a],
        FactorKind::Dist {
            role: FactorRole::Observed,
            value: y_i,
            family: DistFamily::StudentT,
            args: vec![nu, ord_i, rsig],
        },
        SPAN,
    );
    b.m.add_factor(
        vec![b.a],
        FactorKind::Dist {
            role: FactorRole::Observed,
            value: ybin_i,
            family: DistFamily::BernoulliLogit,
            args: vec![ord_i],
        },
        SPAN,
    );

    let lp_norm1 = b.m.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(DensityKernel::NormalLpdf.as_str()),
            args: vec![ry, rord, rsig],
        },
        SPAN,
    );
    let lp_norm2 = b.m.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(DensityKernel::NormalLpdf.as_str()),
            args: vec![ry, rmu, rsig],
        },
        SPAN,
    );
    let mixed = b.map(MapOp::LogMix, vec![rp, lp_norm1, lp_norm2]);
    let lae = b.map(MapOp::LogAddExp, vec![lp_norm1, mixed]);
    let log_simp = b.map(MapOp::Log, vec![rsimp]);
    let lse_simp = b.m.exprs.push(
        ExprKind::Reduce {
            op: ReduceOp::LogSumExp,
            arg: log_simp,
            dims: vec![b.a],
        },
        SPAN,
    );
    let total = b.map(MapOp::Add, vec![lae, lse_simp]);

    b.m.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr: total,
            scope: vec![mu, sigma, p_mix, ord, simp],
            role: PotentialRole::Raw,
        },
        SPAN,
    );
    b.m.add_emit(
        "pred_mean",
        rmu,
        Ty {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Real,
            stage: Stage::Param,
        },
        SPAN,
    );
    b.finish("model_gen::constrained_and_kernels".into())
}

fn gen_random_expr_dag(rng: &mut SplitMix64, idx: usize) -> GeneratedModel {
    let mut b = ModelBuilder::new(rng, &format!("ir_dag_{idx}"));
    let x = b.add_param("x", Vec::new(), Support::Real);
    let y = b.add_param("y", Vec::new(), Support::Real);
    let xa = b.add_param("xa", vec![b.a], Support::Real);
    b.add_std_normal_prior(x, Vec::new());
    b.add_std_normal_prior(y, Vec::new());
    b.add_std_normal_prior(xa, vec![b.a]);

    let zero = b.real_c(0.0);
    let one = b.real_c(1.0);
    let half = b.real_c(0.5);
    let mut sc_pool = vec![b.vref(x), b.vref(y), one, half];
    let mut vec_pool = vec![b.vref(xa)];

    // Build shared scalar DAG nodes using diverse MapOps + nested select
    for _ in 0..5 {
        let e1 = *rng.choose(&sc_pool);
        let e2 = *rng.choose(&sc_pool);
        let next = match rng.gen_range(12) {
            0 => b.map(MapOp::Add, vec![e1, e2]),
            1 => b.map(MapOp::Sub, vec![e1, e2]),
            2 => b.map(MapOp::Mul, vec![e1, e2]),
            3 => b.map(MapOp::LogAddExp, vec![e1, e2]),
            4 => {
                // Stable log(1 + exp(e)) / log(exp(e1) + exp(e2)) patterns to trigger Pass 1
                let ee = b.map(MapOp::Exp, vec![e1]);
                let p1 = b.map(MapOp::Add, vec![one, ee]);
                b.map(MapOp::Log, vec![p1])
            }
            5 => {
                let op = *rng.choose(&[
                    MapOp::Tanh,
                    MapOp::Sigmoid,
                    MapOp::Softplus,
                    MapOp::Sin,
                    MapOp::Cos,
                    MapOp::Atan,
                    MapOp::Expm1,
                    MapOp::Relu,
                    MapOp::CauchitInv,
                    MapOp::TanHalfInv,
                    MapOp::NormalCdf,
                    MapOp::PhiApprox,
                ]);
                b.map(op, vec![e1])
            }
            6 => {
                // Guarded lgamma on positive domain
                let abs_e = b.map(MapOp::Abs, vec![e1]);
                let pos_e = b.map(MapOp::Add, vec![abs_e, half]);
                b.map(MapOp::Lgamma, vec![pos_e])
            }
            7 => {
                // Guarded log_diff_exp(hi, lo) with hi > lo
                let hi = b.map(MapOp::Add, vec![e1, one]);
                b.map(MapOp::LogDiffExp, vec![hi, e1])
            }
            8 => {
                // Guarded logit on (0, 1)
                let sig = b.map(MapOp::Sigmoid, vec![e1]);
                b.map(MapOp::Logit, vec![sig])
            }
            9 => {
                // Integer power on possibly negative base
                let exp_c = b.real_c(f64::from(*rng.choose(&[-1_i32, 0, 1, 2, 3])));
                let safe_base = if rng.gen_bool(1, 2) {
                    let a = b.map(MapOp::Abs, vec![e1]);
                    b.map(MapOp::Add, vec![a, half])
                } else {
                    e1
                };
                b.map(MapOp::Pow, vec![safe_base, exp_c])
            }
            10 => {
                let cmp = *rng.choose(&[MapOp::Lt, MapOp::Le, MapOp::Gt, MapOp::Ge]);
                let c = b.map(cmp, vec![e1, zero]);
                b.map(MapOp::Select, vec![c, e1, e2])
            }
            _ => {
                let p = b.map(MapOp::Sigmoid, vec![e1]);
                b.map(MapOp::LogMix, vec![p, e1, e2])
            }
        };
        sc_pool.push(next);
    }

    // Build vector DAG nodes + all 6 ReduceOps + nested plate select
    let v0 = vec_pool[0];
    let s_last = *sc_pool.last().expect("non-empty");
    let v1 = b.map(MapOp::Add, vec![v0, s_last]);
    let c_vec = b.map(MapOp::Gt, vec![v1, zero]);
    let v_sel = b.map(MapOp::Select, vec![c_vec, v1, v0]);
    vec_pool.push(v_sel);

    let red_op = *rng.choose(&[
        ReduceOp::Sum,
        ReduceOp::Prod,
        ReduceOp::LogSumExp,
        ReduceOp::Max,
        ReduceOp::Min,
        ReduceOp::Mean,
    ]);
    let red = b.m.exprs.push(
        ExprKind::Reduce {
            op: red_op,
            arg: *vec_pool.last().expect("non-empty"),
            dims: vec![b.a],
        },
        SPAN,
    );
    let combined = b.map(MapOp::Add, vec![red, s_last]);
    let damp = b.real_c(-0.02);
    let pot = b.map(MapOp::Mul, vec![combined, damp]);
    b.m.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr: pot,
            scope: vec![x, y, xa],
            role: PotentialRole::Raw,
        },
        SPAN,
    );
    b.finish(format!("model_gen::random_dag(red={red_op:?})"))
}

fn gen_repeated_axis_and_dep_bounds(rng: &mut SplitMix64, idx: usize) -> GeneratedModel {
    let mut b = ModelBuilder::new(rng, &format!("ir_rep_{idx}"));
    if rng.gen_bool(1, 2) {
        // Parameter-dependent support bounds: lo ~ normal(0, 1), mid: interval(lo, hi)
        let lo = b.add_param("lo", Vec::new(), Support::Real);
        let rlo = b.vref(lo);
        let half = b.real_c(0.5);
        let lo_plus = b.map(MapOp::Add, vec![rlo, half]);
        let hi = b.add_param("hi", Vec::new(), Support::Lower(lo_plus));
        let rhi = b.vref(hi);
        let mid = b.add_param("mid", Vec::new(), Support::Interval(rlo, rhi));
        let rmid = b.vref(mid);
        b.add_std_normal_prior(lo, Vec::new());
        let two = b.real_c(2.0);
        b.m.add_factor(
            Vec::new(),
            FactorKind::Dist {
                role: FactorRole::Latent,
                value: rhi,
                family: DistFamily::Normal,
                args: vec![lo_plus, two],
            },
            SPAN,
        );
        b.m.add_factor(
            Vec::new(),
            FactorKind::Dist {
                role: FactorRole::Latent,
                value: rmid,
                family: DistFamily::Normal,
                args: vec![rlo, two],
            },
            SPAN,
        );
        b.finish("model_gen::dep_bounds".into())
    } else {
        // Repeated-axis `[A, A]` partial reduction (`Reduce` 1 axis -> `[A]`) + Gather on axis 0/1
        let x_a = b.add_param("x_a", vec![b.a], Support::Real);
        b.add_std_normal_prior(x_a, vec![b.a]);
        let sq = b.add_real_data(
            "sq",
            vec![b.a, b.a],
            ModelBuilder::rand_vec(rng, b.na * b.na),
        );
        let rsq = b.vref(sq);
        let rxa = b.vref(x_a);
        let op = *rng.choose(&[
            ReduceOp::Sum,
            ReduceOp::LogSumExp,
            ReduceOp::Mean,
            ReduceOp::Max,
        ]);
        let red1 = b.m.exprs.push(
            ExprKind::Reduce {
                op,
                arg: rsq,
                dims: vec![b.a],
            },
            SPAN,
        );
        let sum_v = b.map(MapOp::Add, vec![red1, rxa]);
        let total = b.m.exprs.push(
            ExprKind::Reduce {
                op: ReduceOp::Sum,
                arg: sum_v,
                dims: vec![b.a],
            },
            SPAN,
        );
        // Also gather along axis 0 or axis 1 of `[A, A]` inside plate A
        let a_idx = b.m.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(b.a),
                dims: Vec::new(),
            },
            SPAN,
        );
        let axis = rng.gen_range(2);
        let row_or_col = b.m.exprs.push(
            ExprKind::Gather {
                source: rsq,
                dim: b.a,
                axis,
                index: a_idx,
            },
            SPAN,
        );
        let prod = b.map(MapOp::Mul, vec![row_or_col, rxa]);
        let red_rc = b.m.exprs.push(
            ExprKind::Reduce {
                op: ReduceOp::Sum,
                arg: prod,
                dims: vec![b.a],
            },
            SPAN,
        );
        let damp = b.real_c(-0.05);
        let p1 = b.map(MapOp::Mul, vec![total, damp]);
        let p2 = b.map(MapOp::Mul, vec![red_rc, damp]);
        b.m.add_factor(
            Vec::new(),
            FactorKind::Potential {
                expr: p1,
                scope: vec![x_a],
                role: PotentialRole::Raw,
            },
            SPAN,
        );
        b.m.add_factor(
            vec![b.a],
            FactorKind::Potential {
                expr: p2,
                scope: vec![x_a],
                role: PotentialRole::Raw,
            },
            SPAN,
        );
        b.finish(format!(
            "model_gen::repeated_AA_partial_reduce_gather(op={op:?},axis={axis})"
        ))
    }
}

fn gen_dynamic_logic_vec_select_and_contract(rng: &mut SplitMix64, idx: usize) -> GeneratedModel {
    let mut b = ModelBuilder::new(rng, &format!("ir_dyn_{idx}"));
    let x = b.add_param("x", Vec::new(), Support::Real);
    let y = b.add_param("y", Vec::new(), Support::Real);
    let xa = b.add_param("xa", vec![b.a], Support::Real);
    let wab = b.add_param("wab", vec![b.a, b.b], Support::Real);
    b.add_std_normal_prior(x, Vec::new());
    b.add_std_normal_prior(y, Vec::new());
    b.add_std_normal_prior(xa, vec![b.a]);
    b.add_std_normal_prior(wab, vec![b.a, b.b]);

    let zero = b.real_c(0.0);
    let one = b.real_c(1.0);
    let mode = rng.gen_range(5);
    let (expr, scope, tag) = match mode {
        // Dynamic Param-stage `&&`, `||`, `!` inside `select` with untaken domain faults!
        0 => {
            let rx = b.vref(x);
            let ry = b.vref(y);
            let cx = b.map(MapOp::Gt, vec![rx, zero]);
            let cy = b.map(MapOp::Gt, vec![ry, zero]);
            let logic_mode = rng.gen_range(3);
            let (cond, then_e, else_e) = match logic_mode {
                0 => {
                    // `(x > 0) && (y > 0)` guards `log(x) + log(y)`!
                    let c = b.map(MapOp::And, vec![cx, cy]);
                    let lx = b.map(MapOp::Log, vec![rx]);
                    let ly = b.map(MapOp::Log, vec![ry]);
                    let t = b.map(MapOp::Add, vec![lx, ly]);
                    let e = b.map(MapOp::Add, vec![rx, ry]);
                    (c, t, e)
                }
                1 => {
                    // `!(x > 0)` guards `log(-x + 1e-3)` vs `log(x)`!
                    let c = b.map(MapOp::Not, vec![cx]);
                    let nx = b.map(MapOp::Neg, vec![rx]);
                    let eps = b.real_c(1e-3);
                    let nxe = b.map(MapOp::Add, vec![nx, eps]);
                    let t = b.map(MapOp::Log, vec![nxe]);
                    let e = b.map(MapOp::Log, vec![rx]);
                    (c, t, e)
                }
                _ => {
                    // `(x > 0) || (y > 0)` guards `log(max_pos)` via softplus / else `log(-x - y + 1e-3)`
                    let c = b.map(MapOp::Or, vec![cx, cy]);
                    let s = b.map(MapOp::Add, vec![rx, ry]);
                    let neg_s = b.map(MapOp::Neg, vec![s]);
                    let eps = b.real_c(1e-3);
                    let safe = b.map(MapOp::Add, vec![neg_s, eps]);
                    let t = b.map(MapOp::Softplus, vec![s]);
                    let e = b.map(MapOp::Log, vec![safe]);
                    (c, t, e)
                }
            };
            let sel = b.map(MapOp::Select, vec![cond, then_e, else_e]);
            let scale = b.real_c(-0.05);
            let pot = b.map(MapOp::Mul, vec![sel, scale]);
            (pot, vec![x, y], "dynamic_param_bool_logic_select")
        }
        // Dynamic vector condition `[A]` selecting between `[A, B]` and `[B]` with untaken `log(-xa)`
        1 => {
            let rxa = b.vref(xa);
            let rwab = b.vref(wab);
            let cond = b.map(MapOp::Gt, vec![rxa, zero]);
            let log_pos = b.map(MapOp::Log, vec![rxa]);
            let t_ab = b.map(MapOp::Add, vec![rwab, log_pos]);
            let nxa = b.map(MapOp::Neg, vec![rxa]);
            let eps = b.real_c(1e-3);
            let safe_neg = b.map(MapOp::Add, vec![nxa, eps]);
            let log_neg = b.map(MapOp::Log, vec![safe_neg]);
            let e_ab = b.map(MapOp::Sub, vec![rwab, log_neg]);
            let sel = b.map(MapOp::Select, vec![cond, t_ab, e_ab]);
            let red = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::Sum,
                    arg: sel,
                    dims: vec![b.a, b.b],
                },
                SPAN,
            );
            let scale = b.real_c(-0.05);
            let pot = b.map(MapOp::Mul, vec![red, scale]);
            (pot, vec![xa, wab], "dynamic_vec_cond_AB_untaken_log")
        }
        // Dynamic `select` guarding `log_diff_exp(max, min)`
        2 => {
            let rx = b.vref(x);
            let ry = b.vref(y);
            let eps = b.real_c(0.2);
            let c = b.map(MapOp::Gt, vec![rx, ry]);
            let x_hi = b.map(MapOp::Add, vec![rx, eps]);
            let y_hi = b.map(MapOp::Add, vec![ry, eps]);
            let lde1 = b.map(MapOp::LogDiffExp, vec![x_hi, ry]);
            let lde2 = b.map(MapOp::LogDiffExp, vec![y_hi, rx]);
            let sel = b.map(MapOp::Select, vec![c, lde1, lde2]);
            let scale = b.real_c(-0.05);
            let pot = b.map(MapOp::Mul, vec![sel, scale]);
            (pot, vec![x, y], "dynamic_select_log_diff_exp")
        }
        // `Contract` transposing `[A, B] -> [B, A]` then adding `[B, A]` data!
        3 => {
            let d_ba = b.add_real_data(
                "d_ba",
                vec![b.b, b.a],
                ModelBuilder::rand_vec(rng, b.nb * b.na),
            );
            let rwab = b.vref(wab);
            let rdba = b.vref(d_ba);
            let trans = b.m.exprs.push(
                ExprKind::Contract {
                    inputs: vec![(rwab, vec![b'i', b'j'])],
                    output: vec![b'j', b'i'],
                },
                SPAN,
            );
            let sum = b.map(MapOp::Add, vec![trans, rdba]);
            let red = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::LogSumExp,
                    arg: sum,
                    dims: vec![b.b, b.a],
                },
                SPAN,
            );
            let scale = b.real_c(-0.05);
            let pot = b.map(MapOp::Mul, vec![red, scale]);
            (pot, vec![wab], "contract_transpose_then_add_BA")
        }
        // Vector-carry `Scan` over `T` with carry shape `[A]`
        _ => {
            let rxa = b.vref(xa);
            let rx = b.vref(x);
            let carry = b.m.add_var(
                "vcarry",
                VarKind::Deterministic,
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![b.a],
                    support: Support::Real,
                    stage: Stage::Param,
                },
                None,
                SPAN,
            );
            let rc = b.vref(carry);
            let damp = b.map(MapOp::Tanh, vec![rx]);
            let prod = b.map(MapOp::Mul, vec![damp, rc]);
            let step = b.map(MapOp::Add, vec![prod, one]);
            let output = if rng.gen_bool(1, 2) {
                ScanOutput::Final
            } else {
                ScanOutput::All
            };
            let scan = b.m.exprs.push(
                ExprKind::Scan {
                    seq_dim: b.t,
                    init: rxa,
                    carry_var: carry,
                    body: step,
                    output,
                },
                SPAN,
            );
            let reduce_dims = match output {
                ScanOutput::Final => vec![b.a],
                ScanOutput::All => vec![b.t, b.a],
            };
            let red = b.m.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::Sum,
                    arg: scan,
                    dims: reduce_dims,
                },
                SPAN,
            );
            let scale = b.real_c(-0.05);
            let pot = b.map(MapOp::Mul, vec![red, scale]);
            (pot, vec![x, xa], "vector_carry_scan")
        }
    };

    b.m.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr,
            scope,
            role: PotentialRole::Raw,
        },
        SPAN,
    );
    b.finish(format!("model_gen::dyn_logic({tag})"))
}

pub(crate) fn generate_model_case(rng: &mut SplitMix64, idx: usize) -> GeneratedModel {
    match rng.gen_range(7) {
        0 => gen_shapes_and_broadcasts(rng, idx),
        1 => gen_types_and_select(rng, idx),
        2 => gen_shared_dag_plate_scan(rng, idx),
        3 => gen_constrained_and_kernels(rng, idx),
        4 => gen_random_expr_dag(rng, idx),
        5 => gen_repeated_axis_and_dep_bounds(rng, idx),
        _ => gen_dynamic_logic_vec_select_and_contract(rng, idx),
    }
}
