/*
 * numenomics_interrupt_trampoline.c
 *
 * C-side R_ToplevelExec + R_tryCatchError interrupt protection trampoline for
 * R callbacks invoked from Rust.
 *
 * WHY THIS EXISTS:
 * `R_tryCatchError()` catches ONLY R `error` conditions and does NOT catch user
 * interrupts (`R_CheckUserInterrupt()` / SIGINT), which perform a C `longjmp()`
 * directly through any live Rust stack frames (immediate undefined behavior,
 * leaked Drop guards, and leaked `R_PreserveObject` roots).
 *
 * CONTRACT:
 * 1. Every R callback invoked from Rust MUST execute on R's main OS thread
 *    (`ExecutionAffinity::CallerThreadOnly`) via `numenomics_r_eval_protected()`.
 * 2. Inside `R_ToplevelExec()`, we wrap user evaluation in `R_tryCatchError()`:
 *    - R `error` conditions (`stop()` / `Rf_error()`) are caught by the error
 *      handler, which records `payload.had_error = 1` and copies the condition
 *      message without longjmping out of `R_ToplevelExec()`.
 *    - User interrupts (`SIGINT` / `R_CheckUserInterrupt()`) bypass
 *      `R_tryCatchError()` and jump to `R_ToplevelExec()`, leaving
 *      `payload.completed == 0 && payload.had_error == 0`.
 *    - Crucially, we NEVER re-call `R_CheckUserInterrupt()` after `R_ToplevelExec()`
 *      returns (R already cleared `R_interrupts_pending` when taking the jump).
 * 3. Instead, we propagate structured status (`NUMENOMICS_R_EVAL_INTERRUPTED` or
 *    `NUMENOMICS_R_EVAL_ERROR`) cleanly back to Rust. Rust drops all samplers,
 *    scratch buffers, and `Arc` handles, then returns to the outermost C/R `.Call`
 *    boundary, which calls `numenomics_r_finalize_pending_interrupt()` to invoke
 *    `Rf_onintr()` / `Rf_error()` ONLY AFTER every Rust stack frame has unwound!
 */

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Utils.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define NUMENOMICS_R_EVAL_OK           0
#define NUMENOMICS_R_EVAL_ERROR       -2
#define NUMENOMICS_R_EVAL_INTERRUPTED -3

/* Callback payload passed through R_ToplevelExec + R_tryCatchError. */
typedef struct {
    SEXP fn;               /* Rooted R closure: function(theta_vec) -> numeric */
    const double *theta;   /* Read-only input vector of length `dim` */
    size_t dim;            /* Parameter dimension */
    double out_lp;         /* Scalar log-density output */
    double *out_grad;      /* Optional gradient buffer (NULL for log_density only) */
    int completed;         /* Set to 1 iff R evaluation returned normally */
    int had_error;         /* Set to 1 iff R_tryCatchError caught an R error condition */
    char err_msg[512];     /* Captured diagnostic message */
} NumenomicsREvalPayload;

/* Deferred unwind state raised ONLY after all Rust stack frames have unwound. */
static volatile int g_numenomics_r_pending_interrupt = 0;
static volatile int g_numenomics_r_pending_error = 0;
static char g_numenomics_r_pending_error_msg[512] = {0};

static void copy_cstr_bounded(char *dst, size_t dst_cap, const char *src) {
    if (dst == NULL || dst_cap == 0) {
        return;
    }
    if (src == NULL) {
        dst[0] = '\0';
        return;
    }
    size_t len = strlen(src);
    if (len >= dst_cap) {
        len = dst_cap - 1;
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
}

/*
 * Check whether R has a pending user interrupt without longjmping across Rust frames.
 * Runs `R_CheckUserInterrupt()` inside `R_ToplevelExec()`.
 */
static void check_interrupt_inner(void *unused) {
    (void)unused;
    R_CheckUserInterrupt();
}

int numenomics_r_check_interrupt_safe(void) {
    if (g_numenomics_r_pending_interrupt) {
        return 1;
    }
    if (!R_ToplevelExec(check_interrupt_inner, NULL)) {
        g_numenomics_r_pending_interrupt = 1;
        return 1;
    }
    return 0;
}

/*
 * Body executed inside R_tryCatchError: invokes the user R closure and validates
 * its numeric return value. Any `stop()` / `Rf_error()` is intercepted by
 * `eval_error_handler`; any `SIGINT` / `R_CheckUserInterrupt()` unwinds directly
 * to the enclosing `R_ToplevelExec`.
 */
static SEXP eval_call_body(void *data) {
    NumenomicsREvalPayload *p = (NumenomicsREvalPayload *)data;

    /* Cooperative interrupt check before invoking user R code. */
    R_CheckUserInterrupt();

    SEXP theta_sexp = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)p->dim));
    memcpy(REAL(theta_sexp), p->theta, p->dim * sizeof(double));

    SEXP call = PROTECT(Rf_lang2(p->fn, theta_sexp));
    SEXP res = PROTECT(Rf_eval(call, R_GlobalEnv));

    if (p->out_grad == NULL) {
        if (!Rf_isReal(res) || Rf_xlength(res) != 1) {
            UNPROTECT(3);
            Rf_error("numenomics R log_density callback must return numeric(1)");
        }
        p->out_lp = REAL(res)[0];
    } else {
        /* Expected: numeric vector of length (1 + dim): c(log_density, grad...). */
        if (!Rf_isReal(res) || (size_t)Rf_xlength(res) != 1 + p->dim) {
            UNPROTECT(3);
            Rf_error("numenomics R log_density_grad callback must return numeric(1 + dim)");
        }
        const double *vals = REAL(res);
        p->out_lp = vals[0];
        memcpy(p->out_grad, vals + 1, p->dim * sizeof(double));
    }

    p->completed = 1;
    UNPROTECT(3);
    return R_NilValue;
}

/*
 * Handler invoked by R_tryCatchError when an R error condition is raised.
 * Records `had_error = 1` and captures the condition message without longjmping.
 */
static SEXP eval_error_handler(SEXP cond, void *data) {
    NumenomicsREvalPayload *p = (NumenomicsREvalPayload *)data;
    p->had_error = 1;

    SEXP msg_call = PROTECT(Rf_lang2(Rf_install("conditionMessage"), cond));
    SEXP msg_sexp = PROTECT(Rf_eval(msg_call, R_BaseEnv));
    if (Rf_isString(msg_sexp) && Rf_xlength(msg_sexp) >= 1) {
        copy_cstr_bounded(p->err_msg, sizeof(p->err_msg), CHAR(STRING_ELT(msg_sexp, 0)));
    } else {
        copy_cstr_bounded(p->err_msg, sizeof(p->err_msg), "R error condition caught at C trampoline");
    }
    UNPROTECT(2);
    return R_NilValue;
}

static void eval_r_callback_inner(void *data) {
    (void)R_tryCatchError(eval_call_body, data, eval_error_handler, data);
}

/*
 * Protected entry point callable from Rust (`extern "C"`).
 *
 * Guarantees:
 * - ZERO `longjmp` across live Rust frames (catches both `Rf_error` via
 *   `R_tryCatchError` and `R_CheckUserInterrupt` via `R_ToplevelExec`).
 * - NEVER re-checks an interrupt that R already consumed during the jump.
 * - Writes diagnostic details into `err_buf` and returns a structured status code.
 */
int numenomics_r_eval_protected(
    SEXP fn,
    const double *theta,
    size_t dim,
    double *out_lp,
    double *out_grad,
    uint8_t *err_buf,
    size_t err_buf_len,
    size_t *err_written
) {
    NumenomicsREvalPayload payload;
    memset(&payload, 0, sizeof(payload));
    payload.fn = fn;
    payload.theta = theta;
    payload.dim = dim;
    payload.out_grad = out_grad;

    Rboolean ok = R_ToplevelExec(eval_r_callback_inner, &payload);
    if (ok && payload.completed && !payload.had_error) {
        *out_lp = payload.out_lp;
        if (err_written != NULL) {
            *err_written = 0;
        }
        return NUMENOMICS_R_EVAL_OK;
    }

    int status;
    const char *msg;
    if (payload.had_error) {
        status = NUMENOMICS_R_EVAL_ERROR;
        msg = payload.err_msg[0] != '\0'
            ? payload.err_msg
            : "R error condition caught safely at C trampoline";
        g_numenomics_r_pending_error = 1;
        copy_cstr_bounded(
            g_numenomics_r_pending_error_msg,
            sizeof(g_numenomics_r_pending_error_msg),
            msg
        );
    } else {
        /*
         * R_ToplevelExec caught a nonlocal exit that bypassed R_tryCatchError
         * (user interrupt / SIGINT). Do NOT re-call R_CheckUserInterrupt() here
         * because R already cleared its pending flag when taking the jump.
         */
        status = NUMENOMICS_R_EVAL_INTERRUPTED;
        msg = "R user interrupt (SIGINT) caught safely at C trampoline";
        g_numenomics_r_pending_interrupt = 1;
    }

    if (err_buf != NULL && err_buf_len > 0) {
        size_t len = strlen(msg);
        if (len > err_buf_len) {
            len = err_buf_len;
        }
        memcpy(err_buf, msg, len);
        if (err_written != NULL) {
            *err_written = len;
        }
    } else if (err_written != NULL) {
        *err_written = 0;
    }

    return status;
}

/* Callback payload for batched protected evaluation through R_ToplevelExec + R_tryCatchError. */
typedef struct {
    SEXP fn;                /* Rooted R closure: function(thetas_mat) -> numeric vector or (1+dim) x n_rows matrix */
    const double *thetas;   /* Read-only row-major [n_rows, dim] input buffer (= column-major dim x n_rows in R) */
    size_t n_rows;          /* Batch size B */
    size_t dim;             /* Parameter dimension D */
    double *out_lps;        /* Output log-density buffer of length n_rows */
    double *out_grads;      /* Optional row-major [n_rows, dim] gradient buffer (NULL for log_density only) */
    int completed;          /* Set to 1 iff R evaluation returned normally */
    int had_error;          /* Set to 1 iff R_tryCatchError caught an R error condition */
    char err_msg[512];      /* Captured diagnostic message */
} NumenomicsRBatchEvalPayload;

static SEXP eval_batch_call_body(void *data) {
    NumenomicsRBatchEvalPayload *p = (NumenomicsRBatchEvalPayload *)data;

    /* Cooperative interrupt check before invoking user R code. */
    R_CheckUserInterrupt();

    /*
     * Allocate a dim x n_rows column-major R matrix.
     * Column b holds theta_b[0..dim], matching Rust's row-major [n_rows, dim]
     * layout identically with a single memcpy and zero transpose.
     */
    SEXP theta_mat = PROTECT(Rf_allocMatrix(REALSXP, (int)p->dim, (int)p->n_rows));
    if (p->dim > 0) {
        memcpy(REAL(theta_mat), p->thetas, p->n_rows * p->dim * sizeof(double));
    }

    SEXP call = PROTECT(Rf_lang2(p->fn, theta_mat));
    SEXP res = PROTECT(Rf_eval(call, R_GlobalEnv));

    if (p->out_grads == NULL) {
        if (!Rf_isReal(res) || (size_t)Rf_xlength(res) != p->n_rows) {
            UNPROTECT(3);
            Rf_error("numenomics R batch log_density callback must return numeric(n_rows)");
        }
        memcpy(p->out_lps, REAL(res), p->n_rows * sizeof(double));
    } else {
        /* Expected: numeric matrix of shape (1 + dim) x n_rows; column b is c(lp_b, grad_b...). */
        if (!Rf_isReal(res) ||
            !Rf_isMatrix(res) ||
            (size_t)Rf_nrows(res) != 1 + p->dim ||
            (size_t)Rf_ncols(res) != p->n_rows) {
            UNPROTECT(3);
            Rf_error("numenomics R batch log_density_grad callback must return a (1 + dim) x n_rows numeric matrix");
        }
        const double *vals = REAL(res);
        const size_t stride = 1 + p->dim;
        for (size_t b = 0; b < p->n_rows; ++b) {
            const double *col = vals + b * stride;
            p->out_lps[b] = col[0];
            if (p->dim > 0) {
                memcpy(p->out_grads + b * p->dim, col + 1, p->dim * sizeof(double));
            }
        }
    }

    p->completed = 1;
    UNPROTECT(3);
    return R_NilValue;
}

static SEXP eval_batch_error_handler(SEXP cond, void *data) {
    NumenomicsRBatchEvalPayload *p = (NumenomicsRBatchEvalPayload *)data;
    p->had_error = 1;

    SEXP msg_call = PROTECT(Rf_lang2(Rf_install("conditionMessage"), cond));
    SEXP msg_sexp = PROTECT(Rf_eval(msg_call, R_BaseEnv));
    if (Rf_isString(msg_sexp) && Rf_xlength(msg_sexp) >= 1) {
        copy_cstr_bounded(p->err_msg, sizeof(p->err_msg), CHAR(STRING_ELT(msg_sexp, 0)));
    } else {
        copy_cstr_bounded(p->err_msg, sizeof(p->err_msg), "R error condition caught at C batch trampoline");
    }
    UNPROTECT(2);
    return R_NilValue;
}

static void eval_r_batch_callback_inner(void *data) {
    (void)R_tryCatchError(eval_batch_call_body, data, eval_batch_error_handler, data);
}

static void write_err_msg(
    const char *msg,
    uint8_t *err_buf,
    size_t err_buf_len,
    size_t *err_written
) {
    if (err_buf != NULL && err_buf_len > 0) {
        size_t len = strlen(msg);
        if (len > err_buf_len) {
            len = err_buf_len;
        }
        memcpy(err_buf, msg, len);
        if (err_written != NULL) {
            *err_written = len;
        }
    } else if (err_written != NULL) {
        *err_written = 0;
    }
}

/*
 * Batched protected entry point callable from Rust (`extern "C"`).
 *
 * Evaluates `n_rows` parameter vectors packed row-major as `[n_rows, dim]` in a
 * single `R_ToplevelExec` + `R_tryCatchError` invocation, passing a `dim x n_rows`
 * numeric matrix to `fn` with zero transpose.
 *
 * Preserves the exact zero-`longjmp`-across-Rust contract of `numenomics_r_eval_protected`.
 */
int numenomics_r_eval_batch_protected(
    SEXP fn,
    const double *thetas,
    size_t n_rows,
    size_t dim,
    double *out_lps,
    double *out_grads,
    uint8_t *err_buf,
    size_t err_buf_len,
    size_t *err_written
) {
    if (n_rows == 0) {
        if (err_written != NULL) {
            *err_written = 0;
        }
        return NUMENOMICS_R_EVAL_OK;
    }

    if (out_lps == NULL || (dim > 0 && thetas == NULL)) {
        const char *msg = "numenomics_r_eval_batch_protected: null buffer pointer for non-empty batch";
        write_err_msg(msg, err_buf, err_buf_len, err_written);
        return NUMENOMICS_R_EVAL_ERROR;
    }

    if (dim > (size_t)INT_MAX - 1 ||
        n_rows > (size_t)INT_MAX ||
        (dim > 0 && n_rows > SIZE_MAX / dim) ||
        (n_rows > SIZE_MAX / (1 + dim))) {
        const char *msg = "numenomics_r_eval_batch_protected: batch dimensions overflow R matrix bounds";
        write_err_msg(msg, err_buf, err_buf_len, err_written);
        return NUMENOMICS_R_EVAL_ERROR;
    }

    NumenomicsRBatchEvalPayload payload;
    memset(&payload, 0, sizeof(payload));
    payload.fn = fn;
    payload.thetas = thetas;
    payload.n_rows = n_rows;
    payload.dim = dim;
    payload.out_lps = out_lps;
    payload.out_grads = out_grads;

    Rboolean ok = R_ToplevelExec(eval_r_batch_callback_inner, &payload);
    if (ok && payload.completed && !payload.had_error) {
        if (err_written != NULL) {
            *err_written = 0;
        }
        return NUMENOMICS_R_EVAL_OK;
    }

    int status;
    const char *msg;
    if (payload.had_error) {
        status = NUMENOMICS_R_EVAL_ERROR;
        msg = payload.err_msg[0] != '\0'
            ? payload.err_msg
            : "R error condition caught safely at C batch trampoline";
        g_numenomics_r_pending_error = 1;
        copy_cstr_bounded(
            g_numenomics_r_pending_error_msg,
            sizeof(g_numenomics_r_pending_error_msg),
            msg
        );
    } else {
        status = NUMENOMICS_R_EVAL_INTERRUPTED;
        msg = "R user interrupt (SIGINT) caught safely at C batch trampoline";
        g_numenomics_r_pending_interrupt = 1;
    }

    write_err_msg(msg, err_buf, err_buf_len, err_written);
    return status;
}

/*
 * Deferred unwind helper invoked at the outermost C/R `.Call` boundary ONLY AFTER
 * all Rust stack frames have returned and dropped their resources.
 *
 * Calls `R_CheckUserInterrupt()` (sanctioned public R C API) and falls back to
 * `Rf_error()` if R already cleared the pending interrupt flag on R 4.5+.
 */
void numenomics_r_finalize_pending_interrupt(void) {
    if (g_numenomics_r_pending_interrupt) {
        g_numenomics_r_pending_interrupt = 0;
        g_numenomics_r_pending_error = 0;
        /* Now safe to unwind to R's top-level REPL: zero Rust frames are on the stack. */
        R_CheckUserInterrupt();
        Rf_error("numenomics execution interrupted");
    }
    if (g_numenomics_r_pending_error) {
        char local_msg[512];
        g_numenomics_r_pending_error = 0;
        copy_cstr_bounded(local_msg, sizeof(local_msg), g_numenomics_r_pending_error_msg);
        g_numenomics_r_pending_error_msg[0] = '\0';
        /* Zero Rust frames remain on the stack; safe to signal R error. */
        Rf_error("%s", local_msg[0] != '\0' ? local_msg : "numenomics R callback failed");
    }
}
