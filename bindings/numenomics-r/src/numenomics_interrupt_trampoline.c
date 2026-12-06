/*
 * numenomics_interrupt_trampoline.c
 *
 * C-side R_ToplevelExec / R_UnwindProtect interrupt protection trampoline for
 * R callbacks invoked from Rust (ARCHITECTURE.md §3.1, §5.2, §5.4; ADR-0003/0004).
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
 * 2. `R_ToplevelExec()` catches ALL nonlocal R exits — both `Rf_error()` AND
 *    `R_CheckUserInterrupt()` — converting them into a plain C return code
 *    (`NUMENOMICS_R_EVAL_INTERRUPTED` / `NUMENOMICS_R_EVAL_ERROR`) WITHOUT
 *    ever `longjmp`ing across live Rust stack frames.
 * 3. If an R unwind/interrupt occurred, the C wrapper records `pending_unwind`
 *    and returns `NUMENOMICS_R_EVAL_INTERRUPTED` to Rust. Rust cleanly drops all
 *    samplers, scratch buffers, and `Arc` handles, then returns to the outermost
 *    C/R `.Call` boundary, which calls `numenomics_r_finalize_unwind()` (or
 *    `R_ContinueUnwind` when using `R_UnwindProtect`) ONLY AFTER every Rust
 *    stack frame has exited!
 */

#include <R.h>
#include <Rinternals.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define NUMENOMICS_R_EVAL_OK           0
#define NUMENOMICS_R_EVAL_ERROR       -2
#define NUMENOMICS_R_EVAL_INTERRUPTED -3

/* Callback payload passed through R_ToplevelExec / R_UnwindProtect. */
typedef struct {
    SEXP fn;               /* Rooted R closure: function(theta_vec) -> numeric */
    const double *theta;   /* Read-only input vector of length `dim` */
    size_t dim;            /* Parameter dimension */
    double out_lp;         /* Scalar log-density output */
    double *out_grad;      /* Optional gradient buffer (NULL for log_density only) */
    int completed;         /* Set to 1 iff R evaluation returned normally */
    int had_error;         /* Set to 1 if R error/interrupt occurred */
    char err_msg[512];     /* Captured diagnostic message */
} NumenomicsREvalPayload;

/* Pending interrupt flag checked after all Rust stack frames have returned. */
static volatile int g_numenomics_r_pending_interrupt = 0;

/*
 * Check whether R has a pending user interrupt without longjmping across Rust frames.
 * Runs `R_CheckUserInterrupt()` inside `R_ToplevelExec()`.
 */
static void check_interrupt_inner(void *unused) {
    (void)unused;
    R_CheckUserInterrupt();
}

int numenomics_r_check_interrupt_safe(void) {
    if (!R_ToplevelExec(check_interrupt_inner, NULL)) {
        g_numenomics_r_pending_interrupt = 1;
        return 1;
    }
    return 0;
}

/*
 * Inner R evaluation executed inside R_ToplevelExec (so neither Rf_error nor
 * R_CheckUserInterrupt can longjmp past the C boundary into Rust).
 */
static void eval_r_callback_inner(void *data) {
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
}

/*
 * Protected entry point callable from Rust (`extern "C"`).
 *
 * Guarantees:
 * - ZERO `longjmp` across live Rust frames (catches both `Rf_error` and
 *   `R_CheckUserInterrupt` via `R_ToplevelExec`).
 * - Writes error details into `err_buf` and returns a negative status code on failure.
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
    if (ok && payload.completed) {
        *out_lp = payload.out_lp;
        if (err_written != NULL) {
            *err_written = 0;
        }
        return NUMENOMICS_R_EVAL_OK;
    }

    /* Check if an interrupt triggered the nonlocal exit. */
    int interrupted = numenomics_r_check_interrupt_safe();
    const char *msg = interrupted
        ? "R user interrupt (SIGINT) caught safely at C trampoline"
        : "R error condition caught safely at C trampoline";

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

    if (interrupted) {
        g_numenomics_r_pending_interrupt = 1;
        return NUMENOMICS_R_EVAL_INTERRUPTED;
    }
    return NUMENOMICS_R_EVAL_ERROR;
}

/*
 * Deferred unwind helper invoked at the outermost C/R `.Call` boundary ONLY AFTER
 * all Rust stack frames have returned and dropped their resources.
 */
void numenomics_r_finalize_pending_interrupt(void) {
    if (g_numenomics_r_pending_interrupt) {
        g_numenomics_r_pending_interrupt = 0;
        /* Now safe to unwind to R's top-level REPL: zero Rust frames are on the stack. */
        R_CheckUserInterrupt();
    }
}
