/*
 * entrypoint.c
 *
 * Package shared-library registration entry point for `R CMD INSTALL`.
 *
 * Note:
 * - `R_init_numenomics_extendr(DllInfo *dll)` is emitted by `extendr_module!`
 *   in `src/rust/src/lib.rs` and registers `wrap__r_sample_golden` and
 *   `wrap__r_sample_stan`.
 * - `numenomics_interrupt_trampoline.c` is compiled into the same shared object
 *   via `src/Makevars` so its `R_ToplevelExec` + `R_tryCatchError` trampoline
 *   symbols (`numenomics_r_eval_protected`, `numenomics_r_check_interrupt_safe`,
 *   `numenomics_r_finalize_pending_interrupt`) resolve cleanly when linking
 *   `libnumenomics_r.a` built with `--features r-runtime`.
 */

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

void R_init_numenomics_extendr(void *dll);

void R_init_numenomics(DllInfo *dll) {
    R_init_numenomics_extendr(dll);
}
