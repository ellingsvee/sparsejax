#pragma once

#include "xla/ffi/api/ffi.h"

namespace sparsejax {

XLA_FFI_DECLARE_HANDLER_SYMBOL(CholFactor);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CholSolve);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CholLogdet);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CholSelinv);

}  // namespace sparsejax
