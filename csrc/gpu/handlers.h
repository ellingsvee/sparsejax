#pragma once

#include "xla/ffi/api/ffi.h"

namespace sparsejax {

XLA_FFI_DECLARE_HANDLER_SYMBOL(CudssFactorInstantiate);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CudssFactor);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CudssSolve);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CudssLogdet);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CudssSelinv);

XLA_FFI_TypeId* SlotStateTypeId();
const XLA_FFI_TypeInfo* SlotStateTypeInfo();

}  // namespace sparsejax
