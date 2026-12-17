#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "cholmod.h"
#include "common.h"

namespace sparsejax {

class CholmodCommon {
 public:
  CholmodCommon();
  ~CholmodCommon();
  CholmodCommon(const CholmodCommon&) = delete;
  CholmodCommon& operator=(const CholmodCommon&) = delete;
  cholmod_common* get() { return &common_; }

 private:
  cholmod_common common_;
};

cholmod_common* ThreadCommon();

struct Symbolic {
  int64_t n = 0;
  int64_t nnz = 0;
  std::vector<int64_t> ap;
  std::vector<int64_t> ai;
  cholmod_factor* factor = nullptr;
  int64_t nsuper = 0;
  int64_t xsize = 0;
  const int64_t* super = nullptr;
  const int64_t* pi = nullptr;
  const int64_t* px = nullptr;
  const int64_t* s = nullptr;
  const int64_t* perm = nullptr;
  std::vector<int64_t> col_to_super;
  std::vector<int64_t> entry_index;
  int64_t max_panel = 0;
  int64_t max_update = 0;

  ~Symbolic();
};

Registry<Symbolic>& Symbolics();

std::shared_ptr<Symbolic> Analyze(const int64_t* indptr, const int64_t* indices, int64_t n,
                                  int ordering);

bool Factorize(const Symbolic& symbolic, const double* values, double* lx);

void Solve(const Symbolic& symbolic, const double* lx, const double* rhs, int64_t nrhs,
           double* out);

double Logdet(const Symbolic& symbolic, const double* lx);

bool SelectedInverse(const Symbolic& symbolic, const double* lx, double* sigma,
                     double* sigma_entries);

}  // namespace sparsejax
