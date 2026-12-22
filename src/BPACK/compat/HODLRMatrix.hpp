/*
 * STRUMPACK -- STRUctured Matrices PACKage, Copyright (c) 2014, The
 * Regents of the University of California, through Lawrence Berkeley
 * National Laboratory (subject to receipt of any required approvals
 * from the U.S. Dept. of Energy).  All rights reserved.
 *
 * If you have questions about your rights to use or distribute this
 * software, please contact Berkeley Lab's Technology Transfer
 * Department at TTD@lbl.gov.
 *
 * NOTICE. This software is owned by the U.S. Department of Energy. As
 * such, the U.S. Government has been granted for itself and others
 * acting on its behalf a paid-up, nonexclusive, irrevocable,
 * worldwide license in the Software to reproduce, prepare derivative
 * works, and perform publicly and display publicly.  Beginning five
 * (5) years after the date permission to assert copyright is obtained
 * from the U.S. Department of Energy, and subject to any subsequent
 * five (5) year renewals, the U.S. Government is granted for itself
 * and others acting on its behalf a paid-up, nonexclusive,
 * irrevocable, worldwide license in the Software to reproduce,
 * prepare derivative works, distribute copies to the public, perform
 * publicly and display publicly, and to permit others to do so.
 *
 * Developers: Pieter Ghysels, Francois-Henry Rouet, Xiaoye S. Li.
 *             (Lawrence Berkeley National Lab, Computational Research
 *             Division).
 */
/**
/**
 * \file HODLRMatrix.hpp
 * \brief Where HODLRMatrix.hpp used to live.  src/HODLR was renamed src/BPACK,
 * because what it wraps is ButterflyPACK rather than the HODLR format in
 * particular: the same classes carry format 1 (HODLR/HODBF) and format 7 (H2).
 * This header forwards to BPACK/BPACKMatrix.hpp and maps the old names onto the new
 * ones, so existing includes keep compiling.
 *
 * The classes are aliased and everything else in namespace bpack is reachable
 * as HODLR::<name>.  The wrapper free functions were renamed with the rest,
 * HODLR_set_I_option to BPACK_set_I_option and so on, so a caller that used
 * those directly has to follow the rename.
 */
#ifndef STRUMPACK_HODLR_MATRIX_HPP_COMPAT
#define STRUMPACK_HODLR_MATRIX_HPP_COMPAT

#include "BPACK/BPACKMatrix.hpp"

namespace strumpack {
  namespace HODLR {
    using namespace bpack;
    template<typename scalar_t> using HODLRMatrix = bpack::BPACKMatrix<scalar_t>;
  }
}

#endif // STRUMPACK_HODLR_MATRIX_HPP_COMPAT
