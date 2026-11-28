// This file is part of Directional, a library for directional field processing.
//
// This Source Code Form is subject to the terms of the Mozilla Public License
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at http://mozilla.org/MPL/2.0/.

#ifndef DIRECTIONAL_PYTHON_UTILS_H
#define DIRECTIONAL_PYTHON_UTILS_H

#include <stdexcept>
#include <Eigen/Core>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

//Raises ValueError in Python. Used where the library itself only asserts.
inline void require(const bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

//Getter that exposes an Eigen member as a read-only NumPy view (use with rv_policy::reference_internal).
//Writable views would let Python change data that other quantities were computed from.
template <typename Class, typename Matrix>
auto view(Matrix Class::*member)
{
    return [member](const Class& self){
        const Matrix& a = self.*member;
        return Eigen::Map<const Matrix>(a.data(), a.rows(), a.cols());
    };
}

//Getter that returns a read-only NumPy copy, for members that later calls can reallocate (a view would then point to freed memory).
template <typename Class, typename Matrix>
auto read_only_copy(Matrix Class::*member)
{
    using Scalar = typename Matrix::Scalar;
    return [member](const Class& self){
        Matrix* copy = new Matrix(self.*member);
        nanobind::capsule owner(copy, [](void* p) noexcept { delete (Matrix*)p; });
        if constexpr (Matrix::ColsAtCompileTime==1)
            return nanobind::ndarray<nanobind::numpy, const Scalar, nanobind::ndim<1>>(copy->data(), {size_t(copy->rows())}, owner);
        else
            return nanobind::ndarray<nanobind::numpy, const Scalar, nanobind::ndim<2>, nanobind::f_contig>(copy->data(), {size_t(copy->rows()), size_t(copy->cols())}, owner, {1, copy->rows()});
    };
}

template <typename Class, typename Matrix>
auto member_setter(Matrix Class::*member)
{
    return [member](Class& self, const Matrix& value){ self.*member = value; };
}

#endif
