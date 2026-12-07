// This file is part of Directional, a library for directional field processing.
//
// This Source Code Form is subject to the terms of the Mozilla Public License
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at http://mozilla.org/MPL/2.0/.

#include <fstream>
#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/string.h>
#include <directional/CartesianField.h>
#include <directional/power_field.h>
#include <directional/power_to_raw.h>
#include <directional/principal_matching.h>
#include <directional/read_raw_field.h>
#include <directional/read_singularities.h>
#include <directional/rotation_to_raw.h>
#include <directional/write_singularities.h>
#include <directional/write_raw_field.h>
#include "utils.h"

namespace nb = nanobind;
using namespace nb::literals;
using directional::CartesianField;
using directional::TangentBundle;
using directional::fieldTypeEnum;

//Number of vectors stored per tangent space (a power field stores the single complex u^N).
inline int vectors_per_space(const CartesianField& field)
{
    return (field.fieldType==fieldTypeEnum::POWER_FIELD ? 1 : field.N);
}

/***
 Binds CartesianField and the functions that create or process it. The C++ output arguments become return values.
 Fields keep a pointer to their tangent bundle, so every function that returns a field keeps the bundle alive (keep_alive).
 ***/
void bind_field(nb::module_& m)
{
    nb::enum_<fieldTypeEnum>(m, "fieldTypeEnum")
    .value("RAW_FIELD", fieldTypeEnum::RAW_FIELD)
    .value("POWER_FIELD", fieldTypeEnum::POWER_FIELD)
    .value("POLYVECTOR_FIELD", fieldTypeEnum::POLYVECTOR_FIELD);

    nb::class_<CartesianField>(m, "CartesianField")
    .def("__init__", [](CartesianField* field, const TangentBundle& tb, const fieldTypeEnum fieldType, const int N){
        require(N>0, "N must be positive");
        new (field) CartesianField();
        field->init(tb, fieldType, N);
    }, "tb"_a, "fieldType"_a, "N"_a, nb::keep_alive<1, 2>())
    .def_prop_ro("tb", [](const CartesianField& field){ return field.tb; }, nb::rv_policy::reference)
    .def_ro("N", &CartesianField::N)
    .def_ro("fieldType", &CartesianField::fieldType)
    .def_prop_ro("intField", read_only_copy(&CartesianField::intField), nb::rv_policy::automatic)
    .def_prop_ro("extField", read_only_copy(&CartesianField::extField), nb::rv_policy::automatic)
    .def_prop_ro("matching", read_only_copy(&CartesianField::matching), nb::rv_policy::automatic)
    .def_prop_ro("effort", read_only_copy(&CartesianField::effort), nb::rv_policy::automatic)
    .def_prop_ro("singLocalCycles", read_only_copy(&CartesianField::singLocalCycles), nb::rv_policy::automatic)
    .def_prop_ro("singIndices", read_only_copy(&CartesianField::singIndices), nb::rv_policy::automatic)
    .def("set_intrinsic_field", [](CartesianField& field, const Eigen::MatrixXd& intField){
        require(intField.rows()==field.tb->numSpaces && intField.cols()==2*vectors_per_space(field),
                "intField must be #spaces by 2N (#spaces by 2 for power fields)");
        field.set_intrinsic_field(intField);
    }, "intField"_a)
    .def("set_extrinsic_field", [](CartesianField& field, const Eigen::MatrixXd& extField){
        require(extField.rows()==field.tb->numSpaces && extField.cols()==3*vectors_per_space(field),
                "extField must be #spaces by 3N (#spaces by 3 for power fields)");
        field.set_extrinsic_field(extField);
    }, "extField"_a)
    .def("get_complex_intrinsic_field", &CartesianField::get_complex_intrinsic_field)
    .def("flatten", [](const CartesianField& field, const bool isIntrinsic){
        require(field.fieldType==fieldTypeEnum::RAW_FIELD, "flatten() only works on raw fields");
        return field.flatten(isIntrinsic);
    }, "isIntrinsic"_a=false)
    .def("set_singularities", [](CartesianField& field, const Eigen::VectorXi& singLocalCycles, const Eigen::VectorXi& singIndices){
        require(singLocalCycles.size()==singIndices.size(), "singLocalCycles and singIndices must have the same length");
        require(singLocalCycles.size()==0 || (singLocalCycles.minCoeff()>=0 && singLocalCycles.maxCoeff()<field.tb->local2Cycle.size()),
                "singLocalCycles contains out-of-range local cycles");
        field.set_singularities(singLocalCycles, singIndices);
    }, "singLocalCycles"_a, "singIndices"_a);

    m.def("power_field", [](const TangentBundle& tb,
                            const Eigen::VectorXi& constSpaces,
                            const Eigen::MatrixXd& constVectors,
                            const Eigen::VectorXd& alignWeights,
                            const int N,
                            const bool normalizeField){
        require(N>0, "N must be positive");
        require(constVectors.cols()==3, "constVectors must be #constSpaces by 3");
        require(constVectors.rows()==constSpaces.size() && alignWeights.size()==constSpaces.size(),
                "constSpaces, constVectors and alignWeights must have the same length");
        require(constSpaces.size()==0 || (constSpaces.minCoeff()>=0 && constSpaces.maxCoeff()<tb.numSpaces),
                "constSpaces contains out-of-range indices");
        CartesianField field;
        directional::power_field(tb, constSpaces, constVectors, alignWeights, N, field, normalizeField);
        return field;
    }, "tb"_a, "constSpaces"_a, "constVectors"_a, "alignWeights"_a, "N"_a, "normalizeField"_a=false,
          nb::keep_alive<0, 1>());

    m.def("power_to_raw", [](const CartesianField& powerField, const int N, const bool normalize){
        require(powerField.fieldType==fieldTypeEnum::POWER_FIELD, "powerField must be a POWER_FIELD");
        require(N>0, "N must be positive");
        CartesianField rawField;
        directional::power_to_raw(powerField, N, rawField, normalize);
        return rawField;
    }, "powerField"_a, "N"_a, "normalize"_a=false, nb::keep_alive<0, 1>());

    m.def("principal_matching", [](CartesianField& field, const bool isSingularities){
        require(field.fieldType==fieldTypeEnum::RAW_FIELD, "field must be a RAW_FIELD");
        directional::principal_matching(field, isSingularities);
    }, "field"_a, "isSingularities"_a=true);

    //The header is checked first, since read_raw_field() only asserts that the field size matches the bundle.
    m.def("read_raw_field", [](const std::string& fileName, const TangentBundle& tb){
        int N, numSpaces;
        std::ifstream header(fileName);
        if (!(header >> N >> numSpaces))
            throw std::runtime_error("could not read " + fileName);
        require(numSpaces==tb.numSpaces, "the file's field size does not match the tangent bundle");
        CartesianField field;
        if (!directional::read_raw_field(fileName, tb, N, field))
            throw std::runtime_error("could not read " + fileName);
        return field;
    }, "fileName"_a, "tb"_a, nb::keep_alive<0, 2>());

    //read_singularities() only asserts that the degree matches the field, so the header is checked first.
    m.def("read_singularities", [](const std::string& fileName, CartesianField& field){
        int N;
        std::ifstream header(fileName);
        if (!(header >> N))
            throw std::runtime_error("could not read " + fileName);
        require(N==field.N, "the file's degree does not match the field");
        if (!directional::read_singularities(fileName, field))
            throw std::runtime_error("could not read " + fileName);
    }, "fileName"_a, "field"_a);

    m.def("rotation_to_raw", [](const TangentBundle& tb, const Eigen::VectorXd& rotationAngles, const int N, const double globalRotation){
        require(N>0, "N must be positive");
        require(rotationAngles.size()==tb.adjSpaces.rows(), "rotationAngles must have a value per adjacency of the tangent bundle");
        CartesianField field;
        directional::rotation_to_raw(tb, rotationAngles, N, globalRotation, field);
        return field;
    }, "tb"_a, "rotationAngles"_a, "N"_a, "globalRotation"_a, nb::keep_alive<0, 1>());

    m.def("write_singularities", [](const std::string& fileName, const int N, const Eigen::VectorXi& singLocalCycles, const Eigen::VectorXi& singIndices){
        require(singLocalCycles.size()==singIndices.size(), "singLocalCycles and singIndices must have the same length");
        if (!directional::write_singularities(fileName, N, singLocalCycles, singIndices))
            throw std::runtime_error("could not write " + fileName);
    }, "fileName"_a, "N"_a, "singLocalCycles"_a, "singIndices"_a);

    m.def("write_raw_field",[](const std::string& fileName, const CartesianField& rawField, const bool high_precision){
        if (!directional::write_raw_field(fileName, rawField, high_precision))
            throw std::runtime_error("could not write " + fileName);
    }, "fileName"_a, "rawField"_a, "high_precision"_a=false);
}
