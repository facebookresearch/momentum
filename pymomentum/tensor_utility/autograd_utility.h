/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <ATen/ATen.h>
#include <pybind11/pybind11.h>
#include <pymomentum/tensor_utility/tensor_utility.h>
#include <torch/torch.h>

namespace pymomentum {

/// Holds a Python object inside an at::IValue capsule.
///
/// Used to keep non-Tensor inputs (e.g. characters) in an autograd function's
/// ctx->saved_data with only the public IValue API.
struct PyObjectCapsule : torch::CustomClassHolder {
  // Callers may have released the GIL (e.g. solve_ik), and the last reference
  // can be dropped on an autograd engine worker thread, so take the GIL in both.
  explicit PyObjectCapsule(pybind11::handle handle) {
    pybind11::gil_scoped_acquire gil;
    obj = pybind11::reinterpret_borrow<pybind11::object>(handle);
  }

  // Uses the CPython API, which cannot throw, because a destructor must not.
  ~PyObjectCapsule() override {
    const PyGILState_STATE state = PyGILState_Ensure();
    Py_XDECREF(obj.release().ptr());
    PyGILState_Release(state);
  }

  PyObjectCapsule(const PyObjectCapsule&) = delete;
  PyObjectCapsule& operator=(const PyObjectCapsule&) = delete;
  PyObjectCapsule(PyObjectCapsule&&) = delete;
  PyObjectCapsule& operator=(PyObjectCapsule&&) = delete;

  pybind11::object obj;
};

/// Wraps a Python object in an at::IValue that keeps it alive.
///
/// @param obj The Python object to hold.
/// @return An IValue capsule that owns a reference to obj.
inline at::IValue pyObjectToIValue(pybind11::handle obj) {
  return at::IValue::make_capsule(c10::make_intrusive<PyObjectCapsule>(obj));
}

/// Returns the Python object held by an IValue from pyObjectToIValue().
///
/// @param value An IValue created by pyObjectToIValue().
/// @return A borrowed reference that stays valid while value is alive.
inline PyObject* iValueToPyObject(const at::IValue& value) {
  return static_cast<PyObjectCapsule*>(value.toCapsule().get())->obj.ptr();
}

template <typename T>
inline bool hasFloat64(T&& val) {
  if constexpr (std::is_same_v<std::decay_t<T>, at::Tensor>) {
    return val.scalar_type() == toScalarType<double>();
  } else {
    return false;
  }
}

template <typename T, typename... Rest>
inline bool hasFloat64(T&& val, Rest&&... rest) {
  return hasFloat64(std::forward<T>(val)) || hasFloat64(std::forward<Rest>(rest)...);
}

// Takes an autograd function that is templated on float type and apply the
// version that we think is most appropriate, using the heuristic "if any
// of the inputs are double precision Tensors then promote everything to
// double."
template <template <class> class Fn, class... Args>
inline torch::autograd::variable_list applyTemplatedAutogradFunction(Args&&... args) {
  if (hasFloat64(std::forward<Args>(args)...)) {
    return Fn<double>::apply(std::forward<Args>(args)...);
  } else {
    return Fn<float>::apply(std::forward<Args>(args)...);
  }
}

} // namespace pymomentum
