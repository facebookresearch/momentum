/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <momentum/camera/camera.h>
#include <momentum/common/exception.h>
#include <momentum/common/log.h>
#include <momentum/rasterizer/cuda_rasterizer.h>
#include <momentum/rasterizer/rasterizer.h>

#include <cuda_runtime_api.h>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <Eigen/Core>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace pymomentum {
namespace {

struct DType {
  const char* typestr;
  const char* name;
};
constexpr DType kFloat{"<f4", "Float"};
constexpr DType kInt{"<i4", "Int"};

// Device of an object that is not CUDA memory, e.g. a CPU tensor.
constexpr int kNotCuda = -2;

// A CUDA array described by its producer's __cuda_array_interface__ (e.g. a torch.Tensor), so this
// module needs no PyTorch.
struct CudaArray {
  void* data = nullptr;
  bool readOnly = false;
  std::string typestr;
  int64_t itemSize = 0;
  std::vector<int64_t> shape;
  std::vector<int64_t> strides; // In elements.
  int64_t elementCount = 0;
  size_t extentBytes = 0; // Bytes from data to one past the last element of the view.
  int device = -1; // -1 for an empty array, which owns no memory; kNotCuda for non-CUDA objects.

  [[nodiscard]] bool isCuda() const {
    return device != kNotCuda;
  }
  [[nodiscard]] int64_t dim() const {
    return static_cast<int64_t>(shape.size());
  }
  [[nodiscard]] int64_t size(size_t i) const {
    return shape.at(i);
  }
  [[nodiscard]] int64_t stride(size_t i) const {
    return strides.at(i);
  }
  [[nodiscard]] int64_t numel() const {
    return elementCount;
  }
  // Same rule as torch.Tensor.is_contiguous(): strides of size-1 dimensions are ignored.
  [[nodiscard]] bool isContiguous() const {
    if (numel() == 0) {
      return true;
    }
    int64_t expected = 1;
    for (size_t i = shape.size(); i-- > 0;) {
      if (shape[i] != 1 && strides[i] != expected) {
        return false;
      }
      expected *= shape[i];
    }
    return true;
  }
  template <typename T>
  [[nodiscard]] const T* constData() const {
    return static_cast<const T*>(data);
  }
  template <typename T>
  [[nodiscard]] T* mutableData() const {
    return static_cast<T*>(data);
  }
};

// Product of non-negative sizes that the producer controls, rejected before it can overflow.
int64_t multiplySizes(int64_t first, int64_t second, const char* name) {
  MT_THROW_IF(
      first != 0 && second > std::numeric_limits<int64_t>::max() / first, "{} is too large", name);
  return first * second;
}

// Item size of a typestr such as "<f4", or 0 when it has none.
int64_t itemSizeOf(const std::string& typestr) {
  if (typestr.size() < 3 || typestr.size() > 4) {
    return 0;
  }
  int64_t itemSize = 0;
  for (size_t i = 2; i < typestr.size(); ++i) {
    if (typestr[i] < '0' || typestr[i] > '9') {
      return 0;
    }
    itemSize = 10 * itemSize + (typestr[i] - '0');
  }
  return itemSize;
}

// CUDA device that holds the memory at pointer, or kNotCuda for host memory.
int cudaDeviceOf(const void* pointer, const char* name) {
  cudaPointerAttributes attributes{};
  const cudaError_t status = cudaPointerGetAttributes(&attributes, pointer);
  if (status == cudaErrorInvalidValue) {
    cudaGetLastError(); // Not sticky: clear it so later CUDA calls do not report it.
    return kNotCuda;
  }
  MT_THROW_IF(
      status != cudaSuccess,
      "Failed to query the CUDA memory of {}: {}",
      name,
      cudaGetErrorString(status));
  const bool isDeviceMemory =
      attributes.type == cudaMemoryTypeDevice || attributes.type == cudaMemoryTypeManaged;
  return isDeviceMemory && attributes.device >= 0 ? attributes.device : kNotCuda;
}

CudaArray toCudaArray(const py::handle& object, const char* name) {
  CudaArray array;
  py::dict interface;
  try {
    // shortcut: ignores the CAI v3 "stream" key (PyTorch exports v2); the caller passes the stream.
    interface = object.attr("__cuda_array_interface__").cast<py::dict>();
  } catch (py::error_already_set& error) {
    if (!error.matches(PyExc_AttributeError)) {
      throw; // E.g. PyTorch refuses tensors that require grad.
    }
    // Not CUDA memory: the validators report it where they check the device.
    array.device = kNotCuda;
    return array;
  }
  MT_THROW_IF(
      interface.contains("mask") && !interface["mask"].is_none(), "{} must not be masked", name);
  const auto data = interface["data"].cast<py::tuple>();
  MT_THROW_IF(data.size() != 2, "{} has an invalid array interface", name);
  array.data = reinterpret_cast<void*>(data[0].cast<uintptr_t>());
  array.readOnly = data[1].cast<bool>();
  array.typestr = interface["typestr"].cast<std::string>();
  array.itemSize = itemSizeOf(array.typestr);
  MT_THROW_IF(array.itemSize <= 0, "{} has an unsupported dtype {}", name, array.typestr);
  array.shape = interface["shape"].cast<std::vector<int64_t>>();
  // Like PyTorch, size the strides with empty dimensions counted as 1.
  int64_t paddedCount = 1;
  for (const int64_t extent : array.shape) {
    MT_THROW_IF(extent < 0, "{} has a negative dimension", name);
    paddedCount = multiplySizes(paddedCount, std::max<int64_t>(extent, 1), name);
  }
  const bool empty =
      std::find(array.shape.begin(), array.shape.end(), int64_t{0}) != array.shape.end();
  array.elementCount = empty ? 0 : paddedCount;
  if (!interface.contains("strides") || interface["strides"].is_none()) {
    array.strides.resize(array.shape.size());
    int64_t stride = 1;
    for (size_t i = array.shape.size(); i-- > 0;) {
      array.strides[i] = stride;
      stride *= std::max<int64_t>(array.shape[i], 1);
    }
  } else {
    for (const int64_t byteStride : interface["strides"].cast<std::vector<int64_t>>()) {
      MT_THROW_IF(
          byteStride < 0 || byteStride % array.itemSize != 0,
          "{} must have non-negative, element-aligned strides",
          name);
      array.strides.push_back(byteStride / array.itemSize);
    }
    MT_THROW_IF(array.strides.size() != array.shape.size(), "{} has invalid strides", name);
  }
  if (array.numel() == 0) {
    return array;
  }
  int64_t lastElement = 0;
  for (size_t i = 0; i < array.shape.size(); ++i) {
    const int64_t offset = multiplySizes(array.shape[i] - 1, array.strides[i], name);
    MT_THROW_IF(
        lastElement > std::numeric_limits<int64_t>::max() - offset, "{} is too large", name);
    lastElement += offset;
  }
  MT_THROW_IF(lastElement == std::numeric_limits<int64_t>::max(), "{} is too large", name);
  const int64_t extentBytes = multiplySizes(lastElement + 1, array.itemSize, name);
  MT_THROW_IF(
      static_cast<uint64_t>(extentBytes) >
          std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(array.data),
      "{} is too large",
      name);
  array.extentBytes = static_cast<size_t>(extentBytes);
  MT_THROW_IF(
      reinterpret_cast<uintptr_t>(array.data) % array.itemSize != 0,
      "{} data pointer must be aligned to its dtype",
      name);
  array.device = cudaDeviceOf(array.data, name);
  // The interface carries no allocation size, so at least require both ends on the same device.
  MT_THROW_IF(
      array.isCuda() &&
          cudaDeviceOf(static_cast<const char*>(array.data) + array.extentBytes - 1, name) !=
              array.device,
      "{} extends past its CUDA allocation",
      name);
  return array;
}

std::optional<CudaArray> toCudaArray(const std::optional<py::object>& object, const char* name) {
  if (!object.has_value()) {
    return std::nullopt;
  }
  return toCudaArray(*object, name);
}

bool isOnDevice(const CudaArray& array, int device) {
  return array.device == -1 || array.device == device;
}

// Driver API function from the CUDA runtime, so this module needs no libcuda at link time.
template <typename Function>
Function cudaDriverFunction(const char* symbol) {
  void* function = nullptr;
  cudaDriverEntryPointQueryResult result = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
  const cudaError_t status =
      cudaGetDriverEntryPointByVersion(symbol, &function, 12000, cudaEnableDefault, &result);
#else
  const cudaError_t status = cudaGetDriverEntryPoint(symbol, &function, cudaEnableDefault, &result);
#endif
  MT_THROW_IF(
      status != cudaSuccess || result != cudaDriverEntryPointSuccess || function == nullptr,
      "Failed to load the CUDA driver function {}",
      symbol);
  return reinterpret_cast<Function>(function);
}

// Makes a CUDA device current for the scope, like c10::cuda::CUDAGuard. It restores the caller's
// driver context rather than its device: this module's static CUDA runtime keeps its own current
// device, and setting that back could create a context on a device the caller never used.
class CudaDeviceGuard {
 public:
  explicit CudaDeviceGuard(int device) {
    // CUresult cuCtxGetCurrent(CUcontext*) and cuCtxSetCurrent(CUcontext), declared here to need no
    // driver header. Both load before the guard changes anything, so the destructor cannot throw.
    static const auto getCurrentContext = cudaDriverFunction<int (*)(void**)>("cuCtxGetCurrent");
    static const auto setCurrentContext = cudaDriverFunction<int (*)(void*)>("cuCtxSetCurrent");
    setCurrentContext_ = setCurrentContext;
    MT_THROW_IF(getCurrentContext(&previousContext_) != 0, "Failed to get the CUDA context");
    const cudaError_t status = cudaSetDevice(device);
    if (status != cudaSuccess) {
      cudaGetLastError();
      MT_THROW("Failed to select CUDA device {}: {}", device, cudaGetErrorString(status));
    }
  }
  ~CudaDeviceGuard() noexcept {
    // Warns rather than throws on failure, like c10::cuda::CUDAGuard.
    const int result = setCurrentContext_(previousContext_);
    if (result != 0) {
      MT_LOGW("Failed to restore the CUDA context: CUDA driver error {}", result);
    }
  }
  CudaDeviceGuard(const CudaDeviceGuard&) = delete;
  CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;

 private:
  int (*setCurrentContext_)(void*) = nullptr;
  void* previousContext_ = nullptr;
};

// The CUDA kernel computes element offsets such as 3 * vertexIndex in int32, so arrays it indexes
// by vertex or texture coordinate hold at most this many rows.
int64_t maxInt32IndexedRows(int64_t rowSize) {
  return (int64_t{std::numeric_limits<int32_t>::max()} + 1) / rowSize;
}

void validateInputTensor(
    const CudaArray& tensor,
    const char* name,
    const DType& dtype,
    int64_t secondDimension,
    bool int32Indexed = false) {
  MT_THROW_IF(!tensor.isCuda(), "{} must be a CUDA tensor", name);
  MT_THROW_IF(tensor.typestr != dtype.typestr, "{} must have dtype {}", name, dtype.name);
  MT_THROW_IF(tensor.dim() != 2, "{} must have rank 2", name);
  MT_THROW_IF(
      tensor.size(1) != secondDimension, "{} must have shape [n, {}]", name, secondDimension);
  MT_THROW_IF(
      int32Indexed && tensor.size(0) > maxInt32IndexedRows(secondDimension),
      "{} must have at most {} rows",
      name,
      maxInt32IndexedRows(secondDimension));
  MT_THROW_IF(!tensor.isContiguous(), "{} must be contiguous", name);
}

void validateDistinctOutputStorage(
    const std::vector<std::pair<const char*, const CudaArray*>>& outputs) {
  for (size_t i = 0; i < outputs.size(); ++i) {
    for (size_t j = i + 1; j < outputs.size(); ++j) {
      const auto firstBegin = reinterpret_cast<uintptr_t>(outputs[i].second->data);
      const auto secondBegin = reinterpret_cast<uintptr_t>(outputs[j].second->data);
      MT_THROW_IF(
          firstBegin < secondBegin + outputs[j].second->extentBytes &&
              secondBegin < firstBegin + outputs[i].second->extentBytes,
          "{} and {} must not share backing storage",
          outputs[i].first,
          outputs[j].first);
    }
  }
}

void validateBatchedVertexTensor(const CudaArray& tensor, const char* name) {
  MT_THROW_IF(!tensor.isCuda(), "{} must be a CUDA tensor", name);
  MT_THROW_IF(tensor.typestr != kFloat.typestr, "{} must have dtype Float", name);
  MT_THROW_IF(
      !(tensor.dim() == 3 && tensor.size(0) > 0 && tensor.size(2) == 3),
      "{} must have shape [batch, n, 3] with a non-empty batch",
      name);
  MT_THROW_IF(
      tensor.size(1) > maxInt32IndexedRows(3),
      "{} must have at most {} rows per mesh",
      name,
      maxInt32IndexedRows(3));
  MT_THROW_IF(!tensor.isContiguous(), "{} must be contiguous", name);
}

// The output validators return the element count to report to momentum. The array interface carries
// no storage size and guarantees memory only for the view, but that suffices: the CUDA kernels
// write only pixels inside the view (x < width), while momentum's size check also counts the
// never-accessed padding at the end of the last row, so report the size it requires.
size_t validateOutputTensor(
    const CudaArray& tensor,
    const char* name,
    int device,
    const DType& dtype,
    int64_t height,
    int64_t width) {
  MT_THROW_IF(
      !isOnDevice(tensor, device), "{} must be on the same CUDA device as the vertices", name);
  MT_THROW_IF(tensor.readOnly, "{} must be writable", name);
  MT_THROW_IF(tensor.typestr != dtype.typestr, "{} must have dtype {}", name, dtype.name);
  MT_THROW_IF(tensor.dim() != 2, "{} must have rank 2", name);
  MT_THROW_IF(
      !(tensor.size(0) == height && tensor.size(1) == width), "{} has the wrong shape", name);
  MT_THROW_IF(
      !(tensor.stride(1) == 1 && tensor.stride(0) >= width), "{} has an invalid row stride", name);
  MT_THROW_IF(!(height > 0 && width > 0), "camera image must be non-empty");
  const auto rowStride = static_cast<size_t>(tensor.stride(0));
  const auto imageHeight = static_cast<size_t>(height);
  MT_THROW_IF(
      rowStride > std::numeric_limits<size_t>::max() / imageHeight,
      "{} required storage size overflows",
      name);
  const size_t requiredElements = imageHeight * rowStride;
  return requiredElements;
}

size_t validateBatchedOutputTensor(
    const CudaArray& tensor,
    const char* name,
    int device,
    const DType& dtype,
    int64_t batchSize,
    int64_t height,
    int64_t width) {
  MT_THROW_IF(
      !isOnDevice(tensor, device), "{} must be on the same CUDA device as the vertices", name);
  MT_THROW_IF(tensor.readOnly, "{} must be writable", name);
  MT_THROW_IF(tensor.typestr != dtype.typestr, "{} must have dtype {}", name, dtype.name);
  MT_THROW_IF(tensor.dim() != 3, "{} must have rank 3", name);
  MT_THROW_IF(
      !(tensor.size(0) == batchSize && tensor.size(1) == height && tensor.size(2) == width),
      "{} has the wrong shape",
      name);
  MT_THROW_IF(
      !(batchSize > 0 && height > 0 && width > 0), "camera image and batch must be non-empty");
  MT_THROW_IF(
      !(tensor.stride(2) == 1 && tensor.stride(1) >= width), "{} has an invalid row stride", name);
  const auto rowStride = static_cast<size_t>(tensor.stride(1));
  const auto imageHeight = static_cast<size_t>(height);
  MT_THROW_IF(
      rowStride > std::numeric_limits<size_t>::max() / imageHeight,
      "{} required storage size overflows",
      name);
  const size_t imageRowsSize = imageHeight * rowStride;
  MT_THROW_IF(
      !(tensor.stride(0) >= 0 && static_cast<size_t>(tensor.stride(0)) >= imageRowsSize),
      "{} has an invalid image stride",
      name);
  const auto imageStride = static_cast<size_t>(tensor.stride(0));
  const auto batchCount = static_cast<size_t>(batchSize);
  MT_THROW_IF(
      batchCount - 1 > (std::numeric_limits<size_t>::max() - imageRowsSize) / imageStride,
      "{} required storage size overflows",
      name);
  const size_t requiredElements = (batchCount - 1) * imageStride + imageRowsSize;
  return requiredElements;
}

size_t validateVectorOutputTensor(
    const CudaArray& tensor,
    const char* name,
    int device,
    int64_t height,
    int64_t width,
    int64_t depthRowStride) {
  MT_THROW_IF(!isOnDevice(tensor, device), "{} must be on the CUDA input device", name);
  MT_THROW_IF(tensor.readOnly, "{} must be writable", name);
  MT_THROW_IF(tensor.typestr != kFloat.typestr, "{} must have dtype Float", name);
  MT_THROW_IF(
      !(tensor.dim() == 3 && tensor.size(0) == height && tensor.size(1) == width &&
        tensor.size(2) == 3),
      "{} must have shape [height, width, 3]",
      name);
  MT_THROW_IF(
      !(depthRowStride >= 0 && depthRowStride <= std::numeric_limits<int64_t>::max() / 3),
      "{} required storage size overflows",
      name);
  MT_THROW_IF(
      !(tensor.stride(2) == 1 && tensor.stride(1) == 3 && tensor.stride(0) == 3 * depthRowStride),
      "{} must use the same padded rows as z_buffer",
      name);
  const auto rowStride = static_cast<size_t>(depthRowStride);
  const auto imageHeight = static_cast<size_t>(height);
  MT_THROW_IF(
      !(rowStride <= std::numeric_limits<size_t>::max() / imageHeight &&
        imageHeight * rowStride <= std::numeric_limits<size_t>::max() / 3),
      "{} required storage size overflows",
      name);
  const size_t requiredElements = 3 * imageHeight * rowStride;
  return requiredElements;
}

size_t validateBatchedVectorOutputTensor(
    const CudaArray& tensor,
    const char* name,
    int device,
    int64_t batchSize,
    int64_t height,
    int64_t width,
    int64_t depthImageStride,
    int64_t depthRowStride) {
  MT_THROW_IF(!isOnDevice(tensor, device), "{} must be on the CUDA input device", name);
  MT_THROW_IF(tensor.readOnly, "{} must be writable", name);
  MT_THROW_IF(tensor.typestr != kFloat.typestr, "{} must have dtype Float", name);
  MT_THROW_IF(
      !(tensor.dim() == 4 && tensor.size(0) == batchSize && tensor.size(1) == height &&
        tensor.size(2) == width && tensor.size(3) == 3),
      "{} must have shape [batch, height, width, 3]",
      name);
  MT_THROW_IF(
      !(depthRowStride >= 0 && depthImageStride >= 0 &&
        depthRowStride <= std::numeric_limits<int64_t>::max() / 3 &&
        depthImageStride <= std::numeric_limits<int64_t>::max() / 3),
      "{} required storage size overflows",
      name);
  MT_THROW_IF(
      !(tensor.stride(3) == 1 && tensor.stride(2) == 3 && tensor.stride(1) == 3 * depthRowStride &&
        tensor.stride(0) == 3 * depthImageStride),
      "{} must use the same padded images as z_buffer",
      name);
  const auto rowStride = static_cast<size_t>(depthRowStride);
  const auto imageStride = static_cast<size_t>(depthImageStride);
  const auto imageHeight = static_cast<size_t>(height);
  const auto batchCount = static_cast<size_t>(batchSize);
  MT_THROW_IF(
      rowStride > std::numeric_limits<size_t>::max() / imageHeight,
      "{} required storage size overflows",
      name);
  const size_t imageRowsSize = imageHeight * rowStride;
  MT_THROW_IF(
      batchCount - 1 > (std::numeric_limits<size_t>::max() - imageRowsSize) / imageStride,
      "{} required storage size overflows",
      name);
  const size_t requiredScalarElements = (batchCount - 1) * imageStride + imageRowsSize;
  MT_THROW_IF(
      requiredScalarElements > std::numeric_limits<size_t>::max() / 3,
      "{} required storage size overflows",
      name);
  const size_t requiredElements = 3 * requiredScalarElements;
  return requiredElements;
}

void rasterizeMeshCuda(
    const py::object& vertexPositionsObject,
    const std::optional<py::object>& vertexNormalsObject,
    const py::object& trianglesObject,
    const momentum::Camera& camera,
    const py::object& zBufferObject,
    const std::optional<py::object>& rgbBufferObject,
    const std::optional<py::object>& surfaceNormalsBufferObject,
    const std::optional<py::object>& vertexIndexBufferObject,
    const std::optional<py::object>& triangleIndexBufferObject,
    const momentum::rasterizer::PhongMaterial& material,
    const std::optional<py::object>& textureCoordinatesObject,
    const std::optional<py::object>& textureTrianglesObject,
    const std::optional<py::object>& perVertexDiffuseColorObject,
    const std::optional<py::object>& diffuseTextureObject,
    const std::optional<py::object>& emissiveTextureObject,
    const std::vector<momentum::rasterizer::Light>& lights,
    const std::optional<Eigen::Matrix4f>& modelMatrix,
    bool backfaceCulling,
    float nearClip,
    float depthOffset,
    uintptr_t streamHandle) {
  const CudaArray vertexPositions = toCudaArray(vertexPositionsObject, "vertex_positions");
  const std::optional<CudaArray> vertexNormals = toCudaArray(vertexNormalsObject, "vertex_normals");
  const CudaArray triangles = toCudaArray(trianglesObject, "triangles");
  const CudaArray zBuffer = toCudaArray(zBufferObject, "z_buffer");
  const std::optional<CudaArray> rgbBuffer = toCudaArray(rgbBufferObject, "rgb_buffer");
  const std::optional<CudaArray> surfaceNormalsBuffer =
      toCudaArray(surfaceNormalsBufferObject, "surface_normals_buffer");
  const std::optional<CudaArray> vertexIndexBuffer =
      toCudaArray(vertexIndexBufferObject, "vertex_index_buffer");
  const std::optional<CudaArray> triangleIndexBuffer =
      toCudaArray(triangleIndexBufferObject, "triangle_index_buffer");
  const std::optional<CudaArray> textureCoordinates =
      toCudaArray(textureCoordinatesObject, "texture_coordinates");
  const std::optional<CudaArray> textureTriangles =
      toCudaArray(textureTrianglesObject, "texture_triangles");
  const std::optional<CudaArray> perVertexDiffuseColor =
      toCudaArray(perVertexDiffuseColorObject, "per_vertex_diffuse_color");
  const std::optional<CudaArray> diffuseTexture =
      toCudaArray(diffuseTextureObject, "diffuse_texture");
  const std::optional<CudaArray> emissiveTexture =
      toCudaArray(emissiveTextureObject, "emissive_texture");

  MT_THROW_IF(
      vertexPositions.isCuda() && vertexPositions.dim() != 2 && vertexPositions.dim() != 3,
      "vertex_positions must have rank 2 or 3");
  const bool batched = vertexPositions.dim() == 3;
  if (batched) {
    validateBatchedVertexTensor(vertexPositions, "vertex_positions");
  } else {
    validateInputTensor(vertexPositions, "vertex_positions", kFloat, 3, /*int32Indexed=*/true);
  }
  validateInputTensor(triangles, "triangles", kInt, 3);
  // An empty array owns no memory, so take the device from the first array that has one.
  int device = -1;
  for (const CudaArray* array :
       {&vertexPositions,
        &triangles,
        vertexNormals ? &*vertexNormals : nullptr,
        textureCoordinates ? &*textureCoordinates : nullptr,
        textureTriangles ? &*textureTriangles : nullptr,
        perVertexDiffuseColor ? &*perVertexDiffuseColor : nullptr,
        diffuseTexture ? &*diffuseTexture : nullptr,
        emissiveTexture ? &*emissiveTexture : nullptr,
        &zBuffer}) {
    if (device == -1 && array != nullptr && array->device >= 0) {
      device = array->device;
    }
  }
  MT_THROW_IF(!isOnDevice(triangles, device), "triangles must be on the CUDA input device");
  const int64_t numVertices = batched ? vertexPositions.size(1) : vertexPositions.size(0);
  const int64_t batchSize = batched ? vertexPositions.size(0) : 1;

  if (vertexNormals.has_value()) {
    if (batched) {
      validateBatchedVertexTensor(*vertexNormals, "vertex_normals");
    } else {
      validateInputTensor(*vertexNormals, "vertex_normals", kFloat, 3, /*int32Indexed=*/true);
    }
    MT_THROW_IF(
        !(isOnDevice(*vertexNormals, device) && vertexNormals->shape == vertexPositions.shape),
        "vertex_normals must match vertex_positions on the CUDA input device");
  }
  if (textureCoordinates.has_value()) {
    validateInputTensor(
        *textureCoordinates, "texture_coordinates", kFloat, 2, /*int32Indexed=*/true);
    MT_THROW_IF(
        !isOnDevice(*textureCoordinates, device),
        "texture_coordinates must be on the CUDA input device");
  }
  if (textureTriangles.has_value()) {
    validateInputTensor(*textureTriangles, "texture_triangles", kInt, 3);
    MT_THROW_IF(
        !(isOnDevice(*textureTriangles, device) && textureTriangles->shape == triangles.shape),
        "texture_triangles must match triangles on the CUDA input device");
  }
  if (perVertexDiffuseColor.has_value()) {
    validateInputTensor(
        *perVertexDiffuseColor, "per_vertex_diffuse_color", kFloat, 3, /*int32Indexed=*/true);
    MT_THROW_IF(
        !(isOnDevice(*perVertexDiffuseColor, device) &&
          perVertexDiffuseColor->size(0) == numVertices),
        "per_vertex_diffuse_color must match the shared vertices on the CUDA input device");
  }

  const auto validateTextureTensor = [device](const CudaArray& texture, const char* name) {
    MT_THROW_IF(!isOnDevice(texture, device), "{} must be on the CUDA input device", name);
    MT_THROW_IF(texture.typestr != kFloat.typestr, "{} must have dtype Float", name);
    MT_THROW_IF(
        !(texture.dim() == 3 && texture.size(0) > 0 && texture.size(1) > 0 && texture.size(2) == 3),
        "{} must have shape [height, width, 3]",
        name);
    MT_THROW_IF(
        texture.size(0) > std::numeric_limits<int32_t>::max() ||
            texture.size(1) > std::numeric_limits<int32_t>::max(),
        "{} is too large",
        name);
    MT_THROW_IF(!texture.isContiguous(), "{} must be contiguous", name);
  };
  if (diffuseTexture.has_value()) {
    validateTextureTensor(*diffuseTexture, "diffuse_texture");
  }
  if (emissiveTexture.has_value()) {
    validateTextureTensor(*emissiveTexture, "emissive_texture");
  }
  MT_THROW_IF(
      diffuseTexture.has_value() && perVertexDiffuseColor.has_value(),
      "diffuse_texture and per_vertex_diffuse_color are mutually exclusive");
  MT_THROW_IF(
      (diffuseTexture.has_value() || emissiveTexture.has_value() || textureTriangles.has_value()) &&
          !textureCoordinates.has_value(),
      "textures and texture_triangles require texture_coordinates");
  MT_THROW_IF(!(nearClip > 0.0f), "near_clip must be positive");

  const int64_t height = camera.imageHeight();
  const int64_t width = camera.imageWidth();
  MT_THROW_IF(!(height > 0 && width > 0), "camera image must be non-empty");
  const size_t depthBufferSize = batched
      ? validateBatchedOutputTensor(zBuffer, "z_buffer", device, kFloat, batchSize, height, width)
      : validateOutputTensor(zBuffer, "z_buffer", device, kFloat, height, width);

  size_t rgbBufferSize = 0;
  if (rgbBuffer.has_value()) {
    rgbBufferSize = batched
        ? validateBatchedVectorOutputTensor(
              *rgbBuffer,
              "rgb_buffer",
              device,
              batchSize,
              height,
              width,
              zBuffer.stride(0),
              zBuffer.stride(1))
        : validateVectorOutputTensor(
              *rgbBuffer, "rgb_buffer", device, height, width, zBuffer.stride(0));
  }
  size_t triangleIndexBufferSize = 0;
  if (triangleIndexBuffer.has_value()) {
    triangleIndexBufferSize = batched
        ? validateBatchedOutputTensor(
              *triangleIndexBuffer, "triangle_index_buffer", device, kInt, batchSize, height, width)
        : validateOutputTensor(
              *triangleIndexBuffer, "triangle_index_buffer", device, kInt, height, width);
    MT_THROW_IF(
        triangleIndexBuffer->strides != zBuffer.strides,
        "triangle_index_buffer must have the same strides as z_buffer");
  }
  size_t vertexIndexBufferSize = 0;
  if (vertexIndexBuffer.has_value()) {
    vertexIndexBufferSize = batched
        ? validateBatchedOutputTensor(
              *vertexIndexBuffer, "vertex_index_buffer", device, kInt, batchSize, height, width)
        : validateOutputTensor(
              *vertexIndexBuffer, "vertex_index_buffer", device, kInt, height, width);
    MT_THROW_IF(
        vertexIndexBuffer->strides != zBuffer.strides,
        "vertex_index_buffer must have the same strides as z_buffer");
  }
  size_t surfaceNormalsBufferSize = 0;
  if (surfaceNormalsBuffer.has_value()) {
    surfaceNormalsBufferSize = batched ? validateBatchedVectorOutputTensor(
                                             *surfaceNormalsBuffer,
                                             "surface_normals_buffer",
                                             device,
                                             batchSize,
                                             height,
                                             width,
                                             zBuffer.stride(0),
                                             zBuffer.stride(1))
                                       : validateVectorOutputTensor(
                                             *surfaceNormalsBuffer,
                                             "surface_normals_buffer",
                                             device,
                                             height,
                                             width,
                                             zBuffer.stride(0));
  }
  std::vector<std::pair<const char*, const CudaArray*>> outputs{{"z_buffer", &zBuffer}};
  if (rgbBuffer.has_value()) {
    outputs.emplace_back("rgb_buffer", &*rgbBuffer);
  }
  if (surfaceNormalsBuffer.has_value()) {
    outputs.emplace_back("surface_normals_buffer", &*surfaceNormalsBuffer);
  }
  if (vertexIndexBuffer.has_value()) {
    outputs.emplace_back("vertex_index_buffer", &*vertexIndexBuffer);
  }
  if (triangleIndexBuffer.has_value()) {
    outputs.emplace_back("triangle_index_buffer", &*triangleIndexBuffer);
  }
  validateDistinctOutputStorage(outputs);

  // After validation: the non-empty z buffer has fixed the device even when every input is empty.
  const CudaDeviceGuard deviceGuard(device);
  const auto stream = reinterpret_cast<cudaStream_t>(streamHandle);

  const momentum::rasterizer::CudaRasterizerInputs rasterizerInputs{
      .positionsModel = vertexPositions.constData<float>(),
      .positionsModelSize = static_cast<size_t>(vertexPositions.numel()),
      .normalsModel = vertexNormals.has_value() ? vertexNormals->constData<float>() : nullptr,
      .normalsModelSize =
          vertexNormals.has_value() ? static_cast<size_t>(vertexNormals->numel()) : 0,
      .numVertices = static_cast<size_t>(numVertices),
      .triangles = triangles.constData<int32_t>(),
      .trianglesSize = static_cast<size_t>(triangles.numel()),
      .numTriangles = static_cast<size_t>(triangles.size(0)),
  };
  const momentum::rasterizer::CudaRasterizerShadingInputs shadingInputs{
      .textureCoordinates =
          textureCoordinates.has_value() ? textureCoordinates->constData<float>() : nullptr,
      .textureCoordinatesSize =
          textureCoordinates.has_value() ? static_cast<size_t>(textureCoordinates->numel()) : 0,
      .numTextureCoordinates =
          textureCoordinates.has_value() ? static_cast<size_t>(textureCoordinates->size(0)) : 0,
      .textureTriangles =
          textureTriangles.has_value() ? textureTriangles->constData<int32_t>() : nullptr,
      .textureTrianglesSize =
          textureTriangles.has_value() ? static_cast<size_t>(textureTriangles->numel()) : 0,
      .perVertexDiffuseColor =
          perVertexDiffuseColor.has_value() ? perVertexDiffuseColor->constData<float>() : nullptr,
      .perVertexDiffuseColorSize = perVertexDiffuseColor.has_value()
          ? static_cast<size_t>(perVertexDiffuseColor->numel())
          : 0,
      .diffuseTexture = diffuseTexture.has_value() ? diffuseTexture->constData<float>() : nullptr,
      .diffuseTextureSize =
          diffuseTexture.has_value() ? static_cast<size_t>(diffuseTexture->numel()) : 0,
      .diffuseTextureHeight =
          diffuseTexture.has_value() ? static_cast<int32_t>(diffuseTexture->size(0)) : 0,
      .diffuseTextureWidth =
          diffuseTexture.has_value() ? static_cast<int32_t>(diffuseTexture->size(1)) : 0,
      .emissiveTexture =
          emissiveTexture.has_value() ? emissiveTexture->constData<float>() : nullptr,
      .emissiveTextureSize =
          emissiveTexture.has_value() ? static_cast<size_t>(emissiveTexture->numel()) : 0,
      .emissiveTextureHeight =
          emissiveTexture.has_value() ? static_cast<int32_t>(emissiveTexture->size(0)) : 0,
      .emissiveTextureWidth =
          emissiveTexture.has_value() ? static_cast<int32_t>(emissiveTexture->size(1)) : 0,
      .material = &material,
      .lightsWorld = lights.empty() ? nullptr : lights.data(),
      .numLights = lights.size(),
  };
  const Eigen::Matrix4f model = modelMatrix.value_or(Eigen::Matrix4f::Identity());
  if (batched) {
    momentum::rasterizer::rasterizeMeshesCuda(
        rasterizerInputs,
        static_cast<size_t>(batchSize),
        camera,
        model,
        nearClip,
        momentum::rasterizer::CudaBatchedRasterizerBuffers{
            .zBuffer = zBuffer.mutableData<float>(),
            .zBufferSize = depthBufferSize,
            .triangleIndexBuffer = triangleIndexBuffer.has_value()
                ? triangleIndexBuffer->mutableData<int32_t>()
                : nullptr,
            .triangleIndexBufferSize = triangleIndexBufferSize,
            .vertexIndexBuffer =
                vertexIndexBuffer.has_value() ? vertexIndexBuffer->mutableData<int32_t>() : nullptr,
            .vertexIndexBufferSize = vertexIndexBufferSize,
            .surfaceNormalsBuffer = surfaceNormalsBuffer.has_value()
                ? surfaceNormalsBuffer->mutableData<float>()
                : nullptr,
            .surfaceNormalsBufferSize = surfaceNormalsBufferSize,
            .rgbBuffer = rgbBuffer.has_value() ? rgbBuffer->mutableData<float>() : nullptr,
            .rgbBufferSize = rgbBufferSize,
            .rowStride = zBuffer.stride(1),
            .imageStride = zBuffer.stride(0),
        },
        rgbBuffer.has_value() ? &shadingInputs : nullptr,
        backfaceCulling,
        depthOffset,
        stream);
  } else {
    momentum::rasterizer::rasterizeMeshCuda(
        rasterizerInputs,
        camera,
        model,
        nearClip,
        momentum::rasterizer::CudaRasterizerBuffers{
            .zBuffer = zBuffer.mutableData<float>(),
            .zBufferSize = depthBufferSize,
            .triangleIndexBuffer = triangleIndexBuffer.has_value()
                ? triangleIndexBuffer->mutableData<int32_t>()
                : nullptr,
            .triangleIndexBufferSize = triangleIndexBufferSize,
            .vertexIndexBuffer =
                vertexIndexBuffer.has_value() ? vertexIndexBuffer->mutableData<int32_t>() : nullptr,
            .vertexIndexBufferSize = vertexIndexBufferSize,
            .surfaceNormalsBuffer = surfaceNormalsBuffer.has_value()
                ? surfaceNormalsBuffer->mutableData<float>()
                : nullptr,
            .surfaceNormalsBufferSize = surfaceNormalsBufferSize,
            .rgbBuffer = rgbBuffer.has_value() ? rgbBuffer->mutableData<float>() : nullptr,
            .rgbBufferSize = rgbBufferSize,
            .rowStride = zBuffer.stride(0),
        },
        rgbBuffer.has_value() ? &shadingInputs : nullptr,
        backfaceCulling,
        depthOffset,
        stream);
  }
}

} // namespace
} // namespace pymomentum

PYBIND11_MODULE(_renderer_cuda, module) {
  module.attr("__name__") = "pymomentum._renderer_cuda";
  module.doc() = "CUDA rasterization functions for Momentum meshes.";

  py::module_::import("pymomentum.camera");
  py::module_::import("pymomentum.renderer");

  module.def(
      "rasterize_mesh",
      &pymomentum::rasterizeMeshCuda,
      R"(Rasterize a mesh into caller-owned CUDA buffers.

Arrays are any objects that expose ``__cuda_array_interface__``, such as CUDA ``torch.Tensor`` objects; this module does not depend on PyTorch. This non-differentiable path mutates every supplied output in place and never allocates output buffers. The required depth target participates in the depth test. Supplying an RGB target enables native Phong shading; triangle-index, vertex-index, and eye-space surface-normal targets are independently optional. Batched positions share topology, camera, material, textures, and lights. Perspective-correct barycentric coordinates and interpolated normals remain transient in the CUDA kernel. Exact-depth ties are unspecified and may mix independently written RGB channels or optional outputs.

:param vertex_positions: Contiguous CUDA float32 tensor with shape ``(n_vertices, 3)`` or ``(batch, n_vertices, 3)``.
:param vertex_normals: Optional contiguous CUDA float32 tensor matching ``vertex_positions``. Face normals are used when omitted.
:param triangles: Contiguous CUDA int32 tensor with shape ``(n_triangles, 3)`` shared by the batch.
:param camera: Camera shared by every batch entry.
:param z_buffer: Required caller-owned padded CUDA depth target.
:param rgb_buffer: Optional caller-owned padded CUDA RGB target. Its presence enables shading.
:param surface_normals_buffer: Optional caller-owned eye-space surface-normal target.
:param vertex_index_buffer: Optional caller-owned closest-vertex target.
:param triangle_index_buffer: Optional caller-owned triangle-index target.
:param material: Host-side Phong material parameters. Embedded NumPy textures are not supported.
:param texture_coordinates: Optional contiguous CUDA float32 UV coordinates with shape ``(n_coordinates, 2)``.
:param texture_triangles: Optional contiguous CUDA int32 UV indices matching ``triangles``. Mesh topology is reused when omitted.
:param per_vertex_diffuse_color: Optional contiguous CUDA float32 colors with shape ``(n_vertices, 3)``, shared by every batch entry.
:param diffuse_texture: Optional contiguous CUDA float32 RGB texture with shape ``(height, width, 3)``.
:param emissive_texture: Optional contiguous CUDA float32 RGB texture with shape ``(height, width, 3)``.
:param lights: Host-side lights in world space. An empty list selects the default camera light; at most 16 explicit lights are supported.
:param model_matrix: Optional model transformation matrix shared by the batch.
:param back_face_culling: Whether to discard back-facing triangles.
:param near_clip: Per-pixel near clipping distance.
:param depth_offset: Value added to rasterized depth before depth testing.
:param stream: Required CUDA stream handle (``cudaStream_t`` as an integer) on which the work is launched. Pass the stream the arrays are used on: ``torch.cuda.current_stream(device).cuda_stream`` from PyTorch, ``cupy.cuda.get_current_stream().ptr`` from CuPy, or ``int(stream)`` for a Numba stream. There is no default because work on another stream races the caller's stream and is not recorded by CUDA graph capture.
)",
      py::arg("vertex_positions"),
      py::arg("vertex_normals"),
      py::arg("triangles"),
      py::arg("camera"),
      py::arg("z_buffer"),
      py::arg("rgb_buffer") = std::nullopt,
      py::kw_only(),
      py::arg("surface_normals_buffer") = std::nullopt,
      py::arg("vertex_index_buffer") = std::nullopt,
      py::arg("triangle_index_buffer") = std::nullopt,
      py::arg("material") = momentum::rasterizer::PhongMaterial{},
      py::arg("texture_coordinates") = std::nullopt,
      py::arg("texture_triangles") = std::nullopt,
      py::arg("per_vertex_diffuse_color") = std::nullopt,
      py::arg("diffuse_texture") = std::nullopt,
      py::arg("emissive_texture") = std::nullopt,
      py::arg("lights") = std::vector<momentum::rasterizer::Light>{},
      py::arg("model_matrix") = std::nullopt,
      py::arg("back_face_culling") = true,
      py::arg("near_clip") = 0.1f,
      py::arg("depth_offset") = 0.0f,
      py::arg("stream"));
}
