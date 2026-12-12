/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <momentum/character/fwd.h>
#include <momentum/character/marker.h>
#include <momentum/common/filesystem.h>
#include <momentum/io/fbx/fbx_io.h>
#include <momentum/math/types.h>

#include <span>

namespace momentum {

// Using keepLocators means the Nulls in the transform hierarchy will be turned into Locators.
// This is different from historical momentum behavior so it's off by default.
// Permissive mode allows loading mesh-only characters (without skin weights).
Character loadUfbxCharacter(
    const filesystem::path& inputPath,
    KeepLocators keepLocators = KeepLocators::No,
    Permissive permissive = Permissive::No,
    LoadBlendShapes loadBlendShapes = LoadBlendShapes::No,
    bool stripNamespaces = true);

// Permissive mode allows loading mesh-only characters (without skin weights).
Character loadUfbxCharacter(
    std::span<const std::byte> inputData,
    KeepLocators keepLocators = KeepLocators::No,
    Permissive permissive = Permissive::No,
    LoadBlendShapes loadBlendShapes = LoadBlendShapes::No,
    bool stripNamespaces = true);

/// Implementation of loadFbxCharacters(); see fbx_io.h.
std::vector<Character> loadUfbxCharacters(
    const filesystem::path& inputPath,
    KeepLocators keepLocators = KeepLocators::No,
    Permissive permissive = Permissive::No,
    LoadBlendShapes loadBlendShapes = LoadBlendShapes::No,
    bool stripNamespaces = true);

/// Implementation of loadFbxCharacters(); see fbx_io.h.
std::vector<Character> loadUfbxCharacters(
    std::span<const std::byte> inputData,
    KeepLocators keepLocators = KeepLocators::No,
    Permissive permissive = Permissive::No,
    LoadBlendShapes loadBlendShapes = LoadBlendShapes::No,
    bool stripNamespaces = true);

/// Implementation of loadFbxCharactersWithMotion(); see fbx_io.h.
std::tuple<std::vector<std::pair<Character, std::vector<MatrixXf>>>, float>
loadUfbxCharactersWithMotion(
    std::span<const std::byte> inputData,
    KeepLocators keepLocators = KeepLocators::No,
    Permissive permissive = Permissive::No,
    LoadBlendShapes loadBlendShapes = LoadBlendShapes::No,
    bool stripNamespaces = true);

/// Implementation of loadFbxCharactersWithMotion(); see fbx_io.h.
std::tuple<std::vector<std::pair<Character, std::vector<MatrixXf>>>, float>
loadUfbxCharactersWithMotion(
    const filesystem::path& inputPath,
    KeepLocators keepLocators = KeepLocators::No,
    Permissive permissive = Permissive::No,
    LoadBlendShapes loadBlendShapes = LoadBlendShapes::No,
    bool stripNamespaces = true);

// Permissive mode allows loading mesh-only characters (without skin weights).
std::tuple<Character, std::vector<MatrixXf>, float> loadUfbxCharacterWithMotion(
    const filesystem::path& inputPath,
    KeepLocators keepLocators = KeepLocators::No,
    Permissive permissive = Permissive::No,
    LoadBlendShapes loadBlendShapes = LoadBlendShapes::No,
    bool stripNamespaces = true);

// Permissive mode allows loading mesh-only characters (without skin weights).
std::tuple<Character, std::vector<MatrixXf>, float> loadUfbxCharacterWithMotion(
    std::span<const std::byte> inputData,
    KeepLocators keepLocators = KeepLocators::No,
    Permissive permissive = Permissive::No,
    LoadBlendShapes loadBlendShapes = LoadBlendShapes::No,
    bool stripNamespaces = true);

MarkerSequence loadUfbxMarkerSequence(
    const filesystem::path& filename,
    bool stripNamespaces = true);

/// Load a MarkerSequence from an in-memory FBX byte buffer.
///
/// Same semantics as the filename overload but parses the FBX scene from a buffer instead of
/// reading from disk. ufbx reads the buffer in place, so this is true zero-copy.
///
/// @param[in] inputData Buffer holding the FBX file contents.
/// @param[in] stripNamespaces Removes namespace from joints when true. True by default.
/// @return A MarkerSequence object containing the marker animation data, or an empty sequence
///         if no markers or animations are found.
MarkerSequence loadUfbxMarkerSequence(
    std::span<const std::byte> inputData,
    bool stripNamespaces = true);

} // namespace momentum
