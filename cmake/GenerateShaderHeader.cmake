# GenerateShaderHeader.cmake
#
# Converts a Metal shader source file (.metal) into a C++ header containing
# the shader source as a constexpr string literal. This embeds the shader
# at compile time, eliminating runtime file I/O.
#
# Usage:
#   generate_shader_header(<input.metal> <output.h>)
#
# The generated header defines:
#   namespace openmc::metal {
#     constexpr const char* METAL_XS_SHADER_SOURCE = R"metal(...)metal";
#   }
#
# Copyright (c) 2026 Thorium Atomics Inc. All rights reserved.

function(generate_shader_header SHADER_INPUT SHADER_OUTPUT)
  get_filename_component(OUTPUT_DIR ${SHADER_OUTPUT} DIRECTORY)

  add_custom_command(
    OUTPUT ${SHADER_OUTPUT}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${OUTPUT_DIR}
    COMMAND ${CMAKE_COMMAND}
      -DSHADER_INPUT=${SHADER_INPUT}
      -DSHADER_OUTPUT=${SHADER_OUTPUT}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateShaderHeaderImpl.cmake
    DEPENDS ${SHADER_INPUT}
    COMMENT "Generating Metal shader header from ${SHADER_INPUT}"
    VERBATIM
  )

  # Create a custom target that depends on the generated file
  add_custom_target(metal_shader_header DEPENDS ${SHADER_OUTPUT})
  add_dependencies(libopenmc metal_shader_header)
endfunction()
