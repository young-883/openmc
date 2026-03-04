# GenerateShaderHeaderImpl.cmake
#
# Implementation script called by GenerateShaderHeader.cmake at build time.
# Reads a .metal file and writes a C++ header with the source embedded
# as a raw string literal.

file(READ ${SHADER_INPUT} SHADER_CONTENT)

file(WRITE ${SHADER_OUTPUT}
"// Auto-generated from ${SHADER_INPUT} — do not edit
#ifndef OPENMC_METAL_XS_SHADER_H
#define OPENMC_METAL_XS_SHADER_H

namespace openmc {
namespace metal {

constexpr const char* METAL_XS_SHADER_SOURCE = R\"metal(
${SHADER_CONTENT}
)metal\";

} // namespace metal
} // namespace openmc

#endif // OPENMC_METAL_XS_SHADER_H
")
