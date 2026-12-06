get_filename_component(_qwen4_dependencies
                       "${CMAKE_CURRENT_LIST_DIR}/../../third_party" ABSOLUTE)

# The Qwen4 Apple build uses the dependency sources shipped in this checkout.
# Missing sources or additional downloads must fail during configuration.
set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "Use local sources" FORCE)
foreach(_qwen4_dependency IN ITEMS metal_cpp json fmt gguflib nanobind)
  set(_qwen4_dependency_dir "${_qwen4_dependencies}/${_qwen4_dependency}")
  if(NOT IS_DIRECTORY "${_qwen4_dependency_dir}")
    message(FATAL_ERROR "Missing bundled source ${_qwen4_dependency_dir}")
  endif()
  string(TOUPPER "${_qwen4_dependency}" _qwen4_dependency_name)
  set(FETCHCONTENT_SOURCE_DIR_${_qwen4_dependency_name}
      "${_qwen4_dependency_dir}" CACHE PATH "Bundled Qwen4 build dependency" FORCE)
endforeach()
