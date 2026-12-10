# Remove cache overrides written by older Qwen4 builds. Keep caller-provided
# FetchContent settings and use configure-local overrides below.
foreach(_dep IN ITEMS METAL_CPP JSON FMT GGUFLIB NANOBIND)
  set(_source FETCHCONTENT_SOURCE_DIR_${_dep})
  get_property(_help CACHE "${_source}" PROPERTY HELPSTRING)
  if(_help STREQUAL "Bundled Qwen4 build dependency")
    unset(${_source} CACHE)
  endif()
endforeach()
get_property(_help CACHE FETCHCONTENT_FULLY_DISCONNECTED PROPERTY HELPSTRING)
if(_help STREQUAL "Use local sources")
  unset(FETCHCONTENT_FULLY_DISCONNECTED CACHE)
endif()

if(MLX_USE_BUNDLED_DEPS)
  get_filename_component(_bundled
                         "${CMAKE_CURRENT_LIST_DIR}/../../third_party" ABSOLUTE)
  set(_deps json)
  if(MLX_BUILD_METAL)
    list(APPEND _deps metal_cpp)
  endif()
  if(NOT USE_SYSTEM_FMT)
    list(APPEND _deps fmt)
  endif()
  if(MLX_BUILD_GGUF)
    list(APPEND _deps gguflib)
  endif()
  if(MLX_BUILD_PYTHON_BINDINGS)
    list(APPEND _deps nanobind)
  endif()

  foreach(_dep IN LISTS _deps)
    if(NOT IS_DIRECTORY "${_bundled}/${_dep}")
      message(FATAL_ERROR "Missing bundled source ${_bundled}/${_dep}")
    endif()
    string(TOUPPER "${_dep}" _name)
    # FetchContent initializes its cache entry from the visible variable.
    # Seed the cache first so switching off bundled sources clears the override.
    set(FETCHCONTENT_SOURCE_DIR_${_name} "" CACHE PATH
        "Override the source directory for ${_dep}")
    set(FETCHCONTENT_SOURCE_DIR_${_name} "${_bundled}/${_dep}")
  endforeach()
endif()
