cmake_minimum_required(VERSION 3.16)
project(geoscope_baker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(GEOSCOPE_REQUIRE_OIDN "Échouer la configuration CMake si Open Image Denoise est absent" OFF)

find_package(embree 4 REQUIRED)
find_package(Threads REQUIRED)

if(GEOSCOPE_REQUIRE_OIDN)
  find_package(OpenImageDenoise 2.3.1 REQUIRED)
else()
  find_package(OpenImageDenoise QUIET)
endif()

add_executable(geoscope_baker
  src/main.cpp
  ${XATLAS_DIR}/source/xatlas/xatlas.cpp
)

target_include_directories(geoscope_baker PRIVATE
  ${XATLAS_DIR}/source/xatlas
  ${JSON_INCLUDE_DIR}
)

target_link_libraries(geoscope_baker PRIVATE
  embree
  Threads::Threads
)

if(OpenImageDenoise_FOUND)
  target_compile_definitions(geoscope_baker PRIVATE
    GEOSCOPE_USE_OIDN=1
    GEOSCOPE_OIDN_VERSION="${OpenImageDenoise_VERSION}"
  )
  target_link_libraries(geoscope_baker PRIVATE OpenImageDenoise)
endif()

if(UNIX)
  target_compile_options(geoscope_baker PRIVATE -O3 -Wall -Wextra)
endif()
