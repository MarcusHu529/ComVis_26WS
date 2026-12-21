cmake_minimum_required(VERSION 3.21.0)
project(CV_Ex5 VERSION 0.1.0)

#

if(CXX)
  enable_language(CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CXX_FLAGS_RELEASE_TMP  ${CMAKE_CXX_FLAGS_RELEASE})

string(APPEND CXX_FLAGS_RELEASE_TMP " ")
string(APPEND CXX_FLAGS_RELEASE_TMP ${CMAKE_MARCH_FLAG})

set(CMAKE_CXX_FLAGS_RELEASE ${CXX_FLAGS_RELEASE_TMP})

#message(STATUS "CXX_RELEASE_FLAGS: ${CXX_FLAGS_RELEASE_TMP}")

find_package(Qt5 COMPONENTS Core)
find_package(Qt5 COMPONENTS Gui)
find_package(Qt5 COMPONENTS Widgets)
find_package(Qt5 COMPONENTS Test)
find_package(Qt5 COMPONENTS Concurrent)




list(APPEND CMAKE_PREFIX_PATH "E:/libtorch")
find_package(Torch REQUIRED)

find_package( OpenCV REQUIRED )
include_directories("${PROJECT_SOURCE_DIR}/include" ${OpenCV_INCLUDE_DIRS})

message(STATUS "${OpenCV_INCLUDE_DIRS}")

set(SOURCE_FILES
  CV_Ex5_Start.cpp
)

set(HEADER_FILES

)

add_executable(${PROJECT_NAME} ${SOURCE_FILES} ${HEADER_FILES})

target_link_libraries(${PROJECT_NAME} PRIVATE  ${TORCH_LIBRARIES} )
target_link_libraries(${PROJECT_NAME} PRIVATE  ${OpenCV_LIBS} )

# The following code block is suggested to be used on Windows.
# According to https://github.com/pytorch/pytorch/issues/25457,
# the DLLs need to be copied to avoid memory errors.
if (MSVC)
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  if(TORCH_DLLS)
    add_custom_command(TARGET ${PROJECT_NAME}
                       POST_BUILD
                       COMMAND ${CMAKE_COMMAND} -E copy_if_different
                       ${TORCH_DLLS}
                       $<TARGET_FILE_DIR:${PROJECT_NAME}>)
  endif()
endif (MSVC)
