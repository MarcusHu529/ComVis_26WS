cmake_minimum_required(VERSION 3.21.0)
project(CV_Ex7 VERSION 0.1.0)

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

# I put the if(NOT UNIX) here for simplicity but of course if another FindXX.cmake is needed then probably two seperate folders in /CMakeModules are necessary one for Windows and one for Linux
# and then depending on whether we are on Windows or Unix we set CMAKE_MODULE_PATH to either /CMakeModules/Win or /CMakeModules/Unix
find_package(Qt5 COMPONENTS Core)
find_package(Qt5 COMPONENTS Gui)
find_package(Qt5 COMPONENTS Widgets)
find_package(Qt5 COMPONENTS Test)
find_package(Qt5 COMPONENTS Concurrent)


find_package( OpenCV REQUIRED )
include_directories("${PROJECT_SOURCE_DIR}/include" ${OpenCV_INCLUDE_DIRS})

message(STATUS "${OpenCV_INCLUDE_DIRS}")

set(SOURCE_FILES
  CV_Ex7_Start.cpp
)

set(HEADER_FILES

)

add_executable(${PROJECT_NAME} ${SOURCE_FILES} ${HEADER_FILES})

target_link_libraries(${PROJECT_NAME} PRIVATE  ${OpenCV_LIBS} )

# reference solution, only built if the solution source is present
if(EXISTS "${PROJECT_SOURCE_DIR}/CV_Ex7_Solution.cpp")
  add_executable(${PROJECT_NAME}_Solution CV_Ex7_Solution.cpp)
  target_link_libraries(${PROJECT_NAME}_Solution PRIVATE  ${OpenCV_LIBS} )
endif()
#target_link_libraries(${PROJECT_NAME} PRIVATE  Qt5::Core)
#target_link_libraries(${PROJECT_NAME} PRIVATE  Qt5::Gui)
#target_link_libraries(${PROJECT_NAME} PRIVATE  Qt5::Widgets)
#target_link_libraries(${PROJECT_NAME} PRIVATE  Qt5::Test)
#target_link_libraries(${PROJECT_NAME} PRIVATE  Qt5::Concurrent)

#set(CPACK_PROJECT_NAME ${PROJECT_NAME})
#set(CPACK_PROJECT_VERSION ${PROJECT_VERSION})
#include(CPack)
