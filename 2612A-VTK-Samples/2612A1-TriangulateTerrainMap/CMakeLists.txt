cmake_minimum_required(VERSION 3.16)

project(TriangulateTerrainMap LANGUAGES CXX)

find_package(VTK 9 REQUIRED CONFIG
  COMPONENTS
    CommonColor
    CommonCore
    CommonDataModel
    FiltersCore
    FiltersGeneral
    InteractionStyle
    RenderingCore
    RenderingOpenGL2
  HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../3rdParty/VTK-9.7.2/install-debug"
)

add_executable(TriangulateTerrainMap main.cpp)
target_link_libraries(TriangulateTerrainMap PRIVATE ${VTK_LIBRARIES})
vtk_module_autoinit(TARGETS TriangulateTerrainMap MODULES ${VTK_LIBRARIES})
