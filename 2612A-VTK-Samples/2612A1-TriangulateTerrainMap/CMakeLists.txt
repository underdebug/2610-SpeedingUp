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

include(CTest)
if(BUILD_TESTING)
  add_executable(TestDelaunay2D vtkDelaunay2D.cxx_.cc)
  target_link_libraries(TestDelaunay2D PRIVATE VTK::FiltersCore)

  set(DELAUNAY2D_SOURCE "" CACHE FILEPATH
    "Optional vtkDelaunay2D.cxx from the checkout matching the configured VTK")
  if(DELAUNAY2D_SOURCE)
    target_sources(TestDelaunay2D PRIVATE "${DELAUNAY2D_SOURCE}")
  endif()

  add_test(NAME Delaunay2D.RequestData COMMAND TestDelaunay2D)
endif()
