vtk=/home/roots/develop/3rdParty/VTK-9.7.2

cmake -S "$vtk" -B "$vtk/build-debug" -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_INSTALL_PREFIX="$vtk/install-debug" \
  -DBUILD_SHARED_LIBS=ON \
  -DVTK_BUILD_TESTING=OFF \
  -DVTK_BUILD_EXAMPLES=OFF \
  -DVTK_WRAP_PYTHON=OFF \
  -DVTK_GROUP_ENABLE_Qt=NO &&
cmake --build "$vtk/build-debug" --parallel 2 &&
cmake --install "$vtk/build-debug"
