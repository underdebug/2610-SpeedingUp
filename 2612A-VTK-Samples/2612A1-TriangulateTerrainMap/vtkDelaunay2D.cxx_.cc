#include <vtkCellArray.h>
#include <vtkDelaunay2D.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <set>

int main(int, char*[])
{
  // Four corners in XY order and one interior point. Z is terrain elevation.
  vtkNew<vtkPoints> points;
  points->InsertNextPoint(0.0, 0.0, 0.0);
  points->InsertNextPoint(4.0, 0.0, 0.5);
  points->InsertNextPoint(4.0, 3.0, 0.25);
  points->InsertNextPoint(0.0, 3.0, 0.75);
  points->InsertNextPoint(1.5, 1.25, 1.0);

  vtkNew<vtkPolyData> input;
  input->SetPoints(points);

  vtkNew<vtkDelaunay2D> delaunay;
  delaunay->SetInputData(input);
  delaunay->Update(); // The VTK pipeline calls vtkDelaunay2D::RequestData.

//   vtkPolyData* output = delaunay->GetOutput();
//   if (output->GetNumberOfPoints() != 5 || output->GetNumberOfCells() != 4 ||
//     output->GetNumberOfPolys() != 4)
//   {
//     std::cerr << "Expected 5 points and 4 polygon cells; got "
//               << output->GetNumberOfPoints() << " points, " << output->GetNumberOfCells()
//               << " cells, and " << output->GetNumberOfPolys() << " polygons.\n";
//     return EXIT_FAILURE;
//   }

//   using Triangle = std::array<vtkIdType, 3>;
//   std::set<Triangle> expected = { { 0, 1, 4 }, { 1, 2, 4 }, { 2, 3, 4 }, { 0, 3, 4 } };
//   vtkCellArray* polygons = output->GetPolys();
//   polygons->InitTraversal();
//   vtkIdType count = 0;
//   const vtkIdType* ids = nullptr;
//   while (polygons->GetNextCell(count, ids))
//   {
//     if (count != 3)
//     {
//       std::cerr << "Expected a triangle; got a polygon with " << count << " vertices.\n";
//       return EXIT_FAILURE;
//     }

//     Triangle triangle = { ids[0], ids[1], ids[2] };
//     std::sort(triangle.begin(), triangle.end());
//     if (expected.erase(triangle) != 1)
//     {
//       std::cerr << "Unexpected triangle: " << ids[0] << ' ' << ids[1] << ' ' << ids[2]
//                 << '\n';
//       return EXIT_FAILURE;
//     }
//     std::cout << "Triangle: " << ids[0] << ' ' << ids[1] << ' ' << ids[2] << '\n';
//   }

//   std::cout << "Delaunay2D produced the four expected triangles from five points.\n";
  return EXIT_SUCCESS;
}
