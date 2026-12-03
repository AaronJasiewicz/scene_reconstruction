#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <pybind11/numpy.h>
#include <pcl/surface/organized_fast_mesh.h>

namespace py = pybind11;

// H x W x 3 optical-frame points, in metres. NaN pixels retain their raster slot.
py::array_t<std::int32_t> triangulate(
    py::array_t<float, py::array::c_style | py::array::forcecast> xyz, float max_edge_m) {
    if (xyz.ndim() != 3 || xyz.shape(2) != 3 || xyz.shape(0) < 2 || xyz.shape(1) < 2 ||
        !std::isfinite(max_edge_m) || max_edge_m <= 0)
        throw std::invalid_argument("Expected H x W x 3 and a positive maximum edge length");
    using Mesher = pcl::OrganizedFastMesh<pcl::PointXYZ>;
    auto cloud = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>(xyz.shape(1), xyz.shape(0));
    cloud->is_dense = false;
    const float* src = xyz.data();
    for (auto& p : cloud->points) {
        p.x = *src++;
        p.y = *src++;
        p.z = *src++;
    }
    Mesher mesher;
    mesher.setInputCloud(cloud);
    mesher.setTriangulationType(Mesher::TRIANGLE_ADAPTIVE_CUT);
    mesher.setTrianglePixelSize(1);
    mesher.setMaxEdgeLength(max_edge_m);
    // Use the explicit metric edge limit, with no additional viewing-angle prior.
    mesher.setAngleTolerance(-1.0f);
    std::vector<pcl::Vertices> polygons;
    mesher.reconstruct(polygons);
    py::array_t<std::int32_t> out({static_cast<py::ssize_t>(polygons.size()), py::ssize_t(3)});
    auto result = out.mutable_unchecked<2>();
    for (std::size_t i = 0; i < polygons.size(); ++i) {
        const auto& vertices = polygons[i].vertices;
        if (vertices.size() != 3) throw std::runtime_error("Expected triangles from PCL");
        for (int j = 0; j < 3; ++j) result(i, j) = vertices[j];
    }
    return out;
}

PYBIND11_MODULE(_harbor_pcl, m) {
    m.def("triangulate", &triangulate, "Return Nx3 flattened raster indices from PCL OrganizedFastMesh.");
}
