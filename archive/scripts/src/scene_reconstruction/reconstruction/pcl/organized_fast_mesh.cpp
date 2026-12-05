#include <array>
#include <cmath>
#include <string>
#include <cstdint>
#include <stdexcept>
#include <pybind11/numpy.h>
#include <pcl/surface/organized_fast_mesh.h>

namespace py = pybind11;

// H x W x 3 optical-frame points, in metres. NaN pixels retain their raster slot.
py::array_t<std::int32_t> triangulate(
    py::array_t<float, py::array::c_style | py::array::forcecast> xyz, float max_edge_m,
    const std::string& cut, int pixel_size, float angle_tolerance_rad) {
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
    if (cut == "adaptive") mesher.setTriangulationType(Mesher::TRIANGLE_ADAPTIVE_CUT);
    else if (cut == "left") mesher.setTriangulationType(Mesher::TRIANGLE_LEFT_CUT);
    else if (cut == "right") mesher.setTriangulationType(Mesher::TRIANGLE_RIGHT_CUT);
    else throw std::invalid_argument("Unsupported PCL triangle cut");
    if (pixel_size < 1) throw std::invalid_argument("Expected positive triangle pixel size");
    mesher.setTrianglePixelSize(pixel_size);
    mesher.setMaxEdgeLength(max_edge_m);
    mesher.setAngleTolerance(angle_tolerance_rad);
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
    m.attr("supports_mesh_options") = true;
    // Defaults retain the original two-argument native ABI. The package passes all five values.
    m.def("triangulate", &triangulate, py::arg("xyz"), py::arg("max_edge_m"),
          py::arg("cut") = "adaptive", py::arg("pixel_size") = 1, py::arg("angle_tolerance_rad") = -1.f,
          "Return Nx3 flattened raster indices from PCL OrganizedFastMesh.");
}
