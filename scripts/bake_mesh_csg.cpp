// Bake the triangulated OBJ fixture to the sampled-field byte format.
// Run from the repository root. See docs/web-viewer.md for the command.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <vector>

struct Vec {
    double x, y, z;

    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(double s) const { return {x * s, y * s, z * s}; }
    double dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
    double norm2() const { return dot(*this); }
    double norm() const { return std::sqrt(norm2()); }
    Vec cross(Vec b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
};

static double segment_distance2(Vec p, Vec a, Vec b) {
    const auto edge = b - a;
    const auto delta = p - a;
    return (delta - edge * std::clamp(delta.dot(edge) / edge.norm2(), 0.0, 1.0)).norm2();
}

struct Triangle {
    Vec a, b, c;
    Vec ab, ac, normal;

    Triangle(Vec a, Vec b, Vec c) : a(a), b(b), c(c), ab(b - a), ac(c - a), normal(ab.cross(ac)) {
        if (normal.norm2() == 0) throw std::runtime_error("degenerate triangle");
    }

    double distance2(Vec p) const {
        const auto ap = p - a;
        const double height = ap.dot(normal);
        const auto projection = ap - normal * (height / normal.norm2());
        const double along_b = projection.cross(ac).dot(normal);
        const double along_c = ab.cross(projection).dot(normal);
        if (along_b >= 0 && along_c >= 0 && along_b + along_c <= normal.norm2()) {
            return height * height / normal.norm2();
        }
        return std::min({segment_distance2(p, a, b), segment_distance2(p, b, c),
                         segment_distance2(p, c, a)});
    }

    double solid_angle(Vec p) const {
        const auto u = a - p, v = b - p, w = c - p;
        const double lu = u.norm(), lv = v.norm(), lw = w.norm();
        return 2 * std::atan2(u.dot(v.cross(w)), lu * lv * lw + u.dot(v) * lw +
                               v.dot(w) * lu + w.dot(u) * lv);
    }
};

static std::vector<Triangle> load_mesh(const char *path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open the input OBJ");
    std::vector<Vec> vertices;
    std::vector<Triangle> triangles;
    std::map<std::array<unsigned, 2>, std::array<int, 2>> edges;
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        std::string kind;
        row >> kind;
        if (kind == "v") {
            Vec vertex{};
            if (!(row >> vertex.x >> vertex.y >> vertex.z) ||
                !std::isfinite(vertex.x) || !std::isfinite(vertex.y) || !std::isfinite(vertex.z)) {
                throw std::runtime_error("invalid vertex");
            }
            vertices.push_back(vertex);
        } else if (kind == "f") {
            std::array<unsigned, 3> face{};
            for (auto &index : face) {
                std::string corner;
                if (!(row >> corner)) throw std::runtime_error("expected a triangulated OBJ face");
                const auto slash = corner.find('/');
                const auto end = corner.data() + std::min(slash, corner.size());
                const auto result = std::from_chars(corner.data(), end, index);
                if (result.ec != std::errc{} || result.ptr != end || index == 0 || index > vertices.size()) {
                    throw std::runtime_error("face needs a positive index into the OBJ positions");
                }
            }
            std::string extra;
            if (row >> extra && !extra.starts_with('#')) {
                throw std::runtime_error("expected a triangulated OBJ face");
            }
            triangles.emplace_back(vertices[face[0] - 1], vertices[face[1] - 1], vertices[face[2] - 1]);
            for (size_t i = 0; i < face.size(); ++i) {
                const auto a = face[i], b = face[(i + 1) % face.size()];
                ++edges[{std::min(a, b), std::max(a, b)}][a < b];
            }
        }
    }
    if (triangles.empty() || !std::ranges::all_of(edges, [](const auto &edge) {
            return edge.second == std::array{1, 1};
        })) {
        throw std::runtime_error("expected a closed, consistently oriented triangle mesh");
    }
    return triangles;
}

static std::vector<unsigned char> bake(const std::vector<Triangle> &triangles, int side) {
    if (side < 5 || side > 129 || side % 2 == 0) throw std::runtime_error("expected an odd grid side from 5 to 129");
    const double cell = 4.0 / (side - 1);
    const double quantum = cell / 32.0;
    std::vector<unsigned char> samples;
    for (int z = 0; z < side; ++z) {
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                const Vec p{(x - side / 2) * cell, (y - side / 2) * cell, (z - side / 2) * cell};
                double distance2 = std::numeric_limits<double>::infinity();
                double angle = 0;
                for (const auto &triangle : triangles) {
                    distance2 = std::min(distance2, triangle.distance2(p));
                    angle += triangle.solid_angle(p);
                }
                const double distance = std::sqrt(distance2);
                // The oppositely wound inner surface cancels the outer winding in the cavity.
                const int sign = angle > 2 * std::numbers::pi ? -1 : 1;
                const int sample = 127 + static_cast<int>(std::lround(
                    std::clamp(sign * distance / quantum, -127.0, 127.0)));
                if (std::min({x, y, z}) == 0 || std::max({x, y, z}) == side - 1) {
                    if (sample != 254) throw std::runtime_error("grid does not pad the fixture");
                }
                samples.push_back(static_cast<unsigned char>(sample));
            }
        }
    }
    return samples;
}

int main(int argc, char **argv) try {
    if (argc != 1 && argc != 4) throw std::runtime_error("usage: bake_mesh_csg [input.obj output.sdf8 side]");
    const char *input = argc == 1 ? "crates/sdf-core/src/examples/mesh_csg/hollow_shell.obj" : argv[1];
    const char *path = argc == 1 ? "crates/sdf-core/src/examples/mesh_csg/hollow_shell.sdf8" : argv[2];
    const auto samples = bake(load_mesh(input), argc == 1 ? 33 : std::stoi(argv[3]));
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char *>(samples.data()), samples.size());
    if (!output) throw std::runtime_error("cannot write the baked field");
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
