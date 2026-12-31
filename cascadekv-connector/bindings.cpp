// SPDX-License-Identifier: Apache-2.0
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <type_traits>

#include "index.h"
#include "page_session.h"
#include "worker.h"
#include "ckv/profile.h"

namespace py = pybind11;
using namespace cascadekv;
namespace {
// Plans travel inside vLLM's local scheduler/worker messages, never on disk.
static_assert(std::is_trivially_copyable_v<Op> && sizeof(Op) == 104);
py::bytes pack(const std::vector<Op>& ops) {
  if (ops.empty()) return py::bytes("");
  return py::bytes(reinterpret_cast<const char*>(ops.data()),
                   ops.size() * sizeof(Op));
}
std::vector<Op> unpack(const py::bytes& packed) {
  auto bytes = py::len(packed);
  if (bytes % sizeof(Op)) throw std::invalid_argument("truncated restore plan");
  std::vector<Op> ops(bytes / sizeof(Op));
  if (bytes) std::memcpy(ops.data(), PyBytes_AS_STRING(packed.ptr()), bytes);
  return ops;
}
}  // namespace

PYBIND11_MODULE(_cascadekv, m) {
#ifdef CKV_TEST_STORAGE
  m.attr("TEST_STORAGE") = CKV_TEST_STORAGE;
#endif
  m.attr("OP_BYTES") = sizeof(Op);
  m.attr("BLOCK_TOKENS") = kBlock;
  m.def(
      "profile_info",
      [](const std::string& path) {
        const auto cfg = ckv::Profile::load(path.c_str());
        const char* layout = cfg.pages() ? "page" : "mla";
        return py::make_tuple(layout, cfg.capacity);
      },
      py::arg("path"));
  m.def("profile_geometry", [](const std::string& path) {
    auto cfg = ckv::Profile::load(path.c_str());
    return py::make_tuple(cfg.ranks, cfg.block_bytes, cfg.capacity,
                          cfg.staging.writes, cfg.shards());
  });
  // PyTorch uses the same device type for CUDA and HIP tensors.
  m.attr("BACKEND") = CKV_BACKEND;
#ifdef CKV_ASCEND
  m.attr("DEVICE") = "npu";
#else
  m.attr("DEVICE") = "cuda";
#endif
  m.attr("TICKET_BYTES") = sizeof(ckv::Ticket);
  py::enum_<DeviceLayout>(m, "DeviceLayout")
      .value("PACKED", DeviceLayout::Packed)
      .value("SEPARATE_KV", DeviceLayout::SeparateKV);
  using Release = py::call_guard<py::gil_scoped_release>;
  py::class_<PageSession>(m, "PageSession")
      .def(py::init([](std::string engine, std::string profile, int rank,
                       int ranks, int device, int layers, int width, int blocks,
                       int capacity, std::vector<uint64_t> pools,
                       std::string socket, std::string fingerprint, bool mla,
                       int heads, DeviceLayout layout) {
        py::gil_scoped_release release;
        return std::make_unique<PageSession>(
            Geometry{rank, ranks, device, kBlock, layers, width, blocks,
                     capacity, 0, profile, engine, pools, true, socket,
                     fingerprint, 0, mla, heads, layout});
      }))
      .def("probe", &PageSession::probe, Release())
      .def("prefetch", &PageSession::prefetch, Release())
      .def("reserve",
           [](PageSession& s, const std::vector<std::string>& keys) {
             std::string tickets;
             {
               py::gil_scoped_release release;
               tickets = s.reserve(keys);
             }
             return py::bytes(tickets);
           })
      .def("offload", &PageSession::offload, Release())
      .def("wait_finished", &PageSession::wait_finished, Release())
      .def("num_completed_offloads", &PageSession::num_completed_offloads)
      .def("pop_completed_offload", &PageSession::pop_completed_offload)
      .def("reset", &PageSession::reset, Release())
      .def_property_readonly("read_bytes", &PageSession::read_bytes);
  py::class_<Index>(m, "Index")
      .def(py::init<std::string, int, int, int, bool, std::string, std::string,
                    std::string>(),
           py::arg("directory"), py::arg("capacity"), py::arg("ranks"),
           py::arg("page"), py::arg("async_restore"), py::arg("profile"),
           py::arg("metadata_socket"), py::arg("fingerprint"),
           py::call_guard<py::gil_scoped_release>())
      .def("lookup", &Index::lookup)
      .def("allocate", &Index::allocate)
      .def("extend", &Index::extend)
      .def("advance", &Index::advance)
      .def("drop", &Index::drop)
      .def_property_readonly("evictions", &Index::evictions)
      .def("plan", [](Index& self) {
        auto p = self.finish_step();
        return py::make_tuple(pack(p.reads), pack(p.writes),
                              std::move(p.groups));
      });
  py::class_<Worker>(m, "Worker")
      .def(py::init([](std::string directory, std::string profile, int rank,
                       int ranks, int device, int page, int layers, int width,
                       int blocks, int capacity,
                       std::vector<uint64_t> pools, bool async,
                       std::string metadata_socket, std::string fingerprint,
                       int value_width, bool mla, int heads, DeviceLayout layout) {
        py::gil_scoped_release release;
        return std::make_unique<Worker>(Geometry{
            rank, ranks, device, page, layers, width, blocks, capacity,
            0, profile, directory, pools,
            async, metadata_socket, fingerprint, value_width, mla, heads, layout});
      }), py::arg("directory"), py::arg("profile"), py::arg("rank"),
          py::arg("ranks"), py::arg("device"), py::arg("page"), py::arg("layers"),
          py::arg("width"), py::arg("blocks"), py::arg("capacity"), py::arg("pools"),
          py::arg("async_restore"), py::arg("metadata_socket"), py::arg("fingerprint"),
          py::arg("value_width"), py::arg("mla"), py::arg("heads"),
          py::arg("layout") = DeviceLayout::Packed)
      .def_property_readonly("needs_device_fence", &Worker::needs_device_fence)
      .def(
          "restore",
          [](Worker& w, py::bytes plan, std::optional<uint64_t> stream) {
            auto ops = unpack(plan);
            py::gil_scoped_release release;
            w.restore(ops, stream);
          },
          py::arg("plan"), py::arg("stream") = py::none())
      .def(
          "submit",
          [](Worker& w, py::bytes plan, const std::vector<ReadGroup>& groups,
             std::optional<uint64_t> stream) {
            auto ops = unpack(plan);
            py::gil_scoped_release release;
            w.submit(std::move(ops), groups, stream);
          },
          py::arg("plan"), py::arg("groups"), py::arg("stream") = py::none())
      .def("finished", &Worker::finished)
      .def("save",
           [](Worker& w, py::bytes plan, uint64_t stream) {
             auto ops = unpack(plan);
             py::gil_scoped_release release;
             w.save(ops, stream);
           })
      .def("flush", &Worker::flush, py::call_guard<py::gil_scoped_release>());
}
